//! G4b: bloco de atenção do Qwen3.5 na GPU (`moe_rt::atn_gpu`), camada de atenção a camada (as 10 de 40), contra (C) a referência CPU F32 de
//! `qwen35::Camada` com a entrada tirada do dump do llama.cpp e (D) o próprio dump. Critério: `qual-runs/G4B-ATENCAO-GPU-20261115/CRITERIO.md`.
//!
//! Três testes com papéis distintos (todos se declaram ignorados sem as variáveis; `LASTRO_EXIGE_MODELOS=1` vira falha):
//! 1. `g4b_gera_referencia_cpu` (CPU, SEM GPU, `#[ignore]`): para cada camada de atenção e cada token de p1, p2 ou p4, roda a camada do CPU
//!    (`Camada::forward_token_traco`, F32, entrada = `model.input_embed` ou `l_out` da camada anterior do dump) e grava em
//!    `LASTRO_G4B_REF/<caso>/L<il>.{tok,est}.bin` as ENTRADAS do núcleo (`q` com porta, `k`, `v` brutos, projetados em CPU com o `gemv_q8_0`
//!    do CPU de referência) e as saídas do CPU. Uma réplica local F32 do núcleo (norma, RoPE, cache, atenção, porta) dá os intermediários
//!    que o CPU congelado não expõe; o gerador exige que a réplica reproduza BIT A BIT o `attn_output` e o `attn_residual` do traço do CPU
//!    (a prova de que a GPU e a referência recebem exatamente as mesmas entradas e a réplica é a mesma conta). Em p1 e p2 grava também a
//!    calibração (`LASTRO_G4B_CALIB`: erro do CPU contra o dump e contra um oráculo f64 do núcleo). Em p4 NÃO calcula nenhuma comparação.
//! 2. `gpu_atn_sintetico_diagnostico` (GPU, `#[ignore]`, só com `LASTRO_GPU_TESTES=1`): entradas aleatórias nas formas do Groot, 640 posições
//!    (a atenção em várias fatias de 64), contra o oráculo f64; capacidade do cache e `reset`. SÓ DIAGNÓSTICO, sem limite: só NaN/Inf, erro de
//!    CUDA e a recusa de capacidade reprovam.
//! 3. `gpu_atn_camada_a_camada` (GPU, `#[ignore]`, só com `LASTRO_GPU_TESTES=1`): o veredito da janela. Lê o que (1) gravou, roda o núcleo na
//!    GPU token a token com o KV PRÓPRIO da GPU (zerado no começo de cada caso e camada) e compara.
//! Os testes sem prefixo `gpu_` e sem `#[ignore]` rodam em CPU sempre (métrica, oráculo f64, réplica F32, limites, proxy com somas em árvore).
use moe_rt::atn_gpu::{rope_tabela, AtnGpu, AtnRascunho, DimsAtn, ErroAtnGpu, PesosAtn};
use moe_rt::gguf::{ConjuntoGguf, ParamsQwen35Moe};
use moe_rt::orcamento_g4::FormatoKv;
use moe_rt::pool::Pool;
use moe_rt::quant::{bytes_linha_q8_0, dequantiza_linha_q8_0, f32_de_bytes, gemv_q8_0};
use moe_rt::qwen35::{Camada, Estado, Traco};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const D: usize = 2048;
const NH: usize = 16;
const NKV: usize = 2;
const HD: usize = 256;
const QD: usize = NH * HD;
const KVD: usize = NKV * HD;
const NROT: usize = 64;
const SECOES: [usize; 4] = [11, 11, 10, 0];
/// Capacidade do cache no veredito (múltiplo de 64, cobre as 57 posições de p2).
const MAX_LEN_VEREDITO: usize = 64;
/// Medidas esperadas com os casos padrão (ver `CRITERIO.md`, seção 5): 10 camadas x (107 tokens x 10 + 15 passos x 2) = 11.000, menos 92 comparações
/// `attn_res` contra o dump que não existem: na última camada (39) o llama.cpp corta o prefill para o último token ANTES da FFN, então o dump de
/// `attn_residual` do passo 0 tem uma linha só (p1: 5 tokens, p2: 53, p4: 37; faltam 4 + 52 + 36 = 92 linhas).
const MEDIDAS_ESPERADAS: usize = 10_908;
/// Floats por token no `tok.bin`: x, q (com porta), k, v, q_norm, k_norm, q_rope, k_rope, att, att_porta, attn_out, attn_res.
const REC_TOK: usize = D + 2 * QD + KVD + KVD + QD + KVD + QD + KVD + QD + QD + D + D;

// -------------------------------------------------------------------------------------------------------------------------------
// Limites do critério (constantes de engenharia congeladas em CRITERIO.md, antes de qualquer execução em GPU)

/// Piso absoluto do L2 relativo (o mesmo `atol` do G2d e do G4a).
const ATOL: f64 = 1e-6;
/// Fator sobre a calibração CPU-contra-dump (G2d e G4a usaram 2).
const K_D: f64 = 2.0;
/// Fator sobre a calibração CPU-contra-oráculo f64 (arredondamento F32 do CPU), para a comparação GPU-contra-CPU (G4a usou 8).
const K_C: f64 = 8.0;

// -------------------------------------------------------------------------------------------------------------------------------
// Utilidades de entrada (iguais às de gdn_gpu.rs)

fn exige() -> bool {
    std::env::var("LASTRO_EXIGE_MODELOS").as_deref() == Ok("1")
}

fn home_testes() -> PathBuf {
    std::env::var_os("LASTRO_TESTES_DIR").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(".cache/lastro-testes"))
}

fn dump_dir(caso: &str) -> Option<PathBuf> {
    Some(std::env::var_os(format!("G1_DUMP_{}", caso.to_uppercase())).map(PathBuf::from).unwrap_or_else(|| home_testes().join(format!("g1-{caso}"))))
}

fn le_dump(dir: &Path, nome: &str) -> Result<(Vec<usize>, Vec<f32>), String> {
    let shape = std::fs::read_to_string(dir.join(format!("{nome}.shape"))).map_err(|e| format!("{nome}.shape: {e}"))?;
    let campo = |k: &str| -> Result<String, String> { shape.split_whitespace().find_map(|t| t.strip_prefix(k)).map(|s| s.to_string()).ok_or_else(|| format!("{nome}: campo {k} ausente")) };
    let tipo = campo("type=")?;
    let nums = |s: String| -> Result<Vec<usize>, String> { s.split(',').map(|v| v.parse::<usize>().map_err(|e| format!("{nome}: {e}"))).collect() };
    let ne = nums(campo("ne=")?)?;
    let nb = nums(campo("nb=")?)?;
    if ne.len() != 4 || nb.len() != 4 || (tipo != "f32" && tipo != "i32") {
        return Err(format!("{nome}: descritor inesperado ({shape})"));
    }
    let raw = std::fs::read(dir.join(format!("{nome}.raw"))).map_err(|e| format!("{nome}.raw: {e}"))?;
    let mut out = Vec::with_capacity(ne.iter().product());
    for i3 in 0..ne[3] {
        for i2 in 0..ne[2] {
            for i1 in 0..ne[1] {
                for i0 in 0..ne[0] {
                    let o = i0 * nb[0] + i1 * nb[1] + i2 * nb[2] + i3 * nb[3];
                    let b: [u8; 4] = raw.get(o..o + 4).ok_or_else(|| format!("{nome}: leitura fora do arquivo"))?.try_into().unwrap();
                    out.push(if tipo == "f32" { f32::from_le_bytes(b) } else { i32::from_le_bytes(b) as f32 });
                }
            }
        }
    }
    Ok((ne, out))
}

/// Tokens por passo: o prompt no passo 0, 1 nos outros (5 passos), lidos do `ids.txt` do dump.
fn tokens_por_passo(dir: &Path) -> Result<Vec<usize>, String> {
    let txt = std::fs::read_to_string(dir.join("ids.txt")).map_err(|e| format!("ids.txt: {e}"))?;
    let n = txt.lines().find_map(|l| l.strip_prefix("prompt_ids:")).map(|r| r.split_whitespace().count()).ok_or("ids.txt sem prompt_ids")?;
    if n == 0 {
        return Err("prompt vazio".into());
    }
    Ok(vec![n, 1, 1, 1, 1])
}

fn entrada(dir: &Path, s: usize, il: usize) -> Result<(usize, Vec<f32>), String> {
    let nome = if il == 0 { format!("s{s}-model.input_embed") } else { format!("s{s}-l_out-{}", il - 1) };
    let (ne, v) = le_dump(dir, &nome)?;
    if ne[0] != D {
        return Err(format!("{nome}: largura {}", ne[0]));
    }
    Ok((ne[1], v))
}

/// Linha do dump de `attn_residual` que corresponde ao token `t` de um passo de `ntok` tokens, quando o dump tem `linhas` linhas: na última
/// camada o prefill do llama.cpp guarda só o último token (`linhas == 1 < ntok`); nas outras o dump tem uma linha por token.
fn linha_dump_residual(t: usize, ntok: usize, linhas: usize) -> Option<usize> {
    (t + linhas >= ntok).then(|| t + linhas - ntok)
}

/// Dump de `attn_residual` do passo: `(valores, linhas)`; erro se a forma não é `[D, ntok]` nem `[D, 1]`.
fn dump_residual(dir: &Path, s: usize, il: usize, ntok: usize) -> Result<(Vec<f32>, usize), String> {
    let (ne, v) = le_dump(dir, &format!("s{s}-attn_residual-{il}"))?;
    if ne[0] != D || !(ne[1] == ntok || ne[1] == 1) || v.len() != D * ne[1] || !finito(&v) {
        return Err(format!("s{s}-attn_residual-{il}: forma {ne:?} para {ntok} tokens"));
    }
    Ok((v, ne[1]))
}

fn f32s_le(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn grava_f32(f: &mut impl Write, v: &[f32]) {
    for x in v {
        f.write_all(&x.to_le_bytes()).expect("gravar");
    }
}

// -------------------------------------------------------------------------------------------------------------------------------
// Métrica

/// L2 relativo `||a - r|| / ||r||` em f64; se `||r|| = 0` vale a norma do erro. NaN/Inf em qualquer lado dá `f64::INFINITY`.
fn l2_rel(a: &[f32], r: &[f32]) -> f64 {
    assert_eq!(a.len(), r.len(), "tamanhos diferentes");
    let (mut num, mut den) = (0f64, 0f64);
    for (&x, &y) in a.iter().zip(r) {
        let d = x as f64 - y as f64;
        num += d * d;
        den += (y as f64) * (y as f64);
    }
    if !num.is_finite() || !den.is_finite() {
        return f64::INFINITY;
    }
    if den > 0.0 {
        (num / den).sqrt()
    } else {
        num.sqrt()
    }
}

fn finito(v: &[f32]) -> bool {
    v.iter().all(|x| x.is_finite())
}

fn para_f32(v: &[f64]) -> Vec<f32> {
    v.iter().map(|&x| x as f32).collect()
}

// -------------------------------------------------------------------------------------------------------------------------------
// Pesos

struct PesosHost {
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    wq: Vec<u8>,
    wk: Vec<u8>,
    wv: Vec<u8>,
    wo: Vec<u8>,
}

fn f32_tensor(c: &ConjuntoGguf, nome: &str, dims: &[u64]) -> Vec<f32> {
    let t = c.tensor(nome).unwrap_or_else(|| panic!("tensor ausente: {nome}"));
    assert_eq!(t.dims, dims, "{nome}: dims");
    f32_de_bytes(t.tipo, &c.ler_tensor_bytes(nome).unwrap_or_else(|e| panic!("{nome}: {e}"))).unwrap_or_else(|e| panic!("{nome}: {e}"))
}

fn q8_bytes(c: &ConjuntoGguf, nome: &str, colunas: usize, linhas: usize) -> Vec<u8> {
    let t = c.tensor(nome).unwrap_or_else(|| panic!("tensor ausente: {nome}"));
    assert_eq!((t.tipo.0, t.dims.clone()), (8, vec![colunas as u64, linhas as u64]), "{nome}: esperado Q8_0 [{colunas}, {linhas}]");
    let b = c.ler_tensor_bytes(nome).unwrap_or_else(|e| panic!("{nome}: {e}"));
    assert_eq!(b.len(), bytes_linha_q8_0(colunas).unwrap() * linhas, "{nome}: bytes");
    b
}

fn carrega_pesos(c: &ConjuntoGguf, il: usize) -> PesosHost {
    let n = |s: &str| format!("blk.{il}.{s}");
    PesosHost {
        q_norm: f32_tensor(c, &n("attn_q_norm.weight"), &[HD as u64]),
        k_norm: f32_tensor(c, &n("attn_k_norm.weight"), &[HD as u64]),
        wq: q8_bytes(c, &n("attn_q.weight"), D, 2 * QD),
        wk: q8_bytes(c, &n("attn_k.weight"), D, KVD),
        wv: q8_bytes(c, &n("attn_v.weight"), D, KVD),
        wo: q8_bytes(c, &n("attn_output.weight"), QD, D),
    }
}

// -------------------------------------------------------------------------------------------------------------------------------
// Réplica local F32 do núcleo do CPU (a conta de `qwen35.rs::Camada::atencao`, fora do modo emulado) e oráculo f64 independente

/// Cópia local de `qwen35.rs::dot_f32` (privada e protegida por hash): produto escalar F32 com 8 acumuladores, o do CPU congelado.
fn dot_f32_cpu(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for l in 0..8 {
            acc[l] += x[l] * y[l];
        }
    }
    let mut s = (acc[0] + acc[4]) + (acc[2] + acc[6]) + ((acc[1] + acc[5]) + (acc[3] + acc[7]));
    for (x, y) in ra.iter().zip(rb) {
        s += x * y;
    }
    s
}

/// Cópia local de `qwen35.rs::rms_norm` com peso.
fn rms_norm_cpu(x: &[f32], peso: &[f32], eps: f32, out: &mut [f32]) {
    let soma: f64 = x.iter().map(|&v| (v * v) as f64).sum();
    let media = (soma / x.len() as f64) as f32;
    let s = 1.0 / (media + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * s * peso[i];
    }
}

/// Cópia local de `qwen35.rs::softmax`.
fn softmax_cpu(x: &mut [f32]) {
    let mx = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut soma = 0f64;
    for v in x.iter_mut() {
        *v = (*v - mx).exp();
        soma += *v as f64;
    }
    let inv = (1.0 / soma) as f32;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

fn sigmoide_cpu(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[derive(Default)]
struct KvF32 {
    kc: Vec<f32>,
    vc: Vec<f32>,
}

struct NucleoF32 {
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    q_rope: Vec<f32>,
    k_rope: Vec<f32>,
    att: Vec<f32>,
    att_porta: Vec<f32>,
}

/// O núcleo em F32 como o CPU de referência (fora do modo emulado), a partir de `qfull`, `kraw`, `vraw`; acrescenta ao cache.
fn nucleo_f32(p_qn: &[f32], p_kn: &[f32], eps: f32, tab: &[f32], qfull: &[f32], kraw: &[f32], vraw: &[f32], kv: &mut KvF32) -> NucleoF32 {
    let meio = NROT / 2;
    let mut q = vec![0f32; QD];
    let mut porta = vec![0f32; QD];
    for h in 0..NH {
        let src = &qfull[h * HD * 2..(h + 1) * HD * 2];
        rms_norm_cpu(&src[..HD], p_qn, eps, &mut q[h * HD..(h + 1) * HD]);
        porta[h * HD..(h + 1) * HD].copy_from_slice(&src[HD..]);
    }
    let mut k = vec![0f32; KVD];
    for h in 0..NKV {
        rms_norm_cpu(&kraw[h * HD..(h + 1) * HD], p_kn, eps, &mut k[h * HD..(h + 1) * HD]);
    }
    let (q_norm, k_norm) = (q.clone(), k.clone());
    let rot = |cab: &mut [f32]| {
        for ic in 0..meio {
            let (c, s) = (tab[ic], tab[meio + ic]);
            let (x0, x1) = (cab[ic], cab[ic + meio]);
            cab[ic] = x0 * c - x1 * s;
            cab[ic + meio] = x0 * s + x1 * c;
        }
    };
    for h in 0..NH {
        rot(&mut q[h * HD..(h + 1) * HD]);
    }
    for h in 0..NKV {
        rot(&mut k[h * HD..(h + 1) * HD]);
    }
    kv.kc.extend_from_slice(&k);
    kv.vc.extend_from_slice(vraw);
    let nt = kv.kc.len() / KVD;
    let rep = NH / NKV;
    let escala = 1.0 / (HD as f32).sqrt();
    let mut att = vec![0f32; QD];
    let mut sc = vec![0f32; nt];
    for h in 0..NH {
        let hk = h / rep;
        let qh = &q[h * HD..(h + 1) * HD];
        for t in 0..nt {
            sc[t] = dot_f32_cpu(qh, &kv.kc[t * KVD + hk * HD..t * KVD + (hk + 1) * HD]) * escala;
        }
        softmax_cpu(&mut sc);
        let o = &mut att[h * HD..(h + 1) * HD];
        for t in 0..nt {
            let vt = &kv.vc[t * KVD + hk * HD..t * KVD + (hk + 1) * HD];
            for i in 0..HD {
                o[i] += sc[t] * vt[i];
            }
        }
    }
    let att_porta: Vec<f32> = att.iter().zip(&porta).map(|(a, g)| a * sigmoide_cpu(*g)).collect();
    NucleoF32 { q_norm, k_norm, q_rope: q, k_rope: k, att, att_porta }
}

#[derive(Default)]
struct KvF64 {
    kc: Vec<f64>,
    vc: Vec<f64>,
}

struct NucleoF64 {
    q_norm: Vec<f64>,
    k_norm: Vec<f64>,
    q_rope: Vec<f64>,
    k_rope: Vec<f64>,
    att: Vec<f64>,
    att_porta: Vec<f64>,
}

/// Oráculo f64 do núcleo (a fórmula escrita aqui de forma independente da réplica F32). Usa a MESMA tabela do RoPE (F32 promovida), de modo que
/// a calibração mede só o arredondamento F32 do CPU, não o do ângulo.
fn nucleo_f64(p_qn: &[f32], p_kn: &[f32], eps: f32, tab: &[f32], qfull: &[f32], kraw: &[f32], vraw: &[f32], kv: &mut KvF64) -> NucleoF64 {
    let meio = NROT / 2;
    let eps = eps as f64;
    let norma = |x: &[f32], w: &[f32]| -> Vec<f64> {
        let ms = x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / x.len() as f64;
        let r = 1.0 / (ms + eps).sqrt();
        x.iter().zip(w).map(|(&v, &wi)| v as f64 * r * wi as f64).collect()
    };
    let mut q_norm = Vec::with_capacity(QD);
    let mut porta = Vec::with_capacity(QD);
    for h in 0..NH {
        let src = &qfull[h * HD * 2..(h + 1) * HD * 2];
        q_norm.extend(norma(&src[..HD], p_qn));
        porta.extend(src[HD..].iter().map(|&g| g as f64));
    }
    let mut k_norm = Vec::with_capacity(KVD);
    for h in 0..NKV {
        k_norm.extend(norma(&kraw[h * HD..(h + 1) * HD], p_kn));
    }
    let rot = |x: &[f64]| -> Vec<f64> {
        let mut o = x.to_vec();
        for cab in o.chunks_mut(HD) {
            for ic in 0..meio {
                let (c, s) = (tab[ic] as f64, tab[meio + ic] as f64);
                let (x0, x1) = (cab[ic], cab[ic + meio]);
                cab[ic] = x0 * c - x1 * s;
                cab[ic + meio] = x0 * s + x1 * c;
            }
        }
        o
    };
    let (q_rope, k_rope) = (rot(&q_norm), rot(&k_norm));
    kv.kc.extend_from_slice(&k_rope);
    kv.vc.extend(vraw.iter().map(|&v| v as f64));
    let nt = kv.kc.len() / KVD;
    let escala = 1.0 / (HD as f64).sqrt();
    let mut att = vec![0f64; QD];
    for h in 0..NH {
        let hk = h / (NH / NKV);
        let qh = &q_rope[h * HD..(h + 1) * HD];
        let sc: Vec<f64> = (0..nt).map(|t| kv.kc[t * KVD + hk * HD..t * KVD + (hk + 1) * HD].iter().zip(qh).map(|(a, b)| a * b).sum::<f64>() * escala).collect();
        let mx = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let e: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
        let z: f64 = e.iter().sum();
        for t in 0..nt {
            let w = e[t] / z;
            for i in 0..HD {
                att[h * HD + i] += w * kv.vc[t * KVD + hk * HD + i];
            }
        }
    }
    let att_porta: Vec<f64> = att.iter().zip(&porta).map(|(a, g)| a * (1.0 / (1.0 + (-g).exp()))).collect();
    NucleoF64 { q_norm, k_norm, q_rope, k_rope, att, att_porta }
}

/// `y = W x` com `W` Q8_0 dequantizada (exata em f32) e soma em f64.
struct ProjSaidaF64 {
    w: Vec<f32>,
}

impl ProjSaidaF64 {
    fn nova(bytes: &[u8]) -> Self {
        let pl = bytes_linha_q8_0(QD).unwrap();
        let mut w = Vec::with_capacity(D * QD);
        for r in 0..D {
            w.extend(dequantiza_linha_q8_0(&bytes[r * pl..(r + 1) * pl], QD).unwrap());
        }
        Self { w }
    }
    fn aplica(&self, x: &[f64]) -> Vec<f64> {
        (0..D).map(|r| self.w[r * QD..(r + 1) * QD].iter().zip(x).map(|(&a, &b)| a as f64 * b).sum()).collect()
    }
}

fn lcg(s: &mut u64) -> f32 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*s >> 40) as f32 / 16777216.0) * 2.0 - 1.0
}

fn vec_lcg(n: usize, seed: u64, amp: f32) -> Vec<f32> {
    let mut s = seed;
    (0..n).map(|_| lcg(&mut s) * amp).collect()
}

fn dims_groot(eps: f32, rope_base: f32, max_len: usize) -> DimsAtn {
    DimsAtn { n_head: NH, n_kv: NKV, head: HD, n_rot: NROT, rope_base, sections: SECOES, eps, max_len, formato: FormatoKv::F32 }
}

// -------------------------------------------------------------------------------------------------------------------------------
// Testes de CPU sempre ligados

#[test]
fn metrica_l2_relativa_e_nao_finito() {
    assert_eq!(l2_rel(&[1.0, 2.0], &[1.0, 2.0]), 0.0);
    assert!((l2_rel(&[1.0, 0.0], &[0.0, 0.0]) - 1.0).abs() < 1e-12, "referência nula: vale a norma do erro");
    let r = l2_rel(&[3.0, 4.0], &[3.0, 0.0]);
    assert!((r - 4.0 / 3.0).abs() < 1e-12);
    for ruim in [f32::NAN, f32::INFINITY] {
        assert!(l2_rel(&[ruim], &[1.0]).is_infinite());
        assert!(l2_rel(&[1.0], &[ruim]).is_infinite());
    }
}

#[test]
fn registros_de_referencia_tem_o_tamanho_do_groot() {
    assert_eq!((QD, KVD), (4096, 512));
    assert_eq!(REC_TOK, 2048 + 8192 + 512 + 512 + 4096 + 512 + 4096 + 512 + 4096 + 4096 + 2048 + 2048);
    assert_eq!(REC_TOK, 32_768);
    // contagem de medidas do critério: 10 camadas x (107 tokens x 10 comparações + 15 passos x 2), menos 92 linhas de dump que o llama.cpp não gera
    assert_eq!(10 * (107 * 10 + 15 * 2) - (4 + 52 + 36), MEDIDAS_ESPERADAS);
    assert_eq!(linha_dump_residual(0, 5, 1), None);
    assert_eq!(linha_dump_residual(4, 5, 1), Some(0));
    assert_eq!(linha_dump_residual(2, 5, 5), Some(2));
    assert_eq!(linha_dump_residual(0, 1, 1), Some(0));
}

fn pesos_sinteticos() -> (Vec<f32>, Vec<f32>) {
    (vec_lcg(HD, 1, 0.3).iter().map(|v| 1.0 + v).collect(), vec_lcg(HD, 2, 0.3).iter().map(|v| 1.0 + v).collect())
}

fn entrada_sintetica(t: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    (vec_lcg(2 * QD, 100 + t as u64, 3.0), vec_lcg(KVD, 200 + t as u64, 3.0), vec_lcg(KVD, 300 + t as u64, 1.0))
}

#[test]
fn oraculo_com_uma_posicao_devolve_v_vezes_a_porta() {
    // com um token só o softmax é 1: att = v da cabeça de KV do grupo; att_porta = att * sigmoid(porta)
    let (qn, kn) = pesos_sinteticos();
    let (qf, k, v) = entrada_sintetica(0);
    let tab = rope_tabela(0, 1e7, NROT, SECOES);
    let mut kv = KvF64::default();
    let o = nucleo_f64(&qn, &kn, 1e-6, &tab, &qf, &k, &v, &mut kv);
    for h in 0..NH {
        let hk = h / (NH / NKV);
        for i in 0..HD {
            let esp = v[hk * HD + i] as f64;
            assert!((o.att[h * HD + i] - esp).abs() < 1e-12, "cabeça {h} dim {i}");
            let g = qf[h * HD * 2 + HD + i] as f64;
            assert!((o.att_porta[h * HD + i] - esp / (1.0 + (-g).exp())).abs() < 1e-12);
        }
    }
    // posição 0: a rotação é a identidade, então q_rope = q_norm e k_rope = k_norm
    assert_eq!(o.q_rope, o.q_norm);
    assert_eq!(o.k_rope, o.k_norm);
}

#[test]
fn oraculo_norma_tem_media_quadratica_do_peso() {
    // com peso 1 a norma RMS deixa média dos quadrados em 1 / (1 + eps / ms) ~ 1
    let (_, kn) = pesos_sinteticos();
    let um = vec![1f32; HD];
    let (qf, k, v) = entrada_sintetica(1);
    let tab = rope_tabela(3, 1e7, NROT, SECOES);
    let mut kv = KvF64::default();
    let o = nucleo_f64(&um, &kn, 1e-6, &tab, &qf, &k, &v, &mut kv);
    for h in 0..NH {
        let ms = o.q_norm[h * HD..(h + 1) * HD].iter().map(|x| x * x).sum::<f64>() / HD as f64;
        assert!((ms - 1.0).abs() < 1e-5, "cabeça {h}: {ms}");
    }
}

#[test]
fn replica_f32_acompanha_o_oraculo_f64_em_varias_posicoes() {
    let (qn, kn) = pesos_sinteticos();
    let (mut kv32, mut kv64) = (KvF32::default(), KvF64::default());
    let mut pior = 0f64;
    for t in 0..70usize {
        let (qf, k, v) = entrada_sintetica(t);
        let tab = rope_tabela(t, 1e7, NROT, SECOES);
        let r = nucleo_f32(&qn, &kn, 1e-6, &tab, &qf, &k, &v, &mut kv32);
        let o = nucleo_f64(&qn, &kn, 1e-6, &tab, &qf, &k, &v, &mut kv64);
        for (r, o) in [(&r.q_norm, &o.q_norm), (&r.k_norm, &o.k_norm), (&r.q_rope, &o.q_rope), (&r.k_rope, &o.k_rope), (&r.att, &o.att), (&r.att_porta, &o.att_porta)] {
            pior = pior.max(l2_rel(r, &para_f32(o)));
        }
    }
    assert!(pior < 1e-5, "a réplica F32 se afasta {pior:.3e} do oráculo f64");
    // o cache de K guardado é o K depois do RoPE e o de V é o V cru
    assert_eq!(kv32.kc.len(), 70 * KVD);
    assert_eq!(kv32.vc.len(), 70 * KVD);
}

#[test]
fn rotacao_do_rope_preserva_a_norma_e_nao_toca_o_resto_da_cabeca() {
    let (qn, kn) = pesos_sinteticos();
    let (qf, k, v) = entrada_sintetica(2);
    let tab = rope_tabela(40, 1e7, NROT, SECOES);
    let mut kv = KvF32::default();
    let r = nucleo_f32(&qn, &kn, 1e-6, &tab, &qf, &k, &v, &mut kv);
    for h in 0..NH {
        let (a, b) = (&r.q_norm[h * HD..(h + 1) * HD], &r.q_rope[h * HD..(h + 1) * HD]);
        let n = |x: &[f32]| x[..NROT].iter().map(|v| (*v as f64).powi(2)).sum::<f64>();
        assert!((n(a) - n(b)).abs() / n(a) < 1e-5, "a rotação preserva a norma das n_rot dimensões");
        assert_eq!(a[NROT..], b[NROT..], "dimensões de n_rot em diante não mudam");
    }
}

// -------------------------------------------------------------------------------------------------------------------------------
// (1) Gerador da referência CPU e da calibração (SEM GPU)

type Calib = BTreeMap<(usize, &'static str, &'static str), f64>;

fn atualiza(c: &mut Calib, il: usize, op: &'static str, referencia: &'static str, v: f64) {
    let e = c.entry((il, op, referencia)).or_insert(0.0);
    *e = e.max(v);
}

fn bits(a: &[f32]) -> Vec<u32> {
    a.iter().map(|v| v.to_bits()).collect()
}

#[test]
#[ignore = "CPU pesado: só com GROOT_GGUF, LASTRO_G4B_REF e LASTRO_G4B_CASO (p1, p2 ou p4)"]
fn g4b_gera_referencia_cpu() {
    let caso = std::env::var("LASTRO_G4B_CASO").unwrap_or_default();
    let gguf = std::env::var_os("GROOT_GGUF").map(PathBuf::from).filter(|p| p.exists());
    let raiz = std::env::var_os("LASTRO_G4B_REF").map(PathBuf::from);
    let (Some(gguf), Some(raiz)) = (gguf, raiz) else {
        assert!(!exige(), "LASTRO_EXIGE_MODELOS=1 e GROOT_GGUF/LASTRO_G4B_REF ausentes");
        eprintln!("IGNORADO: GROOT_GGUF ou LASTRO_G4B_REF ausente");
        return;
    };
    assert!(["p1", "p2", "p4"].contains(&caso.as_str()), "LASTRO_G4B_CASO={caso:?}: use p1, p2 ou p4");
    let dir = dump_dir(&caso).filter(|d| d.join("ids.txt").exists()).expect("dump do caso ausente");
    let calibra = caso != "p4";
    let passos = tokens_por_passo(&dir).expect("ids.txt");
    let c = ConjuntoGguf::abrir(&gguf).expect("abrir o Groot");
    let p = ParamsQwen35Moe::de_conjunto(&c).expect("parâmetros");
    assert_eq!((p.head_count, p.head_count_kv, p.key_length, p.rope_dimension_count), (NH as u32, NKV as u32, HD as u32, NROT as u32));
    assert_eq!(p.rope_dimension_sections, SECOES.map(|s| s as u32).to_vec());
    let eps = p.rms_eps as f32;
    let base = p.rope_freq_base as f32;
    let pool = Pool::new(4);
    let saida = raiz.join(&caso);
    std::fs::create_dir_all(&saida).expect("pasta de saída");
    let mut calib = Calib::new();
    let t0 = std::time::Instant::now();
    for il in 0..p.camadas_sem_mtp() as usize {
        if p.camada_recorrente(il as u32).expect("camada_recorrente") {
            continue;
        }
        let cam = Camada::carrega(&c, &p, il as u32).expect("carregar a camada");
        assert!(!cam.eh_recorrente());
        let ph = carrega_pesos(&c, il);
        let proj = if calibra { Some(ProjSaidaF64::nova(&ph.wo)) } else { None };
        let (mut kv32, mut kv64) = (KvF32::default(), KvF64::default());
        let mut est = Estado::novo(&cam);
        let mut ftok = std::io::BufWriter::new(std::fs::File::create(saida.join(format!("L{il:02}.tok.bin"))).expect("tok.bin"));
        let mut fest = std::io::BufWriter::new(std::fs::File::create(saida.join(format!("L{il:02}.est.bin"))).expect("est.bin"));
        let mut pos = 0usize;
        for (s, &ntok) in passos.iter().enumerate() {
            let (n, ent) = entrada(&dir, s, il).unwrap_or_else(|e| panic!("{e}"));
            assert_eq!(n, ntok, "s{s}: tokens do dump");
            let ref_de = |nome: &str, total: usize| -> Vec<f32> {
                let (_, v) = le_dump(&dir, &format!("s{s}-{nome}-{il}")).unwrap_or_else(|e| panic!("{e}"));
                assert_eq!(v.len(), total, "{nome}");
                v
            };
            let (d_out, d_res, linhas_res) = if calibra {
                let (r, l) = dump_residual(&dir, s, il, ntok).unwrap_or_else(|e| panic!("{e}"));
                (ref_de("attn_output", ntok * D), r, l)
            } else {
                (vec![], vec![], 0)
            };
            for t in 0..ntok {
                let x_in = ent[t * D..(t + 1) * D].to_vec();
                let mut x = x_in.clone();
                let mut tr: Traco = Vec::new();
                cam.forward_token_traco(&pool, &mut est, &mut x, pos + t, &mut tr).expect("forward_token_traco");
                let pega = |nome: &str| -> &[f32] { &tr.iter().find(|(n, _)| *n == nome).unwrap_or_else(|| panic!("traço sem {nome}")).1 };
                let xn = pega("attn_norm");
                let (mut qfull, mut kraw, mut vraw) = (vec![0f32; 2 * QD], vec![0f32; KVD], vec![0f32; KVD]);
                gemv_q8_0(&pool, &ph.wq, 2 * QD, D, xn, &mut qfull).expect("attn_q");
                gemv_q8_0(&pool, &ph.wk, KVD, D, xn, &mut kraw).expect("attn_k");
                gemv_q8_0(&pool, &ph.wv, KVD, D, xn, &mut vraw).expect("attn_v");
                let tab = rope_tabela(pos + t, base, NROT, SECOES);
                let r = nucleo_f32(&ph.q_norm, &ph.k_norm, eps, &tab, &qfull, &kraw, &vraw, &mut kv32);
                let mut out = vec![0f32; D];
                gemv_q8_0(&pool, &ph.wo, D, QD, &r.att_porta, &mut out).expect("attn_output");
                // a réplica tem de reproduzir BIT A BIT o CPU congelado: mesmas entradas projetadas, mesma norma, RoPE, atenção e porta
                assert_eq!(bits(&out), bits(pega("attn_output")), "camada {il} s{s} t{t}: a réplica F32 não reproduz o attn_output do CPU (as entradas q/k/v ou o núcleo diferem)");
                let res: Vec<f32> = x_in.iter().zip(&out).map(|(a, b)| a + b).collect();
                assert_eq!(bits(&res), bits(pega("attn_residual")), "camada {il} s{s} t{t}: attn_residual diferente do CPU");
                for (nome, v) in [("q", &qfull[..]), ("k", &kraw[..]), ("v", &vraw[..]), ("q_norm", &r.q_norm), ("q_rope", &r.q_rope), ("k_rope", &r.k_rope), ("att", &r.att), ("att_porta", &r.att_porta), ("attn_out", &out), ("attn_res", &res)] {
                    assert!(finito(v), "camada {il} s{s} t{t}: {nome} não finito no CPU");
                }
                for v in [&x_in[..], &qfull, &kraw, &vraw, &r.q_norm, &r.k_norm, &r.q_rope, &r.k_rope, &r.att, &r.att_porta, &out, &res] {
                    grava_f32(&mut ftok, v);
                }
                if calibra {
                    let o = nucleo_f64(&ph.q_norm, &ph.k_norm, eps, &tab, &qfull, &kraw, &vraw, &mut kv64);
                    let out_o = proj.as_ref().unwrap().aplica(&o.att_porta);
                    let res_o: Vec<f64> = x_in.iter().zip(&out_o).map(|(&a, b)| a as f64 + b).collect();
                    atualiza(&mut calib, il, "q_norm", "f64", l2_rel(&r.q_norm, &para_f32(&o.q_norm)));
                    atualiza(&mut calib, il, "k_norm", "f64", l2_rel(&r.k_norm, &para_f32(&o.k_norm)));
                    atualiza(&mut calib, il, "q_rope", "f64", l2_rel(&r.q_rope, &para_f32(&o.q_rope)));
                    atualiza(&mut calib, il, "k_rope", "f64", l2_rel(&r.k_rope, &para_f32(&o.k_rope)));
                    atualiza(&mut calib, il, "att", "f64", l2_rel(&r.att, &para_f32(&o.att)));
                    atualiza(&mut calib, il, "att_porta", "f64", l2_rel(&r.att_porta, &para_f32(&o.att_porta)));
                    atualiza(&mut calib, il, "attn_out", "f64", l2_rel(&out, &para_f32(&out_o)));
                    atualiza(&mut calib, il, "attn_res", "f64", l2_rel(&res, &para_f32(&res_o)));
                    atualiza(&mut calib, il, "attn_out", "dump", l2_rel(&out, &d_out[t * D..(t + 1) * D]));
                    if let Some(l) = linha_dump_residual(t, ntok, linhas_res) {
                        atualiza(&mut calib, il, "attn_res", "dump", l2_rel(&res, &d_res[l * D..(l + 1) * D]));
                    }
                }
            }
            pos += ntok;
            assert_eq!(kv32.kc.len(), pos * KVD, "cache F32 da réplica");
            assert!(finito(&kv32.kc) && finito(&kv32.vc), "camada {il} s{s}: cache não finito no CPU");
            grava_f32(&mut fest, &kv32.kc);
            grava_f32(&mut fest, &kv32.vc);
            if calibra {
                atualiza(&mut calib, il, "k_cache", "f64", l2_rel(&kv32.kc, &para_f32(&kv64.kc)));
                atualiza(&mut calib, il, "v_cache", "f64", l2_rel(&kv32.vc, &para_f32(&kv64.vc)));
            }
        }
        ftok.flush().unwrap();
        fest.flush().unwrap();
        eprintln!("camada {il} do caso {caso} pronta ({:.0} s)", t0.elapsed().as_secs_f64());
    }
    if calibra {
        if let Some(d) = std::env::var_os("LASTRO_G4B_CALIB") {
            let mut txt = String::from("caso\tcamada\top\treferencia\tl2_rel_max\n");
            for ((il, op, r), v) in &calib {
                txt.push_str(&format!("{caso}\t{il}\t{op}\t{r}\t{v:.10e}\n"));
            }
            std::fs::create_dir_all(&d).unwrap();
            std::fs::write(Path::new(&d).join(format!("calib-{caso}.tsv")), txt).expect("gravar calibração");
        }
    }
}

// -------------------------------------------------------------------------------------------------------------------------------
// Limites e tabela de calibração

fn le_tsv_calib(caminho: &Path) -> BTreeMap<(usize, String, String), f64> {
    let txt = std::fs::read_to_string(caminho).unwrap_or_else(|e| panic!("SEM PROVA: calibração {}: {e}", caminho.display()));
    let mut m = BTreeMap::new();
    for l in txt.lines().skip(1).filter(|l| !l.trim().is_empty()) {
        let f: Vec<&str> = l.split('\t').collect();
        assert_eq!(f.len(), 4, "SEM PROVA: linha da calibração mal formada: {l}");
        m.insert((f[0].parse().expect("camada"), f[1].to_string(), f[2].to_string()), f[3].parse().expect("valor"));
    }
    m
}

/// Limite do critério para (camada, op, referência): `cpu` = GPU contra o CPU (fator sobre a calibração f64), `dump` = GPU contra o dump.
fn limite(calib: &BTreeMap<(usize, String, String), f64>, il: usize, op: &str, referencia: &str) -> f64 {
    let (chave_ref, k) = if referencia == "cpu" { ("f64", K_C) } else { ("dump", K_D) };
    let c = *calib.get(&(il, op.to_string(), chave_ref.to_string())).unwrap_or_else(|| panic!("SEM PROVA: calibração sem ({il}, {op}, {chave_ref})"));
    ATOL.max(k * c)
}

struct Medida {
    caso: String,
    il: usize,
    op: &'static str,
    referencia: &'static str,
    passo: usize,
    valor: f64,
    limite: f64,
}

#[test]
fn limite_e_piso_e_fator() {
    let mut m = BTreeMap::new();
    m.insert((3, "att".to_string(), "f64".to_string()), 1e-9);
    m.insert((3, "attn_out".to_string(), "dump".to_string()), 3e-4);
    assert_eq!(limite(&m, 3, "att", "cpu"), ATOL, "calibração minúscula: vale o piso");
    assert!((limite(&m, 3, "attn_out", "dump") - 6e-4).abs() < 1e-15, "K_D vezes a calibração");
    m.insert((7, "att".to_string(), "f64".to_string()), 1e-6);
    assert!((limite(&m, 7, "att", "cpu") - K_C * 1e-6).abs() < 1e-18);
}

// -------------------------------------------------------------------------------------------------------------------------------
// (2) e (3): GPU

fn sessao() -> Option<Arc<cuda_core::Stream>> {
    if std::env::var("LASTRO_GPU_TESTES").as_deref() != Ok("1") {
        eprintln!("IGNORADO: LASTRO_GPU_TESTES=1 não definida (o teste de GPU não tocou o device)");
        return None;
    }
    match cuda_core::Device::new(0) {
        Ok(d) => {
            d.bind_to_thread().expect("bind_to_thread");
            Some(d.new_stream().expect("stream"))
        }
        Err(e) => {
            eprintln!("IGNORADO: sem GPU ({e:?})");
            None
        }
    }
}

/// Erro de CUDA ou de lançamento no código sob teste: o critério classifica como REPROVA (não é falta de insumo).
fn falha_gpu(msg: &str) -> ! {
    println!("VEREDITO: REPROVA (erro de GPU: {msg})");
    panic!("REPROVA: erro de GPU: {msg}");
}

#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1 (janela controlada)"]
fn gpu_atn_sintetico_diagnostico() {
    let Some(s) = sessao() else { return };
    let (qn, kn) = pesos_sinteticos();
    let (eps, base) = (1e-6f32, 1e7f32);
    const N: usize = 640;
    let d = dims_groot(eps, base, N);
    let mut g = AtnGpu::novo(&s, d, &PesosAtn { q_norm: &qn, k_norm: &kn }).unwrap_or_else(|e| falha_gpu(&format!("AtnGpu::novo: {e}")));
    let mut scr = AtnRascunho::novo(&s, d).unwrap_or_else(|e| falha_gpu(&format!("rascunho: {e}")));
    let mut kv64 = KvF64::default();
    let mut primeiro = None;
    for t in 0..N {
        assert_eq!(g.posicoes(), t);
        let (qf, k, v) = entrada_sintetica(t);
        g.passo(&s, &mut scr, &qf, &k, &v).unwrap_or_else(|e| falha_gpu(&format!("passo {t}: {e}")));
        let o = nucleo_f64(&qn, &kn, eps, &rope_tabela(t, base, NROT, SECOES), &qf, &k, &v, &mut kv64);
        let sd = scr.le_saidas(&s).unwrap_or_else(|e| falha_gpu(&format!("saídas: {e}")));
        if t == 0 {
            primeiro = Some(sd.clone());
        }
        for (nome, a, r) in [("q_norm", &sd.q_norm, &o.q_norm), ("k_norm", &sd.k_norm, &o.k_norm), ("q_rope", &sd.q_rope, &o.q_rope), ("k_rope", &sd.k_rope, &o.k_rope), ("att", &sd.att, &o.att), ("att_porta", &sd.att_porta, &o.att_porta)] {
            assert!(finito(a), "sintético t{t}: {nome} não finito na GPU");
            if [0, 1, 63, 64, 65, 127, 128, 319, 639].contains(&t) {
                eprintln!("SINTETICO pos {t} {nome}: L2 relativo contra o oráculo f64 = {:.3e}", l2_rel(a, &para_f32(r)));
            }
        }
    }
    let (kc, vc) = g.le_kv(&s).unwrap_or_else(|e| falha_gpu(&format!("kv: {e}")));
    assert!(finito(&kc) && finito(&vc), "sintético: cache não finito");
    eprintln!("SINTETICO cache K: {:.3e}; V: {:.3e}", l2_rel(&kc, &para_f32(&kv64.kc)), l2_rel(&vc, &para_f32(&kv64.vc)));
    // capacidade: com o cache cheio o passo seguinte devolve erro de forma ANTES de qualquer lançamento e não move a posição
    let (qf, k, v) = entrada_sintetica(N);
    match g.passo(&s, &mut scr, &qf, &k, &v) {
        Err(ErroAtnGpu::Forma(m)) => assert!(m.contains("cheio"), "mensagem: {m}"),
        outro => panic!("passo com o cache cheio devia dar ErroAtnGpu::Forma, deu {outro:?}"),
    }
    assert_eq!(g.posicoes(), N, "o passo recusado não pode mover a posição");
    // reset: a posição 0 de novo dá o mesmo resultado do primeiro passo
    g.reset();
    assert_eq!(g.posicoes(), 0);
    let (qf0, k0, v0) = entrada_sintetica(0);
    g.passo(&s, &mut scr, &qf0, &k0, &v0).unwrap_or_else(|e| falha_gpu(&format!("passo depois do reset: {e}")));
    let sd = scr.le_saidas(&s).unwrap_or_else(|e| falha_gpu(&format!("saídas: {e}")));
    let p0 = primeiro.unwrap();
    assert!(l2_rel(&sd.att_porta, &p0.att_porta) < 1e-6 && l2_rel(&sd.k_rope, &p0.k_rope) < 1e-6, "o passo 0 depois do reset difere do primeiro passo 0");
    // entradas recusadas: tamanho errado e não finito (antes de lançar)
    let mut ruim = qf0.clone();
    ruim[5] = f32::NAN;
    assert!(g.passo(&s, &mut scr, &ruim, &k0, &v0).is_err(), "entrada NaN devia ser recusada");
    assert!(g.passo(&s, &mut scr, &qf0[1..], &k0, &v0).is_err(), "tamanho errado devia ser recusado");
    assert_eq!(g.posicoes(), 1, "recusas não movem a posição");
}

#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1 (janela controlada)"]
fn gpu_atn_camada_a_camada() {
    let Some(s) = sessao() else { return };
    let gguf = std::env::var_os("GROOT_GGUF").map(PathBuf::from).filter(|p| p.exists());
    let raiz = std::env::var_os("LASTRO_G4B_REF").map(PathBuf::from);
    let calib_p = std::env::var_os("LASTRO_G4B_CALIB_TSV").map(PathBuf::from);
    let (Some(gguf), Some(raiz), Some(calib_p)) = (gguf, raiz, calib_p) else {
        println!("VEREDITO: SEM PROVA (GROOT_GGUF, LASTRO_G4B_REF ou LASTRO_G4B_CALIB_TSV ausente)");
        panic!("SEM PROVA: variáveis ausentes");
    };
    let casos: Vec<String> = std::env::var("LASTRO_G4B_CASOS").unwrap_or_else(|_| "p1,p2,p4".into()).split(',').map(|s| s.trim().to_string()).collect();
    let calib = le_tsv_calib(&calib_p);
    let c = ConjuntoGguf::abrir(&gguf).expect("SEM PROVA: abrir o Groot");
    let p = ParamsQwen35Moe::de_conjunto(&c).expect("parâmetros");
    let dims = DimsAtn {
        n_head: p.head_count as usize,
        n_kv: p.head_count_kv as usize,
        head: p.key_length as usize,
        n_rot: p.rope_dimension_count as usize,
        rope_base: p.rope_freq_base as f32,
        sections: [p.rope_dimension_sections[0] as usize, p.rope_dimension_sections[1] as usize, p.rope_dimension_sections[2] as usize, p.rope_dimension_sections[3] as usize],
        eps: p.rms_eps as f32,
        max_len: MAX_LEN_VEREDITO,
        formato: FormatoKv::F32,
    };
    assert_eq!((dims.n_head, dims.n_kv, dims.head, dims.n_rot, dims.sections), (NH, NKV, HD, NROT, SECOES), "SEM PROVA: dimensões do GGUF diferentes das do critério");
    let pool = Pool::new(4);
    let mut rasc = AtnRascunho::novo(&s, dims).unwrap_or_else(|e| falha_gpu(&format!("rascunho: {e}")));
    let mut medidas: Vec<Medida> = Vec::new();
    let t0 = std::time::Instant::now();
    let mut sem_prova: Vec<String> = Vec::new();
    for caso in &casos {
        let Some(dir) = dump_dir(caso).filter(|d| d.join("ids.txt").exists()) else {
            sem_prova.push(format!("dump de {caso} ausente"));
            continue;
        };
        let passos = tokens_por_passo(&dir).expect("ids.txt");
        let ntot: usize = passos.iter().sum();
        // floats do est.bin: por passo, K e V acumulados (posições até o fim do passo)
        let mut acum = 0usize;
        let rec_est: Vec<usize> = passos.iter().map(|&n| {
            acum += n;
            2 * acum * KVD
        }).collect();
        for il in 0..p.camadas_sem_mtp() as usize {
            if p.camada_recorrente(il as u32).expect("camada_recorrente") {
                continue;
            }
            let ph = carrega_pesos(&c, il);
            let tok = match std::fs::read(raiz.join(caso).join(format!("L{il:02}.tok.bin"))) {
                Ok(b) => f32s_le(&b),
                Err(e) => {
                    sem_prova.push(format!("{caso} L{il}: tok.bin: {e}"));
                    continue;
                }
            };
            let est = match std::fs::read(raiz.join(caso).join(format!("L{il:02}.est.bin"))) {
                Ok(b) => f32s_le(&b),
                Err(e) => {
                    sem_prova.push(format!("{caso} L{il}: est.bin: {e}"));
                    continue;
                }
            };
            if tok.len() != ntot * REC_TOK || est.len() != rec_est.iter().sum::<usize>() || !finito(&tok) || !finito(&est) {
                sem_prova.push(format!("{caso} L{il}: referência com tamanho errado ou não finita"));
                continue;
            }
            let mut g = AtnGpu::novo(&s, dims, &PesosAtn { q_norm: &ph.q_norm, k_norm: &ph.k_norm }).unwrap_or_else(|e| falha_gpu(&format!("AtnGpu::novo: {e}")));
            let (mut t_glob, mut est_off) = (0usize, 0usize);
            for (st, &ntok) in passos.iter().enumerate() {
                let ref_dump = |nome: &str, total: usize| -> Option<Vec<f32>> {
                    match le_dump(&dir, &format!("s{st}-{nome}-{il}")) {
                        Ok((_, v)) if v.len() == total && finito(&v) => Some(v),
                        _ => None,
                    }
                };
                let (Some(d_out), Ok((d_res, linhas_res))) = (ref_dump("attn_output", ntok * D), dump_residual(&dir, st, il, ntok)) else {
                    sem_prova.push(format!("{caso} L{il} s{st}: dump ausente, de forma errada ou não finito"));
                    break;
                };
                for t in 0..ntok {
                    let r = &tok[t_glob * REC_TOK..(t_glob + 1) * REC_TOK];
                    let (x, r) = r.split_at(D);
                    let (qfull, r) = r.split_at(2 * QD);
                    let (kraw, r) = r.split_at(KVD);
                    let (vraw, r) = r.split_at(KVD);
                    let (qn_c, r) = r.split_at(QD);
                    let (kn_c, r) = r.split_at(KVD);
                    let (qr_c, r) = r.split_at(QD);
                    let (kr_c, r) = r.split_at(KVD);
                    let (att_c, r) = r.split_at(QD);
                    let (ap_c, r) = r.split_at(QD);
                    let (out_c, res_c) = r.split_at(D);
                    if g.posicoes() != t_glob {
                        falha_gpu(&format!("posição da GPU {} diferente da absoluta {t_glob}", g.posicoes()));
                    }
                    g.passo(&s, &mut rasc, qfull, kraw, vraw).unwrap_or_else(|e| falha_gpu(&format!("passo na GPU: {e}")));
                    let sd = rasc.le_saidas(&s).unwrap_or_else(|e| falha_gpu(&format!("saídas: {e}")));
                    let mut out_g = vec![0f32; D];
                    gemv_q8_0(&pool, &ph.wo, D, QD, &sd.att_porta, &mut out_g).expect("attn_output");
                    let res_g: Vec<f32> = x.iter().zip(&out_g).map(|(a, b)| a + b).collect();
                    let mut anota = |op: &'static str, referencia: &'static str, a: &[f32], rf: &[f32]| {
                        let v = if finito(a) { l2_rel(a, rf) } else { f64::INFINITY };
                        medidas.push(Medida { caso: caso.clone(), il, op, referencia, passo: st, valor: v, limite: limite(&calib, il, op, referencia) });
                    };
                    anota("q_norm", "cpu", &sd.q_norm, qn_c);
                    anota("k_norm", "cpu", &sd.k_norm, kn_c);
                    anota("q_rope", "cpu", &sd.q_rope, qr_c);
                    anota("k_rope", "cpu", &sd.k_rope, kr_c);
                    anota("att", "cpu", &sd.att, att_c);
                    anota("att_porta", "cpu", &sd.att_porta, ap_c);
                    anota("attn_out", "cpu", &out_g, out_c);
                    anota("attn_out", "dump", &out_g, &d_out[t * D..(t + 1) * D]);
                    anota("attn_res", "cpu", &res_g, res_c);
                    if let Some(l) = linha_dump_residual(t, ntok, linhas_res) {
                        anota("attn_res", "dump", &res_g, &d_res[l * D..(l + 1) * D]);
                    }
                    t_glob += 1;
                }
                let e = &est[est_off..est_off + rec_est[st]];
                est_off += rec_est[st];
                let (k_c, v_c) = e.split_at(e.len() / 2);
                let (k_g, v_g) = g.le_kv(&s).unwrap_or_else(|e| falha_gpu(&format!("kv: {e}")));
                let mut anota = |op: &'static str, a: &[f32], rf: &[f32]| {
                    let v = if finito(a) { l2_rel(a, rf) } else { f64::INFINITY };
                    medidas.push(Medida { caso: caso.clone(), il, op, referencia: "cpu", passo: st, valor: v, limite: limite(&calib, il, op, "cpu") });
                };
                anota("k_cache", &k_g, k_c);
                anota("v_cache", &v_g, v_c);
            }
            eprintln!("{caso} L{il} feita ({:.0} s)", t0.elapsed().as_secs_f64());
        }
    }
    // tabela completa
    let mut tsv = String::from("caso\tcamada\tpasso\top\treferencia\tl2_rel\tlimite\tstatus\n");
    let mut acima: Vec<String> = Vec::new();
    for m in &medidas {
        let ok = m.valor <= m.limite;
        tsv.push_str(&format!("{}\t{}\t{}\t{}\t{}\t{:.6e}\t{:.6e}\t{}\n", m.caso, m.il, m.passo, m.op, m.referencia, m.valor, m.limite, if ok { "ok" } else { "ACIMA" }));
        if !ok {
            acima.push(format!("{} L{} s{} {} contra {}: {:.3e} > {:.3e}", m.caso, m.il, m.passo, m.op, m.referencia, m.valor, m.limite));
        }
    }
    if let Some(sai) = std::env::var_os("LASTRO_G4B_SAIDA") {
        std::fs::write(sai, &tsv).expect("gravar a tabela");
    }
    let mut razao: BTreeMap<(&str, &str), f64> = BTreeMap::new();
    for m in &medidas {
        let e = razao.entry((m.op, m.referencia)).or_insert(0.0);
        *e = e.max(m.valor / m.limite);
    }
    for ((op, r), v) in &razao {
        println!("RAZAO-MAX {op} contra {r}: {v:.3} do limite");
    }
    println!("medidas: {}; acima do limite: {}; tempo {:.0} s", medidas.len(), acima.len(), t0.elapsed().as_secs_f64());
    if !sem_prova.is_empty() {
        println!("VEREDITO: SEM PROVA");
        for m in &sem_prova {
            println!("SEM-PROVA {m}");
        }
        panic!("SEM PROVA: {} problema(s) de insumo", sem_prova.len());
    }
    // com os casos padrão (p1, p2, p4) o total é fixo (10.908); outro total = insumo incompleto
    if casos == ["p1", "p2", "p4"] && medidas.len() != MEDIDAS_ESPERADAS {
        println!("VEREDITO: SEM PROVA (medidas {} em vez de {MEDIDAS_ESPERADAS})", medidas.len());
        panic!("SEM PROVA: contagem de medidas {} diferente de {MEDIDAS_ESPERADAS}", medidas.len());
    }
    if medidas.is_empty() {
        println!("VEREDITO: SEM PROVA (nenhuma medida)");
        panic!("SEM PROVA: nenhuma medida");
    }
    if !acima.is_empty() {
        println!("VEREDITO: REPROVA");
        for a in acima.iter().take(40) {
            println!("ACIMA {a}");
        }
        panic!("REPROVA: {} medida(s) acima do limite", acima.len());
    }
    println!("VEREDITO: PASSA");
}

// -------------------------------------------------------------------------------------------------------------------------------
// Proxy em CPU da GPU (somas em árvore, softmax online de uma fatia, exp com erro de 2 ulp) contra as referências gravadas

/// Soma por pares em F32 (uma árvore balanceada, a forma de uma redução de warp), no lugar da ordem do compilador, que não é fixada.
fn soma_pares(v: &[f32]) -> f32 {
    match v.len() {
        0 => 0.0,
        1 => v[0],
        n => soma_pares(&v[..n / 2]) + soma_pares(&v[n / 2..]),
    }
}

/// `exp` com erro relativo de `ulps` unidades de 2^-23 (sinal alternando por índice): modela a imprecisão do `exp` da GPU.
fn exp_gpu(x: f32, i: usize, ulps: f32) -> f32 {
    let sinal = if i % 2 == 0 { 1.0 } else { -1.0 };
    x.exp() * (1.0 + sinal * ulps * f32::EPSILON)
}

/// Núcleo em F32 com as fórmulas e as somas do kernel: normas com a soma dos quadrados em árvore e divisão IEEE, RoPE sem FMA, atenção de UMA fatia
/// de 64 posições (como `atn_split` com `len <= 64`: pontuação por soma em árvore sobre as 256 dimensões, `exp` do softmax online, soma das posições
/// em árvore de 64 linhas com zeros nas posições mascaradas, divisão final por `l`). Só vale com até 64 posições (p1, p2 e p4 têm no máximo 57).
fn proxy_nucleo(p_qn: &[f32], p_kn: &[f32], eps: f32, tab: &[f32], qfull: &[f32], kraw: &[f32], vraw: &[f32], kv: &mut KvF32, ulps: f32) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let meio = NROT / 2;
    let norma = |x: &[f32], w: &[f32]| -> Vec<f32> {
        let q: Vec<f32> = x.iter().map(|v| v * v).collect();
        let r = 1.0 / (soma_pares(&q) / HD as f32 + eps).sqrt();
        x.iter().zip(w).map(|(v, wi)| (v * r) * wi).collect()
    };
    let mut q = Vec::with_capacity(QD);
    let mut porta = Vec::with_capacity(QD);
    for h in 0..NH {
        q.extend(norma(&qfull[h * HD * 2..h * HD * 2 + HD], p_qn));
        porta.extend_from_slice(&qfull[h * HD * 2 + HD..(h + 1) * HD * 2]);
    }
    let mut k = Vec::with_capacity(KVD);
    for h in 0..NKV {
        k.extend(norma(&kraw[h * HD..(h + 1) * HD], p_kn));
    }
    let rot = |cab: &mut [f32]| {
        for ic in 0..meio {
            let (c, s) = (tab[ic], tab[meio + ic]);
            let (x0, x1) = (cab[ic], cab[ic + meio]);
            cab[ic] = x0 * c - x1 * s;
            cab[ic + meio] = x0 * s + x1 * c;
        }
    };
    q.chunks_mut(HD).for_each(rot);
    k.chunks_mut(HD).for_each(rot);
    kv.kc.extend_from_slice(&k);
    kv.vc.extend_from_slice(vraw);
    let nt = kv.kc.len() / KVD;
    assert!(nt <= 64, "o proxy só modela uma fatia de 64 posições");
    let escala = 1.0f32 / (HD as f32).sqrt();
    let mut att = vec![0f32; QD];
    for h in 0..NH {
        let hk = h / (NH / NKV);
        let qh = &q[h * HD..(h + 1) * HD];
        let mut sc = vec![f32::NEG_INFINITY; 64];
        for t in 0..nt {
            let prod: Vec<f32> = kv.kc[t * KVD + hk * HD..t * KVD + (hk + 1) * HD].iter().zip(qh).map(|(a, b)| a * b).collect();
            sc[t] = soma_pares(&prod) * escala;
        }
        let m = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let p: Vec<f32> = sc.iter().enumerate().map(|(i, s)| if s.is_finite() { exp_gpu(s - m, i, ulps) } else { 0.0 }).collect();
        let l = soma_pares(&p).max(1e-30);
        for i in 0..HD {
            let col: Vec<f32> = (0..64).map(|t| if t < nt { p[t] * kv.vc[t * KVD + hk * HD + i] } else { 0.0 }).collect();
            att[h * HD + i] = soma_pares(&col) / l;
        }
    }
    let ap: Vec<f32> = att.iter().zip(&porta).enumerate().map(|(i, (a, g))| a * (1.0 / (1.0 + exp_gpu(-g, i, ulps)))).collect();
    (q, k, att, ap)
}

/// Proxy em CPU da GPU: o núcleo em F32 com somas em árvore e `exp` com erro de 2 ulp, alimentado com as entradas gravadas, contra as saídas do CPU
/// gravadas, com os limites do critério (C). Mostra, antes da janela, quanto do limite uma mudança de ordem de soma e a imprecisão do `exp`
/// consomem. Pula sem as variáveis. É diagnóstico do critério, não do kernel (a ordem real da árvore da GPU é do compilador).
#[test]
fn proxy_f32_com_somas_em_arvore_cabe_nos_limites_c() {
    let gguf = std::env::var_os("GROOT_GGUF").map(PathBuf::from).filter(|p| p.exists());
    let raiz = std::env::var_os("LASTRO_G4B_REF").map(PathBuf::from);
    let calib_p = std::env::var_os("LASTRO_G4B_CALIB_TSV").map(PathBuf::from);
    let (Some(gguf), Some(raiz), Some(calib_p)) = (gguf, raiz, calib_p) else {
        assert!(!exige(), "LASTRO_EXIGE_MODELOS=1 e variáveis ausentes");
        eprintln!("IGNORADO: GROOT_GGUF, LASTRO_G4B_REF ou LASTRO_G4B_CALIB_TSV ausente");
        return;
    };
    let calib = le_tsv_calib(&calib_p);
    let c = ConjuntoGguf::abrir(&gguf).expect("abrir o Groot");
    let p = ParamsQwen35Moe::de_conjunto(&c).expect("parâmetros");
    let (eps, base) = (p.rms_eps as f32, p.rope_freq_base as f32);
    let mut pior: BTreeMap<&str, f64> = BTreeMap::new();
    for caso in ["p1", "p2"] {
        let dir = dump_dir(caso).expect("dump");
        let ntot: usize = tokens_por_passo(&dir).expect("ids").iter().sum();
        for il in (0..p.camadas_sem_mtp() as usize).filter(|&il| !p.camada_recorrente(il as u32).unwrap()) {
            let n = |s: &str| format!("blk.{il}.{s}");
            let (qn, kn) = (f32_tensor(&c, &n("attn_q_norm.weight"), &[HD as u64]), f32_tensor(&c, &n("attn_k_norm.weight"), &[HD as u64]));
            let tok = f32s_le(&std::fs::read(raiz.join(caso).join(format!("L{il:02}.tok.bin"))).expect("tok.bin"));
            assert_eq!(tok.len(), ntot * REC_TOK);
            for ulps in [0.0f32, 2.0] {
                let mut kv = KvF32::default();
                for t in 0..ntot {
                    let r = &tok[t * REC_TOK..(t + 1) * REC_TOK];
                    let (_x, r) = r.split_at(D);
                    let (qfull, r) = r.split_at(2 * QD);
                    let (kraw, r) = r.split_at(KVD);
                    let (vraw, r) = r.split_at(KVD);
                    let (_qn_c, r) = r.split_at(QD);
                    let (_kn_c, r) = r.split_at(KVD);
                    let (qr_c, r) = r.split_at(QD);
                    let (_kr_c, r) = r.split_at(KVD);
                    let (att_c, r) = r.split_at(QD);
                    let (ap_c, _) = r.split_at(QD);
                    let tab = rope_tabela(t, base, NROT, SECOES);
                    let (q, _k, att, ap) = proxy_nucleo(&qn, &kn, eps, &tab, qfull, kraw, vraw, &mut kv, ulps);
                    for (op, a, rf) in [("q_rope", &q, qr_c), ("att", &att, att_c), ("att_porta", &ap, ap_c)] {
                        let e = pior.entry(op).or_insert(0.0);
                        *e = e.max(l2_rel(a, rf) / limite(&calib, il, op, "cpu"));
                    }
                }
            }
        }
    }
    eprintln!("PROXY GPU (somas em árvore, exp com 2 ulp): razão máxima erro/limite {pior:?}");
    for (op, v) in &pior {
        assert!(*v <= 1.0, "{op}: o proxy em árvore já consome {v:.3} do limite C");
    }
}
