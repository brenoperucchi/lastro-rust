//! G4d1: CAMADA completa do Qwen3.5 na GPU (`moe_rt::camada_gpu`: norma, mixer GDN ou atenção, residual, norma, MoE, residual), camada a camada nas 40
//! camadas do Groot, com a ENTRADA tirada do dump do llama.cpp (teacher forcing, sem cascata entre camadas) e o estado (GDN, KV) da própria GPU
//! acumulando nos 5 passos, contra (C) o CPU F32 de `qwen35::Camada::forward_token_traco` (mesma entrada) e (D) o dump. Critério:
//! `qual-runs/G4D-FORWARD-GPU-20261115/CRITERIO.md`.
//!
//! Papéis (todos se declaram ignorados sem as variáveis; `LASTRO_EXIGE_MODELOS=1` vira falha):
//! 1. `g4d1_gera_referencia_cpu` (CPU, SEM GPU, `#[ignore]`): para cada camada e cada token de p1, p2 ou p4 roda `forward_token_traco` (F32) com a
//!    entrada do dump e grava em `LASTRO_G4D1_REF/<caso>/L<il>.tok.bin` a ENTRADA (byte a byte), `attn_residual`, probabilidades e top-8 do roteador,
//!    `l_out` e a marca CPU-dump; em `L<il>.est.bin` o estado final do caso (GDN: convolução e recorrente; atenção: K e V). Em p1 e p2 grava a
//!    calibração (`LASTRO_G4D1_CALIB`): erro do CPU contra um oráculo f64 da camada inteira (projeções Q8_0 dequantizadas, norma, mixer, residual,
//!    MoE, tudo em f64, com os ids de experts do CPU) e contra o dump. Em p4 NÃO calcula comparação.
//! 2. `gpu_camada_a_camada` (GPU, `#[ignore]`, só com `LASTRO_GPU_TESTES=1`): o veredito.
//! 3. `gpu_camada_erros_e_determinismo` (GPU, `#[ignore]`): recusas, camada inutilizada depois do erro, `reset`, bits iguais em duas passagens.
//! Os testes sem prefixo `gpu_` e sem `#[ignore]` rodam em CPU sempre.
use moe_rt::atn_gpu::{rope_tabela, DimsAtn, PesosAtn};
use moe_rt::cache_experts::*;
use moe_rt::cache_sim::Fase;
use moe_rt::camada_gpu::{CamadaGpu, CamadaRascunho, DimsCamada, DimsMixer, ErroCamadaGpu, PesosCamada, PesosMixer};
use moe_rt::gdn_gpu::{DimsGdn, PesosGdn};
use moe_rt::gguf::{ConjuntoGguf, ParamsQwen35Moe};
use moe_rt::moe_gpu::{DimsMoe, PesosMoe};
use moe_rt::orcamento_g4::FormatoKv;
use moe_rt::pool::Pool;
use moe_rt::quant::{bytes_linha_q8_0, dequantiza_linha_q8_0, f32_de_bytes};
use moe_rt::qwen35::{Camada, Estado, Traco};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

const D: usize = 2048;
const NV: usize = 32;
const NK: usize = 16;
const HEAD: usize = 128;
const DI: usize = NV * HEAD;
const C: usize = DI + 2 * NK * HEAD;
const DCONV: usize = 4;
const NH: usize = 16;
const NKV: usize = 2;
const HD: usize = 256;
const QD: usize = NH * HD;
const KVD: usize = NKV * HD;
const NROT: usize = 64;
const SECOES: [usize; 4] = [11, 11, 10, 0];
const NE: usize = 128;
const NU: usize = 8;
const NFF: usize = 512;
const NSH: usize = 512;
const NCAM: usize = 40;
/// Posições do KV da GPU por camada de atenção (múltiplo de 64; o maior caso, p2, tem 53 + 4 = 57).
const MAX_LEN: usize = 64;
/// Tokens por camada nos três casos (5+4, 53+4, 37+4) e tokens-camada (40 camadas).
const TOKENS_POR_CAMADA: usize = 9 + 57 + 41;
const TOKENS_CAMADA: usize = NCAM * TOKENS_POR_CAMADA;
/// Tokens-camada com linha no dump: a camada 39 só tem o último token do passo 0 de cada caso (o llama.cpp corta o prefill antes da FFN).
const TOKENS_COM_DUMP: usize = TOKENS_CAMADA - ((5 - 1) + (53 - 1) + (37 - 1));
/// Contra o CPU: `attn_residual`, `l_out` e `topk_ids` em todo token-camada; contra o dump, as mesmas três onde há linha; mais 2 medidas de
/// estado final por (caso, camada) contra o CPU.
const MEDIDAS_ESPERADAS: usize = 3 * TOKENS_CAMADA + 3 * TOKENS_COM_DUMP + 2 * 3 * NCAM;
/// Registro por token: entrada, `attn_residual`, probabilidades, ids (f32), `l_out`, marca CPU-dump.
const REC: usize = D + D + NE + NU + D + 1;

/// Piso do limite (L2 relativo): o mesmo de G2d, G4a, G4b e G4c.
const ATOL: f64 = 1e-6;
/// Fator sobre a calibração CPU contra o dump (o mesmo de G2d, G4a, G4b e G4c).
const K_D: f64 = 2.0;
/// Fator sobre a calibração CPU contra o oráculo f64 (o mesmo de G4a, G4b e G4c).
const K_C: f64 = 8.0;

// -------------------------------------------------------------------------------------------------------------------------------
// Entradas

fn exige() -> bool {
    std::env::var("LASTRO_EXIGE_MODELOS").as_deref() == Ok("1")
}

fn home_testes() -> PathBuf {
    std::env::var_os("LASTRO_TESTES_DIR").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(".cache/lastro-testes"))
}

fn dump_dir(caso: &str) -> PathBuf {
    std::env::var_os(format!("G1_DUMP_{}", caso.to_uppercase())).map(PathBuf::from).unwrap_or_else(|| home_testes().join(format!("g1-{caso}")))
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

fn tokens_por_passo(dir: &Path) -> Result<Vec<usize>, String> {
    let txt = std::fs::read_to_string(dir.join("ids.txt")).map_err(|e| format!("ids.txt: {e}"))?;
    let n = txt.lines().find_map(|l| l.strip_prefix("prompt_ids:")).map(|r| r.split_whitespace().count()).ok_or("ids.txt sem prompt_ids")?;
    if n == 0 {
        return Err("prompt vazio".into());
    }
    Ok(vec![n, 1, 1, 1, 1])
}

/// A entrada da camada `il` no passo `s`: o embedding do passo (camada 0) ou o `l_out` da camada anterior.
fn entrada(dir: &Path, s: usize, il: usize) -> Result<Vec<f32>, String> {
    let nome = if il == 0 { format!("s{s}-model.input_embed") } else { format!("s{s}-l_out-{}", il - 1) };
    let (ne, v) = le_dump(dir, &nome)?;
    if ne[0] != D || v.len() != D * ne[1] || !finito(&v) {
        return Err(format!("{nome}: forma {ne:?} ou valor não finito"));
    }
    Ok(v)
}

/// Linha do dump que corresponde ao token `t` de um passo de `ntok` tokens, quando o dump tem `linhas` linhas: na última camada o prefill do
/// llama.cpp corta para o último token ANTES da FFN (`linhas == 1 < ntok`); nas outras o dump tem uma linha por token.
fn linha_dump(t: usize, ntok: usize, linhas: usize) -> Option<usize> {
    (t + linhas >= ntok).then(|| t + linhas - ntok)
}

/// O que o dump tem da camada num passo.
struct DumpCamada {
    linhas: usize,
    attn_res: Vec<f32>,
    topk: Vec<f32>,
    l_out: Vec<f32>,
}

fn dump_camada(dir: &Path, s: usize, il: usize, ntok: usize) -> Result<DumpCamada, String> {
    let pega = |nome: &str, larg: usize| -> Result<(usize, Vec<f32>), String> {
        let (ne, v) = le_dump(dir, &format!("s{s}-{nome}-{il}"))?;
        if ne[0] != larg || v.len() != larg * ne[1] || !(ne[1] == ntok || ne[1] == 1) {
            return Err(format!("s{s}-{nome}-{il}: forma {ne:?} para {ntok} tokens"));
        }
        Ok((ne[1], v))
    };
    let (la, attn_res) = pega("attn_residual", D)?;
    let (lt, topk) = pega("ffn_moe_topk", NU)?;
    let (ll, l_out) = pega("l_out", D)?;
    if la != lt || la != ll {
        return Err(format!("s{s}-*-{il}: linhas diferentes entre attn_residual ({la}), ffn_moe_topk ({lt}) e l_out ({ll})"));
    }
    if !finito(&attn_res) || !finito(&l_out) || topk.iter().any(|v| *v < 0.0 || *v >= NE as f32 || v.fract() != 0.0) {
        return Err(format!("s{s}-*-{il}: dump não finito ou com id de expert inválido"));
    }
    Ok(DumpCamada { linhas: la, attn_res, topk, l_out })
}

fn f32s_le(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn grava_f32(f: &mut impl Write, v: &[f32]) {
    for x in v {
        f.write_all(&x.to_le_bytes()).expect("gravar");
    }
}

fn bits(a: &[f32]) -> Vec<u32> {
    a.iter().map(|v| v.to_bits()).collect()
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

/// Erro absoluto máximo; infinito se algum lado não é finito.
fn abs_max(a: &[f32], r: &[f32]) -> f64 {
    assert_eq!(a.len(), r.len());
    if !finito(a) || !finito(r) {
        return f64::INFINITY;
    }
    a.iter().zip(r).map(|(&x, &y)| (x as f64 - y as f64).abs()).fold(0.0, f64::max)
}

// -------------------------------------------------------------------------------------------------------------------------------
// Pesos

fn f32_tensor(c: &ConjuntoGguf, nome: &str, dims: &[u64]) -> Vec<f32> {
    let t = c.tensor(nome).unwrap_or_else(|| panic!("tensor ausente: {nome}"));
    assert_eq!(t.dims, dims, "{nome}: dims");
    f32_de_bytes(t.tipo, &c.ler_tensor_bytes(nome).unwrap_or_else(|e| panic!("{nome}: {e}"))).unwrap_or_else(|e| panic!("{nome}: {e}"))
}

fn q8_bytes(c: &ConjuntoGguf, nome: &str, dims: &[usize]) -> Vec<u8> {
    let t = c.tensor(nome).unwrap_or_else(|| panic!("tensor ausente: {nome}"));
    let esp: Vec<u64> = dims.iter().map(|&v| v as u64).collect();
    assert_eq!((t.tipo.0, t.dims.clone()), (8, esp), "{nome}: esperado Q8_0 {dims:?}");
    let b = c.ler_tensor_bytes(nome).unwrap_or_else(|e| panic!("{nome}: {e}"));
    let linhas: usize = dims[1..].iter().product();
    assert_eq!(b.len(), bytes_linha_q8_0(dims[0]).unwrap() * linhas, "{nome}: bytes");
    b
}

enum MixerHost {
    Gdn { qkv: Vec<u8>, gate: Vec<u8>, ssm_out: Vec<u8>, alpha: Vec<f32>, beta: Vec<f32>, conv1d: Vec<f32>, dt_bias: Vec<f32>, ssm_a: Vec<f32>, norm: Vec<f32> },
    Atn { q: Vec<u8>, k: Vec<u8>, v: Vec<u8>, o: Vec<u8>, q_norm: Vec<f32>, k_norm: Vec<f32> },
}

struct PesosHost {
    attn_norm: Vec<f32>,
    post_norm: Vec<f32>,
    mixer: MixerHost,
    router: Vec<f32>,
    porta: Vec<f32>,
    gate_sh: Vec<u8>,
    up_sh: Vec<u8>,
    down_sh: Vec<u8>,
}

impl PesosHost {
    fn carrega(c: &ConjuntoGguf, il: usize, gdn: bool) -> Self {
        let n = |s: &str| format!("blk.{il}.{s}");
        let mixer = if gdn {
            MixerHost::Gdn {
                qkv: q8_bytes(c, &n("attn_qkv.weight"), &[D, C]),
                gate: q8_bytes(c, &n("attn_gate.weight"), &[D, DI]),
                ssm_out: q8_bytes(c, &n("ssm_out.weight"), &[DI, D]),
                alpha: f32_tensor(c, &n("ssm_alpha.weight"), &[D as u64, NV as u64]),
                beta: f32_tensor(c, &n("ssm_beta.weight"), &[D as u64, NV as u64]),
                conv1d: f32_tensor(c, &n("ssm_conv1d.weight"), &[DCONV as u64, C as u64]),
                dt_bias: f32_tensor(c, &n("ssm_dt.bias"), &[NV as u64]),
                ssm_a: f32_tensor(c, &n("ssm_a"), &[NV as u64]),
                norm: f32_tensor(c, &n("ssm_norm.weight"), &[HEAD as u64]),
            }
        } else {
            MixerHost::Atn {
                q: q8_bytes(c, &n("attn_q.weight"), &[D, 2 * QD]),
                k: q8_bytes(c, &n("attn_k.weight"), &[D, KVD]),
                v: q8_bytes(c, &n("attn_v.weight"), &[D, KVD]),
                o: q8_bytes(c, &n("attn_output.weight"), &[QD, D]),
                q_norm: f32_tensor(c, &n("attn_q_norm.weight"), &[HD as u64]),
                k_norm: f32_tensor(c, &n("attn_k_norm.weight"), &[HD as u64]),
            }
        };
        PesosHost {
            attn_norm: f32_tensor(c, &n("attn_norm.weight"), &[D as u64]),
            post_norm: f32_tensor(c, &n("post_attention_norm.weight"), &[D as u64]),
            mixer,
            router: f32_tensor(c, &n("ffn_gate_inp.weight"), &[D as u64, NE as u64]),
            porta: f32_tensor(c, &n("ffn_gate_inp_shexp.weight"), &[D as u64]),
            gate_sh: q8_bytes(c, &n("ffn_gate_shexp.weight"), &[D, NSH]),
            up_sh: q8_bytes(c, &n("ffn_up_shexp.weight"), &[D, NSH]),
            down_sh: q8_bytes(c, &n("ffn_down_shexp.weight"), &[NSH, D]),
        }
    }

    fn pesos(&self) -> PesosCamada<'_> {
        let mixer = match &self.mixer {
            MixerHost::Gdn { qkv, gate, ssm_out, alpha, beta, conv1d, dt_bias, ssm_a, norm } => PesosMixer::Gdn {
                qkv,
                gate,
                ssm_out,
                alpha,
                beta,
                nucleo: PesosGdn { conv1d, dt_bias, ssm_a, norm },
            },
            MixerHost::Atn { q, k, v, o, q_norm, k_norm } => PesosMixer::Atn { q, k, v, o, nucleo: PesosAtn { q_norm, k_norm } },
        };
        PesosCamada { attn_norm: &self.attn_norm, post_norm: &self.post_norm, mixer, moe: PesosMoe { router: &self.router, gate_inp_shexp: &self.porta, gate_shexp: &self.gate_sh, up_shexp: &self.up_sh, down_shexp: &self.down_sh } }
    }
}

struct Exps {
    gate: Vec<u8>,
    up: Vec<u8>,
    down: Vec<u8>,
}

fn carrega_exps(c: &ConjuntoGguf, il: usize) -> Exps {
    let n = |s: &str| format!("blk.{il}.{s}");
    Exps {
        gate: q8_bytes(c, &n("ffn_gate_exps.weight"), &[D, NFF, NE]),
        up: q8_bytes(c, &n("ffn_up_exps.weight"), &[D, NFF, NE]),
        down: q8_bytes(c, &n("ffn_down_exps.weight"), &[NFF, D, NE]),
    }
}

fn fatia_expert(b: &[u8], e: usize, linhas: usize, colunas: usize) -> &[u8] {
    let por = linhas * bytes_linha_q8_0(colunas).unwrap();
    &b[e * por..(e + 1) * por]
}

// -------------------------------------------------------------------------------------------------------------------------------
// Oráculo f64 da camada inteira (escrito aqui, independente do CPU e da GPU). As projeções Q8_0 são dequantizadas (exato em f32) e somadas em f64;
// os ids de experts são os do CPU (isolam o arredondamento F32 das contas do salto discreto do top-8).

/// Produto Q8_0 x f64.
fn gemv_q8_f64(bytes: &[u8], linhas: usize, colunas: usize, x: &[f64]) -> Vec<f64> {
    let por = bytes_linha_q8_0(colunas).unwrap();
    (0..linhas)
        .map(|r| {
            let w = dequantiza_linha_q8_0(&bytes[r * por..(r + 1) * por], colunas).unwrap();
            w.iter().zip(x).map(|(&a, &b)| a as f64 * b).sum()
        })
        .collect()
}

fn matvec_f32_f64(w: &[f32], linhas: usize, colunas: usize, x: &[f64]) -> Vec<f64> {
    (0..linhas).map(|r| w[r * colunas..(r + 1) * colunas].iter().zip(x).map(|(&a, &b)| a as f64 * b).sum()).collect()
}

fn rms_f64(x: &[f64], w: &[f32], eps: f32) -> Vec<f64> {
    let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let r = 1.0 / (ms + eps as f64).sqrt();
    x.iter().zip(w).map(|(v, &wi)| v * r * wi as f64).collect()
}

fn silu64(v: f64) -> f64 {
    v / (1.0 + (-v).exp())
}

struct EstadoGdn64 {
    conv: Vec<f64>,
    ssm: Vec<f64>,
}

#[derive(Default)]
struct KvF64 {
    kc: Vec<f64>,
    vc: Vec<f64>,
}

enum EstadoOraculo {
    Gdn(EstadoGdn64),
    Atn(KvF64),
}

impl EstadoOraculo {
    fn novo(gdn: bool) -> Self {
        if gdn {
            EstadoOraculo::Gdn(EstadoGdn64 { conv: vec![0.0; C * (DCONV - 1)], ssm: vec![0.0; NV * HEAD * HEAD] })
        } else {
            EstadoOraculo::Atn(KvF64::default())
        }
    }
}

/// O núcleo GDN em f64 (a fórmula de `qwen35.rs::Camada::gdn`), das projeções `qkv`, `z`, `alpha`, `beta` (f64) até `gn` (entrada de `ssm_out`).
#[allow(clippy::too_many_arguments)]
fn gdn_f64(st: &mut EstadoGdn64, dt_bias: &[f32], ssm_a: &[f32], conv1d: &[f32], norm: &[f32], eps: f32, qkv: &[f64], z: &[f64], alpha: &[f64], beta: &[f64]) -> Vec<f64> {
    let eps = eps as f64;
    let ds = DCONV - 1;
    let gate: Vec<f64> = (0..NV)
        .map(|h| {
            let x = alpha[h] + dt_bias[h] as f64;
            (if x > 20.0 { x } else { x.exp().ln_1p() }) * ssm_a[h] as f64
        })
        .collect();
    let bsig: Vec<f64> = beta.iter().map(|&b| 1.0 / (1.0 + (-b).exp())).collect();
    let mut cs = vec![0f64; C];
    for c in 0..C {
        let est = &mut st.conv[c * ds..(c + 1) * ds];
        let w = &conv1d[c * DCONV..(c + 1) * DCONV];
        let mut s = 0f64;
        for i in 0..ds {
            s += est[i] * w[i] as f64;
        }
        s += qkv[c] * w[ds] as f64;
        cs[c] = silu64(s);
        est.copy_within(1.., 0);
        est[ds - 1] = qkv[c];
    }
    let l2 = |x: &[f64]| -> Vec<f64> {
        let r = 1.0 / (x.iter().map(|v| v * v).sum::<f64>() + eps).sqrt();
        x.iter().map(|v| v * r).collect()
    };
    let nk = NK * HEAD;
    let qs: Vec<Vec<f64>> = (0..NK).map(|h| l2(&cs[h * HEAD..(h + 1) * HEAD])).collect();
    let ks: Vec<Vec<f64>> = (0..NK).map(|h| l2(&cs[nk + h * HEAD..nk + (h + 1) * HEAD])).collect();
    let escala = 1.0 / (HEAD as f64).sqrt();
    let mut gdn_out = vec![0f64; DI];
    for h in 0..NV {
        let (q, k) = (&qs[h % NK], &ks[h % NK]);
        let v = &cs[2 * nk + h * HEAD..2 * nk + (h + 1) * HEAD];
        let est = &mut st.ssm[h * HEAD * HEAD..(h + 1) * HEAD * HEAD];
        let eg = gate[h].exp();
        est.iter_mut().for_each(|s| *s *= eg);
        for j in 0..HEAD {
            let linha = &mut est[j * HEAD..(j + 1) * HEAD];
            let kd: f64 = linha.iter().zip(k).map(|(a, b)| a * b).sum();
            let delta = (v[j] - kd) * bsig[h];
            for i in 0..HEAD {
                linha[i] += k[i] * delta;
            }
            gdn_out[h * HEAD + j] = linha.iter().zip(q).map(|(a, b)| a * b).sum::<f64>() * escala;
        }
    }
    let mut gn = vec![0f64; DI];
    for h in 0..NV {
        let x = &gdn_out[h * HEAD..(h + 1) * HEAD];
        let r = 1.0 / (x.iter().map(|v| v * v).sum::<f64>() / HEAD as f64 + eps).sqrt();
        for j in 0..HEAD {
            gn[h * HEAD + j] = x[j] * r * norm[j] as f64 * silu64(z[h * HEAD + j]);
        }
    }
    gn
}

/// O núcleo da atenção em f64 (norma por cabeça, IMRoPE com a MESMA tabela F32 promovida, cache, GQA, porta), de `qfull`, `kraw`, `vraw` (f64)
/// até `att_porta` (entrada de `attn_output`).
fn atn_f64(kv: &mut KvF64, q_norm: &[f32], k_norm: &[f32], eps: f32, tab: &[f32], qfull: &[f64], kraw: &[f64], vraw: &[f64]) -> Vec<f64> {
    let meio = NROT / 2;
    let eps = eps as f64;
    let norma = |x: &[f64], w: &[f32]| -> Vec<f64> {
        let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
        let r = 1.0 / (ms + eps).sqrt();
        x.iter().zip(w).map(|(&v, &wi)| v * r * wi as f64).collect()
    };
    let mut qn = Vec::with_capacity(QD);
    let mut porta = Vec::with_capacity(QD);
    for h in 0..NH {
        let src = &qfull[h * HD * 2..(h + 1) * HD * 2];
        qn.extend(norma(&src[..HD], q_norm));
        porta.extend_from_slice(&src[HD..]);
    }
    let mut kn = Vec::with_capacity(KVD);
    for h in 0..NKV {
        kn.extend(norma(&kraw[h * HD..(h + 1) * HD], k_norm));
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
    let (qr, kr) = (rot(&qn), rot(&kn));
    kv.kc.extend_from_slice(&kr);
    kv.vc.extend_from_slice(vraw);
    let nt = kv.kc.len() / KVD;
    let escala = 1.0 / (HD as f64).sqrt();
    let mut att = vec![0f64; QD];
    for h in 0..NH {
        let hk = h / (NH / NKV);
        let qh = &qr[h * HD..(h + 1) * HD];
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
    att.iter().zip(&porta).map(|(a, g)| a * (1.0 / (1.0 + (-g).exp()))).collect()
}

struct SaidaOraculo {
    attn_res: Vec<f64>,
    probs: Vec<f64>,
    l_out: Vec<f64>,
}

/// A camada inteira em f64 para um token: `x_in` (f32 do dump) até `l_out`, com o estado do oráculo e os ids de experts do CPU.
fn oraculo_camada(st: &mut EstadoOraculo, p: &PesosHost, e: &Exps, eps: f32, base: f32, pos: usize, x_in: &[f32], ids: &[usize]) -> SaidaOraculo {
    let x: Vec<f64> = x_in.iter().map(|&v| v as f64).collect();
    let xn = rms_f64(&x, &p.attn_norm, eps);
    let saida = match (&mut *st, &p.mixer) {
        (EstadoOraculo::Gdn(s), MixerHost::Gdn { qkv, gate, ssm_out, alpha, beta, conv1d, dt_bias, ssm_a, norm }) => {
            let (q, z) = (gemv_q8_f64(qkv, C, D, &xn), gemv_q8_f64(gate, DI, D, &xn));
            let (a, b) = (matvec_f32_f64(alpha, NV, D, &xn), matvec_f32_f64(beta, NV, D, &xn));
            let gn = gdn_f64(s, dt_bias, ssm_a, conv1d, norm, eps, &q, &z, &a, &b);
            gemv_q8_f64(ssm_out, D, DI, &gn)
        }
        (EstadoOraculo::Atn(kv), MixerHost::Atn { q, k, v, o, q_norm, k_norm }) => {
            let (qf, kr, vr) = (gemv_q8_f64(q, 2 * QD, D, &xn), gemv_q8_f64(k, KVD, D, &xn), gemv_q8_f64(v, KVD, D, &xn));
            let tab = rope_tabela(pos, base, NROT, SECOES);
            let ap = atn_f64(kv, q_norm, k_norm, eps, &tab, &qf, &kr, &vr);
            gemv_q8_f64(o, D, QD, &ap)
        }
        _ => panic!("estado do oráculo de outro tipo de camada"),
    };
    let x1: Vec<f64> = x.iter().zip(&saida).map(|(a, b)| a + b).collect();
    let xn2 = rms_f64(&x1, &p.post_norm, eps);
    // MoE
    let logits = matvec_f32_f64(&p.router, NE, D, &xn2);
    let mx = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let ex: Vec<f64> = logits.iter().map(|&l| (l - mx).exp()).collect();
    let z: f64 = ex.iter().sum();
    let probs: Vec<f64> = ex.iter().map(|v| v / z).collect();
    let soma: f64 = ids.iter().map(|&i| probs[i]).sum::<f64>().max(6.103515625e-5);
    let mut acc = vec![0f64; D];
    for &i in ids {
        let g = gemv_q8_f64(fatia_expert(&e.gate, i, NFF, D), NFF, D, &xn2);
        let u = gemv_q8_f64(fatia_expert(&e.up, i, NFF, D), NFF, D, &xn2);
        let h: Vec<f64> = g.iter().zip(&u).map(|(&a, &b)| silu64(a) * b).collect();
        let dn = gemv_q8_f64(fatia_expert(&e.down, i, D, NFF), D, NFF, &h);
        for k in 0..D {
            acc[k] += dn[k] * (probs[i] / soma);
        }
    }
    let g = gemv_q8_f64(&p.gate_sh, NSH, D, &xn2);
    let u = gemv_q8_f64(&p.up_sh, NSH, D, &xn2);
    let h: Vec<f64> = g.iter().zip(&u).map(|(&a, &b)| silu64(a) * b).collect();
    let sh = gemv_q8_f64(&p.down_sh, D, NSH, &h);
    let porta = 1.0 / (1.0 + (-p.porta.iter().zip(&xn2).map(|(&a, &b)| a as f64 * b).sum::<f64>()).exp());
    let l_out: Vec<f64> = (0..D).map(|k| x1[k] + (acc[k] + sh[k] * porta)).collect();
    SaidaOraculo { attn_res: x1, probs, l_out }
}

// -------------------------------------------------------------------------------------------------------------------------------
// Troca de conjunto de experts (regra do quase-empate do G2a com limite da calibração, como em G4c)

fn troca_de_conjunto(probs_cpu: &[f32], a: &[usize], b: &[usize], lim: f64) -> (usize, bool) {
    let (sa, sb): (BTreeSet<usize>, BTreeSet<usize>) = (a.iter().copied().collect(), b.iter().copied().collect());
    let troca: Vec<usize> = sa.symmetric_difference(&sb).copied().collect();
    if troca.is_empty() {
        return (0, true);
    }
    let mut ord = probs_cpu.to_vec();
    ord.sort_by(|x, y| y.partial_cmp(x).unwrap());
    let fronteira = (ord[NU - 1] as f64 + ord[NU] as f64) / 2.0;
    let legal = troca.iter().all(|&i| (probs_cpu[i] as f64 - fronteira).abs() <= lim);
    (troca.len() / 2, legal)
}

type CalibLida = BTreeMap<(usize, String, String), f64>;

fn le_tsv_calib(caminho: &Path) -> CalibLida {
    let txt = std::fs::read_to_string(caminho).unwrap_or_else(|e| panic!("SEM PROVA: calibração {}: {e}", caminho.display()));
    let mut m = BTreeMap::new();
    for l in txt.lines().skip(1).filter(|l| !l.trim().is_empty()) {
        let f: Vec<&str> = l.split('\t').collect();
        assert_eq!(f.len(), 4, "SEM PROVA: linha da calibração mal formada: {l}");
        m.insert((f[0].parse().expect("camada"), f[1].to_string(), f[2].to_string()), f[3].parse().expect("valor"));
    }
    m
}

/// Limite do critério para (camada, op, referência): `cpu` = fator sobre a calibração f64, `dump` = fator sobre a calibração contra o dump.
fn limite(calib: &CalibLida, il: usize, op: &str, referencia: &str) -> f64 {
    let (chave_ref, k) = if referencia == "cpu" { ("f64", K_C) } else { ("dump", K_D) };
    let c = *calib.get(&(il, op.to_string(), chave_ref.to_string())).unwrap_or_else(|| panic!("SEM PROVA: calibração sem ({il}, {op}, {chave_ref})"));
    ATOL.max(k * c)
}

/// Erro absoluto de probabilidade admitido para a regra do quase-empate: `max(ATOL, K_C * calibração do erro absoluto das probabilidades)`.
fn limite_prob_abs(calib: &CalibLida, il: usize) -> f64 {
    let c = *calib.get(&(il, "probs_abs".to_string(), "f64".to_string())).unwrap_or_else(|| panic!("SEM PROVA: calibração sem ({il}, probs_abs, f64)"));
    ATOL.max(K_C * c)
}

struct Medida {
    caso: String,
    il: usize,
    op: &'static str,
    referencia: &'static str,
    passo: usize,
    token: usize,
    valor: f64,
    limite: f64,
    /// Conjunto de experts diferente por quase-empate legal: medida registrada, fora do limite.
    troca: bool,
}

impl Medida {
    fn status(&self) -> &'static str {
        // NaN/Inf reprovam sempre, também numa troca legal (a dispensa vale só para valores finitos)
        if !self.valor.is_finite() {
            "ACIMA"
        } else if self.troca {
            "troca"
        } else if self.valor <= self.limite {
            "ok"
        } else {
            "ACIMA"
        }
    }
}

fn reprovadas(medidas: &[Medida]) -> Vec<String> {
    medidas
        .iter()
        .filter(|m| m.status() == "ACIMA")
        .map(|m| format!("{} L{} s{} t{} {} contra {}: {:.3e} > {:.3e}", m.caso, m.il, m.passo, m.token, m.op, m.referencia, m.valor, m.limite))
        .collect()
}

fn paralelo<R: Send>(n: usize, trabalhadores: usize, f: &(dyn Fn(usize) -> R + Sync)) -> Vec<R> {
    let prox = AtomicUsize::new(0);
    let saida: Mutex<Vec<(usize, R)>> = Mutex::new(Vec::new());
    std::thread::scope(|sc| {
        for _ in 0..trabalhadores.min(n).max(1) {
            sc.spawn(|| loop {
                let i = prox.fetch_add(1, Ordering::SeqCst);
                if i >= n {
                    break;
                }
                let r = f(i);
                saida.lock().unwrap().push((i, r));
            });
        }
    });
    let mut v = saida.into_inner().unwrap();
    v.sort_by_key(|(i, _)| *i);
    v.into_iter().map(|(_, r)| r).collect()
}

// -------------------------------------------------------------------------------------------------------------------------------
// (1) Gerador da referência CPU e da calibração (SEM GPU)

type Calib = BTreeMap<(usize, &'static str, &'static str), f64>;

fn atualiza(c: &mut Calib, il: usize, op: &'static str, referencia: &'static str, v: f64) {
    let e = c.entry((il, op, referencia)).or_insert(0.0);
    *e = e.max(v);
}

fn pega<'a>(tr: &'a Traco, nome: &str) -> &'a [f32] {
    &tr.iter().find(|(n, _)| *n == nome).unwrap_or_else(|| panic!("traço sem {nome}")).1
}

/// Camadas de atenção do Groot: `full_attention_interval` 4, a última de cada quatro (3, 7, ..., 39).
fn eh_gdn(il: usize) -> bool {
    (il + 1) % 4 != 0
}

/// Uma camada de um caso: grava `L<il>.tok.bin` e `L<il>.est.bin` e devolve a calibração (vazia em p4).
fn gera_camada(c: &ConjuntoGguf, p: &ParamsQwen35Moe, il: usize, dir: &Path, passos: &[usize], saida: &Path, calibra: bool) -> Calib {
    let gdn = eh_gdn(il);
    let cam = Camada::carrega(c, p, il as u32).expect("carregar a camada");
    assert_eq!(cam.eh_recorrente(), gdn, "camada {il}: tipo de mixer");
    let (ph, exps) = (PesosHost::carrega(c, il, gdn), carrega_exps(c, il));
    let (eps, base) = (p.rms_eps as f32, p.rope_freq_base as f32);
    let pool = Pool::new(2);
    let mut calib = Calib::new();
    let mut est = Estado::novo(&cam);
    let mut ora = EstadoOraculo::novo(gdn);
    let mut f = std::io::BufWriter::new(std::fs::File::create(saida.join(format!("L{il:02}.tok.bin"))).expect("tok.bin"));
    let mut pos = 0usize;
    if calibra {
        atualiza(&mut calib, il, "tokens_conjunto_diferente_do_dump", "info", 0.0);
    }
    for (s, &ntok) in passos.iter().enumerate() {
        let ent = entrada(dir, s, il).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(ent.len(), D * ntok, "s{s}: tokens da entrada");
        let dd = dump_camada(dir, s, il, ntok).unwrap_or_else(|e| panic!("{e}"));
        for t in 0..ntok {
            let x_in = ent[t * D..(t + 1) * D].to_vec();
            let mut x = x_in.clone();
            let mut tr: Traco = Vec::new();
            cam.forward_token_traco(&pool, &mut est, &mut x, pos + t, &mut tr).expect("forward_token_traco");
            let attn_res = pega(&tr, "attn_residual").to_vec();
            let probs = pega(&tr, "lastro.ffn_moe_probs").to_vec();
            let ids_cpu: Vec<usize> = pega(&tr, "ffn_moe_topk").iter().map(|&v| v as usize).collect();
            assert_eq!(bits(&x), bits(pega(&tr, "l_out")), "camada {il} s{s} t{t}: l_out do traço");
            for (nome, v) in [("attn_residual", &attn_res), ("probs", &probs), ("l_out", &x)] {
                assert!(finito(v), "camada {il} s{s} t{t}: {nome} não finito no CPU");
            }
            let row = linha_dump(t, ntok, dd.linhas);
            let diff_dump = row.is_some_and(|r| {
                let ids_dump: Vec<usize> = dd.topk[r * NU..(r + 1) * NU].iter().map(|&v| v as usize).collect();
                troca_de_conjunto(&probs, &ids_cpu, &ids_dump, 0.0).0 > 0
            });
            let ids_f: Vec<f32> = ids_cpu.iter().map(|&i| i as f32).collect();
            let flag = [if diff_dump { 1.0f32 } else { 0.0 }];
            for v in [&x_in[..], &attn_res[..], &probs[..], &ids_f[..], &x[..], &flag[..]] {
                grava_f32(&mut f, v);
            }
            if calibra {
                let o = oraculo_camada(&mut ora, &ph, &exps, eps, base, pos + t, &x_in, &ids_cpu);
                atualiza(&mut calib, il, "attn_residual", "f64", l2_rel(&attn_res, &para_f32(&o.attn_res)));
                atualiza(&mut calib, il, "l_out", "f64", l2_rel(&x, &para_f32(&o.l_out)));
                atualiza(&mut calib, il, "probs_abs", "f64", abs_max(&probs, &para_f32(&o.probs)));
                if let Some(r) = row {
                    atualiza(&mut calib, il, "attn_residual", "dump", l2_rel(&attn_res, &dd.attn_res[r * D..(r + 1) * D]));
                    if !diff_dump {
                        atualiza(&mut calib, il, "l_out", "dump", l2_rel(&x, &dd.l_out[r * D..(r + 1) * D]));
                    }
                }
                if diff_dump {
                    *calib.get_mut(&(il, "tokens_conjunto_diferente_do_dump", "info")).unwrap() += 1.0;
                }
            }
        }
        pos += ntok;
    }
    f.flush().unwrap();
    // estado final do caso
    let mut fe = std::io::BufWriter::new(std::fs::File::create(saida.join(format!("L{il:02}.est.bin"))).expect("est.bin"));
    match (&est, &ora) {
        (Estado::Gdn { conv, ssm }, EstadoOraculo::Gdn(o)) => {
            assert!(finito(conv) && finito(ssm), "camada {il}: estado final não finito no CPU");
            grava_f32(&mut fe, conv);
            grava_f32(&mut fe, ssm);
            if calibra {
                atualiza(&mut calib, il, "conv", "f64", l2_rel(conv, &o.conv.iter().map(|&v| v as f32).collect::<Vec<_>>()));
                atualiza(&mut calib, il, "ssm", "f64", l2_rel(ssm, &o.ssm.iter().map(|&v| v as f32).collect::<Vec<_>>()));
            }
        }
        (Estado::Atn { k, v, n }, EstadoOraculo::Atn(o)) => {
            assert_eq!((*n, k.len(), v.len()), (pos, pos * KVD, pos * KVD), "camada {il}: KV do CPU");
            assert!(finito(k) && finito(v), "camada {il}: KV não finito no CPU");
            grava_f32(&mut fe, k);
            grava_f32(&mut fe, v);
            if calibra {
                atualiza(&mut calib, il, "k_cache", "f64", l2_rel(k, &para_f32(&o.kc)));
                atualiza(&mut calib, il, "v_cache", "f64", l2_rel(v, &para_f32(&o.vc)));
            }
        }
        _ => panic!("estado de outro tipo"),
    }
    fe.flush().unwrap();
    calib
}

#[test]
#[ignore = "CPU pesado: só com GROOT_GGUF, LASTRO_G4D1_REF e LASTRO_G4D1_CASO (p1, p2 ou p4)"]
fn g4d1_gera_referencia_cpu() {
    let caso = std::env::var("LASTRO_G4D1_CASO").unwrap_or_default();
    let gguf = std::env::var_os("GROOT_GGUF").map(PathBuf::from).filter(|p| p.exists());
    let raiz = std::env::var_os("LASTRO_G4D1_REF").map(PathBuf::from);
    let (Some(gguf), Some(raiz)) = (gguf, raiz) else {
        assert!(!exige(), "LASTRO_EXIGE_MODELOS=1 e GROOT_GGUF/LASTRO_G4D1_REF ausentes");
        eprintln!("IGNORADO: GROOT_GGUF ou LASTRO_G4D1_REF ausente");
        return;
    };
    assert!(["p1", "p2", "p4"].contains(&caso.as_str()), "LASTRO_G4D1_CASO={caso:?}: use p1, p2 ou p4");
    let dir = dump_dir(&caso);
    assert!(dir.join("ids.txt").exists(), "dump do caso ausente");
    let calibra = caso != "p4";
    let passos = tokens_por_passo(&dir).expect("ids.txt");
    let c = ConjuntoGguf::abrir(&gguf).expect("abrir o Groot");
    let p = ParamsQwen35Moe::de_conjunto(&c).expect("parâmetros");
    confere_dims(&p);
    for il in 0..NCAM {
        assert_eq!(p.camada_recorrente(il as u32).unwrap(), eh_gdn(il), "camada {il}: recorrência do GGUF diferente da regra 4 em 4");
    }
    let saida = raiz.join(&caso);
    std::fs::create_dir_all(&saida).expect("pasta de saída");
    let t0 = std::time::Instant::now();
    let trab: usize = std::env::var("LASTRO_G4D1_TRAB").ok().and_then(|s| s.parse().ok()).unwrap_or(6);
    let partes = paralelo(NCAM, trab, &|il| {
        let r = gera_camada(&c, &p, il, &dir, &passos, &saida, calibra);
        eprintln!("camada {il} do caso {caso} pronta ({:.0} s)", t0.elapsed().as_secs_f64());
        r
    });
    if calibra {
        let mut calib = Calib::new();
        for parte in partes {
            for (k, v) in parte {
                calib.insert(k, v);
            }
        }
        if let Some(d) = std::env::var_os("LASTRO_G4D1_CALIB") {
            let mut txt = String::from("caso\tcamada\top\treferencia\tl2_rel_max\n");
            for ((il, op, r), v) in &calib {
                txt.push_str(&format!("{caso}\t{il}\t{op}\t{r}\t{v:.10e}\n"));
            }
            std::fs::create_dir_all(&d).unwrap();
            std::fs::write(Path::new(&d).join(format!("calib-{caso}.tsv")), txt).expect("gravar calibração");
        }
    }
}

/// As dimensões do GGUF têm de ser as do critério (senão SEM PROVA).
fn confere_dims(p: &ParamsQwen35Moe) {
    assert_eq!(
        (p.camadas_sem_mtp() as usize, p.embedding_length as usize, p.expert_count as usize, p.expert_used_count as usize, p.expert_feed_forward_length as usize, p.expert_shared_feed_forward_length as usize),
        (NCAM, D, NE, NU, NFF, NSH),
        "SEM PROVA: dimensões do GGUF diferentes das do critério"
    );
    assert_eq!((p.head_count as usize, p.head_count_kv as usize, p.key_length as usize, p.rope_dimension_count as usize), (NH, NKV, HD, NROT));
    assert_eq!(p.rope_dimension_sections, SECOES.map(|s| s as u32).to_vec());
    assert_eq!((p.ssm_conv_kernel as usize, p.ssm_group_count as usize, p.ssm_time_step_rank as usize, p.ssm_state_size as usize, p.ssm_inner_size as usize), (DCONV, NK, NV, HEAD, DI));
}

// -------------------------------------------------------------------------------------------------------------------------------
// Testes de CPU (rodam sempre)

#[test]
fn contagens_do_criterio() {
    assert_eq!(TOKENS_POR_CAMADA, 107);
    assert_eq!(TOKENS_CAMADA, 4280);
    assert_eq!(TOKENS_COM_DUMP, 4188);
    assert_eq!(MEDIDAS_ESPERADAS, 3 * 4280 + 3 * 4188 + 240);
    assert_eq!(MEDIDAS_ESPERADAS, 25_644);
    assert_eq!(REC, 3 * D + NE + NU + 1);
    assert_eq!(REC, 6281);
    // 30 camadas GDN e 10 de atenção (3, 7, ..., 39)
    assert_eq!((0..NCAM).filter(|&i| eh_gdn(i)).count(), 30);
    assert_eq!((0..NCAM).filter(|&i| !eh_gdn(i)).collect::<Vec<_>>(), vec![3, 7, 11, 15, 19, 23, 27, 31, 35, 39]);
    // o maior caso cabe no KV da GPU
    assert!(53 + 4 <= MAX_LEN && MAX_LEN % 64 == 0);
    // linhas do dump: 39 camadas com uma linha por token; a 39 só o último token do passo 0
    assert_eq!(linha_dump(2, 5, 5), Some(2));
    assert_eq!(linha_dump(3, 5, 1), None);
    assert_eq!(linha_dump(4, 5, 1), Some(0));
    assert_eq!(linha_dump(0, 1, 1), Some(0));
}

#[test]
fn metrica_l2_relativa_e_nao_finito() {
    assert_eq!(l2_rel(&[1.0, 2.0], &[1.0, 2.0]), 0.0);
    assert!((l2_rel(&[2.0, 0.0], &[1.0, 0.0]) - 1.0).abs() < 1e-12);
    assert_eq!(l2_rel(&[3.0, 4.0], &[0.0, 0.0]), 5.0);
    assert_eq!(l2_rel(&[f32::NAN], &[1.0]), f64::INFINITY);
    assert_eq!(l2_rel(&[1.0], &[f32::INFINITY]), f64::INFINITY);
    assert_eq!(abs_max(&[1.0, f32::NAN], &[1.0, 1.0]), f64::INFINITY);
}

#[test]
fn limite_e_piso_e_fator() {
    let mut m = CalibLida::new();
    m.insert((0, "l_out".into(), "f64".into()), 1e-5);
    m.insert((0, "l_out".into(), "dump".into()), 1e-2);
    m.insert((1, "l_out".into(), "f64".into()), 0.0);
    m.insert((0, "probs_abs".into(), "f64".into()), 2e-6);
    assert_eq!(limite(&m, 0, "l_out", "cpu"), 8e-5);
    assert_eq!(limite(&m, 0, "l_out", "dump"), 2e-2);
    assert_eq!(limite(&m, 1, "l_out", "cpu"), ATOL);
    assert_eq!(limite_prob_abs(&m, 0), 1.6e-5);
}

#[test]
fn quase_empate_so_vale_para_ids_trocados_na_fronteira() {
    let mut probs = vec![0.0f32; NE];
    for (i, p) in [0.24, 0.2, 0.1, 0.08, 0.07, 0.06, 0.05, 0.04004, 0.04].iter().enumerate() {
        probs[i] = *p;
    }
    let base: Vec<usize> = (0..8).collect();
    assert_eq!(troca_de_conjunto(&probs, &base, &base, 1e-7), (0, true));
    let outro = vec![0, 1, 2, 3, 4, 5, 6, 8];
    assert_eq!(troca_de_conjunto(&probs, &base, &outro, 1e-4), (1, true));
    assert_eq!(troca_de_conjunto(&probs, &base, &outro, 1e-6), (1, false));
    let ruim = vec![127, 1, 2, 3, 4, 5, 6, 7];
    assert!(!troca_de_conjunto(&probs, &base, &ruim, 1e-4).1);
}

#[test]
fn medida_com_troca_fica_fora_do_limite_mas_nan_continua_acima() {
    let m = |valor: f64, troca: bool| Medida { caso: "p1".into(), il: 0, op: "l_out", referencia: "cpu", passo: 0, token: 0, valor, limite: 1e-6, troca };
    assert_eq!(m(1e-7, false).status(), "ok");
    assert_eq!(m(1e-3, false).status(), "ACIMA");
    assert_eq!(m(0.5, true).status(), "troca");
    for ruim in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for troca in [false, true] {
            assert_eq!(m(ruim, troca).status(), "ACIMA", "{ruim} troca={troca}");
        }
    }
    assert_eq!(reprovadas(&[m(0.5, true), m(1e-7, false)]).len(), 0);
    assert_eq!(reprovadas(&[m(f64::NAN, true), m(1e-3, false)]).len(), 2);
}

#[test]
fn oraculo_rms_f64_tem_media_quadratica_do_peso_e_gdn_zero_com_entrada_zero() {
    let x: Vec<f64> = (0..8).map(|i| i as f64 - 3.5).collect();
    let w = vec![2.0f32; 8];
    let y = rms_f64(&x, &w, 1e-6);
    let ms: f64 = y.iter().map(|v| v * v).sum::<f64>() / 8.0;
    assert!((ms - 4.0).abs() < 1e-4, "{ms}");
    // GDN: entrada zero dá saída zero e estado zero
    let mut st = EstadoGdn64 { conv: vec![0.0; C * (DCONV - 1)], ssm: vec![0.0; NV * HEAD * HEAD] };
    let (dt, a, cv, nm) = (vec![0.1f32; NV], vec![-0.5f32; NV], vec![0.25f32; C * DCONV], vec![1.0f32; HEAD]);
    let gn = gdn_f64(&mut st, &dt, &a, &cv, &nm, 1e-6, &vec![0.0; C], &vec![0.0; DI], &vec![0.0; NV], &vec![0.0; NV]);
    assert!(gn.iter().all(|&v| v == 0.0));
    assert!(st.ssm.iter().all(|&v| v == 0.0));
}

#[test]
fn oraculo_da_atencao_com_uma_posicao_devolve_v_vezes_a_porta() {
    // com uma posição o softmax vale 1 e a atenção devolve v por cabeça; a porta é sigmoid(porta de q)
    let mut kv = KvF64::default();
    let qn = vec![1.0f32; HD];
    let tab: Vec<f32> = (0..NROT).map(|i| if i < NROT / 2 { 1.0 } else { 0.0 }).collect();
    let mut qfull = vec![0f64; NH * HD * 2];
    for h in 0..NH {
        for i in 0..HD {
            qfull[h * HD * 2 + i] = 0.1 * (i as f64 + 1.0);
            qfull[h * HD * 2 + HD + i] = 0.0; // sigmoid(0) = 0,5
        }
    }
    let k = vec![0.3f64; KVD];
    let v: Vec<f64> = (0..KVD).map(|i| i as f64).collect();
    let o = atn_f64(&mut kv, &qn, &qn, 1e-6, &tab, &qfull, &k, &v);
    for h in 0..NH {
        let hk = h / (NH / NKV);
        for i in 0..HD {
            assert!((o[h * HD + i] - 0.5 * v[hk * HD + i]).abs() < 1e-9);
        }
    }
    assert_eq!(kv.kc.len(), KVD);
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

fn dims_camada(p: &ParamsQwen35Moe, gdn: bool) -> DimsCamada {
    let eps = p.rms_eps as f32;
    let mixer = if gdn {
        DimsMixer::Gdn(DimsGdn { d_conv: DCONV, n_k: NK, n_v: NV, head: HEAD, eps })
    } else {
        DimsMixer::Atn(DimsAtn { n_head: NH, n_kv: NKV, head: HD, n_rot: NROT, rope_base: p.rope_freq_base as f32, sections: SECOES, eps, max_len: MAX_LEN, formato: FormatoKv::F32 })
    };
    DimsCamada { n_embd: D, eps, mixer, moe: DimsMoe { n_embd: D, n_expert: NE, n_usados: NU, n_ff_exp: NFF, n_ff_shexp: NSH } }
}

fn rascunho(s: &Arc<cuda_core::Stream>, p: &ParamsQwen35Moe) -> CamadaRascunho {
    let (g, a) = (dims_camada(p, true), dims_camada(p, false));
    let (DimsMixer::Gdn(dg), DimsMixer::Atn(da)) = (g.mixer, a.mixer) else { unreachable!() };
    CamadaRascunho::novo(s, D, g.eps, Some(dg), Some(da), g.moe).unwrap_or_else(|e| falha_gpu(&format!("rascunho: {e}")))
}

fn cache_gpu(f: &Arc<FonteExperts>, s: &Arc<cuda_core::Stream>, slots: u64, pouso: u64) -> CacheExperts<DispositivoCuda> {
    let item = f.bytes_expert(0);
    let dev = DispositivoCuda::novo(s.clone(), 16 << 20).unwrap_or_else(|e| falha_gpu(&format!("dispositivo: {e}")));
    let cfg = ConfigCache { orcamento_bytes: slots * item, pouso_bytes: pouso * item, politica: PoliticaCache::SemDespejoNoPrefill, registrar_eventos: false };
    CacheExperts::novo(f.clone(), cfg, dev).unwrap_or_else(|e| falha_gpu(&format!("cache: {e}")))
}

#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1 (janela controlada)"]
fn gpu_camada_a_camada() {
    let Some(s) = sessao() else { return };
    let gguf = std::env::var_os("GROOT_GGUF").map(PathBuf::from).filter(|p| p.exists());
    let raiz = std::env::var_os("LASTRO_G4D1_REF").map(PathBuf::from);
    let calib_p = std::env::var_os("LASTRO_G4D1_CALIB_TSV").map(PathBuf::from);
    let (Some(gguf), Some(raiz), Some(calib_p)) = (gguf, raiz, calib_p) else {
        println!("VEREDITO: SEM PROVA (GROOT_GGUF, LASTRO_G4D1_REF ou LASTRO_G4D1_CALIB_TSV ausente)");
        panic!("SEM PROVA: variáveis ausentes");
    };
    let casos: Vec<String> = std::env::var("LASTRO_G4D1_CASOS").unwrap_or_else(|_| "p1,p2,p4".into()).split(',').map(|s| s.trim().to_string()).collect();
    let calib = le_tsv_calib(&calib_p);
    let c = ConjuntoGguf::abrir(&gguf).expect("SEM PROVA: abrir o Groot");
    let p = ParamsQwen35Moe::de_conjunto(&c).expect("parâmetros");
    confere_dims(&p);
    // SAFETY: o GGUF do modelo é somente leitura e nenhum teste o altera.
    let f = Arc::new(unsafe { FonteExperts::de_conjunto(&c, NCAM) }.expect("SEM PROVA: fonte do Groot"));
    // 64 slots (214 MB) e 16 de pouso: o cache faz acertos, faltas com despejo no decode e bypass no prefill; não muda nenhum número
    let mut cache = cache_gpu(&f, &s, 64, 16);
    let mut rasc = rascunho(&s, &p);
    let mut medidas: Vec<Medida> = Vec::new();
    let mut sem_prova: Vec<String> = Vec::new();
    let (mut tokens, mut trocas, mut marcas_cd, mut geracao) = (0usize, 0usize, 0usize, 0u64);
    let t0 = std::time::Instant::now();
    for caso in &casos {
        let dir = dump_dir(caso);
        if !dir.join("ids.txt").exists() {
            sem_prova.push(format!("dump de {caso} ausente"));
            continue;
        }
        let passos = tokens_por_passo(&dir).expect("ids.txt");
        for il in 0..NCAM {
            let gdn = eh_gdn(il);
            if p.camada_recorrente(il as u32).expect("camada_recorrente") != gdn {
                sem_prova.push(format!("L{il}: recorrência do GGUF diferente da regra 4 em 4"));
                continue;
            }
            let (ref_tok, ref_est) = match (std::fs::read(raiz.join(caso).join(format!("L{il:02}.tok.bin"))), std::fs::read(raiz.join(caso).join(format!("L{il:02}.est.bin")))) {
                (Ok(a), Ok(b)) => (f32s_le(&a), f32s_le(&b)),
                (a, b) => {
                    sem_prova.push(format!("{caso} L{il}: referência ausente (tok {:?}, est {:?})", a.err(), b.err()));
                    continue;
                }
            };
            let ph = PesosHost::carrega(&c, il, gdn);
            let mut cam = CamadaGpu::novo(&s, dims_camada(&p, gdn), il, &ph.pesos()).unwrap_or_else(|e| falha_gpu(&format!("CamadaGpu::novo L{il}: {e}")));
            let lim_p = limite_prob_abs(&calib, il);
            let mut idx = 0usize;
            let mut ok_camada = true;
            for (st, &ntok) in passos.iter().enumerate() {
                let (ent, dd) = match (entrada(&dir, st, il), dump_camada(&dir, st, il, ntok)) {
                    (Ok(e), Ok(d)) if e.len() == D * ntok => (e, d),
                    (e, d) => {
                        sem_prova.push(format!("{caso} L{il} s{st}: dump {:?} {:?}", e.err(), d.err()));
                        ok_camada = false;
                        break;
                    }
                };
                for t in 0..ntok {
                    if (idx + 1) * REC > ref_tok.len() {
                        sem_prova.push(format!("{caso} L{il}: tok.bin curto demais"));
                        ok_camada = false;
                        break;
                    }
                    let r = &ref_tok[idx * REC..(idx + 1) * REC];
                    idx += 1;
                    let (x_ref, r) = r.split_at(D);
                    let (res_c, r) = r.split_at(D);
                    let (probs_c, r) = r.split_at(NE);
                    let (ids_c, r) = r.split_at(NU);
                    let (lout_c, r) = r.split_at(D);
                    let flag = r[0];
                    if !finito(x_ref) || !finito(res_c) || !finito(probs_c) || !finito(lout_c) {
                        sem_prova.push(format!("{caso} L{il} s{st} t{t}: referência não finita"));
                        ok_camada = false;
                        break;
                    }
                    let x_dump = &ent[t * D..(t + 1) * D];
                    // prova bit a bit: a entrada do gerador é a entrada que a GPU recebe (a saída da camada anterior no dump)
                    if bits(x_ref) != bits(x_dump) {
                        sem_prova.push(format!("{caso} L{il} s{st} t{t}: a entrada gravada pelo gerador difere do dump"));
                        ok_camada = false;
                        break;
                    }
                    let row = linha_dump(t, ntok, dd.linhas);
                    let ids_cpu: Vec<usize> = ids_c.iter().map(|&v| v as usize).collect();
                    let ids_dump: Option<Vec<usize>> = row.map(|r| dd.topk[r * NU..(r + 1) * NU].iter().map(|&v| v as usize).collect());
                    let flag_cd = ids_dump.as_ref().is_some_and(|d| troca_de_conjunto(probs_c, &ids_cpu, d, 0.0).0 > 0);
                    if flag_cd != (flag == 1.0) {
                        sem_prova.push(format!("{caso} L{il} s{st} t{t}: a marca CPU/dump do gerador não confere com o dump"));
                        ok_camada = false;
                        break;
                    }
                    if flag_cd {
                        marcas_cd += 1;
                    }
                    geracao += 1;
                    let fase = if st == 0 { Fase::Prefill } else { Fase::Decode };
                    let o = cam.passo(&s, &mut rasc, &mut cache, x_dump, fase, geracao).unwrap_or_else(|e| falha_gpu(&format!("passo {caso} L{il} s{st} t{t}: {e}")));
                    tokens += 1;
                    let ids_gpu = o.roteamento.ids();
                    let (nd_c, legal_c) = troca_de_conjunto(probs_c, ids_gpu, &ids_cpu, lim_p);
                    let troca_gc = nd_c > 0 && legal_c;
                    if nd_c > 0 {
                        trocas += 1;
                    }
                    let mut anota = |op: &'static str, referencia: &'static str, v: f64, lim: f64, troca: bool| {
                        medidas.push(Medida { caso: caso.clone(), il, op, referencia, passo: st, token: t, valor: v, limite: lim, troca });
                    };
                    let m = |a: &[f32], rf: &[f32]| if finito(a) { l2_rel(a, rf) } else { f64::INFINITY };
                    // contra o CPU
                    anota("attn_residual", "cpu", m(&o.attn_residual, res_c), limite(&calib, il, "attn_residual", "cpu"), false);
                    anota("topk_ids", "cpu", nd_c as f64, 0.0, troca_gc);
                    anota("l_out", "cpu", m(&o.l_out, lout_c), limite(&calib, il, "l_out", "cpu"), troca_gc);
                    // contra o dump, onde há linha
                    if let (Some(r), Some(ids_d)) = (row, ids_dump.as_ref()) {
                        let (nd_d, _) = troca_de_conjunto(probs_c, ids_gpu, ids_d, lim_p);
                        anota("attn_residual", "dump", m(&o.attn_residual, &dd.attn_res[r * D..(r + 1) * D]), limite(&calib, il, "attn_residual", "dump"), false);
                        anota("topk_ids", "dump", nd_d as f64, 0.0, nd_d > 0 && (troca_gc || flag_cd));
                        anota("l_out", "dump", m(&o.l_out, &dd.l_out[r * D..(r + 1) * D]), limite(&calib, il, "l_out", "dump"), troca_gc || flag_cd);
                    }
                }
                if !ok_camada {
                    break;
                }
            }
            if ok_camada && idx * REC != ref_tok.len() {
                sem_prova.push(format!("{caso} L{il}: tok.bin com {} registros, o dump pede {idx}", ref_tok.len() / REC));
                ok_camada = false;
            }
            // estado final do caso contra o CPU
            if ok_camada {
                let total: usize = passos.iter().sum();
                let mut anota_estado = |op: &'static str, v: f64| {
                    medidas.push(Medida { caso: caso.clone(), il, op, referencia: "cpu", passo: passos.len() - 1, token: usize::MAX, valor: v, limite: limite(&calib, il, op, "cpu"), troca: false });
                };
                let mut estado = |a: &[f32], b: &[f32], op: &'static str, sem: &mut Vec<String>| {
                    if a.len() != b.len() {
                        sem.push(format!("{caso} L{il}: estado {op} com {} valores, esperado {}", a.len(), b.len()));
                    } else {
                        anota_estado(op, if finito(a) { l2_rel(a, b) } else { f64::INFINITY });
                    }
                };
                if gdn {
                    let (conv, ssm) = cam.le_estado_gdn(&s).unwrap_or_else(|e| falha_gpu(&format!("estado GDN L{il}: {e}")));
                    let (cn, sn) = (C * (DCONV - 1), NV * HEAD * HEAD);
                    if ref_est.len() != cn + sn {
                        sem_prova.push(format!("{caso} L{il}: est.bin com {} valores, esperado {}", ref_est.len(), cn + sn));
                    } else {
                        estado(&conv, &ref_est[..cn], "conv", &mut sem_prova);
                        estado(&ssm, &ref_est[cn..], "ssm", &mut sem_prova);
                    }
                } else {
                    let (k, v) = cam.le_kv(&s).unwrap_or_else(|e| falha_gpu(&format!("KV L{il}: {e}")));
                    let n = total * KVD;
                    if cam.posicoes() != total || ref_est.len() != 2 * n {
                        sem_prova.push(format!("{caso} L{il}: KV com {} posições (esperado {total}) ou est.bin com {} valores (esperado {})", cam.posicoes(), ref_est.len(), 2 * n));
                    } else {
                        estado(&k, &ref_est[..n], "k_cache", &mut sem_prova);
                        estado(&v, &ref_est[n..], "v_cache", &mut sem_prova);
                    }
                }
            }
            eprintln!("{caso} L{il} feita ({:.0} s)", t0.elapsed().as_secs_f64());
        }
    }
    let d = cache.diagnostico();
    let preso = (d.lotes_abertos, d.pinos, d.pouso_ocupados) != (0, 0, 0);
    let mut tsv = String::from("caso\tcamada\tpasso\ttoken\top\treferencia\tvalor\tlimite\tstatus\n");
    for m in &medidas {
        tsv.push_str(&format!("{}\t{}\t{}\t{}\t{}\t{}\t{:.6e}\t{:.6e}\t{}\n", m.caso, m.il, m.passo, m.token as isize, m.op, m.referencia, m.valor, m.limite, m.status()));
    }
    let acima = reprovadas(&medidas);
    if let Some(sai) = std::env::var_os("LASTRO_G4D1_SAIDA") {
        std::fs::write(sai, &tsv).expect("gravar a tabela");
    }
    let mut razao: BTreeMap<(&str, &str), f64> = BTreeMap::new();
    for m in medidas.iter().filter(|m| !m.troca && m.limite > 0.0) {
        let e = razao.entry((m.op, m.referencia)).or_insert(0.0);
        *e = e.max(m.valor / m.limite);
    }
    for ((op, r), v) in &razao {
        println!("RAZAO-MAX {op} contra {r}: {v:.3} do limite");
    }
    println!("medidas: {}; acima do limite: {}; tokens: {tokens}; trocas de conjunto (CPU, GPU): {trocas}; tokens com a marca CPU-dump: {marcas_cd}; tempo {:.0} s", medidas.len(), acima.len(), t0.elapsed().as_secs_f64());
    println!("cache: {:?}; diagnostico: {d:?}", cache.metricas());
    if !sem_prova.is_empty() {
        println!("VEREDITO: SEM PROVA");
        for m in &sem_prova {
            println!("SEM-PROVA {m}");
        }
        panic!("SEM PROVA: {} problema(s) de insumo", sem_prova.len());
    }
    if casos == ["p1", "p2", "p4"] && medidas.len() != MEDIDAS_ESPERADAS {
        println!("VEREDITO: SEM PROVA (medidas {} em vez de {MEDIDAS_ESPERADAS})", medidas.len());
        panic!("SEM PROVA: contagem de medidas {} diferente de {MEDIDAS_ESPERADAS}", medidas.len());
    }
    if medidas.is_empty() {
        println!("VEREDITO: SEM PROVA (nenhuma medida)");
        panic!("SEM PROVA: nenhuma medida");
    }
    if preso {
        println!("VEREDITO: REPROVA (o cache terminou com lote, pino ou pouso preso: {d:?})");
        panic!("REPROVA: lote preso");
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

#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1 (janela controlada)"]
fn gpu_camada_erros_e_determinismo() {
    let Some(s) = sessao() else { return };
    let gguf = std::env::var_os("GROOT_GGUF").map(PathBuf::from).filter(|p| p.exists());
    let Some(gguf) = gguf else {
        println!("VEREDITO: SEM PROVA (GROOT_GGUF ausente)");
        panic!("SEM PROVA: GROOT_GGUF ausente");
    };
    let c = ConjuntoGguf::abrir(&gguf).expect("SEM PROVA: abrir o Groot");
    let p = ParamsQwen35Moe::de_conjunto(&c).expect("parâmetros");
    confere_dims(&p);
    // SAFETY: o GGUF do modelo é somente leitura e nenhum teste o altera.
    let f = Arc::new(unsafe { FonteExperts::de_conjunto(&c, NCAM) }.expect("SEM PROVA: fonte do Groot"));
    let mut rasc = rascunho(&s, &p);
    let nada_preso = |cache: &CacheExperts<DispositivoCuda>, quando: &str| {
        let d = cache.diagnostico();
        assert_eq!((d.lotes_abertos, d.pinos, d.pouso_ocupados), (0, 0, 0), "{quando}: lote, pino ou pouso preso: {d:?}");
    };
    // entradas determinísticas (sem dump): valores pequenos e finitos
    let entrada = |t: usize| -> Vec<f32> { (0..D).map(|i| (((i * 31 + t * 17) % 101) as f32 - 50.0) * 0.02).collect() };
    // 1. recusas sem tocar o estado: entrada de tamanho errado e não finita, nas duas famílias de camada
    for (il, gdn) in [(0usize, true), (3usize, false)] {
        let mut cache = cache_gpu(&f, &s, 16, 8);
        let ph = PesosHost::carrega(&c, il, gdn);
        let mut cam = CamadaGpu::novo(&s, dims_camada(&p, gdn), il, &ph.pesos()).unwrap_or_else(|e| falha_gpu(&format!("novo L{il}: {e}")));
        let curta = vec![0.1f32; D - 1];
        assert!(matches!(cam.passo(&s, &mut rasc, &mut cache, &curta, Fase::Decode, 1), Err(ErroCamadaGpu::Forma(_))), "L{il}: entrada curta");
        for ruim in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut x = entrada(0);
            x[7] = ruim;
            assert!(matches!(cam.passo(&s, &mut rasc, &mut cache, &x, Fase::Decode, 1), Err(ErroCamadaGpu::Forma(_))), "L{il}: entrada {ruim}");
        }
        assert!(!cam.inutilizada(), "L{il}: a recusa de entrada não pode inutilizar a camada");
        assert_eq!(cam.posicoes(), 0, "L{il}: a recusa de entrada não pode avançar o estado");
        nada_preso(&cache, "depois das recusas");
        // 2. duas passagens com reset: bits iguais (acerto e falta no cache dão os mesmos bits)
        let passa = |cam: &mut CamadaGpu, cache: &mut CacheExperts<DispositivoCuda>, rasc: &mut CamadaRascunho, base: u64| -> Vec<Vec<u32>> {
            (0..5)
                .map(|t| {
                    let fase = if t == 0 { Fase::Prefill } else { Fase::Decode };
                    let o = cam.passo(&s, rasc, cache, &entrada(t), fase, base + t as u64).unwrap_or_else(|e| falha_gpu(&format!("passo L{il} t{t}: {e}")));
                    bits(&o.l_out)
                })
                .collect()
        };
        let a = passa(&mut cam, &mut cache, &mut rasc, 10);
        cam.reset(&s).unwrap_or_else(|e| falha_gpu(&format!("reset: {e}")));
        let b = passa(&mut cam, &mut cache, &mut rasc, 100);
        assert_eq!(a, b, "L{il}: duas passagens com reset deram bits diferentes");
        nada_preso(&cache, "depois das passagens");
        // 3. a atenção recusa o token depois de `max_len` posições, fica inutilizada e `reset` a recupera
        if !gdn {
            cam.reset(&s).unwrap();
            for t in 0..MAX_LEN {
                cam.passo(&s, &mut rasc, &mut cache, &entrada(t), Fase::Decode, 1000 + t as u64).unwrap_or_else(|e| falha_gpu(&format!("passo {t} de {MAX_LEN}: {e}")));
            }
            assert_eq!(cam.posicoes(), MAX_LEN);
            let r = cam.passo(&s, &mut rasc, &mut cache, &entrada(0), Fase::Decode, 2000);
            assert!(r.is_err(), "o passo além de max_len deveria falhar");
            assert!(cam.inutilizada(), "o erro depois de tocar a GPU deve inutilizar a camada");
            assert!(matches!(cam.passo(&s, &mut rasc, &mut cache, &entrada(0), Fase::Decode, 2001), Err(ErroCamadaGpu::Inutil)));
            nada_preso(&cache, "depois do erro de capacidade");
            cam.reset(&s).unwrap();
            assert!(!cam.inutilizada() && cam.posicoes() == 0);
            let c1 = passa(&mut cam, &mut cache, &mut rasc, 3000);
            assert_eq!(c1, a, "depois do reset a camada tem de dar os mesmos bits da primeira passagem");
            nada_preso(&cache, "depois do reset");
        }
        // 3b. falha injetada na segunda operação do reset (depois de o reset do mixer ter mudado o estado), a partir de estado não zero
        cam.reset(&s).unwrap();
        for t in 0..3 {
            cam.passo(&s, &mut rasc, &mut cache, &entrada(t), Fase::Decode, 4000 + t as u64).unwrap_or_else(|e| falha_gpu(&format!("passo antes do reset: {e}")));
        }
        assert!(!cam.inutilizada());
        assert!(cam.reset_com_falha_injetada(&s).is_err(), "L{il}: a falha injetada deveria dar erro");
        assert!(cam.inutilizada(), "L{il}: o reset que falha tem de deixar a camada inutilizada");
        assert!(matches!(cam.passo(&s, &mut rasc, &mut cache, &entrada(0), Fase::Decode, 4100), Err(ErroCamadaGpu::Inutil)), "L{il}: Inutil no passo seguinte");
        cam.reset(&s).unwrap_or_else(|e| falha_gpu(&format!("reset completo: {e}")));
        assert!(!cam.inutilizada());
        let nova = passa(&mut cam, &mut cache, &mut rasc, 5000);
        assert_eq!(nova, a, "L{il}: depois do reset completo a camada tem de dar os bits de uma sequência nova");
        nada_preso(&cache, "depois do reset com falha");
        // 4. rascunho de outras dimensões é recusado (Forma), sem tocar a GPU
        let (g, a2) = (dims_camada(&p, true), dims_camada(&p, false));
        let (DimsMixer::Gdn(dg), DimsMixer::Atn(da)) = (g.mixer, a2.mixer) else { unreachable!() };
        let so_gdn = CamadaRascunho::novo(&s, D, g.eps, Some(dg), None, g.moe).unwrap();
        let so_atn = CamadaRascunho::novo(&s, D, g.eps, None, Some(da), g.moe).unwrap();
        let mut errado = if gdn { so_atn } else { so_gdn };
        let r = cam.passo(&s, &mut errado, &mut cache, &entrada(0), Fase::Decode, 9);
        assert!(matches!(r, Err(ErroCamadaGpu::Forma(_))), "L{il}: rascunho sem a parte do mixer");
        assert!(!cam.inutilizada(), "L{il}: rascunho errado não inutiliza");
    }
    println!("erros e determinismo: ok");
}

// -------------------------------------------------------------------------------------------------------------------------------
// Proxy em CPU da GPU para a CAMADA INTEIRA (somas em árvore, FMA, `exp` com 2 ulp, as duas normas e os dois residuais) contra as referências
// gravadas de p1 e p2, com os limites C. Diagnóstico do tamanho do limite antes da janela; nenhum número de GPU entra.

fn soma_pares(v: &[f32]) -> f32 {
    match v.len() {
        0 => 0.0,
        1 => v[0],
        n => soma_pares(&v[..n / 2]) + soma_pares(&v[n / 2..]),
    }
}

/// `exp` com erro relativo de `ulps` unidades de 2^-23 (sinal alternando por índice).
fn exp_gpu(x: f32, i: usize, ulps: f32) -> f32 {
    let sinal = if i % 2 == 0 { 1.0 } else { -1.0 };
    x.exp() * (1.0 + sinal * ulps * f32::EPSILON)
}

fn mac(acc: f32, a: f32, b: f32, fma: bool) -> f32 {
    if fma {
        a.mul_add(b, acc)
    } else {
        acc + a * b
    }
}

/// Produto F32 como `cam_matvec`/`moe_router`: 256 pistas, soma sequencial nas fatias e redução em árvore.
fn proxy_linha_f32(w: &[f32], x: &[f32], fma: bool) -> f32 {
    let mut pistas = [0f32; 256];
    for j in 0..w.len() / 256 {
        for l in 0..256 {
            pistas[l] = mac(pistas[l], w[j * 256 + l], x[j * 256 + l], fma);
        }
    }
    soma_pares(&pistas)
}

/// Produto Q8_0 como o kernel do G1g: 32 pistas com soma sequencial sobre os blocos, redução em árvore.
fn proxy_gemv_q8(bytes: &[u8], linhas: usize, colunas: usize, x: &[f32], fma: bool) -> Vec<f32> {
    let por = bytes_linha_q8_0(colunas).unwrap();
    (0..linhas)
        .map(|r| {
            let w = dequantiza_linha_q8_0(&bytes[r * por..(r + 1) * por], colunas).unwrap();
            let mut pistas = [0f32; 32];
            for b in 0..colunas / 32 {
                for l in 0..32 {
                    pistas[l] = mac(pistas[l], w[b * 32 + l], x[b * 32 + l], fma);
                }
            }
            soma_pares(&pistas)
        })
        .collect()
}

/// `cam_rms`: soma dos quadrados em árvore, `/ N + eps`, raiz, divisão IEEE, `(x * r) * w`.
fn proxy_rms(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let q: Vec<f32> = x.iter().map(|v| v * v).collect();
    let r = 1.0 / (soma_pares(&q) / x.len() as f32 + eps).sqrt();
    x.iter().zip(w).map(|(v, wi)| (v * r) * wi).collect()
}

#[derive(Default)]
struct KvF32 {
    kc: Vec<f32>,
    vc: Vec<f32>,
}

struct ProxyGdn {
    conv: Vec<f32>,
    ssm: Vec<f32>,
}

/// Núcleo GDN em F32 com somas em árvore e as fórmulas dos kernels, das projeções até `gn`.
#[allow(clippy::too_many_arguments)]
fn proxy_gdn(st: &mut ProxyGdn, conv1d: &[f32], dt_bias: &[f32], ssm_a: &[f32], norm: &[f32], eps: f32, qkv: &[f32], z: &[f32], alpha: &[f32], beta: &[f32], ulps: f32) -> Vec<f32> {
    let gate: Vec<f32> = (0..NV).map(|h| { let x = alpha[h] + dt_bias[h]; (if x > 20.0 { x } else { x.exp().ln_1p() }) * ssm_a[h] }).collect();
    let bsig: Vec<f32> = beta.iter().enumerate().map(|(i, &b)| 1.0 / (1.0 + exp_gpu(-b, i, ulps))).collect();
    let ds = DCONV - 1;
    let mut cs = vec![0f32; C];
    for c in 0..C {
        let est = &mut st.conv[c * ds..(c + 1) * ds];
        let w = &conv1d[c * DCONV..(c + 1) * DCONV];
        let mut s = est[0] * w[0];
        s += est[1] * w[1];
        s += est[2] * w[2];
        s += qkv[c] * w[3];
        cs[c] = s / (1.0 + exp_gpu(-s, c, ulps));
        est.copy_within(1.., 0);
        est[ds - 1] = qkv[c];
    }
    let l2 = |x: &[f32]| -> Vec<f32> {
        let q: Vec<f32> = x.iter().map(|v| v * v).collect();
        let r = 1.0 / (soma_pares(&q) + eps).sqrt();
        x.iter().map(|v| v * r).collect()
    };
    let nk = NK * HEAD;
    let qs: Vec<Vec<f32>> = (0..NK).map(|h| l2(&cs[h * HEAD..(h + 1) * HEAD])).collect();
    let ks: Vec<Vec<f32>> = (0..NK).map(|h| l2(&cs[nk + h * HEAD..nk + (h + 1) * HEAD])).collect();
    let escala = 1.0 / (HEAD as f32).sqrt();
    let mut out = vec![0f32; DI];
    for h in 0..NV {
        let (q, k) = (&qs[h % NK], &ks[h % NK]);
        let v = &cs[2 * nk + h * HEAD..2 * nk + (h + 1) * HEAD];
        let est = &mut st.ssm[h * HEAD * HEAD..(h + 1) * HEAD * HEAD];
        let eg = gate[h].exp();
        for j in 0..HEAD {
            let linha = &mut est[j * HEAD..(j + 1) * HEAD];
            linha.iter_mut().for_each(|s| *s *= eg);
            let prod: Vec<f32> = linha.iter().zip(k).map(|(a, b)| a * b).collect();
            let delta = (v[j] - soma_pares(&prod)) * bsig[h];
            for i in 0..HEAD {
                linha[i] += k[i] * delta;
            }
            let pq: Vec<f32> = linha.iter().zip(q).map(|(a, b)| a * b).collect();
            out[h * HEAD + j] = soma_pares(&pq) * escala;
        }
    }
    let mut gn = vec![0f32; DI];
    for h in 0..NV {
        let x = &out[h * HEAD..(h + 1) * HEAD];
        let q: Vec<f32> = x.iter().map(|v| v * v).collect();
        let r = 1.0 / (soma_pares(&q) / HEAD as f32 + eps).sqrt();
        for j in 0..HEAD {
            let zz = z[h * HEAD + j];
            gn[h * HEAD + j] = ((x[j] * r) * norm[j]) * (zz / (1.0 + exp_gpu(-zz, j, ulps)));
        }
    }
    gn
}

/// Núcleo da atenção em F32 com as fórmulas e as somas do kernel (uma fatia de 64 posições; p1 e p2 têm no máximo 57).
#[allow(clippy::too_many_arguments)]
fn proxy_atn(p_qn: &[f32], p_kn: &[f32], eps: f32, tab: &[f32], qfull: &[f32], kraw: &[f32], vraw: &[f32], kv: &mut KvF32, ulps: f32) -> Vec<f32> {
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
    att.iter().zip(&porta).enumerate().map(|(i, (a, g))| a * (1.0 / (1.0 + exp_gpu(-g, i, ulps)))).collect()
}

struct ProxySaida {
    attn_res: Vec<f32>,
    ids: Vec<usize>,
    l_out: Vec<f32>,
}

enum EstadoProxy {
    Gdn(ProxyGdn),
    Atn(KvF32),
}

#[allow(clippy::too_many_arguments)]
fn proxy_camada(st: &mut EstadoProxy, p: &PesosHost, e: &Exps, eps: f32, base: f32, pos: usize, x: &[f32], fma: bool, ulps: f32) -> ProxySaida {
    let xn = proxy_rms(x, &p.attn_norm, eps);
    let saida = match (&mut *st, &p.mixer) {
        (EstadoProxy::Gdn(s), MixerHost::Gdn { qkv, gate, ssm_out, alpha, beta, conv1d, dt_bias, ssm_a, norm }) => {
            let (q, z) = (proxy_gemv_q8(qkv, C, D, &xn, fma), proxy_gemv_q8(gate, DI, D, &xn, fma));
            let a: Vec<f32> = (0..NV).map(|r| proxy_linha_f32(&alpha[r * D..(r + 1) * D], &xn, fma)).collect();
            let b: Vec<f32> = (0..NV).map(|r| proxy_linha_f32(&beta[r * D..(r + 1) * D], &xn, fma)).collect();
            let gn = proxy_gdn(s, conv1d, dt_bias, ssm_a, norm, eps, &q, &z, &a, &b, ulps);
            proxy_gemv_q8(ssm_out, D, DI, &gn, fma)
        }
        (EstadoProxy::Atn(kv), MixerHost::Atn { q, k, v, o, q_norm, k_norm }) => {
            let (qf, kr, vr) = (proxy_gemv_q8(q, 2 * QD, D, &xn, fma), proxy_gemv_q8(k, KVD, D, &xn, fma), proxy_gemv_q8(v, KVD, D, &xn, fma));
            let tab = rope_tabela(pos, base, NROT, SECOES);
            let ap = proxy_atn(q_norm, k_norm, eps, &tab, &qf, &kr, &vr, kv, ulps);
            proxy_gemv_q8(o, D, QD, &ap, fma)
        }
        _ => panic!("estado do proxy de outro tipo"),
    };
    let x1: Vec<f32> = x.iter().zip(&saida).map(|(a, b)| a + b).collect();
    let xn2 = proxy_rms(&x1, &p.post_norm, eps);
    let logits: Vec<f32> = (0..NE).map(|r| proxy_linha_f32(&p.router[r * D..(r + 1) * D], &xn2, fma)).collect();
    let rot = moe_rt::moe_gpu::decide(&logits, NU).expect("decide");
    let silu = |v: f32, i: usize| v / (1.0 + exp_gpu(-v, i, ulps));
    let mut acc = vec![0f32; D];
    for (slot, &ex) in rot.ids().iter().enumerate() {
        let g = proxy_gemv_q8(fatia_expert(&e.gate, ex, NFF, D), NFF, D, &xn2, fma);
        let u = proxy_gemv_q8(fatia_expert(&e.up, ex, NFF, D), NFF, D, &xn2, fma);
        let h: Vec<f32> = (0..NFF).map(|i| silu(g[i], i) * u[i]).collect();
        let dn = proxy_gemv_q8(fatia_expert(&e.down, ex, D, NFF), D, NFF, &h, fma);
        for i in 0..D {
            acc[i] = mac(acc[i], dn[i], rot.pesos()[slot], fma);
        }
    }
    let g = proxy_gemv_q8(&p.gate_sh, NSH, D, &xn2, fma);
    let u = proxy_gemv_q8(&p.up_sh, NSH, D, &xn2, fma);
    let h: Vec<f32> = (0..NSH).map(|i| silu(g[i], i) * u[i]).collect();
    let sh = proxy_gemv_q8(&p.down_sh, D, NSH, &h, fma);
    let porta = 1.0 / (1.0 + exp_gpu(-proxy_linha_f32(&p.porta, &xn2, fma), 0, ulps));
    let ffn: Vec<f32> = acc.iter().zip(&sh).map(|(a, b)| a + b * porta).collect();
    let l_out: Vec<f32> = x1.iter().zip(&ffn).map(|(a, b)| a + b).collect();
    ProxySaida { attn_res: x1, ids: rot.ids().to_vec(), l_out }
}

/// Em CPU, antes de qualquer janela: um modelo F32 da camada inteira como a GPU a faz (somas em árvore, FMA, `exp` com 2 ulp, normas e residuais)
/// sobre as entradas gravadas de p1 e p2 tem de caber nos limites C da calibração (só diagnóstico do tamanho dos limites; não é resultado de GPU).
#[test]
#[ignore = "CPU pesado: só com GROOT_GGUF, LASTRO_G4D1_REF e LASTRO_G4D1_CALIB_TSV"]
fn proxy_f32_da_camada_com_somas_em_arvore_cabe_nos_limites_c() {
    let gguf = std::env::var_os("GROOT_GGUF").map(PathBuf::from).filter(|p| p.exists());
    let raiz = std::env::var_os("LASTRO_G4D1_REF").map(PathBuf::from);
    let calib_p = std::env::var_os("LASTRO_G4D1_CALIB_TSV").map(PathBuf::from);
    let (Some(gguf), Some(raiz), Some(calib_p)) = (gguf, raiz, calib_p) else {
        assert!(!exige(), "LASTRO_EXIGE_MODELOS=1 e variáveis ausentes");
        eprintln!("IGNORADO: GROOT_GGUF, LASTRO_G4D1_REF ou LASTRO_G4D1_CALIB_TSV ausente");
        return;
    };
    let calib = le_tsv_calib(&calib_p);
    let c = ConjuntoGguf::abrir(&gguf).expect("abrir o Groot");
    let p = ParamsQwen35Moe::de_conjunto(&c).expect("parâmetros");
    let (eps, base) = (p.rms_eps as f32, p.rope_freq_base as f32);
    let trab: usize = std::env::var("LASTRO_G4D1_TRAB").ok().and_then(|s| s.parse().ok()).unwrap_or(6);
    let por_camada = paralelo(NCAM, trab, &|il| {
        let gdn = eh_gdn(il);
        let (ph, exps) = (PesosHost::carrega(&c, il, gdn), carrega_exps(&c, il));
        let mut pior: BTreeMap<String, f64> = BTreeMap::new();
        let mut pulados = 0usize;
        let mut nota = |k: &str, v: f64| {
            let e = pior.entry(k.to_string()).or_insert(0.0);
            *e = e.max(v);
        };
        for caso in ["p1", "p2"] {
            let ntot: usize = tokens_por_passo(&dump_dir(caso)).expect("ids").iter().sum();
            let tok = f32s_le(&std::fs::read(raiz.join(caso).join(format!("L{il:02}.tok.bin"))).expect("tok.bin"));
            let est = f32s_le(&std::fs::read(raiz.join(caso).join(format!("L{il:02}.est.bin"))).expect("est.bin"));
            assert_eq!(tok.len(), ntot * REC);
            for (fma, ulps) in [(false, 0.0f32), (true, 2.0)] {
                let mut st = if gdn { EstadoProxy::Gdn(ProxyGdn { conv: vec![0.0; C * (DCONV - 1)], ssm: vec![0.0; NV * HEAD * HEAD] }) } else { EstadoProxy::Atn(KvF32::default()) };
                for t in 0..ntot {
                    let r = &tok[t * REC..(t + 1) * REC];
                    let (x_in, r) = r.split_at(D);
                    let (res_c, r) = r.split_at(D);
                    let (_probs, r) = r.split_at(NE);
                    let (ids_c, r) = r.split_at(NU);
                    let (lout_c, _) = r.split_at(D);
                    let ids_cpu: Vec<usize> = ids_c.iter().map(|&v| v as usize).collect();
                    let o = proxy_camada(&mut st, &ph, &exps, eps, base, t, x_in, fma, ulps);
                    nota("attn_residual", l2_rel(&o.attn_res, res_c) / limite(&calib, il, "attn_residual", "cpu"));
                    if o.ids != ids_cpu {
                        pulados += 1;
                        continue;
                    }
                    nota("l_out", l2_rel(&o.l_out, lout_c) / limite(&calib, il, "l_out", "cpu"));
                }
                match &st {
                    EstadoProxy::Gdn(s) => {
                        let (cn, _) = (C * (DCONV - 1), 0);
                        nota("conv", l2_rel(&s.conv, &est[..cn]) / limite(&calib, il, "conv", "cpu"));
                        nota("ssm", l2_rel(&s.ssm, &est[cn..]) / limite(&calib, il, "ssm", "cpu"));
                    }
                    EstadoProxy::Atn(kv) => {
                        let n = ntot * KVD;
                        nota("k_cache", l2_rel(&kv.kc, &est[..n]) / limite(&calib, il, "k_cache", "cpu"));
                        nota("v_cache", l2_rel(&kv.vc, &est[n..]) / limite(&calib, il, "v_cache", "cpu"));
                    }
                }
            }
        }
        eprintln!("camada {il} do proxy pronta");
        (pior, pulados)
    });
    let mut pior: BTreeMap<String, f64> = BTreeMap::new();
    let mut pulados = 0;
    for (p, n) in por_camada {
        pulados += n;
        for (k, v) in p {
            let e = pior.entry(k).or_insert(0.0);
            *e = e.max(v);
        }
    }
    eprintln!("PROXY GPU DA CAMADA (somas em árvore, FMA, exp com 2 ulp), p1 e p2: razão máxima erro/limite {pior:?}; tokens-camada com top-8 diferente (pulados em l_out) {pulados}");
    for (op, v) in &pior {
        assert!(*v <= 1.0, "{op}: o proxy em árvore já consome {v:.3} do limite C");
    }
}
