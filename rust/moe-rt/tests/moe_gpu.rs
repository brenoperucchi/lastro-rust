//! G4c: bloco MoE do Qwen3.5 na GPU (`moe_rt::moe_gpu`), camada a camada nas 40 camadas (todas têm MoE no Groot), contra (C) a referência CPU F32
//! de `qwen35::Camada::ffn` com a entrada tirada do dump do llama.cpp (`attn_post_norm`) e (D) o próprio dump. Critério:
//! `qual-runs/G4C-MOE-GPU-20261115/CRITERIO.md`.
//!
//! Papéis (todos se declaram ignorados sem as variáveis; `LASTRO_EXIGE_MODELOS=1` vira falha):
//! 1. `g4c_gera_referencia_cpu` (CPU, SEM GPU, `#[ignore]`): para cada camada e cada token de p1, p2 ou p4 roda `Camada::ffn` (F32) sobre o
//!    `attn_post_norm` do dump e grava em `LASTRO_G4C_REF/<caso>/L<il>.tok.bin` a ENTRADA (o próprio `attn_post_norm`, byte a byte), os logits do
//!    roteador, as probabilidades, o top-8, os pesos normalizados e as saídas (`moe_out`, `shexp_gated`, `ffn_out`). Uma réplica local F32
//!    (roteador, `decide`, `gemv_q8_0` por expert, SwiGLU, soma ponderada, shared expert) é obrigada a reproduzir BIT A BIT o traço do CPU:
//!    a prova de que a referência e o caminho da GPU recebem a mesma entrada e de que o host (`decide`) é a mesma conta do CPU. Em p1 e p2
//!    grava a calibração (`LASTRO_G4C_CALIB`: erro do CPU contra um oráculo f64 independente e contra o dump). Em p4 NÃO calcula comparação.
//! 2. `gpu_moe_camada_a_camada` (GPU, `#[ignore]`, só com `LASTRO_GPU_TESTES=1`): o veredito. Relê o dump, prova bit a bit que a entrada é a
//!    do gerador, roda roteador + top-8 + experts (cache do G3b) + shared expert na GPU e compara.
//! 3. `gpu_moe_erros_cache_e_determinismo` (GPU, `#[ignore]`): recusas, erro do cache sem lote preso, acerto/falta com os mesmos bits.
//! Os testes sem prefixo `gpu_` e sem `#[ignore]` rodam em CPU sempre.
use moe_rt::cache_experts::*;
use moe_rt::cache_sim::Fase;
use moe_rt::gguf::{ConjuntoGguf, ParamsQwen35Moe};
use moe_rt::moe_gpu::{com_lote, decide, DimsMoe, ErroMoeGpu, MoeGpu, MoeRascunho, PesosMoe};
use moe_rt::pool::Pool;
use moe_rt::quant::{bytes_linha_q8_0, dequantiza_linha_q8_0, f32_de_bytes, gemv_q8_0};
use moe_rt::qwen35::{Camada, Traco};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

const D: usize = 2048;
const NE: usize = 128;
const NU: usize = 8;
const NFF: usize = 512;
const NSH: usize = 512;
const NCAM: usize = 40;
/// Tokens com FFN nos três casos: 39 camadas x 107 + a última camada (39) com 1 token no passo 0 de cada caso e os 4 decodes (15).
const TOKENS_ESPERADOS: usize = 39 * 107 + 15;
/// Comparações por token: contra o CPU `probs`, `topk_ids`, `moe_out`, `shexp_gated`, `ffn_out` (5); contra o dump `topk_ids`, `shexp_gated`, `ffn_out` (3).
const MEDIDAS_POR_TOKEN: usize = 8;
const MEDIDAS_ESPERADAS: usize = TOKENS_ESPERADOS * MEDIDAS_POR_TOKEN;
/// Floats por token no `tok.bin`: xn, logits, probs, ids, pesos, moe_out, shexp_gated, ffn_out, flag (CPU e dump com conjuntos diferentes).
const REC: usize = D + NE + NE + NU + NU + D + D + D + 1;

// -------------------------------------------------------------------------------------------------------------------------------
// Limites do critério (constantes de engenharia congeladas em CRITERIO.md, antes de qualquer execução em GPU)

/// Piso absoluto do L2 relativo (o mesmo do G2d, G4a e G4b).
const ATOL: f64 = 1e-6;
/// Fator sobre a calibração CPU-contra-dump (G2d, G4a e G4b usaram 2).
const K_D: f64 = 2.0;
/// Fator sobre a calibração CPU-contra-oráculo f64 (G4a e G4b usaram 8).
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

/// Linha do dump que corresponde ao token `t` de um passo de `ntok` tokens, quando o dump tem `linhas` linhas: na última camada o prefill do
/// llama.cpp corta para o último token ANTES da FFN (`linhas == 1 < ntok`); nas outras o dump tem uma linha por token.
fn linha_dump(t: usize, ntok: usize, linhas: usize) -> Option<usize> {
    (t + linhas >= ntok).then(|| t + linhas - ntok)
}

/// O que o dump tem da FFN de uma camada num passo: `(linhas, xn, topk, shexp_gated, ffn_out)`; erro se alguma forma não bate.
struct DumpFfn {
    linhas: usize,
    xn: Vec<f32>,
    topk: Vec<f32>,
    shg: Vec<f32>,
    ffn: Vec<f32>,
}

fn dump_ffn(dir: &Path, s: usize, il: usize, ntok: usize) -> Result<DumpFfn, String> {
    let (ne, xn) = le_dump(dir, &format!("s{s}-attn_post_norm-{il}"))?;
    let linhas = ne[1];
    if ne[0] != D || !(linhas == ntok || linhas == 1) || xn.len() != D * linhas {
        return Err(format!("s{s}-attn_post_norm-{il}: forma {ne:?} para {ntok} tokens"));
    }
    let pega = |nome: &str, larg: usize| -> Result<Vec<f32>, String> {
        let (ne, v) = le_dump(dir, &format!("s{s}-{nome}-{il}"))?;
        if ne[0] != larg || ne[1] != linhas || v.len() != larg * linhas {
            return Err(format!("s{s}-{nome}-{il}: forma {ne:?}, esperado [{larg}, {linhas}]"));
        }
        Ok(v)
    };
    let d = DumpFfn { linhas, xn, topk: pega("ffn_moe_topk", NU)?, shg: pega("ffn_shexp_gated", D)?, ffn: pega("ffn_out", D)? };
    if !finito(&d.xn) || !finito(&d.shg) || !finito(&d.ffn) || d.topk.iter().any(|v| *v < 0.0 || *v >= NE as f32 || v.fract() != 0.0) {
        return Err(format!("s{s}-*-{il}: dump não finito ou com id de expert inválido"));
    }
    Ok(d)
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

struct Pequenos {
    router: Vec<f32>,
    porta: Vec<f32>,
    gate_sh: Vec<u8>,
    up_sh: Vec<u8>,
    down_sh: Vec<u8>,
}

struct Exps {
    gate: Vec<u8>,
    up: Vec<u8>,
    down: Vec<u8>,
}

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

fn carrega_pequenos(c: &ConjuntoGguf, il: usize) -> Pequenos {
    let n = |s: &str| format!("blk.{il}.{s}");
    Pequenos {
        router: f32_tensor(c, &n("ffn_gate_inp.weight"), &[D as u64, NE as u64]),
        porta: f32_tensor(c, &n("ffn_gate_inp_shexp.weight"), &[D as u64]),
        gate_sh: q8_bytes(c, &n("ffn_gate_shexp.weight"), &[D, NSH]),
        up_sh: q8_bytes(c, &n("ffn_up_shexp.weight"), &[D, NSH]),
        down_sh: q8_bytes(c, &n("ffn_down_shexp.weight"), &[NSH, D]),
    }
}

fn carrega_exps(c: &ConjuntoGguf, il: usize) -> Exps {
    let n = |s: &str| format!("blk.{il}.{s}");
    Exps {
        gate: q8_bytes(c, &n("ffn_gate_exps.weight"), &[D, NFF, NE]),
        up: q8_bytes(c, &n("ffn_up_exps.weight"), &[D, NFF, NE]),
        down: q8_bytes(c, &n("ffn_down_exps.weight"), &[NFF, D, NE]),
    }
}

fn fatia_expert<'a>(b: &'a [u8], e: usize, linhas: usize, colunas: usize) -> &'a [u8] {
    let por = linhas * bytes_linha_q8_0(colunas).unwrap();
    &b[e * por..(e + 1) * por]
}

// -------------------------------------------------------------------------------------------------------------------------------
// Réplica local F32 da FFN do CPU (a conta de `qwen35.rs::ffn_impl`, fora do modo emulado) e oráculo f64 independente

/// Cópia local de `qwen35.rs::dot_f32` (privada e protegida por hash): produto escalar F32 com 8 acumuladores.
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

fn silu_cpu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn sigmoide_cpu(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

struct SaidaCpu {
    logits: Vec<f32>,
    probs: Vec<f32>,
    ids: Vec<usize>,
    pesos: Vec<f32>,
    moe_out: Vec<f32>,
    shg: Vec<f32>,
    ffn: Vec<f32>,
}

fn replica_f32(pool: &Pool, p: &Pequenos, e: &Exps, xn: &[f32]) -> SaidaCpu {
    let logits: Vec<f32> = (0..NE).map(|r| dot_f32_cpu(&p.router[r * D..(r + 1) * D], xn)).collect();
    let rot = decide(&logits, NU).expect("decide");
    let mut acc = vec![0f32; D];
    let (mut g, mut u, mut dn) = (vec![0f32; NFF], vec![0f32; NFF], vec![0f32; D]);
    for (slot, &ex) in rot.ids().iter().enumerate() {
        gemv_q8_0(pool, fatia_expert(&e.gate, ex, NFF, D), NFF, D, xn, &mut g).unwrap();
        gemv_q8_0(pool, fatia_expert(&e.up, ex, NFF, D), NFF, D, xn, &mut u).unwrap();
        for i in 0..NFF {
            g[i] = silu_cpu(g[i]) * u[i];
        }
        gemv_q8_0(pool, fatia_expert(&e.down, ex, D, NFF), D, NFF, &g, &mut dn).unwrap();
        for i in 0..D {
            if slot == 0 {
                acc[i] = dn[i] * rot.pesos()[slot];
            } else {
                acc[i] += dn[i] * rot.pesos()[slot];
            }
        }
    }
    let (mut sg, mut su, mut sh) = (vec![0f32; NSH], vec![0f32; NSH], vec![0f32; D]);
    gemv_q8_0(pool, &p.gate_sh, NSH, D, xn, &mut sg).unwrap();
    gemv_q8_0(pool, &p.up_sh, NSH, D, xn, &mut su).unwrap();
    for i in 0..NSH {
        sg[i] = silu_cpu(sg[i]) * su[i];
    }
    gemv_q8_0(pool, &p.down_sh, D, NSH, &sg, &mut sh).unwrap();
    let porta = sigmoide_cpu(dot_f32_cpu(&p.porta, xn));
    sh.iter_mut().for_each(|v| *v *= porta);
    let ffn: Vec<f32> = acc.iter().zip(&sh).map(|(a, b)| a + b).collect();
    SaidaCpu { logits, probs: rot.probs().to_vec(), ids: rot.ids().to_vec(), pesos: rot.pesos().to_vec(), moe_out: acc, shg: sh, ffn }
}

/// Produto Q8_0 x f64 (a linha dequantizada é exata em f32; a soma é em f64).
fn gemv_q8_f64(bytes: &[u8], linhas: usize, colunas: usize, x: &[f64]) -> Vec<f64> {
    let por = bytes_linha_q8_0(colunas).unwrap();
    (0..linhas)
        .map(|r| {
            let w = dequantiza_linha_q8_0(&bytes[r * por..(r + 1) * por], colunas).unwrap();
            w.iter().zip(x).map(|(&a, &b)| a as f64 * b).sum()
        })
        .collect()
}

struct SaidaF64 {
    probs: Vec<f64>,
    moe_out: Vec<f64>,
    shg: Vec<f64>,
    ffn: Vec<f64>,
}

/// Oráculo f64 do bloco, escrito à parte: roteador, softmax, pesos e SwiGLU em f64, experts na ordem de `ids` (os ids do CPU, para isolar o
/// arredondamento F32 das contas).
fn oraculo_f64(p: &Pequenos, e: &Exps, xn: &[f32], ids: &[usize]) -> SaidaF64 {
    let x: Vec<f64> = xn.iter().map(|&v| v as f64).collect();
    let logits: Vec<f64> = (0..NE).map(|r| p.router[r * D..(r + 1) * D].iter().zip(&x).map(|(&a, &b)| a as f64 * b).sum()).collect();
    let mx = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let ex: Vec<f64> = logits.iter().map(|&l| (l - mx).exp()).collect();
    let z: f64 = ex.iter().sum();
    let probs: Vec<f64> = ex.iter().map(|v| v / z).collect();
    let soma: f64 = ids.iter().map(|&i| probs[i]).sum::<f64>().max(6.103515625e-5);
    let silu = |v: f64| v / (1.0 + (-v).exp());
    let mut acc = vec![0f64; D];
    for &i in ids {
        let g = gemv_q8_f64(fatia_expert(&e.gate, i, NFF, D), NFF, D, &x);
        let u = gemv_q8_f64(fatia_expert(&e.up, i, NFF, D), NFF, D, &x);
        let h: Vec<f64> = g.iter().zip(&u).map(|(&a, &b)| silu(a) * b).collect();
        let dn = gemv_q8_f64(fatia_expert(&e.down, i, D, NFF), D, NFF, &h);
        for k in 0..D {
            acc[k] += dn[k] * (probs[i] / soma);
        }
    }
    let g = gemv_q8_f64(&p.gate_sh, NSH, D, &x);
    let u = gemv_q8_f64(&p.up_sh, NSH, D, &x);
    let h: Vec<f64> = g.iter().zip(&u).map(|(&a, &b)| silu(a) * b).collect();
    let sh = gemv_q8_f64(&p.down_sh, D, NSH, &h);
    let porta: f64 = p.porta.iter().zip(&x).map(|(&a, &b)| a as f64 * b).sum::<f64>();
    let porta = 1.0 / (1.0 + (-porta).exp());
    let shg: Vec<f64> = sh.iter().map(|v| v * porta).collect();
    let ffn: Vec<f64> = acc.iter().zip(&shg).map(|(a, b)| a + b).collect();
    SaidaF64 { probs, moe_out: acc, shg, ffn }
}

fn lcg(s: &mut u64) -> f32 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
}

fn vec_lcg(n: usize, seed: u64, amp: f32) -> Vec<f32> {
    let mut s = seed;
    (0..n).map(|_| lcg(&mut s) * amp).collect()
}

// -------------------------------------------------------------------------------------------------------------------------------
// Regra do quase-empate (G2a, com o limite derivado da calibração) e limites

/// Ids da diferença simétrica entre `a` e `b` e, se a troca é legal: cada id trocado tem, na probabilidade do CPU, distância à fronteira (média do
/// 8o e do 9o) de no máximo `lim` (o erro absoluto de probabilidade que o critério já admite para a GPU).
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
    /// Conjunto de experts diferente por quase-empate legal: medida registrada, fora do limite (o expert diferente muda a saída por construção).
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

/// As medidas que reprovam (status `ACIMA`), descritas para o log do veredito.
fn reprovadas(medidas: &[Medida]) -> Vec<String> {
    medidas
        .iter()
        .filter(|m| m.status() == "ACIMA")
        .map(|m| format!("{} L{} s{} t{} {} contra {}: {:.3e} > {:.3e}", m.caso, m.il, m.passo, m.token, m.op, m.referencia, m.valor, m.limite))
        .collect()
}

// -------------------------------------------------------------------------------------------------------------------------------
// Paralelismo simples sobre as camadas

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

/// Uma camada de um caso: grava `L<il>.tok.bin` e devolve a calibração (vazia em p4).
fn gera_camada(c: &ConjuntoGguf, p: &ParamsQwen35Moe, il: usize, caso: &str, dir: &Path, passos: &[usize], saida: &Path, calibra: bool) -> Calib {
    let cam = Camada::carrega(c, p, il as u32).expect("carregar a camada");
    let (peq, exps) = (carrega_pequenos(c, il), carrega_exps(c, il));
    let pool = Pool::new(2);
    let mut calib = Calib::new();
    let mut f = std::io::BufWriter::new(std::fs::File::create(saida.join(format!("L{il:02}.tok.bin"))).expect("tok.bin"));
    for (s, &ntok) in passos.iter().enumerate() {
        let dd = dump_ffn(dir, s, il, ntok).unwrap_or_else(|e| panic!("{e}"));
        for t in 0..ntok {
            let Some(row) = linha_dump(t, ntok, dd.linhas) else { continue };
            let xn = &dd.xn[row * D..(row + 1) * D];
            let mut tr: Traco = Vec::new();
            let out = cam.ffn(&pool, xn, Some(&mut tr)).expect("Camada::ffn");
            let r = replica_f32(&pool, &peq, &exps, xn);
            // a réplica (e o `decide` do módulo) tem de reproduzir BIT A BIT o traço do CPU congelado
            let ids_cpu: Vec<usize> = pega(&tr, "ffn_moe_topk").iter().map(|&v| v as usize).collect();
            assert_eq!(r.ids, ids_cpu, "camada {il} s{s} t{t}: top-8 da réplica diferente do CPU");
            assert_eq!(bits(&r.probs), bits(pega(&tr, "lastro.ffn_moe_probs")), "camada {il} s{s} t{t}: probabilidades");
            assert_eq!(bits(&r.pesos), bits(pega(&tr, "ffn_moe_weights_norm")), "camada {il} s{s} t{t}: pesos normalizados");
            assert_eq!(bits(&r.moe_out), bits(pega(&tr, "lastro.ffn_moe_out")), "camada {il} s{s} t{t}: soma dos experts");
            assert_eq!(bits(&r.shg), bits(pega(&tr, "ffn_shexp_gated")), "camada {il} s{s} t{t}: shared expert");
            assert_eq!(bits(&r.ffn), bits(&out), "camada {il} s{s} t{t}: ffn_out");
            assert_eq!(bits(&out), bits(pega(&tr, "ffn_out")));
            for (nome, v) in [("logits", &r.logits), ("moe_out", &r.moe_out), ("shexp_gated", &r.shg), ("ffn_out", &out)] {
                assert!(finito(v), "camada {il} s{s} t{t}: {nome} não finito no CPU");
            }
            let ids_dump: Vec<usize> = dd.topk[row * NU..(row + 1) * NU].iter().map(|&v| v as usize).collect();
            let diff_dump = troca_de_conjunto(&r.probs, &ids_cpu, &ids_dump, 0.0).0 > 0;
            let flag = if diff_dump { 1.0f32 } else { 0.0 };
            let ids_f: Vec<f32> = ids_cpu.iter().map(|&i| i as f32).collect();
            for v in [xn, &r.logits[..], &r.probs[..], &ids_f[..], &r.pesos[..], &r.moe_out[..], &r.shg[..], &out[..], &[flag][..]] {
                grava_f32(&mut f, v);
            }
            if calibra {
                let o = oraculo_f64(&peq, &exps, xn, &ids_cpu);
                atualiza(&mut calib, il, "probs", "f64", l2_rel(&r.probs, &para_f32(&o.probs)));
                atualiza(&mut calib, il, "probs_abs", "f64", abs_max(&r.probs, &para_f32(&o.probs)));
                atualiza(&mut calib, il, "moe_out", "f64", l2_rel(&r.moe_out, &para_f32(&o.moe_out)));
                atualiza(&mut calib, il, "shexp_gated", "f64", l2_rel(&r.shg, &para_f32(&o.shg)));
                atualiza(&mut calib, il, "ffn_out", "f64", l2_rel(&out, &para_f32(&o.ffn)));
                atualiza(&mut calib, il, "shexp_gated", "dump", l2_rel(&r.shg, &dd.shg[row * D..(row + 1) * D]));
                if !diff_dump {
                    atualiza(&mut calib, il, "ffn_out", "dump", l2_rel(&out, &dd.ffn[row * D..(row + 1) * D]));
                }
                // contagem informativa de tokens em que o CPU e o dump escolheram conjuntos diferentes (fora da calibração de `ffn_out` contra o dump)
                atualiza(&mut calib, il, "tokens_conjunto_diferente_do_dump", "info", 0.0);
                if diff_dump {
                    *calib.get_mut(&(il, "tokens_conjunto_diferente_do_dump", "info")).unwrap() += 1.0;
                }
            }
        }
    }
    f.flush().unwrap();
    let _ = caso;
    calib
}

#[test]
#[ignore = "CPU pesado: só com GROOT_GGUF, LASTRO_G4C_REF e LASTRO_G4C_CASO (p1, p2 ou p4)"]
fn g4c_gera_referencia_cpu() {
    let caso = std::env::var("LASTRO_G4C_CASO").unwrap_or_default();
    let gguf = std::env::var_os("GROOT_GGUF").map(PathBuf::from).filter(|p| p.exists());
    let raiz = std::env::var_os("LASTRO_G4C_REF").map(PathBuf::from);
    let (Some(gguf), Some(raiz)) = (gguf, raiz) else {
        assert!(!exige(), "LASTRO_EXIGE_MODELOS=1 e GROOT_GGUF/LASTRO_G4C_REF ausentes");
        eprintln!("IGNORADO: GROOT_GGUF ou LASTRO_G4C_REF ausente");
        return;
    };
    assert!(["p1", "p2", "p4"].contains(&caso.as_str()), "LASTRO_G4C_CASO={caso:?}: use p1, p2 ou p4");
    let dir = dump_dir(&caso);
    assert!(dir.join("ids.txt").exists(), "dump do caso ausente");
    let calibra = caso != "p4";
    let passos = tokens_por_passo(&dir).expect("ids.txt");
    let c = ConjuntoGguf::abrir(&gguf).expect("abrir o Groot");
    let p = ParamsQwen35Moe::de_conjunto(&c).expect("parâmetros");
    assert_eq!((p.camadas_sem_mtp() as usize, p.expert_count as usize, p.expert_used_count as usize, p.expert_feed_forward_length as usize, p.expert_shared_feed_forward_length as usize), (NCAM, NE, NU, NFF, NSH));
    let saida = raiz.join(&caso);
    std::fs::create_dir_all(&saida).expect("pasta de saída");
    let t0 = std::time::Instant::now();
    let trab: usize = std::env::var("LASTRO_G4C_TRAB").ok().and_then(|s| s.parse().ok()).unwrap_or(6);
    let partes = paralelo(NCAM, trab, &|il| {
        let r = gera_camada(&c, &p, il, &caso, &dir, &passos, &saida, calibra);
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
        if let Some(d) = std::env::var_os("LASTRO_G4C_CALIB") {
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
// Testes de CPU (rodam sempre)

#[test]
fn contagens_do_criterio() {
    assert_eq!(TOKENS_ESPERADOS, 4188);
    assert_eq!(MEDIDAS_ESPERADAS, 33_504);
    assert_eq!(REC, 8465);
    // tokens por caso: 9, 57 e 41 nas 39 camadas com uma linha por token; a camada 39 tem só o último token do passo 0 (1 + 4 em cada caso)
    assert_eq!(39 * (9 + 57 + 41) + 3 * 5, TOKENS_ESPERADOS);
    for (t, ntok, linhas, esperado) in [(4usize, 5usize, 1usize, Some(0usize)), (3, 5, 1, None), (0, 5, 5, Some(0)), (4, 5, 5, Some(4)), (0, 1, 1, Some(0))] {
        assert_eq!(linha_dump(t, ntok, linhas), esperado, "t {t} ntok {ntok} linhas {linhas}");
    }
}

#[test]
fn metrica_l2_relativa_e_nao_finito() {
    assert_eq!(l2_rel(&[1.0, 2.0], &[1.0, 2.0]), 0.0);
    assert!((l2_rel(&[1.1, 2.0], &[1.0, 2.0]) - (0.01f64 / 5.0).sqrt()).abs() < 1e-6);
    assert_eq!(l2_rel(&[3.0, 4.0], &[0.0, 0.0]), 5.0);
    assert_eq!(l2_rel(&[f32::NAN], &[1.0]), f64::INFINITY);
    assert_eq!(l2_rel(&[1.0], &[f32::INFINITY]), f64::INFINITY);
    assert_eq!(abs_max(&[f32::NAN], &[1.0]), f64::INFINITY);
    assert!((abs_max(&[1.0, 2.5], &[1.0, 2.0]) - 0.5).abs() < 1e-12);
}

#[test]
fn limite_e_piso_e_fator() {
    let mut m: CalibLida = BTreeMap::new();
    m.insert((3, "moe_out".to_string(), "f64".to_string()), 1e-9);
    m.insert((3, "ffn_out".to_string(), "dump".to_string()), 3e-4);
    m.insert((3, "probs_abs".to_string(), "f64".to_string()), 2e-7);
    assert_eq!(limite(&m, 3, "moe_out", "cpu"), ATOL, "calibração minúscula: vale o piso");
    assert!((limite(&m, 3, "ffn_out", "dump") - 6e-4).abs() < 1e-15, "K_D vezes a calibração");
    assert!((limite_prob_abs(&m, 3) - K_C * 2e-7).abs() < 1e-18);
    m.insert((7, "moe_out".to_string(), "f64".to_string()), 1e-6);
    assert!((limite(&m, 7, "moe_out", "cpu") - K_C * 1e-6).abs() < 1e-18);
}

#[test]
fn quase_empate_so_vale_para_ids_trocados_na_fronteira() {
    let mut probs = vec![0.0f32; NE];
    for (i, p) in [0.24, 0.2, 0.1, 0.08, 0.07, 0.06, 0.05, 0.04004, 0.04].iter().enumerate() {
        probs[i] = *p;
    }
    let base: Vec<usize> = (0..8).collect();
    let (n, legal) = troca_de_conjunto(&probs, &base, &base, 1e-7);
    assert_eq!((n, legal), (0, true));
    // troca entre o 8o (id 7) e o 9o (id 8): distância à fronteira de 2e-5; legal com limite 1e-4, ilegal com limite 1e-6
    let outro = vec![0, 1, 2, 3, 4, 5, 6, 8];
    assert_eq!(troca_de_conjunto(&probs, &base, &outro, 1e-4), (1, true));
    assert_eq!(troca_de_conjunto(&probs, &base, &outro, 1e-6), (1, false));
    // a troca tira o 1o colocado e põe um id de probabilidade zero: nunca é legal, mesmo com a margem 8o-9o minúscula
    let ruim = vec![127, 1, 2, 3, 4, 5, 6, 7];
    assert!(!troca_de_conjunto(&probs, &base, &ruim, 1e-4).1);
}

#[test]
fn medida_com_troca_fica_fora_do_limite_mas_nan_continua_acima() {
    let m = |valor: f64, troca: bool| Medida { caso: "p1".into(), il: 0, op: "ffn_out", referencia: "cpu", passo: 0, token: 0, valor, limite: 1e-6, troca };
    assert_eq!(m(1e-7, false).status(), "ok");
    assert_eq!(m(1e-3, false).status(), "ACIMA");
    assert_eq!(m(f64::INFINITY, false).status(), "ACIMA");
    assert_eq!(m(0.5, true).status(), "troca", "finito acima do limite numa troca legal continua `troca`");
    for ruim in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for troca in [false, true] {
            assert_eq!(m(ruim, troca).status(), "ACIMA", "{ruim} troca={troca}");
        }
    }
    // a lista de reprovação do veredito (`reprovadas`) inclui a medida não finita de `moe_out`/`ffn_out` marcada como troca
    let mut lista = vec![m(0.5, true), m(1e-7, false)];
    assert!(reprovadas(&lista).is_empty());
    for op in ["moe_out", "ffn_out"] {
        lista.push(Medida { op, ..m(f64::NAN, true) });
    }
    assert_eq!(reprovadas(&lista).len(), 2);
}

/// Pesos sintéticos pequenos, só para provar que a réplica F32 acompanha o oráculo f64 e o `decide` do módulo.
fn q8_aleatorio(linhas: usize, colunas: usize, semente: u64) -> Vec<u8> {
    let mut s = semente;
    let mut v = Vec::new();
    for _ in 0..linhas * (colunas / 32) {
        let d = half_f16(0.01 + 0.01 * (lcg(&mut s) + 1.0));
        v.extend_from_slice(&d);
        for _ in 0..32 {
            v.push((lcg(&mut s) * 100.0) as i8 as u8);
        }
    }
    v
}

fn half_f16(x: f32) -> [u8; 2] {
    cutile::half::f16::from_f32(x).to_bits().to_le_bytes()
}

#[test]
fn oraculo_f64_com_um_unico_expert_soma_o_shared_e_pesos_somam_um() {
    // formas do Groot com pesos sintéticos; os testes de CPU não tocam o GGUF real
    let p = Pequenos { router: vec_lcg(NE * D, 1, 0.05), porta: vec_lcg(D, 2, 0.05), gate_sh: q8_aleatorio(NSH, D, 3), up_sh: q8_aleatorio(NSH, D, 4), down_sh: q8_aleatorio(D, NSH, 5) };
    let e = Exps { gate: q8_aleatorio(NFF * NE, D, 6), up: q8_aleatorio(NFF * NE, D, 7), down: q8_aleatorio(D * NE, NFF, 8) };
    let xn = vec_lcg(D, 9, 1.0);
    let pool = Pool::new(2);
    let r = replica_f32(&pool, &p, &e, &xn);
    assert_eq!(r.ids.len(), NU);
    assert!((r.pesos.iter().sum::<f32>() - 1.0).abs() < 1e-5, "pesos normalizados somam 1");
    let o = oraculo_f64(&p, &e, &xn, &r.ids);
    let (a, b) = (l2_rel(&r.probs, &para_f32(&o.probs)), l2_rel(&r.ffn, &para_f32(&o.ffn)));
    assert!(a < 1e-5 && b < 1e-4, "réplica F32 longe do oráculo f64: probs {a:e}, ffn {b:e}");
    assert!(l2_rel(&r.moe_out, &para_f32(&o.moe_out)) < 1e-4 && l2_rel(&r.shg, &para_f32(&o.shg)) < 1e-4);
    // com os pesos do roteador zerados as probabilidades são uniformes
    let mut p0 = Pequenos { router: vec![0.0; NE * D], ..p };
    let o0 = oraculo_f64(&p0, &e, &xn, &[0, 1, 2, 3, 4, 5, 6, 7]);
    assert!(o0.probs.iter().all(|&v| (v - 1.0 / NE as f64).abs() < 1e-15));
    p0.porta = vec![0.0; D];
    let o1 = oraculo_f64(&p0, &e, &xn, &[0]);
    // com um expert só o peso normalizado vale 1 e a porta vale 1/2
    let porta_meia: Vec<f64> = o1.shg.clone();
    assert!(porta_meia.iter().all(|v| v.is_finite()));
    assert!(o1.moe_out.iter().all(|v| v.is_finite()));
}

// --- cache com dispositivo falso: `com_lote` pede, confere, trabalha e libera SEMPRE

struct TmpDir(PathBuf);
impl TmpDir {
    fn novo(nome: &str) -> TmpDir {
        let base = std::env::var_os("TMPDIR").map(PathBuf::from).unwrap_or_else(std::env::temp_dir);
        let p = base.join(format!("g4c-{nome}-{}", std::process::id()));
        std::fs::create_dir_all(&p).unwrap();
        TmpDir(p)
    }
}
impl Drop for TmpDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn s(v: &mut Vec<u8>, t: &str) {
    v.extend_from_slice(&(t.len() as u64).to_le_bytes());
    v.extend_from_slice(t.as_bytes());
}

const E: usize = 8;
const H: usize = 64;
const I: usize = 32;

/// GGUF v3 sintético com os três tensores de experts Q8_0 de 2 camadas (hidden 64, inter 32, 8 experts).
fn gguf_sintetico(dir: &Path) -> PathBuf {
    let mut tensores: Vec<(String, Vec<u64>, usize)> = Vec::new();
    for l in 0..2 {
        let gu = I * (H / 32 * 34) * E;
        let dn = H * (I / 32 * 34) * E;
        tensores.push((format!("blk.{l}.ffn_gate_exps.weight"), vec![H as u64, I as u64, E as u64], gu));
        tensores.push((format!("blk.{l}.ffn_up_exps.weight"), vec![H as u64, I as u64, E as u64], gu));
        tensores.push((format!("blk.{l}.ffn_down_exps.weight"), vec![I as u64, H as u64, E as u64], dn));
    }
    let mut cab = Vec::new();
    cab.extend_from_slice(b"GGUF");
    cab.extend_from_slice(&3u32.to_le_bytes());
    cab.extend_from_slice(&(tensores.len() as u64).to_le_bytes());
    cab.extend_from_slice(&0u64.to_le_bytes());
    let mut off = 0u64;
    for (n, d, b) in &tensores {
        s(&mut cab, n);
        cab.extend_from_slice(&(d.len() as u32).to_le_bytes());
        for x in d {
            cab.extend_from_slice(&x.to_le_bytes());
        }
        cab.extend_from_slice(&8u32.to_le_bytes());
        cab.extend_from_slice(&off.to_le_bytes());
        off += (*b as u64).div_ceil(32) * 32;
    }
    while cab.len() % 32 != 0 {
        cab.push(0);
    }
    let mut st = 0xC0FFEEu64;
    cab.extend((0..off).map(|_| (lcg(&mut st) * 100.0) as i8 as u8));
    let p = dir.join("sintetico.gguf");
    std::fs::write(&p, &cab).unwrap();
    p
}

const BASE: u64 = 0x1000_0000;

struct Falso {
    arena: Vec<u8>,
    staging: u64,
}

impl Dispositivo for Falso {
    fn alocar(&mut self, bytes: u64) -> Result<u64, ErroCache> {
        while self.arena.len() % 256 != 0 {
            self.arena.push(0);
        }
        let a = BASE + self.arena.len() as u64;
        self.arena.resize(self.arena.len() + bytes as usize, 0xEE);
        Ok(a)
    }
    fn staging_bytes(&self) -> u64 {
        self.staging
    }
    fn copiar_para_device(&mut self, dst: u64, partes: &[&[u8]]) -> Result<(), ErroCache> {
        let mut o = (dst - BASE) as usize;
        for p in partes {
            self.arena[o..o + p.len()].copy_from_slice(p);
            o += p.len();
        }
        Ok(())
    }
    fn sincronizar(&mut self) -> Result<(), ErroCache> {
        Ok(())
    }
    fn ler_device(&mut self, addr: u64, out: &mut [u8]) -> Result<(), ErroCache> {
        let o = (addr - BASE) as usize;
        out.copy_from_slice(&self.arena[o..o + out.len()]);
        Ok(())
    }
}

const ITEM: u64 = (2 * I * (H / 32 * 34) + H * (I / 32 * 34)) as u64;

fn cache_falso(dir: &TmpDir, slots: u64, pouso: u64) -> CacheExperts<Falso> {
    let p = gguf_sintetico(&dir.0);
    let c = ConjuntoGguf::abrir(&p).expect("abrir o GGUF");
    // SAFETY: arquivo de teste, só nosso, não é alterado enquanto a fonte vive.
    let f = Arc::new(unsafe { FonteExperts::de_conjunto(&c, 2) }.expect("fonte"));
    let cfg = ConfigCache { orcamento_bytes: slots * ITEM, pouso_bytes: pouso * ITEM, politica: PoliticaCache::SemDespejoNoPrefill, registrar_eventos: false };
    CacheExperts::novo(f, cfg, Falso { arena: Vec::new(), staging: 1 << 20 }).expect("cache")
}

fn nada_preso(c: &CacheExperts<Falso>) {
    let d = c.diagnostico();
    assert_eq!((d.lotes_abertos, d.pinos, d.pouso_ocupados), (0, 0, 0), "o cache ficou com lote, pino ou pouso preso: {d:?}");
}

#[test]
fn com_lote_libera_no_sucesso_e_acha_cada_expert_pelo_id() {
    let t = TmpDir::novo("sucesso");
    let mut c = cache_falso(&t, 4, 2);
    // o expert 1 já está residente; a ordem das entradas do lote não é a do top-k, então o módulo acha cada expert pelo id
    let l = c.pedir(0, &[1], Fase::Decode, 0).unwrap();
    c.liberar(l).unwrap();
    let ids = [3usize, 1, 2];
    let ordem = com_lote(&mut c, 0, &ids, Fase::Decode, 1, |lote| {
        assert_eq!(lote.entradas().len(), 3);
        assert!(lote.entradas().iter().find(|en| en.expert() == 1).unwrap().acerto(), "o expert 1 estava residente");
        for &e in &ids {
            let ent = lote.entradas().iter().find(|en| en.expert() == e).expect("achado pelo id");
            assert_eq!(ent.camada(), 0);
        }
        Ok(lote.entradas().iter().map(|e| e.expert()).collect::<Vec<_>>())
    })
    .unwrap();
    let mut ordenado = ordem.clone();
    ordenado.sort();
    assert_eq!(ordenado, vec![1, 2, 3]);
    nada_preso(&c);
}

#[test]
fn com_lote_libera_quando_o_trabalho_falha() {
    let t = TmpDir::novo("falha");
    let mut c = cache_falso(&t, 4, 2);
    let r: Result<(), ErroMoeGpu> = com_lote(&mut c, 0, &[0, 1], Fase::Decode, 1, |_| Err(ErroMoeGpu::Cuda("falha injetada".into())));
    assert!(matches!(r, Err(ErroMoeGpu::Cuda(ref m)) if m.contains("injetada")));
    nada_preso(&c);
    // o cache continua usável e os experts do lote que falhou ficaram residentes (a cópia terminou antes do trabalho)
    assert!(c.residente(0, 0) && c.residente(0, 1));
    com_lote(&mut c, 0, &[0, 1], Fase::Decode, 2, |lote| Ok(assert!(lote.entradas().iter().all(|e| e.acerto())))).unwrap();
    nada_preso(&c);
}

#[test]
fn com_lote_pedido_invalido_e_pouso_cheio_nao_deixam_nada_preso() {
    let t = TmpDir::novo("pedido");
    let mut c = cache_falso(&t, 1, 2);
    let r = com_lote(&mut c, 0, &[E], Fase::Decode, 1, |_| Ok(()));
    assert!(matches!(r, Err(ErroMoeGpu::Cache(ErroCache::Pedido(_)))), "{r:?}");
    let r = com_lote(&mut c, 7, &[0], Fase::Decode, 1, |_| Ok(()));
    assert!(matches!(r, Err(ErroMoeGpu::Cache(ErroCache::Pedido(_)))), "{r:?}");
    let r = com_lote(&mut c, 0, &[1, 1], Fase::Decode, 1, |_| Ok(()));
    assert!(matches!(r, Err(ErroMoeGpu::Cache(ErroCache::Pedido(_)))), "{r:?}");
    nada_preso(&c);
    // 1 slot e 2 de pouso: 6 experts distintos em decode = 1 admitido + 5 faltas sem slot > 2 de pouso
    let r = com_lote(&mut c, 0, &[0, 1, 2, 3, 4, 5], Fase::Decode, 2, |_| Ok(()));
    assert!(matches!(r, Err(ErroMoeGpu::Cache(ErroCache::PousoCheio { .. }))), "{r:?}");
    nada_preso(&c);
    com_lote(&mut c, 0, &[0, 1], Fase::Decode, 3, |_| Ok(())).unwrap();
    nada_preso(&c);
}

#[test]
fn liberar_recusado_devolve_o_lote_no_erro() {
    // um lote pedido a OUTRO cache e liberado neste: o cache recusa e o lote volta dentro do erro (nenhum recurso se perde)
    let t = TmpDir::novo("outro");
    let mut a = cache_falso(&t, 4, 2);
    let l = a.pedir(0, &[0], Fase::Decode, 0).unwrap();
    let mut b = cache_falso(&t, 4, 2);
    let (e, l) = b.liberar(l).unwrap_err();
    assert!(matches!(e, ErroCache::Pedido(_)));
    let erro = ErroMoeGpu::LiberarFalhou { erro: e, lote: l, anterior: Some("x".into()) };
    assert!(erro.to_string().contains("recusou"));
    let ErroMoeGpu::LiberarFalhou { lote, .. } = erro else { unreachable!() };
    a.liberar(lote).unwrap();
    nada_preso(&a);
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

fn dims_groot() -> DimsMoe {
    DimsMoe { n_embd: D, n_expert: NE, n_usados: NU, n_ff_exp: NFF, n_ff_shexp: NSH }
}

fn cache_gpu(f: &Arc<FonteExperts>, s: &Arc<cuda_core::Stream>, slots: u64, pouso: u64) -> CacheExperts<DispositivoCuda> {
    let item = f.bytes_expert(0);
    let dev = DispositivoCuda::novo(s.clone(), 16 << 20).unwrap_or_else(|e| falha_gpu(&format!("dispositivo: {e}")));
    let cfg = ConfigCache { orcamento_bytes: slots * item, pouso_bytes: pouso * item, politica: PoliticaCache::SemDespejoNoPrefill, registrar_eventos: false };
    CacheExperts::novo(f.clone(), cfg, dev).unwrap_or_else(|e| falha_gpu(&format!("cache: {e}")))
}

fn pesos_gpu(p: &Pequenos) -> PesosMoe<'_> {
    PesosMoe { router: &p.router, gate_inp_shexp: &p.porta, gate_shexp: &p.gate_sh, up_shexp: &p.up_sh, down_shexp: &p.down_sh }
}

#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1 (janela controlada)"]
fn gpu_moe_erros_cache_e_determinismo() {
    let Some(s) = sessao() else { return };
    let gguf = std::env::var_os("GROOT_GGUF").map(PathBuf::from).filter(|p| p.exists());
    let Some(gguf) = gguf else {
        println!("VEREDITO: SEM PROVA (GROOT_GGUF ausente)");
        panic!("SEM PROVA: GROOT_GGUF ausente");
    };
    let c = ConjuntoGguf::abrir(&gguf).expect("SEM PROVA: abrir o Groot");
    // SAFETY: o GGUF do modelo é somente leitura e nenhum teste o altera.
    let f = Arc::new(unsafe { FonteExperts::de_conjunto(&c, NCAM) }.expect("fonte do Groot"));
    let peq = carrega_pequenos(&c, 0);
    let gpu = MoeGpu::novo(&s, dims_groot(), 0, &pesos_gpu(&peq)).unwrap_or_else(|e| falha_gpu(&format!("MoeGpu::novo: {e}")));
    let mut scr = MoeRascunho::novo(&s, dims_groot()).unwrap_or_else(|e| falha_gpu(&format!("rascunho: {e}")));
    let xn = vec_lcg(D, 77, 1.0);
    let diag_limpo = |cache: &CacheExperts<DispositivoCuda>| {
        let d = cache.diagnostico();
        assert_eq!((d.lotes_abertos, d.pinos, d.pouso_ocupados), (0, 0, 0), "lote, pino ou pouso preso: {d:?}");
    };
    // acerto e falta dão os MESMOS bits (o cache não muda o número): 1a chamada = faltas, 2a = acertos
    let mut cache = cache_gpu(&f, &s, 32, 16);
    let (r1, o1) = gpu.passo(&s, &mut scr, &mut cache, &xn, Fase::Decode, 1).unwrap_or_else(|e| falha_gpu(&format!("passo 1: {e}")));
    let faltas = cache.metricas().misses;
    diag_limpo(&cache);
    let (r2, o2) = gpu.passo(&s, &mut scr, &mut cache, &xn, Fase::Decode, 2).unwrap_or_else(|e| falha_gpu(&format!("passo 2: {e}")));
    assert_eq!(cache.metricas().misses, faltas, "a 2a chamada devia ser só acertos");
    assert_eq!(r1.ids(), r2.ids());
    assert_eq!((bits(&o1.moe_out), bits(&o1.shexp_gated), bits(&o1.ffn_out)), (bits(&o2.moe_out), bits(&o2.shexp_gated), bits(&o2.ffn_out)), "acerto e falta deram números diferentes");
    assert!(finito(&o1.ffn_out) && finito(&o1.moe_out) && finito(&o1.shexp_gated));
    diag_limpo(&cache);
    // os mesmos bits com os experts na área de pouso (cache de 1 slot e pouso de 8): bypass dos 7 que não cabem
    let mut cache_b = cache_gpu(&f, &s, 1, 8);
    let (_, o3) = gpu.passo(&s, &mut scr, &mut cache_b, &xn, Fase::Decode, 1).unwrap_or_else(|e| falha_gpu(&format!("passo no pouso: {e}")));
    assert!(cache_b.metricas().bypass >= 7, "esperava experts em bypass, métricas {:?}", cache_b.metricas());
    assert_eq!(bits(&o1.ffn_out), bits(&o3.ffn_out), "slot e pouso deram números diferentes");
    diag_limpo(&cache_b);
    // pouso cheio: 1 slot e 2 de pouso com 8 experts = erro do cache, nenhum lote preso, e o módulo continua usável
    let mut cache_c = cache_gpu(&f, &s, 1, 2);
    match gpu.passo(&s, &mut scr, &mut cache_c, &xn, Fase::Decode, 1) {
        Err(ErroMoeGpu::Cache(ErroCache::PousoCheio { .. })) => {}
        outro => panic!("esperava PousoCheio, veio {:?}", outro.map(|_| ())),
    }
    diag_limpo(&cache_c);
    let (_, o4) = gpu.passo(&s, &mut scr, &mut cache, &xn, Fase::Decode, 3).unwrap_or_else(|e| falha_gpu(&format!("passo depois do erro: {e}")));
    assert_eq!(bits(&o1.ffn_out), bits(&o4.ffn_out));
    // entradas recusadas antes de qualquer lançamento: tamanho errado, não finito, rascunho de outras dimensões
    assert!(matches!(gpu.roteia(&s, &mut scr, &xn[1..]), Err(ErroMoeGpu::Forma(_))));
    let mut ruim = xn.clone();
    ruim[3] = f32::NAN;
    assert!(matches!(gpu.roteia(&s, &mut scr, &ruim), Err(ErroMoeGpu::Forma(_))));
    assert!(matches!(gpu.bloco(&s, &mut scr, &mut cache, &ruim, &r1, Fase::Decode, 4), Err(ErroMoeGpu::Forma(_))));
    diag_limpo(&cache);
    // camada do cache diferente da do MoeGpu com a mesma forma: o `MoeGpu` da camada 1 pede a camada 1 (nada pode ficar preso)
    let gpu1 = MoeGpu::novo(&s, dims_groot(), 1, &pesos_gpu(&carrega_pequenos(&c, 1))).unwrap_or_else(|e| falha_gpu(&format!("MoeGpu::novo L1: {e}")));
    let (_, o5) = gpu1.passo(&s, &mut scr, &mut cache, &xn, Fase::Prefill, 5).unwrap_or_else(|e| falha_gpu(&format!("passo L1: {e}")));
    assert!(finito(&o5.ffn_out));
    diag_limpo(&cache);
    eprintln!("DIAGNOSTICO cache: {:?}", cache.metricas());
}

#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1 (janela controlada)"]
fn gpu_moe_camada_a_camada() {
    let Some(s) = sessao() else { return };
    let gguf = std::env::var_os("GROOT_GGUF").map(PathBuf::from).filter(|p| p.exists());
    let raiz = std::env::var_os("LASTRO_G4C_REF").map(PathBuf::from);
    let calib_p = std::env::var_os("LASTRO_G4C_CALIB_TSV").map(PathBuf::from);
    let (Some(gguf), Some(raiz), Some(calib_p)) = (gguf, raiz, calib_p) else {
        println!("VEREDITO: SEM PROVA (GROOT_GGUF, LASTRO_G4C_REF ou LASTRO_G4C_CALIB_TSV ausente)");
        panic!("SEM PROVA: variáveis ausentes");
    };
    let casos: Vec<String> = std::env::var("LASTRO_G4C_CASOS").unwrap_or_else(|_| "p1,p2,p4".into()).split(',').map(|s| s.trim().to_string()).collect();
    let calib = le_tsv_calib(&calib_p);
    let c = ConjuntoGguf::abrir(&gguf).expect("SEM PROVA: abrir o Groot");
    let p = ParamsQwen35Moe::de_conjunto(&c).expect("parâmetros");
    assert_eq!((p.camadas_sem_mtp() as usize, p.expert_count as usize, p.expert_used_count as usize, p.expert_feed_forward_length as usize, p.expert_shared_feed_forward_length as usize), (NCAM, NE, NU, NFF, NSH), "SEM PROVA: dimensões do GGUF diferentes das do critério");
    // SAFETY: o GGUF do modelo é somente leitura e nenhum teste o altera.
    let f = Arc::new(unsafe { FonteExperts::de_conjunto(&c, NCAM) }.expect("SEM PROVA: fonte do Groot"));
    // 64 slots (214 MB) e 16 de pouso: o cache faz acertos, faltas com despejo no decode e bypass no prefill; não muda nenhum número
    let mut cache = cache_gpu(&f, &s, 64, 16);
    let mut rasc = MoeRascunho::novo(&s, dims_groot()).unwrap_or_else(|e| falha_gpu(&format!("rascunho: {e}")));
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
            let ref_tok = match std::fs::read(raiz.join(caso).join(format!("L{il:02}.tok.bin"))) {
                Ok(b) => f32s_le(&b),
                Err(e) => {
                    sem_prova.push(format!("{caso} L{il}: tok.bin: {e}"));
                    continue;
                }
            };
            let peq = carrega_pequenos(&c, il);
            let gpu = MoeGpu::novo(&s, dims_groot(), il, &pesos_gpu(&peq)).unwrap_or_else(|e| falha_gpu(&format!("MoeGpu::novo: {e}")));
            let lim_p = limite_prob_abs(&calib, il);
            let mut idx = 0usize;
            let mut ok_camada = true;
            for (st, &ntok) in passos.iter().enumerate() {
                let dd = match dump_ffn(&dir, st, il, ntok) {
                    Ok(d) => d,
                    Err(e) => {
                        sem_prova.push(format!("{caso} L{il} s{st}: {e}"));
                        ok_camada = false;
                        break;
                    }
                };
                for t in 0..ntok {
                    let Some(row) = linha_dump(t, ntok, dd.linhas) else { continue };
                    if (idx + 1) * REC > ref_tok.len() {
                        sem_prova.push(format!("{caso} L{il}: tok.bin curto demais"));
                        ok_camada = false;
                        break;
                    }
                    let r = &ref_tok[idx * REC..(idx + 1) * REC];
                    idx += 1;
                    let (xn_ref, r) = r.split_at(D);
                    let (_logits_c, r) = r.split_at(NE);
                    let (probs_c, r) = r.split_at(NE);
                    let (ids_c, r) = r.split_at(NU);
                    let (_pesos_c, r) = r.split_at(NU);
                    let (moe_c, r) = r.split_at(D);
                    let (shg_c, r) = r.split_at(D);
                    let (ffn_c, r) = r.split_at(D);
                    let flag = r[0];
                    if !finito(xn_ref) || !finito(probs_c) || !finito(moe_c) || !finito(shg_c) || !finito(ffn_c) {
                        sem_prova.push(format!("{caso} L{il} s{st} t{t}: referência não finita"));
                        ok_camada = false;
                        break;
                    }
                    let xn_dump = &dd.xn[row * D..(row + 1) * D];
                    // prova bit a bit: a entrada do gerador é a entrada que a GPU recebe (o attn_post_norm do dump)
                    if bits(xn_ref) != bits(xn_dump) {
                        sem_prova.push(format!("{caso} L{il} s{st} t{t}: a entrada gravada pelo gerador difere do dump"));
                        ok_camada = false;
                        break;
                    }
                    let ids_cpu: Vec<usize> = ids_c.iter().map(|&v| v as usize).collect();
                    let ids_dump: Vec<usize> = dd.topk[row * NU..(row + 1) * NU].iter().map(|&v| v as usize).collect();
                    let flag_cd = troca_de_conjunto(probs_c, &ids_cpu, &ids_dump, 0.0).0 > 0;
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
                    let rot = gpu.roteia(&s, &mut rasc, xn_dump).unwrap_or_else(|e| falha_gpu(&format!("roteia: {e}")));
                    let saidas = gpu.bloco(&s, &mut rasc, &mut cache, xn_dump, &rot, fase, geracao).unwrap_or_else(|e| falha_gpu(&format!("bloco: {e}")));
                    tokens += 1;
                    let (nd_c, legal_c) = troca_de_conjunto(probs_c, rot.ids(), &ids_cpu, lim_p);
                    let troca_gc = nd_c > 0;
                    if troca_gc {
                        trocas += 1;
                    }
                    let (nd_d, _) = troca_de_conjunto(probs_c, rot.ids(), &ids_dump, lim_p);
                    let mut anota = |op: &'static str, referencia: &'static str, v: f64, lim: f64, troca: bool| {
                        medidas.push(Medida { caso: caso.clone(), il, op, referencia, passo: st, token: t, valor: v, limite: lim, troca });
                    };
                    let m = |a: &[f32], rf: &[f32]| if finito(a) { l2_rel(a, rf) } else { f64::INFINITY };
                    // contra o CPU
                    anota("probs", "cpu", m(rot.probs(), probs_c), limite(&calib, il, "probs", "cpu"), false);
                    // `topk_ids`: o valor é o número de ids diferentes (limite 0); só a troca legal pela regra do quase-empate fica fora do limite
                    anota("topk_ids", "cpu", nd_c as f64, 0.0, troca_gc && legal_c);
                    anota("moe_out", "cpu", m(&saidas.moe_out, moe_c), limite(&calib, il, "moe_out", "cpu"), troca_gc && legal_c);
                    anota("shexp_gated", "cpu", m(&saidas.shexp_gated, shg_c), limite(&calib, il, "shexp_gated", "cpu"), false);
                    anota("ffn_out", "cpu", m(&saidas.ffn_out, ffn_c), limite(&calib, il, "ffn_out", "cpu"), troca_gc && legal_c);
                    // contra o dump (a escolha do llama.cpp pode diferir da do CPU por quase-empate: marca `flag_cd`, medida pela calibração)
                    anota("topk_ids", "dump", nd_d as f64, 0.0, nd_d > 0 && (troca_gc && legal_c || flag_cd));
                    anota("shexp_gated", "dump", m(&saidas.shexp_gated, &dd.shg[row * D..(row + 1) * D]), limite(&calib, il, "shexp_gated", "dump"), false);
                    anota("ffn_out", "dump", m(&saidas.ffn_out, &dd.ffn[row * D..(row + 1) * D]), limite(&calib, il, "ffn_out", "dump"), (troca_gc && legal_c) || flag_cd);
                }
                if !ok_camada {
                    break;
                }
            }
            if ok_camada && idx * REC != ref_tok.len() {
                sem_prova.push(format!("{caso} L{il}: tok.bin com {} registros, o dump pede {idx}", ref_tok.len() / REC));
            }
            eprintln!("{caso} L{il} feita ({:.0} s)", t0.elapsed().as_secs_f64());
        }
    }
    let d = cache.diagnostico();
    let preso = (d.lotes_abertos, d.pinos, d.pouso_ocupados) != (0, 0, 0);
    // tabela completa
    let mut tsv = String::from("caso\tcamada\tpasso\ttoken\top\treferencia\tvalor\tlimite\tstatus\n");
    for m in &medidas {
        tsv.push_str(&format!("{}\t{}\t{}\t{}\t{}\t{}\t{:.6e}\t{:.6e}\t{}\n", m.caso, m.il, m.passo, m.token, m.op, m.referencia, m.valor, m.limite, m.status()));
    }
    let acima = reprovadas(&medidas);
    if let Some(sai) = std::env::var_os("LASTRO_G4C_SAIDA") {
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
    println!("medidas: {}; acima do limite: {}; tokens: {tokens}; trocas de conjunto (quase-empate legal): {trocas}; tokens com a marca CPU-dump: {marcas_cd}; tempo {:.0} s", medidas.len(), acima.len(), t0.elapsed().as_secs_f64());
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

// -------------------------------------------------------------------------------------------------------------------------------
// Proxy em CPU da GPU (somas em árvore, exp com erro de 2 ulp, FMA) contra as referências gravadas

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

fn mac(acc: f32, a: f32, b: f32, fma: bool) -> f32 {
    if fma {
        a.mul_add(b, acc)
    } else {
        acc + a * b
    }
}

/// Produto do roteador como o kernel: 256 pistas com soma sequencial nas fatias de 256 colunas e redução em árvore.
fn proxy_linha_f32(w: &[f32], x: &[f32], fma: bool) -> f32 {
    let mut pistas = [0f32; 256];
    for j in 0..w.len() / 256 {
        for l in 0..256 {
            pistas[l] = mac(pistas[l], w[j * 256 + l], x[j * 256 + l], fma);
        }
    }
    soma_pares(&pistas)
}

/// Produto Q8_0 como o kernel do G1g: 32 pistas com soma sequencial sobre os blocos (`(q*d)*x`), redução em árvore.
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

struct ProxySaida {
    probs: Vec<f32>,
    ids: Vec<usize>,
    moe_out: Vec<f32>,
    shg: Vec<f32>,
    ffn: Vec<f32>,
}

fn proxy_moe(p: &Pequenos, e: &Exps, xn: &[f32], fma: bool, ulps: f32) -> ProxySaida {
    let logits: Vec<f32> = (0..NE).map(|r| proxy_linha_f32(&p.router[r * D..(r + 1) * D], xn, fma)).collect();
    let rot = decide(&logits, NU).expect("decide");
    let silu = |x: f32, i: usize| x / (1.0 + exp_gpu(-x, i, ulps));
    let mut acc = vec![0f32; D];
    for (slot, &ex) in rot.ids().iter().enumerate() {
        let g = proxy_gemv_q8(fatia_expert(&e.gate, ex, NFF, D), NFF, D, xn, fma);
        let u = proxy_gemv_q8(fatia_expert(&e.up, ex, NFF, D), NFF, D, xn, fma);
        let h: Vec<f32> = (0..NFF).map(|i| silu(g[i], i) * u[i]).collect();
        let dn = proxy_gemv_q8(fatia_expert(&e.down, ex, D, NFF), D, NFF, &h, fma);
        for i in 0..D {
            acc[i] = mac(acc[i], dn[i], rot.pesos()[slot], fma);
        }
    }
    let g = proxy_gemv_q8(&p.gate_sh, NSH, D, xn, fma);
    let u = proxy_gemv_q8(&p.up_sh, NSH, D, xn, fma);
    let h: Vec<f32> = (0..NSH).map(|i| silu(g[i], i) * u[i]).collect();
    let sh = proxy_gemv_q8(&p.down_sh, D, NSH, &h, fma);
    let porta = 1.0 / (1.0 + exp_gpu(-proxy_linha_f32(&p.porta, xn, fma), 0, ulps));
    let shg: Vec<f32> = sh.iter().map(|v| v * porta).collect();
    let ffn: Vec<f32> = acc.iter().zip(&shg).map(|(a, b)| a + b).collect();
    ProxySaida { probs: rot.probs().to_vec(), ids: rot.ids().to_vec(), moe_out: acc, shg, ffn }
}

/// Em CPU, antes de qualquer janela: um modelo F32 do que a GPU faz (somas em árvore, FMA, `exp` com 2 ulp) sobre as entradas gravadas de p1 tem
/// de caber nos limites C da calibração (só diagnóstico do tamanho dos limites; não é resultado de GPU).
#[test]
#[ignore = "CPU pesado: só com GROOT_GGUF, LASTRO_G4C_REF e LASTRO_G4C_CALIB_TSV"]
fn proxy_f32_com_somas_em_arvore_cabe_nos_limites_c() {
    let gguf = std::env::var_os("GROOT_GGUF").map(PathBuf::from).filter(|p| p.exists());
    let raiz = std::env::var_os("LASTRO_G4C_REF").map(PathBuf::from);
    let calib_p = std::env::var_os("LASTRO_G4C_CALIB_TSV").map(PathBuf::from);
    let (Some(gguf), Some(raiz), Some(calib_p)) = (gguf, raiz, calib_p) else {
        assert!(!exige(), "LASTRO_EXIGE_MODELOS=1 e variáveis ausentes");
        eprintln!("IGNORADO: GROOT_GGUF, LASTRO_G4C_REF ou LASTRO_G4C_CALIB_TSV ausente");
        return;
    };
    let calib = le_tsv_calib(&calib_p);
    let c = ConjuntoGguf::abrir(&gguf).expect("abrir o Groot");
    let caso = "p1";
    let dir = dump_dir(caso);
    let passos = tokens_por_passo(&dir).expect("ids");
    let por_camada = paralelo(NCAM, 6, &|il| {
        let (peq, exps) = (carrega_pequenos(&c, il), carrega_exps(&c, il));
        let tok = f32s_le(&std::fs::read(raiz.join(caso).join(format!("L{il:02}.tok.bin"))).expect("tok.bin"));
        let mut pior: BTreeMap<&'static str, f64> = BTreeMap::new();
        let mut pulados = 0usize;
        let n = tok.len() / REC;
        assert_eq!(tok.len(), n * REC);
        let _ = &passos;
        for idx in 0..n {
            let r = &tok[idx * REC..(idx + 1) * REC];
            let (xn, r) = r.split_at(D);
            let (_l, r) = r.split_at(NE);
            let (probs_c, r) = r.split_at(NE);
            let (ids_c, r) = r.split_at(NU);
            let (_w, r) = r.split_at(NU);
            let (moe_c, r) = r.split_at(D);
            let (shg_c, r) = r.split_at(D);
            let (ffn_c, _) = r.split_at(D);
            let ids_cpu: Vec<usize> = ids_c.iter().map(|&v| v as usize).collect();
            for (fma, ulps) in [(false, 0.0f32), (true, 2.0)] {
                let o = proxy_moe(&peq, &exps, xn, fma, ulps);
                let e = pior.entry("probs").or_insert(0.0);
                *e = e.max(l2_rel(&o.probs, probs_c) / limite(&calib, il, "probs", "cpu"));
                if o.ids != ids_cpu {
                    pulados += 1;
                    continue;
                }
                for (op, a, rf) in [("moe_out", &o.moe_out, moe_c), ("shexp_gated", &o.shg, shg_c), ("ffn_out", &o.ffn, ffn_c)] {
                    let e = pior.entry(op).or_insert(0.0);
                    *e = e.max(l2_rel(a, rf) / limite(&calib, il, op, "cpu"));
                }
            }
        }
        (pior, pulados)
    });
    let mut pior: BTreeMap<&str, f64> = BTreeMap::new();
    let mut pulados = 0;
    for (p, n) in por_camada {
        pulados += n;
        for (k, v) in p {
            let e = pior.entry(k).or_insert(0.0);
            *e = e.max(v);
        }
    }
    eprintln!("PROXY GPU (somas em árvore, FMA, exp com 2 ulp), p1: razão máxima erro/limite {pior:?}; tokens com top-8 diferente (pulados) {pulados}");
    for (op, v) in &pior {
        assert!(*v <= 1.0, "{op}: o proxy em árvore já consome {v:.3} do limite C");
    }
}
