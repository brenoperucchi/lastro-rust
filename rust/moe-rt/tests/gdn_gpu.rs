//! G4a: núcleo recorrente do Gated DeltaNet na GPU (`moe_rt::gdn_gpu`), camada GDN a camada, contra (C) a referência CPU F32 de
//! `qwen35::Camada` com a entrada tirada do dump do llama.cpp e (D) o próprio dump. Critério: `qual-runs/G4-GPU-20261115/CRITERIO.md`.
//!
//! Três testes com papéis distintos (todos se declaram ignorados sem as variáveis; `LASTRO_EXIGE_MODELOS=1` vira falha):
//! 1. `g4a_gera_referencia_cpu` (CPU, SEM GPU, `#[ignore]`): para cada camada GDN (30 de 40) e cada token de p1, p2 ou p4, roda a
//!    camada do CPU (`Camada::forward_token_traco`, F32, entrada = `model.input_embed` ou `l_out` da camada anterior do dump) e grava
//!    em `LASTRO_G4A_REF/<caso>/L<il>.{tok,est}.bin` as ENTRADAS do núcleo (qkv, z, alpha, beta brutos) e as saídas do CPU. Em p1 e p2
//!    grava também a calibração (`LASTRO_G4A_CALIB`: erro do CPU contra o dump e contra um oráculo f64 do núcleo). Em p4 NÃO calcula
//!    nenhuma comparação (p4 fica cego para o critério).
//! 2. `gpu_gdn_sintetico_diagnostico` (GPU, `#[ignore]`, só com `LASTRO_GPU_TESTES=1`): entradas aleatórias nas formas do Groot, 3
//!    tokens, contra o oráculo f64. SÓ DIAGNÓSTICO: não tem limite; só NaN/Inf reprovam.
//! 3. `gpu_gdn_camada_a_camada` (GPU, `#[ignore]`, só com `LASTRO_GPU_TESTES=1`): o veredito da janela. Lê o que (1) gravou, roda o
//!    núcleo na GPU token a token com o estado PRÓPRIO da GPU (zerado no começo de cada caso e camada) e compara.
//! Os testes sem prefixo `gpu_` e sem `#[ignore]` rodam em CPU sempre (métrica, oráculo f64 contra a fórmula escrita à mão, limites).
use moe_rt::gdn_gpu::{DimsGdn, GdnGpu, GdnRascunho, PesosGdn};
use moe_rt::gguf::{ConjuntoGguf, ParamsQwen35Moe};
use moe_rt::pool::Pool;
use moe_rt::quant::{bytes_linha_q8_0, dequantiza_linha_q8_0, f32_de_bytes, gemv_q8_0};
use moe_rt::qwen35::{Camada, Estado, Traco};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const D: usize = 2048;
const NV: usize = 32;
const NK: usize = 16;
const HEAD: usize = 128;
const DI: usize = NV * HEAD;
const C: usize = DI + 2 * NK * HEAD;
const DCONV: usize = 4;
/// Medidas esperadas com os casos padrão (ver `CRITERIO.md`, seção 5).
const MEDIDAS_ESPERADAS: usize = 24_270;
/// Floats por token no `tok.bin`: qkv, z, alpha, beta, gate, bsig, conv_silu, attn_out, lin_out.
const REC_TOK: usize = C + DI + 4 * NV + C + DI + D;
/// Floats por passo no `est.bin`: ssm e conv (layout do CPU, `[canal][3]`).
const REC_EST: usize = NV * HEAD * HEAD + C * (DCONV - 1);

// -------------------------------------------------------------------------------------------------------------------------------
// Limites do critério (constantes de engenharia congeladas em CRITERIO.md, antes de qualquer execução em GPU)

/// Piso absoluto do L2 relativo (o mesmo `atol` do G2d).
const ATOL: f64 = 1e-6;
/// Fator sobre a calibração CPU-contra-dump (G2d usou 2).
const K_D: f64 = 2.0;
/// Fator sobre a calibração CPU-contra-oráculo f64 (arredondamento F32 do CPU), para a comparação GPU-contra-CPU.
const K_C: f64 = 8.0;

// -------------------------------------------------------------------------------------------------------------------------------
// Utilidades de entrada (iguais às de qwen35_camadas.rs)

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

fn f32s_le(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn grava_f32(f: &mut impl Write, v: &[f32]) {
    for x in v {
        f.write_all(&x.to_le_bytes()).expect("gravar");
    }
}

// -------------------------------------------------------------------------------------------------------------------------------
// Métrica e oráculo f64 (CPU puro, testados sem GPU)

/// L2 relativo `||a - r|| / ||r||` em f64; se `||r|| = 0` vale a norma do erro. NaN/Inf em qualquer lado dá `f64::INFINITY` na saída
/// e `nao_finito` verdadeiro (o chamador distingue erro do motor de erro da referência).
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

struct PesosHost {
    conv1d: Vec<f32>,
    dt_bias: Vec<f32>,
    ssm_a: Vec<f32>,
    norm: Vec<f32>,
    ssm_out: Vec<u8>,
}

fn f32_tensor(c: &ConjuntoGguf, nome: &str, dims: &[u64]) -> Vec<f32> {
    let t = c.tensor(nome).unwrap_or_else(|| panic!("tensor ausente: {nome}"));
    assert_eq!(t.dims, dims, "{nome}: dims");
    f32_de_bytes(t.tipo, &c.ler_tensor_bytes(nome).unwrap_or_else(|e| panic!("{nome}: {e}"))).unwrap_or_else(|e| panic!("{nome}: {e}"))
}

fn carrega_pesos(c: &ConjuntoGguf, il: usize) -> PesosHost {
    let n = |s: &str| format!("blk.{il}.{s}");
    let t = c.tensor(&n("ssm_out.weight")).expect("ssm_out");
    assert_eq!((t.tipo.0, t.dims.clone()), (8, vec![DI as u64, D as u64]), "ssm_out: esperado Q8_0 [4096, 2048]");
    PesosHost {
        conv1d: f32_tensor(c, &n("ssm_conv1d.weight"), &[DCONV as u64, C as u64]),
        dt_bias: f32_tensor(c, &n("ssm_dt.bias"), &[NV as u64]),
        ssm_a: f32_tensor(c, &n("ssm_a"), &[NV as u64]),
        norm: f32_tensor(c, &n("ssm_norm.weight"), &[HEAD as u64]),
        ssm_out: c.ler_tensor_bytes(&n("ssm_out.weight")).expect("ler ssm_out"),
    }
}

/// Oráculo f64 do núcleo GDN (a fórmula de `qwen35.rs::Camada::gdn` em f64, escrita aqui de forma independente). Estado próprio.
struct Oraculo {
    conv: Vec<f64>,
    ssm: Vec<f64>,
    eps: f64,
}

struct SaidaOraculo {
    conv_silu: Vec<f64>,
    gdn_out: Vec<f64>,
    gn: Vec<f64>,
    gate: Vec<f64>,
    bsig: Vec<f64>,
}

impl Oraculo {
    fn novo(eps: f32) -> Self {
        Self { conv: vec![0.0; C * (DCONV - 1)], ssm: vec![0.0; NV * HEAD * HEAD], eps: eps as f64 }
    }

    fn passo(&mut self, p: &PesosHost, qkv: &[f32], z: &[f32], alpha: &[f32], beta: &[f32]) -> SaidaOraculo {
        let ds = DCONV - 1;
        let gate: Vec<f64> = (0..NV)
            .map(|h| {
                let x = alpha[h] as f64 + p.dt_bias[h] as f64;
                (if x > 20.0 { x } else { x.exp().ln_1p() }) * p.ssm_a[h] as f64
            })
            .collect();
        let bsig: Vec<f64> = beta.iter().map(|&b| 1.0 / (1.0 + (-(b as f64)).exp())).collect();
        let mut cs = vec![0f64; C];
        for c in 0..C {
            let est = &mut self.conv[c * ds..(c + 1) * ds];
            let w = &p.conv1d[c * DCONV..(c + 1) * DCONV];
            let mut s = 0f64;
            for i in 0..ds {
                s += est[i] * w[i] as f64;
            }
            s += qkv[c] as f64 * w[ds] as f64;
            cs[c] = s / (1.0 + (-s).exp());
            est.copy_within(1.., 0);
            est[ds - 1] = qkv[c] as f64;
        }
        let l2 = |x: &[f64]| -> Vec<f64> {
            let r = 1.0 / (x.iter().map(|v| v * v).sum::<f64>() + self.eps).sqrt();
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
            let est = &mut self.ssm[h * HEAD * HEAD..(h + 1) * HEAD * HEAD];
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
            let r = 1.0 / (x.iter().map(|v| v * v).sum::<f64>() / HEAD as f64 + self.eps).sqrt();
            for j in 0..HEAD {
                let zz = z[h * HEAD + j] as f64;
                gn[h * HEAD + j] = x[j] * r * p.norm[j] as f64 * (zz / (1.0 + (-zz).exp()));
            }
        }
        SaidaOraculo { conv_silu: cs, gdn_out, gn, gate, bsig }
    }
}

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

fn para_f32(v: &[f64]) -> Vec<f32> {
    v.iter().map(|&x| x as f32).collect()
}

/// `y = W gn` com `W` Q8_0 dequantizada (exata em f32) e soma em f64.
struct ProjSaidaF64 {
    w: Vec<f32>,
}

impl ProjSaidaF64 {
    fn nova(bytes: &[u8]) -> Self {
        let pl = bytes_linha_q8_0(DI).unwrap();
        let mut w = Vec::with_capacity(D * DI);
        for r in 0..D {
            w.extend(dequantiza_linha_q8_0(&bytes[r * pl..(r + 1) * pl], DI).unwrap());
        }
        Self { w }
    }
    fn aplica(&self, x: &[f64]) -> Vec<f64> {
        (0..D).map(|r| self.w[r * DI..(r + 1) * DI].iter().zip(x).map(|(&a, &b)| a as f64 * b).sum()).collect()
    }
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
fn oraculo_zero_com_entrada_zero_e_estado_cresce_com_a_regra_delta() {
    let p = PesosHost { conv1d: vec![0.25; C * DCONV], dt_bias: vec![0.0; NV], ssm_a: vec![-1.0; NV], norm: vec![1.0; HEAD], ssm_out: vec![] };
    let mut o = Oraculo::novo(1e-6);
    let z = vec![0f32; DI];
    // entrada zero: a convolução, o estado e a saída são zero
    let s = o.passo(&p, &vec![0.0; C], &z, &vec![0.0; NV], &vec![0.0; NV]);
    assert!(s.conv_silu.iter().all(|&v| v == 0.0) && s.gdn_out.iter().all(|&v| v == 0.0) && o.ssm.iter().all(|&v| v == 0.0));
    // beta = sigmoid(0) = 0.5, gate = softplus(0) * -1 = -ln 2
    assert!((s.bsig[0] - 0.5).abs() < 1e-15);
    assert!((s.gate[0] + std::f64::consts::LN_2).abs() < 1e-12);
    // uma entrada não nula escreve no estado e a convolução guarda o token
    let qkv: Vec<f32> = (0..C).map(|i| ((i % 7) as f32 - 3.0) * 0.1).collect();
    let s = o.passo(&p, &qkv, &z, &vec![0.0; NV], &vec![0.0; NV]);
    assert!(s.gdn_out.iter().any(|&v| v != 0.0) && o.ssm.iter().any(|&v| v != 0.0));
    assert_eq!(o.conv[2], qkv[0] as f64, "o último passo guardado é o token novo");
}

#[test]
fn registros_de_referencia_tem_o_tamanho_do_groot() {
    assert_eq!(C, 8192);
    assert_eq!(DI, 4096);
    assert_eq!(REC_TOK, 8192 + 4096 + 128 + 8192 + 4096 + 2048);
    assert_eq!(REC_EST, 524288 + 24576);
}

// -------------------------------------------------------------------------------------------------------------------------------
// (1) Gerador da referência CPU e da calibração (SEM GPU)

type Calib = BTreeMap<(usize, &'static str, &'static str), f64>;

fn atualiza(c: &mut Calib, il: usize, op: &'static str, referencia: &'static str, v: f64) {
    let e = c.entry((il, op, referencia)).or_insert(0.0);
    *e = e.max(v);
}

#[test]
#[ignore = "CPU pesado: só com GROOT_GGUF, LASTRO_G4A_REF e LASTRO_G4A_CASO (p1, p2 ou p4)"]
fn g4a_gera_referencia_cpu() {
    let caso = std::env::var("LASTRO_G4A_CASO").unwrap_or_default();
    let gguf = std::env::var_os("GROOT_GGUF").map(PathBuf::from).filter(|p| p.exists());
    let raiz = std::env::var_os("LASTRO_G4A_REF").map(PathBuf::from);
    let (Some(gguf), Some(raiz)) = (gguf, raiz) else {
        assert!(!exige(), "LASTRO_EXIGE_MODELOS=1 e GROOT_GGUF/LASTRO_G4A_REF ausentes");
        eprintln!("IGNORADO: GROOT_GGUF ou LASTRO_G4A_REF ausente");
        return;
    };
    assert!(["p1", "p2", "p4"].contains(&caso.as_str()), "LASTRO_G4A_CASO={caso:?}: use p1, p2 ou p4");
    let dir = dump_dir(&caso).filter(|d| d.join("ids.txt").exists()).expect("dump do caso ausente");
    let calibra = caso != "p4";
    let passos = tokens_por_passo(&dir).expect("ids.txt");
    let c = ConjuntoGguf::abrir(&gguf).expect("abrir o Groot");
    let p = ParamsQwen35Moe::de_conjunto(&c).expect("parâmetros");
    assert_eq!((p.ssm_conv_kernel, p.ssm_inner_size, p.ssm_state_size, p.ssm_group_count, p.ssm_time_step_rank), (4, DI as u32, HEAD as u32, NK as u32, NV as u32));
    let eps = p.rms_eps as f32;
    let pool = Pool::new(4);
    let saida = raiz.join(&caso);
    std::fs::create_dir_all(&saida).expect("pasta de saída");
    let mut calib = Calib::new();
    let t0 = std::time::Instant::now();
    for il in 0..p.camadas_sem_mtp() as usize {
        if !p.camada_recorrente(il as u32).expect("camada_recorrente") {
            continue;
        }
        let cam = Camada::carrega(&c, &p, il as u32).expect("carregar a camada");
        assert!(cam.eh_recorrente());
        let ph = carrega_pesos(&c, il);
        let tq = c.tensor(&format!("blk.{il}.attn_qkv.weight")).expect("attn_qkv");
        assert_eq!((tq.tipo.0, tq.dims.clone()), (8, vec![D as u64, C as u64]));
        let qkv_w = c.ler_tensor_bytes(&format!("blk.{il}.attn_qkv.weight")).expect("ler attn_qkv");
        let beta_w = f32_tensor(&c, &format!("blk.{il}.ssm_beta.weight"), &[D as u64, NV as u64]);
        let proj = if calibra { Some(ProjSaidaF64::nova(&ph.ssm_out)) } else { None };
        let mut orc = Oraculo::novo(eps);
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
            let (d_attn, d_lin) = if calibra { (ref_de("attn_output", ntok * DI), ref_de("linear_attn_out", ntok * D)) } else { (vec![], vec![]) };
            let mut ultimo: Option<Traco> = None;
            for t in 0..ntok {
                let mut x = ent[t * D..(t + 1) * D].to_vec();
                let mut tr: Traco = Vec::new();
                cam.forward_token_traco(&pool, &mut est, &mut x, pos + t, &mut tr).expect("forward_token_traco");
                let pega = |nome: &str| -> &[f32] { &tr.iter().find(|(n, _)| *n == nome).unwrap_or_else(|| panic!("traço sem {nome}")).1 };
                let xn = pega("attn_norm");
                let mut qkv = vec![0f32; C];
                gemv_q8_0(&pool, &qkv_w, C, D, xn, &mut qkv).expect("qkv");
                // a projeção de beta EXATAMENTE como o CPU congelado (`mv_f32` / `dot_f32`, 8 acumuladores) e a sigmoide F32 idêntica: tem de coincidir bit a bit
                let beta_raw: Vec<f32> = (0..NV).map(|r| dot_f32_cpu(&beta_w[r * D..(r + 1) * D], xn)).collect();
                let bsig_cpu = pega("lastro.beta_sigmoid");
                for h in 0..NV {
                    let b = 1.0f32 / (1.0f32 + (-beta_raw[h]).exp());
                    assert_eq!(b.to_bits(), bsig_cpu[h].to_bits(), "camada {il} s{s} t{t} h{h}: beta bruto reconstruído não reproduz o lastro.beta_sigmoid do CPU");
                }
                let z = pega("lastro.z");
                let alpha = pega("lastro.alpha");
                let (gate_cpu, conv_silu, gdn_cpu, lin_cpu) = (pega("lastro.gate"), pega("lastro.conv_silu"), pega("attn_output"), pega("linear_attn_out"));
                for (nome, v) in [("qkv", &qkv[..]), ("z", z), ("alpha", alpha), ("conv_silu", conv_silu), ("attn_output", gdn_cpu), ("linear_attn_out", lin_cpu)] {
                    assert!(finito(v), "camada {il} s{s} t{t}: {nome} não finito no CPU");
                }
                for v in [&qkv[..], z, alpha, &beta_raw, gate_cpu, bsig_cpu, conv_silu, gdn_cpu, lin_cpu] {
                    grava_f32(&mut ftok, v);
                }
                if calibra {
                    let o = orc.passo(&ph, &qkv, z, alpha, &beta_raw);
                    let lin_o = proj.as_ref().unwrap().aplica(&o.gn);
                    atualiza(&mut calib, il, "conv_silu", "f64", l2_rel(conv_silu, &para_f32(&o.conv_silu)));
                    atualiza(&mut calib, il, "gdn_out", "f64", l2_rel(gdn_cpu, &para_f32(&o.gdn_out)));
                    atualiza(&mut calib, il, "lin_out", "f64", l2_rel(lin_cpu, &para_f32(&lin_o)));
                    atualiza(&mut calib, il, "gate", "f64", l2_rel(gate_cpu, &para_f32(&o.gate)));
                    atualiza(&mut calib, il, "bsig", "f64", l2_rel(bsig_cpu, &para_f32(&o.bsig)));
                    atualiza(&mut calib, il, "gdn_out", "dump", l2_rel(gdn_cpu, &d_attn[t * DI..(t + 1) * DI]));
                    atualiza(&mut calib, il, "lin_out", "dump", l2_rel(lin_cpu, &d_lin[t * D..(t + 1) * D]));
                }
                ultimo = Some(tr);
            }
            pos += ntok;
            let tr = ultimo.unwrap();
            let pega = |nome: &str| -> &[f32] { &tr.iter().find(|(n, _)| *n == nome).unwrap().1 };
            let (ssm, conv) = (pega("new_state"), pega("conv_state_last"));
            assert!(finito(ssm) && finito(conv), "camada {il} s{s}: estado não finito no CPU");
            grava_f32(&mut fest, ssm);
            grava_f32(&mut fest, conv);
            if calibra {
                let ssm_o = para_f32(&orc.ssm);
                let conv_o = para_f32(&orc.conv);
                atualiza(&mut calib, il, "ssm", "f64", l2_rel(ssm, &ssm_o));
                atualiza(&mut calib, il, "conv", "f64", l2_rel(conv, &conv_o));
                atualiza(&mut calib, il, "ssm", "dump", l2_rel(ssm, &ref_de("new_state", NV * HEAD * HEAD)));
                atualiza(&mut calib, il, "conv", "dump", l2_rel(conv, &ref_de("conv_state_last", C * (DCONV - 1))));
            }
        }
        ftok.flush().unwrap();
        fest.flush().unwrap();
        eprintln!("camada {il} do caso {caso} pronta ({:.0} s)", t0.elapsed().as_secs_f64());
    }
    if calibra {
        if let Some(d) = std::env::var_os("LASTRO_G4A_CALIB") {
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

fn sobe(s: &Arc<cuda_core::Stream>, v: &[f32]) -> cutile::prelude::Tensor<f32> {
    use cutile::prelude::*;
    api::copy_host_vec_to_device(&Arc::new(v.to_vec())).sync_on(s).unwrap_or_else(|e| falha_gpu(&format!("subir: {e:?}")))
}

fn baixa(s: &Arc<cuda_core::Stream>, t: &cutile::prelude::Tensor<f32>) -> Vec<f32> {
    use cutile::prelude::*;
    let n: usize = t.shape().iter().map(|&v| v as usize).product();
    // cópia device-para-host por `Arc` (o tensor pertence ao rascunho: leio via buffer intermediário device-para-device)
    let tmp = api::zeros::<f32>(&[n]).sync_on(s).unwrap_or_else(|e| falha_gpu(&format!("zeros: {e:?}")));
    // SAFETY: `tmp` e `t` têm `n` floats; a cópia é na mesma stream e `sync_on` abaixo espera.
    unsafe { cuda_core::memcpy_dtod_async::<f32>(tmp.device_pointer().cu_deviceptr() as u64, t.device_pointer().cu_deviceptr() as u64, n, s).unwrap_or_else(|e| falha_gpu(&format!("memcpy: {e:?}"))) };
    api::copy_device_to_host_vec(&Arc::new(tmp)).sync_on(s).unwrap_or_else(|e| falha_gpu(&format!("baixar: {e:?}")))
}

fn lcg(s: &mut u64) -> f32 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*s >> 40) as f32 / 16777216.0) * 2.0 - 1.0
}

fn vec_lcg(n: usize, seed: u64, amp: f32) -> Vec<f32> {
    let mut s = seed;
    (0..n).map(|_| lcg(&mut s) * amp).collect()
}

fn dims_groot(eps: f32) -> DimsGdn {
    DimsGdn { d_conv: DCONV, n_k: NK, n_v: NV, head: HEAD, eps }
}

#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1 (janela controlada)"]
fn gpu_gdn_sintetico_diagnostico() {
    let Some(s) = sessao() else { return };
    let p = PesosHost {
        conv1d: vec_lcg(C * DCONV, 1, 0.5),
        dt_bias: vec_lcg(NV, 2, 0.5),
        ssm_a: vec_lcg(NV, 3, 1.0).iter().map(|v| -v.abs() - 0.01).collect(),
        norm: vec_lcg(HEAD, 4, 1.0).iter().map(|v| 1.0 + 0.1 * v).collect(),
        ssm_out: vec![],
    };
    let eps = 1e-6f32;
    let mut g = GdnGpu::novo(&s, dims_groot(eps), &PesosGdn { conv1d: &p.conv1d, dt_bias: &p.dt_bias, ssm_a: &p.ssm_a, norm: &p.norm }).expect("GdnGpu::novo");
    let mut scr = GdnRascunho::novo(&s, dims_groot(eps)).expect("rascunho");
    let mut orc = Oraculo::novo(eps);
    for t in 0..3u64 {
        let qkv = vec_lcg(C, 10 + t, 1.0);
        let z = vec_lcg(DI, 20 + t, 1.0);
        let alpha = vec_lcg(NV, 30 + t, 1.0);
        let beta = vec_lcg(NV, 40 + t, 1.0);
        let (dq, dz, da, db) = (sobe(&s, &qkv), sobe(&s, &z), sobe(&s, &alpha), sobe(&s, &beta));
        g.passo(&s, &mut scr, &dq, &dz, &da, &db).expect("passo");
        let o = orc.passo(&p, &qkv, &z, &alpha, &beta);
        let (conv_silu, gdn_out, gn) = (baixa(&s, scr.conv_silu()), baixa(&s, scr.gdn_out()), baixa(&s, scr.gn()));
        let (gate, bsig) = g.le_portas(&s, &scr).expect("portas");
        for (nome, a, r) in [("conv_silu", &conv_silu, &o.conv_silu), ("gdn_out", &gdn_out, &o.gdn_out), ("gn", &gn, &o.gn), ("gate", &gate, &o.gate), ("bsig", &bsig, &o.bsig)] {
            assert!(finito(a), "sintético t{t}: {nome} não finito na GPU");
            eprintln!("SINTETICO t{t} {nome}: L2 relativo contra o oráculo f64 = {:.3e}", l2_rel(a, &para_f32(r)));
        }
    }
    let ssm = g.le_ssm(&s).expect("ssm");
    let conv = g.le_conv(&s).expect("conv");
    assert!(finito(&ssm) && finito(&conv), "sintético: estado não finito");
    eprintln!("SINTETICO estado ssm: {:.3e}; conv: {:.3e}", l2_rel(&ssm, &para_f32(&orc.ssm)), l2_rel(&conv, &para_f32(&orc.conv)));
}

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

/// Limite do critério para (camada, op, referência): `C` = GPU contra o CPU (fator sobre a calibração f64), `D` = GPU contra o dump.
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
    m.insert((0, "ssm".to_string(), "f64".to_string()), 1e-9);
    m.insert((0, "ssm".to_string(), "dump".to_string()), 3e-4);
    assert_eq!(limite(&m, 0, "ssm", "cpu"), ATOL, "calibração minúscula: vale o piso");
    assert!((limite(&m, 0, "ssm", "dump") - 6e-4).abs() < 1e-15, "K_D vezes a calibração");
    m.insert((1, "ssm".to_string(), "f64".to_string()), 1e-6);
    assert!((limite(&m, 1, "ssm", "cpu") - K_C * 1e-6).abs() < 1e-18);
}

#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1 (janela controlada)"]
fn gpu_gdn_camada_a_camada() {
    let Some(s) = sessao() else { return };
    let gguf = std::env::var_os("GROOT_GGUF").map(PathBuf::from).filter(|p| p.exists());
    let raiz = std::env::var_os("LASTRO_G4A_REF").map(PathBuf::from);
    let calib_p = std::env::var_os("LASTRO_G4A_CALIB_TSV").map(PathBuf::from);
    let (Some(gguf), Some(raiz), Some(calib_p)) = (gguf, raiz, calib_p) else {
        println!("VEREDITO: SEM PROVA (GROOT_GGUF, LASTRO_G4A_REF ou LASTRO_G4A_CALIB_TSV ausente)");
        panic!("SEM PROVA: variáveis ausentes");
    };
    let casos: Vec<String> = std::env::var("LASTRO_G4A_CASOS").unwrap_or_else(|_| "p1,p2,p4".into()).split(',').map(|s| s.trim().to_string()).collect();
    let calib = le_tsv_calib(&calib_p);
    let c = ConjuntoGguf::abrir(&gguf).expect("SEM PROVA: abrir o Groot");
    let p = ParamsQwen35Moe::de_conjunto(&c).expect("parâmetros");
    let eps = p.rms_eps as f32;
    let dims = dims_groot(eps);
    let pool = Pool::new(4);
    let mut rasc = GdnRascunho::novo(&s, dims).unwrap_or_else(|e| falha_gpu(&format!("rascunho: {e}")));
    let mut medidas: Vec<Medida> = Vec::new();
    let t0 = std::time::Instant::now();
    let mut sem_prova: Vec<String> = Vec::new();
    for caso in &casos {
        let Some(dir) = dump_dir(caso).filter(|d| d.join("ids.txt").exists()) else {
            sem_prova.push(format!("dump de {caso} ausente"));
            continue;
        };
        let passos = tokens_por_passo(&dir).expect("ids.txt");
        for il in 0..p.camadas_sem_mtp() as usize {
            if !p.camada_recorrente(il as u32).expect("camada_recorrente") {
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
            let ntot: usize = passos.iter().sum();
            if tok.len() != ntot * REC_TOK || est.len() != passos.len() * REC_EST || !finito(&tok) || !finito(&est) {
                sem_prova.push(format!("{caso} L{il}: referência com tamanho errado ou não finita"));
                continue;
            }
            let mut g = GdnGpu::novo(&s, dims, &PesosGdn { conv1d: &ph.conv1d, dt_bias: &ph.dt_bias, ssm_a: &ph.ssm_a, norm: &ph.norm }).unwrap_or_else(|e| falha_gpu(&format!("GdnGpu::novo: {e}")));
            let mut t_glob = 0usize;
            for (st, &ntok) in passos.iter().enumerate() {
                let ref_dump = |nome: &str, total: usize| -> Option<Vec<f32>> {
                    match le_dump(&dir, &format!("s{st}-{nome}-{il}")) {
                        Ok((_, v)) if v.len() == total && finito(&v) => Some(v),
                        _ => None,
                    }
                };
                let (Some(d_attn), Some(d_lin), Some(d_ssm), Some(d_conv)) = (ref_dump("attn_output", ntok * DI), ref_dump("linear_attn_out", ntok * D), ref_dump("new_state", NV * HEAD * HEAD), ref_dump("conv_state_last", C * (DCONV - 1)))
                else {
                    sem_prova.push(format!("{caso} L{il} s{st}: dump ausente, de forma errada ou não finito"));
                    break;
                };
                for t in 0..ntok {
                    let r = &tok[t_glob * REC_TOK..(t_glob + 1) * REC_TOK];
                    let (qkv, r) = r.split_at(C);
                    let (z, r) = r.split_at(DI);
                    let (alpha, r) = r.split_at(NV);
                    let (beta, r) = r.split_at(NV);
                    let (gate_c, r) = r.split_at(NV);
                    let (bsig_c, r) = r.split_at(NV);
                    let (conv_c, r) = r.split_at(C);
                    let (gdn_c, lin_c) = r.split_at(DI);
                    let (dq, dz, da, db) = (sobe(&s, qkv), sobe(&s, z), sobe(&s, alpha), sobe(&s, beta));
                    g.passo(&s, &mut rasc, &dq, &dz, &da, &db).unwrap_or_else(|e| falha_gpu(&format!("passo na GPU: {e}")));
                    let (conv_g, gdn_g, gn_g) = (baixa(&s, rasc.conv_silu()), baixa(&s, rasc.gdn_out()), baixa(&s, rasc.gn()));
                    let (gate_g, bsig_g) = g.le_portas(&s, &rasc).unwrap_or_else(|e| falha_gpu(&format!("portas: {e}")));
                    let mut lin_g = vec![0f32; D];
                    gemv_q8_0(&pool, &ph.ssm_out, D, DI, &gn_g, &mut lin_g).expect("ssm_out");
                    let mut anota = |op: &'static str, referencia: &'static str, a: &[f32], rf: &[f32]| {
                        let v = if finito(a) { l2_rel(a, rf) } else { f64::INFINITY };
                        medidas.push(Medida { caso: caso.clone(), il, op, referencia, passo: st, valor: v, limite: limite(&calib, il, op, referencia) });
                    };
                    anota("conv_silu", "cpu", &conv_g, conv_c);
                    anota("gdn_out", "cpu", &gdn_g, gdn_c);
                    anota("gdn_out", "dump", &gdn_g, &d_attn[t * DI..(t + 1) * DI]);
                    anota("lin_out", "cpu", &lin_g, lin_c);
                    anota("lin_out", "dump", &lin_g, &d_lin[t * D..(t + 1) * D]);
                    anota("gate", "cpu", &gate_g, gate_c);
                    anota("bsig", "cpu", &bsig_g, bsig_c);
                    t_glob += 1;
                }
                let e = &est[st * REC_EST..(st + 1) * REC_EST];
                let (ssm_c, conv_c) = e.split_at(NV * HEAD * HEAD);
                let (ssm_g, conv_g) = (g.le_ssm(&s).unwrap_or_else(|e| falha_gpu(&format!("ssm: {e}"))), g.le_conv(&s).unwrap_or_else(|e| falha_gpu(&format!("conv: {e}"))));
                let mut anota = |op: &'static str, referencia: &'static str, a: &[f32], rf: &[f32]| {
                    let v = if finito(a) { l2_rel(a, rf) } else { f64::INFINITY };
                    medidas.push(Medida { caso: caso.clone(), il, op, referencia, passo: st, valor: v, limite: limite(&calib, il, op, referencia) });
                };
                anota("ssm", "cpu", &ssm_g, ssm_c);
                anota("ssm", "dump", &ssm_g, &d_ssm);
                anota("conv", "cpu", &conv_g, conv_c);
                anota("conv", "dump", &conv_g, &d_conv);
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
    if let Some(sai) = std::env::var_os("LASTRO_G4A_SAIDA") {
        std::fs::write(sai, &tsv).expect("gravar a tabela");
    }
    // razão máxima medida/limite por op e referência (relato)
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
    // com os casos padrão (p1, p2, p4) o total é fixo: 30 camadas x (9 + 57 + 41) tokens x 7 + 30 x 15 passos x 4 = 24.270; outro total = insumo incompleto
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

/// Proxy em CPU (sem GPU) da conta das portas do kernel `gdn_gates`: a fórmula em F32 do kernel (`ln_1p` por Kahan sobre `exp(x)`; `1 / (1 + exp(-b))`)
/// contra o `gate` e o `sigmoid(beta)` gravados do CPU, nos tokens de p1 e p2, com o limite do critério. Pega, antes da janela, um erro de cancelamento que o
/// kernel herdaria. Pula sem `GROOT_GGUF`, `LASTRO_G4A_REF` e `LASTRO_G4A_CALIB_TSV`.
#[test]
fn formulas_f32_das_portas_dentro_do_limite_nas_referencias() {
    let gguf = std::env::var_os("GROOT_GGUF").map(PathBuf::from).filter(|p| p.exists());
    let raiz = std::env::var_os("LASTRO_G4A_REF").map(PathBuf::from);
    let calib_p = std::env::var_os("LASTRO_G4A_CALIB_TSV").map(PathBuf::from);
    let (Some(gguf), Some(raiz), Some(calib_p)) = (gguf, raiz, calib_p) else {
        assert!(!exige(), "LASTRO_EXIGE_MODELOS=1 e variáveis ausentes");
        eprintln!("IGNORADO: GROOT_GGUF, LASTRO_G4A_REF ou LASTRO_G4A_CALIB_TSV ausente");
        return;
    };
    let calib = le_tsv_calib(&calib_p);
    let c = ConjuntoGguf::abrir(&gguf).expect("abrir o Groot");
    let p = ParamsQwen35Moe::de_conjunto(&c).expect("parâmetros");
    let (mut pior_gate, mut pior_bsig) = (0f64, 0f64);
    for caso in ["p1", "p2"] {
        let dir = dump_dir(caso).expect("dump");
        let ntot: usize = tokens_por_passo(&dir).expect("ids").iter().sum();
        for il in 0..p.camadas_sem_mtp() as usize {
            if !p.camada_recorrente(il as u32).unwrap() {
                continue;
            }
            let n = |s: &str| format!("blk.{il}.{s}");
            let dt = f32_tensor(&c, &n("ssm_dt.bias"), &[NV as u64]);
            let sa = f32_tensor(&c, &n("ssm_a"), &[NV as u64]);
            let tok = f32s_le(&std::fs::read(raiz.join(caso).join(format!("L{il:02}.tok.bin"))).expect("tok.bin"));
            assert_eq!(tok.len(), ntot * REC_TOK);
            for t in 0..ntot {
                let r = &tok[t * REC_TOK..(t + 1) * REC_TOK];
                let (_qkv, r) = r.split_at(C);
                let (_z, r) = r.split_at(DI);
                let (alpha, r) = r.split_at(NV);
                let (beta, r) = r.split_at(NV);
                let (gate_c, r) = r.split_at(NV);
                let (bsig_c, _) = r.split_at(NV);
                let gate: Vec<f32> = (0..NV)
                    .map(|h| {
                        let x = alpha[h] + dt[h];
                        (if x > 20.0 {
                            x
                        } else {
                            // o mesmo truque de Kahan do kernel
                            let (tt, one) = (x.exp(), 1.0f32);
                            let u = one + tt;
                            let du = u - one;
                            if du > 0.0 { u.ln() * tt / du } else { tt }
                        }) * sa[h]
                    })
                    .collect();
                let bsig: Vec<f32> = beta.iter().map(|&b| 1.0 / (1.0 + (-b).exp())).collect();
                let (eg, eb) = (l2_rel(&gate, gate_c), l2_rel(&bsig, bsig_c));
                pior_gate = pior_gate.max(eg / limite(&calib, il, "gate", "cpu"));
                pior_bsig = pior_bsig.max(eb / limite(&calib, il, "bsig", "cpu"));
            }
        }
    }
    eprintln!("PORTAS F32 do kernel: razão máxima erro/limite gate {pior_gate:.3}, bsig {pior_bsig:.3}");
    assert!(pior_gate <= 1.0 && pior_bsig <= 1.0, "a fórmula ingênua em F32 estoura o limite (gate {pior_gate:.3}, bsig {pior_bsig:.3})");
}

/// Soma por pares em F32 (uma árvore balanceada, a forma de uma redução de warp), no lugar da ordem do compilador, que não é fixada.
fn soma_pares(v: &[f32]) -> f32 {
    match v.len() {
        0 => 0.0,
        1 => v[0],
        n => soma_pares(&v[..n / 2]) + soma_pares(&v[n / 2..]),
    }
}

/// Núcleo GDN em F32 com as somas em ÁRVORE (proxy da GPU) e as fórmulas do kernel; estado F32 próprio.
struct ProxyGpuF32 {
    conv: Vec<f32>,
    ssm: Vec<f32>,
    eps: f32,
}

impl ProxyGpuF32 {
    fn passo(&mut self, p: &PesosHost, qkv: &[f32], gate: &[f32], bsig: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let ds = DCONV - 1;
        let mut cs = vec![0f32; C];
        for c in 0..C {
            let est = &mut self.conv[c * ds..(c + 1) * ds];
            let w = &p.conv1d[c * DCONV..(c + 1) * DCONV];
            let mut s = est[0] * w[0];
            s += est[1] * w[1];
            s += est[2] * w[2];
            s += qkv[c] * w[3];
            cs[c] = s / (1.0 + (-s).exp());
            est.copy_within(1.., 0);
            est[ds - 1] = qkv[c];
        }
        let l2 = |x: &[f32], eps: f32| -> Vec<f32> {
            let q: Vec<f32> = x.iter().map(|v| v * v).collect();
            let r = 1.0 / (soma_pares(&q) + eps).sqrt();
            x.iter().map(|v| v * r).collect()
        };
        let nk = NK * HEAD;
        let qs: Vec<Vec<f32>> = (0..NK).map(|h| l2(&cs[h * HEAD..(h + 1) * HEAD], self.eps)).collect();
        let ks: Vec<Vec<f32>> = (0..NK).map(|h| l2(&cs[nk + h * HEAD..nk + (h + 1) * HEAD], self.eps)).collect();
        let escala = 1.0 / (HEAD as f32).sqrt();
        let mut out = vec![0f32; DI];
        for h in 0..NV {
            let (q, k) = (&qs[h % NK], &ks[h % NK]);
            let v = &cs[2 * nk + h * HEAD..2 * nk + (h + 1) * HEAD];
            let est = &mut self.ssm[h * HEAD * HEAD..(h + 1) * HEAD * HEAD];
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
        let _ = p;
        (cs, out)
    }
}

/// Proxy em CPU da GPU: o núcleo em F32 com somas em árvore, alimentado com as entradas gravadas (qkv e as portas do CPU), contra o `conv_silu`, o
/// `gdn_out` e o estado do CPU gravados, com os limites do critério (C). Mostra, antes da janela, quanto do limite uma mudança de ordem de soma consome.
/// Pula sem as variáveis. É diagnóstico do critério, não do kernel (a ordem real da árvore da GPU é do compilador).
#[test]
fn proxy_f32_com_somas_em_arvore_cabe_nos_limites_c() {
    let gguf = std::env::var_os("GROOT_GGUF").map(PathBuf::from).filter(|p| p.exists());
    let raiz = std::env::var_os("LASTRO_G4A_REF").map(PathBuf::from);
    let calib_p = std::env::var_os("LASTRO_G4A_CALIB_TSV").map(PathBuf::from);
    let (Some(gguf), Some(raiz), Some(calib_p)) = (gguf, raiz, calib_p) else {
        assert!(!exige(), "LASTRO_EXIGE_MODELOS=1 e variáveis ausentes");
        eprintln!("IGNORADO: GROOT_GGUF, LASTRO_G4A_REF ou LASTRO_G4A_CALIB_TSV ausente");
        return;
    };
    let calib = le_tsv_calib(&calib_p);
    let c = ConjuntoGguf::abrir(&gguf).expect("abrir o Groot");
    let p = ParamsQwen35Moe::de_conjunto(&c).expect("parâmetros");
    let eps = p.rms_eps as f32;
    let mut pior: BTreeMap<&str, f64> = BTreeMap::new();
    for caso in ["p1", "p2"] {
        let dir = dump_dir(caso).expect("dump");
        let passos = tokens_por_passo(&dir).expect("ids");
        for il in (0..p.camadas_sem_mtp() as usize).filter(|&il| il % 4 == 0 || il == 38) {
            if !p.camada_recorrente(il as u32).unwrap() {
                continue;
            }
            let ph = PesosHost {
                conv1d: f32_tensor(&c, &format!("blk.{il}.ssm_conv1d.weight"), &[DCONV as u64, C as u64]),
                dt_bias: vec![],
                ssm_a: vec![],
                norm: vec![],
                ssm_out: vec![],
            };
            let tok = f32s_le(&std::fs::read(raiz.join(caso).join(format!("L{il:02}.tok.bin"))).expect("tok.bin"));
            let est = f32s_le(&std::fs::read(raiz.join(caso).join(format!("L{il:02}.est.bin"))).expect("est.bin"));
            let mut g = ProxyGpuF32 { conv: vec![0.0; C * (DCONV - 1)], ssm: vec![0.0; NV * HEAD * HEAD], eps };
            let mut t_glob = 0usize;
            for (st, &ntok) in passos.iter().enumerate() {
                for _ in 0..ntok {
                    let r = &tok[t_glob * REC_TOK..(t_glob + 1) * REC_TOK];
                    let (qkv, r) = r.split_at(C);
                    let (_z, r) = r.split_at(DI);
                    let (_a, r) = r.split_at(NV);
                    let (_b, r) = r.split_at(NV);
                    let (gate_c, r) = r.split_at(NV);
                    let (bsig_c, r) = r.split_at(NV);
                    let (conv_c, r) = r.split_at(C);
                    let (gdn_c, _) = r.split_at(DI);
                    let (cs, out) = g.passo(&ph, qkv, gate_c, bsig_c);
                    for (op, a, rf) in [("conv_silu", &cs, conv_c), ("gdn_out", &out, gdn_c)] {
                        let e = pior.entry(op).or_insert(0.0);
                        *e = e.max(l2_rel(a, rf) / limite(&calib, il, op, "cpu"));
                    }
                    t_glob += 1;
                }
                let (ssm_c, _) = est[st * REC_EST..(st + 1) * REC_EST].split_at(NV * HEAD * HEAD);
                let e = pior.entry("ssm").or_insert(0.0);
                *e = e.max(l2_rel(&g.ssm, ssm_c) / limite(&calib, il, "ssm", "cpu"));
            }
        }
    }
    eprintln!("PROXY GPU (somas em árvore): razão máxima erro/limite {pior:?}");
    for (op, v) in &pior {
        assert!(*v <= 1.0, "{op}: o proxy em árvore já consome {v:.3} do limite C");
    }
}
