//! G8: microbench dos candidatos `gemv_q8_v2*` (`q8_gpu_v2`) contra o `gemv_q8` ATUAL (`q8_gpu`, intocado) nas MESMAS 11 formas reais do Groot-19B-A3B Q8_0
//! da G7, na leitura fria. Critério: `qual-runs/G8-GEMV-V2-20261115/CRITERIO.md` (congelado antes dos dados). É uma MEDIDA, não uma aprovação.
//!
//! Para cada forma (pesos lidos do GGUF, `x` sintético determinístico) e para cada kernel (`atual`, `v2a`, `v2b`, `v2c`):
//! - `a_frio`: N lançamentos assíncronos encadeados (`async_on`) girando pelo anel de K cópias idênticas da matriz (> 4 L2), com par de eventos em volta;
//! - `b_frio`: o caminho com sync por operação (`gemv_q8` / `gemv_q8_v2`) sobre o mesmo anel, voltas inteiras, relógio do host em volta.
//! 1 repetição descartada e `REPS` medidas por leitura; a ordem dos kernels dentro de cada forma é fixa. O anel e o plano são os da G7.
//!
//! Equivalência por forma: o `atual` duas vezes bit a bit (determinismo) e dentro dos limites D (f64 exato e CPU); cada candidato: dentro dos MESMOS
//! limites D (sem ampliação; ver o contrato numérico em `q8_gpu_v2.rs`), com o erro máximo relativo à soma dos |termos| contra o f64 exato e contra o
//! atual, e o relatório de diferença bit a bit contra o atual (linhas diferentes); o resultado final de cada leitura é igual bit a bit ao do PRÓPRIO
//! kernel síncrono. Um candidato fora do limite D numa forma é REPROVADO (a medida dele é registrada, a regra o exclui).
//! Variáveis: `LASTRO_GPU_TESTES=1`, `GROOT_GGUF`, `LASTRO_G8_SAIDA` (prefixo de DOIS arquivos NOVOS: `.tsv` e `.resumo.tsv`). Teste de GPU `#[ignore]`:
//! `gpu_g8_microbench`. Os testes puros (sem GPU) conferem o plano, as contas, a profundidade de soma e a compilação dos kernels até o IR do Tile.
#![allow(unsafe_code)]
use cuda_core::{Device, Stream};
use cutile::prelude::*;
use cutile::tensor::PartitionMut;
use cutile::tile_kernel::DevicePointer;
use moe_rt::gguf::ConjuntoGguf;
use moe_rt::pool::Pool;
use moe_rt::q8_gpu::{bm_para, bytes_linha, gemv_q8, q8_kernels};
use moe_rt::q8_gpu_v2::{self, gemv_q8_v2, q8v2_kernels, Candidato};
use moe_rt::quant::{dequantiza_linha_q8_0, gemv_q8_0};
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

/// Repetições medidas por leitura (mais 1 descartada antes delas).
const REPS: usize = 9;
const DESCARTE: usize = 1;
/// Bytes de pesos que cada laço assíncrono quer percorrer (define o N-alvo), limites do N-alvo e piso do laço síncrono.
/// `N_MAX` é só o alvo ANTERIOR à cobertura do anel: o N real é o alvo arredondado para cima a um múltiplo de K e nunca menor que 2K
/// (a cobertura do anel prevalece sobre o 400); por isso o N real passa de 400 nas matrizes pequenas (ver `n_max_efetivo`).
const ALVO_BYTES: usize = 256 << 20;
const N_MIN: usize = 20;
const N_MAX: usize = 400;
/// Piso de operações do laço síncrono (b): o laço completa voltas INTEIRAS do mesmo anel e tem pelo menos isto.
const N_SYNC_MIN: usize = 20;
/// O anel de cópias passa de 4 L2 e nunca de 768 MiB.
const FATOR_L2: usize = 4;
const ANEL_MAX: usize = 768 << 20;

const U: f64 = 1.0 / 16_777_216.0;
const PISO_ABS_POR_COLUNA: f64 = 1e-30;

pub const CABECALHO_TSV: &str = "forma\tkernel\ttensor\tlinhas\tcolunas\tbytes_pesos\tmodo\trep\tdescartado\tn_ops\ttempo_ms\tus_op\tgbs\tpct_pico\tenq_us_op";

/// Uma forma do plano: nome, tensor do GGUF, camada, linhas, colunas e, se o tensor é de experts, o expert usado.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Forma {
    pub nome: &'static str,
    pub tensor: &'static str,
    pub camada: usize,
    pub linhas: usize,
    pub colunas: usize,
    pub expert: Option<usize>,
}

/// As formas do plano (congeladas no critério). `tensor` é o sufixo depois de `blk.<camada>.` (ou o nome inteiro quando `camada` é `usize::MAX`).
pub fn formas() -> Vec<Forma> {
    let f = |nome, tensor, camada, linhas, colunas, expert| Forma { nome, tensor, camada, linhas, colunas, expert };
    const G: usize = usize::MAX;
    vec![
        f("expert_gate_up", "ffn_gate_exps.weight", 0, 512, 2048, Some(0)),
        f("expert_down", "ffn_down_exps.weight", 0, 2048, 512, Some(0)),
        f("gdn_qkv", "attn_qkv.weight", 0, 8192, 2048, None),
        f("gdn_gate", "attn_gate.weight", 0, 4096, 2048, None),
        f("gdn_out", "ssm_out.weight", 0, 2048, 4096, None),
        f("atn_q", "attn_q.weight", 3, 8192, 2048, None),
        f("atn_k", "attn_k.weight", 3, 512, 2048, None),
        f("atn_out", "attn_output.weight", 3, 2048, 4096, None),
        f("shexp_gate_up", "ffn_gate_shexp.weight", 0, 512, 2048, None),
        f("shexp_down", "ffn_down_shexp.weight", 0, 2048, 512, None),
        f("lm_head", "output.weight", G, 248_320, 2048, None),
    ]
}

pub fn nome_tensor(f: &Forma) -> String {
    if f.camada == usize::MAX {
        f.tensor.to_string()
    } else {
        format!("blk.{}.{}", f.camada, f.tensor)
    }
}

/// Índice da cópia do anel usada na operação `i` (a mesma rotação em a e em b).
pub fn indice_anel(i: usize, copias: usize) -> usize {
    i % copias
}

/// Teto real de `n_a` para um anel de `copias` cópias: o maior entre o alvo `N_MAX` e duas voltas, arredondado para cima a múltiplo de K.
pub fn n_max_efetivo(copias: usize) -> usize {
    N_MAX.max(2 * copias).div_ceil(copias) * copias
}

/// Operações do laço síncrono (b): voltas INTEIRAS do mesmo anel (múltiplo de K), com pelo menos `N_SYNC_MIN` operações. Cada repetição
/// recomeça na cópia 0, e a última cópia usada da repetição anterior fica a uma volta inteira (> 4 L2 de pesos) de distância.
pub fn plano_sync(copias: usize) -> usize {
    N_SYNC_MIN.max(copias).div_ceil(copias) * copias
}

/// Plano do anel: `(n_ops, copias)` para uma matriz de `bytes` bytes e L2 de `l2` bytes. `copias` >= 1; o anel nunca passa de `ANEL_MAX`
/// (salvo uma única cópia, que já é maior). `n_ops` (leituras a) é múltiplo de `copias` e passa de duas voltas no anel; ver `n_max_efetivo`.
pub fn plano_anel(bytes: usize, l2: usize) -> (usize, usize) {
    let quer = (FATOR_L2 * l2).div_ceil(bytes.max(1)).max(1);
    let teto = (ANEL_MAX / bytes.max(1)).max(1);
    let copias = quer.min(teto);
    let n0 = (ALVO_BYTES / bytes.max(1)).clamp(N_MIN, N_MAX).max(2 * copias);
    let n = n0.div_ceil(copias) * copias;
    (n, copias)
}

pub fn mediana(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = s.len();
    if n == 0 {
        f64::NAN
    } else if n % 2 == 1 {
        s[n / 2]
    } else {
        (s[n / 2 - 1] + s[n / 2]) / 2.0
    }
}

/// Pico de banda (GB/s) por consulta: relógio de memória (kHz) x largura do barramento (bits) x 2 (dupla taxa).
pub fn pico_gbs(clock_khz: i64, largura_bits: i64) -> f64 {
    2.0 * clock_khz as f64 * 1e3 * (largura_bits as f64 / 8.0) / 1e9
}

// ---------------------------------------------------------------------------------------------------------------------
// Oráculo e limites D (a mesma conta de `q8_gpu_kernel.rs`, copiada porque cada arquivo de teste é um crate)

fn gama(n: usize) -> f64 {
    let a = n as f64 * U;
    a / (1.0 - a)
}
fn prof_gpu(cols: usize) -> usize {
    cols / 32 + 5 + 2
}
fn prof_cpu(cols: usize) -> usize {
    cols / 64 + 8
}
fn tol_gpu(cols: usize, soma_abs: f64) -> f64 {
    gama(prof_gpu(cols)) * soma_abs + PISO_ABS_POR_COLUNA * cols as f64
}
fn tol_cpu(cols: usize, soma_abs: f64) -> f64 {
    gama(prof_cpu(cols)) * soma_abs + PISO_ABS_POR_COLUNA * cols as f64
}

fn lcg(s: &mut u64) -> f32 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*s >> 40) as f32 / 16777216.0) * 2.0 - 1.0
}

fn vec_lcg(n: usize, seed: u64, amp: f32) -> Vec<f32> {
    let mut s = seed;
    (0..n).map(|_| lcg(&mut s) * amp).collect()
}

/// Exato em f64 por linha e soma dos |termos|.
fn exato_f64(w: &[u8], rows: usize, cols: usize, x: &[f32]) -> (Vec<f64>, Vec<f64>) {
    let por_linha = bytes_linha(cols).unwrap();
    let (mut ex, mut ab) = (Vec::with_capacity(rows), Vec::with_capacity(rows));
    for r in 0..rows {
        let deq = dequantiza_linha_q8_0(&w[r * por_linha..(r + 1) * por_linha], cols).unwrap();
        let (mut e, mut a) = (0f64, 0f64);
        for (p, q) in deq.iter().zip(x) {
            let t = *p as f64 * *q as f64;
            e += t;
            a += t.abs();
        }
        ex.push(e);
        ab.push(a);
    }
    (ex, ab)
}

/// Referências de uma forma, calculadas UMA vez: f64 exato, soma dos |termos| e a CPU.
struct Ref {
    ex: Vec<f64>,
    ab: Vec<f64>,
    ycpu: Vec<f32>,
}

impl Ref {
    fn nova(w: &[u8], rows: usize, cols: usize, x: &[f32]) -> Result<Ref, String> {
        let (ex, ab) = exato_f64(w, rows, cols, x);
        let mut ycpu = vec![0f32; rows];
        gemv_q8_0(&Pool::new(4), w, rows, cols, x, &mut ycpu).map_err(|e| format!("cpu: {e}"))?;
        Ok(Ref { ex, ab, ycpu })
    }
}

/// Compara `y` com as referências; falha na primeira linha que passa de um limite D (os de `q8_gpu_kernel.rs`, SEM ampliação);
/// `Ok((pior erro rel. contra o f64, pior erro rel. contra a CPU))` relativos à soma dos |termos|.
fn compara_ref(r: &Ref, cols: usize, y: &[f32]) -> Result<(f64, f64), String> {
    let rows = r.ex.len();
    if y.len() != rows {
        return Err(format!("tamanho de y {} != {rows}", y.len()));
    }
    let (mut pf, mut pc) = (0f64, 0f64);
    for i in 0..rows {
        if !y[i].is_finite() {
            return Err(format!("linha {i}: y = {}", y[i]));
        }
        let e_f64 = (y[i] as f64 - r.ex[i]).abs();
        let e_cpu = (y[i] as f64 - r.ycpu[i] as f64).abs();
        let e_cpu_f64 = (r.ycpu[i] as f64 - r.ex[i]).abs();
        if e_f64 > tol_gpu(cols, r.ab[i]) {
            return Err(format!("linha {i}: |y - f64| = {e_f64:e} > {:e}", tol_gpu(cols, r.ab[i])));
        }
        if e_cpu_f64 > tol_cpu(cols, r.ab[i]) {
            return Err(format!("linha {i}: a CPU saiu do próprio limite: {e_cpu_f64:e} > {:e}", tol_cpu(cols, r.ab[i])));
        }
        let lim = tol_gpu(cols, r.ab[i]) + tol_cpu(cols, r.ab[i]);
        if e_cpu > lim {
            return Err(format!("linha {i}: |y - cpu| = {e_cpu:e} > {lim:e}"));
        }
        let den = r.ab[i].max(1e-300);
        pf = pf.max(e_f64 / den);
        pc = pc.max(e_cpu / den);
    }
    Ok((pf, pc))
}

fn compara(w: &[u8], rows: usize, cols: usize, x: &[f32], y: &[f32]) -> Result<(f64, f64), String> {
    compara_ref(&Ref::nova(w, rows, cols, x)?, cols, y)
}

/// Quantas linhas diferem bit a bit e o maior |a - b| / soma|termos| entre dois resultados.
fn diferenca(a: &[f32], b: &[f32], ab: &[f64]) -> (usize, f64) {
    let mut n = 0;
    let mut m = 0f64;
    for i in 0..a.len() {
        if a[i].to_bits() != b[i].to_bits() {
            n += 1;
            m = m.max((a[i] as f64 - b[i] as f64).abs() / ab[i].max(1e-300));
        }
    }
    (n, m)
}

/// Igualdade bit a bit (compara os bits, então -0 != +0 e NaN só é igual a si mesmo se tiver os mesmos bits). Devolve a 1a posição diferente.
fn primeira_diferenca(a: &[f32], b: &[f32]) -> Option<usize> {
    if a.len() != b.len() {
        return Some(a.len().min(b.len()));
    }
    a.iter().zip(b).position(|(x, y)| x.to_bits() != y.to_bits())
}

// ---------------------------------------------------------------------------------------------------------------------
// Testes puros (rodam sempre; não tocam a GPU)

#[test]
fn plano_tem_as_onze_formas_do_groot_sem_repeticao() {
    let f = formas();
    assert_eq!(f.len(), 11);
    let mut nomes: Vec<_> = f.iter().map(|x| x.nome).collect();
    nomes.sort();
    nomes.dedup();
    assert_eq!(nomes.len(), 11);
    for x in &f {
        assert_eq!(x.colunas % 32, 0, "{}", x.nome);
        assert!(x.linhas * bytes_linha(x.colunas).unwrap() <= i32::MAX as usize, "{}: passa de 2 GiB", x.nome);
    }
    assert!(f.iter().any(|x| x.nome == "lm_head" && x.linhas == 248_320));
    assert_eq!(nome_tensor(&f[0]), "blk.0.ffn_gate_exps.weight");
    assert_eq!(nome_tensor(f.last().unwrap()), "output.weight");
}

#[test]
fn plano_do_anel_passa_de_quatro_l2_respeita_o_teto_e_da_duas_voltas() {
    for l2 in [32usize << 20, 64 << 20, 96 << 20, 128 << 20] {
        for x in formas() {
            let b = x.linhas * bytes_linha(x.colunas).unwrap();
            let (n, k) = plano_anel(b, l2);
            assert!(k >= 1 && n % k == 0 && n >= 2 * k && n >= N_MIN, "{}: n={n} k={k}", x.nome);
            assert!(n <= n_max_efetivo(k), "{}: n={n} passa do teto efetivo {}", x.nome, n_max_efetivo(k));
            // anel frio: mais de 4 L2 de pesos (o teto de 768 MiB nunca corta isso para L2 <= 128 MiB)
            assert!(k * b >= FATOR_L2 * l2, "{} (L2 {} MiB): anel {} abaixo de 4 L2", x.nome, l2 >> 20, k * b);
            assert!(k == 1 || k * b <= ANEL_MAX + b, "{}: anel {}", x.nome, k * b);
            // b: voltas inteiras do MESMO anel
            let nb = plano_sync(k);
            assert!(nb % k == 0 && nb >= N_SYNC_MIN && nb >= k, "{}: n_b={nb} k={k}", x.nome);
            // cobertura: a 1a volta de b e de a toca as K cópias uma vez cada, antes de reusar a 1a
            for n_ops in [n, nb] {
                let seq: Vec<usize> = (0..n_ops).map(|i| indice_anel(i, k)).collect();
                let mut vistas = vec![0usize; k];
                for &c in &seq[..k] {
                    vistas[c] += 1;
                }
                assert!(vistas.iter().all(|&v| v == 1), "{}: a 1a volta não cobre o anel", x.nome);
                if n_ops > k {
                    assert_eq!(seq[k], 0, "{}: a cópia 0 só volta depois de K operações", x.nome);
                }
                assert!(seq.iter().all(|&c| c < k));
                // cada cópia é usada o mesmo número de vezes (voltas inteiras)
                let mut cont = vec![0usize; k];
                for &c in &seq {
                    cont[c] += 1;
                }
                assert!(cont.iter().all(|&v| v == n_ops / k));
            }
        }
    }
    // o caso do revisor: matriz de 1,1 MB (expert) com L2 de 96 MiB: K = 362, a = 724 (duas voltas, passa do alvo 400), b = 362 (uma volta)
    let l2 = 96usize << 20;
    let (n, k) = plano_anel(512 * 2176, l2);
    assert_eq!((n, k), (724, 362));
    assert!(n > N_MAX && n <= n_max_efetivo(k) && n_max_efetivo(k) == 724);
    assert_eq!(plano_sync(k), 362);
    let seq_b: std::collections::BTreeSet<usize> = (0..plano_sync(k)).map(|i| indice_anel(i, k)).collect();
    assert_eq!(seq_b.len(), 362, "b cobre as 362 cópias antes de reusar a primeira");
    // o lm_head (540 MB) cabe numa cópia só; b faz 20 operações (20 voltas de 1 cópia) e o footprint 540 MB passa de 4 x 96 MiB
    assert_eq!(plano_anel(248_320 * 2176, l2).1, 1);
    assert_eq!(plano_sync(1), 20);
    // a contagem máxima esperada em todas as formas com L2 de 96 MiB (estimativa de duração do critério)
    let max_a = formas().iter().map(|x| plano_anel(x.linhas * bytes_linha(x.colunas).unwrap(), l2).0).max().unwrap();
    assert_eq!(max_a, 724);
}

#[test]
fn mediana_e_pico() {
    assert_eq!(mediana(&[3.0, 1.0, 2.0]), 2.0);
    assert_eq!(mediana(&[4.0, 1.0, 2.0, 3.0]), 2.5);
    assert!(mediana(&[]).is_nan());
    // 14.001.000 kHz x 512 bits x 2 = 1.792,1 GB/s
    assert!((pico_gbs(14_001_000, 512) - 1792.128).abs() < 1e-3);
}

#[test]
fn comparador_bit_a_bit_pega_um_bit_trocado_e_o_de_limite_pega_erro_grande() {
    let a = vec![1.0f32, 2.0, -0.0];
    let mut b = a.clone();
    assert_eq!(primeira_diferenca(&a, &b), None);
    b[2] = 0.0;
    assert_eq!(primeira_diferenca(&a, &b), Some(2));
    assert_eq!(primeira_diferenca(&a, &a[..2]), Some(2));
    // matriz sintética pequena: a CPU passa em si mesma e um erro de 1e-4 da soma dos |termos| reprova
    let (rows, cols) = (4usize, 64usize);
    let mut w = Vec::new();
    let mut s = 7u64;
    for _ in 0..rows {
        for _ in 0..cols / 32 {
            w.extend_from_slice(&cutile::half::f16::from_f32(0.02).to_bits().to_le_bytes());
            for _ in 0..32 {
                w.push(((lcg(&mut s) * 100.0) as i8) as u8);
            }
        }
    }
    let x = vec_lcg(cols, 3, 2.0);
    let mut y = vec![0f32; rows];
    gemv_q8_0(&Pool::new(1), &w, rows, cols, &x, &mut y).unwrap();
    assert!(compara(&w, rows, cols, &x, &y).is_ok());
    let (_, ab) = exato_f64(&w, rows, cols, &x);
    y[1] += (1e-4 * ab[1]) as f32;
    assert!(compara(&w, rows, cols, &x, &y).is_err());
}

#[test]
fn sem_a_variavel_de_gate_a_sessao_nao_abre_contexto() {
    if std::env::var("LASTRO_GPU_TESTES").as_deref() == Ok("1") {
        return;
    }
    assert!(sessao().is_none());
}

// ---------------------------------------------------------------------------------------------------------------------
// GPU (só com LASTRO_GPU_TESTES=1)

fn sessao() -> Option<(Arc<Device>, Arc<Stream>)> {
    if std::env::var("LASTRO_GPU_TESTES").as_deref() != Ok("1") {
        eprintln!("IGNORADO: LASTRO_GPU_TESTES=1 não definida (o teste de GPU não tocou o device)");
        return None;
    }
    match Device::new(0) {
        Ok(d) => {
            d.bind_to_thread().expect("bind_to_thread");
            let s = d.new_stream().expect("stream");
            Some((d, s))
        }
        Err(e) => {
            eprintln!("IGNORADO: sem GPU ({e:?})");
            None
        }
    }
}

fn sem_prova(motivo: &str) -> ! {
    println!("VEREDITO: SEM PROVA ({motivo})");
    panic!("SEM PROVA: {motivo}");
}

fn reprova(motivo: &str) -> ! {
    println!("VEREDITO: REPROVA ({motivo})");
    panic!("REPROVA: {motivo}");
}

fn ck(code: cuda_core::sys::cudaError_enum, o_que: &str) {
    if code != cuda_core::sys::cudaError_enum_CUDA_SUCCESS {
        sem_prova(&format!("CUDA {o_que}: código {code:?}"));
    }
}

fn atributo(dev: cuda_core::sys::CUdevice, a: cuda_core::sys::CUdevice_attribute) -> i64 {
    let mut v: i32 = 0;
    // SAFETY: `dev` é o handle do device aberto; `v` é um inteiro local.
    ck(unsafe { cuda_core::sys::cuDeviceGetAttribute(&mut v, a, dev) }, "cuDeviceGetAttribute");
    v as i64
}

fn q8_do_gguf(c: &ConjuntoGguf, f: &Forma) -> Vec<u8> {
    let nome = nome_tensor(f);
    let t = c.tensor(&nome).unwrap_or_else(|| sem_prova(&format!("tensor ausente: {nome}")));
    if t.tipo.0 != 8 {
        sem_prova(&format!("{nome}: tipo {} (esperado Q8_0)", t.tipo.0));
    }
    let por_linha = bytes_linha(f.colunas).unwrap();
    let esperado: Vec<u64> = match f.expert {
        Some(_) => vec![f.colunas as u64, f.linhas as u64, 128],
        None => vec![f.colunas as u64, f.linhas as u64],
    };
    if t.dims != esperado {
        sem_prova(&format!("{nome}: dims {:?}, esperado {esperado:?}", t.dims));
    }
    let b = c.ler_tensor_bytes(&nome).unwrap_or_else(|e| sem_prova(&format!("{nome}: {e}")));
    match f.expert {
        Some(e) => {
            let n = f.linhas * por_linha;
            b[e * n..(e + 1) * n].to_vec()
        }
        None => {
            if b.len() != f.linhas * por_linha {
                sem_prova(&format!("{nome}: {} bytes, esperado {}", b.len(), f.linhas * por_linha));
            }
            b
        }
    }
}

/// Lançamento ASSÍNCRONO do mesmo kernel e dos mesmos parâmetros de `q8_gpu::gemv_q8` (sem `sync`): só o final da cadeia é esperado pelo evento.
///
/// # Safety
/// Mesmo contrato de `gemv_q8`: `w_addr` aponta para `linhas * bytes_linha(colunas)` bytes legíveis, pares, vivos até a stream terminar.
unsafe fn lanca_async(s: &Arc<Stream>, w_addr: u64, linhas: usize, colunas: usize, x: &Tensor<f32>, y: &mut Tensor<f32>) {
    let bm = bm_para(linhas);
    // SAFETY: contrato acima; `x` e `y` têm as formas do `gemv_q8`; a grade `linhas / bm` cobre `y`.
    let w = unsafe { DevicePointer::<i8>::from_cu_deviceptr(w_addr as cuda_core::sys::CUdeviceptr) };
    let r = unsafe { q8_kernels::gemv_q8(y.partition([bm]), w, x).generics(vec![bm.to_string(), colunas.to_string()]).async_on(s) };
    if let Err(e) = r {
        sem_prova(&format!("lançamento assíncrono falhou: {e:?}"));
    }
}

/// Lançamento ASSÍNCRONO de um candidato v2 (mesmo kernel e mesmos parâmetros de `q8_gpu_v2::gemv_q8_v2`, com `async_on`).
///
/// # Safety
/// Mesmo contrato de `gemv_q8_v2`.
unsafe fn lanca_async_v2(s: &Arc<Stream>, c: Candidato, w_addr: u64, linhas: usize, colunas: usize, x: &Tensor<f32>, y: &mut Tensor<f32>) {
    let (bm, u) = q8_gpu_v2::parametros(c, linhas, colunas);
    // SAFETY: contrato acima.
    let w = unsafe { DevicePointer::<i8>::from_cu_deviceptr(w_addr as cuda_core::sys::CUdeviceptr) };
    let r = unsafe { q8v2_kernels::gemv_q8_v2(y.partition([bm]), w, x).generics(q8_gpu_v2::generics(bm, u, colunas)).async_on(s) };
    if let Err(e) = r {
        sem_prova(&format!("lançamento assíncrono ({}) falhou: {e:?}", c.nome()));
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kern {
    Atual,
    V(Candidato),
}

impl Kern {
    fn nome(self) -> &'static str {
        match self {
            Kern::Atual => "atual",
            Kern::V(c) => c.nome(),
        }
    }
}

/// Ordem fixa dos kernels dentro de cada forma.
const KERNS: [Kern; 4] = [Kern::Atual, Kern::V(Candidato::V2a), Kern::V(Candidato::V2b), Kern::V(Candidato::V2c)];

struct Eventos(cuda_core::sys::CUevent, cuda_core::sys::CUevent);
impl Eventos {
    fn novo() -> Self {
        let (mut a, mut b): (cuda_core::sys::CUevent, cuda_core::sys::CUevent) = (std::ptr::null_mut(), std::ptr::null_mut());
        // SAFETY: cria dois eventos com cronometragem (flags 0); o contexto está ativo na thread.
        unsafe {
            ck(cuda_core::sys::cuEventCreate(&mut a, 0), "cuEventCreate");
            ck(cuda_core::sys::cuEventCreate(&mut b, 0), "cuEventCreate");
        }
        Eventos(a, b)
    }
    fn grava_a(&self, s: &Arc<Stream>) {
        // SAFETY: evento e stream válidos.
        ck(unsafe { cuda_core::sys::cuEventRecord(self.0, s.cu_stream()) }, "cuEventRecord(a)");
    }
    /// Grava o evento final, espera por ele e devolve ms entre os dois.
    fn fecha_ms(&self, s: &Arc<Stream>) -> f64 {
        // SAFETY: evento e stream válidos; `cuEventSynchronize` espera o evento final.
        unsafe {
            ck(cuda_core::sys::cuEventRecord(self.1, s.cu_stream()), "cuEventRecord(b)");
            ck(cuda_core::sys::cuEventSynchronize(self.1), "cuEventSynchronize");
            let mut ms = 0f32;
            ck(cuda_core::sys::cuEventElapsedTime_v2(&mut ms, self.0, self.1), "cuEventElapsedTime");
            ms as f64
        }
    }
}
impl Drop for Eventos {
    fn drop(&mut self) {
        // SAFETY: eventos criados em `novo`.
        unsafe {
            cuda_core::sys::cuEventDestroy_v2(self.0);
            cuda_core::sys::cuEventDestroy_v2(self.1);
        }
    }
}

/// Anel de `copias` cópias idênticas de uma matriz na VRAM (um bloco `cuMemAlloc`).
struct Anel {
    base: cuda_core::sys::CUdeviceptr,
    bytes: usize,
    copias: usize,
}
impl Anel {
    fn novo(s: &Arc<Stream>, original: u64, bytes: usize, copias: usize) -> Self {
        let mut base: cuda_core::sys::CUdeviceptr = 0;
        // SAFETY: aloca `bytes * copias` bytes e copia device-para-device da matriz original (viva) para cada fatia; espera a stream.
        unsafe {
            ck(cuda_core::sys::cuMemAlloc_v2(&mut base, bytes * copias), "cuMemAlloc(anel)");
            for i in 0..copias {
                ck(cuda_core::sys::cuMemcpyDtoDAsync_v2(base + (i * bytes) as u64, original as cuda_core::sys::CUdeviceptr, bytes, s.cu_stream()), "cuMemcpyDtoD(anel)");
            }
            ck(cuda_core::sys::cuStreamSynchronize(s.cu_stream()), "cuStreamSynchronize(anel)");
        }
        Anel { base, bytes, copias }
    }
    fn addr(&self, i: usize) -> u64 {
        (self.base + (indice_anel(i, self.copias) * self.bytes) as u64) as u64
    }
}
impl Drop for Anel {
    fn drop(&mut self) {
        // SAFETY: bloco alocado em `novo`; a stream já foi esperada em todas as leituras.
        unsafe {
            cuda_core::sys::cuMemFree_v2(self.base);
        }
    }
}

struct Saida {
    tsv: std::fs::File,
    resumo: std::fs::File,
}

impl Saida {
    fn abre(prefixo: &str) -> Saida {
        let novo = |sufixo: &str| {
            std::fs::OpenOptions::new().write(true).create_new(true).open(format!("{prefixo}{sufixo}")).unwrap_or_else(|e| sem_prova(&format!("saída {prefixo}{sufixo}: {e}")))
        };
        let mut s = Saida { tsv: novo(".tsv"), resumo: novo(".resumo.tsv") };
        writeln!(s.tsv, "{CABECALHO_TSV}").unwrap();
        writeln!(s.resumo, "forma\tchave\tvalor").unwrap();
        s
    }
    fn resumo(&mut self, forma: &str, chave: &str, valor: impl std::fmt::Display) {
        writeln!(self.resumo, "{forma}\t{chave}\t{valor}").unwrap();
        self.resumo.flush().unwrap();
    }
}

fn sobe_f32(s: &Arc<Stream>, v: &[f32]) -> Tensor<f32> {
    api::copy_host_vec_to_device(&Arc::new(v.to_vec())).sync_on(s).unwrap()
}

fn sobe_bytes(s: &Arc<Stream>, v: &[u8]) -> Tensor<u8> {
    api::copy_host_vec_to_device(&Arc::new(v.to_vec())).sync_on(s).unwrap()
}

fn para_host(s: &Arc<Stream>, y: &Tensor<f32>) -> Vec<f32> {
    let n: usize = y.shape().iter().map(|&v| v as usize).product();
    let tmp = api::zeros::<f32>(&[n]).sync_on(s).unwrap();
    // SAFETY: `tmp` e `y` têm `n` floats; a cópia é na mesma stream e o `sync_on` abaixo espera.
    unsafe { cuda_core::memcpy_dtod_async::<f32>(tmp.device_pointer().cu_deviceptr() as u64, y.device_pointer().cu_deviceptr() as u64, n, s).unwrap() };
    api::copy_device_to_host_vec(&Arc::new(tmp)).sync_on(s).unwrap()
}

/// Referência de banda de cópia D2D (só impressa): GB/s lidos + escritos de 5 cópias de 256 MiB, mediana.
fn ref_copia_gbs(s: &Arc<Stream>) -> f64 {
    let n: usize = 256 << 20;
    let (mut a, mut b): (cuda_core::sys::CUdeviceptr, cuda_core::sys::CUdeviceptr) = (0, 0);
    let ev = Eventos::novo();
    let mut v = Vec::new();
    // SAFETY: dois blocos próprios; cópias na stream da sessão, esperadas pelo evento final; liberados no fim.
    unsafe {
        ck(cuda_core::sys::cuMemAlloc_v2(&mut a, n), "cuMemAlloc(ref a)");
        ck(cuda_core::sys::cuMemAlloc_v2(&mut b, n), "cuMemAlloc(ref b)");
        ck(cuda_core::sys::cuMemsetD8Async(a, 1, n, s.cu_stream()), "cuMemsetD8Async");
        for i in 0..6 {
            ev.grava_a(s);
            ck(cuda_core::sys::cuMemcpyDtoDAsync_v2(b, a, n, s.cu_stream()), "cuMemcpyDtoD(ref)");
            let ms = ev.fecha_ms(s);
            if i > 0 {
                v.push(2.0 * n as f64 / (ms * 1e-3) / 1e9);
            }
        }
        cuda_core::sys::cuMemFree_v2(a);
        cuda_core::sys::cuMemFree_v2(b);
    }
    mediana(&v)
}


// ---------------------------------------------------------------------------------------------------------------------
// Testes puros específicos da G8

#[test]
fn profundidade_de_soma_dos_candidatos_nao_passa_da_do_kernel_atual_nas_onze_formas() {
    for f in formas() {
        for c in Candidato::TODOS {
            let (bm, u) = q8_gpu_v2::parametros(c, f.linhas, f.colunas);
            assert_eq!(f.linhas % bm, 0, "{} {}", f.nome, c.nome());
            assert_eq!((f.colunas / 32) % u, 0, "{} {}", f.nome, c.nome());
            // o limite D do atual usa prof_gpu(cols) = K/32 + 5 + 2; o do candidato é K/(32 U) + 5 + log2 U + 2
            assert!(q8_gpu_v2::profundidade(f.colunas, u) <= prof_gpu(f.colunas), "{} {}: {} > {}", f.nome, c.nome(), q8_gpu_v2::profundidade(f.colunas, u), prof_gpu(f.colunas));
            // logo gama(prof_cand) <= gama(prof_atual): o limite D NAO e ampliado
            assert!(gama(q8_gpu_v2::profundidade(f.colunas, u)) <= gama(prof_gpu(f.colunas)));
        }
    }
}

#[test]
fn blocos_de_grade_e_bytes_em_voo_por_candidato_nas_formas_pequenas() {
    // expert gate/up 512x2048: o atual tem 64 blocos de 256 bytes por iteração; os candidatos têm mais blocos e/ou mais bytes em voo
    let (l, c) = (512usize, 2048usize);
    let atual = (l / bm_para(l), bm_para(l) * 32);
    assert_eq!(atual, (64, 256));
    let em_voo = |cand: Candidato| {
        let (bm, u) = q8_gpu_v2::parametros(cand, l, c);
        (l / bm, bm * u * 32)
    };
    assert_eq!(em_voo(Candidato::V2a), (64, 2048));
    assert_eq!(em_voo(Candidato::V2b), (256, 512));
    assert_eq!(em_voo(Candidato::V2c), (512, 512));
}

#[test]
fn diferenca_bit_a_bit_e_o_erro_relativo() {
    let a = [1.0f32, 2.0, 3.0];
    let b = [1.0f32, 2.5, 3.0];
    let (n, m) = diferenca(&a, &b, &[1.0, 5.0, 1.0]);
    assert_eq!(n, 1);
    assert!((m - 0.1).abs() < 1e-12);
    assert_eq!(diferenca(&a, &a, &[1.0; 3]).0, 0);
}

/// Compila cada candidato até o IR do Tile (alvo fixo `sm_120`; nenhum contexto CUDA) para todas as formas e candidatos: pega erro de tipo de forma
/// do kernel sem GPU. Quando o `tileiras` existe (variável de ambiente do toolkit, locais padrão ou PATH), leva a compilação até o CUBIN
/// (`bytecode()` + `run_tileiras(.., "sm_120", ..)`), sem GPU. Sem `tileiras`, imprime que pulou, salvo com `LASTRO_EXIGE_TILEIRAS=1` (usado por
/// `compila-g8.sh`, que roda este teste no computador da 5090 antes da janela): aí a ausência é falha. O resultado NÃO entra no critério da janela
/// (falha de compilação não vira REPROVADO): só impede o lançamento.
#[test]
fn candidatos_compilam_ate_o_ir_e_ate_o_cubin_nas_onze_formas() {
    use cutile::compile_api::KernelCompiler;
    use cutile::cutile_compiler::compiler::utils::CompileOptions;
    use cutile::cutile_compiler::cuda_tile_runtime_utils::{run_tileiras, tileiras_binary, TileirasOptions};
    use cutile::cutile_compiler::hints::DebugInfoLevel;
    use moe_rt::q8_gpu_v2::q8v2_kernels::__module_ast_self;
    let tileiras = tileiras_binary();
    let existe = tileiras.is_file() || std::process::Command::new(&tileiras).arg("--version").output().map(|o| o.status.success()).unwrap_or(false);
    let exige = std::env::var("LASTRO_EXIGE_TILEIRAS").as_deref() == Ok("1");
    if !existe {
        assert!(!exige, "LASTRO_EXIGE_TILEIRAS=1 mas o tileiras nao foi encontrado ({})", tileiras.display());
        println!("PULOU: tileiras ausente; so a geracao do IR do Tile foi testada");
    }
    std::thread::Builder::new()
        .stack_size(16_000_000)
        .spawn(move || {
            let mut vistos = std::collections::BTreeSet::new();
            let mut cubins = 0usize;
            for f in formas() {
                for c in Candidato::TODOS {
                    let (bm, u) = q8_gpu_v2::parametros(c, f.linhas, f.colunas);
                    if !vistos.insert((bm, u, f.colunas)) {
                        continue;
                    }
                    let a = KernelCompiler::new(__module_ast_self, "q8v2_kernels", "gemv_q8_v2")
                        .target("sm_120")
                        .generics(q8_gpu_v2::generics(bm, u, f.colunas))
                        .strides(&[("y", &[1]), ("x", &[1])])
                        .options(CompileOptions::default().debug_info(DebugInfoLevel::None))
                        .compile()
                        .unwrap_or_else(|e| panic!("{} {}: BM={bm} U={u} K={}: {e}", f.nome, c.nome(), f.colunas));
                    let ir = a.ir_text();
                    assert!(ir.contains("load_ptr_tko") && ir.contains("reduce"), "{} {}: IR sem carga por ponteiro ou sem redução", f.nome, c.nome());
                    if existe {
                        let bc = a.bytecode().unwrap_or_else(|e| panic!("{} {}: BM={bm} U={u} K={}: bytecode: {e}", f.nome, c.nome(), f.colunas));
                        let cubin = run_tileiras(&bc, "sm_120", &TileirasOptions::default()).unwrap_or_else(|e| panic!("{} {}: BM={bm} U={u} K={}: tileiras: {e}", f.nome, c.nome(), f.colunas));
                        assert!(!cubin.is_empty(), "{} {}: cubin vazio", f.nome, c.nome());
                        cubins += 1;
                    }
                }
            }
            assert!(vistos.len() >= 3);
            if existe {
                assert_eq!(cubins, vistos.len());
                println!("cubin ok: {cubins} combinacoes (BM, U, K) compiladas ate o cubin sm_120 sem GPU");
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

// ---------------------------------------------------------------------------------------------------------------------
// GPU

fn roda_sync(s: &Arc<Stream>, k: Kern, addr: u64, f: &Forma, xd: &Tensor<f32>, yd: &mut Tensor<f32>) {
    // SAFETY: `addr` aponta para uma matriz (ou fatia do anel) de `f.linhas * bytes_linha(f.colunas)` bytes viva; as funções esperam a stream.
    let r = unsafe {
        match k {
            Kern::Atual => gemv_q8(s, addr, f.linhas, f.colunas, xd, yd).map_err(|e| e.to_string()),
            Kern::V(c) => gemv_q8_v2(s, c, addr, f.linhas, f.colunas, xd, yd).map_err(|e| e.to_string()),
        }
    };
    if let Err(e) = r {
        sem_prova(&format!("{} {}: {e}", f.nome, k.nome()));
    }
}

fn roda_async(s: &Arc<Stream>, k: Kern, addr: u64, f: &Forma, xd: &Tensor<f32>, yd: &mut Tensor<f32>) {
    // SAFETY: idem; o evento final espera a cadeia inteira antes de qualquer tensor sair de escopo.
    unsafe {
        match k {
            Kern::Atual => lanca_async(s, addr, f.linhas, f.colunas, xd, yd),
            Kern::V(c) => lanca_async_v2(s, c, addr, f.linhas, f.colunas, xd, yd),
        }
    }
}

#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1 (janela controlada)"]
fn gpu_g8_microbench() {
    let Some((dev, s)) = sessao() else { return };
    let gguf = std::env::var_os("GROOT_GGUF").map(PathBuf::from).filter(|p| p.is_file()).unwrap_or_else(|| sem_prova("GROOT_GGUF ausente ou inválida"));
    let prefixo = std::env::var("LASTRO_G8_SAIDA").unwrap_or_else(|_| sem_prova("LASTRO_G8_SAIDA ausente"));
    let mut out = Saida::abre(&prefixo);
    let c = ConjuntoGguf::abrir(&gguf).unwrap_or_else(|e| sem_prova(&format!("abrir o Groot: {e}")));

    let cu = dev.cu_device();
    use cuda_core::sys::*;
    let clock = atributo(cu, CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE);
    let largura = atributo(cu, CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH);
    let l2 = atributo(cu, CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE) as usize;
    let sms = atributo(cu, CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT);
    if clock <= 0 || largura <= 0 || l2 == 0 {
        sem_prova(&format!("consulta de pico inválida: relógio {clock} kHz, barramento {largura} bits, L2 {l2}"));
    }
    let pico = pico_gbs(clock, largura);
    let ref_copia = ref_copia_gbs(&s);
    out.resumo("_placa", "nome", dev.name().unwrap_or_else(|_| "desconhecido".into()));
    out.resumo("_placa", "sms", sms);
    out.resumo("_placa", "l2_bytes", l2);
    out.resumo("_placa", "pico_gbs", format!("{pico:.1}"));
    out.resumo("_placa", "ref_copia_d2d_gbs", format!("{ref_copia:.1}"));
    out.resumo("_placa", "reps", REPS);
    out.resumo("_placa", "descarte", DESCARTE);
    println!("placa: {sms} SMs, L2 {} MiB, pico por consulta {pico:.1} GB/s, cópia D2D medida {ref_copia:.1} GB/s", l2 >> 20);

    let mut concluidas = 0usize;
    for f in formas() {
        let por_linha = bytes_linha(f.colunas).unwrap();
        let bytes = f.linhas * por_linha;
        let w = q8_do_gguf(&c, &f);
        assert_eq!(w.len(), bytes);
        let x = vec_lcg(f.colunas, 77 + f.linhas as u64, 3.0);
        let wd = sobe_bytes(&s, &w);
        let xd = sobe_f32(&s, &x);
        let mut yd = api::zeros::<f32>(&[f.linhas]).sync_on(&s).unwrap();
        let w_addr = wd.device_pointer().cu_deviceptr() as u64;
        let (n_a, copias) = plano_anel(bytes, l2);
        let n_b = plano_sync(copias);
        if copias * bytes < FATOR_L2 * l2 {
            sem_prova(&format!("{}: anel frio de {} bytes abaixo de {FATOR_L2} L2 ({l2} bytes cada)", f.nome, copias * bytes));
        }
        let anel = Anel::novo(&s, w_addr, bytes, copias);

        // referências da forma, uma vez
        let refs = Ref::nova(&w, f.linhas, f.colunas, &x).unwrap_or_else(|e| sem_prova(&format!("{}: referência: {e}", f.nome)));
        // o kernel ATUAL: determinístico e dentro do limite D (se não, a harness ou o kernel atual estão errados: REPROVA a janela)
        roda_sync(&s, Kern::Atual, w_addr, &f, &xd, &mut yd);
        let y_ref = para_host(&s, &yd);
        roda_sync(&s, Kern::Atual, w_addr, &f, &xd, &mut yd);
        if let Some(i) = primeira_diferenca(&y_ref, &para_host(&s, &yd)) {
            reprova(&format!("{}: o gemv_q8 atual não é determinístico entre duas execuções (linha {i})", f.nome));
        }
        let (pf0, pc0) = compara_ref(&refs, f.colunas, &y_ref).unwrap_or_else(|e| reprova(&format!("{}: atual fora do limite D: {e}", f.nome)));
        out.resumo(f.nome, "bytes_pesos", bytes);
        out.resumo(f.nome, "n_ops_assincrono", n_a);
        out.resumo(f.nome, "n_ops_sync", n_b);
        out.resumo(f.nome, "copias_anel", copias);
        out.resumo(f.nome, "atual_erro_max_rel_f64", format!("{pf0:.3e}"));
        out.resumo(f.nome, "atual_erro_max_rel_cpu", format!("{pc0:.3e}"));
        out.resumo(f.nome, "atual_equivalencia", "ok");

        // equivalência de cada candidato (limite D, sem ampliação; diferença contra o atual)
        let mut y_sync: Vec<(Kern, Vec<f32>)> = vec![(Kern::Atual, y_ref.clone())];
        for cand in Candidato::TODOS {
            let k = Kern::V(cand);
            roda_sync(&s, k, w_addr, &f, &xd, &mut yd);
            let y_c = para_host(&s, &yd);
            let n = cand.nome();
            let (linhas_dif, dif_rel) = diferenca(&y_c, &y_ref, &refs.ab);
            out.resumo(f.nome, &format!("{n}_linhas_diferentes_do_atual"), linhas_dif);
            out.resumo(f.nome, &format!("{n}_dif_max_rel_ao_atual"), format!("{dif_rel:.3e}"));
            match compara_ref(&refs, f.colunas, &y_c) {
                Ok((pf, pc)) => {
                    out.resumo(f.nome, &format!("{n}_erro_max_rel_f64"), format!("{pf:.3e}"));
                    out.resumo(f.nome, &format!("{n}_erro_max_rel_cpu"), format!("{pc:.3e}"));
                    out.resumo(f.nome, &format!("{n}_equivalencia"), "ok");
                }
                Err(e) => {
                    out.resumo(f.nome, &format!("{n}_equivalencia"), format!("reprova_D: {}", e.replace('\t', " ")));
                }
            }
            y_sync.push((k, y_c));
        }

        let ev = Eventos::novo();
        for k in KERNS {
            let y_k = &y_sync.iter().find(|(kk, _)| *kk == k).unwrap().1;
            for modo in ["a_frio", "b_frio"] {
                let n = if modo == "a_frio" { n_a } else { n_b };
                let mut us = Vec::new();
                let mut enqs = Vec::new();
                for rep in 0..(DESCARTE + REPS) {
                    let descartado = rep < DESCARTE;
                    let (tempo_ms, enq_us) = if modo == "b_frio" {
                        let t = Instant::now();
                        for i in 0..n {
                            roda_sync(&s, k, anel.addr(i), &f, &xd, &mut yd);
                        }
                        (t.elapsed().as_secs_f64() * 1e3, f64::NAN)
                    } else {
                        ev.grava_a(&s);
                        let t = Instant::now();
                        for i in 0..n {
                            roda_async(&s, k, anel.addr(i), &f, &xd, &mut yd);
                        }
                        let enq = t.elapsed().as_secs_f64() * 1e6 / n as f64;
                        (ev.fecha_ms(&s), enq)
                    };
                    let us_op = tempo_ms * 1e3 / n as f64;
                    let gbs = bytes as f64 / (us_op * 1e-6) / 1e9;
                    writeln!(
                        out.tsv,
                        "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{:.3}\t{:.3}\t{}",
                        f.nome,
                        k.nome(),
                        nome_tensor(&f),
                        f.linhas,
                        f.colunas,
                        bytes,
                        modo,
                        rep,
                        descartado as u8,
                        n,
                        tempo_ms,
                        us_op,
                        gbs,
                        gbs / pico * 100.0,
                        if enq_us.is_nan() { "NA".to_string() } else { format!("{enq_us:.4}") }
                    )
                    .unwrap();
                    if !descartado {
                        us.push(us_op);
                        if !enq_us.is_nan() {
                            enqs.push(enq_us);
                        }
                    }
                }
                out.tsv.flush().unwrap();
                // o resultado final da leitura é igual bit a bit ao do PRÓPRIO kernel síncrono (confere que o laço encadeado e o anel não mudam nada)
                if let Some(i) = primeira_diferenca(y_k, &para_host(&s, &yd)) {
                    reprova(&format!("{}: leitura {} {modo} difere bit a bit do próprio kernel síncrono (linha {i})", f.nome, k.nome()));
                }
                let med = mediana(&us);
                let p = format!("{}_{modo}", k.nome());
                if !enqs.is_empty() {
                    out.resumo(f.nome, &format!("{p}_enq_us_op_mediana"), format!("{:.4}", mediana(&enqs)));
                }
                out.resumo(f.nome, &format!("{p}_reps_medidas"), us.len());
                out.resumo(f.nome, &format!("{p}_us_op_mediana"), format!("{med:.4}"));
                out.resumo(f.nome, &format!("{p}_us_op_min"), format!("{:.4}", us.iter().cloned().fold(f64::INFINITY, f64::min)));
                out.resumo(f.nome, &format!("{p}_us_op_max"), format!("{:.4}", us.iter().cloned().fold(0.0, f64::max)));
                out.resumo(f.nome, &format!("{p}_gbs_mediana"), format!("{:.3}", bytes as f64 / (med * 1e-6) / 1e9));
                out.resumo(f.nome, &format!("{p}_pct_pico_mediana"), format!("{:.3}", bytes as f64 / (med * 1e-6) / 1e9 / pico * 100.0));
            }
        }
        concluidas += 1;
        println!("ok {}: {}x{} medida concluída para atual, v2a, v2b e v2c", f.nome, f.linhas, f.colunas);
    }
    out.resumo("_geral", "formas_concluidas", concluidas);
    out.resumo("_geral", "formas_planejadas", formas().len());
    if concluidas != formas().len() {
        sem_prova(&format!("{concluidas} de {} formas concluídas", formas().len()));
    }
    println!("VEREDITO: PASSA (medida válida: harness, equivalência do atual e repetições completas; a escolha do candidato é do analisador; não é aprovação de desempenho)");
}
