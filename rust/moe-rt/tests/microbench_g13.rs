//! G13: microbench dos 8 experts de um token AGRUPADOS (`experts_grade`: gate+up numa grade, silu, down numa grade, acumulação ponderada = 4 lançamentos) contra
//! o laço por expert que o motor usa hoje (`ref`: gate, up, silu_mul, down, acc por expert = 40 lançamentos, o `ea` nos três gemv), no cenário `cadeia8` da G11:
//! 8 experts reais (experts 0 a 7 da camada 0, slot = gate||up||down como no cache) num anel de slots maior que 4 L2 (leitura fria), um "token" = os 8 experts.
//! Critério: `qual-runs/G13-EXPERTS-GRADE-20261116/CRITERIO.md` (congelado antes dos dados). É uma MEDIDA (quanto do tempo é lançamento e espera), sem regra de decisão.
//!
//! Por modo, `REPS` repetições medidas (mais 1 descartada), mediana, mínimo e máximo, em us por token:
//! - `ref_b`: o laço com um `sync_on` por lançamento (como o motor); `ref_a`: o mesmo laço encadeado sem espera (eventos em volta);
//! - `grade_b`: como o motor com a chave `grade` (cada token sobe a tabela de 24 endereços, `copy_host_vec_to_device`, e lança as 4 fases com `sync`);
//!   `grade_a`: as 4 fases encadeadas sem espera, com as tabelas dos tokens já no device (sem a subida).
//! `ref_b - ref_a` por token é o custo de lançamento e espera do laço (o que o agrupamento pode tirar); `grade_b - grade_a`, o que resta depois dele.
//! Equivalência: o resultado de um token do `grade` contra o do `ref` (cada `dn` dos 8 experts e o acumulador final): igualdade bit a bit é o ESPERADO e é
//! relatada (`grade_dn_posicoes_diferentes`, `grade_acc_posicoes_diferentes`); diferença acima de `TOL_REL` (1e-3 do maior |valor| do `ref`) reprova o harness
//! (é defeito do kernel novo, não ruído de arredondamento). Cada leitura `a`/`b` de cada modo tem de repetir bit a bit o seu próprio resultado de referência.
//! Variáveis: `LASTRO_GPU_TESTES=1`, `GROOT_GGUF`, `LASTRO_G13_MICRO_SAIDA` (prefixo de DOIS arquivos NOVOS: `.tsv` e `.resumo.tsv`).
//! Teste de GPU `#[ignore]`: `gpu_g13_microbench`. Testes puros: plano do anel e da cadeia, comparador, plano das fases e a compilação das 4 entradas até o IR e,
//! com `tileiras`, até o cubin `sm_120` (`LASTRO_EXIGE_TILEIRAS=1` torna o `tileiras` obrigatório).
#![allow(unsafe_code)]
use cuda_core::{Device, Stream};
use cutile::prelude::*;
use cutile::tensor::PartitionMut;
use moe_rt::experts_grade::{self, Lanc, N_EXPERTS_GRADE};
use moe_rt::gguf::ConjuntoGguf;
use moe_rt::moe_gpu::moe_kernels;
use moe_rt::q8_gpu::{bytes_linha, LayoutExpert, Mat};
use moe_rt::q8_gpu_expert_v2::{gemv_q8_expert_v2, CandExp};
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

/// Repetições medidas por leitura (mais 1 descartada antes delas).
const REPS: usize = 9;
const DESCARTE: usize = 1;
/// O anel de slots passa de 4 L2 e nunca de 768 MiB; a cadeia dá pelo menos duas voltas e pelo menos `N_TOK_MIN` tokens.
const FATOR_L2: usize = 4;
const ANEL_MAX: usize = 768 << 20;
const N_TOK_MIN: usize = 20;
/// Diferença relativa (ao maior |valor| do `ref`) acima da qual o `grade` reprova o harness.
const TOL_REL: f64 = 1e-3;

pub const LAYOUT: LayoutExpert = LayoutExpert { hidden: 2048, inter: 512 };
pub const N_EXPERTS: usize = N_EXPERTS_GRADE;
/// Pesos de acumulação dos 8 experts (distintos, para que a ordem de soma apareça na conferência).
pub const PESOS: [f32; N_EXPERTS] = [0.3, 0.2, 0.15, 0.1, 0.1, 0.05, 0.05, 0.05];
pub const CABECALHO_TSV: &str = "cenario\tmodo\trep\tdescartado\tn_tokens\ttempo_ms\tus_token";

/// Plano do anel de slots: `(copias, n_tokens)`. `copias` é múltiplo de 8 (a cópia `i % copias` é do expert `i % 8` em todas as voltas).
pub fn plano_cadeia(slot_bytes: usize, l2: usize) -> (usize, usize) {
    let quer = (FATOR_L2 * l2).div_ceil(slot_bytes.max(1)).max(1);
    let teto = (ANEL_MAX / slot_bytes.max(1)).max(1);
    let copias = (quer.min(teto).div_ceil(N_EXPERTS) * N_EXPERTS).max(N_EXPERTS);
    let n_tok = N_TOK_MIN.max((2 * copias).div_ceil(N_EXPERTS));
    (copias, n_tok)
}

pub fn indice_anel(i: usize, copias: usize) -> usize {
    i % copias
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

fn lcg(s: &mut u64) -> f32 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*s >> 40) as f32 / 16777216.0) * 2.0 - 1.0
}

fn vec_lcg(n: usize, seed: u64, amp: f32) -> Vec<f32> {
    let mut s = seed;
    (0..n).map(|_| lcg(&mut s) * amp).collect()
}

/// Igualdade bit a bit (compara os bits). Devolve a 1a posição diferente.
fn primeira_diferenca(a: &[f32], b: &[f32]) -> Option<usize> {
    if a.len() != b.len() {
        return Some(a.len().min(b.len()));
    }
    a.iter().zip(b).position(|(x, y)| x.to_bits() != y.to_bits())
}

/// `(posições diferentes bit a bit, maior |a - b| / max(|valor máximo de b|, 1e-30))`.
fn diferenca(a: &[f32], b: &[f32]) -> (usize, f64) {
    let escala = b.iter().fold(0f64, |m, v| m.max((*v as f64).abs())).max(1e-30);
    let (mut n, mut m) = (0usize, 0f64);
    for i in 0..a.len().min(b.len()) {
        if a[i].to_bits() != b[i].to_bits() {
            n += 1;
            m = m.max((a[i] as f64 - b[i] as f64).abs() / escala);
        }
    }
    (n + a.len().abs_diff(b.len()), m)
}

// ---------------------------------------------------------------------------------------------------------------------
// Testes puros (rodam sempre; não tocam a GPU)

#[test]
fn mediana_e_comparadores() {
    assert_eq!(mediana(&[3.0, 1.0, 2.0]), 2.0);
    assert_eq!(mediana(&[4.0, 1.0, 2.0, 3.0]), 2.5);
    assert!(mediana(&[]).is_nan());
    let a = vec![1.0f32, 2.0, -0.0];
    let mut b = a.clone();
    assert_eq!(primeira_diferenca(&a, &b), None);
    assert_eq!(diferenca(&a, &b), (0, 0.0));
    b[2] = 0.0;
    assert_eq!(primeira_diferenca(&a, &b), Some(2));
    assert_eq!(diferenca(&a, &b).0, 1);
    assert_eq!(primeira_diferenca(&a, &a[..2]), Some(2));
    assert_eq!(diferenca(&a, &a[..2]).0, 1);
    // um erro de 1e-2 do maior valor passa de TOL_REL; de 1e-5 não
    let r = vec![100.0f32, 1.0];
    assert!(diferenca(&[101.0, 1.0], &r).1 > TOL_REL);
    assert!(diferenca(&[100.001, 1.0], &r).1 < TOL_REL);
}

#[test]
fn plano_da_cadeia_passa_de_quatro_l2_e_e_multiplo_de_oito() {
    let slot = LAYOUT.bytes_expert().unwrap();
    for l2 in [32usize << 20, 64 << 20, 96 << 20, 128 << 20] {
        let (k, t) = plano_cadeia(slot, l2);
        assert!(k * slot >= FATOR_L2 * l2 && k * slot <= ANEL_MAX + N_EXPERTS * slot, "L2 {} MiB: {k} cópias", l2 >> 20);
        assert!(k % N_EXPERTS == 0 && N_EXPERTS * t >= 2 * k && t >= N_TOK_MIN);
    }
    assert_eq!(plano_cadeia(slot, 96 << 20), (128, 32));
    assert!((1..=64).all(|l2m| plano_cadeia(slot, l2m << 20).0 % N_EXPERTS == 0));
}

#[test]
fn pesos_do_microbench_sao_finitos_distintos_e_8() {
    assert_eq!(PESOS.len(), N_EXPERTS);
    assert!(PESOS.iter().all(|w| w.is_finite() && *w > 0.0));
    assert!(PESOS[0] != PESOS[1] && PESOS[1] != PESOS[2]);
}

#[test]
fn fases_do_groot_batem_com_o_layout_do_expert() {
    let (_, l, c) = LAYOUT.matriz(0, Mat::Gate).unwrap();
    let p = experts_grade::plano_gemv(2 * N_EXPERTS, l, c, 0, false).unwrap();
    assert_eq!((p.blocos, p.y_len(), p.x_len()), (1024, 16 * 512, 2048));
    let (_, l, c) = LAYOUT.matriz(0, Mat::Down).unwrap();
    let p = experts_grade::plano_gemv(N_EXPERTS, l, c, 2 * N_EXPERTS, true).unwrap();
    assert_eq!((p.blocos, p.y_len(), p.x_len()), (2048, 8 * 2048, 8 * 512));
}

/// As 4 entradas do módulo agrupado compilam até o IR do Tile (e, com `tileiras`, até o cubin `sm_120`) nas formas reais do Groot. Imprime `cubin ok: ...` com a contagem.
#[test]
fn kernels_agrupados_compilam_ate_o_ir_e_ate_o_cubin_nas_formas_do_groot() {
    use cutile::compile_api::KernelCompiler;
    use cutile::cutile_compiler::compiler::utils::CompileOptions;
    use cutile::cutile_compiler::cuda_tile_runtime_utils::{run_tileiras, tileiras_binary, TileirasOptions};
    use cutile::cutile_compiler::hints::DebugInfoLevel;
    use moe_rt::experts_grade::grade_kernels::__module_ast_self;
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
            let (_, lg, cg) = LAYOUT.matriz(0, Mat::Gate).unwrap();
            let (_, ld, cd) = LAYOUT.matriz(0, Mat::Down).unwrap();
            let p_gu = experts_grade::plano_gemv(2 * N_EXPERTS, lg, cg, 0, false).unwrap();
            let p_dn = experts_grade::plano_gemv(N_EXPERTS, ld, cd, 2 * N_EXPERTS, true).unwrap();
            // (entrada, generics, strides dos tensores)
            let casos: Vec<(&str, Vec<String>, Vec<(&str, Vec<i32>)>)> = vec![
                ("gemv_q8_v2_grade", p_gu.generics(), vec![("y", vec![1]), ("tab", vec![1]), ("x", vec![1])]),
                ("gemv_q8_v2_grade", p_dn.generics(), vec![("y", vec![1]), ("tab", vec![1]), ("x", vec![1])]),
                ("moe_silu_mul_grade", vec![LAYOUT.inter.to_string(), N_EXPERTS.to_string()], vec![("out", vec![1]), ("gu", vec![1])]),
                ("moe_acc_grade", vec![LAYOUT.hidden.to_string()], vec![("out", vec![1]), ("a0", vec![1]), ("dn", vec![1])]),
            ];
            let mut cubins = 0usize;
            for (entrada, generics, strides) in &casos {
                let s: Vec<(&str, &[i32])> = strides.iter().map(|(n, v)| (*n, v.as_slice())).collect();
                let a = KernelCompiler::new(__module_ast_self, "grade_kernels", entrada)
                    .target("sm_120")
                    .generics(generics.clone())
                    .strides(&s)
                    .options(CompileOptions::default().debug_info(DebugInfoLevel::None))
                    .compile()
                    .unwrap_or_else(|e| panic!("{entrada} {generics:?}: {e}"));
                let ir = a.ir_text();
                if *entrada == "gemv_q8_v2_grade" {
                    assert!(ir.contains("int_to_ptr") && ir.contains("load_ptr_tko") && ir.contains("reduce"), "{entrada}: IR sem int_to_ptr, carga por ponteiro ou redução");
                }
                if existe {
                    let bc = a.bytecode().unwrap_or_else(|e| panic!("{entrada} {generics:?}: bytecode: {e}"));
                    let cubin = run_tileiras(&bc, "sm_120", &TileirasOptions::default()).unwrap_or_else(|e| panic!("{entrada} {generics:?}: tileiras: {e}"));
                    assert!(!cubin.is_empty(), "{entrada}: cubin vazio");
                    cubins += 1;
                }
            }
            if existe {
                assert_eq!(cubins, casos.len());
                println!("cubin ok: {cubins} kernels agrupados compilados ate o cubin sm_120 sem GPU");
            }
        })
        .unwrap()
        .join()
        .unwrap();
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

/// Anel de `copias` slots de expert (cada um `bytes` bytes), a cópia `i` é a do expert `i % n_orig` de `original` (`n_orig` slots contíguos).
struct AnelSlots {
    base: cuda_core::sys::CUdeviceptr,
    bytes: usize,
    copias: usize,
}
impl AnelSlots {
    fn novo(s: &Arc<Stream>, original: u64, bytes: usize, n_orig: usize, copias: usize) -> Self {
        let mut base: cuda_core::sys::CUdeviceptr = 0;
        // SAFETY: aloca `bytes * copias` bytes e copia device-para-device de `n_orig` slots vivos para cada fatia; espera a stream.
        unsafe {
            ck(cuda_core::sys::cuMemAlloc_v2(&mut base, bytes * copias), "cuMemAlloc(anel de slots)");
            for i in 0..copias {
                ck(cuda_core::sys::cuMemcpyDtoDAsync_v2(base + (i * bytes) as u64, (original + ((i % n_orig) * bytes) as u64) as cuda_core::sys::CUdeviceptr, bytes, s.cu_stream()), "cuMemcpyDtoD(anel de slots)");
            }
            ck(cuda_core::sys::cuStreamSynchronize(s.cu_stream()), "cuStreamSynchronize(anel de slots)");
        }
        AnelSlots { base, bytes, copias }
    }
    fn addr(&self, i: usize) -> u64 {
        (self.base + (indice_anel(i, self.copias) * self.bytes) as u64) as u64
    }
}
impl Drop for AnelSlots {
    fn drop(&mut self) {
        // SAFETY: bloco alocado em `novo`; a stream já foi esperada.
        unsafe {
            cuda_core::sys::cuMemFree_v2(self.base);
        }
    }
}

fn sobe_f32(s: &Arc<Stream>, v: &[f32]) -> Tensor<f32> {
    api::copy_host_vec_to_device(&Arc::new(v.to_vec())).sync_on(s).unwrap()
}

fn sobe_bytes(s: &Arc<Stream>, v: &[u8]) -> Tensor<u8> {
    api::copy_host_vec_to_device(&Arc::new(v.to_vec())).sync_on(s).unwrap()
}

fn sobe_i64(s: &Arc<Stream>, v: &[i64]) -> Tensor<i64> {
    api::copy_host_vec_to_device(&Arc::new(v.to_vec())).sync_on(s).unwrap()
}

fn para_host(s: &Arc<Stream>, y: &Tensor<f32>) -> Vec<f32> {
    let n: usize = y.shape().iter().map(|&v| v as usize).product();
    let tmp = api::zeros::<f32>(&[n]).sync_on(s).unwrap();
    // SAFETY: `tmp` e `y` têm `n` floats; a cópia é na mesma stream e o `sync_on` abaixo espera.
    unsafe { cuda_core::memcpy_dtod_async::<f32>(tmp.device_pointer().cu_deviceptr() as u64, y.device_pointer().cu_deviceptr() as u64, n, s).unwrap() };
    api::copy_device_to_host_vec(&Arc::new(tmp)).sync_on(s).unwrap()
}

/// Buffers do laço por expert (os do `MoeRascunho`).
struct Laco {
    x: Tensor<f32>,
    g: Tensor<f32>,
    u: Tensor<f32>,
    h: Tensor<f32>,
    dn: Tensor<f32>,
    zero: Tensor<f32>,
    acc_a: Tensor<f32>,
    acc_b: Tensor<f32>,
}

/// Buffers do caminho agrupado.
struct Agrupado {
    gu8: Tensor<f32>,
    h8: Tensor<f32>,
    dn8: Tensor<f32>,
    out: Tensor<f32>,
}

/// Lançamento ASSÍNCRONO do `ea` de uma matriz de expert (os mesmos kernel e parâmetros de `gemv_q8_expert_v2`, com `async_on`).
///
/// # Safety
/// `w_addr` aponta para a matriz de `linhas x colunas` viva até o evento final; `x` e `y` têm as formas conferidas.
unsafe fn lanca_async_ea(s: &Arc<Stream>, w_addr: u64, linhas: usize, colunas: usize, x: &Tensor<f32>, y: &mut Tensor<f32>) {
    use cutile::tile_kernel::DevicePointer;
    use moe_rt::q8_gpu_v2::{self, q8v2_kernels};
    // SAFETY: contrato acima; a grade `linhas / 8` cobre `y`.
    let w = unsafe { DevicePointer::<i8>::from_cu_deviceptr(w_addr as cuda_core::sys::CUdeviceptr) };
    let r = unsafe { q8v2_kernels::gemv_q8_v2(y.partition([8]), w, x).generics(q8_gpu_v2::generics(8, 8, colunas)).async_on(s) };
    if let Err(e) = r {
        sem_prova(&format!("lançamento assíncrono do ea falhou: {e:?}"));
    }
}

/// Um expert pelo laço (5 lançamentos). `sincrono`: um `sync_on` por lançamento (como o motor). `a_in_zero`: o acumulador de entrada é o tensor de zeros.
fn um_expert_ref(s: &Arc<Stream>, slot: u64, peso: f32, b: &mut Laco, a_in_zero: bool, sincrono: bool) {
    let gu = LAYOUT.matriz(0, Mat::Up).unwrap().0 as u64;
    let (f, n) = (LAYOUT.inter, LAYOUT.hidden);
    let falha = |o: &str, e: String| -> ! { sem_prova(&format!("cadeia ref {o}: {e}")) };
    // SAFETY: o slot tem `bytes_expert` bytes vivos até o evento/sync final; formas dos tensores fixadas no preparo; N potência de dois.
    unsafe {
        for (m, off, y_is_g) in [(Mat::Gate, 0u64, true), (Mat::Up, gu, false)] {
            let y = if y_is_g { &mut b.g } else { &mut b.u };
            if sincrono {
                if let Err(e) = gemv_q8_expert_v2(s, CandExp::Ea, slot, LAYOUT, 0, m, &b.x, y) {
                    falha("gemv", e.to_string());
                }
            } else {
                lanca_async_ea(s, slot + off, LAYOUT.inter, LAYOUT.hidden, &b.x, y);
            }
        }
        let r = if sincrono {
            moe_kernels::moe_silu_mul((&mut b.h).partition([f]), &b.g, &b.u).generics(vec![f.to_string()]).sync_on(s)
        } else {
            moe_kernels::moe_silu_mul((&mut b.h).partition([f]), &b.g, &b.u).generics(vec![f.to_string()]).async_on(s)
        };
        if let Err(e) = r {
            falha("silu_mul", format!("{e:?}"));
        }
        if sincrono {
            if let Err(e) = gemv_q8_expert_v2(s, CandExp::Ea, slot, LAYOUT, 0, Mat::Down, &b.h, &mut b.dn) {
                falha("gemv down", e.to_string());
            }
        } else {
            lanca_async_ea(s, slot + 2 * gu, LAYOUT.hidden, LAYOUT.inter, &b.h, &mut b.dn);
        }
        let a: &Tensor<f32> = if a_in_zero { &b.zero } else { &b.acc_a };
        let r = if sincrono {
            moe_kernels::moe_acc((&mut b.acc_b).partition([n]), a, &b.dn, peso).generics(vec![n.to_string()]).sync_on(s)
        } else {
            moe_kernels::moe_acc((&mut b.acc_b).partition([n]), a, &b.dn, peso).generics(vec![n.to_string()]).async_on(s)
        };
        if let Err(e) = r {
            falha("acc", format!("{e:?}"));
        }
    }
    std::mem::swap(&mut b.acc_a, &mut b.acc_b);
}

/// `n_tok` tokens de 8 experts pelo laço; o expert `j` do token `t` usa a cópia `t * 8 + j` do anel. Ao fim, o acumulador do ÚLTIMO token está em `b.acc_a`.
fn cadeia_ref(s: &Arc<Stream>, anel: &AnelSlots, b: &mut Laco, n_tok: usize, sincrono: bool) {
    for t in 0..n_tok {
        for j in 0..N_EXPERTS {
            um_expert_ref(s, anel.addr(t * N_EXPERTS + j), PESOS[j], b, j == 0, sincrono);
        }
    }
}

/// As 8 fatias do token `t` do anel.
fn fatias_do_token(anel: &AnelSlots, t: usize) -> Vec<u64> {
    (0..N_EXPERTS).map(|j| anel.addr(t * N_EXPERTS + j)).collect()
}

/// `n_tok` tokens pelo caminho agrupado. `com_subida`: cada token sobe a sua tabela e lança as fases com `sync` (como o motor); senão `tabs[t]` já está no device e as fases são
/// encadeadas sem espera.
fn cadeia_grade(s: &Arc<Stream>, anel: &AnelSlots, b: &mut Agrupado, x: &Tensor<f32>, zero: &Tensor<f32>, tabs: &[Tensor<i64>], n_tok: usize, com_subida: bool) {
    for t in 0..n_tok {
        let sub;
        let tab = if com_subida {
            let v = experts_grade::tabela_enderecos(&fatias_do_token(anel, t), LAYOUT).unwrap_or_else(|e| sem_prova(&format!("tabela: {e}")));
            sub = sobe_i64(s, &v);
            &sub
        } else {
            &tabs[t]
        };
        let lanc = if com_subida { Lanc::Sync } else { Lanc::Async };
        // SAFETY: os 8 slots do token estão no anel (vivo até o `fecha_ms`/sync final); os tensores têm as formas do rascunho.
        let r = unsafe { experts_grade::lanca_experts(s, lanc, LAYOUT, tab, x, &mut b.gu8, &mut b.h8, &mut b.dn8, zero, &mut b.out, &PESOS) };
        if let Err(e) = r {
            sem_prova(&format!("cadeia grade: {e}"));
        }
    }
}

struct Saida {
    tsv: std::fs::File,
    resumo: std::fs::File,
}

impl Saida {
    fn abre(prefixo: &str) -> Saida {
        let novo = |sufixo: &str| std::fs::OpenOptions::new().write(true).create_new(true).open(format!("{prefixo}{sufixo}")).unwrap_or_else(|e| sem_prova(&format!("saída {prefixo}{sufixo}: {e}")));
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

#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1 (janela controlada)"]
fn gpu_g13_microbench() {
    let Some((dev, s)) = sessao() else { return };
    let gguf = std::env::var_os("GROOT_GGUF").map(PathBuf::from).filter(|p| p.is_file()).unwrap_or_else(|| sem_prova("GROOT_GGUF ausente ou inválida"));
    let prefixo = std::env::var("LASTRO_G13_MICRO_SAIDA").unwrap_or_else(|_| sem_prova("LASTRO_G13_MICRO_SAIDA ausente"));
    if std::env::var_os("LASTRO_GEMV_EXPERT").is_some() || std::env::var_os("LASTRO_EXPERTS_GRADE").is_some() {
        sem_prova("LASTRO_GEMV_EXPERT e LASTRO_EXPERTS_GRADE não podem estar definidas no microbench (ele chama os kernels direto)");
    }
    let mut out = Saida::abre(&prefixo);
    let c = ConjuntoGguf::abrir(&gguf).unwrap_or_else(|e| sem_prova(&format!("abrir o Groot: {e}")));
    let cu = dev.cu_device();
    use cuda_core::sys::*;
    let l2 = atributo(cu, CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE) as usize;
    let sms = atributo(cu, CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT);
    if l2 == 0 {
        sem_prova("consulta de L2 inválida");
    }
    out.resumo("_placa", "nome", dev.name().unwrap_or_else(|_| "desconhecido".into()));
    out.resumo("_placa", "sms", sms);
    out.resumo("_placa", "l2_bytes", l2);
    out.resumo("_placa", "reps", REPS);
    out.resumo("_placa", "descarte", DESCARTE);

    let slot_bytes = LAYOUT.bytes_expert().unwrap();
    let gu = LAYOUT.matriz(0, Mat::Up).unwrap().0;
    // cada tensor de experts é lido UMA vez; o slot do expert e é gate||up||down (a ordem do layout do cache)
    let mut por_mat: Vec<Vec<u8>> = Vec::new();
    for (tensor, linhas, colunas) in [("ffn_gate_exps.weight", 512u64, 2048u64), ("ffn_up_exps.weight", 512, 2048), ("ffn_down_exps.weight", 2048, 512)] {
        let nome = format!("blk.0.{tensor}");
        let t = c.tensor(&nome).unwrap_or_else(|| sem_prova(&format!("tensor ausente: {nome}")));
        if t.tipo.0 != 8 || t.dims != vec![colunas, linhas, 128] {
            sem_prova(&format!("{nome}: tipo {} dims {:?} fora do esperado", t.tipo.0, t.dims));
        }
        por_mat.push(c.ler_tensor_bytes(&nome).unwrap_or_else(|e| sem_prova(&format!("{nome}: {e}"))));
    }
    let por_linha = bytes_linha(2048).unwrap();
    assert_eq!(gu, 512 * por_linha);
    let mut orig = Vec::with_capacity(N_EXPERTS * slot_bytes);
    for e in 0..N_EXPERTS {
        for m in &por_mat {
            assert_eq!(m.len(), 128 * gu);
            orig.extend_from_slice(&m[e * gu..(e + 1) * gu]);
        }
    }
    assert_eq!(orig.len(), N_EXPERTS * slot_bytes);
    let orig_d = sobe_bytes(&s, &orig);
    let (copias, n_tok) = plano_cadeia(slot_bytes, l2);
    if copias * slot_bytes < FATOR_L2 * l2 {
        sem_prova(&format!("cadeia8: anel de {} bytes abaixo de {FATOR_L2} L2", copias * slot_bytes));
    }
    let anel = AnelSlots::novo(&s, orig_d.device_pointer().cu_deviceptr() as u64, slot_bytes, N_EXPERTS, copias);
    let zeros = |n: usize| api::zeros::<f32>(&[n]).sync_on(&s).unwrap();
    let x = sobe_f32(&s, &vec_lcg(LAYOUT.hidden, 4242, 3.0));
    let mut laco = Laco { x: sobe_f32(&s, &vec_lcg(LAYOUT.hidden, 4242, 3.0)), g: zeros(LAYOUT.inter), u: zeros(LAYOUT.inter), h: zeros(LAYOUT.inter), dn: zeros(LAYOUT.hidden), zero: zeros(LAYOUT.hidden), acc_a: zeros(LAYOUT.hidden), acc_b: zeros(LAYOUT.hidden) };
    let mut agr = Agrupado { gu8: zeros(2 * N_EXPERTS * LAYOUT.inter), h8: zeros(N_EXPERTS * LAYOUT.inter), dn8: zeros(N_EXPERTS * LAYOUT.hidden), out: zeros(LAYOUT.hidden) };
    let zero = zeros(LAYOUT.hidden);
    out.resumo("cadeia8", "slot_bytes", slot_bytes);
    out.resumo("cadeia8", "copias_anel", copias);
    out.resumo("cadeia8", "n_tokens", n_tok);
    out.resumo("cadeia8", "experts_por_token", N_EXPERTS);
    out.resumo("cadeia8", "lancamentos_por_token_ref", N_EXPERTS * 5);
    out.resumo("cadeia8", "lancamentos_por_token_grade", 4);

    // tabelas dos n_tok tokens já no device (modo grade_a)
    let tabs: Vec<Tensor<i64>> = (0..n_tok).map(|t| sobe_i64(&s, &experts_grade::tabela_enderecos(&fatias_do_token(&anel, t), LAYOUT).unwrap())).collect();

    // equivalência de UM token (token 0): `dn` de cada um dos 8 experts e o acumulador final, ref contra grade
    let mut dn_ref: Vec<f32> = Vec::new();
    for j in 0..N_EXPERTS {
        um_expert_ref(&s, anel.addr(j), PESOS[j], &mut laco, j == 0, true);
        dn_ref.extend(para_host(&s, &laco.dn));
    }
    let acc_ref = para_host(&s, &laco.acc_a);
    cadeia_grade(&s, &anel, &mut agr, &x, &zero, &tabs, 1, true);
    let (dn_gr, acc_gr) = (para_host(&s, &agr.dn8), para_host(&s, &agr.out));
    // o x do laço e o x do agrupado são o mesmo vetor (mesma semente)
    if acc_ref.iter().chain(&acc_gr).any(|v| !v.is_finite()) || dn_gr.iter().any(|v| !v.is_finite()) {
        reprova("cadeia8: valor não finito no ref ou no grade");
    }
    let (n_dn, rel_dn) = diferenca(&dn_gr, &dn_ref);
    let (n_acc, rel_acc) = diferenca(&acc_gr, &acc_ref);
    out.resumo("cadeia8", "grade_dn_posicoes_diferentes", n_dn);
    out.resumo("cadeia8", "grade_dn_dif_max_rel", format!("{rel_dn:.3e}"));
    out.resumo("cadeia8", "grade_acc_posicoes_diferentes", n_acc);
    out.resumo("cadeia8", "grade_acc_dif_max_rel", format!("{rel_acc:.3e}"));
    out.resumo("cadeia8", "grade_igual_ref_bit_a_bit", n_dn == 0 && n_acc == 0);
    if rel_dn > TOL_REL || rel_acc > TOL_REL {
        reprova(&format!("cadeia8: o grade difere do ref acima de {TOL_REL:e} (dn {rel_dn:e}, acc {rel_acc:e}): defeito do kernel agrupado"));
    }
    // referência de cada modo para as leituras repetidas (token 0 sozinho já foi gravado: o resultado do token não depende da volta do anel)
    let ref_ref: Vec<f32> = acc_ref.clone();
    let ref_gr: Vec<f32> = acc_gr.clone();

    let ev = Eventos::novo();
    for (modo, grupo) in [("ref_a", false), ("ref_b", false), ("grade_a", true), ("grade_b", true)] {
        let sincrono = modo.ends_with("_b");
        let mut us = Vec::new();
        for rep in 0..(DESCARTE + REPS) {
            let descartado = rep < DESCARTE;
            let tempo_ms = if !grupo {
                if sincrono {
                    let t = Instant::now();
                    cadeia_ref(&s, &anel, &mut laco, n_tok, true);
                    t.elapsed().as_secs_f64() * 1e3
                } else {
                    ev.grava_a(&s);
                    cadeia_ref(&s, &anel, &mut laco, n_tok, false);
                    ev.fecha_ms(&s)
                }
            } else if sincrono {
                let t = Instant::now();
                cadeia_grade(&s, &anel, &mut agr, &x, &zero, &tabs, n_tok, true);
                t.elapsed().as_secs_f64() * 1e3
            } else {
                ev.grava_a(&s);
                cadeia_grade(&s, &anel, &mut agr, &x, &zero, &tabs, n_tok, false);
                ev.fecha_ms(&s)
            };
            let us_tok = tempo_ms * 1e3 / n_tok as f64;
            writeln!(out.tsv, "cadeia8\t{modo}\t{rep}\t{}\t{n_tok}\t{tempo_ms:.4}\t{us_tok:.4}", descartado as u8).unwrap();
            if !descartado {
                us.push(us_tok);
            }
        }
        out.tsv.flush().unwrap();
        // o acumulador do último token da leitura repete bit a bit o resultado do PRÓPRIO modo (as cópias do anel são múltiplas de 8)
        let (got, esp) = if grupo { (para_host(&s, &agr.out), &ref_gr) } else { (para_host(&s, &laco.acc_a), &ref_ref) };
        if let Some(i) = primeira_diferenca(&got, esp) {
            reprova(&format!("cadeia8: leitura {modo} difere bit a bit do próprio resultado de referência (posição {i})"));
        }
        let med = mediana(&us);
        out.resumo("cadeia8", &format!("{modo}_reps_medidas"), us.len());
        out.resumo("cadeia8", &format!("{modo}_us_token_mediana"), format!("{med:.4}"));
        out.resumo("cadeia8", &format!("{modo}_us_token_min"), format!("{:.4}", us.iter().cloned().fold(f64::INFINITY, f64::min)));
        out.resumo("cadeia8", &format!("{modo}_us_token_max"), format!("{:.4}", us.iter().cloned().fold(0.0, f64::max)));
    }
    println!("ok cadeia8: {n_tok} tokens x {N_EXPERTS} experts, anel de {copias} slots");
    out.resumo("_geral", "cadeia_concluida", 1);
    println!("VEREDITO: PASSA (medida válida: harness, equivalência do grade contra o ref dentro de {TOL_REL:e} e repetições completas; sem regra de decisão de desempenho)");
}
