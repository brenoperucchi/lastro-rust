//! G1g: teste isolado do kernel GPU do produto Q8_0 x F32 (`q8_gpu::gemv_q8`) e da atenção com cabeça de 256 (`gpu_model::attention`
//! com GQA 16/2). Plano: `docs/PLANO-fase-modelo-maior-que-a-placa-20261114.md`, linha G1g.
//!
//! # Gate de GPU
//! Os testes `gpu_*` são `#[ignore]` e, mesmo com `--ignored`, só tocam a GPU com `LASTRO_GPU_TESTES=1`; sem a variável (ou sem
//! device) imprimem `IGNORADO` e voltam sem abrir contexto CUDA. Um `cargo test` comum nunca usa a GPU. `LASTRO_EXIGE_MODELOS=1`
//! só afeta a parte dos modelos: com `GROOT_GGUF` ausente ou inexistente vira falha em vez de pular os tensores reais.
//! Os testes sem prefixo `gpu_` rodam em CPU sempre (compilação do kernel até o IR do Tile, oráculo e comparador).
//!
//! # Tolerâncias (FIXADAS ANTES de qualquer execução em GPU; não derivadas do resultado)
//! Produto Q8_0: com `NB = colunas / 32` e `u = 2^-24`, a profundidade de soma de qualquer parcela do kernel é `NB` (laço
//! sequencial por pista) + 5 (árvore de 32 pistas) + 2 (arredondamento do produto e margem da fusão em `fma`); `d * q` é exato.
//! Pela análise padrão de soma, `|y - exato| <= gamma(prof) * soma(|termos|)`, `gamma(n) = n u / (1 - n u)`. Isso vale para QUALQUER
//! ordem de árvore dentro dessas fronteiras (o cutile não fixa a ordem da árvore do `reduce_sum`), então é limite rigoroso, não
//! empírico. O observado no G1c (CPU, ~5e-8 da soma dos |termos|) é o valor esperado e é só impresso; o teste falha apenas se passar
//! do limite rigoroso. GPU x CPU: soma dos dois limites (o da CPU tem profundidade `NB/2 + 8`: dois acumuladores, 3 `fma` internos,
//! combinação final e `hsum`). Mais um piso absoluto de 1e-30 por coluna para o caso de flush de subnormais.
//! Casos exatos (sem tolerância): entrada toda zero dá 0; todos os pesos -128 com escala 1 e x = 1 dá `-128 * colunas` (inteiro
//! menor que 2^24, representável e somado sem erro em qualquer ordem).
//! Atenção (head_dim 256, 16 cabeças de Q, 2 de KV, G = 8): q, k, v em [-1, 1] (q também multiplicado por 16 para um softmax
//! agudo). A saída é combinação convexa das linhas de V, logo |o| <= 1. Erro esperado: score com erro ~1e-7 (256 termos, escala
//! 1/16), exp da GPU alguns u, rescala do softmax online; no total ~1e-6 no pior caso plausível. Tolerância absoluta: 1e-5 contra
//! f64 exato e 2e-5 contra a CPU em f32 (a réplica do núcleo de `qwen35::Camada::atencao`, que é privada).
use cuda_core::Device;
use cutile::half::f16;
use cutile::prelude::*;
use cutile::tensor::Reshape;
use moe_rt::gguf::ConjuntoGguf;
use moe_rt::gpu_model::{attention, ATTN_BN, ATTN_NS};
use moe_rt::pool::Pool;
use moe_rt::q8_gpu::{bytes_linha, gemv_q8, gemv_q8_expert, LayoutExpert, Mat};
use moe_rt::quant::{dequantiza_linha_q8_0, gemv_q8_0};
use std::path::PathBuf;
use std::sync::Arc;

const U: f64 = 1.0 / 16_777_216.0;
const ATOL_ATENCAO_F64: f64 = 1e-5;
const ATOL_ATENCAO_CPU: f64 = 2e-5;
const PISO_ABS_POR_COLUNA: f64 = 1e-30;

const LINHA_GROOT: &[u8] = include_bytes!("../../../qual-runs/G1C-ORACULO-Q8-20261114/fixture-linha-groot.bin");

static GPU: std::sync::Mutex<()> = std::sync::Mutex::new(());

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

// ---------------------------------------------------------------------------------------------------------------------
// Entradas

fn lcg(s: &mut u64) -> f32 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*s >> 40) as f32 / 16777216.0) * 2.0 - 1.0
}

fn vec_lcg(n: usize, seed: u64, amp: f32) -> Vec<f32> {
    let mut s = seed;
    (0..n).map(|_| lcg(&mut s) * amp).collect()
}

/// Matriz Q8_0 em bytes: `escala(linha, bloco)` dá os bits f16 e `q(linha, bloco, pista)` o `i8`.
fn matriz(rows: usize, cols: usize, mut escala: impl FnMut(usize, usize) -> u16, mut q: impl FnMut(usize, usize, usize) -> i8) -> Vec<u8> {
    let mut v = Vec::with_capacity(rows * bytes_linha(cols).unwrap());
    for r in 0..rows {
        for b in 0..cols / 32 {
            v.extend_from_slice(&escala(r, b).to_le_bytes());
            for l in 0..32 {
                v.push(q(r, b, l) as u8);
            }
        }
    }
    v
}

fn matriz_aleatoria(rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    let mut s = seed;
    let mut t = seed ^ 0x9e37_79b9;
    matriz(
        rows,
        cols,
        |_, _| f16::from_f32(lcg(&mut s).abs() * 0.05 + 1e-4).to_bits(),
        |_, _, _| {
            let v = (lcg(&mut t) * 128.0).floor();
            v.clamp(-128.0, 127.0) as i8
        },
    )
}

// ---------------------------------------------------------------------------------------------------------------------
// Oráculo e comparador (CPU)

/// Exato em f64 por linha e soma dos |termos|. `d * q` é exato em f32 e o produto por `x` é exato em f64.
fn exato_f64(w: &[u8], rows: usize, cols: usize, x: &[f32]) -> (Vec<f64>, Vec<f64>) {
    let por_linha = bytes_linha(cols).unwrap();
    let (mut ex, mut ab) = (Vec::new(), Vec::new());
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

struct Resultado {
    pior_f64: f64,
    pior_cpu: f64,
    cpu_f64: f64,
}

/// Compara `y_gpu` (ou o resultado que se queira avaliar) com o f64 exato e com `gemv_q8_0`; falha se passar de um limite.
fn compara(nome: &str, w: &[u8], rows: usize, cols: usize, x: &[f32], y: &[f32]) -> Resultado {
    assert_eq!(y.len(), rows, "{nome}: tamanho de y");
    let (ex, ab) = exato_f64(w, rows, cols, x);
    let mut ycpu = vec![0f32; rows];
    gemv_q8_0(&Pool::new(4), w, rows, cols, x, &mut ycpu).unwrap();
    let mut res = Resultado { pior_f64: 0.0, pior_cpu: 0.0, cpu_f64: 0.0 };
    for r in 0..rows {
        assert!(y[r].is_finite(), "{nome} linha {r}: y = {}", y[r]);
        let e_f64 = (y[r] as f64 - ex[r]).abs();
        let e_cpu = (y[r] as f64 - ycpu[r] as f64).abs();
        let e_cpu_f64 = (ycpu[r] as f64 - ex[r]).abs();
        assert!(e_f64 <= tol_gpu(cols, ab[r]), "{nome} linha {r}: |y - f64| = {e_f64:e} > {:e} (soma |termos| = {:e})", tol_gpu(cols, ab[r]), ab[r]);
        assert!(e_cpu_f64 <= tol_cpu(cols, ab[r]), "{nome} linha {r}: a CPU saiu do próprio limite: {e_cpu_f64:e} > {:e}", tol_cpu(cols, ab[r]));
        let lim = tol_gpu(cols, ab[r]) + tol_cpu(cols, ab[r]);
        assert!(e_cpu <= lim, "{nome} linha {r}: |y - cpu| = {e_cpu:e} > {lim:e}");
        let den = ab[r].max(1e-300);
        res.pior_f64 = res.pior_f64.max(e_f64 / den);
        res.pior_cpu = res.pior_cpu.max(e_cpu / den);
        res.cpu_f64 = res.cpu_f64.max(e_cpu_f64 / den);
    }
    println!(
        "ok {nome} {rows}x{cols}: erro máx / soma|termos|: GPU-f64 {:.2e}, GPU-CPU {:.2e}, CPU-f64 {:.2e} (limite GPU-f64 {:.2e})",
        res.pior_f64,
        res.pior_cpu,
        res.cpu_f64,
        gama(prof_gpu(cols))
    );
    res
}

// ---------------------------------------------------------------------------------------------------------------------
// Casos de entrada (valem para CPU e GPU)

struct Caso {
    nome: String,
    w: Vec<u8>,
    rows: usize,
    cols: usize,
    x: Vec<f32>,
    /// Resultado exatamente esperado, quando existe (sem tolerância).
    exato: Option<f32>,
}

fn casos_sinteticos() -> Vec<Caso> {
    let mut v = Vec::new();
    // As formas do Groot: 2048x2048, 512x2048, 2048x512, 8192x2048 (linhas x colunas).
    for (i, (rows, cols)) in [(2048, 2048), (512, 2048), (2048, 512), (8192, 2048)].into_iter().enumerate() {
        v.push(Caso { nome: format!("groot-{rows}x{cols}"), w: matriz_aleatoria(rows, cols, 11 + i as u64), rows, cols, x: vec_lcg(cols, 77 + i as u64, 3.0), exato: None });
    }
    // Formas pequenas e ímpares: BM = 1, 2, 4 e 8, coluna única de bloco, laço comprido (K = 8192, 256 blocos).
    for (i, (rows, cols)) in [(1, 32), (6, 64), (12, 96), (7, 4096), (16, 32), (64, 8192)].into_iter().enumerate() {
        v.push(Caso { nome: format!("forma-{rows}x{cols}"), w: matriz_aleatoria(rows, cols, 5 + i as u64), rows, cols, x: vec_lcg(cols, 9 + i as u64, 2.0), exato: None });
    }
    let (rows, cols) = (16, 2048);
    let xs = vec_lcg(cols, 3, 3.0);
    v.push(Caso { nome: "zeros".into(), w: matriz(rows, cols, |r, b| f16::from_f32(0.01 * (1 + r + b) as f32).to_bits(), |_, _, _| 0), rows, cols, x: xs.clone(), exato: Some(0.0) });
    v.push(Caso { nome: "x-zero".into(), w: matriz_aleatoria(rows, cols, 21), rows, cols, x: vec![0.0; cols], exato: Some(0.0) });
    v.push(Caso {
        nome: "pesos-menos-128".into(),
        w: matriz(rows, cols, |_, _| f16::from_f32(1.0).to_bits(), |_, _, _| -128),
        rows,
        cols,
        x: vec![1.0; cols],
        exato: Some(-128.0 * cols as f32),
    });
    // Escalas f16 extremas: máxima finita (65504 = 0x7bff), menor normal (0x0400), menor subnormal (0x0001) e as duas negativas.
    let extremas = [0x7bffu16, 0xfbff, 0x0400, 0x8400, 0x0001, 0x8001, 0x0000];
    v.push(Caso {
        nome: "escalas-f16-extremas".into(),
        w: matriz(rows, cols, |r, b| extremas[(r + b) % extremas.len()], |r, b, l| [-128i8, 127, -1, 1, 0, 64, -64][(r + b + l) % 7]),
        rows,
        cols,
        x: vec_lcg(cols, 31, 1.0),
        exato: None,
    });
    // Cancelamento: termos grandes de sinais alternados (a soma exata fica perto de zero e a soma dos |termos| não).
    v.push(Caso {
        nome: "cancelamento".into(),
        w: matriz(rows, cols, |_, _| f16::from_f32(1.0).to_bits(), |_, b, l| if (b * 32 + l) % 2 == 0 { 127 } else { -127 }),
        rows,
        cols,
        x: vec![1.0; cols],
        exato: Some(0.0),
    });
    v
}

/// Linhas da fixture real do Groot (`output.weight`, linha 0) com o `x` que a acompanha, uma linha por caso.
fn casos_fixture() -> Vec<Caso> {
    struct L<'a>(&'a [u8]);
    impl<'a> L<'a> {
        fn pega(&mut self, n: usize) -> &'a [u8] {
            let (a, b) = self.0.split_at(n);
            self.0 = b;
            a
        }
        fn u32(&mut self) -> u32 {
            u32::from_le_bytes(self.pega(4).try_into().unwrap())
        }
    }
    let mut l = L(LINHA_GROOT);
    assert_eq!(l.pega(8), b"G1CQ8002", "magia da fixture");
    let nc = l.u32() as usize;
    let tl = l.u32() as usize;
    l.pega(tl);
    let mut out = Vec::new();
    for _ in 0..nc {
        let tn = l.pega(1)[0] as usize;
        let nome = String::from_utf8(l.pega(tn).to_vec()).unwrap();
        let n = l.u32() as usize;
        let nb = n / 32 * 34;
        let w = l.pega(nb).to_vec();
        let x: Vec<f32> = l.pega(4 * n).chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        l.pega(4 * n + 2 * nb + 12 + 16);
        out.push(Caso { nome: format!("fixture-{nome}"), w, rows: 1, cols: n, x, exato: None });
    }
    assert!(l.0.is_empty(), "sobra na fixture");
    out
}

// ---------------------------------------------------------------------------------------------------------------------
// Testes de CPU (rodam sempre)

#[test]
fn oraculo_e_comparador_funcionam_na_cpu_e_pegam_um_erro_injetado() {
    let casos: Vec<Caso> = casos_sinteticos().into_iter().chain(casos_fixture()).collect();
    assert!(casos.iter().any(|c| c.nome.starts_with("fixture-")), "a fixture real tem de entrar");
    for c in &casos {
        let mut y = vec![0f32; c.rows];
        gemv_q8_0(&Pool::new(4), &c.w, c.rows, c.cols, &c.x, &mut y).unwrap();
        compara(&format!("cpu/{}", c.nome), &c.w, c.rows, c.cols, &c.x, &y);
        if let Some(e) = c.exato {
            assert!(y.iter().all(|&v| v == e), "{}: caso exato diferente de {e}: {:?}", c.nome, &y[..y.len().min(4)]);
        }
    }
    // O comparador tem de reprovar um erro de 1e-4 relativo à soma dos |termos| (uma ordem de grandeza e meia acima do limite).
    let c = &casos[0];
    let mut y = vec![0f32; c.rows];
    gemv_q8_0(&Pool::new(4), &c.w, c.rows, c.cols, &c.x, &mut y).unwrap();
    let (_, ab) = exato_f64(&c.w, c.rows, c.cols, &c.x);
    y[3] += (1e-4 * ab[3]) as f32;
    let r = std::panic::catch_unwind(|| compara("mutante", &c.w, c.rows, c.cols, &c.x, &y));
    assert!(r.is_err(), "o comparador deixou passar um erro de 1e-4 da soma dos |termos|");
}

#[test]
fn colunas_que_nao_sao_multiplo_de_32_sao_recusadas() {
    for c in [0usize, 1, 31, 33, 2047, 2049, 4097] {
        assert!(bytes_linha(c).is_err(), "{c} colunas deveriam ser recusadas");
    }
    assert_eq!(bytes_linha(2048).unwrap(), 2176);
}

fn compila(nome_modulo: &str, ast: fn() -> cutile::cutile_compiler::ast::Module, nome: &str, generics: &[&str], strides: &[(&str, &[i32])]) -> Result<String, String> {
    use cutile::compile_api::KernelCompiler;
    use cutile::cutile_compiler::compiler::utils::CompileOptions;
    use cutile::cutile_compiler::hints::DebugInfoLevel;
    let g: Vec<String> = generics.iter().map(|s| s.to_string()).collect();
    KernelCompiler::new(ast, nome_modulo, nome)
        .target("sm_120")
        .generics(g)
        .strides(strides)
        .options(CompileOptions::default().debug_info(DebugInfoLevel::None))
        .compile()
        .map(|a| a.ir_text())
        .map_err(|e| e.to_string())
}

fn com_pilha<F: FnOnce() + Send + 'static>(f: F) {
    std::thread::Builder::new().stack_size(8_000_000).spawn(f).unwrap().join().unwrap();
}

/// Só gera o IR do Tile (alvo fixo `sm_120`); nenhum contexto CUDA é aberto. Cobre as formas do Groot e as de BM 1, 2, 4 e 8.
#[test]
fn kernel_q8_compila_ate_o_ir_nas_formas_do_groot() {
    use moe_rt::q8_gpu::q8_kernels::__module_ast_self;
    com_pilha(|| {
        for (bm, k) in [("8", "2048"), ("8", "512"), ("4", "96"), ("2", "64"), ("1", "32"), ("8", "8192")] {
            let ir = compila("q8_kernels", __module_ast_self, "gemv_q8", &[bm, k], &[("y", &[1]), ("x", &[1])]).unwrap_or_else(|e| panic!("gemv_q8 BM={bm} K={k}: {e}"));
            assert!(ir.contains("load_ptr_tko"), "o IR deveria ter leituras por ponteiro:\n{ir}");
            assert!(ir.contains("reduce"), "o IR deveria ter a redução");
            if let Some(d) = std::env::var_os("LASTRO_DUMP_IR") {
                let _ = std::fs::write(std::path::Path::new(&d).join(format!("gemv_q8-bm{bm}-k{k}.ir")), &ir);
            }
        }
    });
}

/// Os dois kernels de atenção do crate com a forma do Groot: `D = 256`, `G = 16 / 2 = 8`, `BN = 64`.
#[test]
fn kernels_de_atencao_compilam_ate_o_ir_com_cabeca_256_e_gqa_8() {
    use moe_rt::gpu::kernels::__module_ast_self;
    com_pilha(|| {
        let bn = ATTN_BN.to_string();
        compila(
            "kernels",
            __module_ast_self,
            "attn_split",
            &[bn.as_str(), "256", "8"],
            &[("out", &[256, 1]), ("q", &[256, 1]), ("kc", &[512, 1]), ("vc", &[512, 1]), ("lens", &[1])],
        )
        .expect("attn_split D=256 G=8 deve compilar");
        compila("kernels", __module_ast_self, "attn_combine", &[bn.as_str(), "256"], &[("out", &[256, 1]), ("part", &[256, 1]), ("lens", &[1])]).expect("attn_combine D=256 deve compilar");
    });
}

#[test]
fn gate_sem_variavel_nao_toca_a_gpu() {
    // Rodando este teste sem LASTRO_GPU_TESTES a sessão tem de dizer que não há GPU a usar, sem abrir contexto.
    if std::env::var("LASTRO_GPU_TESTES").as_deref() == Ok("1") {
        return;
    }
    assert!(sessao().is_none());
}

// ---------------------------------------------------------------------------------------------------------------------
// Testes de GPU (ignorados por padrão; só com LASTRO_GPU_TESTES=1)

fn sessao() -> Option<Arc<cuda_core::Stream>> {
    if std::env::var("LASTRO_GPU_TESTES").as_deref() != Ok("1") {
        eprintln!("IGNORADO: LASTRO_GPU_TESTES=1 não definida (o teste de GPU não tocou o device)");
        return None;
    }
    match Device::new(0) {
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

fn sobe_f32(s: &Arc<cuda_core::Stream>, v: &[f32]) -> Tensor<f32> {
    api::copy_host_vec_to_device(&Arc::new(v.to_vec())).sync_on(s).unwrap()
}

fn sobe_bytes(s: &Arc<cuda_core::Stream>, v: &[u8]) -> Tensor<u8> {
    api::copy_host_vec_to_device(&Arc::new(v.to_vec())).sync_on(s).unwrap()
}

fn endereco(t: &Tensor<u8>) -> u64 {
    t.device_pointer().cu_deviceptr() as u64
}

/// `y = W·x` na GPU para uma matriz em bytes.
fn roda_gpu(s: &Arc<cuda_core::Stream>, w: &[u8], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    let wd = sobe_bytes(s, w);
    let xd = sobe_f32(s, x);
    let mut yd = api::zeros::<f32>(&[rows]).sync_on(s).unwrap();
    // SAFETY: `wd` tem `rows * bytes_linha(cols)` bytes, vive até o fim da função e `sync_on` espera a stream.
    unsafe { gemv_q8(s, endereco(&wd), rows, cols, &xd, &mut yd).expect("gemv_q8") };
    yd.to_host_vec().sync_on(s).unwrap()
}

#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1 (janela controlada)"]
fn gpu_gemv_q8_sintetico_e_fixture_real() {
    let Some(s) = sessao() else { return };
    let _trava = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let mut n = 0;
    for c in casos_sinteticos().into_iter().chain(casos_fixture()) {
        let y = roda_gpu(&s, &c.w, c.rows, c.cols, &c.x);
        compara(&format!("gpu/{}", c.nome), &c.w, c.rows, c.cols, &c.x, &y);
        if let Some(e) = c.exato {
            assert!(y.iter().all(|&v| v == e), "gpu/{}: caso exato diferente de {e}: {:?}", c.nome, &y[..y.len().min(4)]);
        }
        n += 1;
    }
    println!("OK GPU: {n} casos de gemv_q8 passaram");
}

#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1 (janela controlada)"]
fn gpu_gemv_q8_recusa_forma_invalida_antes_de_lancar() {
    let Some(s) = sessao() else { return };
    let _trava = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let w = sobe_bytes(&s, &vec![0u8; 34 * 4]);
    for cols in [1usize, 31, 33, 40] {
        let x = sobe_f32(&s, &vec![1.0; cols]);
        let mut y = api::zeros::<f32>(&[1]).sync_on(&s).unwrap();
        // SAFETY: o contrato de forma é conferido (e recusado) antes de qualquer leitura de `w`.
        let r = unsafe { gemv_q8(&s, endereco(&w), 1, cols, &x, &mut y) };
        assert!(r.is_err(), "{cols} colunas deveriam ser recusadas");
    }
    // x e y com forma errada também são recusados.
    let x = sobe_f32(&s, &[1.0; 64]);
    let mut y = api::zeros::<f32>(&[1]).sync_on(&s).unwrap();
    // SAFETY: idem; a recusa vem antes do lançamento.
    assert!(unsafe { gemv_q8(&s, endereco(&w), 1, 32, &x, &mut y) }.is_err(), "x com tamanho diferente de colunas");
    let x = sobe_f32(&s, &[1.0; 32]);
    let mut y2 = api::zeros::<f32>(&[3]).sync_on(&s).unwrap();
    // SAFETY: idem.
    assert!(unsafe { gemv_q8(&s, endereco(&w), 1, 32, &x, &mut y2) }.is_err(), "y com tamanho diferente de linhas");
    println!("OK GPU: formas inválidas recusadas");
}

/// Experts: gate, up e down de dois experts numa fatia contígua (o expert 1 fica depois do 0), sintéticos nas formas do Groot.
#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1 (janela controlada)"]
fn gpu_gemv_q8_expert_em_fatia_contigua() {
    let Some(s) = sessao() else { return };
    let _trava = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let lay = LayoutExpert { hidden: 2048, inter: 512 };
    let por_expert = lay.bytes_expert().unwrap();
    let mut fatia = Vec::new();
    for e in 0..2u64 {
        for (i, m) in [Mat::Gate, Mat::Up, Mat::Down].into_iter().enumerate() {
            let (_, rows, cols) = lay.matriz(0, m).unwrap();
            fatia.extend(matriz_aleatoria(rows, cols, 100 + e * 10 + i as u64));
        }
    }
    assert_eq!(fatia.len(), 2 * por_expert);
    let fd = sobe_bytes(&s, &fatia);
    for e in 0..2usize {
        for m in [Mat::Gate, Mat::Up, Mat::Down] {
            let (off, rows, cols) = lay.matriz(e, m).unwrap();
            let x = vec_lcg(cols, 500 + e as u64, 2.0);
            let xd = sobe_f32(&s, &x);
            let mut yd = api::zeros::<f32>(&[rows]).sync_on(&s).unwrap();
            // SAFETY: a fatia tem 2 experts e `e < 2`; `fd` vive até o fim e `sync_on` espera.
            unsafe { gemv_q8_expert(&s, endereco(&fd), lay, e, m, &xd, &mut yd).expect("gemv_q8_expert") };
            let y = yd.to_host_vec().sync_on(&s).unwrap();
            let w = &fatia[off..off + rows * bytes_linha(cols).unwrap()];
            compara(&format!("gpu/expert{e}/{m:?}"), w, rows, cols, &x, &y);
        }
    }
    println!("OK GPU: experts (3 matrizes x 2 experts) passaram");
}

fn groot() -> Option<ConjuntoGguf> {
    let exige = std::env::var("LASTRO_EXIGE_MODELOS").as_deref() == Ok("1");
    let p = std::env::var_os("GROOT_GGUF").map(PathBuf::from).filter(|p| p.exists());
    assert!(p.is_some() || !exige, "LASTRO_EXIGE_MODELOS=1 e GROOT_GGUF ausente ou inexistente");
    match p {
        Some(p) => Some(ConjuntoGguf::abrir(&p).expect("abrir o Groot")),
        None => {
            eprintln!("IGNORADO (só a parte dos modelos): GROOT_GGUF ausente ou inexistente");
            None
        }
    }
}

/// Tensores Q8_0 reais do Groot lidos via `gguf.rs`: matrizes 2D (até 8192 linhas) e os experts 3D (gate/up/down do expert 5 como
/// fatia contígua, pelo caminho de `gemv_q8_expert`).
#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1 (janela controlada)"]
fn gpu_gemv_q8_em_tensores_reais_do_groot() {
    let Some(s) = sessao() else { return };
    let _trava = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let Some(c) = groot() else { return };
    let mut conferidos = Vec::new();
    for nome in ["blk.0.ffn_down_shexp.weight", "blk.0.ffn_gate_shexp.weight", "blk.3.attn_q.weight", "blk.3.attn_k.weight", "blk.3.attn_v.weight", "blk.3.attn_output.weight"] {
        let Some(t) = c.tensor(nome) else {
            eprintln!("tensor ausente: {nome}");
            continue;
        };
        if t.tipo.0 != 8 || t.dims.len() != 2 {
            eprintln!("{nome}: não é Q8_0 2D (tipo {}, dims {:?}), pulado", t.tipo.0, t.dims);
            continue;
        }
        let (cols, rows) = (t.dims[0] as usize, (t.dims[1] as usize).min(8192));
        let todos = c.ler_tensor_bytes(nome).expect("ler tensor");
        let w = &todos[..rows * bytes_linha(cols).unwrap()];
        let x = vec_lcg(cols, 4242, 3.0);
        let y = roda_gpu(&s, w, rows, cols, &x);
        compara(&format!("gpu/real/{nome}"), w, rows, cols, &x, &y);
        conferidos.push(nome);
    }
    assert!(!conferidos.is_empty(), "nenhum tensor 2D Q8_0 do Groot foi conferido");
    // Experts: gate/up/down do expert 5 da camada 0, na ordem gate, up, down, numa fatia só.
    let (g, u, d) = ("blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight");
    if let (Some(tg), Some(_), Some(td)) = (c.tensor(g), c.tensor(u), c.tensor(d)) {
        assert!(tg.tipo.0 == 8 && td.tipo.0 == 8 && tg.dims.len() == 3, "experts não são Q8_0 3D");
        let lay = LayoutExpert { hidden: tg.dims[0] as usize, inter: tg.dims[1] as usize };
        assert_eq!((td.dims[0] as usize, td.dims[1] as usize), (lay.inter, lay.hidden), "down com forma inesperada");
        let e = 5usize;
        let mut fatia = Vec::new();
        for (nome, m) in [(g, Mat::Gate), (u, Mat::Up), (d, Mat::Down)] {
            let (_, rows, cols) = lay.matriz(0, m).unwrap();
            let bytes = rows * bytes_linha(cols).unwrap();
            let todos = c.ler_tensor_bytes(nome).expect("ler experts");
            fatia.extend_from_slice(&todos[e * bytes..(e + 1) * bytes]);
        }
        let fd = sobe_bytes(&s, &fatia);
        for m in [Mat::Gate, Mat::Up, Mat::Down] {
            let (off, rows, cols) = lay.matriz(0, m).unwrap();
            let x = vec_lcg(cols, 99, 3.0);
            let xd = sobe_f32(&s, &x);
            let mut yd = api::zeros::<f32>(&[rows]).sync_on(&s).unwrap();
            // SAFETY: a fatia tem 1 expert (índice 0 do layout) e `fd` vive até o fim.
            unsafe { gemv_q8_expert(&s, endereco(&fd), lay, 0, m, &xd, &mut yd).expect("gemv_q8_expert") };
            let y = yd.to_host_vec().sync_on(&s).unwrap();
            compara(&format!("gpu/real/expert5/{m:?}"), &fatia[off..off + rows * bytes_linha(cols).unwrap()], rows, cols, &x, &y);
        }
        conferidos.push("experts gate/up/down (expert 5)");
    } else {
        eprintln!("tensores de experts ausentes, parte dos experts reais pulada");
    }
    println!("OK GPU: tensores reais conferidos: {conferidos:?}");
}

// ---------------------------------------------------------------------------------------------------------------------
// Atenção com cabeça de 256 e GQA 16/2

const HEADS: usize = 16;
const KV: usize = 2;
const HD: usize = 256;
const MAX_LEN: usize = 192;

/// Referência em f64 exato: `softmax(q·k / sqrt(hd)) · v` por cabeça, a cabeça de KV de `h` é `h / (HEADS / KV)`.
fn atencao_f64(q: &[f32], kc: &[f32], vc: &[f32], len: usize) -> Vec<f64> {
    let (rep, kv_dim) = (HEADS / KV, KV * HD);
    let escala = 1.0 / (HD as f64).sqrt();
    let mut out = vec![0f64; HEADS * HD];
    for h in 0..HEADS {
        let hk = h / rep;
        let sc: Vec<f64> = (0..len).map(|t| (0..HD).map(|i| q[h * HD + i] as f64 * kc[t * kv_dim + hk * HD + i] as f64).sum::<f64>() * escala).collect();
        let mx = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let e: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
        let z: f64 = e.iter().sum();
        for t in 0..len {
            for i in 0..HD {
                out[h * HD + i] += e[t] / z * vc[t * kv_dim + hk * HD + i] as f64;
            }
        }
    }
    out
}

/// Réplica do núcleo de `qwen35::Camada::atencao` (linhas do laço `for h in 0..n_head`, caminho F32, sem emulação do ggml): score =
/// produto interno em f32 (8 pistas) x `1/sqrt(hd)`, softmax com soma em f64, acumulação f32 em ordem de `t`.
fn atencao_cpu_f32(q: &[f32], kc: &[f32], vc: &[f32], len: usize) -> Vec<f32> {
    fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
        let mut acc = [0f32; 8];
        for (x, y) in a.chunks_exact(8).zip(b.chunks_exact(8)) {
            for l in 0..8 {
                acc[l] += x[l] * y[l];
            }
        }
        (acc[0] + acc[4]) + (acc[2] + acc[6]) + ((acc[1] + acc[5]) + (acc[3] + acc[7]))
    }
    let (rep, kv_dim) = (HEADS / KV, KV * HD);
    let escala = 1.0 / (HD as f32).sqrt();
    let mut att = vec![0f32; HEADS * HD];
    for h in 0..HEADS {
        let hk = h / rep;
        let qh = &q[h * HD..(h + 1) * HD];
        let mut sc: Vec<f32> = (0..len).map(|t| dot_f32(qh, &kc[t * kv_dim + hk * HD..t * kv_dim + (hk + 1) * HD]) * escala).collect();
        let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut soma = 0f64;
        for v in sc.iter_mut() {
            *v = (*v - mx).exp();
            soma += *v as f64;
        }
        let inv = (1.0 / soma) as f32;
        for v in sc.iter_mut() {
            *v *= inv;
        }
        let o = &mut att[h * HD..(h + 1) * HD];
        for t in 0..len {
            let vt = &vc[t * kv_dim + hk * HD..t * kv_dim + (hk + 1) * HD];
            for i in 0..HD {
                o[i] += sc[t] * vt[i];
            }
        }
    }
    att
}

/// A referência da atenção em CPU: f64 contra f32 (a réplica do qwen35) tem de bater dentro da própria tolerância (sem GPU).
#[test]
fn atencao_referencias_de_cpu_concordam_em_f64_e_f32() {
    let kv_dim = KV * HD;
    let (k, v) = (vec_lcg(MAX_LEN * kv_dim, 2, 1.0), vec_lcg(MAX_LEN * kv_dim, 3, 1.0));
    for amp in [1.0f32, 16.0] {
        let q = vec_lcg(HEADS * HD, 1, amp);
        for len in [1usize, 65, 130, MAX_LEN] {
            let (a, b) = (atencao_f64(&q, &k, &v, len), atencao_cpu_f32(&q, &k, &v, len));
            let pior = a.iter().zip(&b).map(|(x, y)| (x - *y as f64).abs()).fold(0f64, f64::max);
            assert!(pior <= ATOL_ATENCAO_F64, "amp {amp} len {len}: f64 x f32 da CPU = {pior:e}");
        }
    }
}

#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1 (janela controlada)"]
fn gpu_atencao_cabeca_256_gqa_16_2_contra_a_cpu() {
    let Some(s) = sessao() else { return };
    let _trava = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let kv_dim = KV * HD;
    assert_eq!(MAX_LEN % ATTN_BN, 0);
    let (k, v) = (vec_lcg(MAX_LEN * kv_dim, 2, 1.0), vec_lcg(MAX_LEN * kv_dim, 3, 1.0));
    let kd = sobe_f32(&s, &k).reshape(&[MAX_LEN, kv_dim]).unwrap();
    let vd = sobe_f32(&s, &v).reshape(&[MAX_LEN, kv_dim]).unwrap();
    let escala = 1.0 / (HD as f32).sqrt();
    let mut n = 0;
    for amp in [1.0f32, 16.0] {
        let q = vec_lcg(HEADS * HD, 1, amp);
        let qd = sobe_f32(&s, &q).reshape(&[HEADS, HD]).unwrap();
        // len: 1 posição, uma fatia de BN menos 1, exata, mais 1, meio, e o cache cheio.
        for len in [1usize, 63, 64, 65, 130, MAX_LEN] {
            let lens = api::copy_host_vec_to_device(&Arc::new(vec![len as i32])).sync_on(&s).unwrap();
            let mut out = api::zeros::<f32>(&[HEADS * HD]).sync_on(&s).unwrap().reshape(&[HEADS, HD]).unwrap();
            let mut part = api::zeros::<f32>(&[HEADS * ATTN_NS * 2 * HD]).sync_on(&s).unwrap().reshape(&[HEADS * ATTN_NS * 2, HD]).unwrap();
            // SAFETY: formas e `lens` (1..=MAX_LEN) conferidos acima; `sync_on` da leitura espera a stream.
            unsafe { attention(&s, &mut out, &mut part, &qd, &kd, &vd, &lens, escala, (HEADS, KV, HD, ATTN_NS)).expect("attention") };
            let o = out.reshape(&[HEADS * HD]).unwrap().to_host_vec().sync_on(&s).unwrap();
            let (ex, cpu) = (atencao_f64(&q, &k, &v, len), atencao_cpu_f32(&q, &k, &v, len));
            let (mut e64, mut ecpu) = (0f64, 0f64);
            for i in 0..o.len() {
                assert!(o[i].is_finite(), "amp {amp} len {len} i {i}: saída {}", o[i]);
                e64 = e64.max((o[i] as f64 - ex[i]).abs());
                ecpu = ecpu.max((o[i] - cpu[i]).abs() as f64);
            }
            println!("ok atenção amp {amp} len {len}: erro máx |GPU-f64| {e64:.2e} (tol {ATOL_ATENCAO_F64:e}), |GPU-CPU f32| {ecpu:.2e} (tol {ATOL_ATENCAO_CPU:e})");
            assert!(e64 <= ATOL_ATENCAO_F64, "amp {amp} len {len}: GPU x f64 = {e64:e}");
            assert!(ecpu <= ATOL_ATENCAO_CPU, "amp {amp} len {len}: GPU x CPU f32 = {ecpu:e}");
            n += 1;
        }
    }
    println!("OK GPU: {n} casos de atenção (head_dim 256, GQA 16/2) passaram");
}
