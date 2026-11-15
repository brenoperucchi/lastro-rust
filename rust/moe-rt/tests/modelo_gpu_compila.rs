//! G4d2: os dois kernels que o modelo usa depois das camadas, nas formas do Groot, compilam até o IR do Tile (alvo fixo `sm_120`); nenhum contexto CUDA é
//! aberto. `output_norm` usa `camada_gpu::cam_kernels::cam_rms` com N = 2048 e o `lm_head` usa `q8_gpu::q8_kernels::gemv_q8` com 248.320 linhas (BM 8) e 2.048
//! colunas. Nenhum kernel é novo nesta etapa (os dois já eram conferidos nas suítes de G4d1 e G1g); aqui se confere que as formas do modelo compilam e que o
//! IR não tem divisão ou raiz aproximada (`approx`, `flush_to_zero`).
use cutile::compile_api::KernelCompiler;
use cutile::cutile_compiler::compiler::utils::CompileOptions;
use cutile::cutile_compiler::hints::DebugInfoLevel;
use moe_rt::q8_gpu::bm_para;

fn compila(modulo: &str, ast: fn() -> cutile::cutile_compiler::ast::Module, nome: &str, generics: &[&str], strides: &[(&str, &[i32])]) -> Result<String, String> {
    let g: Vec<String> = generics.iter().map(|s| s.to_string()).collect();
    KernelCompiler::new(ast, modulo, nome)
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

fn confere(nome: &str, ir: &str) {
    assert!(!ir.contains("approx"), "{nome}: o IR tem operação aproximada:\n{ir}");
    assert!(!ir.contains("flush_to_zero"), "{nome}: o IR tem flush_to_zero:\n{ir}");
}

#[test]
fn output_norm_usa_cam_rms_com_n_2048() {
    com_pilha(|| {
        let ir = compila("cam_kernels", moe_rt::camada_gpu::cam_kernels::__module_ast_self, "cam_rms", &["2048"], &[("out", &[1]), ("x", &[1]), ("w", &[1])]).unwrap_or_else(|e| panic!("cam_rms N=2048: {e}"));
        assert!(ir.contains("reduce") && ir.contains("sqrt"));
        confere("cam_rms-2048", &ir);
    });
}

#[test]
fn lm_head_usa_gemv_q8_com_248320_linhas_e_2048_colunas() {
    // o lançamento escolhe BM 8 para as 248.320 linhas (divisível por 8) e o kernel compila com K = 2048
    assert_eq!(248_320 % 8, 0);
    assert_eq!(bm_para(248_320), 8);
    com_pilha(|| {
        let ir = compila("q8_kernels", moe_rt::q8_gpu::q8_kernels::__module_ast_self, "gemv_q8", &["8", "2048"], &[("y", &[1]), ("x", &[1])]).unwrap_or_else(|e| panic!("gemv_q8 BM=8 K=2048: {e}"));
        assert!(ir.contains("reduce"), "o IR deveria ter a redução das 32 pistas");
        confere("gemv_q8-8-2048", &ir);
    });
}
