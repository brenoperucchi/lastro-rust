//! G4d1: os dois kernels novos da camada (`camada_gpu::cam_kernels`) compilam até o IR do Tile nas formas do Groot (alvo fixo `sm_120`); nenhum
//! contexto CUDA é aberto. Confere no texto do IR a redução esperada e que NENHUM kernel usa divisão aproximada (`approx`, `flush_to_zero`: o
//! `true_div` do cutile; achado P3 da revisão 222 do G4a) nem raiz aproximada.
use cutile::compile_api::KernelCompiler;
use cutile::cutile_compiler::compiler::utils::CompileOptions;
use cutile::cutile_compiler::hints::DebugInfoLevel;
use moe_rt::camada_gpu::cam_kernels::__module_ast_self;

fn compila(nome: &str, generics: &[&str], strides: &[(&str, &[i32])]) -> Result<String, String> {
    let g: Vec<String> = generics.iter().map(|s| s.to_string()).collect();
    KernelCompiler::new(__module_ast_self, "cam_kernels", nome)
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
    if let Some(d) = std::env::var_os("LASTRO_DUMP_IR") {
        let _ = std::fs::write(std::path::Path::new(&d).join(format!("{nome}.ir")), ir);
    }
}

#[test]
fn cam_rms_compila_nas_formas_do_groot_e_em_outras() {
    com_pilha(|| {
        for n in ["2048", "1024", "256"] {
            let ir = compila("cam_rms", &[n], &[("out", &[1]), ("x", &[1]), ("w", &[1])]).unwrap_or_else(|e| panic!("cam_rms N={n}: {e}"));
            assert!(ir.contains("reduce"), "o IR deveria ter a redução da soma dos quadrados");
            assert!(ir.contains("sqrt"), "o IR deveria ter a raiz");
            confere(&format!("cam_rms-{n}"), &ir);
        }
    });
}

#[test]
fn cam_matvec_compila_nas_formas_de_alpha_e_beta() {
    com_pilha(|| {
        // alpha e beta do Groot: 32 linhas (BM 8), 2048 colunas em 8 fatias de 256; e formas menores
        for g in [["8", "256", "8"], ["8", "256", "1"], ["4", "128", "2"]] {
            let bk: i32 = g[1].parse().unwrap();
            let ir = compila("cam_matvec", &g, &[("y", &[1]), ("w", &[bk * g[2].parse::<i32>().unwrap(), 1]), ("x", &[1])]).unwrap_or_else(|e| panic!("cam_matvec {g:?}: {e}"));
            assert!(ir.contains("reduce"), "o IR deveria ter a redução");
            confere(&format!("cam_matvec-{}-{}-{}", g[0], g[1], g[2]), &ir);
        }
    });
}
