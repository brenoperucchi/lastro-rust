//! G4c: os cinco kernels do bloco MoE (`moe_gpu::moe_kernels`) compilam até o IR do Tile nas formas do Groot (alvo fixo `sm_120`); nenhum
//! contexto CUDA é aberto. Confere no texto do IR as operações esperadas e que NENHUM kernel usa divisão aproximada (`rounding<approx>`,
//! `flush_to_zero`: o `true_div` do cutile; achado P3 da revisão 222 do G4a).
use cutile::compile_api::KernelCompiler;
use cutile::cutile_compiler::compiler::utils::CompileOptions;
use cutile::cutile_compiler::hints::DebugInfoLevel;
use moe_rt::moe_gpu::moe_kernels::__module_ast_self;

fn compila(nome: &str, generics: &[&str], strides: &[(&str, &[i32])]) -> Result<String, String> {
    let g: Vec<String> = generics.iter().map(|s| s.to_string()).collect();
    KernelCompiler::new(__module_ast_self, "moe_kernels", nome)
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
fn moe_router_compila_nas_formas_do_groot_e_em_outras() {
    com_pilha(|| {
        // roteador (BM 8, BK 256, NK 8), porta do shared expert (BM 1) e formas menores
        for g in [["8", "256", "8"], ["1", "256", "8"], ["8", "256", "1"], ["4", "128", "2"]] {
            let bk: i32 = g[1].parse().unwrap();
            let ir = compila("moe_router", &g, &[("y", &[1]), ("w", &[bk * g[2].parse::<i32>().unwrap(), 1]), ("x", &[1])]).unwrap_or_else(|e| panic!("moe_router {g:?}: {e}"));
            assert!(ir.contains("reduce"), "o IR deveria ter a redução");
            confere(&format!("moe_router-{}-{}-{}", g[0], g[1], g[2]), &ir);
        }
    });
}

#[test]
fn kernels_elementwise_compilam() {
    com_pilha(|| {
        for n in ["2048", "512", "64"] {
            let ir = compila("moe_silu_mul", &[n], &[("out", &[1]), ("g", &[1]), ("u", &[1])]).unwrap_or_else(|e| panic!("moe_silu_mul N={n}: {e}"));
            assert!(ir.contains("exp"), "o IR deveria ter o exp do silu");
            confere(&format!("moe_silu_mul-{n}"), &ir);
            let ir = compila("moe_acc", &[n], &[("out", &[1]), ("a", &[1]), ("dn", &[1])]).unwrap_or_else(|e| panic!("moe_acc N={n}: {e}"));
            assert!(ir.contains("mulf"), "o IR deveria ter o produto pelo peso");
            confere(&format!("moe_acc-{n}"), &ir);
            let ir = compila("moe_porta", &[n], &[("out", &[1]), ("sh", &[1]), ("porta", &[1])]).unwrap_or_else(|e| panic!("moe_porta N={n}: {e}"));
            assert!(ir.contains("exp"), "o IR deveria ter o exp da sigmoide");
            confere(&format!("moe_porta-{n}"), &ir);
            let ir = compila("moe_soma", &[n], &[("out", &[1]), ("a", &[1]), ("b", &[1])]).unwrap_or_else(|e| panic!("moe_soma N={n}: {e}"));
            confere(&format!("moe_soma-{n}"), &ir);
        }
    });
}
