//! G4b: os cinco kernels da atenção (`atn_gpu::atn_kernels`) compilam até o IR do Tile nas formas do Groot (alvo fixo `sm_120`); nenhum
//! contexto CUDA é aberto. Cobre também formas menores e confere no texto do IR as operações esperadas e que NENHUM kernel usa divisão
//! aproximada (`rounding<approx>` / `flush_to_zero`, o `true_div` do cutile; achado P3 da revisão 222 do G4a).
use cutile::compile_api::KernelCompiler;
use cutile::cutile_compiler::compiler::utils::CompileOptions;
use cutile::cutile_compiler::hints::DebugInfoLevel;
use moe_rt::atn_gpu::atn_kernels::__module_ast_self;

fn compila(nome: &str, generics: &[&str], strides: &[(&str, &[i32])]) -> Result<String, String> {
    let g: Vec<String> = generics.iter().map(|s| s.to_string()).collect();
    KernelCompiler::new(__module_ast_self, "atn_kernels", nome)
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
fn atn_norma_compila() {
    com_pilha(|| {
        for hd in ["256", "128", "64"] {
            let ir = compila("atn_norma", &[hd], &[("out", &[hd.parse().unwrap(), 1]), ("x", &[512, 1]), ("w", &[1])]).unwrap_or_else(|e| panic!("atn_norma HD={hd}: {e}"));
            assert!(ir.contains("reduce"), "o IR deveria ter a redução");
            confere(&format!("atn_norma-hd{hd}"), &ir);
        }
    });
}

#[test]
fn atn_rope_compila() {
    com_pilha(|| {
        // Groot: HD 256, HALF 32, NCH 8; e formas menores (HD 64, HALF 16, NCH 4) e o mínimo de dois pedaços (HD 64, HALF 32, NCH 2)
        for g in [["256", "32", "8"], ["64", "16", "4"], ["64", "32", "2"]] {
            let hd: i32 = g[0].parse().unwrap();
            let ir = compila("atn_rope", &g, &[("out", &[hd, 1]), ("x", &[hd, 1]), ("cs", &[g[1].parse().unwrap(), 1])]).unwrap_or_else(|e| panic!("atn_rope {g:?}: {e}"));
            assert!(ir.contains("mulf"), "o IR deveria ter as multiplicações da rotação");
            confere(&format!("atn_rope-hd{}-half{}", g[0], g[1]), &ir);
        }
    });
}

#[test]
fn atn_porta_compila() {
    com_pilha(|| {
        for hd in ["256", "64"] {
            let h: i32 = hd.parse().unwrap();
            let ir = compila("atn_porta", &[hd], &[("out", &[h, 1]), ("att", &[h, 1]), ("qf", &[2 * h, 1])]).unwrap_or_else(|e| panic!("atn_porta HD={hd}: {e}"));
            assert!(ir.contains("exp"), "o IR deveria ter o exp da sigmoide");
            confere(&format!("atn_porta-hd{hd}"), &ir);
        }
    });
}

/// Os dois kernels de atenção com a forma do Groot (`D = 256`, `G = 16 / 2 = 8`, `BN = 64`) e com outras (`D = 64`, `G = 4`).
#[test]
fn atn_split_e_combine_compilam_com_cabeca_256_e_gqa_8() {
    com_pilha(|| {
        for (d, g) in [("256", "8"), ("64", "4"), ("128", "1")] {
            let dd: i32 = d.parse().unwrap();
            let ir = compila(
                "atn_split",
                &["64", d, g],
                &[("out", &[dd, 1]), ("q", &[dd, 1]), ("kc", &[2 * dd, 1]), ("vc", &[2 * dd, 1]), ("lens", &[1])],
            )
            .unwrap_or_else(|e| panic!("atn_split D={d} G={g}: {e}"));
            assert!(ir.contains("reduce"), "o IR deveria ter as reduções");
            confere(&format!("atn_split-d{d}-g{g}"), &ir);
            let ir = compila("atn_combine", &["64", d], &[("out", &[dd, 1]), ("part", &[dd, 1]), ("lens", &[1])]).unwrap_or_else(|e| panic!("atn_combine D={d}: {e}"));
            assert!(ir.contains("exp"), "o IR deveria ter o exp do softmax online");
            confere(&format!("atn_combine-d{d}"), &ir);
        }
    });
}
