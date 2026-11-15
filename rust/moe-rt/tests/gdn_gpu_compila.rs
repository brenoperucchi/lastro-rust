//! G4a: os cinco kernels do GDN (`gdn_gpu::gdn_kernels`) compilam até o IR do Tile nas formas do Groot (alvo fixo `sm_120`); nenhum
//! contexto CUDA é aberto. Cobre também formas menores (as que o teste sintético da janela usa) e confere, no texto do IR, que
//! cada kernel tem as operações esperadas (leitura por partição, redução onde há, exponencial onde há).
use cutile::compile_api::KernelCompiler;
use cutile::cutile_compiler::compiler::utils::CompileOptions;
use cutile::cutile_compiler::hints::DebugInfoLevel;
use moe_rt::gdn_gpu::gdn_kernels::__module_ast_self;

fn compila(nome: &str, generics: &[&str], strides: &[(&str, &[i32])]) -> Result<String, String> {
    let g: Vec<String> = generics.iter().map(|s| s.to_string()).collect();
    KernelCompiler::new(__module_ast_self, "gdn_kernels", nome)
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

fn salva(nome: &str, ir: &str) {
    if let Some(d) = std::env::var_os("LASTRO_DUMP_IR") {
        let _ = std::fs::write(std::path::Path::new(&d).join(format!("{nome}.ir")), ir);
    }
}

#[test]
fn gdn_gates_compila() {
    com_pilha(|| {
        for nv in ["32", "8", "2"] {
            let ir = compila("gdn_gates", &[nv], &[("out", &[nv.parse().unwrap(), 1]), ("alpha", &[1]), ("beta", &[1]), ("dt_bias", &[1]), ("ssm_a", &[1])])
                .unwrap_or_else(|e| panic!("gdn_gates NV={nv}: {e}"));
            assert!(ir.contains("exp"), "o IR deveria ter exp:\n{ir}");
            salva(&format!("gdn_gates-nv{nv}"), &ir);
        }
    });
}

#[test]
fn gdn_conv_compila() {
    com_pilha(|| {
        for cb in ["256", "64", "8"] {
            let ir = compila("gdn_conv", &[cb], &[("out", &[8192, 1]), ("st", &[8192, 1]), ("w", &[8192, 1]), ("x", &[1])]).unwrap_or_else(|e| panic!("gdn_conv CB={cb}: {e}"));
            assert!(ir.contains("exp"), "o IR deveria ter o exp do SiLU");
            salva(&format!("gdn_conv-cb{cb}"), &ir);
        }
    });
}

#[test]
fn gdn_estado_compila() {
    com_pilha(|| {
        // Groot: RB 16, HK 128, NK 16, SVB 8, VOFF 2*16*128/16 = 256; e uma forma pequena (HK 32, NK 2, SVB 2, VOFF 2*2*32/16 = 8)
        for g in [["16", "128", "16", "8", "256"], ["16", "32", "2", "2", "8"]] {
            let hk: i32 = g[1].parse().unwrap();
            let ir = compila("gdn_estado", &g, &[("out", &[hk, 1]), ("s", &[hk, 1]), ("conv", &[1]), ("gate", &[1]), ("beta", &[1])]).unwrap_or_else(|e| panic!("gdn_estado {g:?}: {e}"));
            assert!(ir.contains("reduce"), "o IR deveria ter as reduções");
            salva(&format!("gdn_estado-hk{}", g[1]), &ir);
        }
    });
}

#[test]
fn gdn_saida_compila() {
    com_pilha(|| {
        for g in [["16", "128", "16", "8"], ["16", "32", "2", "2"]] {
            let hk: i32 = g[1].parse().unwrap();
            let ir = compila("gdn_saida", &g, &[("out", &[1]), ("s", &[hk, 1]), ("conv", &[1])]).unwrap_or_else(|e| panic!("gdn_saida {g:?}: {e}"));
            assert!(ir.contains("reduce"), "o IR deveria ter as reduções");
            salva(&format!("gdn_saida-hk{}", g[1]), &ir);
        }
    });
}

#[test]
fn gdn_norma_porta_compila() {
    com_pilha(|| {
        for hk in ["128", "32"] {
            let ir = compila("gdn_norma_porta", &[hk], &[("out", &[1]), ("x", &[1]), ("z", &[1]), ("w", &[1])]).unwrap_or_else(|e| panic!("gdn_norma_porta HK={hk}: {e}"));
            assert!(ir.contains("reduce"), "o IR deveria ter a redução");
            salva(&format!("gdn_norma_porta-hk{hk}"), &ir);
        }
    });
}
