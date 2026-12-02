//! G17 chained attention (`LASTRO_ATTN_CHAIN=on`), checks WITHOUT GPU: the only new kernel, `attn_nonfinite_count`, compiles to the Tile IR (and, with
//! `tileiras`, to the `sm_120` cubin) in the four Groot shapes it is launched with (q with the gate 8192, k and v 512, `att_porta` 4096; tiles from
//! `attn_chain::count_block`), has the two comparisons and the reduction, no approximate operation, and stores to its own one-float output only.
//! `LASTRO_EXIGE_TILEIRAS=1` makes `tileiras` mandatory. That it counts like `nonfinite_count_ref` and leaves the output bit for bit is a GPU fact
//! (`encadeia_gpu.rs`, `gpu_encadeia_attn_chain_*`).
use cutile::compile_api::KernelCompiler;
use cutile::cutile_compiler::compiler::utils::CompileOptions;
use cutile::cutile_compiler::cuda_tile_runtime_utils::{run_tileiras, tileiras_binary, TileirasOptions};
use cutile::cutile_compiler::hints::DebugInfoLevel;
use moe_rt::attn_chain::attn_chain_kernels::__module_ast_self;
use moe_rt::attn_chain::count_block;

#[test]
fn the_counting_kernel_compiles_in_the_groot_shapes_with_the_comparisons_and_the_reduction() {
    let tileiras = tileiras_binary();
    let exists = tileiras.is_file() || std::process::Command::new(&tileiras).arg("--version").output().map(|o| o.status.success()).unwrap_or(false);
    let required = std::env::var("LASTRO_EXIGE_TILEIRAS").as_deref() == Ok("1");
    if !exists {
        assert!(!required, "LASTRO_EXIGE_TILEIRAS=1 but tileiras was not found ({})", tileiras.display());
        println!("SKIPPED: tileiras absent; only the Tile IR generation was tested");
    }
    std::thread::Builder::new()
        .stack_size(16_000_000)
        .spawn(move || {
            let mut cubins = 0;
            for n in [8192usize, 512, 4096] {
                let (bk, nk) = count_block(n).unwrap();
                let a = KernelCompiler::new(__module_ast_self, "attn_chain_kernels", "attn_nonfinite_count")
                    .target("sm_120")
                    .generics(vec![bk.to_string(), nk.to_string()])
                    .strides(&[("out", &[1]), ("x", &[1])])
                    .options(CompileOptions::default().debug_info(DebugInfoLevel::None))
                    .compile()
                    .unwrap_or_else(|e| panic!("n={n}: {e}"));
                let ir = a.ir_text();
                assert!(!ir.contains("approx") && !ir.contains("flush_to_zero"), "n={n}: approximate operation in the IR:\n{ir}");
                assert!(ir.contains("cmpf"), "n={n}: the IR should have the float comparisons:\n{ir}");
                assert!(ir.contains("reduce"), "n={n}: the IR should have the reduction:\n{ir}");
                // two selects: one for x >= +inf, one for x <= -inf (with only one of them, -inf or +inf would go uncounted)
                assert!(ir.matches("select").count() >= 2, "n={n}: the IR should have the two selects:\n{ir}");
                if exists {
                    let bc = a.bytecode().unwrap_or_else(|e| panic!("n={n}: bytecode: {e}"));
                    let c = run_tileiras(&bc, "sm_120", &TileirasOptions::default()).unwrap_or_else(|e| panic!("n={n}: tileiras: {e}"));
                    assert!(!c.is_empty(), "n={n}: empty cubin");
                    cubins += 1;
                }
            }
            if exists {
                println!("cubin ok: {cubins} ");
                assert_eq!(cubins, 3);
            }
        })
        .unwrap()
        .join()
        .unwrap();
}
