//! G16 S3 fusion (F2, `LASTRO_S3_FUSE=on`), checks WITHOUT GPU: the fused tail kernel (`moe_tail_fused`) compiles to the Tile IR and (with `tileiras`) to the `sm_120` cubin in the real shape
//! (`N` = 2048), and its IR holds, in order, the operations of the three separate kernels it replaces (`moe_acc_grade`, `moe_porta`, `moe_soma`). `LASTRO_EXIGE_TILEIRAS=1` makes `tileiras`
//! mandatory. Bit-for-bit equality with the separate kernels is a GPU fact, checked by the window harness (`g16f_integra.rs`) on every request.
#![allow(unsafe_code)]
use cutile::compile_api::KernelCompiler;
use cutile::cutile_compiler::compiler::utils::CompileOptions;
use cutile::cutile_compiler::cuda_tile_runtime_utils::{run_tileiras, tileiras_binary, TileirasOptions};
use cutile::cutile_compiler::hints::DebugInfoLevel;

const N: &str = "2048";

/// Compiles one entry of a kernel module to the IR text (and to the cubin when `tileiras` exists); returns the IR text.
fn compile(module_ast: fn() -> cutile::cutile_compiler::ast::Module, module: &str, entry: &str, strides: &[(&str, &[i32])], cubin: bool) -> (String, Vec<u8>) {
    let a = KernelCompiler::new(module_ast, module, entry)
        .target("sm_120")
        .generics(vec![N.to_string()])
        .strides(strides)
        .options(CompileOptions::default().debug_info(DebugInfoLevel::None))
        .compile()
        .unwrap_or_else(|e| panic!("{entry}: {e}"));
    let mut cubin_bytes = Vec::new();
    if cubin {
        let bc = a.bytecode().unwrap_or_else(|e| panic!("{entry}: bytecode: {e}"));
        let c = run_tileiras(&bc, "sm_120", &TileirasOptions::default()).unwrap_or_else(|e| panic!("{entry}: tileiras: {e}"));
        assert!(!c.is_empty(), "{entry}: empty cubin");
        cubin_bytes = c.clone();
        if let Ok(dir) = std::env::var("LASTRO_G16F_CUBIN_DIR") {   // optional: keeps the cubins so `cuobjdump -sass` can compare the generated code (no GPU)
            std::fs::write(std::path::Path::new(&dir).join(format!("{entry}.cubin")), &c).unwrap_or_else(|e| panic!("{entry}: writing the cubin: {e}"));
        }
    }
    (a.ir_text(), cubin_bytes)
}

/// The number of SASS `FFMA` instructions of a cubin (`cuobjdump -sass`), or `None` when `cuobjdump` is not available.
fn ffma_count(name: &str, cubin: &[u8]) -> Option<usize> {
    let cuda = std::env::var("G16F_CUDA_HOME").unwrap_or_else(|_| "/usr/local/cuda".to_string());
    let tool = [format!("{cuda}/bin/cuobjdump"), "cuobjdump".to_string()].into_iter().find(|t| std::process::Command::new(t).arg("--version").output().map(|o| o.status.success()).unwrap_or(false))?;
    let dir = std::env::temp_dir().join(format!("g16f-cubin-{}-{name}", std::process::id()));
    std::fs::create_dir(&dir).unwrap_or_else(|e| panic!("{name}: creating the scratch folder: {e}"));
    let file = dir.join(format!("{name}.cubin"));
    std::fs::write(&file, cubin).unwrap_or_else(|e| panic!("{name}: writing the cubin: {e}"));
    let out = std::process::Command::new(&tool).arg("-sass").arg(&file).output().unwrap_or_else(|e| panic!("{name}: cuobjdump: {e}"));
    let _ = std::fs::remove_file(&file);
    let _ = std::fs::remove_dir(&dir);
    assert!(out.status.success(), "{name}: cuobjdump failed");
    Some(String::from_utf8_lossy(&out.stdout).lines().filter(|l| l.contains(" FFMA")).count())
}

#[test]
fn the_fused_tail_compiles_to_the_ir_and_the_cubin_and_keeps_the_operations_of_the_three_kernels_in_order() {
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
            use moe_rt::experts_grade::grade_kernels::__module_ast_self as grade_ast;
            use moe_rt::moe_gpu::moe_kernels::__module_ast_self as moe_ast;
            let one: &[i32] = &[1];
            let (fused, fused_cubin) = compile(grade_ast, "grade_kernels", "moe_tail_fused", &[("acc_out", one), ("shg_out", one), ("out", one), ("a0", one), ("dn", one), ("shd", one), ("porta", one)], exists);
            let (acc, acc_cubin) = compile(grade_ast, "grade_kernels", "moe_acc_grade", &[("out", one), ("a0", one), ("dn", one)], exists);
            let (porta, porta_cubin) = compile(moe_ast, "moe_kernels", "moe_porta", &[("out", one), ("sh", one), ("porta", one)], exists);
            let (sum, sum_cubin) = compile(moe_ast, "moe_kernels", "moe_soma", &[("out", one), ("a", one), ("b", one)], exists);
            if std::env::var("LASTRO_G16F_PRINT_IR").as_deref() == Ok("1") {
                for (n, t) in [("fused", &fused), ("acc", &acc), ("porta", &porta), ("sum", &sum)] {
                    println!("=== IR {n}\n{t}");
                }
            }
            // IR: the arithmetic of the three kernels, in order, with no fused multiply-add at the IR level (the IR has only `mulf` and `addf`)
            let ops = |t: &str| -> Vec<String> { t.lines().filter_map(|l| l.split(" = ").nth(1)).map(|r| r.split_whitespace().next().unwrap_or("").to_string()).filter(|o| ["mulf", "addf", "divf", "negf", "exp", "fma"].contains(&o.as_str())).collect() };
            let (o_fused, o_acc, o_porta, o_sum) = (ops(&fused), ops(&acc), ops(&porta), ops(&sum));
            assert!(!o_fused.contains(&"fma".to_string()), "the fused IR must not hold a fused multiply-add");
            let mut want = o_acc.clone();
            want.extend(o_porta.clone());
            want.extend(o_sum.clone());
            assert_eq!(o_fused, want, "the arithmetic of the fused IR must be the three kernels' arithmetic in order (acc, then porta, then sum)");
            assert_eq!(o_acc.iter().filter(|o| *o == "mulf").count(), 8, "moe_acc_grade: 8 products");
            assert_eq!(o_acc.iter().filter(|o| *o == "addf").count(), 8, "moe_acc_grade: 8 additions");
            // SASS: tileiras must not contract a product and a sum into an FFMA the separate kernels do not have (the final `acc + shg`, where `shg` is a product, is the risk)
            if exists {
                let counts: Vec<Option<usize>> = [("fused", &fused_cubin), ("acc", &acc_cubin), ("porta", &porta_cubin), ("sum", &sum_cubin)].iter().map(|(n, c)| ffma_count(n, c)).collect();
                match (counts[0], counts[1], counts[2], counts[3]) {
                    (Some(f), Some(a), Some(p), Some(s)) => {
                        println!("SASS FFMA: fused {f}, acc {a}, porta {p}, sum {s}");
                        assert_eq!(a, 0, "the separate weighted sum has no FFMA (products and sums stay separate)");
                        assert_eq!(f, a + p + s, "the fused kernel has the FFMA count of the three separate kernels: no contraction was introduced by the fusion");
                    }
                    _ => assert!(!required, "LASTRO_EXIGE_TILEIRAS=1 but cuobjdump was not found"),
                }
            }
            assert!(!fused.is_empty() && !acc.is_empty() && !porta.is_empty() && !sum.is_empty());
        })
        .unwrap()
        .join()
        .unwrap();
    if exists {
        println!("cubin ok: 4 kernels (the fused tail and the three it replaces) compiled to the sm_120 cubin without GPU");
    }
}
