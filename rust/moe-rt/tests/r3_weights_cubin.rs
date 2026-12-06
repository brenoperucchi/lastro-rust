//! R3: os kernels `moe_acc_grade_dev` e `moe_tail_fused_dev` (os pesos lidos de um tensor do device) compilam para o IR e (com `tileiras`) para o cubin `sm_120` na forma real (`N` = 2048).
//! `LASTRO_EXIGE_TILEIRAS=1` torna `tileiras` obrigatório. Nenhum teste de GPU.
#![allow(unsafe_code)]
use cutile::compile_api::KernelCompiler;
use cutile::cutile_compiler::compiler::utils::CompileOptions;
use cutile::cutile_compiler::cuda_tile_runtime_utils::{run_tileiras, tileiras_binary, TileirasOptions};
use cutile::cutile_compiler::hints::DebugInfoLevel;

const N: &str = "2048";

/// Compila uma entrada do módulo de kernels para o IR text (e para o cubin quando `tileiras` existe); devolve o IR text.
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
    }
    (a.ir_text(), cubin_bytes)
}

#[test]
fn the_dev_kernels_compile_to_the_ir_and_the_cubin() {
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
            let one: &[i32] = &[1];
            let (acc, acc_cubin) = compile(grade_ast, "grade_kernels", "moe_acc_grade_dev", &[("out", one), ("a0", one), ("dn", one), ("w", &[1])], exists);
            let (fused, fused_cubin) = compile(grade_ast, "grade_kernels", "moe_tail_fused_dev", &[("acc_out", one), ("shg_out", one), ("out", one), ("a0", one), ("dn", one), ("shd", one), ("porta", one), ("w", &[1])], exists);
            assert!(!acc.is_empty(), "moe_acc_grade_dev: empty IR");
            assert!(!fused.is_empty(), "moe_tail_fused_dev: empty IR");
            if exists {
                assert!(!acc_cubin.is_empty(), "moe_acc_grade_dev: empty cubin");
                assert!(!fused_cubin.is_empty(), "moe_tail_fused_dev: empty cubin");
            }
            // o `w` deve vir do device: o IR não pode ter constantes de pesos (só multiplicações e somas)
            let ops = |t: &str| -> Vec<String> { t.lines().filter_map(|l| l.split(" = ").nth(1)).map(|r| r.split_whitespace().next().unwrap_or("").to_string()).filter(|o| ["mulf", "addf", "divf", "negf", "exp", "fma"].contains(&o.as_str())).collect() };
            let o_acc = ops(&acc);
            let o_fused = ops(&fused);
            assert!(!o_acc.contains(&"fma".to_string()), "moe_acc_grade_dev: IR must not hold a fused multiply-add");
            assert_eq!(o_acc.iter().filter(|o| *o == "mulf").count(), 8, "moe_acc_grade_dev: 8 products");
            assert_eq!(o_acc.iter().filter(|o| *o == "addf").count(), 8, "moe_acc_grade_dev: 8 additions");
            assert!(!o_fused.contains(&"fma".to_string()), "moe_tail_fused_dev: IR must not hold a fused multiply-add");
            assert!(!o_fused.is_empty(), "moe_tail_fused_dev: IR must hold arithmetic");
        })
        .unwrap()
        .join()
        .unwrap();
    if exists {
        println!("cubin ok: the two dev kernels compiled to the sm_120 cubin without GPU");
    }
}
