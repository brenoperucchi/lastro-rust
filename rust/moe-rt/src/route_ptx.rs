//! Kernel PTX do roteamento do MoE na GPU, um thread só: o mesmo laço, operação por operação, de `portable_route::route`
//! (e portanto de `moe_gpu::decide`), com o `expf` de `portable_exp` em FMAs explícitos. Escrito à mão em PTX para fixar cada
//! arredondamento (`.rn` explícito, sem contração, subnormais preservados). Parâmetros: logits `f32[n]`, n, k, saídas probs
//! `f32[n]`, ids `u32[k]`, weights `f32[k]` e `bad` (`u32`: 1 se algum logit não é finito; nesse caso as saídas não são escritas).
pub const PTX: &str = r#"
.version 8.0
.target sm_89
.address_size 64

.const .align 8 .b64 EXP_T[32] = {
 0x3ff0000000000000, 0x3fefd9b0d3158574, 0x3fefb5586cf9890f, 0x3fef9301d0125b51,
 0x3fef72b83c7d517b, 0x3fef54873168b9aa, 0x3fef387a6e756238, 0x3fef1e9df51fdee1,
 0x3fef06fe0a31b715, 0x3feef1a7373aa9cb, 0x3feedea64c123422, 0x3feece086061892d,
 0x3feebfdad5362a27, 0x3feeb42b569d4f82, 0x3feeab07dd485429, 0x3feea47eb03a5585,
 0x3feea09e667f3bcd, 0x3fee9f75e8ec5f74, 0x3feea11473eb0187, 0x3feea589994cce13,
 0x3feeace5422aa0db, 0x3feeb737b0cdc5e5, 0x3feec49182a3f090, 0x3feed503b23e255d,
 0x3feee89f995ad3ad, 0x3feeff76f2fb5e47, 0x3fef199bdd85529c, 0x3fef3720dcef9069,
 0x3fef5818dcfba487, 0x3fef7c97337b9b5f, 0x3fefa4afa2a490da, 0x3fefd0765b6e4540
};

.visible .entry route_topk(
    .param .u64 p_logits, .param .u32 p_n, .param .u32 p_k,
    .param .u64 p_probs, .param .u64 p_ids, .param .u64 p_weights, .param .u64 p_bad)
{
    .reg .pred %p<8>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<24>;
    .reg .f32 %f<12>;
    .reg .f64 %fd<16>;

    ld.param.u64 %rd1, [p_logits];
    ld.param.u32 %r1, [p_n];
    ld.param.u32 %r2, [p_k];
    ld.param.u64 %rd2, [p_probs];
    ld.param.u64 %rd3, [p_ids];
    ld.param.u64 %rd4, [p_weights];
    ld.param.u64 %rd5, [p_bad];

    // 1. finitude e maximo (mx = -inf; max.f32 da esquerda para a direita)
    mov.f32 %f1, 0fFF800000;
    mov.u32 %r3, 0;
    mov.u32 %r4, 0;
L_MAX:
    setp.ge.u32 %p1, %r3, %r1;
    @%p1 bra L_MAX_END;
    mul.wide.u32 %rd6, %r3, 4;
    add.s64 %rd7, %rd1, %rd6;
    ld.global.f32 %f2, [%rd7];
    testp.finite.f32 %p2, %f2;
    @!%p2 mov.u32 %r4, 1;
    max.f32 %f1, %f1, %f2;
    add.u32 %r3, %r3, 1;
    bra L_MAX;
L_MAX_END:
    st.global.u32 [%rd5], %r4;
    setp.ne.u32 %p1, %r4, 0;
    @%p1 bra L_END;

    // 2. probs[i] = expf(logit[i] - mx); soma em f64 na ordem dos indices
    mov.f64 %fd1, 0d0000000000000000;
    mov.u32 %r3, 0;
L_EXP:
    setp.ge.u32 %p1, %r3, %r1;
    @%p1 bra L_EXP_END;
    mul.wide.u32 %rd6, %r3, 4;
    add.s64 %rd7, %rd1, %rd6;
    ld.global.f32 %f2, [%rd7];
    sub.rn.f32 %f3, %f2, %f1;
    mov.f32 %f4, 0f00000000;
    setp.lt.f32 %p3, %f3, 0fC2CFF215;
    @%p3 bra L_EXP_STORE;
    cvt.f64.f32 %fd2, %f3;
    fma.rn.f64 %fd3, 0d40471547652B82FE, %fd2, 0d4338000000000000;
    mov.b64 %rd8, %fd3;
    sub.rn.f64 %fd4, %fd3, 0d4338000000000000;
    neg.f64 %fd5, %fd4;
    fma.rn.f64 %fd6, 0d40471547652B82FE, %fd2, %fd5;
    and.b64 %rd9, %rd8, 31;
    shl.b64 %rd10, %rd8, 47;
    mov.u64 %rd11, EXP_T;
    shl.b64 %rd12, %rd9, 3;
    add.s64 %rd13, %rd11, %rd12;
    ld.const.u64 %rd14, [%rd13];
    add.s64 %rd15, %rd14, %rd10;
    mov.b64 %fd7, %rd15;
    fma.rn.f64 %fd8, 0d3EBC6AF84B912394, %fd6, 0d3F2EBFCE50FAC4F3;
    mul.rn.f64 %fd9, %fd6, %fd6;
    fma.rn.f64 %fd10, %fd6, 0d3F962E42FF0C52D6, 0d3FF0000000000000;
    fma.rn.f64 %fd11, %fd8, %fd9, %fd10;
    mul.rn.f64 %fd12, %fd11, %fd7;
    cvt.rn.f32.f64 %f4, %fd12;
L_EXP_STORE:
    add.s64 %rd16, %rd2, %rd6;
    st.global.f32 [%rd16], %f4;
    cvt.f64.f32 %fd13, %f4;
    add.rn.f64 %fd1, %fd1, %fd13;
    add.u32 %r3, %r3, 1;
    bra L_EXP;
L_EXP_END:

    // 3. inv = (f32)(1.0 / soma); probs[i] = probs[i] * inv
    div.rn.f64 %fd14, 0d3FF0000000000000, %fd1;
    cvt.rn.f32.f64 %f5, %fd14;
    mov.u32 %r3, 0;
L_NORM:
    setp.ge.u32 %p1, %r3, %r1;
    @%p1 bra L_NORM_END;
    mul.wide.u32 %rd6, %r3, 4;
    add.s64 %rd16, %rd2, %rd6;
    ld.global.f32 %f2, [%rd16];
    mul.rn.f32 %f2, %f2, %f5;
    st.global.f32 [%rd16], %f2;
    add.u32 %r3, %r3, 1;
    bra L_NORM;
L_NORM_END:

    // 4. top-k: k passadas; o maior ainda nao escolhido, comparacao estrita, indices crescentes (empate = menor indice)
    mov.u32 %r5, 0;
L_J:
    setp.ge.u32 %p1, %r5, %r2;
    @%p1 bra L_J_END;
    mov.u32 %r6, 0xFFFFFFFF;
    mov.f32 %f6, 0f00000000;
    mov.u32 %r3, 0;
L_I:
    setp.ge.u32 %p1, %r3, %r1;
    @%p1 bra L_I_END;
    mov.u32 %r7, 0;
L_T:
    setp.ge.u32 %p4, %r7, %r5;
    @%p4 bra L_T_END;
    mul.wide.u32 %rd17, %r7, 4;
    add.s64 %rd18, %rd3, %rd17;
    ld.global.u32 %r8, [%rd18];
    setp.eq.u32 %p5, %r8, %r3;
    @%p5 bra L_I_NEXT;
    add.u32 %r7, %r7, 1;
    bra L_T;
L_T_END:
    mul.wide.u32 %rd6, %r3, 4;
    add.s64 %rd16, %rd2, %rd6;
    ld.global.f32 %f7, [%rd16];
    setp.eq.u32 %p6, %r6, 0xFFFFFFFF;
    @%p6 bra L_TAKE;
    setp.gt.f32 %p7, %f7, %f6;
    @!%p7 bra L_I_NEXT;
L_TAKE:
    mov.u32 %r6, %r3;
    mov.f32 %f6, %f7;
L_I_NEXT:
    add.u32 %r3, %r3, 1;
    bra L_I;
L_I_END:
    mul.wide.u32 %rd17, %r5, 4;
    add.s64 %rd18, %rd3, %rd17;
    st.global.u32 [%rd18], %r6;
    add.u32 %r5, %r5, 1;
    bra L_J;
L_J_END:

    // 5. s = soma dos k pesos em f32 a partir de -0.0; piso 2^-14; weights[j] = p / s (divisao IEEE)
    mov.f32 %f8, 0f80000000;
    mov.u32 %r5, 0;
L_S:
    setp.ge.u32 %p1, %r5, %r2;
    @%p1 bra L_S_END;
    mul.wide.u32 %rd17, %r5, 4;
    add.s64 %rd18, %rd3, %rd17;
    ld.global.u32 %r8, [%rd18];
    mul.wide.u32 %rd6, %r8, 4;
    add.s64 %rd16, %rd2, %rd6;
    ld.global.f32 %f7, [%rd16];
    add.rn.f32 %f8, %f8, %f7;
    add.u32 %r5, %r5, 1;
    bra L_S;
L_S_END:
    max.f32 %f8, %f8, 0f38800000;
    mov.u32 %r5, 0;
L_W:
    setp.ge.u32 %p1, %r5, %r2;
    @%p1 bra L_END;
    mul.wide.u32 %rd17, %r5, 4;
    add.s64 %rd18, %rd3, %rd17;
    ld.global.u32 %r8, [%rd18];
    mul.wide.u32 %rd6, %r8, 4;
    add.s64 %rd16, %rd2, %rd6;
    ld.global.f32 %f7, [%rd16];
    div.rn.f32 %f9, %f7, %f8;
    add.s64 %rd19, %rd4, %rd17;
    st.global.f32 [%rd19], %f9;
    add.u32 %r5, %r5, 1;
    bra L_W;
L_END:
    ret;
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ptx_assembles() {
        let path = std::env::temp_dir().join("route_topk_check.ptx");
        std::fs::write(&path, PTX).expect("gravar PTX de teste");
        let out = std::process::Command::new("/usr/local/cuda/bin/ptxas")
            .args(["--gpu-name", "sm_120", "-o", "/dev/null"])
            .arg(&path)
            .output();
        let out = match out {
            Ok(o) => o,
            Err(e) => {
                std::fs::remove_file(&path).ok();
                panic!("ptxas ausente: {e}");
            }
        };
        std::fs::remove_file(&path).ok();
        assert!(out.status.success(), "ptxas falhou (status {}):\n{}", out.status, String::from_utf8_lossy(&out.stderr));
    }
}
