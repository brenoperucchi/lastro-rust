//! Exponencial f32 portável, bit a bit igual ao `expf` da glibc 2.44 (variante `__expf_fma`, algoritmo do ARM
//! optimized-routines, licença MIT OR Apache-2.0 WITH LLVM-exception). Sequência de operações copiada do desmonte da
//! libm: cada `mul_add` aqui é um FMA lá. Na GPU, usar `fma()` exatamente nos mesmos pontos e mul/add com arredondamento
//! explícito (sem contração automática) nos demais.

const N: u64 = 32;
const INV_LN2_N: f64 = f64::from_bits(0x4047_1547_652b_82fe); // 0x1.71547652b82fep+5
const SHIFT: f64 = f64::from_bits(0x4338_0000_0000_0000);     // 0x1.8p+52
const C0: f64 = f64::from_bits(0x3ebc_6af8_4b91_2394);        // 0x1.c6af84b912394p-20
const C1: f64 = f64::from_bits(0x3f2e_bfce_50fa_c4f3);        // 0x1.ebfce50fac4f3p-13
const C2: f64 = f64::from_bits(0x3f96_2e42_ff0c_52d6);        // 0x1.62e42ff0c52d6p-6

const T: [u64; 32] = [
    0x3ff0000000000000, 0x3fefd9b0d3158574, 0x3fefb5586cf9890f, 0x3fef9301d0125b51,
    0x3fef72b83c7d517b, 0x3fef54873168b9aa, 0x3fef387a6e756238, 0x3fef1e9df51fdee1,
    0x3fef06fe0a31b715, 0x3feef1a7373aa9cb, 0x3feedea64c123422, 0x3feece086061892d,
    0x3feebfdad5362a27, 0x3feeb42b569d4f82, 0x3feeab07dd485429, 0x3feea47eb03a5585,
    0x3feea09e667f3bcd, 0x3fee9f75e8ec5f74, 0x3feea11473eb0187, 0x3feea589994cce13,
    0x3feeace5422aa0db, 0x3feeb737b0cdc5e5, 0x3feec49182a3f090, 0x3feed503b23e255d,
    0x3feee89f995ad3ad, 0x3feeff76f2fb5e47, 0x3fef199bdd85529c, 0x3fef3720dcef9069,
    0x3fef5818dcfba487, 0x3fef7c97337b9b5f, 0x3fefa4afa2a490da, 0x3fefd0765b6e4540,
];

pub fn exp_f32(x: f32) -> f32 {
    if x.is_nan() { return x; }
    if x == f32::NEG_INFINITY { return 0.0; }
    if x < -103.97282 { return 0.0; }  // conferido pelo teste exaustivo; ver passo 2
    let xd = x as f64;
    let kd0 = INV_LN2_N.mul_add(xd, SHIFT);      // FMA
    let ki = kd0.to_bits();
    let kd = kd0 - SHIFT;
    let r = INV_LN2_N.mul_add(xd, -kd);          // FMA (vfmsub)
    let t = T[(ki & 31) as usize].wrapping_add(ki << 47);
    let s = f64::from_bits(t);
    let zz = C0.mul_add(r, C1);                  // FMA
    let r2 = r * r;
    let y0 = r.mul_add(C2, 1.0);                 // FMA
    let y = zz.mul_add(r2, y0);                  // FMA
    (y * s) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants() {
        assert_eq!(INV_LN2_N, 46.16624130844683);
        assert_eq!(C0, 1.6938359250920212e-6);
        assert_eq!(C1, 2.3459809789509004e-4);
        assert_eq!(C2, 2.1660849396613134e-2);
    }

    #[test]
    fn fixed_cases() {
        for &x in &[
            0.0f32, -0.0, -1.0, -10.0, -87.0, -88.0, -103.0, -103.97, -104.0,
            -f32::MIN_POSITIVE, -1e-40, f32::NEG_INFINITY,
        ] {
            let got = exp_f32(x);
            let want = x.exp();
            assert_eq!(got.to_bits(), want.to_bits(), "x={x} got={got:e} ({:#x}) want={want:e} ({:#x})", got.to_bits(), want.to_bits());
        }
    }

    #[test]
    #[ignore]
    fn exhaustive() {
        let total: u32 = 0xFF80_0000 - 0x8000_0000 + 1;
        let chunks = 8;
        let per = (total / chunks) + 1;
        let ranges: Vec<(u32, u32)> = (0..chunks)
            .map(|i| {
                let start = 0x8000_0000u32.wrapping_add(i * per);
                let end = start.wrapping_add(per).min(0xFF80_0001u32);
                (start, end)
            })
            .filter(|(s, e)| s < e)
            .collect();

        let start_time = std::time::Instant::now();
        let results: Vec<Vec<(u32, u32)>> = std::thread::scope(|scope| {
            let handles: Vec<_> = ranges
                .iter()
                .map(|&(start, end)| {
                    scope.spawn(move || {
                        let mut diffs: Vec<(u32, u32)> = Vec::new();
                        for bits in start..end {
                            let x = f32::from_bits(bits);
                            if exp_f32(x).to_bits() != x.exp().to_bits() {
                                diffs.push((bits, x.exp().to_bits()));
                            }
                        }
                        diffs
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let mut all: Vec<(u32, u32)> = Vec::new();
        for mut diffs in results {
            all.append(&mut diffs);
        }
        let x0 = 0.0f32;
        if exp_f32(x0).to_bits() != x0.exp().to_bits() {
            all.push((0x0000_0000, x0.exp().to_bits()));
        }

        all.sort_by_key(|p| p.0);
        println!("total divergências: {}", all.len());
        for (bits, want) in all.iter().take(10) {
            println!("(0x{:08x}, 0x{:08x}),", bits, want);
        }
        println!("tempo: {:.2?}", start_time.elapsed());
    }
}
