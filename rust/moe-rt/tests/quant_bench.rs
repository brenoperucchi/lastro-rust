//! G1c: medição informativa (não é critério) do `gemv_q8_0`. `cargo test --release --test quant_bench -- --ignored --nocapture`.
use moe_rt::pool::Pool;
use moe_rt::quant::*;
use std::time::Instant;

#[test]
#[ignore]
fn gb_por_s_do_gemv_q8_0_2048x8192() {
    let (linhas, colunas) = (2048usize, 8192usize);
    let por_linha = bytes_linha_q8_0(colunas).unwrap();
    let mut s = 1u64;
    let mut w = vec![0u8; linhas * por_linha];
    for b in w.chunks_exact_mut(34) {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        b[0] = 0x00;
        b[1] = 0x2c; // d = 0.0625 em f16
        for q in &mut b[2..] {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *q = (s >> 56) as u8;
        }
    }
    let x: Vec<f32> = (0..colunas).map(|i| (i % 13) as f32 * 0.1 - 0.6).collect();
    let mut y = vec![0f32; linhas];
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(8);
    for t in [1, threads] {
        let pool = Pool::new(t);
        gemv_q8_0(&pool, &w, linhas, colunas, &x, &mut y).unwrap(); // aquece
        let inicio = Instant::now();
        let mut n = 0;
        while inicio.elapsed().as_secs_f64() < 0.5 {
            gemv_q8_0(&pool, &w, linhas, colunas, &x, &mut y).unwrap();
            n += 1;
        }
        let dt = inicio.elapsed().as_secs_f64() / n as f64;
        eprintln!("{t} threads: {:.3} ms por gemv {linhas}x{colunas} ({:.1} MB de pesos), {:.1} GB/s", dt * 1e3, w.len() as f64 / 1e6, w.len() as f64 / dt / 1e9);
    }
    assert!(y.iter().all(|v| v.is_finite()));
}
