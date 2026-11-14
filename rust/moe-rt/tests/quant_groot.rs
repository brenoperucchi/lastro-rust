//! G1c: produto matriz-vetor Q8_0 sobre tensores REAIS do Groot. `GROOT_GGUF` aponta para o arquivo; sem ela o teste se declara
//! ignorado (`LASTRO_EXIGE_MODELOS=1` transforma a ausência em falha). `LASTRO_G1C_LINHA_SAIDA=<arquivo>` grava os bytes
//! Q8_0 da linha 0 de `output.weight` (entrada do `oraculo` para a fixture `fixture-linha-groot.bin`).
use moe_rt::gguf::ConjuntoGguf;
use moe_rt::pool::Pool;
use moe_rt::quant::*;
use std::path::PathBuf;

fn groot() -> Option<ConjuntoGguf> {
    let exige = std::env::var("LASTRO_EXIGE_MODELOS").as_deref() == Ok("1");
    let p = std::env::var_os("GROOT_GGUF").map(PathBuf::from).filter(|p| p.exists());
    assert!(p.is_some() || !exige, "LASTRO_EXIGE_MODELOS=1 e GROOT_GGUF ausente ou inexistente");
    match p {
        Some(p) => Some(ConjuntoGguf::abrir(&p).expect("abrir o Groot")),
        None => {
            eprintln!("IGNORADO: GROOT_GGUF ausente ou inexistente");
            None
        }
    }
}

fn lcg(s: &mut u64) -> f32 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*s >> 40) as f32 / 16777216.0) * 2.0 - 1.0
}

/// Um tensor Q8_0 (2D, ou um expert de um 3D): confere linhas escolhidas e o `gemv_q8_0` contra f64 da dequantização.
fn confere(c: &ConjuntoGguf, nome: &str, expert: Option<usize>) {
    let t = c.tensor(nome).unwrap_or_else(|| panic!("tensor ausente: {nome}"));
    assert_eq!(t.tipo.0, 8, "{nome} não é Q8_0");
    let cols = t.dims[0] as usize;
    let rows = t.dims[1] as usize;
    let todos = c.ler_tensor_bytes(nome).expect("ler tensor");
    let por_linha = bytes_linha_q8_0(cols).unwrap();
    let base = match expert {
        Some(e) => {
            assert_eq!(t.dims.len(), 3);
            assert!(e < t.dims[2] as usize);
            e * rows * por_linha
        }
        None => 0,
    };
    let mut escolhidas: Vec<usize> = vec![0, 1, rows / 7, rows / 3, rows / 2, rows * 2 / 3, rows - 2, rows - 1];
    escolhidas.extend((0..40).map(|i| i * (rows / 41)));
    escolhidas.sort();
    escolhidas.dedup();
    let mut w = Vec::new();
    for &r in &escolhidas {
        w.extend_from_slice(&todos[base + r * por_linha..base + (r + 1) * por_linha]);
    }
    let mut s = 12345u64;
    let x: Vec<f32> = (0..cols).map(|_| lcg(&mut s) * 3.0).collect();
    let mut y = vec![0f32; escolhidas.len()];
    gemv_q8_0(&Pool::new(4), &w, escolhidas.len(), cols, &x, &mut y).unwrap();
    let mut pior = 0f64;
    for (i, &r) in escolhidas.iter().enumerate() {
        let deq = dequantiza_linha_q8_0(&w[i * por_linha..(i + 1) * por_linha], cols).unwrap();
        assert!(deq.iter().all(|v| v.is_finite()), "{nome} linha {r}: dequantização com NaN/Inf");
        let (ex, ab) = deq.iter().zip(&x).fold((0f64, 0f64), |(a, b), (&p, &q)| (a + p as f64 * q as f64, b + (p as f64 * q as f64).abs()));
        assert!(y[i].is_finite(), "{nome} linha {r}: y = {}", y[i]);
        let rel = if ab == 0.0 { (y[i] as f64).abs() } else { (y[i] as f64 - ex).abs() / ab };
        pior = pior.max(rel);
    }
    // o gemv sobre as primeiras 256 linhas inteiras também tem de ser finito
    let n256 = rows.min(256);
    let mut y2 = vec![0f32; n256];
    gemv_q8_0(&Pool::new(4), &todos[base..base + n256 * por_linha], n256, cols, &x, &mut y2).unwrap();
    assert!(y2.iter().all(|v| v.is_finite()), "{nome}: gemv das primeiras {n256} linhas com NaN/Inf");
    eprintln!("{nome} expert={expert:?} {rows}x{cols}: {} linhas conferidas, erro máx |y-f64|/soma|termos| = {pior:e}", escolhidas.len());
    assert!(pior <= 1e-6, "{nome}: erro {pior:e}");
}

#[test]
fn gemv_q8_0_em_tensores_reais_do_groot() {
    let Some(c) = groot() else { return };
    confere(&c, "blk.0.ffn_down_shexp.weight", None);
    confere(&c, "blk.0.ffn_gate_exps.weight", Some(5));
    confere(&c, "output.weight", None);
}

#[test]
fn grava_linha_real_para_o_oraculo() {
    let Some(saida) = std::env::var_os("LASTRO_G1C_LINHA_SAIDA") else {
        eprintln!("IGNORADO: LASTRO_G1C_LINHA_SAIDA ausente");
        return;
    };
    let Some(c) = groot() else { return };
    let nome = "output.weight";
    let t = c.tensor(nome).expect("tensor");
    let por_linha = bytes_linha_q8_0(t.dims[0] as usize).unwrap();
    let todos = c.ler_tensor_bytes(nome).expect("ler");
    std::fs::write(&saida, &todos[..por_linha]).expect("gravar linha");
    eprintln!("linha 0 de {nome}: {} elementos, {por_linha} bytes", t.dims[0]);
}
