//! G1c: tensores quantizados Q8_0 (e F32/F16/BF16 pequenos) em CPU, lidos direto dos blocos do GGUF, sem expandir o tensor.
//!
//! Formato Q8_0 do ggml (`block_q8_0`, `ggml/src/ggml-common.h`): bloco de 32 elementos = escala `d` em f16 (2 bytes, little
//! endian) + 32 `int8` (34 bytes no total); valor = `d * q`. Uma linha de `colunas` elementos ocupa `colunas / 32 * 34` bytes.
//!
//! Dois caminhos, com papéis distintos:
//! - **Caminho do motor** ([`dot_q8_0_f32`], [`gemv_q8_0`]): a ativação fica em F32, sem requantizar (decisão do Breno,
//!   "F32, sem imitar o ggml"). AVX2 + FMA + F16C com detecção em tempo de execução e a mesma conta, bit a bit, num laço
//!   escalar de reserva.
//! - **Modo emulado** ([`quantiza_linha_q8_0_cpu`], [`dot_q8_0_q8_0`], [`gemv_q8_0_emulado`]): só para teste e medição.
//!   Reproduz o que a CPU do ggml (build x86 com AVX2) faz: quantiza a ativação para Q8_0 e faz o produto inteiro por bloco.
//!
//! # Ordem das somas (a tolerância depende dela)
//!
//! `dot_q8_0_f32(w, x)`, com `nb = n / 32` blocos e 8 "pistas" (lanes) de f32:
//! 1. Dentro do bloco `b`, para a pista `l` (0..8), com `q_g = (w.qs[8g + l] as f32)` e `x_g = x[32b + 8g + l]` para os
//!    quatro grupos `g` (0..4): `s_l = fma(q3, x3, fma(q2, x2, fma(q1, x1, q0 * x0)))` (o primeiro produto sem fma, os outros
//!    três fundidos, nessa ordem). `q` é exato em f32; cada fma arredonda uma vez.
//! 2. Dois acumuladores independentes `acc[b % 2][l]`: `acc[b % 2][l] = fma(d_b, s_l, acc[b % 2][l])`, com `d_b` a escala
//!    f16 do bloco convertida (exata) para f32.
//! 3. Fim: `v[l] = acc[0][l] + acc[1][l]`; depois a redução horizontal na mesma ordem do `hsum_float_8` do ggml:
//!    `r[k] = v[k] + v[k + 4]` (k = 0..4), `u0 = r[0] + r[2]`, `u1 = r[1] + r[3]`, resultado `u0 + u1`.
//!
//! O laço escalar de reserva faz exatamente essas operações (com `f32::mul_add`), então os dois caminhos dão o mesmo resultado
//! bit a bit; só a velocidade muda (sem FMA em hardware o `mul_add` cai numa rotina de biblioteca, bem mais lenta).
//!
//! `dot_q8_0_q8_0(a, b)` (modo emulado) segue a ordem da **versão AVX2** do `ggml_vec_dot_q8_0_q8_0`
//! (`ggml-cpu/arch/x86/quants.c`), que é a que o ggml executa nesta máquina: por bloco, a pista `k` recebe a soma inteira
//! dos 4 produtos `i8 × i8` dos bytes `4k..4k+3` (exata, cabe em f32), a escala do bloco é `fp16→f32(da) * fp16→f32(db)`
//! (produto em f32), `acc[k] = fma(escala, soma_k, acc[k])` com UM acumulador de 8 pistas, e o fim é o mesmo `hsum_float_8`
//! acima. É por isso que o resultado é bit a bit o do ggml. [`dot_q8_0_q8_0_generico`] segue o caminho genérico do ggml
//! (`ggml_vec_dot_q8_0_q8_0_generic`: soma inteira do bloco inteiro, `sumf += soma * (da * db)`, em sequência), que NÃO dá o
//! mesmo resultado bit a bit que a versão AVX2.
use crate::gguf::Tipo;
use crate::pool::{Out, Pool};
use cutile::half::{bf16, f16};

/// Elementos por bloco Q8_0.
pub const QK8_0: usize = 32;
/// Bytes por bloco Q8_0 (escala f16 + 32 int8).
pub const BYTES_BLOCO_Q8_0: usize = 34;

/// Linhas por tarefa no `Pool`: uma linha de 4096 colunas são ~4 KB de pesos, então 8 linhas dão tarefas de ~35 KB.
const LINHAS_POR_TAREFA: usize = 8;

/// Erro de formato/tamanho dos buffers de entrada.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ErroQuant(pub String);

impl std::fmt::Display for ErroQuant {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "quant: {}", self.0)
    }
}

impl std::error::Error for ErroQuant {}

type Res<T> = Result<T, ErroQuant>;

fn erro(m: impl Into<String>) -> ErroQuant {
    ErroQuant(m.into())
}

/// Bytes de uma linha Q8_0 de `colunas` elementos; erro se `colunas` não é múltiplo de 32.
pub fn bytes_linha_q8_0(colunas: usize) -> Res<usize> {
    if colunas % QK8_0 != 0 {
        return Err(erro(format!("{colunas} colunas não é múltiplo do bloco de {QK8_0}")));
    }
    Ok(colunas / QK8_0 * BYTES_BLOCO_Q8_0)
}

/// Escala do bloco `b` (f16 little-endian nos 2 primeiros bytes) convertida para f32 (conversão exata).
#[inline]
fn escala(bloco: &[u8]) -> f32 {
    f16::from_bits(u16::from_le_bytes([bloco[0], bloco[1]])).to_f32()
}

// ---------------------------------------------------------------------------------------------------------------------
// Dequantização e leitura de tensores pequenos

/// Dequantiza uma linha Q8_0 de `n` elementos (`n` múltiplo de 32; `bytes.len() == n / 32 * 34`): `d * q` em f32 (o mesmo
/// produto do `dequantize_row_q8_0` do ggml, `qs[j] * d`).
pub fn dequantiza_linha_q8_0(bytes: &[u8], n: usize) -> Res<Vec<f32>> {
    let esperado = bytes_linha_q8_0(n)?;
    if bytes.len() != esperado {
        return Err(erro(format!("linha Q8_0 de {n} elementos pede {esperado} bytes, vieram {}", bytes.len())));
    }
    let mut out = Vec::with_capacity(n);
    for bloco in bytes.chunks_exact(BYTES_BLOCO_Q8_0) {
        let d = escala(bloco);
        out.extend(bloco[2..].iter().map(|&q| (q as i8) as f32 * d));
    }
    Ok(out)
}

/// Lê um tensor pequeno F32, F16 ou BF16 (little-endian) para f32. Outros tipos dão erro (Q8_0 tem funções próprias).
pub fn f32_de_bytes(tipo: Tipo, bytes: &[u8]) -> Res<Vec<f32>> {
    match tipo.0 {
        0 => {
            if bytes.len() % 4 != 0 {
                return Err(erro(format!("F32 com {} bytes (não é múltiplo de 4)", bytes.len())));
            }
            Ok(bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
        }
        1 => {
            if bytes.len() % 2 != 0 {
                return Err(erro(format!("F16 com {} bytes (não é múltiplo de 2)", bytes.len())));
            }
            Ok(bytes.chunks_exact(2).map(|c| f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32()).collect())
        }
        30 => {
            if bytes.len() % 2 != 0 {
                return Err(erro(format!("BF16 com {} bytes (não é múltiplo de 2)", bytes.len())));
            }
            Ok(bytes.chunks_exact(2).map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32()).collect())
        }
        _ => Err(erro(format!("f32_de_bytes: tipo {} sem suporte (só F32, F16 e BF16)", tipo.nome()))),
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Caminho do motor: pesos Q8_0 x ativação F32

/// Redução horizontal das 8 pistas na ordem do `hsum_float_8` do ggml (ver a documentação do módulo).
#[inline]
fn hsum8(v: [f32; 8]) -> f32 {
    let r = [v[0] + v[4], v[1] + v[5], v[2] + v[6], v[3] + v[7]];
    (r[0] + r[2]) + (r[1] + r[3])
}

/// Versão escalar de reserva de [`dot_q8_0_f32`]: as mesmas operações, na mesma ordem, do caminho AVX2.
pub fn dot_q8_0_f32_escalar(linha: &[u8], x: &[f32]) -> f32 {
    let mut acc = [[0f32; 8]; 2];
    for (b, bloco) in linha.chunks_exact(BYTES_BLOCO_Q8_0).enumerate() {
        let d = escala(bloco);
        let xs = &x[b * QK8_0..(b + 1) * QK8_0];
        let qs = &bloco[2..];
        let a = &mut acc[b & 1];
        for l in 0..8 {
            let p = |g: usize| ((qs[8 * g + l] as i8) as f32, xs[8 * g + l]);
            let (q0, x0) = p(0);
            let (q1, x1) = p(1);
            let (q2, x2) = p(2);
            let (q3, x3) = p(3);
            let s = q3.mul_add(x3, q2.mul_add(x2, q1.mul_add(x1, q0 * x0)));
            a[l] = d.mul_add(s, a[l]);
        }
    }
    let v: [f32; 8] = std::array::from_fn(|l| acc[0][l] + acc[1][l]);
    hsum8(v)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_q8_0_f32_avx2(linha: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let nb = linha.len() / BYTES_BLOCO_Q8_0;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let wp = linha.as_ptr();
    let xp = x.as_ptr();
    for b in 0..nb {
        // SAFETY (todo o laço): o chamador garante `linha.len() == nb * 34` e `x.len() == nb * 32`; as leituras ficam dentro
        // do bloco `b` (34 bytes a partir de `b * 34`; escala nos 2 primeiros, 32 int8 depois) e de `x[32b..32b+32]`. Todas as
        // cargas são não alinhadas.
        let blk = wp.add(b * BYTES_BLOCO_Q8_0);
        let bits = u16::from_le_bytes([*blk, *blk.add(1)]) as i32;
        let d = _mm256_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits))));
        let qs = blk.add(2);
        let xb = xp.add(b * QK8_0);
        let q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(qs as *const __m128i)));
        let q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(qs.add(8) as *const __m128i)));
        let q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(qs.add(16) as *const __m128i)));
        let q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(qs.add(24) as *const __m128i)));
        let mut s = _mm256_mul_ps(q0, _mm256_loadu_ps(xb));
        s = _mm256_fmadd_ps(q1, _mm256_loadu_ps(xb.add(8)), s);
        s = _mm256_fmadd_ps(q2, _mm256_loadu_ps(xb.add(16)), s);
        s = _mm256_fmadd_ps(q3, _mm256_loadu_ps(xb.add(24)), s);
        if b & 1 == 0 {
            acc0 = _mm256_fmadd_ps(d, s, acc0);
        } else {
            acc1 = _mm256_fmadd_ps(d, s, acc1);
        }
    }
    let v = _mm256_add_ps(acc0, acc1);
    let mut out = [0f32; 8];
    _mm256_storeu_ps(out.as_mut_ptr(), v);
    hsum8(out)
}

#[inline]
fn tem_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") && std::is_x86_feature_detected!("f16c")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Produto de uma linha Q8_0 (`linha`, `x.len() / 32 * 34` bytes) com a ativação F32 `x`, sem requantizar. A ordem das somas
/// está na documentação do módulo. Entradas com tamanho errado dão erro (nunca leitura fora dos limites).
pub fn dot_q8_0_f32(linha: &[u8], x: &[f32]) -> Res<f32> {
    let esperado = bytes_linha_q8_0(x.len())?;
    if linha.len() != esperado {
        return Err(erro(format!("linha Q8_0 com {} bytes para {} colunas (esperado {esperado})", linha.len(), x.len())));
    }
    Ok(dot_sem_conferir(linha, x))
}

/// Como `dot_q8_0_f32`, sem conferir tamanhos (o chamador já conferiu).
#[inline]
fn dot_sem_conferir(linha: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(linha.len(), x.len() / QK8_0 * BYTES_BLOCO_Q8_0);
    #[cfg(target_arch = "x86_64")]
    if tem_avx2() {
        // SAFETY: o CPU tem AVX2, FMA e F16C (conferido em tempo de execução) e os tamanhos foram conferidos pelo chamador.
        return unsafe { dot_q8_0_f32_avx2(linha, x) };
    }
    dot_q8_0_f32_escalar(linha, x)
}

fn confere_gemv(pesos: &[u8], linhas: usize, colunas: usize, x_len: usize, y_len: usize) -> Res<usize> {
    let por_linha = bytes_linha_q8_0(colunas)?;
    if pesos.len() != linhas.checked_mul(por_linha).ok_or_else(|| erro("linhas x bytes estoura usize"))? {
        return Err(erro(format!("pesos com {} bytes para {linhas}x{colunas} (esperado {})", pesos.len(), linhas * por_linha)));
    }
    if x_len != colunas {
        return Err(erro(format!("x tem {x_len} elementos, a matriz tem {colunas} colunas")));
    }
    if y_len != linhas {
        return Err(erro(format!("y tem {y_len} elementos, a matriz tem {linhas} linhas")));
    }
    Ok(por_linha)
}

/// `y = W·x` com `W` em Q8_0 (`linhas` linhas de `colunas` elementos, linha a linha, `colunas` múltiplo de 32) e `x` em F32.
/// Paralelo por linhas no `Pool` (faixas de [`LINHAS_POR_TAREFA`] linhas); cada `y[r]` é o [`dot_q8_0_f32`] da linha `r`, então
/// o resultado não depende do número de threads.
pub fn gemv_q8_0(pool: &Pool, pesos: &[u8], linhas: usize, colunas: usize, x: &[f32], y: &mut [f32]) -> Res<()> {
    let por_linha = confere_gemv(pesos, linhas, colunas, x.len(), y.len())?;
    preenche_linhas(pool, y, &|r| dot_sem_conferir(&pesos[r * por_linha..(r + 1) * por_linha], x));
    Ok(())
}

/// `y[r] = f(r)`, em faixas de linhas repartidas pelo `Pool` (mesmo esquema de `Cpu::fill_rows`).
fn preenche_linhas(pool: &Pool, y: &mut [f32], f: &(dyn Fn(usize) -> f32 + Sync)) {
    let linhas = y.len();
    let out = Out(y.as_mut_ptr());
    pool.run(linhas.div_ceil(LINHAS_POR_TAREFA), &|t| {
        let (r0, r1) = (t * LINHAS_POR_TAREFA, ((t + 1) * LINHAS_POR_TAREFA).min(linhas));
        for r in r0..r1 {
            // SAFETY: a tarefa `t` escreve só as linhas `r0..r1`, disjuntas das outras; `y` vive até `run` voltar.
            unsafe { out.write(r, f(r)) };
        }
    });
}

// ---------------------------------------------------------------------------------------------------------------------
// Modo emulado (só teste e medição): o caminho da CPU do ggml

/// `quantize_row_q8_0_ref` do ggml (`ggml-quants.c`): `d = amax / 127`, `id = 1/d` (0 se `d == 0`), `q = roundf(x * id)`
/// (arredonda metade para longe do zero), `d` guardado em f16. É a regra da referência e do `from_float_ref`, **não** a que a
/// CPU x86 com AVX2 executa (ver [`quantiza_linha_q8_0_cpu`]). `x.len()` múltiplo de 32.
pub fn quantiza_linha_q8_0_ref(x: &[f32]) -> Res<Vec<u8>> {
    quantiza(x, |blk, out| {
        let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out[..2].copy_from_slice(&f16::from_f32(d).to_bits().to_le_bytes());
        for (j, v) in blk.iter().enumerate() {
            out[2 + j] = (v * id).round() as i8 as u8;
        }
    })
}

/// `quantize_row_q8_0` da CPU x86 com AVX2 (`ggml-cpu/arch/x86/quants.c`), a que o ggml realmente usa para a ativação:
/// `d = amax / 127` (guardado em f16), mas `id = 127 / amax` (0 se `amax == 0`), `q = round_ties_even(x * id)` (arredonda
/// metade para o par, `_MM_ROUND_NEAREST`) e saturação em int8 (`packs`). Difere da regra `_ref` no `id` (multiplicar por
/// `127/amax` não é o mesmo que por `1/(amax/127)` em f32) e no desempate de metades. `x.len()` múltiplo de 32.
pub fn quantiza_linha_q8_0_cpu(x: &[f32]) -> Res<Vec<u8>> {
    quantiza(x, |blk, out| {
        let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        out[..2].copy_from_slice(&f16::from_f32(d).to_bits().to_le_bytes());
        let id = if amax != 0.0 { 127.0 / amax } else { 0.0 };
        for (j, v) in blk.iter().enumerate() {
            out[2 + j] = (v * id).round_ties_even().clamp(-128.0, 127.0) as i8 as u8;
        }
    })
}

fn quantiza(x: &[f32], mut bloco: impl FnMut(&[f32], &mut [u8])) -> Res<Vec<u8>> {
    let n = bytes_linha_q8_0(x.len())?;
    let mut out = vec![0u8; n];
    for (blk, o) in x.chunks_exact(QK8_0).zip(out.chunks_exact_mut(BYTES_BLOCO_Q8_0)) {
        bloco(blk, o);
    }
    Ok(out)
}

fn confere_par(a: &[u8], b: &[u8]) -> Res<usize> {
    if a.len() != b.len() || a.len() % BYTES_BLOCO_Q8_0 != 0 {
        return Err(erro(format!("linhas Q8_0 com {} e {} bytes (iguais e múltiplos de 34)", a.len(), b.len())));
    }
    Ok(a.len() / BYTES_BLOCO_Q8_0)
}

/// Produto Q8_0 x Q8_0 na ordem da versão AVX2 do `ggml_vec_dot_q8_0_q8_0` (ver a documentação do módulo). Bit a bit igual ao
/// ggml (build x86 com AVX2) para ativações vindas de [`quantiza_linha_q8_0_cpu`]; também cobre pesos com `-128`.
/// Ressalva: com `-128` nos DOIS operandos o AVX2 do ggml (`sign_epi8`/`maddubs`) dá a volta e calcula `-16384` onde esta função
/// calcula `+16384`; o quantizador satura em |q| <= 127, então isso não ocorre com ativações dele. Não use com dois operandos arbitrários.
pub fn dot_q8_0_q8_0(a: &[u8], b: &[u8]) -> Res<f32> {
    let nb = confere_par(a, b)?;
    let mut acc = [0f32; 8];
    for i in 0..nb {
        let (ba, bb) = (&a[i * BYTES_BLOCO_Q8_0..(i + 1) * BYTES_BLOCO_Q8_0], &b[i * BYTES_BLOCO_Q8_0..(i + 1) * BYTES_BLOCO_Q8_0]);
        let d = escala(ba) * escala(bb);
        for (k, lane) in acc.iter_mut().enumerate() {
            let soma: i32 = (0..4).map(|j| (ba[2 + 4 * k + j] as i8 as i32) * (bb[2 + 4 * k + j] as i8 as i32)).sum();
            *lane = d.mul_add(soma as f32, *lane);
        }
    }
    Ok(hsum8(acc))
}

/// Produto Q8_0 x Q8_0 no caminho genérico do ggml (`ggml_vec_dot_q8_0_q8_0_generic`): por bloco a soma inteira dos 32
/// produtos, `sumf += soma * (da * db)`, em sequência e sem fma explícito (o compilador do ggml pode fundir; aqui não). Só para
/// comparar as duas ordens; não é o que o ggml executa em x86 com AVX2.
pub fn dot_q8_0_q8_0_generico(a: &[u8], b: &[u8]) -> Res<f32> {
    let nb = confere_par(a, b)?;
    let mut sumf = 0f32;
    for i in 0..nb {
        let (ba, bb) = (&a[i * BYTES_BLOCO_Q8_0..(i + 1) * BYTES_BLOCO_Q8_0], &b[i * BYTES_BLOCO_Q8_0..(i + 1) * BYTES_BLOCO_Q8_0]);
        let soma: i32 = (0..QK8_0).map(|j| (ba[2 + j] as i8 as i32) * (bb[2 + j] as i8 as i32)).sum();
        sumf += soma as f32 * (escala(ba) * escala(bb));
    }
    Ok(sumf)
}

/// `y = W·x` no modo emulado: quantiza `x` uma vez com [`quantiza_linha_q8_0_cpu`] e faz [`dot_q8_0_q8_0`] por linha, paralelo
/// por linhas. Só para teste e medição (é o caminho do ggml, não o do motor).
pub fn gemv_q8_0_emulado(pool: &Pool, pesos: &[u8], linhas: usize, colunas: usize, x: &[f32], y: &mut [f32]) -> Res<()> {
    let por_linha = confere_gemv(pesos, linhas, colunas, x.len(), y.len())?;
    let xq = quantiza_linha_q8_0_cpu(x)?;
    preenche_linhas(pool, y, &|r| {
        // Os tamanhos já foram conferidos, então `dot_q8_0_q8_0` não falha; 0 só para não usar unwrap.
        dot_q8_0_q8_0(&pesos[r * por_linha..(r + 1) * por_linha], &xq).unwrap_or(0.0)
    });
    Ok(())
}

#[cfg(test)]
mod testes {
    use super::*;

    fn lcg(s: &mut u64) -> u64 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *s >> 33
    }

    fn pesos_aleatorios(linhas: usize, colunas: usize, s: &mut u64) -> Vec<u8> {
        let mut v = Vec::new();
        for _ in 0..linhas * colunas / QK8_0 {
            let d = f16::from_f32(((lcg(s) % 2000) as f32 - 1000.0) * 1e-4);
            v.extend_from_slice(&d.to_bits().to_le_bytes());
            v.extend((0..QK8_0).map(|_| (lcg(s) % 255) as i64 as i8 as u8).map(|b| (b as i8).max(-127) as u8));
        }
        v
    }

    fn ativ(n: usize, s: &mut u64) -> Vec<f32> {
        (0..n).map(|_| ((lcg(s) % 20001) as f32 - 10000.0) * 1e-3).collect()
    }

    #[test]
    fn dequantiza_um_bloco_a_mao() {
        let mut b = f16::from_f32(0.5).to_bits().to_le_bytes().to_vec();
        b.extend((0..32).map(|i| (i as i8 - 16) as u8));
        let v = dequantiza_linha_q8_0(&b, 32).unwrap();
        assert_eq!(v[0], -8.0);
        assert_eq!(v[16], 0.0);
        assert_eq!(v[31], 7.5);
        assert!(dequantiza_linha_q8_0(&b, 31).is_err());
        assert!(dequantiza_linha_q8_0(&b[..33], 32).is_err());
    }

    #[test]
    fn avx2_e_escalar_dao_o_mesmo_bit_a_bit() {
        let mut s = 7;
        for &n in &[32usize, 64, 96, 2048, 4096] {
            let w = pesos_aleatorios(1, n, &mut s);
            let x = ativ(n, &mut s);
            let a = dot_q8_0_f32(&w, &x).unwrap();
            let e = dot_q8_0_f32_escalar(&w, &x);
            assert_eq!(a.to_bits(), e.to_bits(), "n={n}");
        }
    }

    #[test]
    fn dot_f32_confere_com_f64_dos_valores_dequantizados() {
        let mut s = 11;
        let n = 4096;
        let w = pesos_aleatorios(1, n, &mut s);
        let x = ativ(n, &mut s);
        let deq = dequantiza_linha_q8_0(&w, n).unwrap();
        let (ex, abs): (f64, f64) = deq.iter().zip(&x).fold((0.0, 0.0), |(a, b), (&p, &q)| (a + p as f64 * q as f64, b + (p as f64 * q as f64).abs()));
        let got = dot_q8_0_f32(&w, &x).unwrap() as f64;
        assert!((got - ex).abs() <= 1e-5 * abs, "got={got} ex={ex} abs={abs}");
    }

    #[test]
    fn gemv_nao_depende_de_threads_e_bate_com_dot_por_linha() {
        let mut s = 3;
        let (l, c) = (37, 256);
        let w = pesos_aleatorios(l, c, &mut s);
        let x = ativ(c, &mut s);
        let (mut y1, mut y4) = (vec![0f32; l], vec![0f32; l]);
        gemv_q8_0(&Pool::new(1), &w, l, c, &x, &mut y1).unwrap();
        gemv_q8_0(&Pool::new(4), &w, l, c, &x, &mut y4).unwrap();
        let pc = bytes_linha_q8_0(c).unwrap();
        for r in 0..l {
            assert_eq!(y1[r].to_bits(), y4[r].to_bits());
            assert_eq!(y1[r].to_bits(), dot_q8_0_f32(&w[r * pc..(r + 1) * pc], &x).unwrap().to_bits());
        }
        let (mut e1, mut e4) = (vec![0f32; l], vec![0f32; l]);
        gemv_q8_0_emulado(&Pool::new(1), &w, l, c, &x, &mut e1).unwrap();
        gemv_q8_0_emulado(&Pool::new(4), &w, l, c, &x, &mut e4).unwrap();
        assert_eq!(e1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), e4.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    }

    #[test]
    fn tamanhos_errados_dao_erro() {
        let mut s = 5;
        let w = pesos_aleatorios(2, 64, &mut s);
        let x = ativ(64, &mut s);
        let mut y = vec![0f32; 2];
        let p = Pool::new(1);
        assert!(gemv_q8_0(&p, &w, 2, 63, &x[..63], &mut y).is_err(), "colunas não múltiplo de 32");
        assert!(gemv_q8_0(&p, &w[..w.len() - 1], 2, 64, &x, &mut y).is_err());
        assert!(gemv_q8_0(&p, &w, 2, 64, &x[..32], &mut y).is_err());
        assert!(gemv_q8_0(&p, &w, 2, 64, &x, &mut y[..1]).is_err());
        assert!(dot_q8_0_f32(&w[..34], &x).is_err());
        assert!(quantiza_linha_q8_0_cpu(&x[..33]).is_err());
        assert!(dot_q8_0_q8_0(&w[..34], &w[..68]).is_err());
    }

    #[test]
    fn f32_de_bytes_le_os_tres_tipos() {
        let f = [1.5f32, -2.0].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
        assert_eq!(f32_de_bytes(Tipo(0), &f).unwrap(), vec![1.5, -2.0]);
        let h = [1.5f32, -2.0].iter().flat_map(|v| f16::from_f32(*v).to_bits().to_le_bytes()).collect::<Vec<_>>();
        assert_eq!(f32_de_bytes(Tipo(1), &h).unwrap(), vec![1.5, -2.0]);
        let b = [1.5f32, -2.0].iter().flat_map(|v| bf16::from_f32(*v).to_bits().to_le_bytes()).collect::<Vec<_>>();
        assert_eq!(f32_de_bytes(Tipo(30), &b).unwrap(), vec![1.5, -2.0]);
        assert!(f32_de_bytes(Tipo(0), &f[..5]).is_err());
        assert!(f32_de_bytes(Tipo(8), &f).is_err());
    }

    #[test]
    fn quantizacao_ref_e_cpu_diferem_no_desempate() {
        // amax = 127 => d = 1 e id = 1 nas duas regras; 2.5 vira 3 (roundf) na _ref e 2 (para o par) na _cpu.
        let mut x = vec![0f32; 32];
        x[0] = 127.0;
        x[1] = 2.5;
        x[2] = 3.5;
        x[3] = -2.5;
        let r = quantiza_linha_q8_0_ref(&x).unwrap();
        let c = quantiza_linha_q8_0_cpu(&x).unwrap();
        assert_eq!(&r[2..6], &[127, 3, 4, (-3i8) as u8]);
        assert_eq!(&c[2..6], &[127, 2, 4, (-2i8) as u8]);
    }
}
