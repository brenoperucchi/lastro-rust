//! Roteamento do MoE (softmax, top-k, normalização) escrito como laço sequencial, operação por operação, para virar o kernel PTX
//! da GPU com o mesmo resultado bit a bit de `moe_gpu::decide`. Usa `portable_exp::exp_f32` no lugar de `f32::exp`.
use crate::portable_exp::exp_f32;

/// Saída: probabilidades `[n]`, ids `[k]` (decrescente; empate = menor índice) e pesos normalizados `[k]`.
pub struct Route { pub probs: Vec<f32>, pub ids: Vec<u32>, pub weights: Vec<f32> }

/// Pré-condição: `logits` finitos, `1 <= k <= n`. (A checagem de finitude fica de fora: no kernel ela vira contador.)
pub fn route(logits: &[f32], k: usize) -> Route {
    let n = logits.len();
    // 1. máximo: dobra da esquerda, começando em -inf, com f32::max
    let mut mx = f32::NEG_INFINITY;
    for i in 0..n { mx = mx.max(logits[i]); }
    // 2. exp e soma em f64, na ordem dos índices
    let mut probs = vec![0f32; n];
    let mut sum = 0f64;
    for i in 0..n {
        let e = exp_f32(logits[i] - mx);
        probs[i] = e;
        sum = sum + (e as f64);
    }
    // 3. inverso em f64, convertido para f32; multiplicação em f32
    let inv = (1.0f64 / sum) as f32;
    for i in 0..n { probs[i] = probs[i] * inv; }
    // 4. top-k por k passadas: em cada uma, o maior ainda não escolhido; empate = menor índice (comparação estrita, índices crescentes)
    let mut taken = vec![false; n];
    let mut ids = vec![0u32; k];
    for j in 0..k {
        let mut best = usize::MAX;
        for i in 0..n {
            if taken[i] { continue; }
            if best == usize::MAX || probs[i] > probs[best] { best = i; }
        }
        taken[best] = true;
        ids[j] = best as u32;
    }
    // 5. soma dos k pesos em f32, na ordem de ids, começando em -0.0 (como `Iterator::sum` de f32); piso 6.103515625e-5; divisão IEEE
    let mut s = -0.0f32;
    for j in 0..k { s = s + probs[ids[j] as usize]; }
    let s = s.max(6.103515625e-5);
    let weights = (0..k).map(|j| probs[ids[j] as usize] / s).collect();
    Route { probs, ids, weights }
}

/// Gerador xorshift 64 dobrado, a mesma sequência dos testes.
struct XorShift64(u64);
impl XorShift64 {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    fn f32_range(&mut self) -> f32 {
        let r = self.next();
        ((r >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

/// Vetores de validação: 20 000 do `random_groot`, todos os de `ties` (20 000 + 3 fixos), 200 do `small_shapes`
/// e os de `extreme` (2 000). Cada par é `(logits, k)`.
pub fn test_vectors() -> Vec<(Vec<f32>, usize)> {
    let mut out = Vec::new();
    // random_groot: 20 000 do sorteio com as 4 escalas, na ordem do teste
    let scales = [0.5f32, 4.0, 16.0, 40.0];
    let mut rng = XorShift64(0x9E3779B97F4A7C15);
    for i in 0..20_000usize {
        let escala = scales[i % scales.len()];
        let mut logits = vec![0f32; 128];
        for v in logits.iter_mut() { *v = rng.f32_range() * escala; }
        out.push((logits, 8));
    }
    // ties: 20 000 sorteados + 3 fixos
    let valores = [-2.0f32, -0.5, 0.0, 0.25, 1.0, 3.0];
    let mut rng = XorShift64(0x1B8735930C6EF22C);
    for _ in 0..20_000usize {
        let mut logits = vec![0f32; 128];
        for v in logits.iter_mut() { *v = valores[(rng.next() % 6) as usize]; }
        out.push((logits, 8));
    }
    out.push((vec![0.0f32; 128], 8));
    out.push((vec![-7.5f32; 128], 8));
    let mut fixo = vec![-100.0f32; 128];
    fixo[5] = 5.0;
    out.push((fixo, 8));
    // small_shapes: os primeiros 200 vetores gerados na ordem do teste (n = 1, k = 1)
    let mut rng = XorShift64(0xC0FFEE123456789);
    let mut count = 0usize;
    'outer: for n in 1usize..=16 {
        for k in 1..=n {
            for _ in 0..500usize {
                let mut logits = vec![0f32; n];
                for v in logits.iter_mut() { *v = rng.f32_range(); }
                out.push((logits, k));
                count += 1;
                if count == 200 { break 'outer; }
            }
        }
    }
    // extreme: 2 000
    let mut rng = XorShift64(0xDEADBEEFCAFEF00D);
    for _ in 0..2_000usize {
        let mut logits = vec![0f32; 128];
        for v in logits.iter_mut() { *v = rng.f32_range() * 120.0; }
        out.push((logits, 8));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn same(logits: &[f32], k: usize, context: &str) {
        let want = crate::moe_gpu::decide(logits, k).unwrap();
        let got = route(logits, k);
        assert_eq!(want.probs().len(), got.probs.len(), "len probs {context}");
        for i in 0..want.probs().len() {
            assert_eq!(want.probs()[i].to_bits(), got.probs[i].to_bits(), "probs[{i}] {context}: want={:e} ({:#010x}) got={:e} ({:#010x})", want.probs()[i], want.probs()[i].to_bits(), got.probs[i], got.probs[i].to_bits());
        }
        assert_eq!(want.ids().len(), got.ids.len(), "len ids {context}");
        for j in 0..want.ids().len() {
            assert_eq!(want.ids()[j] as u32, got.ids[j], "ids[{j}] {context}: want={} got={}", want.ids()[j], got.ids[j]);
        }
        assert_eq!(want.pesos().len(), got.weights.len(), "len pesos {context}");
        for j in 0..want.pesos().len() {
            assert_eq!(want.pesos()[j].to_bits(), got.weights[j].to_bits(), "weights[{j}] {context}: want={:e} ({:#010x}) got={:e} ({:#010x})", want.pesos()[j], want.pesos()[j].to_bits(), got.weights[j], got.weights[j].to_bits());
        }
    }

    #[test]
    #[ignore]
    fn random_groot() {
        let scales = [0.5f32, 4.0, 16.0, 40.0];
        let mut rng = XorShift64(0x9E3779B97F4A7C15);
        for i in 0..200_000usize {
            let escala = scales[i % scales.len()];
            let mut logits = vec![0f32; 128];
            for v in logits.iter_mut() { *v = rng.f32_range() * escala; }
            same(&logits, 8, &format!("random_groot vetor {i} (escala {escala})"));
        }
    }

    #[test]
    fn ties() {
        let valores = [-2.0f32, -0.5, 0.0, 0.25, 1.0, 3.0];
        let mut rng = XorShift64(0x1B8735930C6EF22C);
        for i in 0..20_000usize {
            let mut logits = vec![0f32; 128];
            for v in logits.iter_mut() { *v = valores[(rng.next() % 6) as usize]; }
            same(&logits, 8, &format!("ties vetor {i}"));
        }
        // casos fixos
        let todos_zero = vec![0.0f32; 128];
        same(&todos_zero, 8, "ties fixo todos 0");
        let todos_neg = vec![-7.5f32; 128];
        same(&todos_neg, 8, "ties fixo todos -7.5");
        let mut fixo = vec![-100.0f32; 128];
        fixo[5] = 5.0;
        same(&fixo, 8, "ties fixo um 5.0 e resto -100");
    }

    #[test]
    fn small_shapes() {
        let mut rng = XorShift64(0xC0FFEE123456789);
        for n in 1usize..=16 {
            for k in 1..=n {
                for i in 0..500usize {
                    let mut logits = vec![0f32; n];
                    for v in logits.iter_mut() { *v = rng.f32_range(); }
                    same(&logits, k, &format!("small_shapes n={n} k={k} vetor {i}"));
                }
            }
        }
    }

    #[test]
    fn extreme() {
        let mut rng = XorShift64(0xDEADBEEFCAFEF00D);
        for i in 0..2_000usize {
            let mut logits = vec![0f32; 128];
            for v in logits.iter_mut() { *v = rng.f32_range() * 120.0; }
            same(&logits, 8, &format!("extreme vetor {i}"));
        }
    }
}
