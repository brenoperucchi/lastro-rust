//! G1c: o Q8_0 do runtime contra o ggml real. As fixtures vêm de `qual-runs/G1C-ORACULO-Q8-20261114/` (geradas por
//! `oraculo.cpp` contra o build CPU de referência do llama.cpp; ver `build.sh` e `SHA256SUMS` lá). Formato no cabeçalho de
//! `oraculo.cpp`.
use moe_rt::pool::Pool;
use moe_rt::quant::*;

const LINHA_GROOT: &[u8] = include_bytes!("../../../qual-runs/G1C-ORACULO-Q8-20261114/fixture-linha-groot.bin");
const SINTETICA: &[u8] = include_bytes!("../../../qual-runs/G1C-ORACULO-Q8-20261114/fixture-sintetica.bin");

struct Caso {
    nome: String,
    n: usize,
    w: Vec<u8>,
    x: Vec<f32>,
    w_deq: Vec<f32>,
    xq_ref: Vec<u8>,
    xq_cpu: Vec<u8>,
    dot_cpu: f32,
    dot_generico: f32,
    dot_cpu_sobre_ref: f32,
    exato: f64,
    soma_abs: f64,
}

struct Leitor<'a>(&'a [u8]);
impl<'a> Leitor<'a> {
    fn pega(&mut self, n: usize) -> &'a [u8] {
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        a
    }
    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.pega(4).try_into().unwrap())
    }
    fn f32(&mut self) -> f32 {
        f32::from_le_bytes(self.pega(4).try_into().unwrap())
    }
    fn f64(&mut self) -> f64 {
        f64::from_le_bytes(self.pega(8).try_into().unwrap())
    }
    fn f32s(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.f32()).collect()
    }
}

fn carrega(bytes: &[u8]) -> (String, Vec<Caso>) {
    let mut l = Leitor(bytes);
    assert_eq!(l.pega(8), b"G1CQ8002", "magia da fixture");
    let nc = l.u32() as usize;
    let tl = l.u32() as usize;
    let id = String::from_utf8(l.pega(tl).to_vec()).unwrap();
    let mut cs = Vec::new();
    for _ in 0..nc {
        let tn = l.pega(1)[0] as usize;
        let nome = String::from_utf8(l.pega(tn).to_vec()).unwrap();
        let n = l.u32() as usize;
        let nb = n / 32 * 34;
        let w = l.pega(nb).to_vec();
        let x = l.f32s(n);
        let w_deq = l.f32s(n);
        let xq_ref = l.pega(nb).to_vec();
        let xq_cpu = l.pega(nb).to_vec();
        let (dot_cpu, dot_generico, dot_cpu_sobre_ref) = (l.f32(), l.f32(), l.f32());
        let (exato, soma_abs) = (l.f64(), l.f64());
        cs.push(Caso { nome, n, w, x, w_deq, xq_ref, xq_cpu, dot_cpu, dot_generico, dot_cpu_sobre_ref, exato, soma_abs });
    }
    assert!(l.0.is_empty(), "sobra na fixture");
    (id, cs)
}

fn fixtures() -> Vec<(String, Vec<u8>)> {
    vec![("sintetica".to_string(), SINTETICA.to_vec()), ("linha-groot".to_string(), LINHA_GROOT.to_vec())]
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn dequantizacao_igual_ao_ggml_bit_a_bit() {
    for (nome, b) in fixtures() {
        let (_, cs) = carrega(&b);
        for c in &cs {
            let d = dequantiza_linha_q8_0(&c.w, c.n).unwrap();
            assert_eq!(bits(&d), bits(&c.w_deq), "{nome}/{} n={}", c.nome, c.n);
        }
    }
}

#[test]
fn quantizacao_da_ativacao_igual_ao_ggml_bit_a_bit() {
    let mut difere = 0;
    for (nome, b) in fixtures() {
        let (_, cs) = carrega(&b);
        for c in &cs {
            assert_eq!(quantiza_linha_q8_0_ref(&c.x).unwrap(), c.xq_ref, "ref {nome}/{} n={}", c.nome, c.n);
            assert_eq!(quantiza_linha_q8_0_cpu(&c.x).unwrap(), c.xq_cpu, "cpu {nome}/{} n={}", c.nome, c.n);
            if c.xq_ref != c.xq_cpu {
                difere += 1;
            }
        }
    }
    eprintln!("casos em que as duas rotas de quantização do ggml diferem: {difere}");
}

#[test]
fn dot_emulado_igual_ao_vec_dot_do_ggml_bit_a_bit() {
    let (mut n_gen_dif, mut max_gen) = (0, 0f64);
    for (nome, b) in fixtures() {
        let (id, cs) = carrega(&b);
        eprintln!("[{nome}] ggml: {id}");
        for c in &cs {
            let d = dot_q8_0_q8_0(&c.w, &c.xq_cpu).unwrap();
            assert_eq!(d.to_bits(), c.dot_cpu.to_bits(), "{nome}/{} n={}: {d} x {}", c.nome, c.n, c.dot_cpu);
            let dr = dot_q8_0_q8_0(&c.w, &c.xq_ref).unwrap();
            assert_eq!(dr.to_bits(), c.dot_cpu_sobre_ref.to_bits(), "(ativação _ref) {nome}/{} n={}", c.nome, c.n);
            // o caminho genérico do ggml: o nosso `_generico` tem de bater com o `ggml_vec_dot_q8_0_q8_0_generic`, mas só a
            // menos de fusão de fma que o compilador do ggml pode ter feito; medimos e registramos.
            let g = dot_q8_0_q8_0_generico(&c.w, &c.xq_cpu).unwrap();
            if g.to_bits() != c.dot_generico.to_bits() {
                n_gen_dif += 1;
                max_gen = max_gen.max((g - c.dot_generico).abs() as f64 / c.soma_abs.max(1e-300));
            }
        }
    }
    eprintln!("dot genérico (nosso) x ggml generic: {n_gen_dif} casos com bits diferentes, erro máx relativo à soma dos |termos| = {max_gen:e}");
}

#[test]
fn ordem_avx2_difere_do_generico_do_ggml_e_isso_esta_medido() {
    let (mut n_dif, mut total, mut max_rel) = (0, 0, 0f64);
    for (_, b) in fixtures() {
        for c in &carrega(&b).1 {
            total += 1;
            if c.dot_cpu.to_bits() != c.dot_generico.to_bits() {
                n_dif += 1;
                max_rel = max_rel.max((c.dot_cpu - c.dot_generico).abs() as f64 / c.soma_abs.max(1e-300));
            }
        }
    }
    eprintln!("ggml vec_dot (AVX2) x ggml generic: {n_dif}/{total} casos com bits diferentes, erro máx relativo à soma dos |termos| = {max_rel:e}");
}

/// O que o motor calcula (ativação F32) contra o produto exato em f64 (pesos dequantizados pelo ggml, ativação f32).
/// Métrica: |got - exato| / soma dos |termos| (não explode no cancelamento) e, informativo, relativa ao |exato|.
#[test]
fn dot_f32_do_motor_contra_f64_exato() {
    let mut pior = (0f64, String::new());
    let mut pior_rel_exato = 0f64;
    for (nome, b) in fixtures() {
        for c in &carrega(&b).1 {
            let got = dot_q8_0_f32(&c.w, &c.x).unwrap() as f64;
            assert!(got.is_finite(), "{nome}/{} n={}: {got}", c.nome, c.n);
            let rel = if c.soma_abs == 0.0 { got.abs() } else { (got - c.exato).abs() / c.soma_abs };
            if rel > pior.0 {
                pior = (rel, format!("{nome}/{} n={}", c.nome, c.n));
            }
            if c.exato != 0.0 {
                pior_rel_exato = pior_rel_exato.max((got - c.exato).abs() / c.exato.abs());
            }
        }
    }
    eprintln!("dot_q8_0_f32 x f64: erro máx |got-exato|/soma|termos| = {:e} em {}; relativo ao |exato| (só exato != 0) = {:e}", pior.0, pior.1, pior_rel_exato);
    // limite: ~ n * 2^-24 no pior caso teórico (n = 4096 => 2.4e-4); a ordem em 8 pistas fica muito abaixo disso.
    assert!(pior.0 <= 1e-6, "erro {:e} em {}", pior.0, pior.1);
}

#[test]
fn gemv_e_gemv_emulado_sobre_a_fixture_empilhada() {
    // empilha as linhas de mesmo n da fixture sintética numa matriz e confere gemv contra o dot por linha / vec_dot do ggml
    let (_, cs) = carrega(SINTETICA);
    let pool = Pool::new(3);
    for n in [64usize, 2048, 4096] {
        // todas as linhas de pesos com esse n multiplicadas pelo MESMO x (o do primeiro caso "normal")
        let x = cs.iter().find(|c| c.n == n && c.nome == "normal").unwrap().x.clone();
        let linhas: Vec<&Caso> = cs.iter().filter(|c| c.n == n).collect();
        let w: Vec<u8> = linhas.iter().flat_map(|c| c.w.iter().copied()).collect();
        let mut y = vec![0f32; linhas.len()];
        gemv_q8_0(&pool, &w, linhas.len(), n, &x, &mut y).unwrap();
        let mut ye = vec![0f32; linhas.len()];
        gemv_q8_0_emulado(&pool, &w, linhas.len(), n, &x, &mut ye).unwrap();
        let xq = quantiza_linha_q8_0_cpu(&x).unwrap();
        for (i, c) in linhas.iter().enumerate() {
            assert_eq!(y[i].to_bits(), dot_q8_0_f32(&c.w, &x).unwrap().to_bits());
            assert_eq!(ye[i].to_bits(), dot_q8_0_q8_0(&c.w, &xq).unwrap().to_bits());
        }
    }
}

/// Informativo: a diferença entre o caminho do motor (ativação F32) e o do ggml (ativação requantizada), por caso, relativa à
/// soma dos |termos|. É a parcela "requantização" da tolerância do G2 (aqui só no produto isolado).
#[test]
fn efeito_da_requantizacao_do_motor_x_ggml_medido() {
    let mut pior = (0f64, String::new());
    for (nome, b) in fixtures() {
        for c in &carrega(&b).1 {
            if c.soma_abs == 0.0 {
                continue;
            }
            let rel = (dot_q8_0_f32(&c.w, &c.x).unwrap() as f64 - c.dot_cpu as f64).abs() / c.soma_abs;
            if rel > pior.0 {
                pior = (rel, format!("{nome}/{} n={}", c.nome, c.n));
            }
        }
    }
    eprintln!("motor (F32) x ggml vec_dot: erro máx |diff|/soma|termos| = {:e} em {}", pior.0, pior.1);
    assert!(pior.0.is_finite());
}
