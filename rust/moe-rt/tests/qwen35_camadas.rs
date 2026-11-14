//! G2a: o bloco de uma camada do Groot (`moe_rt::qwen35`) contra os dumps por operador do llama.cpp em CPU (prompt p1 do G1: prefill de
//! 5 tokens e 4 passos de decode). A ENTRADA de cada camada vem do dump (`model.input_embed` ou o `l_out` da camada anterior), então o
//! erro medido é o de UMA camada, sem acúmulo entre camadas; o estado recorrente (GDN) e o KV cache, esses sim, acumulam entre os 5 passos.
//!
//! Variáveis: `GROOT_GGUF` (o modelo) e `G1_DUMP_P1` (a pasta do dump do p1; padrão `$TMPDIR/g1-p1`). Sem elas o teste se declara
//! ignorado; `LASTRO_EXIGE_MODELOS=1` transforma isso em falha. `LASTRO_G2A_SAIDA=<arquivo>` grava a tabela dos erros máximos (TSV).
//!
//! NÃO há critério de aprovação numérico (ainda não existe `criterio.txt`): os testes registram erro absoluto máximo, erro relativo
//! máximo ao maior valor do tensor de referência e erro relativo em L2. Só falham por NaN/Inf, por conjunto de experts diferente do
//! dump, por erro de formato, ou por `SANIDADE` (um teto grosseiro de L2 relativo, que pega algoritmo errado, não define tolerância).
use moe_rt::gguf::{ConjuntoGguf, ParamsQwen35Moe};
use moe_rt::pool::Pool;
use moe_rt::qwen35::{Camada, Estado, Traco};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::PathBuf;

const SANIDADE: f64 = 0.05;
const D: usize = 2048;

type Tab = BTreeMap<String, (f64, f64, f64, usize)>;

fn exige() -> bool {
    std::env::var("LASTRO_EXIGE_MODELOS").as_deref() == Ok("1")
}

fn insumos() -> Option<(ConjuntoGguf, ParamsQwen35Moe, PathBuf)> {
    let g = std::env::var_os("GROOT_GGUF").map(PathBuf::from).filter(|p| p.exists());
    let dump = std::env::var_os("G1_DUMP_P1")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("TMPDIR").map(|t| PathBuf::from(t).join("g1-p1")))
        .filter(|p| p.join("ids.txt").exists());
    assert!((g.is_some() && dump.is_some()) || !exige(), "LASTRO_EXIGE_MODELOS=1 e GROOT_GGUF ou a pasta do dump ausentes");
    match (g, dump) {
        (Some(g), Some(d)) => {
            let c = ConjuntoGguf::abrir(&g).expect("abrir o Groot");
            let p = ParamsQwen35Moe::de_conjunto(&c).expect("parâmetros do qwen35moe");
            Some((c, p, d))
        }
        _ => {
            eprintln!("IGNORADO: GROOT_GGUF ou o dump do p1 ausente");
            None
        }
    }
}

/// Lê um tensor do dump pelos `ne`/`nb` do `.shape` (vistas não contíguas incluídas): lista plana `i0 + ne0*(i1 + ne1*(i2 + ne2*i3))`.
fn le_dump(dir: &std::path::Path, nome: &str) -> Result<(Vec<usize>, Vec<f32>), String> {
    let shape = std::fs::read_to_string(dir.join(format!("{nome}.shape"))).map_err(|e| format!("{nome}.shape: {e}"))?;
    let campo = |k: &str| -> Result<String, String> {
        shape.split_whitespace().find_map(|t| t.strip_prefix(k)).map(|s| s.to_string()).ok_or_else(|| format!("{nome}: campo {k} ausente"))
    };
    let tipo = campo("type=")?;
    let nums = |s: String| -> Result<Vec<usize>, String> { s.split(',').map(|v| v.parse::<usize>().map_err(|e| format!("{nome}: {e}"))).collect() };
    let ne = nums(campo("ne=")?)?;
    let nb = nums(campo("nb=")?)?;
    if ne.len() != 4 || nb.len() != 4 || (tipo != "f32" && tipo != "i32") {
        return Err(format!("{nome}: descritor inesperado ({shape})"));
    }
    let raw = std::fs::read(dir.join(format!("{nome}.raw"))).map_err(|e| format!("{nome}.raw: {e}"))?;
    let mut out = Vec::with_capacity(ne.iter().product());
    for i3 in 0..ne[3] {
        for i2 in 0..ne[2] {
            for i1 in 0..ne[1] {
                for i0 in 0..ne[0] {
                    let o = i0 * nb[0] + i1 * nb[1] + i2 * nb[2] + i3 * nb[3];
                    let b: [u8; 4] = raw.get(o..o + 4).ok_or_else(|| format!("{nome}: leitura fora do arquivo"))?.try_into().unwrap();
                    out.push(if tipo == "f32" { f32::from_le_bytes(b) } else { i32::from_le_bytes(b) as f32 });
                }
            }
        }
    }
    Ok((ne, out))
}

fn dump(dir: &std::path::Path, nome: &str) -> (Vec<usize>, Vec<f32>) {
    le_dump(dir, nome).unwrap_or_else(|e| panic!("{e}"))
}

/// (abs máximo, relativo ao maior |ref|, L2 relativo).
fn erros(a: &[f32], r: &[f32]) -> (f64, f64, f64) {
    assert_eq!(a.len(), r.len(), "tamanhos diferentes");
    let (mut mx, mut rmax, mut num, mut den) = (0f64, 0f64, 0f64, 0f64);
    for (i, (&x, &y)) in a.iter().zip(r).enumerate() {
        assert!(x.is_finite(), "NaN/Inf na saída do motor (índice {i})");
        assert!(y.is_finite(), "NaN/Inf na referência (índice {i})");
        let dlt = (x as f64 - y as f64).abs();
        mx = mx.max(dlt);
        rmax = rmax.max((y as f64).abs());
        num += dlt * dlt;
        den += (y as f64) * (y as f64);
    }
    (mx, if rmax > 0.0 { mx / rmax } else { mx }, if den > 0.0 { (num / den).sqrt() } else { num.sqrt() })
}

fn anota(t: &mut Tab, il: u32, op: &str, a: &[f32], r: &[f32]) {
    let (abs, rel, l2) = erros(a, r);
    // categoria explícita: saída total da FFN num token cujo conjunto de experts trocou em quase-empate; medida e registrada, sem o
    // teto de sanidade (um expert diferente muda a saída por construção); NaN/Inf continuam reprovando em `erros`
    let sem_teto = op.contains("conjunto trocado");
    assert!(sem_teto || l2 < SANIDADE, "camada {il} {op}: L2 relativo {l2} acima do teto de sanidade {SANIDADE} (abs {abs}, rel {rel})");
    let e = t.entry(format!("{il}\t{op}")).or_insert((0.0, 0.0, 0.0, 0));
    e.0 = e.0.max(abs);
    e.1 = e.1.max(rel);
    e.2 = e.2.max(l2);
    e.3 += 1;
}

fn imprime_tabela(titulo: &str, t: &Tab) {
    eprintln!("== {titulo}: camada\toperador\tabs_max\trel_max(/max|ref|)\tl2_rel_max\tn");
    let mut txt = String::new();
    for (k, (a, r, l, n)) in t.iter() {
        let linha = format!("{k}\t{a:.3e}\t{r:.3e}\t{l:.3e}\t{n}\n");
        eprint!("{linha}");
        txt.push_str(&linha);
    }
    if let Some(p) = std::env::var_os("LASTRO_G2A_SAIDA") {
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(p).expect("abrir saída");
        writeln!(f, "# {titulo}").unwrap();
        f.write_all(txt.as_bytes()).unwrap();
    }
}

fn pega<'a>(tr: &'a Traco, nome: &str) -> &'a [f32] {
    &tr.iter().find(|(n, _)| *n == nome).unwrap_or_else(|| panic!("traço sem {nome}")).1
}

/// Entrada da camada `il` no passo `s`: o embedding dos tokens (camada 0) ou o `l_out` da anterior. Devolve (n_tokens, valores).
fn entrada(dir: &std::path::Path, s: usize, il: u32) -> (usize, Vec<f32>) {
    let nome = if il == 0 { format!("s{s}-model.input_embed") } else { format!("s{s}-l_out-{}", il - 1) };
    let (ne, v) = dump(dir, &nome);
    assert_eq!(ne[0], D);
    (ne[1], v)
}

/// Ids da diferença simétrica entre os dois conjuntos (ordenados) e, entre eles, os que ficam a 2e-4 ou mais da fronteira
/// (média do 8o e do 9o) na probabilidade do roteador. Regra provisória do G2a, não é tolerância final.
fn troca_longe_da_fronteira(probs: &[f32], a: &[i64], b: &[i64]) -> (Vec<i64>, Vec<(i64, f64)>) {
    let mut ord: Vec<f32> = probs.to_vec();
    ord.sort_by(|x, y| y.partial_cmp(x).unwrap());
    let fronteira = ((ord[7] + ord[8]) / 2.0) as f64;
    let troca: Vec<i64> = a.iter().filter(|i| !b.contains(i)).chain(b.iter().filter(|i| !a.contains(i))).copied().collect();
    let longe = troca.iter().map(|&i| (i, (probs[i as usize] as f64 - fronteira).abs())).filter(|&(_, d)| d >= 2e-4).collect();
    (troca, longe)
}

#[test]
fn nan_e_inf_reprovam_na_saida_e_na_referencia_inclusive_sem_teto() {
    for ruim in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for (a, r) in [([1.0f32], [ruim]), ([ruim], [1.0f32])] {
            let mut t = Tab::new();
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| anota(&mut t, 0, "ffn_out(conjunto trocado)", &a, &r)));
            assert!(res.is_err(), "deveria reprovar com {ruim}");
        }
    }
    // erro grande mas finito na categoria sem teto continua permitido e medido
    let mut t = Tab::new();
    anota(&mut t, 0, "ffn_out(conjunto trocado)", &[1.0], &[10.0]);
    assert_eq!(t.len(), 1);
}

#[test]
fn quase_empate_so_vale_para_ids_trocados_na_fronteira() {
    let mut probs = vec![0.0f32; 128];
    for (i, p) in [0.24, 0.2, 0.1, 0.08, 0.07, 0.06, 0.05, 0.04004, 0.04].iter().enumerate() {
        probs[i] = *p;
    }
    // troca entre o 8o (id 7) e o 9o (id 8): na fronteira, aceita
    let (_, longe) = troca_longe_da_fronteira(&probs, &[0, 1, 2, 3, 4, 5, 6, 7], &[0, 1, 2, 3, 4, 5, 6, 8]);
    assert!(longe.is_empty());
    // margem 8o-9o minúscula, mas a troca tira o 1o colocado e põe um id de probabilidade zero: reprova
    let (_, longe) = troca_longe_da_fronteira(&probs, &[0, 1, 2, 3, 4, 5, 6, 7], &[127, 1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(longe.iter().map(|x| x.0).collect::<Vec<_>>(), vec![0, 127]);
}

/// Compara o que o dump tem de FFN (topk, pesos, shared expert, saída) para o token `t` do passo `s`.
fn compara_ffn(tab: &mut Tab, emulado: bool, dir: &std::path::Path, il: u32, s: usize, t: usize, ntok: usize, tr: &Traco, relata_empate: &mut Vec<String>) {
    let (_, topk) = dump(dir, &format!("s{s}-ffn_moe_topk-{il}"));
    let meus = pega(tr, "ffn_moe_topk");
    let ref_ids: Vec<f32> = topk[t * 8..(t + 1) * 8].to_vec();
    let mut a: Vec<i64> = meus.iter().map(|&v| v as i64).collect();
    let mut b: Vec<i64> = ref_ids.iter().map(|&v| v as i64).collect();
    let ordem_igual = a == b;
    a.sort();
    b.sort();
    let probs = pega(tr, "lastro.ffn_moe_probs");
    let mut ord: Vec<f32> = probs.to_vec();
    ord.sort_by(|x, y| y.partial_cmp(x).unwrap());
    let margem_8_9 = (ord[7] - ord[8]) as f64;
    let mut conjunto_trocado = false;
    if a != b {
        let m = format!("camada {il} passo {s} token {t}: CONJUNTO diferente (meu {:?} contra {:?}; margem 8o-9o minha {margem_8_9:.3e})", pega(tr, "ffn_moe_topk"), ref_ids);
        // regra provisória (NÃO é tolerância final): só os ids da diferença simétrica contam, e cada um tem de ter, na probabilidade
        // do MEU roteador, distância à fronteira (média do 8o e 9o) menor que 2e-4; fora disso, ou no modo emulado, reprova.
        let (troca, longe) = troca_longe_da_fronteira(probs, &a, &b);
        assert!(!emulado && longe.is_empty(), "{m}; ids trocados longe da fronteira: {longe:?}");
        relata_empate.push(format!("DIVERGENCIA-QUASE-EMPATE {m}; ids trocados {troca:?}"));
        conjunto_trocado = true;
    } else if !ordem_igual {
        relata_empate.push(format!("camada {il} passo {s} token {t}: mesmo conjunto, ORDEM diferente (meu {:?} contra {:?})", pega(tr, "ffn_moe_topk"), ref_ids));
    } else if margem_8_9 < 1e-4 {
        relata_empate.push(format!("camada {il} passo {s} token {t}: ids iguais, mas quase-empate na fronteira (margem 8o-9o {margem_8_9:.3e})"));
    }
    // pesos: o dump é por posição do top-k; comparo na ordem do dump quando o conjunto é igual
    if !conjunto_trocado {
    let pos_de = |id: i64| meus.iter().position(|&v| v as i64 == id).unwrap();
    for (nome, dumpn) in [("ffn_moe_weights", "ffn_moe_weights"), ("ffn_moe_weights_norm", "ffn_moe_weights_norm")] {
        let (_, w) = dump(dir, &format!("s{s}-{dumpn}-{il}"));
        let m = pega(tr, nome);
        let r: Vec<f32> = w[t * 8..(t + 1) * 8].to_vec();
        let alinhado: Vec<f32> = ref_ids.iter().map(|&id| m[pos_de(id as i64)]).collect();
        anota(tab, il, nome, &alinhado, &r);
    }
    }
    // o shared expert não depende do top-k: medido sempre. A saída total após uma troca legítima tem categoria própria.
    for (nome, tam) in [("ffn_shexp_gated", D), ("ffn_out", D)] {
        let (_, v) = dump(dir, &format!("s{s}-{nome}-{il}"));
        assert_eq!(v.len(), ntok * tam);
        let chave = if conjunto_trocado && nome == "ffn_out" { "ffn_out(conjunto trocado)" } else { nome };
        anota(tab, il, chave, pega(tr, nome), &v[t * tam..(t + 1) * tam]);
    }
}

/// Roda a camada `il` nos 5 passos do p1 e compara todos os operadores despejados.
fn camada_contra_dump(il: u32, emulado: bool) {
    let Some((c, p, dir)) = insumos() else { return };
    let mut cam = Camada::carrega(&c, &p, il).expect("carregar a camada");
    cam.usa_modo_emulado(emulado);
    let mut tab = Tab::new();
    let pool = Pool::new(4);
    let mut est = Estado::novo(&cam);
    let mut avisos = Vec::new();
    let mut pos = 0usize;
    for s in 0..5usize {
        let (ntok, ent) = entrada(&dir, s, il);
        // modo emulado: a referência processou `ntok` tokens juntos (5 no prefill, 1 nos decodes); o tinyBLAS só entra com n >= 2
        cam.usa_lote_emulado(ntok);
        let mut ultimo: Option<Traco> = None;
        for t in 0..ntok {
            let mut x = ent[t * D..(t + 1) * D].to_vec();
            let mut tr: Traco = Vec::new();
            cam.forward_token_traco(&pool, &mut est, &mut x, pos, &mut tr).expect("forward_token");
            pos += 1;
            let ref_de = |nome: &str, tam: usize| -> Vec<f32> {
                let (_, v) = dump(&dir, &format!("s{s}-{nome}-{il}"));
                assert_eq!(v.len(), ntok * tam, "{nome}: tamanho do dump");
                v[t * tam..(t + 1) * tam].to_vec()
            };
            for nome in ["attn_norm", "attn_residual", "attn_post_norm", "l_out"] {
                anota(&mut tab, il, nome, pega(&tr, nome), &ref_de(nome, D));
            }
            if cam.eh_recorrente() {
                anota(&mut tab, il, "attn_output(gdn cru)", pega(&tr, "attn_output"), &ref_de("attn_output", 4096));
                anota(&mut tab, il, "linear_attn_out", pega(&tr, "linear_attn_out"), &ref_de("linear_attn_out", D));
            } else {
                anota(&mut tab, il, "attn_output(apos wo)", pega(&tr, "attn_output"), &ref_de("attn_output", D));
            }
            compara_ffn(&mut tab, emulado, &dir, il, s, t, ntok, &tr, &mut avisos);
            ultimo = Some(tr);
        }
        if cam.eh_recorrente() {
            // o dump traz o estado depois do último token do passo
            let tr = ultimo.as_ref().unwrap();
            let (_, ns) = dump(&dir, &format!("s{s}-new_state-{il}"));
            anota(&mut tab, il, "new_state", pega(tr, "new_state"), &ns);
            let (_, cs) = dump(&dir, &format!("s{s}-conv_state_last-{il}"));
            anota(&mut tab, il, "conv_state_last", pega(tr, "conv_state_last"), &cs);
        }
    }
    for a in &avisos {
        eprintln!("AVISO {a}");
    }
    imprime_tabela(&format!("camada {il} ({})", if emulado { "ativacao Q8_0 emulada como o ggml" } else { "ativacao F32, caminho do motor" }), &tab);
}

#[test]
fn camada_0_gdn_contra_o_dump() {
    camada_contra_dump(0, false);
}

#[test]
fn camada_0_gdn_contra_o_dump_emulado() {
    camada_contra_dump(0, true);
}

#[test]
fn camada_3_atencao_contra_o_dump() {
    camada_contra_dump(3, false);
}

#[test]
fn camada_3_atencao_contra_o_dump_emulado() {
    camada_contra_dump(3, true);
}

#[test]
fn camada_20_gdn_contra_o_dump() {
    camada_contra_dump(20, false);
}

#[test]
fn camada_20_gdn_contra_o_dump_emulado() {
    camada_contra_dump(20, true);
}

/// MoE isolada: a FFN (`ffn`) alimentada com o `attn_post_norm` do dump, em camadas de tipos diferentes (11 é de atenção e a 39 é
/// a última, que no prefill só tem o último token).
#[test]
fn moe_isolada_contra_o_dump() {
    let Some((c, p, dir)) = insumos() else { return };
    let pool = Pool::new(4);
    let mut avisos = Vec::new();
    let mut tab = Tab::new();
    for il in [11u32, 39] {
        let cam = Camada::carrega(&c, &p, il).expect("carregar a camada");
        for s in 0..5usize {
            let (ne, ent) = dump(&dir, &format!("s{s}-attn_post_norm-{il}"));
            let ntok = ne[1];
            for t in 0..ntok {
                let mut tr: Traco = Vec::new();
                let out = cam.ffn(&pool, &ent[t * D..(t + 1) * D], Some(&mut tr)).expect("ffn");
                assert_eq!(out.len(), D);
                compara_ffn(&mut tab, false, &dir, il, s, t, ntok, &tr, &mut avisos);
            }
        }
    }
    for a in &avisos {
        eprintln!("AVISO {a}");
    }
    imprime_tabela("MoE isolada (camadas 11 e 39)", &tab);
}

/// O resultado do token N não depende de como a sequência foi fatiada, nem do número de threads; `reset` dá o mesmo que estado novo.
fn continuidade(il: u32) {
    let Some((c, p, dir)) = insumos() else { return };
    let cam = Camada::carrega(&c, &p, il).expect("carregar a camada");
    let (ntok, ent) = entrada(&dir, 0, il);
    assert_eq!(ntok, 5);
    let pool4 = Pool::new(4);
    let pool1 = Pool::new(1);
    let roda = |pool: &Pool, est: &mut Estado, cortes: &[usize]| -> Vec<f32> {
        let mut xs = ent.clone();
        let mut ini = 0;
        for &n in cortes {
            cam.forward_seq(pool, est, &mut xs[ini * D..(ini + n) * D], ini).expect("forward_seq");
            ini += n;
        }
        assert_eq!(ini, 5);
        xs
    };
    let mut e0 = Estado::novo(&cam);
    let inteira = roda(&pool4, &mut e0, &[5]);
    assert!(inteira.iter().all(|v| v.is_finite()));
    let estado_final = e0.clone();
    for cortes in [&[2usize, 3][..], &[1, 1, 1, 1, 1], &[4, 1]] {
        let mut e = Estado::novo(&cam);
        let r = roda(&pool4, &mut e, cortes);
        assert_eq!(r, inteira, "fatiamento {cortes:?} mudou o resultado (camada {il})");
        assert_eq!(e, estado_final, "fatiamento {cortes:?} mudou o estado final (camada {il})");
    }
    // outro número de threads
    let mut e = Estado::novo(&cam);
    assert_eq!(roda(&pool1, &mut e, &[5]), inteira, "1 thread contra 4 (camada {il})");
    // reset: usa o estado já gasto e volta ao novo
    e0.reset();
    assert_eq!(e0, Estado::novo(&cam), "reset difere de estado novo (camada {il})");
    assert_eq!(roda(&pool4, &mut e0, &[5]), inteira, "depois do reset (camada {il})");
    // clone no meio da sequência continua igual ao original
    let mut a = Estado::novo(&cam);
    let _ = roda(&pool4, &mut a, &[5]);
    let mut b = a.clone();
    let mut x1 = vec![0.01f32; D];
    let mut x2 = x1.clone();
    cam.forward_token(&pool4, &mut a, &mut x1, 5).expect("token 6 no original");
    cam.forward_token(&pool4, &mut b, &mut x2, 5).expect("token 6 no clone");
    assert_eq!(x1, x2, "clone do estado divergiu (camada {il})");
    eprintln!("continuidade camada {il}: ok (fatiamentos [2,3], [1x5], [4,1], 1 thread, reset, clone)");
}

#[test]
fn continuidade_camada_0_gdn() {
    continuidade(0);
}

#[test]
fn continuidade_camada_3_atencao() {
    continuidade(3);
}

/// Erros de entrada voltam como `Err`, nunca como pânico.
#[test]
fn entradas_ruins_dao_erro() {
    let Some((c, p, dir)) = insumos() else { return };
    assert!(Camada::carrega(&c, &p, 40).is_err(), "a camada MTP não é do tronco");
    assert!(Camada::carrega(&c, &p, 99).is_err());
    let cam = Camada::carrega(&c, &p, 3).expect("carregar a camada");
    let pool = Pool::new(2);
    let mut est = Estado::novo(&cam);
    let mut curto = vec![0f32; 7];
    assert!(cam.forward_token(&pool, &mut est, &mut curto, 0).is_err());
    let (_, ent) = dump(&dir, "s0-l_out-2");
    let mut x = ent[..D].to_vec();
    assert!(cam.forward_token(&pool, &mut est, &mut x, 3).is_err(), "posição fora do KV cache deve dar erro");
    assert_eq!(est.posicoes(), 0, "erro de posição não pode mexer no estado");
    let mut nan = ent[..D].to_vec();
    nan[5] = f32::NAN;
    assert!(cam.forward_token(&pool, &mut est, &mut nan, 0).is_err(), "NaN na entrada deve dar erro");
    let mut gdn_est = Estado::novo(&Camada::carrega(&c, &p, 0).expect("camada 0"));
    assert!(cam.forward_token(&pool, &mut gdn_est, &mut x, 0).is_err(), "estado de outro tipo deve dar erro");
}
