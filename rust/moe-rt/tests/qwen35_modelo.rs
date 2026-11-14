//! G2b: o modelo completo do Groot em CPU (`moe_rt::qwen35_modelo`) contra o dump do p1 do llama.cpp (prefill de 5 tokens e 4 passos de
//! decode). O p1 é caso de DESENVOLVIMENTO/calibração; p2 e p3 são casos finais reservados e este arquivo não os usa.
//!
//! Diferente do G2a, aqui a entrada de cada camada é a SAÍDA da camada anterior do próprio motor, então o erro acumula ao longo das 40
//! camadas. Nos passos 1 a 4 alimenta-se o token que o llama.cpp escolheu, não o do motor.
//!
//! Variáveis: `GROOT_GGUF` e `G1_DUMP_P1` (padrão `$TMPDIR/g1-p1`). Sem elas os testes se declaram ignorados; `LASTRO_EXIGE_MODELOS=1`
//! transforma isso em falha. `LASTRO_G2B_SAIDA=<arquivo>` grava a tabela de erros (TSV). `LASTRO_G2B_THREADS` muda o `Pool`.
//!
//! NÃO há critério numérico (não existe `criterio.txt`): os testes registram erros e só reprovam por NaN/Inf, formato, erro de API, ou
//! SANIDADE (tetos grosseiros que pegam algoritmo errado; não são tolerância; escolhidos DEPOIS de ver o p1, só sanidade de desenvolvimento, fora do `criterio.txt`), e pela regra provisória de
//! quase-empate (roteamento e argmax), que registra e não esconde cada divergência.
use moe_rt::gguf::{ConjuntoGguf, ParamsQwen35Moe};
use moe_rt::qwen35_modelo::{top_k, Modelo, SaidaTraco};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, OnceLock};

/// SANIDADE (não é tolerância): teto grosseiro de L2 relativo por camada e nos logits; algoritmo errado dá L2 próximo de 1 ou mais.
const SANIDADE_L2: f64 = 0.5;
// (0,5 e a margem de 0,1 abaixo foram escolhidos DEPOIS de ver o p1: valem só como sanidade de desenvolvimento e ficam FORA do
// criterio.txt)
/// Regra provisória de quase-empate de logits do llama.cpp (margem 1o-2o abaixo disto): divergência de argmax só é aceita abaixo dela.
const MARGEM_QUASE_EMPATE: f64 = 0.1;
/// Regra provisória do G2a: id trocado no top-8 a menos disto da fronteira 8o/9o (na probabilidade do roteador do motor).
const FRONTEIRA_ROTEADOR: f64 = 2e-4;
const D: usize = 2048;

fn exige() -> bool {
    std::env::var("LASTRO_EXIGE_MODELOS").as_deref() == Ok("1")
}

struct Insumos {
    dir: PathBuf,
    prompt: Vec<u32>,
    /// por passo: (argmax, top1, top2, margem) do llama.cpp
    passos: Vec<(u32, f64, f64, f64)>,
}

fn le_ids(dir: &Path) -> Insumos {
    let txt = std::fs::read_to_string(dir.join("ids.txt")).expect("ler ids.txt");
    let mut prompt = Vec::new();
    let mut passos = Vec::new();
    for l in txt.lines() {
        if let Some(r) = l.strip_prefix("prompt_ids:") {
            prompt = r.split_whitespace().map(|v| v.parse().expect("id do prompt")).collect();
        } else if l.starts_with("step ") {
            let t: Vec<&str> = l.split_whitespace().collect();
            // step k argmax A top1 X top2 Y margin M
            assert!(t.len() >= 10 && t[2] == "argmax" && t[4] == "top1" && t[6] == "top2" && t[8] == "margin", "linha de ids inesperada: {l}");
            passos.push((t[3].parse().expect("argmax"), t[5].parse().expect("top1"), t[7].parse().expect("top2"), t[9].parse().expect("margem")));
        }
    }
    assert_eq!(prompt.len(), 5, "o p1 tem 5 tokens");
    assert_eq!(passos.len(), 5, "o p1 tem 5 passos");
    Insumos { dir: dir.to_path_buf(), prompt, passos }
}

fn modelo_global() -> Option<&'static Mutex<Modelo>> {
    static M: OnceLock<Option<Mutex<Modelo>>> = OnceLock::new();
    M.get_or_init(|| {
        let g = std::env::var_os("GROOT_GGUF").map(PathBuf::from).filter(|p| p.exists())?;
        let c = ConjuntoGguf::abrir(&g).expect("abrir o Groot");
        let p = ParamsQwen35Moe::de_conjunto(&c).expect("parâmetros do qwen35moe");
        let t0 = std::time::Instant::now();
        let n = std::env::var("LASTRO_G2B_THREADS").ok().and_then(|v| v.parse().ok());
        let m = match n {
            Some(n) => Modelo::carrega_com_threads(&c, &p, n),
            None => Modelo::carrega(&c, &p),
        }
        .expect("carregar o modelo");
        eprintln!("modelo carregado em {:.1} s ({} camadas, vocab {})", t0.elapsed().as_secs_f64(), m.n_camadas(), m.n_vocab());
        Some(Mutex::new(m))
    })
    .as_ref()
}

fn insumos() -> Option<(MutexGuard<'static, Modelo>, Insumos)> {
    let dump = std::env::var_os("G1_DUMP_P1")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("TMPDIR").map(|t| PathBuf::from(t).join("g1-p1")))
        .filter(|p| p.join("ids.txt").exists());
    let tem_modelo = std::env::var_os("GROOT_GGUF").map(PathBuf::from).is_some_and(|p| p.exists());
    assert!((tem_modelo && dump.is_some()) || !exige(), "LASTRO_EXIGE_MODELOS=1 e GROOT_GGUF ou a pasta do dump ausentes");
    let (Some(dump), Some(m)) = (dump, if tem_modelo { modelo_global() } else { None }) else {
        eprintln!("IGNORADO: GROOT_GGUF ou o dump do p1 ausente");
        return None;
    };
    let mut g = m.lock().unwrap_or_else(|e| e.into_inner());
    g.usa_modo_emulado(false);
    Some((g, le_ids(&dump)))
}

/// Lê um tensor do dump pelos `ne`/`nb` do `.shape`: lista plana `i0 + ne0*(i1 + ne1*(i2 + ne2*i3))`.
fn dump(dir: &Path, nome: &str) -> (Vec<usize>, Vec<f32>) {
    let le = || -> Result<(Vec<usize>, Vec<f32>), String> {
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
                        let b: [u8; 4] = raw.get(o..o + 4).ok_or_else(|| format!("{nome}: leitura fora do arquivo"))?.try_into().map_err(|_| "bytes".to_string())?;
                        out.push(if tipo == "f32" { f32::from_le_bytes(b) } else { i32::from_le_bytes(b) as f32 });
                    }
                }
            }
        }
        Ok((ne, out))
    };
    le().unwrap_or_else(|e| panic!("{e}"))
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

type Tab = BTreeMap<String, (f64, f64, f64, usize)>;

fn anota(t: &mut Tab, chave: &str, a: &[f32], r: &[f32]) {
    let (abs, rel, l2) = erros(a, r);
    assert!(l2 < SANIDADE_L2, "{chave}: L2 relativo {l2} acima do teto de SANIDADE {SANIDADE_L2} (abs {abs}, rel {rel})");
    let e = t.entry(chave.to_string()).or_insert((0.0, 0.0, 0.0, 0));
    e.0 = e.0.max(abs);
    e.1 = e.1.max(rel);
    e.2 = e.2.max(l2);
    e.3 += 1;
}

fn escreve_tabela(titulo: &str, t: &Tab) {
    eprintln!("== {titulo}: camada/operador\tabs_max\trel_max(/max|ref|)\tl2_rel_max\tn");
    let mut txt = String::new();
    for (k, (a, r, l, n)) in t {
        txt.push_str(&format!("{k}\t{a:.3e}\t{r:.3e}\t{l:.3e}\t{n}\n"));
    }
    eprint!("{txt}");
    if let Some(p) = std::env::var_os("LASTRO_G2B_SAIDA") {
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(p).expect("abrir saída");
        writeln!(f, "# {titulo}").expect("gravar");
        f.write_all(txt.as_bytes()).expect("gravar");
    }
}

/// Resultado de uma passada completa do p1 (5 passos, alimentando os tokens do llama.cpp).
#[derive(Clone)]
struct Passada {
    tab: Tab,
    avisos: Vec<String>,
    /// (tokens-camada comparados, com conjunto diferente, destes fora da regra de 2e-4 do G2a)
    rotas: (usize, usize, usize),
    /// L2 relativo dos logits (máximo sobre os passos)
    l2_logits: f64,
    /// por passo: top-5 do motor e do llama.cpp (ids), argmax igual
    resumo_logits: Vec<String>,
    tempos: Vec<f64>,
}

fn ids_de_entrada(ins: &Insumos) -> Vec<Vec<u32>> {
    let mut v = vec![ins.prompt.clone()];
    for s in 1..5 {
        v.push(vec![ins.passos[s - 1].0]);
    }
    v
}

fn passada(emulado: bool) -> Option<Passada> {
    static CACHE: [OnceLock<Option<Passada>>; 2] = [OnceLock::new(), OnceLock::new()];
    CACHE[emulado as usize]
        .get_or_init(|| {
            let (mut m, ins) = insumos()?;
            m.usa_modo_emulado(emulado);
            m.reset();
            let mut tab = Tab::new();
            let mut avisos = Vec::new();
            let mut resumo = Vec::new();
            let mut l2_logits = 0f64;
            let mut rotas = (0usize, 0usize, 0usize);
            let mut tempos = Vec::new();
            let nc = m.n_camadas();
            for (s, entrada) in ids_de_entrada(&ins).iter().enumerate() {
                let SaidaTraco { logits, result_norm, tokens } = m.avanca_traco(entrada).expect("avanca_traco");
                tempos.extend_from_slice(m.tempos_por_token());
                assert_eq!(tokens.len(), entrada.len());
                // o embedding do motor contra o do dump (só passos de decode, 1 token; no passo 0 todos)
                let (ne, emb) = dump(&ins.dir, &format!("s{s}-model.input_embed"));
                assert_eq!(ne[1], entrada.len());
                for (t, &id) in entrada.iter().enumerate() {
                    anota(&mut tab, "embedding", &m.embedding(id).expect("embedding"), &emb[t * D..(t + 1) * D]);
                }
                for il in 0..nc {
                    let (ne, lo) = dump(&ins.dir, &format!("s{s}-l_out-{il}"));
                    assert_eq!(ne[0], D);
                    // camada 39 no prefill: o dump só tem o último token
                    let n_dump = ne[1];
                    let (ini_tok, _) = (entrada.len() - n_dump, ());
                    assert!(n_dump == entrada.len() || (il == nc - 1 && n_dump == 1), "camada {il} passo {s}: {n_dump} tokens no dump");
                    let (_, topk) = dump(&ins.dir, &format!("s{s}-ffn_moe_topk-{il}"));
                    assert_eq!(topk.len(), n_dump * 8);
                    for k in 0..n_dump {
                        let t = ini_tok + k;
                        anota(&mut tab, &format!("L{il:02}\tl_out"), &tokens[t].l_out[il], &lo[k * D..(k + 1) * D]);
                        // roteamento
                        let meus = &tokens[t].topk[il];
                        let mut a: Vec<i64> = meus.iter().map(|&v| v as i64).collect();
                        let mut b: Vec<i64> = topk[k * 8..(k + 1) * 8].iter().map(|&v| v as i64).collect();
                        let ordem_igual = a == b;
                        a.sort();
                        b.sort();
                        let probs = &tokens[t].probs[il];
                        let mut ord = probs.clone();
                        ord.sort_by(|x, y| y.partial_cmp(x).unwrap_or(std::cmp::Ordering::Equal));
                        let margem = (ord[7] - ord[8]) as f64;
                        let fronteira = ((ord[7] + ord[8]) / 2.0) as f64;
                        let ctx = format!("camada {il} passo {s} token {t}");
                        rotas.0 += 1;
                        if a != b {
                            let troca: Vec<i64> = a.iter().filter(|i| !b.contains(i)).chain(b.iter().filter(|i| !a.contains(i))).copied().collect();
                            let longe: Vec<(i64, f64)> =
                                troca.iter().map(|&i| (i, (probs[i as usize] as f64 - fronteira).abs())).filter(|&(_, d)| d >= FRONTEIRA_ROTEADOR).collect();
                            let msg = format!("{ctx}: CONJUNTO diferente (meu {meus:?} contra {b:?}; ids trocados {troca:?}; margem 8o-9o minha {margem:.3e}; longe da fronteira {longe:?})");
                            rotas.1 += 1;
                            rotas.2 += !longe.is_empty() as usize;
                            avisos.push(if longe.is_empty() { format!("DIVERGENCIA-QUASE-EMPATE {msg}") } else { format!("DIVERGENCIA-FORA-DA-REGRA {msg}") });
                        } else if !ordem_igual {
                            avisos.push(format!("{ctx}: mesmo conjunto, ORDEM diferente (meu {meus:?})"));
                        } else if margem < 1e-4 {
                            avisos.push(format!("{ctx}: ids iguais, quase-empate na fronteira (margem 8o-9o {margem:.3e})"));
                        }
                    }
                }
                // result_norm e logits (do último token)
                let (_, rn) = dump(&ins.dir, &format!("s{s}-result_norm"));
                anota(&mut tab, "result_norm", &result_norm, &rn[rn.len() - D..]);
                let (_, ro) = dump(&ins.dir, &format!("s{s}-result_output"));
                assert_eq!(ro.len(), m.n_vocab());
                let (abs, rel, l2) = erros(&logits, &ro);
                l2_logits = l2_logits.max(l2);
                anota(&mut tab, "result_output", &logits, &ro);
                let (meu, ref_) = (top_k(&logits, 5), top_k(&ro, 5));
                let ids = |v: &[(u32, f32)]| v.iter().map(|x| x.0).collect::<Vec<_>>();
                let ref_margem = (ref_[0].1 - ref_[1].1) as f64;
                let meu_margem = (meu[0].1 - meu[1].1) as f64;
                let argmax_igual = meu[0].0 == ref_[0].0;
                resumo.push(format!(
                    "passo {s}: argmax {} (motor {}, llama.cpp {}); top-5 motor {:?}, llama.cpp {:?}; margem 1o-2o motor {meu_margem:.4} e llama.cpp {ref_margem:.4} (ids.txt {:.4}); logits abs {abs:.3e} rel {rel:.3e} L2 {l2:.3e}",
                    if argmax_igual { "IGUAL" } else { "DIFERENTE" },
                    meu[0].0,
                    ref_[0].0,
                    ids(&meu),
                    ids(&ref_),
                    ins.passos[s].3
                ));
                assert_eq!(ref_[0].0, ins.passos[s].0, "o argmax do dump difere do ids.txt (passo {s})");
                assert!(argmax_igual || ref_margem < MARGEM_QUASE_EMPATE, "passo {s}: argmax diferente sem quase-empate (margem do llama.cpp {ref_margem})");
            }
            Some(Passada { tab, avisos, rotas, l2_logits, resumo_logits: resumo, tempos })
        })
        .clone()
}

fn relata(titulo: &str, p: &Passada) {
    for a in &p.avisos {
        eprintln!("AVISO {a}");
    }
    for r in &p.resumo_logits {
        eprintln!("LOGITS {titulo} {r}");
    }
    eprintln!("TEMPO {titulo} por token (s): {:?}", p.tempos.iter().map(|t| (t * 1000.0).round() / 1000.0).collect::<Vec<_>>());
    escreve_tabela(titulo, &p.tab);
    let (n, dif, fora) = p.rotas;
    eprintln!(
        "RESUMO {titulo}: roteamento {dif} de {n} tokens-camada com conjunto diferente ({:.1}%), {fora} fora da regra de 2e-4 do G2a (que supõe entrada igual à do dump; aqui o desvio acumula)",
        100.0 * dif as f64 / n as f64
    );
    // SANIDADE (não é tolerância): um roteador errado divergiria na maioria dos tokens-camada
    assert!(dif * 2 < n, "roteamento divergiu em {dif} de {n} tokens-camada");
}

/// O modo emulado reproduz o llama.cpp (CPU AVX2+FMA, o build da referência) BIT A BIT no p1: erro exatamente 0. Não é tolerância
/// derivada de medida: é a afirmação de arquitetura do plano (seção 3, item 1(a)). Vale para esta CPU e este build; em outra máquina
/// a referência pode ter outras instruções e o teste pede nova referência.
fn exige_bit_a_bit(titulo: &str, t: &Tab) {
    let ruins: Vec<String> = t.iter().filter(|(_, v)| v.0 != 0.0).map(|(k, v)| format!("{k}: abs {:.3e}", v.0)).collect();
    assert!(ruins.is_empty(), "{titulo}: o modo emulado deveria ser bit a bit igual ao llama.cpp, mas há {} linhas com erro: {ruins:?}", ruins.len());
}

#[test]
fn a1_f32_completo_contra_o_dump_p1() {
    let Some(p) = passada(false) else { return };
    relata("modelo completo, ativacao F32 (caminho do motor)", &p);
}

#[test]
fn a2_emulado_completo_contra_o_dump_p1() {
    let Some(emu) = passada(true) else { return };
    relata("modelo completo, ativacao Q8_0 emulada como o ggml", &emu);
    exige_bit_a_bit("ponta a ponta", &emu.tab);
    assert_eq!(emu.rotas.1, 0, "o roteamento do emulado deveria coincidir com o dump em todos os tokens-camada");
    let f32_ = passada(false).expect("passada F32");
    // comparação (ii)(b) ponta a ponta: por camada e nos logits, sem número de aprovação
    eprintln!("== razão emulado/F32 do L2 relativo máximo (menor que 1 = emulado mais próximo do llama.cpp)");
    let mut linhas = String::new();
    for (k, (_, _, l2e, _)) in &emu.tab {
        if let Some((_, _, l2f, _)) = f32_.tab.get(k) {
            linhas.push_str(&format!("{k}\t{:.3e}\t{:.3e}\t{:.3}\n", l2f, l2e, if *l2f > 0.0 { l2e / l2f } else { f64::NAN }));
        }
    }
    eprint!("{linhas}");
    if let Some(p) = std::env::var_os("LASTRO_G2B_SAIDA") {
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(p).expect("abrir saída");
        writeln!(f, "# razao: chave\tl2_f32\tl2_emulado\temulado/f32").expect("gravar");
        f.write_all(linhas.as_bytes()).expect("gravar");
    }
    // afirmação só comparativa (sem número): nos logits o emulado fica abaixo do F32
    assert!(emu.l2_logits < f32_.l2_logits, "emulado ({}) não ficou abaixo do F32 ({}) nos logits", emu.l2_logits, f32_.l2_logits);
}

#[test]
fn c_geracao_greedy_de_4_tokens_contra_o_llamacpp() {
    let Some((mut m, ins)) = insumos() else { return };
    let ref_ids: Vec<u32> = ins.passos[..4].iter().map(|p| p.0).collect();
    let passos = m.gera_greedy_detalhado(&ins.prompt, 4).expect("gera_greedy");
    assert_eq!(passos.len(), 4);
    assert_eq!(m.gera_greedy(&ins.prompt, 4).expect("gera_greedy"), passos.iter().map(|p| p.token).collect::<Vec<_>>(), "gera_greedy repetido muda");
    let meus: Vec<u32> = passos.iter().map(|p| p.token).collect();
    eprintln!("GREEDY motor {meus:?} llama.cpp {ref_ids:?}");
    for (i, p) in passos.iter().enumerate() {
        eprintln!("GREEDY passo {i}: motor token {} (margem {:.4}); llama.cpp token {} (margem {:.4})", p.token, p.margem(), ref_ids[i], ins.passos[i].3);
    }
    match meus.iter().zip(&ref_ids).position(|(a, b)| a != b) {
        None => eprintln!("GREEDY: IGUAL aos 4 tokens do llama.cpp"),
        Some(i) => {
            let margem = ins.passos[i].3;
            eprintln!("GREEDY: DIVERGE no passo {i} (motor {}, llama.cpp {}); margem 1o-2o do llama.cpp {margem:.4}", meus[i], ref_ids[i]);
            assert!(margem < MARGEM_QUASE_EMPATE, "divergência no passo {i} sem quase-empate (margem do llama.cpp {margem})");
        }
    }
}

/// Geração greedy no modo emulado: como o emulado é bit a bit igual, os 4 tokens são exatamente os do llama.cpp (inclusive o passo 0, de
/// quase-empate), sem recorrer à regra de quase-empate.
#[test]
fn c2_geracao_greedy_emulada_igual_ao_llamacpp() {
    let Some((mut m, ins)) = insumos() else { return };
    m.usa_modo_emulado(true);
    let ref_ids: Vec<u32> = ins.passos[..4].iter().map(|p| p.0).collect();
    let passos = m.gera_greedy_detalhado(&ins.prompt, 4).expect("gera_greedy emulado");
    for (i, p) in passos.iter().enumerate() {
        eprintln!("GREEDY-EMU passo {i}: token {} (margem {:.4}); llama.cpp token {} (margem {:.4})", p.token, p.margem(), ref_ids[i], ins.passos[i].3);
    }
    assert_eq!(passos.iter().map(|p| p.token).collect::<Vec<_>>(), ref_ids);
    // as margens do motor emulado são as do llama.cpp (logits idênticos)
    for (i, p) in passos.iter().enumerate() {
        assert!((p.margem() as f64 - ins.passos[i].3).abs() < 1e-4, "margem do passo {i}: {} contra {} (ids.txt tem 6 casas)", p.margem(), ins.passos[i].3);
    }
    m.usa_modo_emulado(false);
}

#[test]
fn d_continuidade_reset_e_erros() {
    let Some((mut m, ins)) = insumos() else { return };
    let ids: Vec<u32> = ins.prompt[..3].to_vec();
    m.reset();
    let inteira = m.avanca(&ids).expect("avanca [a,b,c]");
    assert_eq!(m.posicao(), 3);
    assert!(inteira.iter().all(|v| v.is_finite()));
    m.reset();
    assert_eq!(m.posicao(), 0);
    m.avanca(&ids[..1]).expect("avanca [a]");
    let fatiada = m.avanca(&ids[1..]).expect("avanca [b,c]");
    assert_eq!(fatiada, inteira, "avanca([a,b,c]) difere de avanca([a]) + avanca([b,c])");
    // depois do reset, a mesma sequência dá o mesmo resultado (estado de GDN e KV zerados)
    m.reset();
    assert_eq!(m.avanca(&ids).expect("depois do reset"), inteira, "resultado depois do reset difere");
    // prompt inteiro de 5 tokens, fatiado de três jeitos
    m.reset();
    let cinco = m.avanca(&ins.prompt).expect("5 tokens");
    for cortes in [&[2usize, 3][..], &[1, 1, 1, 1, 1], &[4, 1]] {
        m.reset();
        let mut ini = 0;
        let mut r = Vec::new();
        for &n in cortes {
            r = m.avanca(&ins.prompt[ini..ini + n]).expect("fatia");
            ini += n;
        }
        assert_eq!(r, cinco, "fatiamento {cortes:?} mudou os logits");
    }
    // erros de entrada: sem pânico e sem mexer no estado
    m.reset();
    m.avanca(&ids[..2]).expect("2 tokens");
    assert!(m.avanca(&[]).is_err());
    let fora = m.n_vocab() as u32;
    assert!(m.avanca(&[ids[2], fora]).is_err(), "id fora do vocabulário");
    assert_eq!(m.posicao(), 2, "erro de entrada mexeu na posição");
    assert_eq!(m.avanca(&ids[2..]).expect("continua depois do erro"), inteira, "estado mudou depois de um erro de entrada");
    assert!(m.embedding(u32::MAX).is_err());
    // NaN/Inf nos logits seriam erro (o motor confere); aqui só garante que a saída é finita
    assert!(inteira.iter().all(|v| v.is_finite()));
}

#[test]
fn e_modo_emulado_liga_e_volta_ao_f32() {
    let Some((mut m, ins)) = insumos() else { return };
    m.reset();
    let a = m.avanca(&ins.prompt).expect("F32");
    m.usa_modo_emulado(true);
    let b = m.avanca(&ins.prompt).expect("emulado");
    assert_ne!(a, b, "o modo emulado deveria mudar os logits");
    m.usa_modo_emulado(false);
    assert_eq!(m.avanca(&ins.prompt).expect("F32 de novo"), a, "voltar do modo emulado não reproduz o F32");
}

/// Diagnóstico permanente: as camadas 1 e 2 em modo emulado, com a entrada EXATA do dump e o lote da referência (5 tokens no prefill,
/// 1 nos decodes), fecham em erro 0. Antes das emulações do ggml que faltavam (ver o relatório) fechavam em ~1e-7 com saltos de
/// arredondamento da requantização (L2 de 6e-4 no passo 3 da camada 2).
#[test]
fn f_diag_camadas_1_e_2_emulado_com_entrada_do_dump() {
    use moe_rt::pool::Pool;
    use moe_rt::qwen35::{Camada, Estado};
    let Some((_m, ins)) = insumos() else { return };
    let Some(g) = std::env::var_os("GROOT_GGUF").map(PathBuf::from) else { return };
    let c = ConjuntoGguf::abrir(&g).expect("abrir o Groot");
    let p = ParamsQwen35Moe::de_conjunto(&c).expect("parâmetros");
    let pool = Pool::new(4);
    let mut tab = Tab::new();
    for il in [1u32, 2] {
        let mut cam = Camada::carrega(&c, &p, il).expect("camada");
        cam.usa_modo_emulado(true);
        let mut est = Estado::novo(&cam);
        let mut pos = 0;
        for s in 0..5 {
            let (ne, ent) = dump(&ins.dir, &format!("s{s}-l_out-{}", il - 1));
            let (_, rf) = dump(&ins.dir, &format!("s{s}-l_out-{il}"));
            cam.usa_lote_emulado(ne[1]);
            for t in 0..ne[1] {
                let mut x = ent[t * D..(t + 1) * D].to_vec();
                cam.forward_token(&pool, &mut est, &mut x, pos).expect("forward");
                pos += 1;
                anota(&mut tab, &format!("diag L{il:02}\tl_out (entrada do dump, emulado)"), &x, &rf[t * D..(t + 1) * D]);
            }
        }
    }
    exige_bit_a_bit("diagnóstico das camadas 1 e 2", &tab);
    escreve_tabela("diagnostico: camadas 1 e 2 emuladas com a entrada exata do dump", &tab);
}

/// Teacher forcing no modo emulado, nas 40 camadas: a entrada de cada camada é o `l_out` do dump da anterior (ou `model.input_embed`),
/// nos 5 passos do p1; o estado (GDN e KV) de cada camada acumula só com os tokens dela. Tabela por camada, GDN separado de atenção.
#[test]
fn g_teacher_forcing_emulado_nas_40_camadas() {
    let Some((mut m, ins)) = insumos() else { return };
    m.usa_modo_emulado(true);
    m.reset();
    let nc = m.n_camadas();
    let mut tab = Tab::new();
    let mut pos = 0usize;
    for s in 0..5usize {
        let ntok = if s == 0 { ins.prompt.len() } else { 1 };
        m.usa_lote_emulado(ntok);
        for il in 0..nc {
            let nome = if il == 0 { format!("s{s}-model.input_embed") } else { format!("s{s}-l_out-{}", il - 1) };
            let (ne, ent) = dump(&ins.dir, &nome);
            assert_eq!((ne[0], ne[1]), (D, ntok));
            let (ne2, rf) = dump(&ins.dir, &format!("s{s}-l_out-{il}"));
            let n_ref = ne2[1];
            let tipo = if m.camada_eh_gdn(il) { "GDN" } else { "ATN" };
            for t in 0..ntok {
                let mut x = ent[t * D..(t + 1) * D].to_vec();
                let tr = m.forward_camada_isolada(il, &mut x, pos + t).expect("camada isolada");
                if t + n_ref >= ntok {
                    let k = t + n_ref - ntok;
                    anota(&mut tab, &format!("TF L{il:02} {tipo}\tl_out"), &x, &rf[k * D..(k + 1) * D]);
                    // operadores internos (localizam onde o desvio nasce); `ffn_out` só quando o conjunto de experts é igual
                    let pega = |n: &str| tr.iter().find(|(k, _)| *k == n).unwrap_or_else(|| panic!("traço sem {n}")).1.clone();
                    let em_dump = |n: &str, tam: usize| -> Vec<f32> {
                        let (_, v) = dump(&ins.dir, &format!("s{s}-{n}-{il}"));
                        let n_tok_dump = v.len() / tam;
                        // cada tensor do dump pode ter todos os tokens ou só o último (camada 39 no prefill): alinha pelo fim
                        let kk = t + n_tok_dump - ntok;
                        v[kk * tam..(kk + 1) * tam].to_vec()
                    };
                    let tam_ao = if tipo == "GDN" { 4096 } else { D };
                    let rot = if tipo == "GDN" { "attn_output(gdn cru)" } else { "attn_output(apos wo)" };
                    anota(&mut tab, &format!("TF L{il:02} {tipo}\t{rot}"), &pega("attn_output"), &em_dump("attn_output", tam_ao));
                    anota(&mut tab, &format!("TF L{il:02} {tipo}\tattn_residual"), &pega("attn_residual"), &em_dump("attn_residual", D));
                    anota(&mut tab, &format!("TF L{il:02} {tipo}\tattn_post_norm"), &pega("attn_post_norm"), &em_dump("attn_post_norm", D));
                    anota(&mut tab, &format!("TF L{il:02} {tipo}\tffn_shexp_gated"), &pega("ffn_shexp_gated"), &em_dump("ffn_shexp_gated", D));
                    if tipo == "GDN" && t + 1 == ntok {
                        let (_, ns) = dump(&ins.dir, &format!("s{s}-new_state-{il}"));
                        anota(&mut tab, &format!("TF L{il:02} {tipo}\tnew_state"), &pega("new_state"), &ns);
                        let (_, cs) = dump(&ins.dir, &format!("s{s}-conv_state_last-{il}"));
                        anota(&mut tab, &format!("TF L{il:02} {tipo}\tconv_state_last"), &pega("conv_state_last"), &cs);
                    }
                    let (net, tk) = dump(&ins.dir, &format!("s{s}-ffn_moe_topk-{il}"));
                    let kt = t + net[1] - ntok;
                    let mut a: Vec<i64> = pega("ffn_moe_topk").iter().map(|&v| v as i64).collect();
                    let mut b: Vec<i64> = tk[kt * 8..(kt + 1) * 8].iter().map(|&v| v as i64).collect();
                    a.sort();
                    b.sort();
                    if a == b {
                        anota(&mut tab, &format!("TF L{il:02} {tipo}\tffn_out"), &pega("ffn_out"), &em_dump("ffn_out", D));
                    } else {
                        eprintln!("TF AVISO camada {il} passo {s} token {t}: conjunto de experts diferente (meu {a:?} contra {b:?})");
                    }
                }
            }
        }
        pos += ntok;
    }
    m.reset();
    exige_bit_a_bit("teacher forcing", &tab);
    escreve_tabela("teacher forcing, emulado, 40 camadas (entrada = l_out do dump da camada anterior)", &tab);
}
