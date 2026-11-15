//! G2, parcela (ii)(b) do plano (seção 3, item 1): desvio do motor F32 contra o MESMO motor no modo emulado (que reproduz o llama.cpp
//! CPU), por camada, passo e token, nos casos de CALIBRAÇÃO p1 e p2. Gera `desvio-ii-b.tsv` (máximo por camada) e dois TSVs de detalhe.
//!
//! Também valida o modo emulado contra os dumps do llama.cpp em p1 e p2 (erro exatamente 0 em `l_out`, `result_norm`, logits e
//! roteamento). Não usa p3 nem p4.
//!
//! `LASTRO_G2_MOTOR_SAIDA` (pasta, opcional) recebe a saída do motor F32 e do emulado de p1 e p2 em formato de dump, para `analisa-g2.py`.
//!
//! Variáveis: `GROOT_GGUF`, `G1_DUMP_P1` e `G1_DUMP_P2` (padrão `$TMPDIR/g1-p1` e `$TMPDIR/g1-p2`), `LASTRO_G2_DESVIO_SAIDA` (pasta onde
//! gravar os TSVs; sem ela só imprime). Sem modelo ou dumps o teste se declara ignorado; `LASTRO_EXIGE_MODELOS=1` transforma isso em falha.
//! Rodar com `--test-threads=1`.
use moe_rt::gguf::{ConjuntoGguf, ParamsQwen35Moe};
use moe_rt::qwen35_modelo::{top_k, Modelo, SaidaTraco};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

const D: usize = 2048;

fn exige() -> bool {
    std::env::var("LASTRO_EXIGE_MODELOS").as_deref() == Ok("1")
}

struct Caso {
    nome: &'static str,
    dir: PathBuf,
    prompt: Vec<u32>,
    /// argmax do llama.cpp em cada passo (0 = prefill, 1..=4 = decode)
    argmax: Vec<u32>,
}

fn le_caso(nome: &'static str, dir: PathBuf) -> Caso {
    let txt = std::fs::read_to_string(dir.join("ids.txt")).expect("ler ids.txt");
    let mut prompt = Vec::new();
    let mut argmax = Vec::new();
    for l in txt.lines() {
        if let Some(r) = l.strip_prefix("prompt_ids:") {
            prompt = r.split_whitespace().map(|v| v.parse().expect("id do prompt")).collect();
        } else if l.starts_with("step ") {
            let t: Vec<&str> = l.split_whitespace().collect();
            assert!(t.len() >= 10 && t[2] == "argmax", "linha de ids inesperada: {l}");
            argmax.push(t[3].parse().expect("argmax"));
        }
    }
    assert!(!prompt.is_empty() && prompt.len() < 64, "{nome}: o emulado só vale com prefill < 64 tokens");
    assert_eq!(argmax.len(), 5, "{nome}: esperados 5 passos");
    Caso { nome, dir, prompt, argmax }
}

fn dir_do_caso(var: &str, padrao: &str) -> Option<PathBuf> {
    std::env::var_os(var)
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("TMPDIR").map(|t| PathBuf::from(t).join(padrao)))
        .filter(|p| p.join("ids.txt").exists())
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

/// Acumulador de erro de um tensor (um passo): soma de quadrados do erro e da referência, abs máximo, L2 máximo por token.
#[derive(Default, Clone, Copy)]
struct Acc {
    num: f64,
    den: f64,
    abs: f64,
    tok_max: f64,
}

impl Acc {
    fn soma(&mut self, a: &[f32], r: &[f32]) {
        assert_eq!(a.len(), r.len());
        let (mut n, mut d) = (0f64, 0f64);
        for (&x, &y) in a.iter().zip(r) {
            assert!(x.is_finite() && y.is_finite(), "NaN/Inf");
            let e = x as f64 - y as f64;
            self.abs = self.abs.max(e.abs());
            n += e * e;
            d += (y as f64) * (y as f64);
        }
        self.num += n;
        self.den += d;
        self.tok_max = self.tok_max.max(if d > 0.0 { (n / d).sqrt() } else { n.sqrt() });
    }
    fn l2(&self) -> f64 {
        if self.den > 0.0 {
            (self.num / self.den).sqrt()
        } else {
            self.num.sqrt()
        }
    }
}

struct Passo {
    saida: SaidaTraco,
    entrada_len: usize,
    /// segundos gastos no passo (soma dos tempos por token)
    tempo: f64,
}

/// Roda os 5 passos forçados (prefill + 4 decodes alimentados com o argmax do llama.cpp).
fn roda(m: &mut Modelo, c: &Caso, emulado: bool) -> Vec<Passo> {
    m.usa_modo_emulado(emulado);
    m.reset();
    let mut v = Vec::new();
    for s in 0..5 {
        let ent: Vec<u32> = if s == 0 { c.prompt.clone() } else { vec![c.argmax[s - 1]] };
        let saida = m.avanca_traco(&ent).expect("avanca_traco");
        assert_eq!(saida.tokens.len(), ent.len());
        let tempo = m.tempos_por_token().iter().sum();
        v.push(Passo { saida, entrada_len: ent.len(), tempo });
    }
    m.usa_modo_emulado(false);
    v
}

/// Grava a saída do motor no MESMO formato dos dumps do g1-dump (que `analisa-g2.py` lê): `s<passo>-l_out-<camada>` (F32, `[2048, n]`;
/// a camada 39 do passo 0 só com o último token), `s<passo>-ffn_moe_topk-<camada>` (I32, `[8, n]`), `s<passo>-result_output` (F32, `[vocab]`),
/// `ids.txt` (`prompt_ids:` e uma linha `step` por passo, com argmax, top1, top2 e margem do PRÓPRIO motor) e `tempos.txt` (`passo tokens segundos`).
fn grava_dump_motor(dir: &Path, c: &Caso, passos: &[Passo]) {
    std::fs::create_dir_all(dir).expect("criar pasta do dump do motor");
    let escreve = |nome: &str, tipo: &str, ne: [usize; 4], bytes: Vec<u8>| {
        let nb0 = 4usize;
        let nb = [nb0, nb0 * ne[0], nb0 * ne[0] * ne[1], nb0 * ne[0] * ne[1] * ne[2]];
        std::fs::write(dir.join(format!("{nome}.raw")), &bytes).expect("gravar .raw");
        std::fs::write(
            dir.join(format!("{nome}.shape")),
            format!("type={tipo} ne={},{},{},{} nb={},{},{},{} bytes={}\n", ne[0], ne[1], ne[2], ne[3], nb[0], nb[1], nb[2], nb[3], bytes.len()),
        )
        .expect("gravar .shape");
    };
    let mut ids = format!("prompt_ids: {}\n", c.prompt.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" "));
    let mut tempos = String::new();
    for (s, ps) in passos.iter().enumerate() {
        let n_tok = ps.entrada_len;
        for il in 0..40 {
            let faixa = tokens_da_camada(il, n_tok, s);
            let mut lo = Vec::with_capacity(faixa.len() * D * 4);
            let mut tk = Vec::with_capacity(faixa.len() * 8 * 4);
            for t in faixa.clone() {
                ps.saida.tokens[t].l_out[il].iter().for_each(|v| lo.extend_from_slice(&v.to_le_bytes()));
                assert_eq!(ps.saida.tokens[t].topk[il].len(), 8);
                ps.saida.tokens[t].topk[il].iter().for_each(|v| tk.extend_from_slice(&(*v as i32).to_le_bytes()));
            }
            escreve(&format!("s{s}-l_out-{il}"), "f32", [D, faixa.len(), 1, 1], lo);
            escreve(&format!("s{s}-ffn_moe_topk-{il}"), "i32", [8, faixa.len(), 1, 1], tk);
        }
        let lg: Vec<u8> = ps.saida.logits.iter().flat_map(|v| v.to_le_bytes()).collect();
        escreve(&format!("s{s}-result_output"), "f32", [ps.saida.logits.len(), 1, 1, 1], lg);
        let t = top_k(&ps.saida.logits, 2);
        ids.push_str(&format!("step {s} argmax {} top1 {} top2 {} margin {}\n", t[0].0, t[0].1, t[1].1, t[0].1 - t[1].1));
        tempos.push_str(&format!("{s} {n_tok} {:.3}\n", ps.tempo));
    }
    std::fs::write(dir.join("ids.txt"), ids).expect("gravar ids.txt");
    std::fs::write(dir.join("tempos.txt"), tempos).expect("gravar tempos.txt");
}

/// Tokens da camada `il` no passo: no passo 0 a camada 39 só tem o último token (correspondência com o dump do llama.cpp).
fn tokens_da_camada(il: usize, n_tok: usize, s: usize) -> std::ops::Range<usize> {
    if s == 0 && il == 39 {
        n_tok - 1..n_tok
    } else {
        0..n_tok
    }
}

#[test]
fn desvio_ii_b_f32_contra_emulado_em_p1_e_p2() {
    let p1 = dir_do_caso("G1_DUMP_P1", "g1-p1");
    let p2 = dir_do_caso("G1_DUMP_P2", "g1-p2");
    let gguf = std::env::var_os("GROOT_GGUF").map(PathBuf::from).filter(|p| p.exists());
    assert!((gguf.is_some() && p1.is_some() && p2.is_some()) || !exige(), "LASTRO_EXIGE_MODELOS=1 e GROOT_GGUF ou os dumps de p1/p2 ausentes");
    let (Some(gguf), Some(p1), Some(p2)) = (gguf, p1, p2) else {
        eprintln!("IGNORADO: GROOT_GGUF ou os dumps de p1/p2 ausentes");
        return;
    };
    let c = ConjuntoGguf::abrir(&gguf).expect("abrir o Groot");
    let p = ParamsQwen35Moe::de_conjunto(&c).expect("parâmetros do qwen35moe");
    let mut m = Modelo::carrega(&c, &p).expect("carregar o modelo");
    let nc = m.n_camadas();
    assert_eq!(nc, 40);
    let casos = [le_caso("p1", p1), le_caso("p2", p2)];

    // chave: (caso, passo, alvo) com alvo 0..40 = l_out, 40 = result_norm, 41 = logits
    let mut desvio: BTreeMap<(&str, usize, usize), Acc> = BTreeMap::new();
    // roteamento F32 contra emulado: (caso, passo, camada) -> (tokens, conjunto diferente)
    let mut rotas: BTreeMap<(&str, usize, usize), (usize, usize)> = BTreeMap::new();
    let mut resumo_emu: Vec<String> = Vec::new();

    for cs in &casos {
        let emu = roda(&mut m, cs, true);
        let saida_motor = std::env::var_os("LASTRO_G2_MOTOR_SAIDA").map(PathBuf::from);
        if let Some(d) = &saida_motor {
            grava_dump_motor(&d.join(format!("{}-emulado", cs.nome)), cs, &emu);
        }
        // 1. o emulado contra o dump do llama.cpp: erro exatamente 0
        for (s, ps) in emu.iter().enumerate() {
            let n_tok = ps.entrada_len;
            let mut erro_max = 0f64;
            let mut rotas_dif = 0usize;
            let mut primeiras: Vec<String> = Vec::new();
            for il in 0..nc {
                let (ne, lo) = dump(&cs.dir, &format!("s{s}-l_out-{il}"));
                let (_, topk) = dump(&cs.dir, &format!("s{s}-ffn_moe_topk-{il}"));
                let faixa = tokens_da_camada(il, n_tok, s);
                assert_eq!((ne[0], ne[1]), (D, faixa.len()), "{} passo {s} camada {il}: forma do dump", cs.nome);
                for (k, t) in faixa.enumerate() {
                    let meu = &ps.saida.tokens[t].l_out[il];
                    let mut e_tok = 0f64;
                    for (x, y) in meu.iter().zip(&lo[k * D..(k + 1) * D]) {
                        assert!(x.is_finite());
                        e_tok = e_tok.max((*x as f64 - *y as f64).abs());
                    }
                    if e_tok != 0.0 && primeiras.len() < 6 {
                        primeiras.push(format!("camada {il} token {t}: {e_tok:.3e}"));
                    }
                    erro_max = erro_max.max(e_tok);
                    let mut a: Vec<i64> = ps.saida.tokens[t].topk[il].iter().map(|&v| v as i64).collect();
                    let mut b: Vec<i64> = topk[k * 8..(k + 1) * 8].iter().map(|&v| v as i64).collect();
                    a.sort();
                    b.sort();
                    rotas_dif += (a != b) as usize;
                }
            }
            let (_, rn) = dump(&cs.dir, &format!("s{s}-result_norm"));
            let (_, ro) = dump(&cs.dir, &format!("s{s}-result_output"));
            let e_rn = ps.saida.result_norm.iter().zip(&rn[rn.len() - D..]).map(|(x, y)| (*x as f64 - *y as f64).abs()).fold(0f64, f64::max);
            let e_lg = ps.saida.logits.iter().zip(&ro).map(|(x, y)| (*x as f64 - *y as f64).abs()).fold(0f64, f64::max);
            resumo_emu.push(format!("EMULADO-CONTRA-DUMP {} passo {s}: abs max l_out {erro_max:.3e}, result_norm {e_rn:.3e}, logits {e_lg:.3e}, roteamento diferente {rotas_dif}", cs.nome));
            assert!(erro_max == 0.0 && e_rn == 0.0 && e_lg == 0.0, "{} passo {s}: o emulado deveria ser bit a bit igual ao dump (l_out {erro_max}, result_norm {e_rn}, logits {e_lg}); primeiras diferencas: {primeiras:?}", cs.nome);
            assert_eq!(rotas_dif, 0, "{} passo {s}: roteamento do emulado difere do dump", cs.nome);
        }
        // 2. F32 contra emulado (referência = emulado)
        let f32_ = roda(&mut m, cs, false);
        if let Some(d) = &saida_motor {
            grava_dump_motor(&d.join(format!("{}-f32", cs.nome)), cs, &f32_);
        }
        for s in 0..5 {
            let (pe, pf) = (&emu[s], &f32_[s]);
            let n_tok = pe.entrada_len;
            for il in 0..nc {
                let acc = desvio.entry((cs.nome, s, il)).or_default();
                let r = rotas.entry((cs.nome, s, il)).or_default();
                for t in tokens_da_camada(il, n_tok, s) {
                    acc.soma(&pf.saida.tokens[t].l_out[il], &pe.saida.tokens[t].l_out[il]);
                    let mut a: Vec<u32> = pf.saida.tokens[t].topk[il].clone();
                    let mut b: Vec<u32> = pe.saida.tokens[t].topk[il].clone();
                    a.sort();
                    b.sort();
                    r.0 += 1;
                    r.1 += (a != b) as usize;
                }
            }
            desvio.entry((cs.nome, s, 40)).or_default().soma(&pf.saida.result_norm, &pe.saida.result_norm);
            desvio.entry((cs.nome, s, 41)).or_default().soma(&pf.saida.logits, &pe.saida.logits);
            let (te, tf) = (top_k(&pe.saida.logits, 2), top_k(&pf.saida.logits, 2));
            resumo_emu.push(format!(
                "F32-CONTRA-EMULADO {} passo {s}: argmax emulado {} (margem {:.4}), F32 {} (margem {:.4})",
                cs.nome,
                te[0].0,
                te[0].1 - te[1].1,
                tf[0].0,
                tf[0].1 - tf[1].1
            ));
        }
    }
    for l in &resumo_emu {
        eprintln!("{l}");
    }

    // 3. tabelas
    let alvo_nome = |a: usize| -> String {
        match a {
            40 => "result_norm".to_string(),
            41 => "logits".to_string(),
            _ => format!("L{a:02}"),
        }
    };
    let mut resumo = String::from("# desvio (ii)(b): F32 contra emulado (referencia = emulado), maximo sobre passos e sobre p1 e p2; tensor inteiro do passo\n");
    resumo.push_str("alvo\tl2_rel_max\tabs_max_max\tl2_rel_token_max\tcaso_do_pico\tpasso_do_pico\n");
    for a in 0..42 {
        let (mut l2, mut ab, mut tk) = (0f64, 0f64, 0f64);
        let mut pico = ("-", 0usize);
        for ((cn, s, _), acc) in desvio.iter().filter(|((_, _, al), _)| *al == a) {
            if acc.l2() > l2 || pico.0 == "-" {
                pico = (cn, *s);
            }
            l2 = l2.max(acc.l2());
            ab = ab.max(acc.abs);
            tk = tk.max(acc.tok_max);
        }
        resumo.push_str(&format!("{}\t{:.9e}\t{:.9e}\t{:.9e}\t{}\t{}\n", alvo_nome(a), l2, ab, tk, pico.0, pico.1));
    }
    let mut detalhe = String::from("caso\tpasso\talvo\tl2_rel\tabs_max\tl2_rel_token_max\n");
    for ((cn, s, a), acc) in &desvio {
        detalhe.push_str(&format!("{cn}\t{s}\t{}\t{:.9e}\t{:.9e}\t{:.9e}\n", alvo_nome(*a), acc.l2(), acc.abs, acc.tok_max));
    }
    let mut rot = String::from("# roteamento F32 contra emulado (informativo; no F32 trocas de expert nao reprovam, decisao (a))\ncaso\tpasso\tcamada\ttokens\tconjunto_diferente\n");
    for ((cn, s, il), (n, d)) in &rotas {
        rot.push_str(&format!("{cn}\t{s}\t{il}\t{n}\t{d}\n"));
    }
    eprint!("{resumo}");
    if let Some(dir) = std::env::var_os("LASTRO_G2_DESVIO_SAIDA").map(PathBuf::from) {
        std::fs::create_dir_all(&dir).expect("criar pasta de saída");
        std::fs::write(dir.join("desvio-ii-b.tsv"), &resumo).expect("gravar");
        std::fs::write(dir.join("desvio-ii-b-detalhe.tsv"), &detalhe).expect("gravar");
        std::fs::write(dir.join("desvio-ii-b-roteamento.tsv"), &rot).expect("gravar");
        std::fs::write(dir.join("desvio-ii-b-emulado-contra-dump.txt"), resumo_emu.join("\n") + "\n").expect("gravar");
    }
    // sanidade estrutural (não é tolerância): o desvio existe e é finito
    assert!(desvio.values().all(|a| a.l2().is_finite()));
}

/// `kv_f16` ligado SEM o modo emulado (decisão de KV F16 no motor F32) não pode ativar nenhum ramo `*_ggml`: as camadas GDN 0 a 2 (sem KV)
/// ficam idênticas ao F32 bit a bit, enquanto o modo emulado completo difere delas; a camada de atenção 3 muda só pelo arredondamento do cache.
#[test]
fn kv_f16_sozinho_nao_liga_o_emulado() {
    let p1 = dir_do_caso("G1_DUMP_P1", "g1-p1");
    let gguf = std::env::var_os("GROOT_GGUF").map(PathBuf::from).filter(|p| p.exists());
    assert!((gguf.is_some() && p1.is_some()) || !exige(), "LASTRO_EXIGE_MODELOS=1 e GROOT_GGUF ou o dump de p1 ausentes");
    let (Some(gguf), Some(p1)) = (gguf, p1) else {
        eprintln!("IGNORADO: GROOT_GGUF ou o dump de p1 ausente");
        return;
    };
    let c = ConjuntoGguf::abrir(&gguf).expect("abrir o Groot");
    let p = ParamsQwen35Moe::de_conjunto(&c).expect("parâmetros");
    let mut m = Modelo::carrega(&c, &p).expect("carregar o modelo");
    let cs = le_caso("p1", p1);
    let f32_ = roda(&mut m, &cs, false);
    let emu = roda(&mut m, &cs, true);
    m.usa_modo_emulado(false);
    m.usa_kv_f16(true);
    let mut kv = Vec::new();
    for s in 0..5 {
        let ent: Vec<u32> = if s == 0 { cs.prompt.clone() } else { vec![cs.argmax[s - 1]] };
        kv.push(m.avanca_traco(&ent).expect("avanca_traco"));
    }
    m.usa_kv_f16(false);
    for il in 0..3 {
        for s in 0..5 {
            for t in 0..f32_[s].entrada_len {
                assert_eq!(kv[s].tokens[t].l_out[il], f32_[s].saida.tokens[t].l_out[il], "kv_f16 sozinho mudou a camada GDN {il} (passo {s}, token {t})");
            }
        }
    }
    let difere = |a: &[f32], b: &[f32]| a.iter().zip(b).any(|(x, y)| x != y);
    assert!(difere(&emu[0].saida.tokens[0].l_out[0], &f32_[0].saida.tokens[0].l_out[0]) || difere(&emu[0].saida.tokens[1].l_out[0], &f32_[0].saida.tokens[1].l_out[0]), "o emulado deveria diferir do F32 na camada 0");
    assert!((0..5).any(|s| (0..f32_[s].entrada_len).any(|t| difere(&kv[s].tokens[t].l_out[3], &f32_[s].saida.tokens[t].l_out[3]))), "kv_f16 deveria mudar a atenção (camada 3)");
    assert!((0..5).any(|s| (0..f32_[s].entrada_len).any(|t| difere(&kv[s].tokens[t].l_out[3], &emu[s].saida.tokens[t].l_out[3]))), "kv_f16 sozinho não pode ser igual ao emulado");
}
