//! G5: tokenizador BPE do Groot lido do GGUF, conferido contra o `llama-tokenize` do build de referência de CPU.
//!
//! - Sem `GROOT_GGUF` os testes que precisam do vocabulário se declaram ignorados; `LASTRO_EXIGE_MODELOS=1` os transforma em falha.
//! - As fixtures (`qual-runs/G5-TOKENIZADOR-20261114/fixtures/ids-llamacpp.tsv`) são geradas por `gera-fixtures.sh` a partir do
//!   corpus em `corpus/*.txt`. O vocabulário só existe no GGUF, então a fixture sozinha não basta para o encode; o que roda sem o
//!   modelo é a leitura da fixture, a cobertura do pré-tokenizador sobre o corpus e a coerência entre variantes.
//! - `diferencial_ao_vivo` roda o `llama-tokenize` em textos pseudoaleatórios (precisa de `LLAMA`, ou de `LASTRO_REF_BUILD/bin`).
use moe_rt::tokenizador::groot::{pre_tokeniza_qwen35, TokenizadorGguf};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

fn exige() -> bool {
    std::env::var("LASTRO_EXIGE_MODELOS").as_deref() == Ok("1")
}

fn raiz_g5() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../qual-runs/G5-TOKENIZADOR-20261114")
}

fn raiz_g1() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../qual-runs/G1-REFERENCIA-20261114")
}

fn groot() -> Option<&'static TokenizadorGguf> {
    static T: OnceLock<Option<TokenizadorGguf>> = OnceLock::new();
    T.get_or_init(|| {
        let p = std::env::var_os("GROOT_GGUF").map(PathBuf::from).filter(|p| p.exists());
        assert!(p.is_some() || !exige(), "LASTRO_EXIGE_MODELOS=1 e GROOT_GGUF ausente ou inexistente");
        let p = p?;
        match TokenizadorGguf::de_gguf(&p) {
            Ok(t) => Some(t),
            Err(e) => panic!("carregar o tokenizador de {}: {e}", p.display()),
        }
    })
    .as_ref()
}

fn ignora(motivo: &str) {
    eprintln!("IGNORADO: {motivo}");
}

fn parse_ids(s: &str) -> Vec<u32> {
    let s = s.trim().trim_start_matches('[').trim_end_matches(']').trim();
    if s.is_empty() {
        return Vec::new();
    }
    s.split(',').map(|x| x.trim().parse::<u32>().unwrap_or_else(|e| panic!("id inválido {x:?}: {e}"))).collect()
}

/// (arquivo, variante) -> ids
fn le_fixtures() -> BTreeMap<(String, String), Vec<u32>> {
    let p = raiz_g5().join("fixtures/ids-llamacpp.tsv");
    let txt = std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("ler {}: {e}", p.display()));
    let mut m = BTreeMap::new();
    for l in txt.lines().filter(|l| !l.starts_with('#') && !l.is_empty()) {
        let c: Vec<&str> = l.split('\t').collect();
        assert_eq!(c.len(), 3, "linha de fixture malformada: {l}");
        let antigo = m.insert((c[0].to_string(), c[1].to_string()), parse_ids(c[2]));
        assert!(antigo.is_none(), "fixture duplicada: {l}");
    }
    m
}

fn corpus() -> Vec<(String, String)> {
    let dir = raiz_g5().join("corpus");
    let mut v: Vec<(String, String)> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("ler {}: {e}", dir.display()))
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().is_some_and(|x| x == "txt"))
        .map(|e| {
            let n = e.file_name().to_string_lossy().into_owned();
            let t = std::fs::read_to_string(e.path()).unwrap_or_else(|e| panic!("corpus {n} não é UTF-8: {e}"));
            (n, t)
        })
        .collect();
    v.sort();
    v
}

/// Trecho legível ao redor de um índice de token, para o relatório de divergência.
fn trecho(t: &TokenizadorGguf, ids: &[u32], i: usize) -> String {
    let ini = i.saturating_sub(3);
    let fim = (i + 4).min(ids.len());
    ids[ini..fim]
        .iter()
        .map(|&id| format!("{id}={:?}", t.texto_do_token(id).map(|b| String::from_utf8_lossy(b).into_owned()).unwrap_or_default()))
        .collect::<Vec<_>>()
        .join(" ")
}

fn primeira_divergencia(t: &TokenizadorGguf, nosso: &[u32], ref_: &[u32]) -> Option<String> {
    let n = nosso.len().min(ref_.len());
    for i in 0..n {
        if nosso[i] != ref_[i] {
            return Some(format!(
                "no índice {i}: nosso {} ref {}; nosso [{}] ref [{}]",
                nosso[i],
                ref_[i],
                trecho(t, nosso, i),
                trecho(t, ref_, i)
            ));
        }
    }
    if nosso.len() != ref_.len() {
        return Some(format!("tamanhos diferentes: nosso {} ref {} (prefixo igual)", nosso.len(), ref_.len()));
    }
    None
}

// ---------------------------------------------------------------------------------------------------------------------

#[test]
fn fixtures_bem_formadas_e_coerentes() {
    let f = le_fixtures();
    let arquivos = corpus();
    assert!(arquivos.len() >= 15, "corpus pequeno demais: {}", arquivos.len());
    for (n, _) in &arquivos {
        for v in ["padrao", "sem-bos", "sem-especiais"] {
            assert!(f.contains_key(&(n.clone(), v.to_string())), "falta fixture {n} / {v}");
        }
        // add_bos_token do Groot é falso: --no-bos não muda nada
        assert_eq!(f[&(n.clone(), "padrao".to_string())], f[&(n.clone(), "sem-bos".to_string())], "{n}: padrao != sem-bos");
    }
    assert_eq!(f.len(), arquivos.len() * 3);
    assert_eq!(f[&("10-vazio.txt".to_string(), "padrao".to_string())], Vec::<u32>::new());
    // o cabeçalho registra o hash da ferramenta
    let txt = std::fs::read_to_string(raiz_g5().join("fixtures/ids-llamacpp.tsv")).unwrap_or_default();
    assert!(txt.lines().any(|l| l.starts_with("# llama-tokenize sha256 ") && l.len() > 30));
}

#[test]
fn pre_tokenizador_cobre_o_corpus_sem_modelo() {
    for (n, t) in corpus() {
        let partes = pre_tokeniza_qwen35(&t);
        assert_eq!(partes.concat(), t, "{n}: os pedaços não reconstroem o texto");
        assert!(partes.iter().all(|p| !p.is_empty()), "{n}: pedaço vazio");
    }
}

#[test]
fn metadados_do_groot() {
    let Some(t) = groot() else { return ignora("GROOT_GGUF ausente") };
    assert_eq!(t.modelo(), "gpt2");
    assert_eq!(t.pre(), "qwen35");
    assert_eq!(t.tamanho_vocabulario(), 248320);
    assert_eq!(t.id_bos(), Some(248044));
    assert_eq!(t.id_eos(), Some(248046));
    assert_eq!(t.id_pad(), Some(248044));
    assert!(!t.adiciona_bos() && !t.adiciona_eos());
    assert!(t.nfc_declarado(), "o GGUF declara normalizer.nfc = true (e o llama.cpp BPE não o aplica)");
    let tpl = t.chat_template().expect("tokenizer.chat_template");
    assert!(tpl.len() > 500 && tpl.contains("<|im_start|>") && tpl.contains("add_generation_prompt"), "template inesperado: {} bytes", tpl.len());
    assert_eq!(t.id_do_texto(b"<|im_end|>"), Some(248046));
    assert_eq!(t.codifica("<|im_start|>", false, true), vec![t.id_do_texto(b"<|im_start|>").unwrap_or(u32::MAX)]);
}

#[test]
fn corpus_bate_com_llama_tokenize() {
    let Some(t) = groot() else { return ignora("GROOT_GGUF ausente") };
    let f = le_fixtures();
    let mut divergencias = Vec::new();
    let mut total = 0;
    for (n, txt) in corpus() {
        for (v, parse) in [("padrao", true), ("sem-bos", true), ("sem-especiais", false)] {
            let no_bos = v == "sem-bos";
            // o llama-tokenize passa add_special = add_bos do modelo && !--no-bos
            let nosso = t.codifica(&txt, t.adiciona_bos() && !no_bos, parse);
            let ref_ = &f[&(n.clone(), v.to_string())];
            total += 1;
            if let Some(d) = primeira_divergencia(t, &nosso, ref_) {
                divergencias.push(format!("{n} [{v}] {d}"));
            }
        }
    }
    eprintln!("corpus: {total} casos, {} divergências", divergencias.len());
    assert!(divergencias.is_empty(), "divergências do corpus:\n{}", divergencias.join("\n"));
}

#[test]
fn bos_explicito_e_opcoes() {
    let Some(t) = groot() else { return ignora("GROOT_GGUF ausente") };
    // add_bos_token = false: add_especiais não põe nada, como o llama-tokenize padrão faz com este modelo
    assert_eq!(t.codifica("oi", true, false), t.codifica("oi", false, false));
    assert!(t.codifica("", true, true).is_empty());
    // com parse_especiais = false, um especial CONTROL escrito no texto vira texto comum (vários tokens)
    let literal = t.codifica("<|im_end|>", false, false);
    assert!(literal.len() > 1, "{literal:?}");
    assert_eq!(t.codifica("<|im_end|>", false, true), vec![248046]);
}

#[test]
fn ida_e_volta_e_decodificacao() {
    let Some(t) = groot() else { return ignora("GROOT_GGUF ausente") };
    for (n, txt) in corpus() {
        for parse in [false, true] {
            let ids = t.codifica(&txt, false, parse);
            let volta = t.decodifica_bytes(&ids, true).expect("decodifica");
            assert_eq!(volta, txt.as_bytes(), "{n} (parse_especiais={parse}): decode(encode(x)) != x");
        }
    }
    // sem renderizar especiais, os CONTROL somem e os demais pedaços ficam
    let ids = t.codifica("a<|im_start|>b<|im_end|>c", false, true);
    assert_eq!(t.decodifica(&ids, true).unwrap_or_default(), "a<|im_start|>b<|im_end|>c");
    assert_eq!(t.decodifica(&ids, false).unwrap_or_default(), "abc");
    assert!(t.decodifica(&[u32::MAX], true).is_err());
    // uma sequência UTF-8 cortada entre tokens vira U+FFFD na String e fica exata em bytes
    let emoji = t.codifica("😀", false, false);
    if emoji.len() > 1 {
        let parcial = t.decodifica(&emoji[..1], true).unwrap_or_default();
        assert!(parcial.contains('\u{FFFD}'));
    }
}

#[test]
fn cada_especial_vira_um_unico_id() {
    let Some(t) = groot() else { return ignora("GROOT_GGUF ausente") };
    let mut falhas = Vec::new();
    for &id in t.ids_especiais() {
        let Some(txt) = t.texto_do_token(id).and_then(|b| std::str::from_utf8(b).ok()) else { continue };
        let ids = t.codifica(txt, false, true);
        // textos duplicados no vocabulário caem no primeiro por tamanho/id; só reportamos quando o texto é único
        if ids != [id] && t.ids_especiais().iter().filter(|&&o| t.texto_do_token(o) == t.texto_do_token(id)).count() == 1 {
            falhas.push(format!("{id} {txt:?} -> {ids:?}"));
        }
    }
    eprintln!("especiais verificados: {}", t.ids_especiais().len());
    assert!(falhas.is_empty(), "{}", falhas.join("\n"));
}

fn le_ids_g1(arq: &Path) -> Option<Vec<u32>> {
    let txt = std::fs::read_to_string(arq).ok()?;
    let l = txt.lines().next()?;
    let resto = l.strip_prefix("prompt_ids:")?;
    Some(resto.split_whitespace().map(|x| x.parse::<u32>().unwrap_or_else(|e| panic!("id {x:?}: {e}"))).collect())
}

/// O teste mais importante: os ids dos prompts p1/p2/p3 que o `g1-dump` usou (add_special = add_bos do modelo, parse_special = falso,
/// prompt passado por `-p "$(cat arquivo)"`, o que apaga as quebras de linha finais).
#[test]
fn prompts_do_g1_dao_os_mesmos_ids() {
    let Some(t) = groot() else { return ignora("GROOT_GGUF ausente") };
    let cache = std::env::var_os("LASTRO_TESTES_CACHE")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache/lastro-testes")));
    let mut conferidos = 0;
    for (p, nome) in [("p1", "p1-curto"), ("p2", "p2-medio"), ("p3", "p3-longo")] {
        let bruto = std::fs::read_to_string(raiz_g1().join(format!("prompts/{nome}.txt"))).expect("prompt do G1");
        let prompt = bruto.trim_end_matches('\n');
        let versionado = le_ids_g1(&raiz_g1().join(format!("resultados/ids-{p}.txt"))).expect("ids versionados do G1");
        let nosso = t.codifica(prompt, t.adiciona_bos(), false);
        assert_eq!(nosso, versionado, "{p}: ids diferem dos versionados em resultados/ids-{p}.txt; {:?}", primeira_divergencia(t, &nosso, &versionado));
        conferidos += 1;
        // os mesmos prompts não têm tokens especiais escritos: parse_especiais ligado dá o mesmo
        assert_eq!(t.codifica(prompt, t.adiciona_bos(), true), nosso, "{p}: parse_especiais mudou o resultado");
        // e as pastas g1-* do cache local (a rodada que gerou os logits), quando existirem
        if let Some(c) = &cache {
            if let Some(local) = le_ids_g1(&c.join(format!("g1-{p}/ids.txt"))) {
                assert_eq!(nosso, local, "{p}: ids diferem de g1-{p}/ids.txt do cache");
                conferidos += 1;
            }
        }
        // o texto volta exato
        let volta = t.decodifica_bytes(&nosso, true).expect("decodifica");
        assert_eq!(volta, prompt.as_bytes(), "{p}: decode(encode(prompt)) != prompt");
    }
    eprintln!("prompts do G1: {conferidos} conferências de ids");
    assert!(conferidos >= 3);
}

// ---------------------------------------------------------------------------------------------------------------------

struct Lcg(u64);
impl Lcg {
    fn prox(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
}

const PEDACOS: &[&str] = &[
    "a", "bc", "Hello", " world", "  ", " ", "\n", "\n\n", "\r\n", "\t", "0", "12", "3456", "'s", "'", "'LL", "'re", "don't", ".", "...", ",", "!?", "-", "_", "/", "\\", "(", ")", "{}", "<", "|>", "<|im_start|>",
    "<|im_end|>", "<think>", "</think>", "<|endoftext|>", "<tool_call>", "ç", "ã", "é", "ção", "Pá", "e\u{301}", "日本語", "한국어", "😀", "👍🏽", "\u{a0}", "\u{3000}", "\u{85}", "\u{200b}", "\u{2028}", "ि", "٣", "Ⅷ", "½",
    "\u{e0000}", "\u{fffd}", "http://x.y/z?a=b&c=d", "fn main() {", "    ", "x ", " y", "É", "Ωμέγα", "שלום", "مرحبا",
];

/// Compara com o `llama-tokenize` ao vivo em textos pseudoaleatórios (semente fixa), nas duas opções de tokens especiais.
#[test]
fn diferencial_ao_vivo() {
    let Some(t) = groot() else { return ignora("GROOT_GGUF ausente") };
    let ferr = std::env::var_os("LLAMA")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("LASTRO_REF_BUILD").map(|b| PathBuf::from(b).join("bin")))
        .map(|d| d.join("llama-tokenize"))
        .filter(|p| p.exists());
    let Some(ferr) = ferr else {
        assert!(!exige(), "LASTRO_EXIGE_MODELOS=1 e llama-tokenize ausente (LLAMA ou LASTRO_REF_BUILD)");
        return ignora("llama-tokenize ausente (defina LLAMA)");
    };
    let modelo = std::env::var_os("GROOT_GGUF").map(PathBuf::from).unwrap_or_default();
    let n: usize = std::env::var("LASTRO_G5_N").ok().and_then(|s| s.parse().ok()).unwrap_or(200);
    let tmp = std::env::var_os("TMPDIR").map(PathBuf::from).unwrap_or_else(std::env::temp_dir);
    let arq = tmp.join(format!("g5-diferencial-{}.txt", std::process::id()));
    let mut rng = Lcg(0x6735_2026);
    let mut divergencias = Vec::new();
    let mut casos = 0;
    for k in 0..n {
        let np = 1 + (rng.prox() % 24) as usize;
        let mut txt = String::new();
        for _ in 0..np {
            txt.push_str(PEDACOS[(rng.prox() as usize) % PEDACOS.len()]);
        }
        std::fs::write(&arq, txt.as_bytes()).expect("gravar texto");
        for (parse, flag) in [(true, None), (false, Some("--no-parse-special"))] {
            let mut cmd = Command::new(&ferr);
            cmd.env("CUDA_VISIBLE_DEVICES", "").arg("-m").arg(&modelo).arg("-f").arg(&arq).args(["--no-escape", "--ids", "--log-disable"]);
            if let Some(f) = flag {
                cmd.arg(f);
            }
            let saida = cmd.output().expect("rodar llama-tokenize");
            assert!(saida.status.success(), "llama-tokenize falhou no caso {k}");
            let ref_ = parse_ids(&String::from_utf8_lossy(&saida.stdout));
            let nosso = t.codifica(&txt, t.adiciona_bos(), parse);
            casos += 1;
            if let Some(d) = primeira_divergencia(t, &nosso, &ref_) {
                divergencias.push(format!("caso {k} parse={parse} texto={txt:?}: {d}"));
            }
        }
    }
    let _ = std::fs::remove_file(&arq);
    eprintln!("diferencial: {casos} casos, {} divergências", divergencias.len());
    assert!(divergencias.is_empty(), "divergências ao vivo:\n{}", divergencias.join("\n"));
}
