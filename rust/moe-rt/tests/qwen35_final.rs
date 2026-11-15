//! G2c: rodada FINAL do motor F32 contra o llama.cpp CPU, com o critério congelado (`qual-runs/G2-CRITERIO-20261114/`). Hoje só p3.
//!
//! O caso vem de `LASTRO_G2C_CASO` (padrão `p3`). O `p4` é RECUSADO a menos que `LASTRO_G2C_LIBERA_P4=1` esteja definida. O teste confere
//! `CRITERIO.sha256` da raiz do repositório, roda o motor (prefill numa chamada e 4 passos de decode forçados com o argmax do llama.cpp),
//! grava a saída em formato g1-dump (`s<passo>-l_out-<N>`, `s<passo>-ffn_moe_topk-<N>`, `s<passo>-result_output`, `ids.txt`, `tempos.txt`) e chama
//! `analisa-g2.py` (modo f32, com deriva). Não altera nenhum arquivo coberto pelo hash. Falha se o veredito não for PASSA.
//!
//! Variáveis: `GROOT_GGUF`, `G1_DUMP_<CASO>` (padrão `$TMPDIR/g1-<caso>`), `LASTRO_G2C_SAIDA` (pasta do dump do motor), `LASTRO_G2C_RESULTADO` (pasta dos
//! relatórios). Sem modelo/dump o teste se declara ignorado; `LASTRO_EXIGE_MODELOS=1` transforma isso em falha. Rodar com `--test-threads=1`.
use moe_rt::gguf::{ConjuntoGguf, ParamsQwen35Moe};
use moe_rt::qwen35_modelo::{top_k, Modelo};
use std::path::{Path, PathBuf};
use std::process::Command;

const D: usize = 2048;

fn escreve(dir: &Path, nome: &str, tipo: &str, ne: [usize; 4], bytes: Vec<u8>) {
    let nb = [4usize, 4 * ne[0], 4 * ne[0] * ne[1], 4 * ne[0] * ne[1] * ne[2]];
    std::fs::write(dir.join(format!("{nome}.raw")), &bytes).expect("gravar .raw");
    std::fs::write(
        dir.join(format!("{nome}.shape")),
        format!("type={tipo} ne={},{},{},{} nb={},{},{},{} bytes={}\n", ne[0], ne[1], ne[2], ne[3], nb[0], nb[1], nb[2], nb[3], bytes.len()),
    )
    .expect("gravar .shape");
}

#[test]
fn g2c_final_f32() {
    let caso = std::env::var("LASTRO_G2C_CASO").unwrap_or_else(|_| "p3".to_string());
    assert!(caso == "p3" || caso == "p4", "caso desconhecido: {caso}");
    assert!(caso != "p4" || std::env::var("LASTRO_G2C_LIBERA_P4").as_deref() == Ok("1"), "p4 RECUSADO: defina LASTRO_G2C_LIBERA_P4=1 explicitamente");
    let exige = std::env::var("LASTRO_EXIGE_MODELOS").as_deref() == Ok("1");
    let tmp = std::env::var_os("TMPDIR").map(PathBuf::from);
    let ref_dir = std::env::var_os(format!("G1_DUMP_{}", caso.to_uppercase())).map(PathBuf::from).or_else(|| tmp.as_ref().map(|t| t.join(format!("g1-{caso}")))).filter(|p| p.join("ids.txt").exists());
    let gguf = std::env::var_os("GROOT_GGUF").map(PathBuf::from).filter(|p| p.exists());
    let saida = std::env::var_os("LASTRO_G2C_SAIDA").map(PathBuf::from);
    let resultado = std::env::var_os("LASTRO_G2C_RESULTADO").map(PathBuf::from);
    assert!((gguf.is_some() && ref_dir.is_some() && saida.is_some() && resultado.is_some()) || !exige, "LASTRO_EXIGE_MODELOS=1 e variáveis/arquivos ausentes");
    // LASTRO_G2C_MODO: f32 (padrao, inalterado), emulado (p4, teste estrito, criterio 5.4) ou livre (p4, geracao livre de 16 tokens, criterio 5.6)
    let modo = std::env::var("LASTRO_G2C_MODO").unwrap_or_else(|_| "f32".to_string());
    assert!(["f32", "emulado", "livre"].contains(&modo.as_str()), "modo desconhecido: {modo}");
    assert!(modo == "f32" || caso == "p4", "emulado e livre so valem em p4");
    let suf = if modo == "f32" { String::new() } else { format!("-{modo}") };
    let (Some(gguf), Some(ref_dir), Some(saida), Some(resultado)) = (gguf, ref_dir, saida, resultado) else {
        eprintln!("IGNORADO: modelo, dump de referência ou pastas de saída ausentes");
        return;
    };
    let raiz = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().expect("raiz do repositório");
    let crit = raiz.join("qual-runs/G2-CRITERIO-20261114");
    // o critério congelado tem de estar íntegro
    let h = Command::new("sha256sum").arg("-c").arg("qual-runs/G2-CRITERIO-20261114/CRITERIO.sha256").current_dir(&raiz).output().expect("sha256sum");
    assert!(h.status.success(), "CRITERIO.sha256 não confere: {}", String::from_utf8_lossy(&h.stdout));

    // ids da referência
    let txt = std::fs::read_to_string(ref_dir.join("ids.txt")).expect("ids.txt");
    let mut prompt: Vec<u32> = Vec::new();
    let mut argmax: Vec<u32> = Vec::new();
    for l in txt.lines() {
        if let Some(r) = l.strip_prefix("prompt_ids:") {
            prompt = r.split_whitespace().map(|v| v.parse().expect("id")).collect();
        } else if l.starts_with("step ") {
            argmax.push(l.split_whitespace().nth(3).expect("argmax").parse().expect("argmax"));
        }
    }
    assert_eq!(argmax.len(), 5);
    eprintln!("caso {caso}: {} tokens no prompt", prompt.len());

    let c = ConjuntoGguf::abrir(&gguf).expect("abrir o Groot");
    let p = ParamsQwen35Moe::de_conjunto(&c).expect("parâmetros");
    let mut m = Modelo::carrega(&c, &p).expect("carregar o modelo");
    m.usa_modo_emulado(modo == "emulado");
    m.reset();
    std::fs::create_dir_all(&saida).expect("pasta do motor");
    if modo == "livre" {
        let t0 = std::time::Instant::now();
        let passos = m.gera_greedy_detalhado(&prompt, 16).expect("gera_greedy_detalhado");
        let seg = t0.elapsed().as_secs_f64();
        let mut ids = format!("prompt_ids: {}\n", prompt.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" "));
        for (s, p) in passos.iter().enumerate() {
            ids.push_str(&format!("step {s} argmax {} top1 {} top2 {} margin {}\n", p.token, p.top1, p.top2, p.top1 - p.top2));
        }
        std::fs::write(saida.join("ids-livre.txt"), ids).expect("ids-livre.txt");
        eprintln!("geracao livre: 16 tokens em {seg:.1} s");
        drop(m);
        std::fs::create_dir_all(&resultado).expect("pasta de resultado");
        let f32dir = PathBuf::from(std::env::var_os("LASTRO_G2C_SAIDA_F32").expect("LASTRO_G2C_SAIDA_F32 (dump da rodada 1)"));
        let r = Command::new("python3")
            .args(["-I", "-B"])
            .arg(crit.join("analisa-g2.py"))
            .arg("--criterio").arg(crit.join("criterio.txt"))
            .arg("--desvio").arg(crit.join("desvio-ii-b.tsv"))
            .arg("--ref").arg(&ref_dir)
            .arg("--motor").arg(&f32dir)
            .args(["--modo", "f32"])
            .arg("--livre-ref").arg(crit.join("ids-p4-livre16.txt"))
            .arg("--livre-motor").arg(saida.join("ids-livre.txt"))
            .output()
            .expect("analisa-g2.py");
        let out = String::from_utf8_lossy(&r.stdout).to_string() + &String::from_utf8_lossy(&r.stderr);
        std::fs::write(resultado.join("analise-p4-livre.txt"), &out).expect("gravar análise");
        std::fs::write(resultado.join("analise-p4-livre.rc"), format!("{}\n", r.status.code().unwrap_or(-1))).expect("gravar rc");
        std::fs::write(resultado.join("tempo-livre.txt"), format!("{seg:.3}\n")).expect("tempo");
        eprintln!("{out}");
        assert_eq!(r.status.code(), Some(0), "o analisador não deu PASSA (código {:?})", r.status.code());
        return;
    }
    let mut ids = format!("prompt_ids: {}\n", prompt.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" "));
    let mut tempos = String::new();
    for s in 0..5usize {
        let ent: Vec<u32> = if s == 0 { prompt.clone() } else { vec![argmax[s - 1]] };
        let sa = m.avanca_traco(&ent).expect("avanca_traco");
        let tempo: f64 = m.tempos_por_token().iter().sum();
        let n_tok = ent.len();
        for il in 0..40 {
            let faixa = if s == 0 && il == 39 { n_tok - 1..n_tok } else { 0..n_tok };
            let mut lo = Vec::with_capacity(faixa.len() * D * 4);
            let mut tk = Vec::with_capacity(faixa.len() * 32);
            for t in faixa.clone() {
                sa.tokens[t].l_out[il].iter().for_each(|v| lo.extend_from_slice(&v.to_le_bytes()));
                assert_eq!(sa.tokens[t].topk[il].len(), 8);
                sa.tokens[t].topk[il].iter().for_each(|v| tk.extend_from_slice(&(*v as i32).to_le_bytes()));
            }
            escreve(&saida, &format!("s{s}-l_out-{il}"), "f32", [D, faixa.len(), 1, 1], lo);
            escreve(&saida, &format!("s{s}-ffn_moe_topk-{il}"), "i32", [8, faixa.len(), 1, 1], tk);
        }
        let lg: Vec<u8> = sa.logits.iter().flat_map(|v| v.to_le_bytes()).collect();
        escreve(&saida, &format!("s{s}-result_output"), "f32", [sa.logits.len(), 1, 1, 1], lg);
        let t = top_k(&sa.logits, 2);
        ids.push_str(&format!("step {s} argmax {} top1 {} top2 {} margin {}\n", t[0].0, t[0].1, t[1].1, t[0].1 - t[1].1));
        tempos.push_str(&format!("{s} {n_tok} {tempo:.3}\n"));
        eprintln!("passo {s}: {n_tok} tokens em {tempo:.1} s");
    }
    std::fs::write(saida.join("ids.txt"), ids).expect("ids.txt do motor");
    std::fs::write(saida.join("tempos.txt"), tempos).expect("tempos.txt");
    drop(m);

    std::fs::create_dir_all(&resultado).expect("pasta de resultado");
    let r = Command::new("python3")
        .args(["-I", "-B"])
        .arg(crit.join("analisa-g2.py"))
        .arg("--criterio").arg(crit.join("criterio.txt"))
        .arg("--desvio").arg(crit.join("desvio-ii-b.tsv"))
        .arg("--ref").arg(&ref_dir)
        .arg("--motor").arg(&saida)
        .args(["--modo", if modo == "emulado" { "emulado" } else { "f32" }])
        .arg("--saida-md").arg(resultado.join(format!("analise-{caso}{suf}.md")))
        .arg("--saida-tsv").arg(resultado.join(format!("analise-{caso}{suf}.tsv")))
        .arg("--deriva").arg(resultado.join(format!("deriva-{caso}{suf}.tsv")))
        .output()
        .expect("analisa-g2.py");
    let out = String::from_utf8_lossy(&r.stdout).to_string() + &String::from_utf8_lossy(&r.stderr);
    std::fs::write(resultado.join(format!("analise-{caso}{suf}.txt")), &out).expect("gravar análise");
    std::fs::write(resultado.join(format!("analise-{caso}{suf}.rc")), format!("{}\n", r.status.code().unwrap_or(-1))).expect("gravar rc");
    eprintln!("{out}");
    assert_eq!(r.status.code(), Some(0), "o analisador não deu PASSA (código {:?}); ver {}", r.status.code(), resultado.display());
}
