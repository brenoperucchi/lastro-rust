//! G2d: checagem CAMADA A CAMADA do motor F32 (CPU, sem emulação) com a entrada de cada camada tirada do dump do llama.cpp (teacher forcing,
//! sem efeito cascata). Critério: `qual-runs/G2D-CAMADA-A-CAMADA-20261114/criterio.txt`; analisador: `analisa-g2d.py` da mesma pasta.
//!
//! Para cada camada N (0 a 39) e cada passo s (0 a 4): a entrada de cada token é o `l_out-(N-1)` do dump (camada 0: o embedding do id do token,
//! `Modelo::embedding`, igual a `get_rows` do ggml; o dump de p3 não traz `model.input_embed`). O motor roda SÓ a camada N (`forward_camada_isolada`,
//! token a token, como o `Modelo` faz). O estado recorrente (GDN) e o KV da camada N são os do PRÓPRIO motor (acumulam entre os passos desta camada,
//! começam zerados no passo 0). Grava `s<passo>-l_out-<N>` e `s<passo>-ffn_moe_topk-<N>` em formato g1-dump; quem decide é o analisador.
//! Camada 39 no passo 0: roda todos os tokens (precisa do estado), grava só o último, como o dump do llama.cpp.
//!
//! Variáveis: `GROOT_GGUF`, `G1_DUMP_<CASO>` (padrão `$TMPDIR/g1-<caso>`), `LASTRO_G2D_CASO` (p1, p2, p3 ou p4; padrão p1), `LASTRO_G2D_SAIDA` (pasta do dump
//! do motor). p3 e p4 só rodam com o critério novo congelado (`CRITERIO.sha256` da pasta G2D conferido, mais o do G2); p4 exige ainda `LASTRO_G2D_LIBERA_P4=1`.
//! Sem modelo/dump o teste se declara ignorado; `LASTRO_EXIGE_MODELOS=1` transforma isso em falha. Rodar com `--test-threads=1`.
use moe_rt::gguf::{ConjuntoGguf, ParamsQwen35Moe};
use moe_rt::qwen35_modelo::Modelo;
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

/// Lê um tensor f32 contíguo do dump (`ne0 = D`) pelos strides do `.shape` e devolve (n_tokens, valores).
fn le_l_out(dir: &Path, nome: &str) -> Result<(usize, Vec<f32>), String> {
    let shape = std::fs::read_to_string(dir.join(format!("{nome}.shape"))).map_err(|e| format!("{nome}.shape: {e}"))?;
    let campo = |k: &str| -> Result<String, String> {
        shape.split_whitespace().find_map(|t| t.strip_prefix(k)).map(|s| s.to_string()).ok_or_else(|| format!("{nome}: campo {k} ausente"))
    };
    let nums = |s: String| -> Result<Vec<usize>, String> { s.split(',').map(|v| v.parse::<usize>().map_err(|e| format!("{nome}: {e}"))).collect() };
    let (tipo, ne, nb) = (campo("type=")?, nums(campo("ne=")?)?, nums(campo("nb=")?)?);
    if tipo != "f32" || ne.len() != 4 || nb.len() != 4 || ne[0] != D || ne[2] != 1 || ne[3] != 1 || nb[0] != 4 || nb[1] != 4 * D {
        return Err(format!("{nome}: descritor inesperado ({shape})"));
    }
    let raw = std::fs::read(dir.join(format!("{nome}.raw"))).map_err(|e| format!("{nome}.raw: {e}"))?;
    if raw.len() != 4 * D * ne[1] {
        return Err(format!("{nome}: tamanho do .raw incoerente"));
    }
    Ok((ne[1], raw.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()))
}

fn confere_hash(raiz: &Path, rel: &str) {
    let h = Command::new("sha256sum").arg("-c").arg(rel).current_dir(raiz).output().expect("sha256sum");
    assert!(h.status.success(), "{rel} não confere: {}", String::from_utf8_lossy(&h.stdout));
}

#[test]
fn g2d_camada_a_camada_f32() {
    let caso = std::env::var("LASTRO_G2D_CASO").unwrap_or_else(|_| "p1".to_string());
    assert!(["p1", "p2", "p3", "p4"].contains(&caso.as_str()), "caso desconhecido: {caso}");
    let exige = std::env::var("LASTRO_EXIGE_MODELOS").as_deref() == Ok("1");
    let tmp = std::env::var_os("TMPDIR").map(PathBuf::from);
    let ref_dir = std::env::var_os(format!("G1_DUMP_{}", caso.to_uppercase())).map(PathBuf::from).or_else(|| tmp.as_ref().map(|t| t.join(format!("g1-{caso}")))).filter(|p| p.join("ids.txt").exists());
    let gguf = std::env::var_os("GROOT_GGUF").map(PathBuf::from).filter(|p| p.exists());
    let saida = std::env::var_os("LASTRO_G2D_SAIDA").map(PathBuf::from);
    assert!((gguf.is_some() && ref_dir.is_some() && saida.is_some()) || !exige, "LASTRO_EXIGE_MODELOS=1 e variáveis/arquivos ausentes");
    let (Some(gguf), Some(ref_dir), Some(saida)) = (gguf, ref_dir, saida) else {
        eprintln!("IGNORADO: modelo, dump de referência ou pasta de saída ausentes");
        return;
    };
    if caso == "p3" || caso == "p4" {
        let raiz = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().expect("raiz do repositório");
        confere_hash(&raiz, "qual-runs/G2-CRITERIO-20261114/CRITERIO.sha256");
        confere_hash(&raiz, "qual-runs/G2D-CAMADA-A-CAMADA-20261114/CRITERIO.sha256");
    }
    assert!(caso != "p4" || std::env::var("LASTRO_G2D_LIBERA_P4").as_deref() == Ok("1"), "p4 RECUSADO: defina LASTRO_G2D_LIBERA_P4=1 explicitamente");

    let txt = std::fs::read_to_string(ref_dir.join("ids.txt")).expect("ids.txt");
    let (mut prompt, mut argmax): (Vec<u32>, Vec<u32>) = (Vec::new(), Vec::new());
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
    m.usa_modo_emulado(false);
    std::fs::create_dir_all(&saida).expect("pasta do motor");
    let ids_passo: Vec<Vec<u32>> = (0..5).map(|s| if s == 0 { prompt.clone() } else { vec![argmax[s - 1]] }).collect();
    let t0 = std::time::Instant::now();
    for il in 0..40usize {
        m.reset();
        let mut pos = 0usize;
        for s in 0..5usize {
            let ids = &ids_passo[s];
            let n_tok = ids.len();
            let entrada: Vec<f32> = if il == 0 {
                ids.iter().flat_map(|&i| m.embedding(i).expect("embedding")).collect()
            } else {
                let (n, v) = le_l_out(&ref_dir, &format!("s{s}-l_out-{}", il - 1)).unwrap_or_else(|e| panic!("{e}"));
                assert_eq!(n, n_tok, "s{s}-l_out-{}: tokens do dump diferem do passo", il - 1);
                v
            };
            assert_eq!(entrada.len(), n_tok * D);
            let faixa = if s == 0 && il == 39 { n_tok - 1..n_tok } else { 0..n_tok };
            let mut lo = Vec::with_capacity(faixa.len() * D * 4);
            let mut tk = Vec::with_capacity(faixa.len() * 32);
            for t in 0..n_tok {
                let mut x = entrada[t * D..(t + 1) * D].to_vec();
                let tr = m.forward_camada_isolada(il, &mut x, pos + t).expect("forward_camada_isolada");
                if faixa.contains(&t) {
                    x.iter().for_each(|v| lo.extend_from_slice(&v.to_le_bytes()));
                    let topk = &tr.iter().find(|(n, _)| *n == "ffn_moe_topk").expect("traço sem ffn_moe_topk").1;
                    assert_eq!(topk.len(), 8);
                    topk.iter().for_each(|v| tk.extend_from_slice(&(*v as i32).to_le_bytes()));
                }
            }
            pos += n_tok;
            escreve(&saida, &format!("s{s}-l_out-{il}"), "f32", [D, faixa.len(), 1, 1], lo);
            escreve(&saida, &format!("s{s}-ffn_moe_topk-{il}"), "i32", [8, faixa.len(), 1, 1], tk);
        }
        eprintln!("camada {il} pronta ({:.0} s)", t0.elapsed().as_secs_f64());
    }
    std::fs::write(saida.join("ids.txt"), format!("prompt_ids: {}\n", prompt.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" "))).expect("ids.txt do motor");
}
