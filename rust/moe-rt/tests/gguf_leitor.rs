//! G0: o leitor GGUF contra arquivos reais. Os caminhos vêm de variáveis de ambiente; sem elas o teste se declara ignorado
//! (mensagem no stderr) e passa.
//!
//! - `LASTRO_GRANITE_1B_GGUF` + `LASTRO_GRANITE_1B_HF` (pasta do safetensors do mesmo modelo); idem `_3B_`.
//! - `GROOT_GGUF`: o Groot Q8_0, conferido contra `qual-runs/G1-REFERENCIA-20261114/manifesto-A-groot-q8.tsv`.
use moe_rt::gguf::{comparar_com_esperados, tensores_esperados, ConjuntoGguf, Gguf, ParamsQwen35Moe, Valor};
use moe_rt::weights::Checkpoint;
use std::collections::BTreeMap;
use std::path::PathBuf;

/// `LASTRO_EXIGE_MODELOS=1` transforma a ausência de um modelo em falha (sem ela, o teste se declara ignorado e passa).
fn var_arquivo(nome: &str) -> Option<PathBuf> {
    let exige = std::env::var("LASTRO_EXIGE_MODELOS").as_deref() == Ok("1");
    let r = var_arquivo_livre(nome);
    assert!(r.is_some() || !exige, "LASTRO_EXIGE_MODELOS=1 e {nome} ausente ou inexistente");
    r
}

fn var_arquivo_livre(nome: &str) -> Option<PathBuf> {
    match std::env::var_os(nome) {
        Some(v) if PathBuf::from(&v).exists() => Some(v.into()),
        Some(v) => {
            eprintln!("IGNORADO: {nome}={v:?} não existe");
            None
        }
        None => {
            eprintln!("IGNORADO: variável {nome} ausente");
            None
        }
    }
}

/// GGUF -> nome HF, só para o que se mapeia com certeza (granitemoe).
fn nome_hf(n: &str) -> Option<String> {
    match n {
        "token_embd.weight" => return Some("model.embed_tokens.weight".into()),
        "output_norm.weight" => return Some("model.norm.weight".into()),
        _ => {}
    }
    let r = n.strip_prefix("blk.")?;
    let (i, resto) = r.split_once('.')?;
    let hf = match resto {
        "attn_q.weight" => "self_attn.q_proj.weight",
        "attn_k.weight" => "self_attn.k_proj.weight",
        "attn_v.weight" => "self_attn.v_proj.weight",
        "attn_output.weight" => "self_attn.o_proj.weight",
        "attn_norm.weight" => "input_layernorm.weight",
        "ffn_norm.weight" => "post_attention_layernorm.weight",
        "ffn_down_exps.weight" => "block_sparse_moe.output_linear.weight",
        "ffn_gate_inp.weight" => "block_sparse_moe.router.layer.weight",
        _ => return None,
    };
    Some(format!("model.layers.{i}.{hf}"))
}

fn confere_granite(var_gguf: &str, var_hf: &str) {
    let (Some(gguf), Some(hf)) = (var_arquivo(var_gguf), var_arquivo(var_hf)) else { return };
    let g = Gguf::abrir(&gguf).expect("abrir GGUF");
    let ck = Checkpoint::open(&hf).expect("abrir safetensors");

    // Agrupado por forma (dims do GGUF invertidas = forma numpy): tudo que se mapeia tem a mesma contagem dos dois lados.
    let mut por_forma_gguf: BTreeMap<Vec<u64>, usize> = BTreeMap::new();
    let mut por_forma_hf: BTreeMap<Vec<u64>, usize> = BTreeMap::new();
    let mut mapeados = 0;
    for t in &g.tensores {
        let Some(h) = nome_hf(&t.nome) else { continue };
        let e = ck.index.get(&h).unwrap_or_else(|| panic!("{h} (de {}) não existe no safetensors", t.nome));
        let forma: Vec<u64> = t.dims.iter().rev().copied().collect();
        let forma_hf: Vec<u64> = e.shape.iter().map(|&d| d as u64).collect();
        assert_eq!(forma, forma_hf, "forma de {} contra {h}", t.nome);
        *por_forma_gguf.entry(forma).or_default() += 1;
        *por_forma_hf.entry(forma_hf).or_default() += 1;
        mapeados += 1;
    }
    assert_eq!(por_forma_gguf, por_forma_hf);
    assert!(mapeados >= 3);
    // Todo tensor mapeável do HF aparece no GGUF (nenhum some no meio do caminho).
    let n_camadas = g.tensores.iter().filter(|t| t.nome.ends_with(".attn_q.weight")).count();
    assert!(n_camadas > 0);
    let esperados = 2 + n_camadas * 8; // embed, norm, e 8 tensores mapeados por camada
    assert_eq!(mapeados, esperados, "tensores mapeados");
    // gate/up dos experts vêm separados no GGUF e juntos (input_linear) no HF.
    for i in 0..n_camadas {
        let il = &ck.index[&format!("model.layers.{i}.block_sparse_moe.input_linear.weight")].shape;
        let gate = g.tensor(&format!("blk.{i}.ffn_gate_exps.weight")).unwrap();
        let up = g.tensor(&format!("blk.{i}.ffn_up_exps.weight")).unwrap();
        assert_eq!(gate.dims, up.dims);
        assert_eq!(gate.dims.iter().rev().copied().collect::<Vec<_>>(), vec![il[0] as u64, il[1] as u64 / 2, il[2] as u64]);
    }
    assert_eq!(g.tensores.len(), mapeados + 2 * n_camadas);

    // Bytes: comparação dos valores (o GGUF guarda normas em F32 e o resto em BF16).
    let mut comparados = 0;
    for t in &g.tensores {
        let Some(h) = nome_hf(&t.nome) else { continue };
        let raw = g.ler_tensor_bytes(&t.nome).unwrap();
        assert_eq!(raw.len() as u64, t.bytes().unwrap());
        let (hv, _) = ck.bf16(&h).unwrap();
        let eq = match t.tipo.0 {
            30 => raw.chunks_exact(2).zip(&hv).all(|(a, b)| u16::from_le_bytes([a[0], a[1]]) == b.to_bits()),
            0 => raw.chunks_exact(4).zip(&hv).all(|(a, b)| f32::from_le_bytes([a[0], a[1], a[2], a[3]]) == f32::from(*b)),
            o => panic!("tipo inesperado {o} em {}", t.nome),
        };
        // q_proj/k_proj podem estar permutados pelo conversor; o resto precisa bater sempre.
        let permutavel = t.nome.contains("attn_q.") || t.nome.contains("attn_k.");
        if !permutavel {
            assert!(eq, "bytes de {} diferem de {h}", t.nome);
            comparados += 1;
        } else if eq {
            comparados += 1;
        }
    }
    eprintln!("{var_gguf}: {} tensores, {mapeados} mapeados, {comparados} comparados valor a valor", g.tensores.len());
    assert!(comparados >= 3 + 4 * n_camadas);
}

#[test]
fn granite_1b_contra_safetensors() {
    confere_granite("LASTRO_GRANITE_1B_GGUF", "LASTRO_GRANITE_1B_HF");
}

#[test]
fn granite_3b_contra_safetensors() {
    confere_granite("LASTRO_GRANITE_3B_GGUF", "LASTRO_GRANITE_3B_HF");
}

#[test]
fn groot_contra_manifesto() {
    let Some(caminho) = var_arquivo("GROOT_GGUF") else { return };
    let man = std::fs::read_to_string(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../qual-runs/G1-REFERENCIA-20261114/manifesto-A-groot-q8.tsv"))
        .expect("ler manifesto");
    let c = ConjuntoGguf::abrir(&caminho).expect("abrir Groot");
    let mut linhas = man.lines();
    assert_eq!(linhas.next(), Some("nome\ttipo\tdims\toffset\tbytes"));
    let mut n = 0;
    let mut soma = 0u64;
    for l in linhas {
        let f: Vec<&str> = l.split('\t').collect();
        assert_eq!(f.len(), 5, "{l}");
        let t = c.tensor(f[0]).unwrap_or_else(|| panic!("tensor {} ausente", f[0]));
        assert_eq!(t.tipo.nome(), f[1], "{}", f[0]);
        let dims: Vec<String> = t.dims.iter().map(|d| d.to_string()).collect();
        assert_eq!(dims.join("x"), f[2], "{}", f[0]);
        assert_eq!(t.offset.to_string(), f[3], "{}", f[0]);
        assert_eq!(t.bytes().unwrap().to_string(), f[4], "{}", f[0]);
        soma += t.bytes().unwrap();
        n += 1;
    }
    assert_eq!(n, 753);
    assert_eq!(c.n_tensores(), 753);
    assert_eq!(soma, c.soma_bytes().unwrap());
    let g = &c.partes[0];
    assert!(g.inicio_dados + soma <= g.tamanho);

    let p = ParamsQwen35Moe::de_conjunto(&c).unwrap();
    assert_eq!((p.block_count, p.embedding_length, p.head_count, p.head_count_kv), (41, 2048, 16, 2));
    assert_eq!((p.key_length, p.value_length), (256, Some(256)));
    assert_eq!((p.expert_count, p.expert_used_count), (128, 8));
    assert_eq!((p.expert_feed_forward_length, p.expert_shared_feed_forward_length), (512, 512));
    assert_eq!((p.ssm_conv_kernel, p.ssm_state_size, p.ssm_group_count, p.ssm_time_step_rank, p.ssm_inner_size), (4, 128, 16, 32, 4096));
    assert_eq!((p.full_attention_interval, p.rope_dimension_count, p.nextn_predict_layers), (Some(4), 64, 1));
    assert_eq!(p.rope_dimension_sections, vec![11, 11, 10, 0]);
    assert_eq!(p.rope_freq_base, 10000000.0);
    assert!((p.rms_eps - 9.999999974752427e-07).abs() < 1e-15);
    let rec = p.recurrent_layers.clone().expect("recurrent_layers");
    assert_eq!(rec.len(), 41);
    for (i, r) in rec.iter().enumerate() {
        assert_eq!(*r, !(i % 4 == 3 || i == 40), "camada {i}");
    }
    assert_eq!(p.camadas_sem_mtp(), 40);
    // tensores esperados batem exatamente com o índice real; a camada 40 é a única "não usada"
    let esp = tensores_esperados(&p).unwrap();
    let nomes: Vec<String> = c.tensores().map(|t| t.nome.clone()).collect();
    let (extras, faltam) = comparar_com_esperados(nomes.iter().map(|s| s.as_str()), &esp);
    assert!(extras.is_empty() && faltam.is_empty(), "extras {extras:?} faltam {faltam:?}");
    assert!(esp.nao_usados.iter().all(|n| n.starts_with("blk.40.")));
    assert!(esp.nao_usados.contains(&"blk.40.nextn.eh_proj.weight".to_string()));
    assert!(matches!(c.kv("tokenizer.ggml.tokens"), Some(Valor::Array { n: 248320, itens: None, .. })));

    // leitura real: um tensor pequeno (F32) e um bloco Q8_0 (primeiro e último byte conferidos por tamanho)
    let norm = c.ler_tensor_bytes("output_norm.weight").unwrap();
    assert_eq!(norm.len(), 8192);
    assert!(norm.chunks_exact(4).all(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]).is_finite()));
    let q = c.ler_tensor_bytes("blk.0.ffn_down_shexp.weight").unwrap();
    assert_eq!(q.len(), 512 * 2048 / 32 * 34);
    println!("OK Groot: {} tensores conferidos contra o manifesto, parâmetros e leitura", c.n_tensores());
}
