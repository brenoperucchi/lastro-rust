//! G4 sem GPU: o orçamento de VRAM com tamanhos reais. Variáveis: `GROOT_GGUF` (Groot Q8_0), `LASTRO_GRANITE_1B_HF` e
//! `LASTRO_GRANITE_3B_HF` (pastas do safetensors). Sem elas o teste se declara ignorado; `LASTRO_EXIGE_MODELOS=1` exige.
//! `LASTRO_G4_TABELA=<arquivo>` grava a tabela de contas (TSV).
use moe_rt::gguf::{ConjuntoGguf, ParamsQwen35Moe};
use moe_rt::model::Config as GraniteConfig;
use moe_rt::orcamento_g4::*;
use std::fmt::Write;
use std::path::PathBuf;

fn var(nome: &str) -> Option<PathBuf> {
    let exige = std::env::var("LASTRO_EXIGE_MODELOS").as_deref() == Ok("1");
    let r = std::env::var_os(nome).map(PathBuf::from).filter(|p| p.exists());
    assert!(r.is_some() || !exige, "LASTRO_EXIGE_MODELOS=1 e {nome} ausente");
    if r.is_none() {
        eprintln!("IGNORADO: {nome} ausente");
    }
    r
}

#[test]
fn groot_orcamento_com_tamanhos_do_gguf() {
    let Some(g) = var("GROOT_GGUF") else { return };
    let c = ConjuntoGguf::abrir(&g).expect("abrir");
    let p = ParamsQwen35Moe::de_conjunto(&c).expect("params");
    let n = p.camadas_sem_mtp() as usize;
    assert_eq!(n, 40);
    let inv = InventarioBytes::de_gguf(&c, n).expect("inventário");
    // confere com qual-runs/G3A-SIMULADOR-20261114/vram.tsv e com o plano do G3b
    assert_eq!(inv.denso + inv.outros, 1_555_540_480);
    assert_eq!(inv.output + inv.output_norm, 540_352_512);
    assert_eq!(inv.embedding, 540_344_320);
    assert_eq!(inv.experts, 17_112_760_320);
    assert_eq!(inv.mtp_ignorado, 470_140_928);
    let estado = PlanoEstado::de_params(&p).unwrap();
    assert_eq!((estado.n_atencao(), estado.n_gdn()), (10, 30));
    assert_eq!(estado.bytes_gdn(), Some(65_863_680));

    let lw = LargurasWorkspace::de_params(&p).expect("larguras");
    let vocab = c.tensor("token_embd.weight").unwrap().dims[1];
    let ws = bytes_workspace(&lw, p.embedding_length as u64, vocab, 512).expect("workspace");
    let base = ParamsOrcamento { vram_total: 12 * GIB, contexto_tokens: 4096, formato_kv: FormatoKv::F32, embedding_na_gpu: true, folga: GIB, pouso: 256 * MIB, tokens_por_passo: 512 };

    let mut tab = String::from("contexto\tformato_kv\tkv_bytes\tresidente_bytes\tsobra_cache_bytes\tsobra_cache_gib\n");
    for fmt in [FormatoKv::F32, FormatoKv::F16] {
        for ctx in [4096u64, 8192, 16384, 32768, 65536, 131072, 262144] {
            let o = orcamento(&inv, &estado, Some(ws), &ParamsOrcamento { contexto_tokens: ctx, formato_kv: fmt, ..base.clone() });
            let _ = writeln!(tab, "{ctx}\t{fmt:?}\t{}\t{}\t{}\t{:.3}", o.kv, o.residente_total, o.sobra_cache, o.sobra_cache as f64 / GIB as f64);
        }
    }
    let o = orcamento(&inv, &estado, Some(ws), &base);
    let _ = writeln!(tab, "# componentes em 4096 tokens, KV F32, embedding na GPU: denso={} output={} embedding={} kv={} gdn={} workspace={} folga={} pouso={} residente={} sobra={}", o.denso, o.output_e_norm, o.embedding, o.kv, o.estado_gdn, o.workspace, o.folga, o.pouso, o.residente_total, o.sobra_cache);
    let mut minimo = 2 * GIB; // cache mínimo para o contexto máximo ainda ser útil (declarado)
    for fmt in [FormatoKv::F32, FormatoKv::F16] {
        let m = contexto_maximo(&inv, &estado, Some(ws), &ParamsOrcamento { formato_kv: fmt, ..base.clone() }, minimo).unwrap();
        let _ = writeln!(tab, "# contexto maximo com >= {minimo} bytes de cache, {fmt:?}: {m} tokens");
    }
    minimo = 4 * GIB;
    let m = contexto_maximo(&inv, &estado, Some(ws), &base, minimo).unwrap();
    let _ = writeln!(tab, "# contexto maximo com >= {minimo} bytes de cache, F32: {m} tokens");
    eprintln!("{tab}");
    if let Some(f) = std::env::var_os("LASTRO_G4_TABELA") {
        std::fs::write(f, &tab).expect("gravar tabela");
    }

    // F32 custa o dobro do F16 no KV e nada no estado; o contexto de 262144 (context_length do arquivo) em F32 não cabe
    let f32_max = orcamento(&inv, &estado, Some(ws), &ParamsOrcamento { contexto_tokens: 262144, ..base.clone() });
    assert!(f32_max.estoura && !f32_max.invalido, "KV F32 de 262144 tokens deveria estourar 12 GiB");
    assert_eq!(f32_max.kv, 10 * 262144 * 1024 * 4);
    assert!(o.sobra_cache > 6 * GIB && !o.estoura);
    // contexto 2^52 com as dimensões reais: cada camada pede 2^64 bytes; tem de estourar, nunca dar a volta
    let enorme = orcamento(&inv, &estado, Some(ws), &ParamsOrcamento { contexto_tokens: 1 << 52, ..base.clone() });
    assert!(enorme.invalido && enorme.estoura && enorme.sobra_cache == 0);
}

fn granite(dir_var: &str) {
    let Some(d) = var(dir_var) else { return };
    let json: serde_json::Value = serde_json::from_slice(&std::fs::read(d.join("config.json")).unwrap()).unwrap();
    let c = GraniteConfig::from_json(&json).unwrap();
    // tamanho real em disco dos safetensors (BF16) contra a conta do config.json: só o cabeçalho de cada arquivo sobra
    let mut disco = 0u64;
    let mut arquivos = 0u64;
    for e in std::fs::read_dir(&d).unwrap() {
        let p = e.unwrap().path();
        if p.extension().is_some_and(|x| x == "safetensors") {
            disco += std::fs::metadata(&p).unwrap().len();
            arquivos += 1;
        }
    }
    let conta = granite_bytes_pesos_bf16(&c).expect("conta");
    assert!(disco >= conta && disco - conta < arquivos * (1 << 20), "disco {disco} contra conta {conta}");
    let e = PlanoEstado::de_granite(&c);
    assert_eq!((e.n_atencao(), e.n_gdn(), e.bytes_gdn()), (c.layers, 0, Some(0)));
    assert_eq!(e.kv_bytes_por_token(FormatoKv::F32), Some((c.layers * 2 * c.kv_heads * c.head_dim * 4) as u64));
}

#[test]
fn granite_1b_contra_safetensors() {
    granite("LASTRO_GRANITE_1B_HF");
}

#[test]
fn granite_3b_contra_safetensors() {
    granite("LASTRO_GRANITE_3B_HF");
}
