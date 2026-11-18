//! Unidade B (cópia de experts do cache): `LASTRO_CACHE` = `ref` | `paralelo` (`cache_copia`: o `memcpy` mmap -> staging pinned dividido entre fios), medida no modelo completo
//! (Groot-19B-A3B Q8_0, mesmo carregamento, mesmo orçamento de 12 GiB e mesmo cache de experts do G4e a G14) com as DUAS chaves alternadas na mesma execução e sobre o mesmo
//! modelo carregado, em QUATRO prompts (p2, p4, p1: prefill + 16 passos de decode; p3: prefill de 2.217 tokens + 4 passos). Os experts ficam em `v2a`, o gemv denso em `v2a`, o
//! agrupamento dos experts no padrão do motor (`grade`) e o rascunho em `ref` (padrão) nos dois modos: só a cópia dos experts muda. Critério:
//! `qual-runs/B-CACHE-EXPERTS-20261117/CRITERIO.md` (congelado antes dos dados). É uma MEDIDA com regra fixa, não uma aprovação de produto.
//!
//! O carregamento, as constantes, a leitura do dump e as regras de VRAM e de logits são os de `fechamento_g4e.rs` (incluído como módulo; nada é copiado). A chave da cópia é fixada por
//! pedido com `cache_copia::define_chave`; os fios, uma vez, com `define_fios`; `LASTRO_GEMV`, `LASTRO_GEMV_EXPERT`, `LASTRO_EXPERTS_GRADE`, `LASTRO_RASCUNHO`, `LASTRO_CACHE` e
//! `LASTRO_CACHE_FIOS` NÃO podem estar definidas no ambiente. Evidência de que cada caminho rodou: os contadores de pedaços de `cache_copia` por chave (o resultado de `paralelo` é esperado bit
//! a bit igual ao de `ref`, então o hash não prova nada) conferidos contra as cópias e os bytes do próprio dispositivo. Depois dos 21 pedidos, seis pedidos de CONTAGEM (p2, p4 e p3, `ref` e
//! `paralelo`, perfil em modo parede, só o prefill) gravam o tempo de G1 (`cache_pedir`, inclusivo) e as operações do cache por token; eles não entram na estatística de tempo.
//!
//! Variáveis (as do G4e, mais uma): `LASTRO_B_SAIDA` = prefixo dos arquivos de saída (dois arquivos NOVOS: `.resumo.tsv` e `.passos.tsv`).
//! Teste de GPU (`#[ignore]`, só com `LASTRO_GPU_TESTES=1`): `gpu_b_integra`. Os testes puros (sem GPU) conferem o roteiro, os limites cruzados e a regra de divergência de ids.
#![allow(dead_code)]
#[path = "fechamento_g4e.rs"]
mod g4e;

use g4e::*;
use moe_rt::cache_experts::*;
use moe_rt::experts_grade::{chave_grade, contadores as contadores_experts};
use moe_rt::rascunho_fixo::{chave as chave_rascunho, contadores as contadores_rascunho, ChaveRascunho};
use moe_rt::cache_copia::{self, ChaveCache as Via};
use moe_rt::gemv_despacho::{define_chave as define_chave_densa, define_chave_expert, Chave as ChaveDensa, ChaveExpert};
use moe_rt::gguf::{ConjuntoGguf, ParamsQwen35Moe};
use moe_rt::modelo_gpu::ModeloGpu;
use moe_rt::orcamento_g4::*;
use moe_rt::perfil_g6::{self as perfil, Modo};
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

/// Passos de decode dos prompts pequenos (os mesmos da G6/G9/G12: 1 a 4 forçados com o argmax do dump; o resto é greedy livre) e do p3 (os 4 forçados do G4e).
const DECODE_PEQUENO: usize = 16;
const DECODE_P3: usize = 4;
/// Passos forçados pelo dump (ids e logits comparáveis com o dump); os demais são greedy livre.
const FORCADOS: usize = 5;
/// Os prompts, na ordem do roteiro, e o decode de cada um. p2 (53 tokens), p4 (37), p1 (5), p3 (2.217): todos com dump do llama.cpp de 5 passos no G-1.
const CASOS: [(&str, usize); 4] = [("p2", DECODE_PEQUENO), ("p4", DECODE_PEQUENO), ("p1", DECODE_PEQUENO), ("p3", DECODE_P3)];

/// Os prompts dos pedidos de contagem (G1 por token do prefill), em ordem; cada um com `ref` e `paralelo`.
const CASOS_CONTAGEM: [&str; 3] = ["p2", "p4", "p3"];
/// Fios da cópia (a thread que chama mais os trabalhadores), fixos nos dois modos: o padrão de `cache_copia`. É o valor congelado no critério.
const FIOS_B: usize = cache_copia::FIOS_PADRAO;

/// Diferença das métricas do cache entre dois pontos.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Delta {
    hits: u64,
    misses: u64,
    bypass: u64,
    despejos: u64,
    bytes_transferidos: u64,
}

/// Soma, nas linhas do perfil, as operações do cache de TODAS as camadas: `(soma em ms, número de operações)` por operação.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct AgregadoCache {
    pedir: (f64, u64),
    memcpy: (f64, u64),
    h2d: (f64, u64),
    espera: (f64, u64),
    sync: (f64, u64),
    liberar: (f64, u64),
}

fn agrega_cache(linhas: &[moe_rt::perfil_g6::Linha]) -> AgregadoCache {
    let mut g = AgregadoCache::default();
    for l in linhas.iter().filter(|l| l.comp == "cache") {
        let alvo = match l.op {
            "cache_pedir" => &mut g.pedir,
            "cache_memcpy" => &mut g.memcpy,
            "cache_h2d" => &mut g.h2d,
            "cache_espera" => &mut g.espera,
            "cache_sync" => &mut g.sync,
            "cache_liberar" => &mut g.liberar,
            _ => continue,
        };
        alvo.0 += l.soma_ns as f64 / 1.0e6;
        alvo.1 += l.n;
    }
    g
}

/// Um pedido do roteiro: o prompt, a chave e se o pedido é DESCARTADO da estatística (JIT do kernel, página fria, cache de experts frio para aquele prompt).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Pedido {
    caso: &'static str,
    via: Via,
    descartado: bool,
}

/// Roteiro fixo (congelado no critério). Prompts pequenos (p2, p4, p1), cada um: ref descartado (frio; é a REFERÊNCIA do cruzamento do prompt), paralelo descartado (o pool
/// de threads sobe na primeira cópia), depois a ordem ref, paralelo, paralelo, ref (2 medidas por chave, ordem cruzada). p3: ref descartado (referência), paralelo medido, ref medido.
/// Todos sem sonda (`Modo::Desligado`): só relógio de parede ao redor de cada `prefill` e de cada `decode`.
fn roteiro() -> Vec<Pedido> {
    let mut v = Vec::new();
    for (caso, _) in CASOS {
        let p = |via, descartado| Pedido { caso, via, descartado };
        if caso == "p3" {
            v.extend([p(Via::Ref, true), p(Via::Paralelo, false), p(Via::Ref, false)]);
        } else {
            v.extend([p(Via::Ref, true), p(Via::Paralelo, true), p(Via::Ref, false), p(Via::Paralelo, false), p(Via::Paralelo, false), p(Via::Ref, false)]);
        }
    }
    v
}

fn decode_do_caso(caso: &str) -> usize {
    CASOS.iter().find(|(c, _)| *c == caso).map(|(_, d)| *d).expect("caso do roteiro")
}

/// Limites do cruzamento paralelo contra ref (mesmos logits dos 5 passos forçados; os da G12): TOLERÂNCIA EXPERIMENTAL escolhida antes dos dados, igual ao dobro do erro
/// do modelo contra o f64 observado na calibração (`-1 logits f64` e `-1 logit_abs f64`, medido com o kernel anterior), com o piso `ATOL`/`ATOL_LOGIT` do G4e.
/// É uma hipótese de aceitação a TESTAR na janela, NÃO uma garantia: o esperado é igualdade bit a bit (o corpo aritmético do gemv é o mesmo e a ordem das somas não muda), mas
/// uma diferença de contração `fma` em `moe_acc_grade` não é descartada e o erro dos logits finais (propagação por camadas, não linearidades, roteamento) precisa caber nele. NÃO altera nem amplia os limites D (contra o dump).
#[derive(Clone, Copy, Debug, PartialEq)]
struct LimitesCruzados {
    l2: f64,
    abs: f64,
}

fn limites_cruzados(calib_tsv: &str) -> Result<LimitesCruzados, String> {
    let mut m = std::collections::BTreeMap::new();
    for l in calib_tsv.lines().skip(1).filter(|l| !l.trim().is_empty()) {
        let f: Vec<&str> = l.split('\t').collect();
        if f.len() != 4 {
            return Err(format!("linha mal formada: {l}"));
        }
        if f[0] == "-1" {
            m.insert((f[1].to_string(), f[2].to_string()), f[3].parse::<f64>().map_err(|e| format!("{l}: {e}"))?);
        }
    }
    let pega = |op: &str| -> Result<f64, String> {
        let v = *m.get(&(op.to_string(), "f64".to_string())).ok_or_else(|| format!("calibração sem (-1, {op}, f64)"))?;
        if v.is_finite() && v >= 0.0 {
            Ok(v)
        } else {
            Err(format!("calibração com valor inválido em {op}"))
        }
    };
    Ok(LimitesCruzados { l2: 2.0 * ATOL.max(pega("logits")?), abs: 2.0 * ATOL_LOGIT.max(pega("logit_abs")?) })
}

/// Resultado do cruzamento de um pedido com o pedido de referência do prompt (o primeiro `ref`).
#[derive(Debug, PartialEq)]
struct Cruzamento {
    l2_max: f64,
    abs_max: f64,
    /// Primeiro passo (0 a 16) em que o id difere da referência.
    div_passo: Option<usize>,
    /// Gap, no PRIMEIRO passo divergente (contexto comum até ali): logit máximo da referência `ref` menos o logit que a referência dá ao id escolhido por este pedido.
    div_gap: Option<f64>,
    /// O primeiro desvio é aceito: passo livre (>= 5) e `div_gap <= 2 x` o limite absoluto cruzado. Sem desvio, é verdadeiro. O sufixo depois do primeiro
    /// desvio NÃO é comparado (os prefixos autorregressivos passam a ser diferentes).
    div_aceita: bool,
}

/// `ref_logits_todos`: os logits da referência nos 17 passos (0 a 16); `logits`: os 5 primeiros do pedido (passos forçados).
fn cruza(ref_logits_todos: &[Vec<f32>], ref_ids: &[u32], logits: &[Vec<f32>], ids: &[u32], lim: &LimitesCruzados) -> Cruzamento {
    let (mut l2_max, mut abs_max) = (0f64, 0f64);
    for (a, r) in logits.iter().zip(ref_logits_todos) {
        l2_max = l2_max.max(l2_rel(a, r));
        abs_max = abs_max.max(abs_max_f(a, r));
    }
    let div_passo = ids.iter().zip(ref_ids).position(|(a, b)| a != b);
    let div_gap = div_passo.map(|p| {
        let r = &ref_logits_todos[p];
        let maximo = r.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
        maximo - r[ids[p] as usize] as f64
    });
    let div_aceita = match (div_passo, div_gap) {
        (None, _) => true,
        (Some(p), Some(g)) => p >= FORCADOS && g.is_finite() && g <= 2.0 * lim.abs,
        _ => false,
    };
    Cruzamento { l2_max, abs_max, div_passo, div_gap, div_aceita }
}

fn abs_max_f(a: &[f32], r: &[f32]) -> f64 {
    abs_max(a, r)
}

/// O pedido `paralelo` passa no cruzamento?
fn cruzamento_ok(c: &Cruzamento, lim: &LimitesCruzados) -> bool {
    c.l2_max <= lim.l2 && c.abs_max <= lim.abs && c.div_aceita
}

fn hash_f32(v: &[f32]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for x in v {
        for b in x.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

#[test]
fn roteiro_tem_quatro_prompts_o_primeiro_pedido_de_cada_um_e_a_referencia_ref_e_a_ordem_das_medidas_e_cruzada() {
    let r = roteiro();
    assert_eq!(r.len(), 3 * 6 + 3);
    for (caso, decode) in CASOS {
        let rc: Vec<&Pedido> = r.iter().filter(|p| p.caso == caso).collect();
        assert!(rc[0].descartado && rc[0].via == Via::Ref, "{caso}: o primeiro pedido do prompt é o ref descartado (referência do cruzamento)");
        let medidos: Vec<Via> = rc.iter().filter(|p| !p.descartado).map(|p| p.via).collect();
        if caso == "p3" {
            assert_eq!(rc.len(), 3);
            assert_eq!(medidos, vec![Via::Paralelo, Via::Ref], "{caso}");
            assert_eq!(decode, DECODE_P3);
        } else {
            assert_eq!(rc.len(), 6);
            assert!(rc[1].descartado && rc[1].via == Via::Paralelo, "{caso}");
            assert_eq!(medidos, vec![Via::Ref, Via::Paralelo, Via::Paralelo, Via::Ref], "{caso}: ordem cruzada das medidas");
            assert_eq!(decode, DECODE_PEQUENO);
        }
    }
    // os prompts na ordem p2, p4, p1, p3 (p3, o caro, por último), cada um em bloco contíguo
    let ordem: Vec<&str> = r.iter().map(|p| p.caso).fold(Vec::new(), |mut v, c| {
        if v.last() != Some(&c) {
            v.push(c);
        }
        v
    });
    assert_eq!(ordem, ["p2", "p4", "p1", "p3"]);
    assert_eq!(decode_do_caso("p3"), 4);
    assert_eq!(decode_do_caso("p1"), 16);
}

fn linha_cache(comp: &'static str, op: &'static str, n: u64, soma_ns: u64) -> moe_rt::perfil_g6::Linha {
    moe_rt::perfil_g6::Linha { camada: 0, comp, op, inclusivo: op == "cache_pedir", n, soma_ns, max_ns: 1, primeiro_ns: 1, lentas: 0, ker_ns: 0, lanc_ns: 0, est_ns: 0, ker_n: 0 }
}

#[test]
fn agrega_cache_soma_so_o_componente_cache_por_operacao_e_ignora_o_resto() {
    let ls = [
        linha_cache("cache", "cache_pedir", 2, 3_000_000),
        linha_cache("cache", "cache_pedir", 1, 1_000_000),
        linha_cache("cache", "cache_memcpy", 6, 2_000_000),
        linha_cache("cache", "cache_h2d", 6, 100_000),
        linha_cache("cache", "cache_espera", 6, 50_000),
        linha_cache("cache", "cache_sync", 3, 400_000),
        linha_cache("cache", "cache_liberar", 3, 10_000),
        linha_cache("experts", "kernel", 99, 9_000_000),
        linha_cache("outro", "cache_pedir", 99, 9_000_000),
    ];
    let g = agrega_cache(&ls);
    assert_eq!((g.pedir.1, g.memcpy.1, g.h2d.1, g.espera.1, g.sync.1, g.liberar.1), (3, 6, 6, 6, 3, 3));
    assert!((g.pedir.0 - 4.0).abs() < 1e-12 && (g.memcpy.0 - 2.0).abs() < 1e-12 && (g.sync.0 - 0.4).abs() < 1e-12);
    assert_eq!(agrega_cache(&[]), AgregadoCache::default());
}

#[test]
fn contagens_sao_p2_p4_p3_com_ref_e_paralelo_e_os_fios_sao_o_padrao_congelado() {
    assert_eq!(CASOS_CONTAGEM, ["p2", "p4", "p3"]);
    assert!(CASOS_CONTAGEM.iter().all(|c| CASOS.iter().any(|(k, _)| k == c)));
    assert_eq!(FIOS_B, 3);
}

#[test]
fn todos_os_casos_cabem_no_contexto_padrao_e_os_decodes_cobrem_os_passos_forcados() {
    // p3 tem 2.217 tokens de prompt (o dump); com 4 passos de decode todos os passos 1..4 são forçados (os 5 logits do dump)
    assert!(2217 + DECODE_P3 < CTX_PADRAO as usize);
    assert_eq!(DECODE_P3 + 1, FORCADOS);
    assert!(DECODE_PEQUENO >= FORCADOS);
}

#[test]
fn limites_cruzados_saem_da_calibracao_f64_com_piso_e_dobro() {
    let t = "camada\top\treferencia\tl2_rel_max\n-1\tlogit_abs\tdump\t1.0\n-1\tlogit_abs\tf64\t1.4185905457e-05\n-1\tlogits\tdump\t7.6e-02\n-1\tlogits\tf64\t8.8230510815e-07\n";
    let l = limites_cruzados(t).unwrap();
    assert_eq!(l.l2, 2.0 * 1e-6, "o piso ATOL (1e-6) vale quando a calibração f64 é menor");
    assert_eq!(l.abs, 2.0 * 1.4185905457e-05);
    let t2 = t.replace("8.8230510815e-07", "3.0e-06");
    assert_eq!(limites_cruzados(&t2).unwrap().l2, 6.0e-6);
    assert!(limites_cruzados("camada\top\treferencia\tl2_rel_max\n").is_err());
    assert!(limites_cruzados(&t.replace("1.4185905457e-05", "nan")).is_err());
}

/// Referência sintética de 17 passos com 4 tokens: os logits de todos os passos são `base`.
fn ref_sint(base: [f32; 4]) -> Vec<Vec<f32>> {
    vec![base.to_vec(); 17]
}

#[test]
fn cruzamento_aceita_so_empate_de_logits_no_primeiro_desvio_livre() {
    let lim = LimitesCruzados { l2: 1e-6, abs: 1e-5 };
    let ids_ref: Vec<u32> = vec![0; 17];
    let forc: Vec<Vec<f32>> = ref_sint([1.0, 1.0, -1.0, 0.0])[..5].to_vec();
    let ok = |base: [f32; 4], ids: &[u32]| {
        let rf = ref_sint(base);
        let r = cruza(&rf, &ids_ref, &rf[..5].to_vec(), ids, &lim);
        cruzamento_ok(&r, &lim)
    };
    assert!(ok([1.0, 1.0, -1.0, 0.0], &ids_ref));
    // [1, 1-eps, -1]: escolha do 2º token dentro da tolerância aceita; do 3º (gap 2) rejeitada
    let mut a = ids_ref.clone();
    a[9] = 1;
    assert!(ok([1.0, 1.0 - 1e-5, -1.0, 0.0], &a));
    let mut b = ids_ref.clone();
    b[9] = 2;
    assert!(!ok([1.0, 1.0 - 1e-5, -1.0, 0.0], &b));
    // empate entre mais de 2 tokens: o 4º token também vale; o gap é em relação ao MÁXIMO
    let mut c = ids_ref.clone();
    c[9] = 3;
    assert!(ok([1.0, 1.0 - 1e-5, -1.0, 1.0 - 1e-5], &c));
    // gap exato no corte (potências de 2: sem erro de f32): 1 - 0,5 = 0,5 = 2 x 0,25 passa; 0,5001 reprova
    let lim2 = LimitesCruzados { l2: 1e-6, abs: 0.25 };
    let mut d = ids_ref.clone();
    d[9] = 1;
    let ref2 = ref_sint([1.0, 0.5, -1.0, 0.0]);
    assert!(cruzamento_ok(&cruza(&ref2, &ids_ref, &ref2[..5].to_vec(), &d, &lim2), &lim2));
    let ref3 = ref_sint([1.0, 0.4999, -1.0, 0.0]);
    assert!(!cruzamento_ok(&cruza(&ref3, &ids_ref, &ref3[..5].to_vec(), &d, &lim2), &lim2));
    // passo forçado (< 5): nunca é empate
    let mut f = ids_ref.clone();
    f[3] = 1;
    assert!(!ok([1.0, 1.0, -1.0, 0.0], &f));
    // primeiro desvio aceito e depois outro, de gap largo: só o primeiro conta (sufixo ignorado)
    let mut duas = ids_ref.clone();
    duas[9] = 1;
    duas[10] = 2;
    assert!(ok([1.0, 1.0, -1.0, 0.0], &duas));
    // primeiro desvio inválido (gap largo) e depois um empate: reprova
    let mut inv = ids_ref.clone();
    inv[9] = 2;
    inv[10] = 1;
    assert!(!ok([1.0, 1.0, -1.0, 0.0], &inv));
    // logits cruzados acima do limite reprovam
    let mut l3 = forc.clone();
    l3[0][0] += 1.0;
    assert!(!cruzamento_ok(&cruza(&ref_sint([1.0, 1.0, -1.0, 0.0]), &ids_ref, &l3, &ids_ref, &lim), &lim));
}

/// Contrato produtor/consumidor: o que o Rust escreve no TSV tem de voltar IGUAL no analisador (round-trip), sem afrouxar tolerância.
fn texto_rust(v: f64) -> String {
    format!("{v:e}")
}

#[test]
fn serializacao_dos_limites_e_dos_valores_e_round_trip_exata() {
    let calib = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../qual-runs/G4D2-MODELO-GPU-20261115/calib-g4d2-p1p2.tsv")).expect("calibração da G4d2");
    let l = limites_cruzados(&calib).unwrap();
    assert_eq!(l.l2, 2.0e-6);
    assert_eq!(l.abs, 2.8371810914e-5);
    // as linhas exatas que o analisador congela (`CRUZ_L2`, `CRUZ_ABS`): o autoteste do Python usa as mesmas
    assert_eq!(texto_rust(l.l2), "2e-6");
    assert_eq!(texto_rust(l.abs), "2.8371810914e-5");
    for v in [l.l2, l.abs, 1.0e-7, 5.66000017e-5, 2.0 * l.abs, 0.0, 123.456789012345, f32::MIN_POSITIVE as f64, (0.1f32 + 0.2f32) as f64] {
        assert_eq!(texto_rust(v).parse::<f64>().unwrap(), v, "{v:e}");
    }
    // o formato antigo perdia precisão (regressão): 6 casas não voltam ao mesmo valor
    assert_ne!(format!("{:.6e}", l.abs).parse::<f64>().unwrap(), l.abs);
}

#[test]
fn hash_muda_com_um_bit() {
    let a = [1.0f32, 2.0, 3.0];
    let mut b = a;
    b[1] = f32::from_bits(b[1].to_bits() ^ 1);
    assert_ne!(hash_f32(&a), hash_f32(&b));
    assert_eq!(hash_f32(&a), hash_f32(&a));
}

fn cria_tabela(caminho: &std::path::Path, cabecalho: &str) -> std::fs::File {
    let mut f = std::fs::OpenOptions::new().write(true).create_new(true).open(caminho).unwrap_or_else(|e| sem_prova(&format!("criar {}: {e}", caminho.display())));
    f.write_all(cabecalho.as_bytes()).expect("gravar o cabeçalho");
    f
}

fn anexa(f: &mut std::fs::File, texto: &str) {
    f.write_all(texto.as_bytes()).expect("gravar a tabela");
    f.flush().expect("gravar a tabela");
}

/// Dados fixos de um prompt (dump do llama.cpp de 5 passos): lidos uma vez.
struct DadosCaso {
    ids: IdsDump,
    dump_logits: Vec<Vec<f32>>,
    decode: usize,
}

/// Referência do prompt (o primeiro pedido `ref`): logits de todos os passos, ids gerados e hash de TODOS os logits.
struct Referencia {
    logits_todos: Vec<Vec<f32>>,
    ids: Vec<u32>,
    hash_todos: u64,
}

/// Hash de todos os logits dos passos (0 a decode) de um pedido.
fn hash_todos(l: &[Vec<f32>]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for v in l {
        h ^= hash_f32(v);
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Chaves que a unidade B NÃO muda, fixadas por pedido (nunca pelo ambiente, que o harness recusa): gemv denso e dos experts em v2a e rascunho em `ref`.
/// O rascunho é fixado porque o padrão do motor desde 18/11/2026 é `fixo` (unidade A); a medida de B isola a cópia, com o rascunho em `ref` nos dois modos.
fn fixa_chaves_base_b() {
    define_chave_densa(ChaveDensa::V2a);
    define_chave_expert(ChaveExpert::V2a);
    moe_rt::rascunho_fixo::define_chave(ChaveRascunho::Ref);
}

fn executa_b() {
    let Some(s) = sessao() else { return };
    let gguf = std::env::var_os("GROOT_GGUF").map(PathBuf::from).filter(|p| p.is_file());
    let calib = std::env::var_os("LASTRO_G4E_CALIB_TSV").map(PathBuf::from);
    let prefixo = std::env::var_os("LASTRO_B_SAIDA").map(PathBuf::from);
    let base_bytes = std::env::var("LASTRO_G4E_BASE_BYTES").ok().and_then(|v| v.trim().parse::<u64>().ok());
    let (Some(gguf), Some(calib), Some(prefixo), Some(base_bytes)) = (gguf, calib, prefixo, base_bytes) else {
        sem_prova("GROOT_GGUF, LASTRO_G4E_CALIB_TSV, LASTRO_B_SAIDA ou LASTRO_G4E_BASE_BYTES ausente ou inválida");
    };
    if ["LASTRO_GEMV", "LASTRO_GEMV_EXPERT", "LASTRO_EXPERTS_GRADE", "LASTRO_RASCUNHO", "LASTRO_CACHE", "LASTRO_CACHE_FIOS"].iter().any(|v| std::env::var_os(v).is_some()) {
        sem_prova("LASTRO_GEMV, LASTRO_GEMV_EXPERT, LASTRO_EXPERTS_GRADE, LASTRO_RASCUNHO, LASTRO_CACHE e LASTRO_CACHE_FIOS não podem estar definidas: o harness da unidade B fixa as chaves (denso e experts em v2a, agrupamento e rascunho no padrão nos dois modos; a cópia por pedido)");
    }
    cache_copia::define_fios(FIOS_B).unwrap_or_else(|e| sem_prova(&e));
    // o gemv denso e os experts ficam no padrão do motor (v2a) e o rascunho em ref em TODOS os pedidos: só a cópia muda entre os modos
    fixa_chaves_base_b();
    let com_sufixo = |suf: &str| -> PathBuf {
        let mut o = prefixo.clone().into_os_string();
        o.push(suf);
        PathBuf::from(o)
    };
    let (p_resumo, p_passos) = (com_sufixo(".resumo.tsv"), com_sufixo(".passos.tsv"));
    if [&p_resumo, &p_passos].iter().any(|p| p.exists()) {
        sem_prova("LASTRO_B_SAIDA já tem tabela (uma execução por prefixo)");
    }
    if std::env::var_os("LASTRO_G4E_CTX").is_some() || std::env::var_os("LASTRO_G4E_KV").is_some() {
        sem_prova("LASTRO_G4E_CTX e LASTRO_G4E_KV não valem na unidade B (o orçamento é o do G4e)");
    }
    let (fmt, ctx) = (FormatoKv::F32, CTX_PADRAO);
    let lim = le_limites_d(&calib).unwrap_or_else(|e| sem_prova(&format!("calibração: {e}")));
    let lc = limites_cruzados(&std::fs::read_to_string(&calib).unwrap_or_else(|e| sem_prova(&format!("calibração: {e}")))).unwrap_or_else(|e| sem_prova(&format!("calibração: {e}")));
    let plano = roteiro();
    let mut dados: std::collections::BTreeMap<&str, DadosCaso> = std::collections::BTreeMap::new();
    for (caso, decode) in CASOS {
        let dir = dir_dump(caso);
        let ids = le_ids(&dir).unwrap_or_else(|e| sem_prova(&format!("{caso}: {e}")));
        if ids.prompt.len() as u64 + decode as u64 > ctx {
            sem_prova(&format!("{caso}: prompt de {} tokens mais {decode} de decode passam do contexto {ctx}", ids.prompt.len()));
        }
        let dump_logits: Vec<Vec<f32>> = (0..FORCADOS).map(|st| le_logits_dump(&dir, st).unwrap_or_else(|e| sem_prova(&format!("{caso}: {e}")))).collect();
        for st in 0..FORCADOS {
            if argmax_de(&dump_logits[st]).0 != ids.argmax[st] {
                sem_prova(&format!("{caso}: argmax do result_output do dump diferente do ids.txt no passo {st}"));
            }
        }
        dados.insert(caso, DadosCaso { ids, dump_logits, decode });
    }

    let c = ConjuntoGguf::abrir(&gguf).unwrap_or_else(|e| sem_prova(&format!("abrir o Groot: {e}")));
    let p = ParamsQwen35Moe::de_conjunto(&c).unwrap_or_else(|e| sem_prova(&format!("parâmetros: {e}")));
    if (p.camadas_sem_mtp() as usize, p.embedding_length as usize, p.expert_count as usize) != (NCAM, D, NE) {
        sem_prova("dimensões do GGUF diferentes das do critério");
    }
    let u0 = usado();
    let (_, total_cuda) = DispositivoCuda::memoria_livre_total().unwrap_or_else(|e| reprova(&format!("cuMemGetInfo: {e}")));
    let vram_total = VRAM_NOMINAL.min(total_cuda).saturating_sub(base_bytes);
    let inv = InventarioBytes::de_gguf(&c, NCAM).unwrap_or_else(|e| sem_prova(&format!("inventário: {e}")));
    let estado = PlanoEstado::de_params(&p).unwrap_or_else(|e| sem_prova(&format!("estado: {e}")));
    let lw = LargurasWorkspace::de_params(&p).unwrap_or_else(|| sem_prova("larguras do workspace"));
    let ws = bytes_workspace(&lw, D as u64, VOCAB as u64, PASSO_PREFILL).unwrap_or_else(|| sem_prova("workspace transborda"));
    let po = ParamsOrcamento { vram_total, contexto_tokens: ctx, formato_kv: fmt, embedding_na_gpu: true, folga: FOLGA, pouso: POUSO, tokens_por_passo: PASSO_PREFILL };
    let o = orcamento(&inv, &estado, Some(ws), &po);
    println!("ORCAMENTO: vram_total={} kv={} estado_gdn={} workspace={} folga={} pouso={} residente={} sobra_cache={} base_outros={base_bytes} ctx={ctx}", o.vram_total, o.kv, o.estado_gdn, o.workspace, o.folga, o.pouso, o.residente_total, o.sobra_cache);
    if o.estoura || o.invalido || o.sobra_cache == 0 {
        sem_prova("o orçamento declarado estoura a VRAM disponível nesse contexto (nada a medir)");
    }

    // SAFETY: o GGUF do modelo é somente leitura e nenhum teste o altera.
    let f = Arc::new(unsafe { FonteExperts::de_conjunto(&c, NCAM) }.unwrap_or_else(|e| sem_prova(&format!("fonte do Groot: {e}"))));
    let t_carga = Instant::now();
    let pg = PesosGroot::carrega(&c);
    let d = dims_modelo(&p, VOCAB, ctx as usize, fmt);
    let mut modelo = ModeloGpu::novo(&s, d, &pg.pesos()).unwrap_or_else(|e| reprova(&format!("erro de GPU: ModeloGpu::novo: {e}")));
    let u1 = usado();
    println!("CARGA: modelo na GPU em {:.1} s, pesos medidos {} bytes", t_carga.elapsed().as_secs_f64(), modelo.vram_pesos());
    let dev = DispositivoCuda::novo(s.clone(), STAGING).unwrap_or_else(|e| reprova(&format!("erro de GPU: dispositivo: {e}")));
    let cfg = ConfigCache { orcamento_bytes: o.sobra_cache, pouso_bytes: POUSO, politica: PoliticaCache::SemDespejoNoPrefill, registrar_eventos: false };
    let mut cache = CacheExperts::novo(f.clone(), cfg, dev).unwrap_or_else(|e| reprova(&format!("erro de GPU: cache: {e}")));
    let u2 = usado();
    let cache_alocado = cache.bytes_vram();
    println!("CACHE: orcamento {} bytes, alocado {cache_alocado} bytes", o.sobra_cache);
    let mut pico = u2;

    let mut t_resumo = cria_tabela(&p_resumo, "pedido\tcaso\tvia\tdescartado\tcampo\tvalor\n");
    let mut t_passos = cria_tabela(&p_passos, "pedido\tcaso\tvia\tdescartado\tpasso\tms\tid\tmargem\n");
    let mut falhas: Vec<String> = Vec::new();
    // referência do cruzamento de cada prompt: o PRIMEIRO pedido do prompt (ref descartado)
    let mut referencias: std::collections::BTreeMap<&str, Referencia> = std::collections::BTreeMap::new();
    let mut ref_hashes_iguais = true;
    let mut ref_ids_iguais = true;

    for (k, ped) in plano.iter().enumerate() {
        let pedido = k + 1;
        let (caso, nome) = (ped.caso, ped.via.nome());
        let dc = &dados[caso];
        let (ids, dump_logits, decode) = (&dc.ids, &dc.dump_logits, dc.decode);
        cache_copia::define_chave(ped.via);
        if cache_copia::chave().ok() != Some(ped.via) || cache_copia::fios().ok() != Some(FIOS_B) {
            falhas.push(format!("pedido {pedido}: a chave da cópia efetiva não é {nome} com {FIOS_B} fios"));
        }
        // o rascunho e o agrupamento dos experts ficam no padrão do motor (ref e grade) nos DOIS modos: a unidade B não os altera
        if chave_rascunho().ok() != Some(ChaveRascunho::Ref) {
            falhas.push(format!("pedido {pedido}: a chave do rascunho efetiva não é ref"));
        }
        if chave_grade().ok() != Some(moe_rt::experts_grade::ChaveGrade::Grade) {
            falhas.push(format!("pedido {pedido}: a chave do agrupamento dos experts efetiva não é grade"));
        }
        if moe_rt::gemv_despacho::chave().ok() != Some(ChaveDensa::V2a) || moe_rt::gemv_despacho::chave_expert().ok() != Some(ChaveExpert::V2a) {
            falhas.push(format!("pedido {pedido}: a chave do gemv denso ou dos experts efetiva não é v2a"));
        }
        if k > 0 {
            modelo.reset(&s).unwrap_or_else(|e| reprova(&format!("erro de GPU: reset antes do pedido {pedido}: {e}")));
        }
        perfil::define_modo(Modo::Desligado);
        let n = ids.prompt.len();
        let (_, rasc_fixo0) = contadores_rascunho();
        let (exp_ref0, exp_grade0) = contadores_experts();
        let cc0 = cache_copia::contadores();
        let (met0, copias0, bytes0) = (cache.metricas().clone(), cache.dispositivo().copias, cache.dispositivo().bytes_copiados);
        let t_ped = Instant::now();
        let t = Instant::now();
        let r1 = modelo.prefill(&s, &mut cache, &ids.prompt[..1]).unwrap_or_else(|e| reprova(&format!("erro de GPU: prefill: {e}")));
        let seg_pre1 = t.elapsed().as_secs_f64();
        let mut seg_pre = seg_pre1;
        let mut ultimo = r1;
        if n > 1 {
            let t = Instant::now();
            ultimo = modelo.prefill(&s, &mut cache, &ids.prompt[1..]).unwrap_or_else(|e| reprova(&format!("erro de GPU: prefill: {e}")));
            seg_pre += t.elapsed().as_secs_f64();
        }
        let seg_pre_resto = seg_pre - seg_pre1;
        pico = pico.max(usado());
        let logits0 = ultimo.pop().and_then(|t| t.logits).unwrap_or_else(|| reprova("prefill sem logits no último token"));
        let (a0, m0) = argmax_de(&logits0);
        let mut logits_passos: Vec<Vec<f32>> = vec![logits0.clone()];
        let mut logits_todos: Vec<Vec<f32>> = vec![logits0];
        let mut argmax_gpu: Vec<u32> = vec![a0];
        let mut margens: Vec<f32> = vec![m0];
        let mut tempos_ms: Vec<f64> = Vec::new();
        let mut proximo = ids.argmax[0];
        for passo in 1..=decode {
            let t = Instant::now();
            let saida = modelo.decode(&s, &mut cache, proximo).unwrap_or_else(|e| reprova(&format!("erro de GPU: decode passo {passo}: {e}")));
            tempos_ms.push(t.elapsed().as_secs_f64() * 1000.0);
            pico = pico.max(usado());
            let lg = saida.logits.unwrap_or_else(|| reprova("decode sem logits"));
            let (a, mg) = argmax_de(&lg);
            argmax_gpu.push(a);
            margens.push(mg);
            logits_todos.push(lg.clone());
            if passo < FORCADOS {
                logits_passos.push(lg);
                proximo = ids.argmax[passo];
            } else {
                proximo = a;
            }
        }
        let seg_dec: f64 = tempos_ms.iter().sum::<f64>() / 1000.0;
        let med = mediana(&tempos_ms).unwrap_or(f64::NAN);
        let seg_fora = (t_ped.elapsed().as_secs_f64() - seg_pre - seg_dec).max(0.0);
        pico = pico.max(usado());
        // evidência do caminho: chamadas de `experts()` por caminho neste pedido (uma por camada e por passo do modelo: n de prefill + passos de decode)
        let (_, rasc_fixo1) = contadores_rascunho();
        let (exp_ref1, exp_grade1) = contadores_experts();
        let (exp_ref, exp_grade) = (exp_ref1 - exp_ref0, exp_grade1 - exp_grade0);
        let rasc_fixo = rasc_fixo1 - rasc_fixo0;
        let esperadas = ((n + decode) * NCAM) as u64;
        let cc1 = cache_copia::contadores();
        let met1 = cache.metricas().clone();
        let (copias, bytes) = (cache.dispositivo().copias - copias0, cache.dispositivo().bytes_copiados - bytes0);
        let dm = Delta { hits: met1.hits - met0.hits, misses: met1.misses - met0.misses, bypass: met1.bypass - met0.bypass, despejos: met1.despejos - met0.despejos, bytes_transferidos: met1.bytes_transferidos - met0.bytes_transferidos };
        let cc = cache_copia::Contadores {
            pedacos_ref: cc1.pedacos_ref - cc0.pedacos_ref,
            pedacos_paralelo: cc1.pedacos_paralelo - cc0.pedacos_paralelo,
            bytes_ref: cc1.bytes_ref - cc0.bytes_ref,
            bytes_paralelo: cc1.bytes_paralelo - cc0.bytes_paralelo,
            divididos: cc1.divididos - cc0.divididos,
        };

        // correção contra o dump (limite D do G4d2, SEM ampliação), em TODO pedido de TODA chave e de TODO prompt
        let mut falhas_ped: Vec<String> = Vec::new();
        // o caminho que não rodou como esperado NÃO é falha de corretude (o analisador classifica como SEM PROVA: "caminho não mostrou efeito"); fica só no relato
        let (esp_ped_ref, esp_ped_par) = if ped.via == Via::Ref { (copias, 0) } else { (0, copias) };
        let (esp_b_ref, esp_b_par) = if ped.via == Via::Ref { (bytes, 0) } else { (0, bytes) };
        if (cc.pedacos_ref, cc.pedacos_paralelo, cc.bytes_ref, cc.bytes_paralelo, rasc_fixo, exp_ref, exp_grade) != (esp_ped_ref, esp_ped_par, esp_b_ref, esp_b_par, 0, 0, esperadas) {
            println!("CAMINHO-DIVERGENTE: pedido {pedido} ({caso} {nome}): pedaços ref {} e paralelo {} (esperado {esp_ped_ref} e {esp_ped_par}), bytes ref {} e paralelo {} (esperado {esp_b_ref} e {esp_b_par}), rascunho fixo {rasc_fixo}, experts() ref {exp_ref} e grade {exp_grade} (esperado 0 e {esperadas})", cc.pedacos_ref, cc.pedacos_paralelo, cc.bytes_ref, cc.bytes_paralelo);
        }
        let mut l2_dump_max = 0f64;
        // p2: igualdade exata do argmax com o dump (G4d2/G4e); demais prompts: a regra da G4d2 (igual, a menos que a margem do dump caiba em 2 x o limite absoluto)
        let lim_arg = if caso == "p2" { 0.0 } else { lim.logit_abs };
        for st in 0..FORCADOS {
            let l2 = l2_rel(&logits_passos[st], &dump_logits[st]);
            let ab = abs_max(&logits_passos[st], &dump_logits[st]);
            let (a, _) = argmax_de(&logits_passos[st]);
            let ok_arg = argmax_ok(a, ids.argmax[st], ids.margem[st], lim_arg);
            l2_dump_max = l2_dump_max.max(l2);
            if !(l2 <= lim.logits) || !(ab <= lim.logit_abs) || !ok_arg {
                falhas_ped.push(format!("pedido {pedido} ({caso} {nome}) passo {st}: contra o dump L2 {l2:.3e}, abs {ab:.3e}, argmax_ok {ok_arg}"));
            }
        }
        // cruzamento com a referência do prompt (o primeiro pedido do prompt, ref)
        let hash_t = hash_todos(&logits_todos);
        let cr = match referencias.get(caso) {
            None => Cruzamento { l2_max: 0.0, abs_max: 0.0, div_passo: None, div_gap: None, div_aceita: true },
            Some(r) => cruza(&r.logits_todos, &r.ids, &logits_passos, &argmax_gpu, &lc),
        };
        if ped.via == Via::Paralelo && !cruzamento_ok(&cr, &lc) {
            falhas_ped.push(format!(
                "pedido {pedido} ({caso} paralelo): contra o ref L2 {:.3e} (limite {:.3e}), abs {:.3e} (limite {:.3e}), divergência de id no passo {:?} (gap {:?}) aceita={}",
                cr.l2_max, lc.l2, cr.abs_max, lc.abs, cr.div_passo, cr.div_gap, cr.div_aceita
            ));
        }
        let igual_ref_bit = referencias.get(caso).map(|r| r.hash_todos == hash_t && r.ids == argmax_gpu);
        if ped.via == Via::Ref {
            if let Some(r) = referencias.get(caso) {
                if r.hash_todos != hash_t {
                    ref_hashes_iguais = false;
                }
                if cr.div_passo.is_some() {
                    ref_ids_iguais = false;
                }
            }
        }
        if !referencias.contains_key(caso) {
            referencias.insert(caso, Referencia { logits_todos: logits_todos.clone(), ids: argmax_gpu.clone(), hash_todos: hash_t });
        }
        falhas.extend(falhas_ped.iter().cloned());

        for (i, ms) in tempos_ms.iter().enumerate() {
            anexa(&mut t_passos, &format!("{pedido}\t{caso}\t{nome}\t{}\t{}\t{ms:.4}\t{}\t{:e}\n", ped.descartado as u8, i + 1, argmax_gpu[i + 1], margens[i + 1] as f64));
        }
        anexa(&mut t_passos, &format!("{pedido}\t{caso}\t{nome}\t{}\t0\tn/d\t{}\t{:e}\n", ped.descartado as u8, argmax_gpu[0], margens[0] as f64));
        let tok_s = |tokens: usize, seg: f64| taxa(tokens, seg).map_or("n/d".to_string(), |v| format!("{v:.4}"));
        let linhas: Vec<(&str, String)> = vec![
            ("prefill_tokens", n.to_string()),
            ("prefill_s", format!("{seg_pre:.6}")),
            ("prefill_primeiro_s", format!("{seg_pre1:.6}")),
            ("prefill_resto_s", format!("{seg_pre_resto:.6}")),
            ("prefill_tok_s", tok_s(n, seg_pre)),
            ("decode_passos", decode.to_string()),
            ("decode_s", format!("{seg_dec:.6}")),
            ("decode_tok_s", tok_s(decode, seg_dec)),
            ("decode_mediana_ms", format!("{med:.4}")),
            ("fora_do_motor_s", format!("{seg_fora:.6}")),
            ("logits_hash", format!("{hash_t:016x}")),
            ("igual_ref_bit_a_bit", igual_ref_bit.map_or("-".to_string(), |b| b.to_string())),
            ("rascunho_chamadas_fixo", rasc_fixo.to_string()),
            ("dispositivo_copias", copias.to_string()),
            ("dispositivo_bytes_copiados", bytes.to_string()),
            ("cache_hits", dm.hits.to_string()),
            ("cache_misses", dm.misses.to_string()),
            ("cache_bypass", dm.bypass.to_string()),
            ("cache_despejos", dm.despejos.to_string()),
            ("cache_bytes_transferidos", dm.bytes_transferidos.to_string()),
            ("copia_pedacos_ref", cc.pedacos_ref.to_string()),
            ("copia_pedacos_paralelo", cc.pedacos_paralelo.to_string()),
            ("copia_bytes_ref", cc.bytes_ref.to_string()),
            ("copia_bytes_paralelo", cc.bytes_paralelo.to_string()),
            ("copia_divididos", cc.divididos.to_string()),
            ("experts_chamadas_ref", exp_ref.to_string()),
            ("experts_chamadas_grade", exp_grade.to_string()),
            ("chamadas_esperadas", esperadas.to_string()),
            ("dump_l2_max", format!("{l2_dump_max:e}")),
            ("cruzado_l2_max", format!("{:e}", cr.l2_max)),
            ("cruzado_abs_max", format!("{:e}", cr.abs_max)),
            ("div_gap", cr.div_gap.map_or("-".to_string(), |g| format!("{g:e}"))),
            ("div_passo", cr.div_passo.map_or("-".to_string(), |v| v.to_string())),
            ("div_aceita", cr.div_aceita.to_string()),
            ("ids_gerados", argmax_gpu.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(",")),
            ("falhas", falhas_ped.len().to_string()),
        ];
        for (kk, v) in &linhas {
            anexa(&mut t_resumo, &format!("{pedido}\t{caso}\t{nome}\t{}\t{kk}\t{v}\n", ped.descartado as u8));
        }
        println!(
            "PEDIDO {pedido} ({caso} {nome}{}): prefill {n} tokens em {seg_pre:.2} s = {} tok/s; decode {decode} passos em {seg_dec:.3} s = {} tok/s (mediana {med:.2} ms); cruzado L2 {:.2e} abs {:.2e} div {:?}; bit a bit {igual_ref_bit:?}; cópias {copias} (ref {} paralelo {} divididos {}), misses {}; experts() grade {exp_grade}",
            if ped.descartado { ", descartado" } else { "" },
            tok_s(n, seg_pre),
            tok_s(decode, seg_dec),
            cr.l2_max,
            cr.abs_max,
            cr.div_passo,
            cc.pedacos_ref,
            cc.pedacos_paralelo,
            cc.divididos,
            dm.misses
        );
    }

    // pedidos de CONTAGEM (p2, p4 e p3, ref e paralelo, perfil em modo parede, SÓ o prefill): o tempo de G1 (`cache_pedir`, inclusivo) e as operações do cache por token do prefill.
    // O primeiro token (JIT, estado do KV vazio) é descartado; o resto é o do `prefill_resto` do G14. Ficam FORA da estatística de tempo (o modo parede tem custo de sonda) e depois dos 21 pedidos.
    let mut contagens: Vec<(String, Vec<(&'static str, String)>)> = Vec::new();
    for caso in CASOS_CONTAGEM {
        let dc = &dados[caso];
        for via in [Via::Ref, Via::Paralelo] {
            cache_copia::define_chave(via);
            if cache_copia::chave().ok() != Some(via) {
                falhas.push(format!("contagem {caso} {}: a chave da cópia efetiva não é a pedida", via.nome()));
            }
            modelo.reset(&s).unwrap_or_else(|e| reprova(&format!("erro de GPU: reset antes da contagem {caso} {}: {e}", via.nome())));
            perfil::define_modo(Modo::Parede);
            perfil::zera();
            let n = dc.ids.prompt.len();
            let _ = modelo.prefill(&s, &mut cache, &dc.ids.prompt[..1]).unwrap_or_else(|e| reprova(&format!("erro de GPU: prefill da contagem: {e}")));
            let _ = perfil::tira(); // descarta o primeiro token
            let (met0, copias0, bytes0, cc0) = (cache.metricas().clone(), cache.dispositivo().copias, cache.dispositivo().bytes_copiados, cache_copia::contadores());
            let t = Instant::now();
            let _ = modelo.prefill(&s, &mut cache, &dc.ids.prompt[1..]).unwrap_or_else(|e| reprova(&format!("erro de GPU: prefill da contagem: {e}")));
            let seg = t.elapsed().as_secs_f64();
            let (linhas, _) = perfil::tira();
            perfil::define_modo(Modo::Desligado);
            let met1 = cache.metricas().clone();
            let cc1 = cache_copia::contadores();
            let g = agrega_cache(&linhas);
            let tokens = n - 1;
            let por_token = |ms: f64| ms / tokens as f64;
            let mut campos: Vec<(&'static str, String)> = vec![
                ("tokens", tokens.to_string()),
                ("prefill_parede_s", format!("{seg:.6}")),
                ("pedir_ms_token", format!("{:.6}", por_token(g.pedir.0))),
                ("pedir_n", g.pedir.1.to_string()),
                ("memcpy_ms_token", format!("{:.6}", por_token(g.memcpy.0))),
                ("memcpy_n", g.memcpy.1.to_string()),
                ("h2d_ms_token", format!("{:.6}", por_token(g.h2d.0))),
                ("h2d_n", g.h2d.1.to_string()),
                ("espera_ms_token", format!("{:.6}", por_token(g.espera.0))),
                ("espera_n", g.espera.1.to_string()),
                ("sync_ms_token", format!("{:.6}", por_token(g.sync.0))),
                ("sync_n", g.sync.1.to_string()),
                ("dispositivo_copias", (cache.dispositivo().copias - copias0).to_string()),
                ("dispositivo_bytes_copiados", (cache.dispositivo().bytes_copiados - bytes0).to_string()),
                ("cache_hits", (met1.hits - met0.hits).to_string()),
                ("cache_misses", (met1.misses - met0.misses).to_string()),
                ("cache_bypass", (met1.bypass - met0.bypass).to_string()),
                ("cache_despejos", (met1.despejos - met0.despejos).to_string()),
                ("cache_bytes_transferidos", (met1.bytes_transferidos - met0.bytes_transferidos).to_string()),
                ("copia_pedacos_ref", (cc1.pedacos_ref - cc0.pedacos_ref).to_string()),
                ("copia_pedacos_paralelo", (cc1.pedacos_paralelo - cc0.pedacos_paralelo).to_string()),
                ("copia_bytes_ref", (cc1.bytes_ref - cc0.bytes_ref).to_string()),
                ("copia_bytes_paralelo", (cc1.bytes_paralelo - cc0.bytes_paralelo).to_string()),
                ("copia_divididos", (cc1.divididos - cc0.divididos).to_string()),
            ];
            campos.push(("pico_usado", usado().to_string()));
            println!(
                "CONTAGEM {caso} {}: {tokens} tokens de prefill; G1 (cache_pedir) {:.3} ms/token em {} chamadas; memcpy {:.3} ms/token em {} operações; h2d {} ; espera {:.3}; sync {:.3} ms/token; {} cópias, {} misses",
                via.nome(),
                por_token(g.pedir.0),
                g.pedir.1,
                por_token(g.memcpy.0),
                g.memcpy.1,
                g.h2d.1,
                por_token(g.espera.0),
                por_token(g.sync.0),
                cache.dispositivo().copias - copias0,
                met1.misses - met0.misses
            );
            contagens.push((format!("{caso}_{}", via.nome()), campos));
            pico = pico.max(usado());
        }
    }

    // VRAM (a mesma conta do G4e): o teto de 12 GiB nominais tem de ter sido respeitado em todos os pedidos, chaves e prompts
    let conta = ContaDeclarada { pesos: modelo.vram_pesos() as u64, kv: o.kv, estado_gdn: o.estado_gdn, workspace: o.workspace, folga: o.folga, pouso: o.pouso, cache: o.sobra_cache, vram_total: o.vram_total };
    let m = MedidaVram { base_outros: base_bytes, u0, u1, u2, pico };
    let rv = avalia_vram(&m, &conta, cache_alocado);
    println!("VRAM: base_outros={base_bytes} u0={u0} u1={u1} u2={u2} pico={pico} pico_processo={} sobrecusto_real={} aux_do_modelo={}", rv.pico_processo, rv.sobrecusto_real, rv.aux_do_modelo);
    for v in &rv.violacoes {
        println!("VRAM-VIOLACAO: {v}");
        falhas.push(v.clone());
    }
    for (kk, v) in [
        ("vram_pico_processo", rv.pico_processo.to_string()),
        ("vram_teto_nominal", VRAM_NOMINAL.to_string()),
        ("vram_pico", pico.to_string()),
        ("lim_dump_l2", format!("{:e}", lim.logits)),
        ("lim_dump_abs", format!("{:e}", lim.logit_abs)),
        ("lim_cruzado_l2", format!("{:e}", lc.l2)),
        ("lim_cruzado_abs", format!("{:e}", lc.abs)),
        ("chave_densa", "v2a".to_string()),
        ("chave_experts", "v2a".to_string()),
        ("chave_agrupamento", "grade".to_string()),
        ("ref_hashes_iguais", ref_hashes_iguais.to_string()),
        ("ref_ids_iguais", ref_ids_iguais.to_string()),
        ("pedidos", plano.len().to_string()),
        ("fios", FIOS_B.to_string()),
        ("chave_rascunho", "ref".to_string()),
        ("contagens", contagens.len().to_string()),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
    .chain(contagens.iter().flat_map(|(rot, campos)| campos.iter().map(move |(c, v)| (format!("g1_{rot}_{c}"), v.clone()))))
    .collect::<Vec<(String, String)>>()
    {
        anexa(&mut t_resumo, &format!("0\tgeral\tgeral\t0\t{kk}\t{v}\n"));
    }
    let dg = cache.diagnostico();
    println!("CACHE-DIAGNOSTICO: {dg:?}");
    if dg.lotes_abertos != 0 || dg.pinos != 0 || dg.pouso_ocupados != 0 {
        falhas.push(format!("o cache terminou com lote, pino ou pouso preso: lotes {}, pinos {}, pouso ocupado {}", dg.lotes_abertos, dg.pinos, dg.pouso_ocupados));
    }
    println!("REF-HASHES-IGUAIS: {ref_hashes_iguais} (relato: bit a bit entre os pedidos ref de cada prompt)");
    println!("REF-IDS-IGUAIS: {ref_ids_iguais} (relato)");
    if falhas.is_empty() {
        println!("VEREDITO: PASSA (4 prompts medidos com ref e paralelo na mesma execução; VRAM dentro do orçamento, logits dentro do limite D e dos limites cruzados, ids conforme a regra, pedaços por caminho conferidos; ganho decidido pelo analisador)");
    } else {
        for f in &falhas {
            println!("REPROVA-MOTIVO: {f}");
        }
        reprova(&format!("{} motivo(s) acima", falhas.len()));
    }
}

#[test]
fn configuracao_efetiva_do_harness_b_com_ambiente_limpo_tem_rascunho_ref_e_copia_alternavel() {
    // sem GPU: só as chaves de processo. O ambiente (LASTRO_RASCUNHO, LASTRO_CACHE) não influi: o harness fixa por pedido.
    fixa_chaves_base_b();
    assert_eq!(chave_rascunho().ok(), Some(ChaveRascunho::Ref));
    assert_eq!(moe_rt::gemv_despacho::chave().ok(), Some(ChaveDensa::V2a));
    assert_eq!(moe_rt::gemv_despacho::chave_expert().ok(), Some(ChaveExpert::V2a));
    for via in [Via::Ref, Via::Paralelo, Via::Ref] {
        cache_copia::define_chave(via);
        assert_eq!(cache_copia::chave().ok(), Some(via));
        assert_eq!(chave_rascunho().ok(), Some(ChaveRascunho::Ref), "a cópia não mexe no rascunho");
    }
}

#[test]
fn hash_de_todos_os_logits_muda_com_um_bit_em_qualquer_passo_e_com_a_ordem_dos_passos() {
    let a = vec![vec![1.0f32, 2.0], vec![3.0, 4.0]];
    assert_eq!(hash_todos(&a), hash_todos(&a.clone()));
    let mut b = a.clone();
    b[1][1] = f32::from_bits(b[1][1].to_bits() ^ 1);
    assert_ne!(hash_todos(&a), hash_todos(&b));
    let c = vec![a[1].clone(), a[0].clone()];
    assert_ne!(hash_todos(&a), hash_todos(&c));
    assert_ne!(hash_todos(&a[..1]), hash_todos(&a));
}

#[test]
fn chamadas_esperadas_de_experts_sao_passos_do_modelo_vezes_camadas() {
    // um `experts()` por camada MoE e por passo do modelo (cada token do prefill e cada passo de decode)
    for (caso, decode) in CASOS {
        let n = match caso {
            "p3" => 2217,
            "p2" => 53,
            "p4" => 37,
            _ => 5,
        };
        assert_eq!((n + decode) * NCAM, (n + decode) * 40, "{caso}");
    }
    assert_eq!((53 + 16) * NCAM, 2760);
    assert_eq!((2217 + 4) * NCAM, 88_840);
}

#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1 (janela controlada da unidade B, ref e paralelo no modelo completo em 4 prompts)"]
fn gpu_b_integra() {
    executa_b();
}
