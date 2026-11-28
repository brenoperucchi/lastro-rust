//! G16 eventos CUDA por kernel no S3 do decode com `LASTRO_ENCADEIA=on` (módulo `event_profile`, chave `LASTRO_EVENT_PROFILE` = `off` | `on` | `queue`), medido no modelo completo (Groot-19B-A3B Q8_0, mesmo
//! carregamento, mesmo orçamento de 12 GiB e mesmo cache de experts da G16 etapa 4) em QUATRO vias alternadas na mesma execução e sobre o mesmo modelo carregado: `ref` (LASTRO_ENCADEIA=ref, só a REFERÊNCIA
//! bit a bit de cada prompt), `sem` (LASTRO_ENCADEIA=on, LASTRO_PERFIL_SEG=on, LASTRO_EVENT_PROFILE=off) `com` (as mesmas com LASTRO_EVENT_PROFILE=on) e `queue` (LASTRO_EVENT_PROFILE=queue: os mesmos eventos e a stream SEGURADA no início do S3 até o host soltar antes de `baixa_varias`, o controle que dá o tempo PURO de cada kernel). O cronômetro por segmento fica ligado nas duas vias `sem` e `com`
//! (dá a PAREDE do S3 e já foi validado na unidade anterior), então a medida do overhead dos eventos é `com/sem` no decode. Todas as OUTRAS chaves ficam nos padrões vigentes: `LASTRO_RASCUNHO=fixo`,
//! `LASTRO_CACHE=paralelo` (3 fios), gemv denso e experts em `v2a`, agrupamento dos experts em `grade`. Quatro prompts: p2, p4, p1 (prefill + 16 passos de decode) e p3 (prefill de 2.217 tokens + 4 passos).
//! Critério: `qual-runs/G16-S3-SAMPLED-20261127/CRITERIO.md` (congelado antes dos dados). É uma MEDIDA de validade com regra fixa: a decisão sai do analisador, nunca deste teste.
//!
//! O carregamento, as constantes, a leitura do dump e as regras de VRAM e de logits são os de `fechamento_g4e.rs` (incluído como módulo). As chaves são fixadas por pedido (`encadeia::set_key`,
//! `perfil_seg::set_key`, `event_profile::set_key`; as outras, uma vez); `LASTRO_GEMV`, `LASTRO_GEMV_EXPERT`, `LASTRO_EXPERTS_GRADE`, `LASTRO_RASCUNHO`, `LASTRO_CACHE`, `LASTRO_CACHE_FIOS`, `LASTRO_ENCADEIA`,
//! `LASTRO_PERFIL_SEG` e `LASTRO_EVENT_PROFILE` NÃO podem estar definidas no ambiente. A saída das vias `sem` e `com` tem de ser BIT A BIT igual à de `ref` (hash de TODOS os logits e ids). Os contadores dos dois
//! cronômetros são zerados antes de cada pedido e lidos depois do decode: em `ref` têm de ser TODOS zero; o de segmento conta em `sem` e `com`; o de eventos só em `com` (tempo de GPU, folga e lançamentos por
//! kernel do S3, eventos gravados, resolvidos e perdidos).
//!
//! AMOSTRAGEM DE CAMADAS: `LASTRO_G16T_STRIDE` (1 a 64; padrão 8) fixa `event_profile::set_stride`; só as camadas com (índice + passo) % K == 0 gravam eventos. `LASTRO_G16T_MODE` = `full` (34 pedidos, padrão) ou `pretest` (só o p2, 10 passos, vias ref, sem e com).
//! Variável (as do G4e, mais uma): `LASTRO_G16T_SAIDA` = prefixo dos arquivos de saída (quatro arquivos NOVOS: `.resumo.tsv`, `.passos.tsv`, `.seg.tsv` e `.evt.tsv`).
//! Teste de GPU (`#[ignore]`, só com `LASTRO_GPU_TESTES=1`): `gpu_g16t_integra`. Os testes puros (sem GPU) conferem o roteiro e as regras.
#![allow(dead_code)]
#[path = "fechamento_g4e.rs"]
mod g4e;

use g4e::*;
use moe_rt::cache_copia::{self, ChaveCache};
use moe_rt::cache_experts::*;
use moe_rt::encadeia::{self, ChaveEncadeia};
use moe_rt::experts_grade::{chave_grade, contadores as contadores_experts};
use moe_rt::gemv_despacho::{define_chave as define_chave_densa, define_chave_expert, Chave as ChaveDensa, ChaveExpert};
use moe_rt::gguf::{ConjuntoGguf, ParamsQwen35Moe};
use moe_rt::modelo_gpu::ModeloGpu;
use moe_rt::orcamento_g4::*;
use moe_rt::event_profile::{self, expected_sampled_layers, parse_stride, EventProfileKey, N_STAGES, STAGE_NAMES};
use moe_rt::perfil_g6::{self as perfil, Modo};
use moe_rt::perfil_seg::{self, ChavePerfilSeg, Seg, Tipo, NOMES_SEG, NOMES_TIPO, NSEG};
use moe_rt::rascunho_fixo::{chave as chave_rascunho, contadores as contadores_rascunho, contagem_de_linhas, define_chave as define_chave_rascunho, ChaveRascunho};
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

/// Passos de decode dos prompts pequenos (1 a 4 forçados com o argmax do dump; o resto é greedy livre) e do p3 (os 4 forçados do G4e).
const DECODE_PEQUENO: usize = 16;
/// Passos de decode do pre-teste (so o p2) e passo de amostragem padrao das camadas (um ponto de partida, fixado no criterio antes dos dados).
const DECODE_PRETESTE: usize = 10;
const STRIDE_PADRAO: u64 = 8;
const DECODE_P3: usize = 4;
/// Passos forçados pelo dump (ids e logits comparáveis com o dump); os demais são greedy livre.
const FORCADOS: usize = 5;
/// Os prompts, na ordem do roteiro, e o decode de cada um. p2 (53 tokens), p4 (37), p1 (5), p3 (2.217): todos com dump do llama.cpp de 5 passos no G-1.
const CASOS: [(&str, usize); 4] = [("p2", DECODE_PEQUENO), ("p4", DECODE_PEQUENO), ("p1", DECODE_PEQUENO), ("p3", DECODE_P3)];
/// Fios da cópia (a thread que chama mais os trabalhadores): o padrão de `cache_copia`, o congelado no critério.
const FIOS_AB: usize = cache_copia::FIOS_PADRAO;

/// Uma via da janela: `ref` (LASTRO_ENCADEIA=ref, só a referência), `sem` (on, cronômetro por segmento ligado, eventos desligados), `com` (on, os dois ligados) e `queue` (on, os dois ligados e a stream segurada
/// no início do S3); rascunho `fixo` e cópia `paralelo` (3 fios) valem nas quatro.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Braco {
    Ref,
    Sem,
    Com,
    Queue,
}

impl Braco {
    fn nome(self) -> &'static str {
        match self {
            Braco::Ref => "ref",
            Braco::Sem => "sem",
            Braco::Com => "com",
            Braco::Queue => "queue",
        }
    }
    fn encadeia(self) -> ChaveEncadeia {
        match self {
            Braco::Ref => ChaveEncadeia::Ref,
            Braco::Sem | Braco::Com | Braco::Queue => ChaveEncadeia::On,
        }
    }
    fn perfil(self) -> ChavePerfilSeg {
        match self {
            Braco::Sem | Braco::Com | Braco::Queue => ChavePerfilSeg::Ligado,
            Braco::Ref => ChavePerfilSeg::Desligado,
        }
    }
    fn evt(self) -> EventProfileKey {
        match self {
            Braco::Com => EventProfileKey::On,
            Braco::Queue => EventProfileKey::Queue,
            Braco::Ref | Braco::Sem => EventProfileKey::Off,
        }
    }
    fn rascunho(self) -> ChaveRascunho {
        ChaveRascunho::Fixo
    }
    fn copia(self) -> ChaveCache {
        ChaveCache::Paralelo
    }
}

const BRACOS: [Braco; 4] = [Braco::Ref, Braco::Sem, Braco::Com, Braco::Queue];

/// Um pedido do roteiro: o prompt, o braço e se o pedido é DESCARTADO da estatística (JIT do kernel, página fria, cache de experts frio, pool de threads e buffers do rascunho subindo).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Pedido {
    caso: &'static str,
    braco: Braco,
    descartado: bool,
}

/// Roteiro fixo (congelado no critério), 34 pedidos. Prompts pequenos (p2, p4, p1), 10 pedidos cada: `ref` (descartado, é a REFERÊNCIA bit a bit do prompt), `sem`, `com` e `queue` (descartados: JIT, página fria, cache
/// de experts frio, pool de threads e buffers do rascunho subindo), depois as medidas em ordem palindrômica sem, com, queue, queue, com, sem (duas por via). p3: ref descartado (referência), `sem`, `com` e `queue` medidos (uma
/// medida por via; o p3 só entra como relato em contexto longo). Todos sem sonda do G6 (`Modo::Desligado`): só relógio de parede ao redor de cada `prefill` e de cada `decode`.
fn roteiro() -> Vec<Pedido> {
    script_for_mode(false)
}

/// O modo da execucao: `full` (os 34 pedidos) ou `pretest` (so o p2, 10 passos de decode, vias sem e com: a ref e a referencia bit a bit e os outros descartados esquentam).
fn script_for_mode(pretest: bool) -> Vec<Pedido> {
    use Braco::*;
    if pretest {
        let p = |braco, descartado| Pedido { caso: "p2", braco, descartado };
        return vec![p(Ref, true), p(Sem, true), p(Com, true), p(Sem, false), p(Com, false), p(Com, false), p(Sem, false)];
    }
    let mut v = Vec::new();
    for (caso, _) in CASOS {
        let p = |braco, descartado| Pedido { caso, braco, descartado };
        if caso == "p3" {
            v.extend([p(Ref, true), p(Sem, false), p(Com, false), p(Queue, false)]);
        } else {
            v.extend([p(Ref, true), p(Sem, true), p(Com, true), p(Queue, true)]);
            v.extend([p(Sem, false), p(Com, false), p(Queue, false), p(Queue, false), p(Com, false), p(Sem, false)]);
        }
    }
    v
}

/// Os casos do modo (no pre-teste so o p2, com 10 passos de decode).
fn cases_for_mode(pretest: bool) -> Vec<(&'static str, usize)> {
    if pretest {
        vec![("p2", DECODE_PRETESTE)]
    } else {
        CASOS.to_vec()
    }
}

/// Texto da variavel de modo: so `full` ou `pretest` (ausente = `full`).
fn parse_mode(t: Option<&str>) -> Result<bool, String> {
    match t {
        None | Some("full") => Ok(false),
        Some("pretest") => Ok(true),
        Some(o) => Err(format!("LASTRO_G16T_MODE invalid '{o}' (use full or pretest)")),
    }
}

/// Camadas amostradas no primeiro subconjunto (indice da camada < 20) em `steps` passos: conta independente (aritmetica direta, sem o modulo).
fn expected_sampled_half(steps: u64, stride: u64) -> u64 {
    let mut n = 0;
    for step in 0..steps {
        for layer in 0..20u64 {
            if (layer + step) % stride == 0 {
                n += 1;
            }
        }
    }
    n
}

fn decode_do_caso(caso: &str) -> usize {
    CASOS.iter().find(|(c, _)| *c == caso).map(|(_, d)| *d).expect("script case")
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
        let v = *m.get(&(op.to_string(), "f64".to_string())).ok_or_else(|| format!("calibration without (-1, {op}, f64)"))?;
        if v.is_finite() && v >= 0.0 {
            Ok(v)
        } else {
            Err(format!("calibration with an invalid value in {op}"))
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
fn roteiro_tem_quatro_prompts_o_primeiro_pedido_de_cada_um_e_a_referencia_ref_e_a_ordem_das_medidas_e_palindromica() {
    use Braco::*;
    let r = roteiro();
    assert_eq!(r.len(), 3 * 10 + 4);
    for (caso, decode) in CASOS {
        let rc: Vec<&Pedido> = r.iter().filter(|p| p.caso == caso).collect();
        assert!(rc[0].descartado && rc[0].braco == Ref, "{caso}: the first request of the prompt is the discarded ref (bit-exact reference)");
        assert_eq!(rc.iter().filter(|p| p.braco == Ref).count(), 1, "{caso}: only one ref request (the reference)");
        let medidos: Vec<Braco> = rc.iter().filter(|p| !p.descartado).map(|p| p.braco).collect();
        if caso == "p3" {
            assert_eq!(rc.len(), 4);
            assert_eq!(medidos, vec![Sem, Com, Queue], "{caso}");
            assert_eq!(decode, DECODE_P3);
        } else {
            assert_eq!(rc.len(), 10);
            assert_eq!(rc[..4].iter().map(|p| (p.braco, p.descartado)).collect::<Vec<_>>(), vec![(Ref, true), (Sem, true), (Com, true), (Queue, true)], "{caso}: one discarded request per lane");
            assert_eq!(medidos, vec![Sem, Com, Queue, Queue, Com, Sem], "{caso}: palindromic order of the measurements");
            assert_eq!(decode, DECODE_PEQUENO);
        }
    }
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

#[test]
fn the_pretest_script_is_p2_only_with_ten_decode_steps_and_lanes_sem_and_com() {
    use Braco::*;
    let r = script_for_mode(true);
    assert_eq!(r.len(), 7);
    assert!(r.iter().all(|p| p.caso == "p2"));
    assert_eq!((r[0].braco, r[0].descartado), (Ref, true));
    assert_eq!(r.iter().filter(|p| p.braco == Ref).count(), 1);
    assert_eq!(r.iter().filter(|p| p.braco == Queue).count(), 0);
    let medidos: Vec<Braco> = r.iter().filter(|p| !p.descartado).map(|p| p.braco).collect();
    assert_eq!(medidos, vec![Sem, Com, Com, Sem]);
    assert_eq!(cases_for_mode(true), vec![("p2", 10)]);
    assert_eq!(cases_for_mode(false), CASOS.to_vec());
    assert_eq!(script_for_mode(false), roteiro());
    assert_eq!(parse_mode(None), Ok(false));
    assert_eq!(parse_mode(Some("full")), Ok(false));
    assert_eq!(parse_mode(Some("pretest")), Ok(true));
    for bad in ["", "Full", "PRETEST", "pre", "1", " full"] {
        assert!(parse_mode(Some(bad)).is_err(), "{bad:?}");
    }
}

#[test]
fn the_harness_sets_the_frozen_stride_and_checks_every_sampled_count_and_table_column() {
    assert_eq!(STRIDE_PADRAO, 8);
    assert_eq!(DECODE_PRETESTE, 10);
    let src = include_str!("g16t_integra.rs");
    // o corpo do proprio teste (que cita os textos) sai da busca: cada texto aparece UMA vez no resto do arquivo
    let t0 = src.find("fn the_harness_sets_the_frozen_stride").unwrap();
    let t1 = t0 + src[t0..].find("\n}\n").unwrap();
    let body = format!("{}{}", &src[..t0], &src[t1..]);
    for needle in [
        "event_profile::set_stride(stride)",
        "event_profile::stride().ok() != Some(stride)",
        "let expected_evt_layers = expected_sampled_layers(40, expected_evt_steps, stride);",
        "let expected_half = if with_events { expected_sampled_half(expected_evt_steps, stride) } else { 0 };",
        "(fe.layers_seen, fe.half_layers) == (if with_events { expected_seen } else { 0 }, expected_half)",
        "[expected_evt_layers; N_STAGES], 22 * expected_evt_layers, 22 * expected_evt_layers, 0)",
        "(fe.queue_held, fe.queue_released, fe.queue_failures) == (expected_queue, expected_queue, 0)",
        "let expected_queue = if ped.braco == Braco::Queue { expected_evt_layers } else { 0 };",
        "fe.half_gpu_ns[e]",
        "\"LASTRO_EVENT_PROFILE_STRIDE\"].iter().any",
        "(\"stride\", stride.to_string())",
        "(\"mode\", if pretest { \"pretest\" } else { \"full\" }.to_string())",
        "(\"evt_layers_seen\", fe.layers_seen.to_string())",
        "(\"evt_half_layers\", fe.half_layers.to_string())",
        "let plano = script_for_mode(pretest);",
        "for &(caso, decode) in &casos {",
        "parse_mode(std::env::var(\"LASTRO_G16T_MODE\").ok().as_deref())",
        "std::env::var(\"LASTRO_G16T_STRIDE\")",
    ] {
        assert_eq!(body.matches(needle).count(), 1, "{needle}");
    }
}

#[test]
fn expected_sampled_counts_match_the_hand_computed_values_for_the_starting_stride() {
    // K = 8, 40 layers: 5 sampled layers per step; the first 20 layers hold 2 or 3 of them depending on the step
    assert_eq!(expected_sampled_layers(40, 16, 8), 80);
    assert_eq!(expected_sampled_layers(40, 10, 8), 50);
    assert_eq!(expected_sampled_layers(40, 4, 8), 20);
    // first half (layers 0..19) at K = 8: step s samples the layers l with (l + s) % 8 == 0 -> s = 0: 0, 8, 16 (3); s = 1: 7, 15 (2); s = 2: 6, 14 (2); s = 3: 5, 13 (2); s = 4: 4, 12 (2); s = 5: 3, 11, 19 (3); s = 6: 2, 10, 18 (3); s = 7: 1, 9, 17 (3)
    let per_step = [3u64, 2, 2, 2, 2, 3, 3, 3];
    assert_eq!(expected_sampled_half(8, 8), per_step.iter().sum::<u64>());
    assert_eq!(expected_sampled_half(16, 8), 2 * per_step.iter().sum::<u64>());
    assert_eq!(expected_sampled_half(10, 8), per_step.iter().sum::<u64>() + 3 + 2);
    for k in 1..=64u64 {
        // over k steps every layer is sampled once: the first half holds exactly 20 and the whole 40
        assert_eq!(expected_sampled_half(k, k), 20, "k {k}");
        assert_eq!(expected_sampled_layers(40, k, k), 40, "k {k}");
    }
    assert_eq!(expected_sampled_half(16, 1), 320);
}

#[test]
fn lanes_only_change_the_chain_perfil_seg_and_event_profile_keys_and_the_others_stay_at_defaults() {
    use Braco::*;
    assert_eq!((Ref.encadeia(), Sem.encadeia(), Com.encadeia(), Queue.encadeia()), (ChaveEncadeia::Ref, ChaveEncadeia::On, ChaveEncadeia::On, ChaveEncadeia::On));
    assert_eq!((Ref.perfil(), Sem.perfil(), Com.perfil(), Queue.perfil()), (ChavePerfilSeg::Desligado, ChavePerfilSeg::Ligado, ChavePerfilSeg::Ligado, ChavePerfilSeg::Ligado));
    assert_eq!((Ref.evt(), Sem.evt(), Com.evt(), Queue.evt()), (EventProfileKey::Off, EventProfileKey::Off, EventProfileKey::On, EventProfileKey::Queue));
    for b in BRACOS {
        assert_eq!((b.rascunho(), b.copia()), (ChaveRascunho::Fixo, ChaveCache::Paralelo));
    }
    assert_eq!(BRACOS.iter().map(|b| b.nome()).collect::<Vec<_>>(), ["ref", "sem", "com", "queue"]);
    assert_eq!(FIOS_AB, 3);
}

#[test]
fn recorded_stages_are_the_modules_eleven_and_segment_pairs_are_the_twenty_valid_ones() {
    assert_eq!((N_STAGES, STAGE_NAMES.len()), (11, 11));
    assert_eq!(STAGE_NAMES[0], "exp_gate_up");
    assert_eq!(STAGE_NAMES[10], "sum");
    let pares = pares_validos();
    assert_eq!(pares.len(), 20);
    assert_eq!(pares.iter().filter(|(t, _)| *t == Tipo::Gdn).count(), 8);
    assert_eq!(pares.iter().filter(|(t, _)| *t == Tipo::Atn).count(), 10);
    assert_eq!(pares.iter().filter(|(t, _)| *t == Tipo::Tok).count(), 2);
    assert_eq!(NOMES_SEG.len(), NSEG);
    assert_eq!(NOMES_TIPO, ["gdn", "atn", "tok"]);
}

/// Os (tipo, segmento) que existem, na ordem da tabela de segmentos (tipo gdn, atn, tok; segmentos na ordem do módulo).
fn pares_validos() -> Vec<(Tipo, Seg)> {
    const SEGS: [Seg; NSEG] = [Seg::Embedding, Seg::MixerFim, Seg::AtnQkv, Seg::AtnNucleo, Seg::PosMixer, Seg::Roteador, Seg::TopK, Seg::CacheH2d, Seg::S3, Seg::HostMoe, Seg::HostCamada, Seg::Cauda];
    let mut v = Vec::new();
    for t in [Tipo::Gdn, Tipo::Atn, Tipo::Tok] {
        for s in SEGS {
            if s.vale_em(t) {
                v.push((t, s));
            }
        }
    }
    v
}

fn passos_esperados(n: usize, decode: usize) -> u64 {
    let caudas = if n > 1 { 2 } else { 1 } + decode;
    ((n + decode) * NCAM + caudas) as u64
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
    let calib = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../qual-runs/G4D2-MODELO-GPU-20261115/calib-g4d2-p1p2.tsv")).expect("G4d2 calibration");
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
    f.write_all(cabecalho.as_bytes()).expect("write the header");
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

fn run_g16t() {
    let Some(s) = sessao() else { return };
    let gguf = std::env::var_os("GROOT_GGUF").map(PathBuf::from).filter(|p| p.is_file());
    let calib = std::env::var_os("LASTRO_G4E_CALIB_TSV").map(PathBuf::from);
    let prefixo = std::env::var_os("LASTRO_G16T_SAIDA").map(PathBuf::from);
    let base_bytes = std::env::var("LASTRO_G4E_BASE_BYTES").ok().and_then(|v| v.trim().parse::<u64>().ok());
    let (Some(gguf), Some(calib), Some(prefixo), Some(base_bytes)) = (gguf, calib, prefixo, base_bytes) else {
        sem_prova("GROOT_GGUF, LASTRO_G4E_CALIB_TSV, LASTRO_G16T_SAIDA ou LASTRO_G4E_BASE_BYTES ausente ou inválida");
    };
    if ["LASTRO_GEMV", "LASTRO_GEMV_EXPERT", "LASTRO_EXPERTS_GRADE", "LASTRO_RASCUNHO", "LASTRO_CACHE", "LASTRO_CACHE_FIOS", "LASTRO_ENCADEIA", "LASTRO_PERFIL_SEG", "LASTRO_EVENT_PROFILE", "LASTRO_EVENT_PROFILE_STRIDE"].iter().any(|v| std::env::var_os(v).is_some()) {
        sem_prova("LASTRO_GEMV, LASTRO_GEMV_EXPERT, LASTRO_EXPERTS_GRADE, LASTRO_RASCUNHO, LASTRO_CACHE, LASTRO_CACHE_FIOS, LASTRO_ENCADEIA, LASTRO_PERFIL_SEG, LASTRO_EVENT_PROFILE e LASTRO_EVENT_PROFILE_STRIDE não podem estar definidas: o harness da janela do motor fixa as chaves (denso e experts em v2a, agrupamento no padrão, rascunho fixo, cópia paralela; encadeia por pedido)");
    }
    let pretest = parse_mode(std::env::var("LASTRO_G16T_MODE").ok().as_deref()).unwrap_or_else(|e| sem_prova(&e));
    let stride = match std::env::var("LASTRO_G16T_STRIDE") {
        Ok(t) => parse_stride(&t).unwrap_or_else(|e| sem_prova(&e)),
        Err(_) => STRIDE_PADRAO,
    };
    event_profile::set_stride(stride).unwrap_or_else(|e| sem_prova(&e));
    if event_profile::stride().ok() != Some(stride) {
        sem_prova("the effective sampling stride is not the one set by the harness");
    }
    println!("MODO: {} stride {stride}", if pretest { "pretest" } else { "full" });
    cache_copia::define_fios(FIOS_AB).unwrap_or_else(|e| sem_prova(&e));
    define_chave_densa(ChaveDensa::V2a);
    define_chave_expert(ChaveExpert::V2a);
    let com_sufixo = |suf: &str| -> PathBuf {
        let mut o = prefixo.clone().into_os_string();
        o.push(suf);
        PathBuf::from(o)
    };
    let (p_resumo, p_passos, p_seg, p_evt) = (com_sufixo(".resumo.tsv"), com_sufixo(".passos.tsv"), com_sufixo(".seg.tsv"), com_sufixo(".evt.tsv"));
    if [&p_resumo, &p_passos, &p_seg, &p_evt].iter().any(|p| p.exists()) {
        sem_prova("LASTRO_G16T_SAIDA já tem tabela (uma execução por prefixo)");
    }
    if std::env::var_os("LASTRO_G4E_CTX").is_some() || std::env::var_os("LASTRO_G4E_KV").is_some() {
        sem_prova("LASTRO_G4E_CTX e LASTRO_G4E_KV não valem na janela do motor (o orçamento é o do G4e)");
    }
    let (fmt, ctx) = (FormatoKv::F32, CTX_PADRAO);
    let lim = le_limites_d(&calib).unwrap_or_else(|e| sem_prova(&format!("calibração: {e}")));
    let lc = limites_cruzados(&std::fs::read_to_string(&calib).unwrap_or_else(|e| sem_prova(&format!("calibração: {e}")))).unwrap_or_else(|e| sem_prova(&format!("calibração: {e}")));
    let plano = script_for_mode(pretest);
    let casos = cases_for_mode(pretest);
    let mut dados: std::collections::BTreeMap<&str, DadosCaso> = std::collections::BTreeMap::new();
    for &(caso, decode) in &casos {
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
    let mut modelo = ModeloGpu::novo(&s, d, &pg.pesos()).unwrap_or_else(|e| reprova(&format!("GPU error: ModeloGpu::novo: {e}")));
    let u1 = usado();
    println!("CARGA: modelo na GPU em {:.1} s, pesos medidos {} bytes", t_carga.elapsed().as_secs_f64(), modelo.vram_pesos());
    let dev = DispositivoCuda::novo(s.clone(), STAGING).unwrap_or_else(|e| reprova(&format!("GPU error: dispositivo: {e}")));
    let cfg = ConfigCache { orcamento_bytes: o.sobra_cache, pouso_bytes: POUSO, politica: PoliticaCache::SemDespejoNoPrefill, registrar_eventos: false };
    let mut cache = CacheExperts::novo(f.clone(), cfg, dev).unwrap_or_else(|e| reprova(&format!("GPU error: cache: {e}")));
    let u2 = usado();
    let cache_alocado = cache.bytes_vram();
    println!("CACHE: orcamento {} bytes, alocado {cache_alocado} bytes", o.sobra_cache);
    let mut pico = u2;

    let mut t_resumo = cria_tabela(&p_resumo, "pedido\tcaso\tvia\tdescartado\tcampo\tvalor\n");
    let mut t_passos = cria_tabela(&p_passos, "pedido\tcaso\tvia\tdescartado\tpasso\tms\tid\tmargem\n");
    let mut t_seg = cria_tabela(&p_seg, "pedido\tcaso\tvia\tdescartado\ttipo\tseg\tns\n");
    let mut t_evt = cria_tabela(&p_evt, "request\tcase\tlane\tdiscarded\tstage\tgpu_ns\tgap_ns\tlaunches\thalf_gpu_ns\n");
    let mut falhas: Vec<String> = Vec::new();
    // referência do cruzamento de cada prompt: o PRIMEIRO pedido do prompt (ref descartado)
    let mut referencias: std::collections::BTreeMap<&str, Referencia> = std::collections::BTreeMap::new();
    let mut ref_hashes_iguais = true;
    let mut ref_ids_iguais = true;

    for (k, ped) in plano.iter().enumerate() {
        let pedido = k + 1;
        let (caso, nome) = (ped.caso, ped.braco.nome());
        let dc = &dados[caso];
        let (ids, dump_logits, decode) = (&dc.ids, &dc.dump_logits, dc.decode);
        define_chave_rascunho(ped.braco.rascunho());
        cache_copia::define_chave(ped.braco.copia());
        encadeia::define_chave(ped.braco.encadeia());
        perfil_seg::define_chave(ped.braco.perfil());
        event_profile::set_key(ped.braco.evt());
        if encadeia::chave().ok() != Some(ped.braco.encadeia()) || perfil_seg::chave().ok() != Some(ped.braco.perfil()) || event_profile::key().ok() != Some(ped.braco.evt()) {
            falhas.push(format!("pedido {pedido}: as chaves LASTRO_ENCADEIA ({:?}), LASTRO_PERFIL_SEG ({:?}) e LASTRO_EVENT_PROFILE ({:?}) efetivas não são as da via {nome}", encadeia::chave().ok(), perfil_seg::chave().ok(), event_profile::key().ok()));
        }
        perfil_seg::zera();
        event_profile::reset();
        if chave_rascunho().ok() != Some(ped.braco.rascunho()) || cache_copia::chave().ok() != Some(ped.braco.copia()) || cache_copia::fios().ok() != Some(FIOS_AB) {
            falhas.push(format!("pedido {pedido}: as chaves efetivas (rascunho {:?}, cópia {:?}, fios {:?}) não são as do braço {nome} com {FIOS_AB} fios", chave_rascunho().ok(), cache_copia::chave().ok(), cache_copia::fios().ok()));
        }
        if chave_grade().ok() != Some(moe_rt::experts_grade::ChaveGrade::Grade) {
            falhas.push(format!("pedido {pedido}: a chave do agrupamento dos experts efetiva não é grade"));
        }
        if moe_rt::gemv_despacho::chave().ok() != Some(ChaveDensa::V2a) || moe_rt::gemv_despacho::chave_expert().ok() != Some(ChaveExpert::V2a) {
            falhas.push(format!("pedido {pedido}: a chave do gemv denso ou dos experts efetiva não é v2a"));
        }
        if k > 0 {
            modelo.reset(&s).unwrap_or_else(|e| reprova(&format!("GPU error: reset antes do pedido {pedido}: {e}")));
        }
        perfil::define_modo(Modo::Desligado);
        let n = ids.prompt.len();
        let (rasc_ref0, rasc_fixo0) = contadores_rascunho();
        let (exp_ref0, exp_grade0) = contadores_experts();
        let (enc_ref0, enc_on0) = encadeia::contadores();
        let cc0 = cache_copia::contadores();
        let (met0, copias0, bytes0) = (cache.metricas().clone(), cache.dispositivo().copias, cache.dispositivo().bytes_copiados);
        let t_ped = Instant::now();
        let t = Instant::now();
        let r1 = modelo.prefill(&s, &mut cache, &ids.prompt[..1]).unwrap_or_else(|e| reprova(&format!("GPU error: prefill: {e}")));
        let seg_pre1 = t.elapsed().as_secs_f64();
        let mut seg_pre = seg_pre1;
        let mut ultimo = r1;
        if n > 1 {
            let t = Instant::now();
            ultimo = modelo.prefill(&s, &mut cache, &ids.prompt[1..]).unwrap_or_else(|e| reprova(&format!("GPU error: prefill: {e}")));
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
            let saida = modelo.decode(&s, &mut cache, proximo).unwrap_or_else(|e| reprova(&format!("GPU error: decode passo {passo}: {e}")));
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
        let foto = perfil_seg::tira();
        let fe = event_profile::take();
        let seg_dec: f64 = tempos_ms.iter().sum::<f64>() / 1000.0;
        let med = mediana(&tempos_ms).unwrap_or(f64::NAN);
        let seg_fora = (t_ped.elapsed().as_secs_f64() - seg_pre - seg_dec).max(0.0);
        pico = pico.max(usado());
        // evidência do caminho: chamadas do rascunho por chave, de `experts()` por caminho e pedaços da cópia por chave neste pedido
        let (rasc_ref1, rasc_fixo1) = contadores_rascunho();
        let (exp_ref1, exp_grade1) = contadores_experts();
        let (exp_ref, exp_grade) = (exp_ref1 - exp_ref0, exp_grade1 - exp_grade0);
        let (enc_ref1, enc_on1) = encadeia::contadores();
        let (enc_ref, enc_on) = (enc_ref1 - enc_ref0, enc_on1 - enc_on0);
        let enc_esperados = passos_esperados(n, decode);
        let (esp_enc_ref, esp_enc_on) = if ped.braco != Braco::Ref { (0, enc_esperados) } else { (enc_esperados, 0) };
        if (enc_ref, enc_on) != (esp_enc_ref, esp_enc_on) {
            println!("CAMINHO-DIVERGENTE: pedido {pedido} ({caso} {nome}): passos de encadeia ref {enc_ref} e on {enc_on} (esperado {esp_enc_ref} e {esp_enc_on})");
        }
        let (rasc_ref, rasc_fixo) = (rasc_ref1 - rasc_ref0, rasc_fixo1 - rasc_fixo0);
        let esperadas = ((n + decode) * NCAM) as u64;
        let cc1 = cache_copia::contadores();
        let met1 = cache.metricas().clone();
        let (copias, bytes) = (cache.dispositivo().copias - copias0, cache.dispositivo().bytes_copiados - bytes0);
        let cc = cache_copia::Contadores {
            pedacos_ref: cc1.pedacos_ref - cc0.pedacos_ref,
            pedacos_paralelo: cc1.pedacos_paralelo - cc0.pedacos_paralelo,
            bytes_ref: cc1.bytes_ref - cc0.bytes_ref,
            bytes_paralelo: cc1.bytes_paralelo - cc0.bytes_paralelo,
            divididos: cc1.divididos - cc0.divididos,
        };
        let (hits, misses, bypass, despejos, bytes_transf) = (met1.hits - met0.hits, met1.misses - met0.misses, met1.bypass - met0.bypass, met1.despejos - met0.despejos, met1.bytes_transferidos - met0.bytes_transferidos);

        // correção contra o dump (limite D do G4d2, SEM ampliação), em TODO pedido de TODO braço e de TODO prompt
        let mut falhas_ped: Vec<String> = Vec::new();
        // o caminho que não rodou como esperado NÃO é falha de corretude (o analisador classifica como SEM PROVA de caminho); fica só no relato
        let fixo_esp = ped.braco.rascunho() == ChaveRascunho::Fixo;
        let par_esp = ped.braco.copia() == ChaveCache::Paralelo;
        let (esp_ped_ref, esp_ped_par) = if par_esp { (0, copias) } else { (copias, 0) };
        let (esp_b_ref, esp_b_par) = if par_esp { (0, bytes) } else { (bytes, 0) };
        let (esp_r_ref, esp_r_fixo) = if fixo_esp { (0, esperadas) } else { (esperadas, 0) };
        if (cc.pedacos_ref, cc.pedacos_paralelo, cc.bytes_ref, cc.bytes_paralelo, rasc_ref, rasc_fixo, exp_ref, exp_grade) != (esp_ped_ref, esp_ped_par, esp_b_ref, esp_b_par, esp_r_ref, esp_r_fixo, 0, esperadas) {
            println!(
                "CAMINHO-DIVERGENTE: pedido {pedido} ({caso} {nome}): pedaços ref {} e paralelo {} (esperado {esp_ped_ref} e {esp_ped_par}), bytes ref {} e paralelo {} (esperado {esp_b_ref} e {esp_b_par}), rascunho ref {rasc_ref} e fixo {rasc_fixo} (esperado {esp_r_ref} e {esp_r_fixo}), experts() ref {exp_ref} e grade {exp_grade} (esperado 0 e {esperadas})",
                cc.pedacos_ref, cc.pedacos_paralelo, cc.bytes_ref, cc.bytes_paralelo
            );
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
        // cruzamento com a referência do prompt (o primeiro pedido do prompt, ref/ref)
        let hash_t = hash_todos(&logits_todos);
        let cr = match referencias.get(caso) {
            None => Cruzamento { l2_max: 0.0, abs_max: 0.0, div_passo: None, div_gap: None, div_aceita: true },
            Some(r) => cruza(&r.logits_todos, &r.ids, &logits_passos, &argmax_gpu, &lc),
        };
        let igual_ref_bit = referencias.get(caso).map(|r| r.hash_todos == hash_t && r.ids == argmax_gpu);
        // `sem` e `com` têm de dar a saída BIT A BIT igual à do ref (hash de todos os logits e ids): qualquer diferença é REPROVA (os cruzados ficam só no relato)
        if ped.braco != Braco::Ref && igual_ref_bit != Some(true) {
            falhas_ped.push(format!(
                "pedido {pedido} ({caso} {nome}): saída diferente do ref (hash de todos os logits e ids); contra o ref L2 {:.3e}, abs {:.3e}, divergência de id no passo {:?}",
                cr.l2_max, cr.abs_max, cr.div_passo
            ));
        }
        if ped.braco == Braco::Ref {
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
        let invalidos: u64 = [Tipo::Gdn, Tipo::Atn, Tipo::Tok].iter().map(|&t| (0..NSEG).map(move |i| (t, i))).flatten().filter(|&(t, i)| !pares_validos().iter().any(|&(pt, ps)| pt == t && ps as usize == i)).map(|(t, i)| foto.ns[t as usize][i]).sum();
        // o cronômetro por segmento conta em `sem` e `com`: em `ref` TODOS os contadores têm de ser zero (a chave ausente é desligada)
        let esp_passos = if ped.braco != Braco::Ref { decode as u64 } else { 0 };
        let esp_cam = [30 * esp_passos, 10 * esp_passos, 0];
        if (foto.passos, foto.camadas) != (esp_passos, esp_cam) || (ped.braco == Braco::Ref && (foto.soma_ns() != 0 || foto.parede_ns != 0)) || invalidos != 0 {
            println!("CAMINHO-DIVERGENTE: pedido {pedido} ({caso} {nome}): passos cronometrados {} e camadas {:?} (esperado {esp_passos} e {esp_cam:?}), soma {} ns, parede {} ns, ns em pares inválidos {invalidos}", foto.passos, foto.camadas, foto.soma_ns(), foto.parede_ns);
        }
        for (t, sg) in pares_validos() {
            anexa(&mut t_seg, &format!("{pedido}\t{caso}\t{nome}\t{}\t{}\t{}\t{}\n", ped.descartado as u8, NOMES_TIPO[t as usize], sg.nome(), foto.ns[t as usize][sg as usize]));
        }
        // eventos: só em `com`; em `ref` e `sem` TODOS os contadores têm de ser zero. Em `com`: um S3 por camada e passo, um lançamento por etapa em cada S3, 22 eventos por S3, todos resolvidos
        let with_events = matches!(ped.braco, Braco::Com | Braco::Queue);
        let expected_evt_steps = if with_events { decode as u64 } else { 0 };
        // amostragem: so as camadas com (indice da camada + indice do passo) % stride == 0 gravam eventos; todas as camadas (40 por passo) sao vistas
        let expected_seen = 40 * expected_evt_steps;
        let expected_evt_layers = expected_sampled_layers(40, expected_evt_steps, stride);
        let expected_half = if with_events { expected_sampled_half(expected_evt_steps, stride) } else { 0 };
        // via `queue`: a stream foi segurada e solta em TODA camada (retidas = liberadas = camadas) e nenhuma falha, e em TODA camada o primeiro evento do S3 não antecede a marca de liberação (ordem ok = camadas, violações e sem marca = 0); nas outras vias os seis contadores são zero
        let expected_queue = if ped.braco == Braco::Queue { expected_evt_layers } else { 0 };
        let evt_ok = (fe.steps, fe.layers, fe.launches, fe.recorded, fe.resolved, fe.lost) == (expected_evt_steps, expected_evt_layers, [expected_evt_layers; N_STAGES], 22 * expected_evt_layers, 22 * expected_evt_layers, 0)
            && (fe.layers_seen, fe.half_layers) == (if with_events { expected_seen } else { 0 }, expected_half)
            && (fe.queue_held, fe.queue_released, fe.queue_failures) == (expected_queue, expected_queue, 0)
            && (fe.queue_order_ok, fe.queue_order_violation, fe.queue_order_missing) == (expected_queue, 0, 0)
            && (with_events || (fe.sum_gpu_ns() == 0 && fe.sum_gap_ns() == 0 && fe.span_ns == 0 && fe.wall_ns == 0 && fe.descent_ns == 0));
        if !evt_ok {
            println!(
                "CAMINHO-DIVERGENTE: pedido {pedido} ({caso} {nome}): eventos passos {} camadas {} vistas {} primeira metade {} launches {:?} recorded {} resolved {} lost {} (expected passos {expected_evt_steps}, camadas amostradas {expected_evt_layers}, vistas {expected_seen}, primeira metade {expected_half}, launches {expected_evt_layers} por etapa, {} eventos)",
                fe.steps, fe.layers, fe.layers_seen, fe.half_layers, fe.launches, fe.recorded, fe.resolved, fe.lost, 22 * expected_evt_layers
            );
        }
        for e in 0..N_STAGES {
            anexa(&mut t_evt, &format!("{pedido}\t{caso}\t{nome}\t{}\t{}\t{}\t{}\t{}\t{}\n", ped.descartado as u8, STAGE_NAMES[e], fe.gpu_ns[e], fe.gap_ns[e], fe.launches[e], fe.half_gpu_ns[e]));
        }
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
            ("rascunho_chamadas_ref", rasc_ref.to_string()),
            ("rascunho_chamadas_fixo", rasc_fixo.to_string()),
            ("encadeia_passos_ref", enc_ref.to_string()),
            ("encadeia_passos_on", enc_on.to_string()),
            ("encadeia_passos_esperados", enc_esperados.to_string()),
            ("perfil_chave", ped.braco.perfil().nome().to_string()),
            ("perfil_passos", foto.passos.to_string()),
            ("perfil_parede_ns", foto.parede_ns.to_string()),
            ("perfil_soma_ns", foto.soma_ns().to_string()),
            ("perfil_camadas_gdn", foto.camadas[0].to_string()),
            ("perfil_camadas_atn", foto.camadas[1].to_string()),
            ("perfil_ns_pares_invalidos", invalidos.to_string()),
            ("evt_key", ped.braco.evt().name().to_string()),
            ("evt_steps", fe.steps.to_string()),
            ("evt_layers", fe.layers.to_string()),
            ("evt_layers_seen", fe.layers_seen.to_string()),
            ("evt_half_layers", fe.half_layers.to_string()),
            ("evt_recorded", fe.recorded.to_string()),
            ("evt_resolved", fe.resolved.to_string()),
            ("evt_lost", fe.lost.to_string()),
            ("evt_s3_wall_ns", fe.wall_ns.to_string()),
            ("evt_span_ns", fe.span_ns.to_string()),
            ("evt_descent_ns", fe.descent_ns.to_string()),
            ("evt_sum_gpu_ns", fe.sum_gpu_ns().to_string()),
            ("evt_sum_gap_ns", fe.sum_gap_ns().to_string()),
            ("evt_queue_held", fe.queue_held.to_string()),
            ("evt_queue_released", fe.queue_released.to_string()),
            ("evt_queue_failures", fe.queue_failures.to_string()),
            ("evt_queue_order_ok", fe.queue_order_ok.to_string()),
            ("evt_queue_order_violation", fe.queue_order_violation.to_string()),
            ("evt_queue_order_missing", fe.queue_order_missing.to_string()),
            ("dispositivo_copias", copias.to_string()),
            ("dispositivo_bytes_copiados", bytes.to_string()),
            ("cache_hits", hits.to_string()),
            ("cache_misses", misses.to_string()),
            ("cache_bypass", bypass.to_string()),
            ("cache_despejos", despejos.to_string()),
            ("cache_bytes_transferidos", bytes_transf.to_string()),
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
            "PEDIDO {pedido} ({caso} {nome}{}): prefill {n} tokens em {seg_pre:.2} s = {} tok/s; decode {decode} passos em {seg_dec:.3} s = {} tok/s (mediana {med:.2} ms); cruzado L2 {:.2e} abs {:.2e} div {:?}; bit a bit {igual_ref_bit:?}; cópias {copias} (ref {} paralelo {} divididos {}), misses {misses}; rascunho ref {rasc_ref} fixo {rasc_fixo}; experts() grade {exp_grade}",
            if ped.descartado { ", descartado" } else { "" },
            tok_s(n, seg_pre),
            tok_s(decode, seg_dec),
            cr.l2_max,
            cr.abs_max,
            cr.div_passo,
            cc.pedacos_ref,
            cc.pedacos_paralelo,
            cc.divididos
        );
    }

    // VRAM (a mesma conta do G4e): o teto de 12 GiB nominais tem de ter sido respeitado em todos os pedidos, braços e prompts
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
        ("segmentos_gravados", pares_validos().len().to_string()),
        ("stages_recorded", N_STAGES.to_string()),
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
        ("fios", FIOS_AB.to_string()),
        ("stride", stride.to_string()),
        ("mode", if pretest { "pretest" } else { "full" }.to_string()),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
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
        println!("VEREDITO: PASSA (4 prompts nas vias ref, sem e com na mesma execução; VRAM dentro do orçamento, logits dentro do limite D, saída de sem e com bit a bit igual à do ref, contadores dos cronômetros conferidos; decisão pelo analisador)");
    } else {
        for f in &falhas {
            println!("REPROVA-MOTIVO: {f}");
        }
        reprova(&format!("{} motivo(s) acima", falhas.len()));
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
fn chamadas_esperadas_sao_passos_do_modelo_vezes_camadas() {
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
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1 (eventos CUDA por kernel do S3: vias ref, sem e com no modelo completo em 4 prompts)"]
fn gpu_g16t_integra() {
    run_g16t();
}
