//! R3 (`LASTRO_R3`, experts in full residency): the A/B window that measures ONLY ms per decode step, end to end, on the full model (Groot-19B-A3B Q8_0), in the FULL configuration of each arm.
//! Arms: `ref` (`LASTRO_ENCADEIA=ref`, cold-budget cache, only the bit-for-bit reference of each prompt), `A` (`LASTRO_ENCADEIA=on`, `LASTRO_R3=off`, the expert cache of today: the 12 GiB budget of the
//! G4e, warm across requests) and `B` (`LASTRO_ENCADEIA=on`, `LASTRO_R3=on`, a SECOND cache with the budget of ALL experts, `preload_all` and `enable_resident` once, before the first request).
//! Both caches live for the whole run; A and ref always use the budget cache, B always the resident one. `LASTRO_ATTN_CHAIN=on` in A and B (adopted in G17), `off` in ref; `LASTRO_S3_FUSE=off`
//! everywhere; no instrumentation. Every other key stays at the harness default (as in `g17_integra.rs`, whose loop this one adapts). Prompts p2 and p4, 64 decode steps. Per prompt 17 requests:
//! `ref`, `A A B B` (warm-up, discarded) and 3 blocks `A B B A`. The 12 GiB VRAM rule of the G4e does NOT apply (the resident pool alone is ~15.9 GiB): VRAM is printed, not judged.
//! The table `<prefix>.requests.tsv` has one row per request (request, case, arm, discarded, steps, ms_median, out_hash, r3_calls): `r3_calls` is the number of MoE steps that took the resident path in
//! the request (prefill and decode); zero in ref and A, `NCAM * (prompt + steps)` in B. Variables: those of the G4e plus `LASTRO_R3_SAIDA` (prefix of ONE NEW file) and `LASTRO_R3_PRETEST=1` (pretest:
//! `ref` and `B` of p2, 8 steps). The decision comes from the analyzer, never from this test.
//! GPU test (`#[ignore]`, only with `LASTRO_GPU_TESTES=1`): `gpu_r3_integra`. The pure tests (no GPU) check the script and the arms.
#![allow(dead_code)]
#[path = "fechamento_g4e.rs"]
mod g4e;

use g4e::*;
use moe_rt::attn_chain::{self, AttnChainKey};
use moe_rt::cache_copia::{self, ChaveCache};
use moe_rt::cache_experts::*;
use moe_rt::encadeia::{self, ChaveEncadeia};
use moe_rt::event_profile::{self, EventProfileKey};
use moe_rt::experts_grade::chave_grade;
use moe_rt::gemv_despacho::{define_chave as define_chave_densa, define_chave_expert, Chave as ChaveDensa, ChaveExpert};
use moe_rt::gguf::{ConjuntoGguf, ParamsQwen35Moe};
use moe_rt::modelo_gpu::ModeloGpu;
use moe_rt::orcamento_g4::*;
use moe_rt::perfil_g6::{self as perfil, Modo};
use moe_rt::perfil_seg::{self, ChavePerfilSeg};
use moe_rt::rascunho_fixo::{chave as chave_rascunho, define_chave as define_chave_rascunho, ChaveRascunho};
use moe_rt::resident::{self, ResidentKey};
use moe_rt::s3_fuse::{self, S3FuseKey};
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

/// Decode steps per request (to be frozen in the criterion).
const STEPS: usize = 64;
/// Steps whose next token is forced from the dump (as in the G17 harness); after them each request follows its own argmax.
const FORCADOS: usize = 5;
/// The PRETEST (never decision data): one `ref` and one `B` of the prompt p2, this many decode steps.
const PRETEST_STEPS: usize = 8;
const CASES: [&str; 2] = ["p2", "p4"];
const FIOS_AB: usize = cache_copia::FIOS_PADRAO;
const WARMUP_PER_ARM: usize = 2;
const BLOCKS: usize = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Arm {
    Ref,
    A,
    B,
}

impl Arm {
    fn name(self) -> &'static str {
        match self {
            Arm::Ref => "ref",
            Arm::A => "A",
            Arm::B => "B",
        }
    }
    fn chain(self) -> ChaveEncadeia {
        if self == Arm::Ref {
            ChaveEncadeia::Ref
        } else {
            ChaveEncadeia::On
        }
    }
    fn attn(self) -> AttnChainKey {
        if self == Arm::Ref {
            AttnChainKey::Off
        } else {
            AttnChainKey::On
        }
    }
    fn resident(self) -> ResidentKey {
        if self == Arm::B {
            ResidentKey::On
        } else {
            ResidentKey::Off
        }
    }
}

struct Request {
    case: &'static str,
    arm: Arm,
    discarded: bool,
}

/// The script: per prompt `ref` (discarded), `A A B B` (discarded) and `BLOCKS` blocks `A B B A` (measured).
fn script() -> Vec<Request> {
    let mut v = Vec::new();
    for case in CASES {
        v.push(Request { case, arm: Arm::Ref, discarded: true });
        for arm in [Arm::A, Arm::B] {
            for _ in 0..WARMUP_PER_ARM {
                v.push(Request { case, arm, discarded: true });
            }
        }
        for _ in 0..BLOCKS {
            for arm in [Arm::A, Arm::B, Arm::B, Arm::A] {
                v.push(Request { case, arm, discarded: false });
            }
        }
    }
    v
}

/// The pretest script: `ref` then `B`, both of p2, both discarded.
fn pretest_script() -> Vec<Request> {
    vec![Request { case: "p2", arm: Arm::Ref, discarded: true }, Request { case: "p2", arm: Arm::B, discarded: true }]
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

/// Hash of ALL logits of the steps (0 to STEPS) and of the generated ids of a request.
fn hash_all(l: &[Vec<f32>], ids: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for v in l {
        h ^= hash_f32(v);
        h = h.wrapping_mul(0x100000001b3);
    }
    for i in ids {
        h ^= u64::from(*i);
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn create_table(path: &std::path::Path, header: &str) -> std::fs::File {
    let mut f = std::fs::OpenOptions::new().write(true).create_new(true).open(path).unwrap_or_else(|e| sem_prova(&format!("create {}: {e}", path.display())));
    f.write_all(header.as_bytes()).expect("write the header");
    f
}

fn append(f: &mut std::fs::File, text: &str) {
    f.write_all(text.as_bytes()).expect("write the table");
    f.flush().expect("write the table");
}

/// Returns `LASTRO_R3` to `off` even if the run panics (the key is per process).
struct ResidentOffOnDrop;

impl Drop for ResidentOffOnDrop {
    fn drop(&mut self) {
        resident::set_key(ResidentKey::Off);
    }
}

fn run_r3() {
    let Some(s) = sessao() else { return };
    let gguf = std::env::var_os("GROOT_GGUF").map(PathBuf::from).filter(|p| p.is_file());
    let calib = std::env::var_os("LASTRO_G4E_CALIB_TSV").map(PathBuf::from);
    let prefixo = std::env::var_os("LASTRO_R3_SAIDA").map(PathBuf::from);
    let base_bytes = std::env::var("LASTRO_G4E_BASE_BYTES").ok().and_then(|v| v.trim().parse::<u64>().ok());
    let (Some(gguf), Some(calib), Some(prefixo), Some(base_bytes)) = (gguf, calib, prefixo, base_bytes) else {
        sem_prova("GROOT_GGUF, LASTRO_G4E_CALIB_TSV, LASTRO_R3_SAIDA ou LASTRO_G4E_BASE_BYTES ausente ou inválida");
    };
    if ["LASTRO_GEMV", "LASTRO_GEMV_EXPERT", "LASTRO_EXPERTS_GRADE", "LASTRO_RASCUNHO", "LASTRO_CACHE", "LASTRO_CACHE_FIOS", "LASTRO_ENCADEIA", "LASTRO_PERFIL_SEG", "LASTRO_EVENT_PROFILE", "LASTRO_EVENT_PROFILE_STRIDE", "LASTRO_S3_FUSE", "LASTRO_ATTN_CHAIN", "LASTRO_R3"].iter().any(|v| std::env::var_os(v).is_some()) {
        sem_prova("LASTRO_GEMV, LASTRO_GEMV_EXPERT, LASTRO_EXPERTS_GRADE, LASTRO_RASCUNHO, LASTRO_CACHE, LASTRO_CACHE_FIOS, LASTRO_ENCADEIA, LASTRO_PERFIL_SEG, LASTRO_EVENT_PROFILE, LASTRO_EVENT_PROFILE_STRIDE, LASTRO_S3_FUSE, LASTRO_ATTN_CHAIN e LASTRO_R3 não podem estar definidas: o harness fixa as chaves por pedido");
    }
    let _off = ResidentOffOnDrop;
    cache_copia::define_fios(FIOS_AB).unwrap_or_else(|e| sem_prova(&e));
    define_chave_densa(ChaveDensa::V2a);
    define_chave_expert(ChaveExpert::V2a);
    let com_sufixo = |suf: &str| -> PathBuf {
        let mut o = prefixo.clone().into_os_string();
        o.push(suf);
        PathBuf::from(o)
    };
    let p_requests = com_sufixo(".requests.tsv");
    if p_requests.exists() {
        sem_prova("LASTRO_R3_SAIDA already has a table (one run per prefix)");
    }
    if std::env::var_os("LASTRO_G4E_CTX").is_some() || std::env::var_os("LASTRO_G4E_KV").is_some() {
        sem_prova("LASTRO_G4E_CTX e LASTRO_G4E_KV não valem na janela do motor (o orçamento é o do G4e)");
    }
    let (fmt, ctx) = (FormatoKv::F32, CTX_PADRAO);
    le_limites_d(&calib).unwrap_or_else(|e| sem_prova(&format!("calibração: {e}")));
    let pretest = std::env::var("LASTRO_R3_PRETEST").as_deref() == Ok("1");
    let (plan, steps, casos): (Vec<Request>, usize, Vec<&'static str>) = if pretest { (pretest_script(), PRETEST_STEPS, vec!["p2"]) } else { (script(), STEPS, CASES.to_vec()) };
    let mut dados: std::collections::BTreeMap<&str, IdsDump> = std::collections::BTreeMap::new();
    for caso in casos {
        let dir = dir_dump(caso);
        let ids = le_ids(&dir).unwrap_or_else(|e| sem_prova(&format!("{caso}: {e}")));
        if ids.prompt.len() as u64 + steps as u64 > ctx {
            sem_prova(&format!("{caso}: prompt de {} tokens mais {steps} de decode passam do contexto {ctx}", ids.prompt.len()));
        }
        dados.insert(caso, ids);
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
    // A and ref: the budget cache of today
    let dev = DispositivoCuda::novo(s.clone(), STAGING).unwrap_or_else(|e| reprova(&format!("GPU error: dispositivo: {e}")));
    let cfg = ConfigCache { orcamento_bytes: o.sobra_cache, pouso_bytes: POUSO, politica: PoliticaCache::SemDespejoNoPrefill, registrar_eventos: false };
    let mut cache = CacheExperts::novo(f.clone(), cfg, dev).unwrap_or_else(|e| reprova(&format!("GPU error: cache: {e}")));
    let u2 = usado();
    println!("CACHE-A: orcamento {} bytes, alocado {} bytes", o.sobra_cache, cache.bytes_vram());
    // B: full residency, loaded ONCE before the first request
    let t_r3 = Instant::now();
    let dev_r3 = DispositivoCuda::novo(s.clone(), STAGING).unwrap_or_else(|e| reprova(&format!("GPU error: dispositivo R3: {e}")));
    let cfg_r3 = ConfigCache { orcamento_bytes: f.total_expert_bytes(), pouso_bytes: POUSO, politica: PoliticaCache::SemDespejoNoPrefill, registrar_eventos: false };
    let mut cache_r3 = CacheExperts::novo(f.clone(), cfg_r3, dev_r3).unwrap_or_else(|e| reprova(&format!("GPU error: cache R3: {e}")));
    cache_r3.preload_all().unwrap_or_else(|e| reprova(&format!("GPU error: preload_all: {e}")));
    modelo.enable_resident(&s, &cache_r3).unwrap_or_else(|e| reprova(&format!("GPU error: enable_resident: {e}")));
    let u3 = usado();
    println!("CACHE-B: residencia total {} bytes, alocado {} bytes, carga em {:.1} s", f.total_expert_bytes(), cache_r3.bytes_vram(), t_r3.elapsed().as_secs_f64());
    let (copias_r3, acessos_r3) = (cache_r3.dispositivo().copias, cache_r3.metricas().acessos);
    let mut pico = u3;

    let mut table = create_table(&p_requests, "request\tcase\tarm\tdiscarded\tsteps\tms_median\tout_hash\tr3_calls\n");
    let mut failures: Vec<String> = Vec::new();
    let mut references: std::collections::BTreeMap<&str, u64> = std::collections::BTreeMap::new();
    for (k, req) in plan.iter().enumerate() {
        let number = k + 1;
        let (case, name) = (req.case, req.arm.name());
        let ids = &dados[case];
        define_chave_rascunho(ChaveRascunho::Fixo);
        cache_copia::define_chave(ChaveCache::Paralelo);
        encadeia::define_chave(req.arm.chain());
        perfil_seg::define_chave(ChavePerfilSeg::Desligado);
        event_profile::set_key(EventProfileKey::Off);
        attn_chain::set_key(req.arm.attn());
        s3_fuse::set_key(S3FuseKey::Off);
        resident::set_key(req.arm.resident());
        if encadeia::chave().ok() != Some(req.arm.chain()) || perfil_seg::chave().ok() != Some(ChavePerfilSeg::Desligado) || event_profile::key().ok() != Some(EventProfileKey::Off) || attn_chain::key().ok() != Some(req.arm.attn()) || s3_fuse::key().ok() != Some(S3FuseKey::Off) || resident::key().ok() != Some(req.arm.resident()) {
            failures.push(format!("request {number}: the effective keys are not those of the arm {name}"));
        }
        if chave_rascunho().ok() != Some(ChaveRascunho::Fixo) || cache_copia::chave().ok() != Some(ChaveCache::Paralelo) || cache_copia::fios().ok() != Some(FIOS_AB) {
            failures.push(format!("request {number}: the effective draft or copy keys are not the harness ones"));
        }
        if chave_grade().ok() != Some(moe_rt::experts_grade::ChaveGrade::Grade) {
            failures.push(format!("request {number}: the expert grouping key is not grade"));
        }
        if moe_rt::gemv_despacho::chave().ok() != Some(ChaveDensa::V2a) || moe_rt::gemv_despacho::chave_expert().ok() != Some(ChaveExpert::V2a) {
            failures.push(format!("request {number}: the dense or expert gemv key is not v2a"));
        }
        if k > 0 {
            modelo.reset(&s).unwrap_or_else(|e| reprova(&format!("GPU error: reset before request {number}: {e}")));
        }
        perfil::define_modo(Modo::Desligado);
        let cache_do_braco: &mut CacheExperts<DispositivoCuda> = if req.arm == Arm::B { &mut cache_r3 } else { &mut cache };
        let r3_antes = resident::calls();
        let n = ids.prompt.len();
        let r1 = modelo.prefill(&s, cache_do_braco, &ids.prompt[..1]).unwrap_or_else(|e| reprova(&format!("GPU error: prefill: {e}")));
        let mut last = r1;
        if n > 1 {
            last = modelo.prefill(&s, cache_do_braco, &ids.prompt[1..]).unwrap_or_else(|e| reprova(&format!("GPU error: prefill: {e}")));
        }
        pico = pico.max(usado());
        let logits0 = last.pop().and_then(|t| t.logits).unwrap_or_else(|| reprova("prefill without logits in the last token"));
        let (a0, _) = argmax_de(&logits0);
        let mut all_logits: Vec<Vec<f32>> = vec![logits0];
        let mut all_ids: Vec<u32> = vec![a0];
        let mut times_ms: Vec<f64> = Vec::new();
        let mut next = ids.argmax[0];
        for step in 1..=steps {
            let t = Instant::now();
            let out = modelo.decode(&s, cache_do_braco, next).unwrap_or_else(|e| reprova(&format!("GPU error: decode step {step}: {e}")));
            times_ms.push(t.elapsed().as_secs_f64() * 1000.0);
            pico = pico.max(usado());
            let lg = out.logits.unwrap_or_else(|| reprova("decode without logits"));
            let (a, _) = argmax_de(&lg);
            all_ids.push(a);
            all_logits.push(lg);
            next = if step < FORCADOS { ids.argmax[step] } else { a };
        }
        let r3_calls = resident::calls() - r3_antes;
        let esperado = if req.arm == Arm::B { (NCAM * (n + steps)) as u64 } else { 0 };
        if r3_calls != esperado {
            failures.push(format!("request {number} ({case} {name}): {r3_calls} MoE steps on the resident path (expected {esperado})"));
        }
        let med = mediana(&times_ms).unwrap_or(f64::NAN);
        let hash = hash_all(&all_logits, &all_ids);
        if req.arm == Arm::Ref {
            references.insert(case, hash);
        } else if references.get(case) != Some(&hash) {
            failures.push(format!("request {number} ({case} {name}): the output is not bit for bit equal to the ref"));
        }
        append(&mut table, &format!("{number}\t{case}\t{name}\t{}\t{steps}\t{med:.6}\t{hash:016x}\t{r3_calls}\n", req.discarded as u8));
        println!("REQUEST {number} ({case} {name}{}): median {med:.4} ms/step over {steps} steps, resident MoE steps {r3_calls}, output hash {hash:016x}", if req.discarded { ", discarded" } else { "" });
    }
    if (cache_r3.dispositivo().copias, cache_r3.metricas().acessos) != (copias_r3, acessos_r3) {
        failures.push("the resident cache was asked for experts after preload_all (copies or accesses changed)".to_string());
    }
    for (nome, cc) in [("A", &cache), ("B", &cache_r3)] {
        let dg = cc.diagnostico();
        println!("CACHE-DIAGNOSTICO-{nome}: {dg:?}");
        if dg.lotes_abertos != 0 || dg.pinos != 0 || dg.pouso_ocupados != 0 {
            failures.push(format!("cache {nome} ended with an open batch, a pin or an occupied landing: batches {}, pins {}, landing {}", dg.lotes_abertos, dg.pinos, dg.pouso_ocupados));
        }
    }
    println!("VRAM: base_outros={base_bytes} u0={u0} u1={u1} u2={u2} u3={u3} pico={pico} (informativo: a regra de 12 GiB do G4e nao vale com o R3)");
    if failures.is_empty() {
        println!("VEREDITO: PASSA ({} requests recorded; output bit for bit equal to the ref in every request; the decision is the analyzer's)", plan.len());
    } else {
        for f in &failures {
            println!("REPROVA-MOTIVO: {f}");
        }
        reprova(&format!("{} reason(s) above", failures.len()));
    }
}

#[test]
fn the_script_is_two_prompts_of_seventeen_requests_ref_first_then_a_a_b_b_then_three_palindromic_blocks() {
    assert_eq!(CASES, ["p2", "p4"], "two different prompts");
    let s = script();
    assert_eq!(s.len(), 34);
    for (i, case) in CASES.iter().enumerate() {
        let part = &s[i * 17..(i + 1) * 17];
        assert!(part.iter().all(|r| r.case == *case));
        let arms: Vec<&str> = part.iter().map(|r| r.arm.name()).collect();
        assert_eq!(arms, ["ref", "A", "A", "B", "B", "A", "B", "B", "A", "A", "B", "B", "A", "A", "B", "B", "A"]);
        let discarded: Vec<bool> = part.iter().map(|r| r.discarded).collect();
        assert_eq!(&discarded[..5], &[true; 5]);
        assert!(discarded[5..].iter().all(|d| !d));
    }
    assert_eq!(s.iter().filter(|r| !r.discarded).count(), 24);
    assert_eq!(STEPS, 64);
    assert_eq!(PRETEST_STEPS, 8, "the pretest decodes 8 steps");
    let p = pretest_script();
    assert_eq!(p.iter().map(|r| (r.case, r.arm)).collect::<Vec<_>>(), [("p2", Arm::Ref), ("p2", Arm::B)], "the pretest is one ref and one B of p2");
    assert!(p.iter().all(|r| r.discarded), "the pretest measures nothing");
}

#[test]
fn the_arms_differ_only_in_the_resident_key_between_a_and_b() {
    assert_eq!((Arm::Ref.chain(), Arm::Ref.attn(), Arm::Ref.resident()), (ChaveEncadeia::Ref, AttnChainKey::Off, ResidentKey::Off));
    assert_eq!((Arm::A.chain(), Arm::A.attn(), Arm::A.resident()), (ChaveEncadeia::On, AttnChainKey::On, ResidentKey::Off));
    assert_eq!((Arm::B.chain(), Arm::B.attn(), Arm::B.resident()), (ChaveEncadeia::On, AttnChainKey::On, ResidentKey::On));
}

#[test]
fn the_output_hash_changes_with_one_bit_in_any_step_with_the_step_order_and_with_the_ids() {
    let a = vec![vec![1.0f32, 2.0], vec![3.0, 4.0]];
    let ids = vec![1u32, 2];
    assert_eq!(hash_all(&a, &ids), hash_all(&a.clone(), &ids.clone()));
    let mut b = a.clone();
    b[1][1] = f32::from_bits(b[1][1].to_bits() ^ 1);
    assert_ne!(hash_all(&a, &ids), hash_all(&b, &ids));
    assert_ne!(hash_all(&a, &ids), hash_all(&[a[1].clone(), a[0].clone()], &ids));
    assert_ne!(hash_all(&a, &ids), hash_all(&a, &[1u32, 3]));
}

/// The run loop, as text: B uses the resident cache and A/ref the budget cache, the resident path is counted around the whole request and compared with the expected count, and every non-ref
/// request is compared with the ref hash of its prompt.
#[test]
fn the_run_picks_the_cache_by_arm_counts_the_resident_path_and_compares_every_hash() {
    let src = include_str!("r3_integra.rs");
    let run: &str = &src[src.find("fn run_r3() {").unwrap()..src.find("#[test]\nfn the_script_is_two_prompts").unwrap()];
    let pos = |needle: &str| -> usize {
        assert_eq!(run.matches(needle).count(), 1, "{needle}: exactly once in the run");
        run.find(needle).unwrap()
    };
    let (preload, enable, loop_, keys, pick, before, prefill, after, row) = (
        pos("cache_r3.preload_all()"),
        pos("modelo.enable_resident(&s, &cache_r3)"),
        pos("for (k, req) in plan.iter().enumerate() {"),
        pos("resident::set_key(req.arm.resident());"),
        pos("let cache_do_braco: &mut CacheExperts<DispositivoCuda> = if req.arm == Arm::B { &mut cache_r3 } else { &mut cache };"),
        pos("let r3_antes = resident::calls();"),
        pos("modelo.prefill(&s, cache_do_braco, &ids.prompt[..1])"),
        pos("let r3_calls = resident::calls() - r3_antes;"),
        pos("append(&mut table, &format!("),
    );
    assert!(preload < enable && enable < loop_, "the resident cache is loaded and bound once, before the requests");
    assert!(loop_ < keys && keys < pick && pick < before && before < prefill && prefill < after && after < row, "keys, cache, count, prefill and decode, count, row in this order");
    pos("references.get(case) != Some(&hash)");
    pos("if r3_calls != esperado {");
    let (chain_key, seg_key, event_key, attn_key, fuse_key) = (
        pos("encadeia::define_chave(req.arm.chain());"),
        pos("perfil_seg::define_chave(ChavePerfilSeg::Desligado);"),
        pos("event_profile::set_key(EventProfileKey::Off);"),
        pos("attn_chain::set_key(req.arm.attn());"),
        pos("s3_fuse::set_key(S3FuseKey::Off);"),
    );
    assert!(loop_ < chain_key && chain_key < seg_key && seg_key < event_key && event_key < attn_key && attn_key < fuse_key && fuse_key < keys, "the other keys are fixed per request, in this order, before the resident key");
    pos("references.insert(case, hash);");
    pos("times_ms.push(t.elapsed().as_secs_f64() * 1000.0);");
    pos("let med = mediana(&times_ms).unwrap_or(f64::NAN);");
    pos("{hash:016x}\\t{r3_calls}\\n");
    pos("\"LASTRO_ATTN_CHAIN\", \"LASTRO_R3\"].iter().any");
}

#[test]
#[ignore = "GPU: only with LASTRO_GPU_TESTES=1 (end to end A/B of the resident experts on the full model, prompts p2 and p4)"]
fn gpu_r3_integra() {
    run_r3();
}
