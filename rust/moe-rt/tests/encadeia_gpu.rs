//! G16 etapa 4: `LASTRO_ENCADEIA` = `ref` | `on` no MODELO completo (Groot-19B-A3B Q8_0, o mesmo carregamento, orçamento e cache de experts do G4e a G14; prompt p1 do G-1).
//! Testes de GPU (`#[ignore]`, só com `LASTRO_GPU_TESTES=1` e `GROOT_GGUF`; o Debian não tem GPU: rodam só na janela/5090 com aval do coordenador). Os testes sem prefixo `gpu_` e sem `#[ignore]`
//! rodam em CPU sempre.
//!
//! 1. `gpu_encadeia_ref_x_on_bit_a_bit`: o prefill de p1 e 8 passos de decode com cache FRIO (faltas, cópias H2D do cache dentro do segmento) em `ref`, `on`, `ref` e `on`: os
//!    logits de todos os passos (hash e bits), os ids, as cópias do dispositivo e as faltas do cache têm de ser IGUAIS; o contador de passos prova que `on` rodou.
//! 2. `gpu_encadeia_erro_injetado_em_on_deixa_o_cache_sem_lote_e_o_reset_recupera`: falha injetada no meio das camadas em `on`: erro, nenhum lote preso, `reset` e a saída volta a ser a de `ref`.
//! G17 (`LASTRO_ATTN_CHAIN`): 4. `gpu_encadeia_attn_chain_count_kernel_matches_the_cpu_mirror` (sem modelo: o kernel de contagem contra `nonfinite_count_ref`);
//! 5. `gpu_encadeia_attn_chain_off_x_on_bit_a_bit` (`ref`, `on`+off e `on`+on iguais em tudo; o contador prova 10 camadas encadeadas por token);
//! 6. `gpu_encadeia_attn_chain_nonfinite_is_detected_on_the_device_and_reset_recovers` (NaN plantado no device em cada um dos 4 vetores: erro com o rótulo de `off`,
//!    sem lote preso, e depois do reset a saída volta a ser a de `ref`); 7. `gpu_encadeia_attn_chain_on_without_chained_launch_is_an_explicit_error`.
//! 3. `gpu_encadeia_on_sem_prerequisito_e_erro_explicito`: `on` com `LASTRO_RASCUNHO=ref` e com o perfil G6 ligado recusa com a causa, sem cair em silêncio para `ref`.
//!
//! O carregamento, as constantes e as regras são os de `fechamento_g4e.rs` (incluído como módulo, como em `ab_integra.rs`).
#![allow(dead_code)]
#[path = "fechamento_g4e.rs"]
mod g4e;

use g4e::*;
use moe_rt::cache_experts::*;
use moe_rt::attn_chain::{self, AttnChainKey};
use moe_rt::encadeia::{self, ChaveEncadeia};
use moe_rt::gemv_despacho::{define_chave as define_chave_densa, define_chave_expert, Chave as ChaveDensa, ChaveExpert};
use moe_rt::gguf::{ConjuntoGguf, ParamsQwen35Moe};
use moe_rt::modelo_gpu::ModeloGpu;
use moe_rt::moe_gpu::{estado_da_injecao, injeta_falha_no_segmento};
use moe_rt::orcamento_g4::*;
use moe_rt::perfil_g6::{self as perfil, Modo};
use moe_rt::rascunho_fixo::{define_chave as define_chave_rascunho, ChaveRascunho};
use std::path::PathBuf;
use std::sync::Arc;

const DECODE: usize = 8;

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

/// Resultado de uma execução de p1: hash de cada passo, ids, cópias do dispositivo e faltas do cache.
#[derive(Debug, PartialEq)]
struct Rodada {
    hashes: Vec<u64>,
    ids: Vec<u32>,
    copias: u64,
    misses: u64,
}

struct Fixture {
    s: Arc<cuda_core::Stream>,
    c: ConjuntoGguf,
    modelo: ModeloGpu,
    f: Arc<FonteExperts>,
    sobra_cache: u64,
    prompt: Vec<u32>,
    argmax0: u32,
}

fn monta() -> Option<Fixture> {
    let s = sessao()?;
    let Some(gguf) = std::env::var_os("GROOT_GGUF").map(PathBuf::from).filter(|p| p.is_file()) else {
        sem_prova("GROOT_GGUF ausente ou inválida");
    };
    let base_bytes = std::env::var("LASTRO_G4E_BASE_BYTES").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0);
    // o harness fixa as chaves que não são a testada (denso e experts em v2a, agrupamento no padrão grade, rascunho fixo)
    if ["LASTRO_GEMV", "LASTRO_GEMV_EXPERT", "LASTRO_EXPERTS_GRADE", "LASTRO_RASCUNHO", "LASTRO_ENCADEIA", "LASTRO_ATTN_CHAIN", "LASTRO_R3"].iter().any(|v| std::env::var_os(v).is_some()) {
        sem_prova("LASTRO_GEMV, LASTRO_GEMV_EXPERT, LASTRO_EXPERTS_GRADE, LASTRO_RASCUNHO, LASTRO_ENCADEIA, LASTRO_ATTN_CHAIN e LASTRO_R3 não podem estar definidas: o harness fixa as chaves");
    }
    define_chave_densa(ChaveDensa::V2a);
    define_chave_expert(ChaveExpert::V2a);
    define_chave_rascunho(ChaveRascunho::Fixo);
    let (fmt, ctx) = (FormatoKv::F32, CTX_PADRAO);
    let dir = dir_dump("p1");
    let ids = le_ids(&dir).unwrap_or_else(|e| sem_prova(&format!("p1: {e}")));
    let c = ConjuntoGguf::abrir(&gguf).unwrap_or_else(|e| sem_prova(&format!("abrir o Groot: {e}")));
    let p = ParamsQwen35Moe::de_conjunto(&c).unwrap_or_else(|e| sem_prova(&format!("parâmetros: {e}")));
    let (_, total_cuda) = DispositivoCuda::memoria_livre_total().unwrap_or_else(|e| reprova(&format!("cuMemGetInfo: {e}")));
    let vram_total = VRAM_NOMINAL.min(total_cuda).saturating_sub(base_bytes);
    let inv = InventarioBytes::de_gguf(&c, NCAM).unwrap_or_else(|e| sem_prova(&format!("inventário: {e}")));
    let estado = PlanoEstado::de_params(&p).unwrap_or_else(|e| sem_prova(&format!("estado: {e}")));
    let lw = LargurasWorkspace::de_params(&p).unwrap_or_else(|| sem_prova("larguras do workspace"));
    let ws = bytes_workspace(&lw, D as u64, VOCAB as u64, PASSO_PREFILL).unwrap_or_else(|| sem_prova("workspace transborda"));
    let po = ParamsOrcamento { vram_total, contexto_tokens: ctx, formato_kv: fmt, embedding_na_gpu: true, folga: FOLGA, pouso: POUSO, tokens_por_passo: PASSO_PREFILL };
    let o = orcamento(&inv, &estado, Some(ws), &po);
    if o.estoura || o.invalido || o.sobra_cache == 0 {
        sem_prova("o orçamento declarado estoura a VRAM disponível (nada a medir)");
    }
    // SAFETY: o GGUF do modelo é somente leitura e nenhum teste o altera.
    let f = Arc::new(unsafe { FonteExperts::de_conjunto(&c, NCAM) }.unwrap_or_else(|e| sem_prova(&format!("fonte do Groot: {e}"))));
    let pg = PesosGroot::carrega(&c);
    let d = dims_modelo(&p, VOCAB, ctx as usize, fmt);
    let modelo = ModeloGpu::novo(&s, d, &pg.pesos()).unwrap_or_else(|e| reprova(&format!("erro de GPU: ModeloGpu::novo: {e}")));
    Some(Fixture { s, c, modelo, f, sobra_cache: o.sobra_cache, prompt: ids.prompt.clone(), argmax0: ids.argmax[0] })
}

fn cache_frio(fx: &Fixture) -> CacheExperts<DispositivoCuda> {
    let dev = DispositivoCuda::novo(fx.s.clone(), STAGING).unwrap_or_else(|e| reprova(&format!("erro de GPU: dispositivo: {e}")));
    let cfg = ConfigCache { orcamento_bytes: fx.sobra_cache, pouso_bytes: POUSO, politica: PoliticaCache::SemDespejoNoPrefill, registrar_eventos: false };
    CacheExperts::novo(fx.f.clone(), cfg, dev).unwrap_or_else(|e| reprova(&format!("erro de GPU: cache: {e}")))
}

fn roda(fx: &mut Fixture, chave: ChaveEncadeia) -> Rodada {
    roda_com(fx, chave, AttnChainKey::Off)
}

/// [`roda`] com a chave da atenção encadeada (G17) também fixada.
fn roda_com(fx: &mut Fixture, chave: ChaveEncadeia, chain: AttnChainKey) -> Rodada {
    let mut cache = cache_frio(fx);
    run_with_cache(fx, chave, chain, &mut cache)
}

/// O corpo de [`roda_com`] sobre um cache dado (o braço R3 usa o cache em residência total).
fn run_with_cache(fx: &mut Fixture, chave: ChaveEncadeia, chain: AttnChainKey, cache: &mut CacheExperts<DispositivoCuda>) -> Rodada {
    encadeia::define_chave(chave);
    attn_chain::set_key(chain);
    fx.modelo.reset(&fx.s).unwrap_or_else(|e| reprova(&format!("erro de GPU: reset: {e}")));
    let mut ultimo = fx.modelo.prefill(&fx.s, cache, &fx.prompt).unwrap_or_else(|e| reprova(&format!("erro de GPU: prefill ({}): {e}", chave.nome())));
    let logits0 = ultimo.pop().and_then(|t| t.logits).unwrap_or_else(|| reprova("prefill sem logits no último token"));
    let mut ids = vec![argmax_de(&logits0).0];
    let mut hashes = vec![hash_f32(&logits0)];
    let mut proximo = fx.argmax0;
    for passo in 1..=DECODE {
        let saida = fx.modelo.decode(&fx.s, cache, proximo).unwrap_or_else(|e| reprova(&format!("erro de GPU: decode passo {passo} ({}): {e}", chave.nome())));
        let lg = saida.logits.unwrap_or_else(|| reprova("decode sem logits"));
        ids.push(argmax_de(&lg).0);
        hashes.push(hash_f32(&lg));
        proximo = *ids.last().unwrap_or(&0);
    }
    let dg = cache.diagnostico();
    assert_eq!((dg.lotes_abertos, dg.pinos, dg.pouso_ocupados), (0, 0, 0), "o cache terminou com lote, pino ou pouso preso ({})", chave.nome());
    Rodada { hashes, ids, copias: cache.dispositivo().copias, misses: cache.metricas().misses }
}

#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1 e GROOT_GGUF"]
fn gpu_encadeia_ref_x_on_bit_a_bit() {
    let Some(mut fx) = monta() else { return };
    let (_, on0) = encadeia::contadores();
    let a = roda(&mut fx, ChaveEncadeia::Ref);
    let (_, on1) = encadeia::contadores();
    assert_eq!(on1, on0, "ref não conta passos em on");
    let b = roda(&mut fx, ChaveEncadeia::On);
    let (_, on2) = encadeia::contadores();
    assert!(on2 > on1, "on não rodou (contador de passos em on parado)");
    let c = roda(&mut fx, ChaveEncadeia::Ref);
    let d = roda(&mut fx, ChaveEncadeia::On);
    assert!(a.misses > 0 && a.copias > 0, "o cache frio tinha de ter faltas e cópias H2D: {a:?}");
    assert_eq!(a, c, "duas execuções ref divergiram");
    assert_eq!(a, b, "on difere de ref (hashes dos logits, ids, cópias ou faltas)");
    assert_eq!(b, d, "duas execuções on divergiram");
}

#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1 e GROOT_GGUF"]
fn gpu_encadeia_erro_injetado_em_on_deixa_o_cache_sem_lote_e_o_reset_recupera() {
    let Some(mut fx) = monta() else { return };
    let referencia = roda(&mut fx, ChaveEncadeia::Ref);
    encadeia::define_chave(ChaveEncadeia::On);
    let mut cache = cache_frio(&fx);
    fx.modelo.reset(&fx.s).unwrap_or_else(|e| reprova(&format!("reset: {e}")));
    fx.modelo.injeta_falha_apos_camada(Some(3));
    let r = fx.modelo.prefill(&fx.s, &mut cache, &fx.prompt[..1]);
    assert!(r.is_err(), "a falha injetada em on tinha de dar erro");
    let dg = cache.diagnostico();
    assert_eq!((dg.lotes_abertos, dg.pinos, dg.pouso_ocupados), (0, 0, 0), "erro em on deixou lote, pino ou pouso preso");
    // o modelo inutilizado recusa o passo até o reset
    assert!(fx.modelo.decode(&fx.s, &mut cache, fx.argmax0).is_err());
    drop(cache);
    let depois = roda(&mut fx, ChaveEncadeia::On);
    assert_eq!(depois, referencia, "depois do erro e do reset, on volta a dar a saída de ref");
}

#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1 e GROOT_GGUF"]
fn gpu_encadeia_erro_dentro_do_segmento_s3_espera_antes_de_liberar_e_o_reset_recupera() {
    let Some(mut fx) = monta() else { return };
    let referencia = roda(&mut fx, ChaveEncadeia::Ref);
    encadeia::define_chave(ChaveEncadeia::On);
    let mut cache = cache_frio(&fx);
    fx.modelo.reset(&fx.s).unwrap_or_else(|e| reprova(&format!("reset: {e}")));
    let (inj0, _, _) = estado_da_injecao();
    let esp0 = encadeia::esperas_de_erro();
    // a falha vem DENTRO do S3, depois dos experts lançados Async (kernels pendentes lendo os slots do lote aberto)
    injeta_falha_no_segmento(true);
    let r = fx.modelo.prefill(&fx.s, &mut cache, &fx.prompt[..1]);
    injeta_falha_no_segmento(false);
    let e = r.err().map(|e| e.to_string()).unwrap_or_default();
    assert!(e.contains("falha injetada no segmento S3"), "o erro tinha de ser o injetado no S3: {e:?}");
    let (inj1, pendente, lote) = estado_da_injecao();
    assert_eq!(inj1, inj0 + 1, "a injeção no S3 não ocorreu (exatamente uma vez)");
    assert!(pendente, "na injeção a pendência tinha de estar MARCADA (lançamentos Async sem espera)");
    assert!(lote > 0, "na injeção o lote tinha de estar aberto com entradas (slots lidos pelos kernels pendentes)");
    assert!(encadeia::esperas_de_erro() > esp0, "o erro do segmento tinha de esperar a stream (fecha_segmento) antes do liberar");
    let dg = cache.diagnostico();
    assert_eq!((dg.lotes_abertos, dg.pinos, dg.pouso_ocupados), (0, 0, 0), "erro no S3 deixou lote, pino ou pouso preso");
    assert!(fx.modelo.decode(&fx.s, &mut cache, fx.argmax0).is_err(), "o modelo inutilizado recusa o passo até o reset");
    drop(cache);
    let depois = roda(&mut fx, ChaveEncadeia::On);
    assert_eq!(depois, referencia, "depois do erro no S3 e do reset, on volta a dar a saída de ref");
}

/// G16 S3 fusion (F2): the fused tail (`moe_tail_fused`) and the three separate kernels it replaces (`moe_acc_grade`, `moe_porta`, `moe_soma`) on the SAME fixed synthetic data
/// (N = 2048, 8 expert rows, one shared row, one gate scalar, 8 weights): `acc`, `shg` and `out` must be equal bit for bit. Needs no model (only a GPU), so it runs in the
/// safety stage of the window BEFORE the A/B: an implementation or integration failure of the fused kernel stops the unit there, it is not read as a decision.
#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1"]
fn gpu_encadeia_fusao_cauda_bit_a_bit_n2048() {
    use cutile::prelude::*;
    use cutile::tensor::PartitionMut;
    use moe_rt::encadeia::{Lanc, Lanca};
    use moe_rt::experts_grade::{acc_grade, tail_fused, N_EXPERTS_GRADE};
    use moe_rt::perfil_g6::Op as OpPerfil;
    let Some(s) = sessao() else { return };
    const N: usize = 2048;
    let mut seed: u64 = 0x9e3779b97f4a7c15;
    let mut next = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    };
    let dn_host: Vec<f32> = (0..N_EXPERTS_GRADE * N).map(|_| next()).collect();
    let shd_host: Vec<f32> = (0..N).map(|_| next()).collect();
    let w: [f32; N_EXPERTS_GRADE] = std::array::from_fn(|i| 0.05 + 0.11 * i as f32);
    let up = |v: &[f32]| -> Tensor<f32> { api::copy_host_vec_to_device(&std::sync::Arc::new(v.to_vec())).sync_on(&s).unwrap_or_else(|e| panic!("upload: {e:?}")) };
    let zeros = || -> Tensor<f32> { api::zeros::<f32>(&[N]).sync_on(&s).unwrap_or_else(|e| panic!("zeros: {e:?}")) };
    let (dn, shd, porta, zero) = (up(&dn_host), up(&shd_host), up(&[0.37f32]), zeros());
    let (mut acc_s, mut shg_s, mut out_s) = (zeros(), zeros(), zeros());
    let (mut acc_f, mut shg_f, mut out_f) = (zeros(), zeros(), zeros());
    // SAFETY: every tensor has the sizes the kernels need (N floats, 8 N for `dn`, one float for `porta`), N is a power of two, and each launch is `Sync` (it waits for the stream).
    unsafe {
        acc_grade(&s, Lanc::Sync, &mut acc_s, &zero, &dn, &w, N).expect("separate: acc");
        moe_rt::moe_gpu::moe_kernels::moe_porta((&mut shg_s).partition([N]), &shd, &porta).generics(vec![N.to_string()]).lanca(&s, Lanc::Sync, OpPerfil::Kernel).expect("separate: porta");
        moe_rt::moe_gpu::moe_kernels::moe_soma((&mut out_s).partition([N]), &acc_s, &shg_s).generics(vec![N.to_string()]).lanca(&s, Lanc::Sync, OpPerfil::Kernel).expect("separate: soma");
        tail_fused(&s, Lanc::Sync, &mut acc_f, &mut shg_f, &mut out_f, &zero, &dn, &shd, &porta, &w, N).expect("fused tail");
    }
    let down = |t: &Tensor<f32>| moe_rt::rascunho_fixo::baixa_direta(&s, t, N).expect("download");
    let (a_s, g_s, o_s) = (down(&acc_s), down(&shg_s), down(&out_s));
    let (a_f, g_f, o_f) = (down(&acc_f), down(&shg_f), down(&out_f));
    for (name, v) in [("acc", &a_s), ("shg", &g_s), ("out", &o_s)] {
        assert!(v.iter().all(|x| x.is_finite()) && v.iter().any(|x| *x != 0.0), "{name}: the separate result is trivial or not finite");
    }
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    assert_eq!(bits(&a_s), bits(&a_f), "acc: fused differs from the separate kernels");
    assert_eq!(bits(&g_s), bits(&g_f), "shg: fused differs from the separate kernels");
    assert_eq!(bits(&o_s), bits(&o_f), "out: fused differs from the separate kernels");
}

#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1 e GROOT_GGUF"]
fn gpu_encadeia_on_sem_prerequisito_e_erro_explicito() {
    let Some(mut fx) = monta() else { return };
    encadeia::define_chave(ChaveEncadeia::On);
    let mut cache = cache_frio(&fx);
    // sem LASTRO_RASCUNHO=fixo
    define_chave_rascunho(ChaveRascunho::Ref);
    fx.modelo.reset(&fx.s).unwrap_or_else(|e| reprova(&format!("reset: {e}")));
    let e = fx.modelo.prefill(&fx.s, &mut cache, &fx.prompt[..1]).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(e.contains("LASTRO_RASCUNHO=fixo"), "esperava recusa por rascunho: {e:?}");
    // com o perfil G6 ligado
    define_chave_rascunho(ChaveRascunho::Fixo);
    perfil::define_modo(Modo::Parede);
    fx.modelo.reset(&fx.s).unwrap_or_else(|e| reprova(&format!("reset: {e}")));
    let e = fx.modelo.prefill(&fx.s, &mut cache, &fx.prompt[..1]).err().map(|e| e.to_string()).unwrap_or_default();
    perfil::define_modo(Modo::Desligado);
    assert!(e.contains("perfil G6"), "esperava recusa por perfil: {e:?}");
    // e o cache não ficou com lote preso
    let dg = cache.diagnostico();
    assert_eq!((dg.lotes_abertos, dg.pinos, dg.pouso_ocupados), (0, 0, 0));
}

/// G17: the counting kernel against its CPU mirror on fixed vectors of the four Groot lengths (8192, 512, 512, 4096) with NaN, both infinities, the
/// extremes and subnormals planted; and an all-finite vector counts zero. Needs no model (only a GPU): runs in the safety stage of the window.
#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1"]
fn gpu_encadeia_attn_chain_count_kernel_matches_the_cpu_mirror() {
    use cutile::prelude::*;
    use moe_rt::encadeia::Lanc;
    let Some(s) = sessao() else { return };
    let mut seed: u64 = 0x2545f4914f6cdd1d;
    let mut next = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 40) as f32 / (1u64 << 24) as f32) * 8.0 - 4.0
    };
    let mut cases: Vec<Vec<f32>> = Vec::new();
    for (n, plant) in [(8192usize, vec![(0usize, f32::NAN), (8191, f32::INFINITY), (4097, f32::NEG_INFINITY), (77, f32::from_bits(0x7fc0_1234))]), (512, vec![(511, f32::NAN)]), (512, vec![]), (4096, vec![(1, f32::INFINITY), (2, f32::INFINITY), (3, f32::NAN)])] {
        let mut v: Vec<f32> = (0..n).map(|_| next()).collect();
        v[n / 2] = f32::MAX;
        v[n / 3] = f32::MIN;
        v[n / 5] = 1e-45;
        for (i, x) in plant {
            v[i] = x;
        }
        cases.push(v);
    }
    let mut expected_nonzero = 0;
    for v in &cases {
        let x: Tensor<f32> = api::copy_host_vec_to_device(&Arc::new(v.clone())).sync_on(&s).unwrap_or_else(|e| panic!("upload: {e:?}"));
        let mut out: Tensor<f32> = api::zeros::<f32>(&[1]).sync_on(&s).unwrap_or_else(|e| panic!("zeros: {e:?}"));
        // SAFETY: `Sync` waits the stream; `x` and `out` live until then.
        unsafe { attn_chain::count_nonfinite(&s, Lanc::Sync, &mut out, &x) }.expect("count");
        let got = moe_rt::rascunho_fixo::baixa_direta(&s, &out, 1).expect("download")[0];
        let want = attn_chain::nonfinite_count_ref(v);
        assert_eq!(got.to_bits(), want.to_bits(), "n={}: device counted {got}, CPU {want}", v.len());
        if want != 0.0 {
            expected_nonzero += 1;
        }
    }
    assert_eq!(expected_nonzero, 3, "three of the four cases have planted non-finite values");
}

/// G17: `ref`, `on` with the attention as before (`LASTRO_ATTN_CHAIN=off`, the A of the window) and `on` with the chained attention (the B) give the SAME
/// logits (hash and bits), ids, copies and misses on p1 (prefill + 8 decode steps, cold cache); the counter proves 10 chained layers per token in B only.
#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1 e GROOT_GGUF"]
fn gpu_encadeia_attn_chain_off_x_on_bit_a_bit() {
    let Some(mut fx) = monta() else { return };
    let tokens = (fx.prompt.len() + DECODE) as u64;
    attn_chain::reset_calls();
    let r = roda_com(&mut fx, ChaveEncadeia::Ref, AttnChainKey::Off);
    let a = roda_com(&mut fx, ChaveEncadeia::On, AttnChainKey::Off);
    assert_eq!(attn_chain::calls(), 0, "off never takes the chained attention");
    let b = roda_com(&mut fx, ChaveEncadeia::On, AttnChainKey::On);
    assert_eq!(attn_chain::calls(), 10 * tokens, "on: 10 chained attention layers per token");
    let a2 = roda_com(&mut fx, ChaveEncadeia::On, AttnChainKey::Off);
    let b2 = roda_com(&mut fx, ChaveEncadeia::On, AttnChainKey::On);
    attn_chain::set_key(AttnChainKey::Off);
    assert!(r.misses > 0 && r.copias > 0, "the cold cache had to have misses and copies: {r:?}");
    assert_eq!(r, a, "on+off differs from ref");
    assert_eq!(a, b, "on+chained attention differs from on+off (hashes of the logits, ids, copies or misses)");
    assert_eq!((a, b), (a2, b2), "repeated runs diverged");
}

/// G17: a NaN planted on the device in each of the four counted vectors (q, k, v, `att_porta`) during a chained decode step is still an error of the step,
/// with the label of `off`; no batch stays open; the model refuses steps until `reset`; and after the reset the output is again the one of `ref` (the K/V
/// row written with the NaN was zeroed: a NaN left in the cache would poison later steps through the mask of `atn_split`).
#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1 e GROOT_GGUF"]
fn gpu_encadeia_attn_chain_nonfinite_is_detected_on_the_device_and_reset_recovers() {
    let Some(mut fx) = monta() else { return };
    let referencia = roda(&mut fx, ChaveEncadeia::Ref);
    for (slot, label) in [(0usize, "q/k/v"), (1, "q/k/v"), (2, "q/k/v"), (3, "att_porta")] {
        encadeia::define_chave(ChaveEncadeia::On);
        attn_chain::set_key(AttnChainKey::On);
        let mut cache = cache_frio(&fx);
        fx.modelo.reset(&fx.s).unwrap_or_else(|e| reprova(&format!("reset: {e}")));
        fx.modelo.prefill(&fx.s, &mut cache, &fx.prompt).unwrap_or_else(|e| reprova(&format!("prefill: {e}")));
        let n0 = attn_chain::injections();
        attn_chain::inject_nonfinite_once(Some(slot));
        let r = fx.modelo.decode(&fx.s, &mut cache, fx.argmax0);
        attn_chain::inject_nonfinite_once(None);
        assert_eq!(attn_chain::injections(), n0 + 1, "slot {slot}: the injection did not happen exactly once");
        let e = r.err().map(|e| e.to_string()).unwrap_or_default();
        assert!(e.contains(&format!("{label}: ")) && e.contains("non-finite values (counted on the device"), "slot {slot}: expected the device finiteness error with the label {label:?}: {e:?}");
        assert!(e.contains(&format!("slot {slot})")), "slot {slot}: the first counter that saw the NaN is the planted one: {e:?}");
        let dg = cache.diagnostico();
        assert_eq!((dg.lotes_abertos, dg.pinos, dg.pouso_ocupados), (0, 0, 0), "slot {slot}: the error left a batch, pin or landing slot");
        assert!(fx.modelo.decode(&fx.s, &mut cache, fx.argmax0).is_err(), "slot {slot}: the unusable model refuses the step until reset");
        drop(cache);
        let depois = roda_com(&mut fx, ChaveEncadeia::On, AttnChainKey::On);
        assert_eq!(depois, referencia, "slot {slot}: after the error and the reset, the chained attention gives the output of ref again");
    }
    attn_chain::set_key(AttnChainKey::Off);
}

/// G17: `LASTRO_ATTN_CHAIN=on` with `LASTRO_ENCADEIA=ref` is refused with the cause (never a silent fall back to the attention of before).
#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1 e GROOT_GGUF"]
fn gpu_encadeia_attn_chain_on_without_chained_launch_is_an_explicit_error() {
    let Some(mut fx) = monta() else { return };
    encadeia::define_chave(ChaveEncadeia::Ref);
    attn_chain::set_key(AttnChainKey::On);
    let mut cache = cache_frio(&fx);
    fx.modelo.reset(&fx.s).unwrap_or_else(|e| reprova(&format!("reset: {e}")));
    let e = fx.modelo.prefill(&fx.s, &mut cache, &fx.prompt[..1]).err().map(|e| e.to_string()).unwrap_or_default();
    attn_chain::set_key(AttnChainKey::Off);
    assert!(e.contains("LASTRO_ATTN_CHAIN=on needs LASTRO_ENCADEIA=on"), "expected the refusal: {e:?}");
    let dg = cache.diagnostico();
    assert_eq!((dg.lotes_abertos, dg.pinos, dg.pouso_ocupados), (0, 0, 0));
}

#[test]
fn hash_muda_com_um_bit_e_rodada_compara_todos_os_campos() {
    let a = [1.0f32, 2.0, 3.0];
    let mut b = a;
    b[1] = f32::from_bits(b[1].to_bits() ^ 1);
    assert_ne!(hash_f32(&a), hash_f32(&b));
    let r = Rodada { hashes: vec![1], ids: vec![2], copias: 3, misses: 4 };
    assert_eq!(r, Rodada { hashes: vec![1], ids: vec![2], copias: 3, misses: 4 });
    assert_ne!(r, Rodada { hashes: vec![1], ids: vec![2], copias: 3, misses: 5 });
}

/// Devolve `LASTRO_R3` a `off` mesmo se o teste entrar em pânico (a chave é de processo).
struct ResidentOffOnDrop;

impl Drop for ResidentOffOnDrop {
    fn drop(&mut self) {
        moe_rt::resident::set_key(moe_rt::resident::ResidentKey::Off);
    }
}

// TAREFA-07/08 (R3): dois braços encadeados (`LASTRO_ENCADEIA=on`). Sem R3: cache frio novo a cada execução (`a`, `c`).
// Com R3: UM cache com o orçamento de todos os experts, `preload_all` e `enable_resident` (`b`, `d`). O braço sem R3 roda
// primeiro porque `enable_resident` não tem volta. Entre os braços compara-se só a saída (hashes dos logits e ids): as cópias
// e faltas diferem por construção. O braço R3 prova que nunca pede ao cache: cópias, faltas e acessos do `cache_r3` não mudam depois
// do `preload_all`.
#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1 e GROOT_GGUF"]
fn gpu_encadeia_r3_x_on_bit_a_bit() {
    use moe_rt::resident::{calls, set_key, ResidentKey};
    let Some(mut fx) = monta() else { return };
    let _off = ResidentOffOnDrop;
    // uma passagem pelo R3 por camada por token: prefill do prompt e DECODE passos
    let per_run = (NCAM * (fx.prompt.len() + DECODE)) as u64;
    let (_, on0) = encadeia::contadores();

    // a e c: on SEM R3, cada um com um cache frio novo, ANTES de montar o cache residente (os dois caches nunca vivem juntos)
    set_key(ResidentKey::Off);
    let base_a = calls();
    let a = roda(&mut fx, ChaveEncadeia::On);
    let (_, on1) = encadeia::contadores();
    assert!(on1 > on0, "on sem R3 não rodou (contador de passos em on parado)");
    let c = roda(&mut fx, ChaveEncadeia::On);
    assert_eq!(calls(), base_a, "os braços a e c (sem R3) passaram pelo R3");

    // cache em residência total
    let dev = DispositivoCuda::novo(fx.s.clone(), STAGING).unwrap_or_else(|e| reprova(&format!("erro de GPU: dispositivo: {e}")));
    let cfg = ConfigCache { orcamento_bytes: fx.f.total_expert_bytes(), pouso_bytes: POUSO, politica: PoliticaCache::SemDespejoNoPrefill, registrar_eventos: false };
    let mut cache_r3 = CacheExperts::novo(fx.f.clone(), cfg, dev).unwrap_or_else(|e| reprova(&format!("erro de GPU: cache R3: {e}")));
    cache_r3.preload_all().unwrap_or_else(|e| reprova(&format!("erro de GPU: preload_all: {e}")));
    fx.modelo.enable_resident(&fx.s, &cache_r3).unwrap_or_else(|e| reprova(&format!("erro de GPU: enable_resident: {e}")));
    let copias_r3 = cache_r3.dispositivo().copias;
    let misses_r3 = cache_r3.metricas().misses;
    let acessos_r3 = cache_r3.metricas().acessos;

    // b e d: on COM R3, o mesmo cache_r3
    set_key(ResidentKey::On);
    let base_b = calls();
    let b = run_with_cache(&mut fx, ChaveEncadeia::On, AttnChainKey::Off, &mut cache_r3);
    let (_, on2) = encadeia::contadores();
    assert!(on2 > on1, "on com R3 não rodou (contador de passos em on parado)");
    assert_eq!(calls() - base_b, per_run, "b: o R3 não passou exatamente uma vez por camada por token");
    assert_eq!((b.copias, b.misses, cache_r3.metricas().acessos), (copias_r3, misses_r3, acessos_r3), "b: o braço R3 pediu ao cache (cópias, faltas ou acessos mudaram)");
    let base_d = calls();
    let d = run_with_cache(&mut fx, ChaveEncadeia::On, AttnChainKey::Off, &mut cache_r3);
    assert_eq!(calls() - base_d, per_run, "d: o R3 não passou exatamente uma vez por camada por token");
    assert_eq!((d.copias, d.misses, cache_r3.metricas().acessos), (copias_r3, misses_r3, acessos_r3), "d: o braço R3 pediu ao cache (cópias, faltas ou acessos mudaram)");

    assert_eq!(a, c, "duas execuções on sem R3 divergiram");
    assert_eq!(b, d, "duas execuções on com R3 divergiram");
    assert_eq!((&a.hashes, &a.ids), (&b.hashes, &b.ids), "on com R3 difere de on sem R3 (hashes dos logits ou ids)");
}
