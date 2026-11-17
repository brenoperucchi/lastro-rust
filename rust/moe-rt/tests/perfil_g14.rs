//! G14: o PERFIL do passo de decode e do prefill do Lastro com os PADRÕES ATUAIS do motor (gemv denso `v2a`, experts `v2a` (o `ea`) e os 8 experts numa grade só, commit 51f822c),
//! SEM fixar nenhuma chave: `LASTRO_GEMV`, `LASTRO_GEMV_EXPERT` e `LASTRO_EXPERTS_GRADE` não podem estar no ambiente, e o teste lê e REGISTRA as chaves efetivas (denso, experts,
//! agrupamento e se o agrupamento foi pedido explicitamente). Cópia adaptada de `perfil_g10.rs` (que não é alterado); a instrumentação (`src/perfil_g6.rs`), o motor e os
//! kernels não mudaram: o lançamento e a espera já se separam do kernel nos escopos existentes (`Op::Kernel` em modo eventos dá `ker_ms`, `lanc_ms`, `est_ms`).
//! Critério: `qual-runs/G14-PERFIL-PADRAO-20261116/CRITERIO.md` (congelado antes dos dados). É uma MEDIDA com regra de decisão fixa, não uma aprovação.
//! (texto herdado da G6/G10) PERFIL de onde vai o tempo do Lastro no Groot-19B-A3B Q8_0 (modelo completo, o mesmo carregamento, o mesmo orçamento de 12 GiB e o mesmo
//! cache de experts do G4e).
//!
//! O carregamento, as constantes, a leitura do dump e as regras de VRAM e de logits são os de `fechamento_g4e.rs` (incluído como módulo; nada é
//! copiado). O que muda: o roteiro de pedidos (um processo, vários pedidos em sequência, com o modo de sonda trocado entre eles) e a saída.
//!
//! Variáveis (as do G4e, mais uma): `LASTRO_G14_SAIDA` = prefixo dos arquivos de saída (três arquivos NOVOS: `.fases.tsv`, `.lotes.tsv`,
//! `.resumo.tsv`; nenhum pode existir). `LASTRO_G4E_SAIDA` não é usada.
//!
//! Testes de GPU (`#[ignore]`, só com `LASTRO_GPU_TESTES=1`): `gpu_g14_perfil_p2` (p2, 53 tokens), `gpu_g14_perfil_p4` (p4, 37 tokens) e `gpu_g14_perfil_p3` (p3, 2.217 tokens).
//! Os testes puros (sem GPU) conferem o roteiro, o hash, a conta dos contadores e o texto de `executa_g14` (nenhuma chave fixada).
#![allow(dead_code)]
#[path = "fechamento_g4e.rs"]
mod g4e;

use g4e::*;
use moe_rt::cache_experts::*;
use moe_rt::gguf::{ConjuntoGguf, ParamsQwen35Moe};
use moe_rt::modelo_gpu::ModeloGpu;
use moe_rt::orcamento_g4::*;
use moe_rt::experts_grade::{chave_grade_e_explicita, contadores, ChaveGrade};
use moe_rt::gemv_despacho::{chave, chave_expert, Chave, ChaveExpert};
use moe_rt::perfil_g6::{self as perfil, Modo};
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

/// Passos de decode por pedido nos dois perfis (1 a 4 forçados com o argmax do dump; o resto é greedy livre).
const DECODE_G14: usize = 16;

/// Chamadas de `experts()` esperadas em um pedido de `n` tokens de prompt e `d` passos de decode: uma por camada e por token (o prefill passa token a token pelo mesmo
/// caminho de camadas). Com os padrões atuais todas vão pelo agrupamento (`grade`) e nenhuma pelo `ref`.
fn chamadas_esperadas(n: usize, d: usize) -> u64 {
    ((n + d) * NCAM) as u64
}

/// Um pedido do roteiro: o modo da sonda e se o pedido é DESCARTADO da estatística (o primeiro: JIT, página fria, cache vazio).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Pedido {
    modo: Modo,
    descartado: bool,
}

/// Roteiro fixo por perfil (congelado no critério): ordem alternada para que nenhum modo fique sempre antes ou depois de outro.
/// p2 e p4 (prompts pequenos): descartado (desligado), depois parede, eventos, desligado, parede, eventos, desligado (2 medidas por modo, 3 sem sonda).
/// p3: descartado (desligado), parede, eventos, desligado (1 medida por modo, 2 sem sonda; um p3 leva cerca de 3 minutos).
fn roteiro(perfil: &str) -> Option<Vec<Pedido>> {
    let p = |modo, descartado| Pedido { modo, descartado };
    match perfil {
        "p2" | "p4" => Some(vec![
            p(Modo::Desligado, true),
            p(Modo::Parede, false),
            p(Modo::Eventos, false),
            p(Modo::Desligado, false),
            p(Modo::Parede, false),
            p(Modo::Eventos, false),
            p(Modo::Desligado, false),
        ]),
        "p3" => Some(vec![p(Modo::Desligado, true), p(Modo::Parede, false), p(Modo::Eventos, false), p(Modo::Desligado, false)]),
        _ => None,
    }
}

fn nome_modo(m: Modo) -> &'static str {
    match m {
        Modo::Desligado => "desligado",
        Modo::Parede => "parede",
        Modo::Eventos => "eventos",
    }
}

/// FNV-1a de 64 bits sobre os bytes (little endian) dos floats: só para comparar resultados entre pedidos, sem valor criptográfico.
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
fn roteiro_tem_um_descartado_primeiro_e_todos_os_modos() {
    for perfil in ["p2", "p4", "p3"] {
        let r = roteiro(perfil).expect("roteiro");
        assert!(r[0].descartado && r[0].modo == Modo::Desligado, "{perfil}: o primeiro pedido é o descartado e roda sem sonda");
        assert_eq!(r.iter().filter(|p| p.descartado).count(), 1);
        for m in [Modo::Desligado, Modo::Parede, Modo::Eventos] {
            assert!(r.iter().any(|p| p.modo == m && !p.descartado), "{perfil}: falta uma medida no modo {m:?}");
        }
    }
    assert!(roteiro("outro").is_none());
    assert_eq!(roteiro("p2").unwrap().len(), 7);
    assert_eq!(roteiro("p4").unwrap().len(), 7);
    assert_eq!(roteiro("p3").unwrap().len(), 4);
}

#[test]
fn chamadas_esperadas_contam_uma_por_camada_e_por_token() {
    assert_eq!(chamadas_esperadas(53, 16), 69 * 40);
    assert_eq!(chamadas_esperadas(37, 16), 53 * 40);
    assert_eq!(chamadas_esperadas(2217, 16), 2233 * 40);
    assert_eq!(chamadas_esperadas(1, 0), 40);
}

#[test]
fn executa_nao_fixa_chave_e_registra_as_efetivas() {
    // guarda de texto (o teste real só roda na GPU): dentro de `executa_g14` nenhuma chave é FIXADA (as três `define_*` ficam de fora: valem os padrões do motor),
    // as três variáveis do ambiente são recusadas ANTES de qualquer leitura das chaves, as efetivas são lidas antes do modelo e registradas no resumo, e os contadores entram.
    let src = include_str!("perfil_g14.rs");
    let ini = src.find("\nfn executa_g14(").expect("executa_g14");
    let fim = src[ini..].find("\nfn b_menos(").expect("fim de executa_g14") + ini;
    let corpo = &src[ini..fim];
    assert!(!corpo.contains("define_chave"), "o G14 mede os padrões: nenhuma chave é fixada (define_chave*)");
    let (pr, pl, pm) = (corpo.find("\"LASTRO_GEMV\", \"LASTRO_GEMV_EXPERT\", \"LASTRO_EXPERTS_GRADE\""), corpo.find("chave_grade_e_explicita()"), corpo.find("ModeloGpu::novo("));
    assert!(pr.is_some() && pl.is_some() && pm.is_some() && pr < pl && pl < pm, "recusar as variáveis, depois ler as chaves efetivas, depois criar o modelo");
    for k in ["\"gemv_chave\"", "\"gemv_expert_chave\"", "\"experts_grade_chave\"", "\"experts_grade_explicita\"", "\"experts_chamadas_ref\"", "\"experts_chamadas_grade\"", "CHAVES-EFETIVAS"] {
        assert!(corpo.contains(k), "o resumo/saída registra {k}");
    }
}

#[test]
fn hash_muda_com_um_bit_e_com_a_ordem() {
    let a = [1.0f32, 2.0, 3.0];
    let mut b = a;
    b[1] = f32::from_bits(b[1].to_bits() ^ 1);
    assert_ne!(hash_f32(&a), hash_f32(&b));
    assert_ne!(hash_f32(&a), hash_f32(&[3.0, 2.0, 1.0]));
    assert_eq!(hash_f32(&a), hash_f32(&a));
}

/// Cria o arquivo NOVO (falha se existir) com o cabeçalho. As linhas de cada pedido são anexadas ao fim dele ([`anexa`]): um teto que mate o processo
/// no meio deixa os pedidos já medidos no disco (e a janela os trata como SEM PROVA, porque a tabela não tem todos os pedidos).
fn cria_tabela(caminho: &std::path::Path, cabecalho: &str) -> std::fs::File {
    let mut f = std::fs::OpenOptions::new().write(true).create_new(true).open(caminho).unwrap_or_else(|e| sem_prova(&format!("criar {}: {e}", caminho.display())));
    f.write_all(cabecalho.as_bytes()).expect("gravar o cabeçalho");
    f
}

fn anexa(f: &mut std::fs::File, texto: &str) {
    f.write_all(texto.as_bytes()).expect("gravar a tabela");
    f.flush().expect("gravar a tabela");
}

fn executa_g14(caso: &str) {
    let Some(s) = sessao() else { return };
    let gguf = std::env::var_os("GROOT_GGUF").map(PathBuf::from).filter(|p| p.is_file());
    let calib = std::env::var_os("LASTRO_G4E_CALIB_TSV").map(PathBuf::from);
    let prefixo = std::env::var_os("LASTRO_G14_SAIDA").map(PathBuf::from);
    let base_bytes = std::env::var("LASTRO_G4E_BASE_BYTES").ok().and_then(|v| v.trim().parse::<u64>().ok());
    let (Some(gguf), Some(calib), Some(prefixo), Some(base_bytes)) = (gguf, calib, prefixo, base_bytes) else {
        sem_prova("GROOT_GGUF, LASTRO_G4E_CALIB_TSV, LASTRO_G14_SAIDA ou LASTRO_G4E_BASE_BYTES ausente ou inválida");
    };
    let com_sufixo = |suf: &str| -> PathBuf {
        let mut o = prefixo.clone().into_os_string();
        o.push(suf);
        PathBuf::from(o)
    };
    let (p_fases, p_lotes, p_resumo) = (com_sufixo(".fases.tsv"), com_sufixo(".lotes.tsv"), com_sufixo(".resumo.tsv"));
    if [&p_fases, &p_lotes, &p_resumo].iter().any(|p| p.exists()) {
        sem_prova("LASTRO_G14_SAIDA já tem tabela (uma execução por prefixo)");
    }
    // o contexto e o formato do KV são os do critério da G4e (padrão 32.768, F32): as variáveis de substituição NÃO valem no G14
    if std::env::var_os("LASTRO_G4E_CTX").is_some() || std::env::var_os("LASTRO_G4E_KV").is_some() {
        sem_prova("LASTRO_G4E_CTX e LASTRO_G4E_KV não valem no G14 (o orçamento é o do G4e)");
    }
    // a G14 mede os PADRÕES do motor: nenhuma chave é fixada aqui e as variáveis do ambiente não podem existir (o roteiro as remove; esta é a segunda trava). A leitura abaixo
    // é a PRIMEIRA de cada chave no processo, então vale o padrão do motor; as três têm de resultar em denso `v2a`, experts `v2a` e agrupamento `grade` NÃO explícito.
    if ["LASTRO_GEMV", "LASTRO_GEMV_EXPERT", "LASTRO_EXPERTS_GRADE"].iter().any(|v| std::env::var_os(v).is_some()) {
        sem_prova("LASTRO_GEMV, LASTRO_GEMV_EXPERT e LASTRO_EXPERTS_GRADE não podem estar definidas: o G14 mede os padrões do motor");
    }
    let (k_denso, k_experts, k_grade) = (chave(), chave_expert(), chave_grade_e_explicita());
    let (Ok(k_denso), Ok(k_experts), Ok((k_grade, k_grade_explicita))) = (k_denso, k_experts, k_grade) else {
        sem_prova("alguma chave efetiva do motor ilegível");
    };
    println!("CHAVES-EFETIVAS: gemv={} experts={} agrupamento={} agrupamento_explicito={}", k_denso.nome(), k_experts.nome(), k_grade.nome(), k_grade_explicita);
    if k_denso != Chave::V2a || k_experts != ChaveExpert::V2a || k_grade != ChaveGrade::Grade || k_grade_explicita {
        sem_prova("as chaves efetivas não são os padrões esperados (gemv v2a, experts v2a, agrupamento grade implícito)");
    }
    let (fmt, ctx) = (FormatoKv::F32, CTX_PADRAO);
    let lim = le_limites_d(&calib).unwrap_or_else(|e| sem_prova(&format!("calibração: {e}")));
    let dir = dir_dump(caso);
    let ids = le_ids(&dir).unwrap_or_else(|e| sem_prova(&format!("{caso}: {e}")));
    let plano = roteiro(caso).unwrap_or_else(|| sem_prova("perfil sem roteiro"));
    if ids.prompt.len() as u64 + DECODE_G14 as u64 > ctx {
        sem_prova(&format!("{caso}: prompt de {} tokens mais {DECODE_G14} de decode passam do contexto {ctx}", ids.prompt.len()));
    }
    let dump_logits: Vec<Vec<f32>> = (0..5).map(|st| le_logits_dump(&dir, st).unwrap_or_else(|e| sem_prova(&format!("{caso}: {e}")))).collect();
    for st in 0..5 {
        if argmax_de(&dump_logits[st]).0 != ids.argmax[st] {
            sem_prova(&format!("{caso}: argmax do result_output do dump diferente do ids.txt no passo {st}"));
        }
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
    println!("CACHE: orcamento {} bytes, alocado {cache_alocado} bytes ({:.0} slots do tamanho do expert da camada 0)", o.sobra_cache, cache_alocado as f64 / f.bytes_expert(0) as f64);
    let mut pico = u2;

    // custo das próprias sondas, medido antes dos pedidos (a sonda de parede sem GPU; os eventos numa stream ociosa)
    perfil::define_modo(Modo::Desligado);
    let custo_parede_ns = perfil::custo_sonda_ns(200_000);
    let custo_eventos_ns = perfil::custo_eventos_ns(&s, 5_000);
    println!("SONDA-CUSTO: parede {custo_parede_ns:.1} ns por sonda; eventos {} ns por par de eventos (stream ociosa)", custo_eventos_ns.map_or("n/d".to_string(), |v| format!("{v:.0}")));

    let mut t_fases = cria_tabela(&p_fases, perfil::CABECALHO_FASES);
    let mut t_lotes = cria_tabela(&p_lotes, perfil::CABECALHO_LOTES);
    let mut t_resumo = cria_tabela(&p_resumo, "perfil\tpedido\tmodo\tdescartado\tchave\tvalor\n");
    let mut ref_ids: Option<Vec<u32>> = None;
    let mut ref_hash: Option<u64> = None;
    let mut falhas: Vec<String> = Vec::new();
    let mut contadores_ruins: Vec<String> = Vec::new();
    let mut eventos_invalidos: Vec<String> = Vec::new();
    let mut ids_livres_iguais = true;
    let mut hashes_iguais = true;
    let n = ids.prompt.len();
    let (mut ultimo_parede, mut ultimo_eventos): (Option<f64>, Option<f64>) = (None, None);
    let _ = (&mut ultimo_parede, &mut ultimo_eventos);

    for (k, ped) in plano.iter().enumerate() {
        let pedido = k + 1;
        let modo_s = nome_modo(ped.modo);
        if k > 0 {
            modelo.reset(&s).unwrap_or_else(|e| reprova(&format!("erro de GPU: reset antes do pedido {pedido}: {e}")));
        }
        perfil::define_modo(ped.modo);
        perfil::zera();
        let met0 = cache.metricas().clone();
        let (cref0, cgrade0) = contadores();
        let (cop_b0, cop_n0) = (cache.dispositivo().bytes_copiados, cache.dispositivo().copias);
        let ps0 = perfil::proc_stat();
        let t_ped = Instant::now();

        // prefill: primeiro token sozinho (o arranque frio no primeiro pedido), depois o resto, como no G4e. Cada relógio envolve SÓ a chamada do
        // modelo: extrair, formatar e gravar as tabelas, medir VRAM e ler /proc ficam FORA dos tempos (somam em `fora_do_motor_s`).
        perfil::zera_falhas_eventos();
        let t = Instant::now();
        let r1 = modelo.prefill(&s, &mut cache, &ids.prompt[..1]).unwrap_or_else(|e| reprova(&format!("erro de GPU: prefill: {e}")));
        let seg_pre1 = t.elapsed().as_secs_f64();
        let (l1, c1) = perfil::tira();
        anexa(&mut t_fases, &perfil::tsv_fases(caso, pedido, modo_s, ped.descartado, "prefill_1", &l1));
        anexa(&mut t_lotes, &perfil::tsv_lotes(caso, pedido, modo_s, ped.descartado, "prefill_1", &c1));
        pico = pico.max(usado());
        let mut ultimo = r1;
        let somas_pre1 = perfil::somas(&l1);
        let (mut somas_pre, mut seg_pre_resto) = ((0u64, 0u64, 0u64), 0.0f64);
        if n > 1 {
            let t = Instant::now();
            ultimo = modelo.prefill(&s, &mut cache, &ids.prompt[1..]).unwrap_or_else(|e| reprova(&format!("erro de GPU: prefill: {e}")));
            seg_pre_resto = t.elapsed().as_secs_f64();
            let (l2, c2) = perfil::tira();
            somas_pre = perfil::somas(&l2);
            anexa(&mut t_fases, &perfil::tsv_fases(caso, pedido, modo_s, ped.descartado, "prefill_resto", &l2));
            anexa(&mut t_lotes, &perfil::tsv_lotes(caso, pedido, modo_s, ped.descartado, "prefill_resto", &c2));
        }
        let seg_pre = seg_pre1 + seg_pre_resto;
        pico = pico.max(usado());
        let logits0 = ultimo.pop().and_then(|t| t.logits).unwrap_or_else(|| reprova("prefill sem logits no último token"));
        let h0 = hash_f32(&logits0);
        let mut logits_passos: Vec<Vec<f32>> = vec![logits0];

        // decode: passos 1 a 4 forçados com o argmax do dump; depois greedy. `decode_s` é a SOMA dos tempos das chamadas do modelo (sem a
        // amostragem de VRAM nem o argmax, que o G4e deixava dentro do relógio do laço).
        let mut tempos_ms: Vec<f64> = Vec::new();
        let mut proximo = ids.argmax[0];
        let mut argmax_gpu: Vec<u32> = vec![argmax_de(&logits_passos[0]).0];
        for passo in 1..=DECODE_G14 {
            let t = Instant::now();
            let saida = modelo.decode(&s, &mut cache, proximo).unwrap_or_else(|e| reprova(&format!("erro de GPU: decode passo {passo}: {e}")));
            tempos_ms.push(t.elapsed().as_secs_f64() * 1000.0);
            pico = pico.max(usado());
            let lg = saida.logits.unwrap_or_else(|| reprova("decode sem logits"));
            let (a, _) = argmax_de(&lg);
            argmax_gpu.push(a);
            if passo < 5 {
                logits_passos.push(lg);
                proximo = ids.argmax[passo];
            } else {
                proximo = a;
            }
        }
        let seg_dec: f64 = tempos_ms.iter().sum::<f64>() / 1000.0;
        let (ld, cd) = perfil::tira();
        anexa(&mut t_fases, &perfil::tsv_fases(caso, pedido, modo_s, ped.descartado, "decode", &ld));
        anexa(&mut t_lotes, &perfil::tsv_lotes(caso, pedido, modo_s, ped.descartado, "decode", &cd));
        let somas_dec = perfil::somas(&ld);
        let falhas_ev = perfil::falhas_eventos();
        let seg_motor = seg_pre + seg_dec;
        let seg_fora = (t_ped.elapsed().as_secs_f64() - seg_motor).max(0.0);
        let ps1 = perfil::proc_stat();
        perfil::define_modo(Modo::Desligado);
        pico = pico.max(usado());
        if ped.modo == Modo::Eventos && falhas_ev > 0 {
            eventos_invalidos.push(format!("pedido {pedido}: {falhas_ev} amostra(s) de eventos falharam (criação, gravação ou leitura)"));
        }

        // correção contra o dump (limite D do G4d2), em TODO pedido; e o mesmo resultado em todos os pedidos e modos
        let mut falhas_ped: Vec<String> = Vec::new();
        let mut l2_max = 0f64;
        for st in 0..5usize.min(logits_passos.len()) {
            let l2 = l2_rel(&logits_passos[st], &dump_logits[st]);
            let ab = abs_max(&logits_passos[st], &dump_logits[st]);
            let (a, _) = argmax_de(&logits_passos[st]);
            let lim_arg = if caso == "p2" { 0.0 } else { lim.logit_abs };
            let ok_arg = argmax_ok(a, ids.argmax[st], ids.margem[st], lim_arg);
            l2_max = l2_max.max(l2);
            if !(l2 <= lim.logits) || !(ab <= lim.logit_abs) || !ok_arg {
                falhas_ped.push(format!("pedido {pedido} passo {st}: L2 {l2:.3e}, abs {ab:.3e}, argmax_ok {ok_arg}"));
            }
        }
        if logits_passos.len() != 5 {
            falhas_ped.push(format!("pedido {pedido}: só {} dos 5 passos com logits", logits_passos.len()));
        }
        // ids: os passos 0 a 4 (forçados pelo dump, já cobertos pelo limite D e pelo argmax com margem) têm de ser IGUAIS em todo pedido e modo;
        // os passos 5 a 16 (greedy livre) são RELATO (`ids_livres_iguais`), porque o determinismo bit a bit entre pedidos nunca foi medido.
        match &ref_ids {
            None => ref_ids = Some(argmax_gpu.clone()),
            Some(r) => {
                if r[..5] != argmax_gpu[..5] {
                    falhas_ped.push(format!("pedido {pedido} ({modo_s}): ids dos passos 0 a 4 diferentes dos do primeiro pedido"));
                }
                if r[5..] != argmax_gpu[5..] {
                    ids_livres_iguais = false;
                }
            }
        }
        match ref_hash {
            None => ref_hash = Some(h0),
            Some(r) if r != h0 => hashes_iguais = false,
            _ => {}
        }
        falhas.extend(falhas_ped.iter().cloned());

        let met1 = cache.metricas().clone();
        let (cref1, cgrade1) = contadores();
        let (d_ref, d_grade) = (cref1 - cref0, cgrade1 - cgrade0);
        if d_ref != 0 || d_grade != chamadas_esperadas(n, DECODE_G14) {
            contadores_ruins.push(format!("pedido {pedido}: experts() ref={d_ref} grade={d_grade}, esperado ref=0 grade={}", chamadas_esperadas(n, DECODE_G14)));
        }
        let (cop_b1, cop_n1) = (cache.dispositivo().bytes_copiados, cache.dispositivo().copias);
        let tok_s = |tokens: usize, seg: f64| taxa(tokens, seg).map_or("n/d".to_string(), |v| format!("{v:.4}"));
        let med = mediana(&tempos_ms).unwrap_or(f64::NAN);
        let dp = |a: Option<perfil::ProcStat>, b: Option<perfil::ProcStat>, f: fn(&perfil::ProcStat) -> u64| match (a, b) {
            (Some(a), Some(b)) => b_menos(f(&b), f(&a)).to_string(),
            _ => "n/d".to_string(),
        };
        let linhas: Vec<(&str, String)> = vec![
            ("prefill_tokens", n.to_string()),
            ("prefill_s", format!("{seg_pre:.6}")),
            ("prefill_primeiro_s", format!("{seg_pre1:.6}")),
            ("prefill_resto_s", format!("{seg_pre_resto:.6}")),
            ("prefill_tok_s", tok_s(n, seg_pre)),
            ("prefill_tok_s_2_a_n", if n > 1 { tok_s(n - 1, seg_pre_resto) } else { "n/d".into() }),
            ("decode_passos", DECODE_G14.to_string()),
            ("decode_s", format!("{seg_dec:.6}")),
            ("decode_tok_s", tok_s(DECODE_G14, seg_dec)),
            ("decode_mediana_ms", format!("{med:.3}")),
            ("pedido_s", format!("{seg_motor:.6}")),
            ("fora_do_motor_s", format!("{seg_fora:.6}")),
            ("eventos_falhas", falhas_ev.to_string()),
            ("cache_acessos", (met1.acessos - met0.acessos).to_string()),
            ("cache_hits", (met1.hits - met0.hits).to_string()),
            ("cache_misses", (met1.misses - met0.misses).to_string()),
            ("cache_bypass", (met1.bypass - met0.bypass).to_string()),
            ("cache_despejos", (met1.despejos - met0.despejos).to_string()),
            ("cache_bytes_transferidos", (met1.bytes_transferidos - met0.bytes_transferidos).to_string()),
            ("dispositivo_bytes_copiados", (cop_b1 - cop_b0).to_string()),
            ("dispositivo_copias", (cop_n1 - cop_n0).to_string()),
            ("faltas_menores", dp(ps0, ps1, |p| p.minflt)),
            ("faltas_maiores", dp(ps0, ps1, |p| p.majflt)),
            ("cpu_usuario_ticks", dp(ps0, ps1, |p| p.utime)),
            ("cpu_sistema_ticks", dp(ps0, ps1, |p| p.stime)),
            ("soma_excl_prefill_1_ms", format!("{:.3}", somas_pre1.0 as f64 / 1e6)),
            ("token_total_prefill_1_ms", format!("{:.3}", somas_pre1.1 as f64 / 1e6)),
            ("soma_excl_prefill_resto_ms", format!("{:.3}", somas_pre.0 as f64 / 1e6)),
            ("token_total_prefill_resto_ms", format!("{:.3}", somas_pre.1 as f64 / 1e6)),
            ("soma_excl_decode_ms", format!("{:.3}", somas_dec.0 as f64 / 1e6)),
            ("token_total_decode_ms", format!("{:.3}", somas_dec.1 as f64 / 1e6)),
            ("camada_total_decode_ms", format!("{:.3}", somas_dec.2 as f64 / 1e6)),
            ("logits_prefill_hash", format!("{h0:016x}")),
            ("logits_l2_max_dump", format!("{l2_max:.3e}")),
            ("ids_gerados", argmax_gpu.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(",")),
            ("experts_chamadas_ref", d_ref.to_string()),
            ("experts_chamadas_grade", d_grade.to_string()),
            ("falhas", falhas_ped.len().to_string()),
        ];
        for (kk, v) in &linhas {
            anexa(&mut t_resumo, &format!("{caso}\t{pedido}\t{modo_s}\t{}\t{kk}\t{v}\n", ped.descartado as u8));
        }
        println!(
            "PEDIDO {pedido} ({modo_s}{}): prefill {n} tokens em {seg_pre:.2} s = {} tok/s (primeiro {seg_pre1:.2} s); decode {DECODE_G14} passos em {seg_dec:.2} s = {} tok/s (mediana {med:.1} ms); cache hits {} misses {} bypass {}",
            if ped.descartado { ", descartado" } else { "" },
            tok_s(n, seg_pre),
            tok_s(DECODE_G14, seg_dec),
            met1.hits - met0.hits,
            met1.misses - met0.misses,
            met1.bypass - met0.bypass
        );
    }

    // VRAM (a mesma conta do G4e): o teto de 12 GiB nominais tem de ter sido respeitado em todos os pedidos
    let conta = ContaDeclarada { pesos: modelo.vram_pesos() as u64, kv: o.kv, estado_gdn: o.estado_gdn, workspace: o.workspace, folga: o.folga, pouso: o.pouso, cache: o.sobra_cache, vram_total: o.vram_total };
    let m = MedidaVram { base_outros: base_bytes, u0, u1, u2, pico };
    let rv = avalia_vram(&m, &conta, cache_alocado);
    println!("VRAM: base_outros={base_bytes} u0={u0} u1={u1} u2={u2} pico={pico} pico_processo={} sobrecusto_real={} aux_do_modelo={}", rv.pico_processo, rv.sobrecusto_real, rv.aux_do_modelo);
    for v in &rv.violacoes {
        println!("VRAM-VIOLACAO: {v}");
        falhas.push(v.clone());
    }
    for (kk, v) in [
        ("sonda_custo_parede_ns", format!("{custo_parede_ns:.1}")),
        ("sonda_custo_eventos_ns", custo_eventos_ns.map_or("n/d".to_string(), |v| format!("{v:.0}"))),
        ("vram_pico_processo", rv.pico_processo.to_string()),
        ("vram_u0", u0.to_string()),
        ("vram_u1", u1.to_string()),
        ("vram_u2", u2.to_string()),
        ("vram_pico", pico.to_string()),
        ("vram_cache_alocado", cache_alocado.to_string()),
        ("orc_vram_total", o.vram_total.to_string()),
        ("gemv_chave", chave().map_or("erro".to_string(), |c| c.nome().to_string())),
        ("gemv_expert_chave", chave_expert().map_or("erro".to_string(), |c| c.nome().to_string())),
        ("experts_grade_chave", chave_grade_e_explicita().map_or("erro".to_string(), |(c, _)| c.nome().to_string())),
        ("experts_grade_explicita", chave_grade_e_explicita().map_or("erro".to_string(), |(_, e)| e.to_string())),
        ("hashes_de_logits_iguais", hashes_iguais.to_string()),
        ("ids_livres_iguais", ids_livres_iguais.to_string()),
        ("eventos_validos", eventos_invalidos.is_empty().to_string()),
    ] {
        anexa(&mut t_resumo, &format!("{caso}\t0\tgeral\t0\t{kk}\t{v}\n"));
    }

    let dg = cache.diagnostico();
    println!("CACHE-DIAGNOSTICO: {dg:?}");
    if dg.lotes_abertos != 0 || dg.pinos != 0 || dg.pouso_ocupados != 0 {
        falhas.push(format!("o cache terminou com lote, pino ou pouso preso: lotes {}, pinos {}, pouso ocupado {}", dg.lotes_abertos, dg.pinos, dg.pouso_ocupados));
    }
    println!("HASHES-DE-LOGITS-IGUAIS: {hashes_iguais} (relato: bit a bit entre todos os pedidos e modos)");
    println!("IDS-LIVRES-IGUAIS: {ids_livres_iguais} (relato: passos 5 a 16 de greedy livre em todos os pedidos e modos)");
    if falhas.is_empty() && !eventos_invalidos.is_empty() {
        for m in &eventos_invalidos {
            println!("EVENTOS-INVALIDOS: {m}");
        }
        sem_prova("o modo eventos ficou incompleto (falha de evento); nenhum ker_ms vale e a separação G2/G3 não se aplica");
    }
    if falhas.is_empty() && !contadores_ruins.is_empty() {
        for m in &contadores_ruins {
            println!("CONTADOR-FORA-DO-ESPERADO: {m}");
        }
        sem_prova("o contador de experts() por caminho não bate com o esperado (o perfil não é do caminho dos padrões atuais)");
    }
    if falhas.is_empty() {
        println!("VEREDITO: PASSA ({caso}: perfil medido; VRAM dentro do orçamento, logits dentro do limite D e mesmos ids em todos os pedidos e modos; velocidade só medida)");
    } else {
        for f in &falhas {
            println!("REPROVA-MOTIVO: {f}");
        }
        reprova(&format!("{} motivo(s) acima", falhas.len()));
    }
}

fn b_menos(a: u64, b: u64) -> u64 {
    a.saturating_sub(b)
}

#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1 (janela controlada, perfil p2 do G14, padrões do motor)"]
fn gpu_g14_perfil_p2() {
    executa_g14("p2");
}

#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1 (janela controlada, perfil p4 do G14, padrões do motor)"]
fn gpu_g14_perfil_p4() {
    executa_g14("p4");
}

#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1 (janela controlada, perfil p3 do G14, padrões do motor, teto maior)"]
fn gpu_g14_perfil_p3() {
    executa_g14("p3");
}
