//! G3a: testes do simulador de cache de experts (`moe_rt::cache_sim`). Os testes pequenos são determinísticos e feitos à mão; o teste
//! com o traço real do llama.cpp (dumps `ffn_moe_topk` do G-1, p1 a p3) fica ignorado sem os dumps (`LASTRO_EXIGE_MODELOS=1` falha).
//! Pastas: `G1_DUMP_P1`, `G1_DUMP_P2`, `G1_DUMP_P3` (padrão `$TMPDIR/g1-p1` etc.). O teste real grava as TSV em
//! a pasta `LASTRO_G3A_SAIDA`, só se definida (sem a variável não grava nada no repositório), sempre na mesma ordem.
use moe_rt::cache_sim::*;
use std::fmt::Write as _;
use std::path::PathBuf;

fn cfg(p: Politica, orc: u64, sz: u64) -> Config {
    Config { orcamento_bytes: orc, politica: p, particao: Particao::Global, staging_bytes: sz.max(1), registrar_eventos: true }
}

fn lote(item: u32, b: u64) -> Lote {
    Lote { fase: Fase::Decode, passo: 0, geracao: b, camada: 0, itens: vec![item], tokens: 1 }
}

fn lotes_simples(seq: &[u32]) -> Vec<Lote> {
    seq.iter().enumerate().map(|(b, &i)| lote(i, b as u64)).collect()
}

fn uniforme(n: usize, sz: u64) -> Catalogo {
    Catalogo::novo(vec![sz; n], vec![0; n]).unwrap()
}

fn faltas(p: Politica, cap_itens: u64, seq: &[u32], n: usize) -> (u64, u64) {
    let r = simular(&uniforme(n, 1), &lotes_simples(seq), 1, &cfg(p, cap_itens, 1)).unwrap();
    (r.total.hits, r.total.misses)
}

#[test]
fn lru_a_mao() {
    // cap 2: 1m 2m 1h 3m(sai 2) 2m(sai 1)
    assert_eq!(faltas(Politica::Lru, 2, &[1, 2, 1, 3, 2], 4), (1, 4));
}

#[test]
fn lfu_a_mao_difere_do_lru() {
    // cap 2: 1m 1h 2m 3m 2?  LFU despeja o 2 (freq 1) e depois o 3 (freq 1): 1 acerto; LRU despeja o 1 e acerta o 2: 2 acertos
    let seq = [1, 1, 2, 3, 2];
    assert_eq!(faltas(Politica::Lfu, 2, &seq, 4), (1, 4));
    assert_eq!(faltas(Politica::Lru, 2, &seq, 4), (2, 3));
}

#[test]
fn belady_a_mao_classico() {
    // sequência clássica com 3 quadros: MIN 7 faltas, LRU 10
    let seq = [1, 2, 3, 4, 1, 2, 5, 1, 2, 3, 4, 5];
    assert_eq!(faltas(Politica::Belady, 3, &seq, 6).1, 7);
    assert_eq!(faltas(Politica::Lru, 3, &seq, 6).1, 10);
}

#[test]
fn segmentada_protege_reutilizados_da_varredura() {
    // 1 e 2 são reutilizados; uma varredura 3 4 5 6 passa: a segmentada guarda 1 e 2, o LRU perde os dois
    let seq = [1, 2, 1, 2, 3, 4, 5, 6, 1, 2];
    assert_eq!(faltas(Politica::Segmentada, 2, &seq, 8), (3, 7));
    assert_eq!(faltas(Politica::Lru, 2, &seq, 8), (2, 8));
}

#[test]
fn protegida_por_geracao_a_mao() {
    // cap 2, geração = índice do lote. Janela 1 protege os tocados no lote anterior: ao entrar o 3, o 2 (tocado há 1 geração) fica
    // protegido e sai o 1 (2 gerações), embora o LFU de dentro do grupo antigo seja a única candidata de qualquer jeito.
    let seq = [1, 2, 3, 2];
    let r = simular(&uniforme(4, 1), &lotes_simples(&seq), 1, &cfg(Politica::Protegida { geracoes: 1 }, 2, 1)).unwrap();
    assert_eq!(r.total.hits, 1);
    assert_eq!(r.eventos[2].despejados, vec![1]);
    // protege demais (janela 5): ninguém está fora da janela, cai no LRU mole: mesmo resultado, nunca bypass por causa da geração
    let r = simular(&uniforme(4, 1), &lotes_simples(&seq), 1, &cfg(Politica::Protegida { geracoes: 5 }, 2, 1)).unwrap();
    assert_eq!((r.total.hits, r.total.bypass), (1, 0));
    // entre os antigos sai o MENOS FREQUENTE: 1 tem freq 3, 2 tem freq 1, ambos fora da janela de 0 gerações quando o 3 chega
    let seq = [1, 1, 1, 2, 4, 3];
    let r = simular(&uniforme(5, 1), &lotes_simples(&seq), 1, &cfg(Politica::Protegida { geracoes: 0 }, 2, 1)).unwrap();
    // 4 entra no lugar do 2 (freq 1 contra 3); depois 3 entra no lugar do 4 (freq 1 contra 3)
    assert_eq!(r.eventos[4].despejados, vec![2]);
    assert_eq!(r.eventos[5].despejados, vec![4]);
}

#[test]
fn sem_despejo_no_prefill_a_mao() {
    let mk = |fase, g, it| Lote { fase, passo: 0, geracao: g, camada: 0, itens: vec![it], tokens: 1 };
    // prefill: 0 e 1 entram (espaço livre); o 2 e o 3 fazem bypass sem despejar; o 0 volta e acerta. Decode: o 2 despeja o LRU (o 1).
    let l = vec![mk(Fase::Prefill, 0, 0), mk(Fase::Prefill, 1, 1), mk(Fase::Prefill, 2, 2), mk(Fase::Prefill, 3, 3), mk(Fase::Prefill, 4, 0), mk(Fase::Decode, 5, 2)];
    let r = simular(&uniforme(4, 1), &l, 1, &cfg(Politica::SemDespejoNoPrefill, 2, 1)).unwrap();
    assert_eq!((r.total.hits, r.total.misses, r.total.bypass, r.total.despejos), (1, 5, 2, 1));
    assert_eq!(r.eventos[5].despejados, vec![1]);
    // o LRU na mesma sequência varre o conjunto
    let r = simular(&uniforme(4, 1), &l, 1, &cfg(Politica::Lru, 2, 1)).unwrap();
    assert_eq!(r.total.hits, 0);
}

#[test]
fn protecao_de_uso_gera_bypass_e_nunca_estoura() {
    // um lote com 3 itens e cap 2: os dois primeiros ficam (em uso), o terceiro é bypass
    let cat = uniforme(4, 1);
    let l = vec![Lote { fase: Fase::Prefill, passo: 0, geracao: 0, camada: 0, itens: vec![0, 1, 2], tokens: 3 }, lote(2, 1)];
    for p in [Politica::Lru, Politica::Lfu, Politica::Segmentada, Politica::Belady, Politica::Protegida { geracoes: 0 }, Politica::SemDespejoNoPrefill] {
        let r = simular(&cat, &l, 1, &cfg(p, 2, 1)).unwrap();
        assert!(r.pico_residencia_bytes <= 2, "{p:?}");
        assert!(r.total.bypass >= 1, "{p:?}");
        if p == Politica::Belady {
            // o MIN admite primeiro o item que volta no lote seguinte (o 2) e deixa de fora um dos outros: 3 faltas
            assert_eq!(r.total.misses, 3);
            assert!(r.eventos.iter().any(|e| e.item == 2 && e.admitido && !e.hit));
        } else {
            assert_eq!(r.total.misses, 4, "{p:?}");
            assert!(!r.eventos[2].admitido, "{p:?}: o 3º item do lote cheio não pode entrar");
        }
    }
}

#[test]
fn orcamento_em_bytes_com_classes() {
    // itens 0 e 1 de 10 bytes (classe 0); item 2 de 30 bytes (classe 1)
    let cat = Catalogo::novo(vec![10, 10, 30], vec![0, 0, 1]).unwrap();
    let l = lotes_simples(&[0, 1, 2, 0]);
    let mut c = cfg(Politica::Lru, 40, 30);
    // global: 0 e 1 ocupam 20; o 2 (30) exige despejar o 0 (LRU): 20 - 10 + 30 = 40
    let r = simular(&cat, &l, 1, &c).unwrap();
    assert_eq!(r.eventos[2].despejados, vec![0]);
    assert_eq!(r.pico_residencia_bytes, 40);
    assert_eq!(r.bytes_por_classe, vec![10 + 10 + 10, 30]); // o 0 volta no fim: despeja o 1 (LRU), falta de 10 bytes
    assert_eq!(r.misses_por_classe, vec![3, 1]);
    assert_eq!(r.total.bytes_transferidos, 60);
    // por classe: totais 20 e 30 em 50 -> caps 16 e 24; o item de 30 não cabe no pool de 24: bypass
    c.particao = Particao::PorClasse;
    let r = simular(&cat, &l, 1, &c).unwrap();
    assert_eq!(r.eventos[2].admitido, false);
    assert_eq!(r.total.bypass, 1);
    assert!(r.pico_por_classe[0] <= 16 && r.pico_por_classe[1] == 0);
    // com um pool de 16 bytes cabe 1 item de 10: o 1 despeja o 0, o 0 final volta a faltar
    assert_eq!(r.total.hits, 0);
}

#[test]
fn staging_conta_ondas_e_recusa_staging_pequeno() {
    let cat = uniforme(8, 10);
    let l = vec![Lote { fase: Fase::Prefill, passo: 0, geracao: 0, camada: 0, itens: vec![0, 1, 2, 3, 4], tokens: 5 }];
    let mut c = cfg(Politica::Lru, 100, 20);
    let r = simular(&cat, &l, 1, &c).unwrap();
    assert_eq!((r.total.ondas, r.max_ondas_lote, r.pico_staging_bytes), (3, 3, 20));
    c.staging_bytes = 5;
    assert!(simular(&cat, &l, 1, &c).is_err());
}

#[test]
fn entradas_invalidas_viram_erro() {
    let cat = uniforme(2, 1);
    assert!(simular(&cat, &lotes_simples(&[5]), 1, &cfg(Politica::Lru, 2, 1)).is_err());
    let rep = vec![Lote { fase: Fase::Decode, passo: 0, geracao: 0, camada: 0, itens: vec![1, 1], tokens: 1 }];
    assert!(simular(&cat, &rep, 1, &cfg(Politica::Lru, 2, 1)).is_err());
    assert!(Catalogo::novo(vec![0], vec![0]).is_err());
    assert!(Inventario::de_tsv("h\nx\ty\n", 1).is_err());
}

struct Lcg(u64);
impl Lcg {
    fn prox(&mut self, m: u64) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) % m
    }
}

fn lotes_aleatorios(rng: &mut Lcg, n_itens: u64, n_lotes: usize, max_por_lote: u64) -> Vec<Lote> {
    (0..n_lotes)
        .map(|b| {
            let q = 1 + rng.prox(max_por_lote);
            let mut itens: Vec<u32> = Vec::new();
            while (itens.len() as u64) < q {
                let it = rng.prox(n_itens) as u32;
                if !itens.contains(&it) {
                    itens.push(it);
                }
            }
            Lote { fase: if b < 3 { Fase::Prefill } else { Fase::Decode }, passo: b / 5, geracao: b as u64, camada: b % 3, itens, tokens: 1 }
        })
        .collect()
}

const POLITICAS: [Politica; 6] = [Politica::Lru, Politica::Lfu, Politica::Protegida { geracoes: 1 }, Politica::Segmentada, Politica::SemDespejoNoPrefill, Politica::Belady];

#[test]
fn conservacao_e_invariantes_por_eventos() {
    let mut rng = Lcg(7);
    // tamanhos mistos, 3 classes
    let tam: Vec<u64> = (0..12).map(|i| [10u64, 30, 70][i % 3]).collect();
    let cls: Vec<usize> = (0..12).map(|i| i % 3).collect();
    let cat = Catalogo::novo(tam.clone(), cls).unwrap();
    for _ in 0..20 {
        let lotes = lotes_aleatorios(&mut rng, 12, 40, 4);
        for orc in [0u64, 30, 100, 250, 1000] {
            for p in POLITICAS {
                for part in [Particao::Global, Particao::PorClasse] {
                    let c = Config { orcamento_bytes: orc, politica: p, particao: part, staging_bytes: 70, registrar_eventos: true };
                    let r = simular(&cat, &lotes, 3, &c).unwrap();
                    let acessos: u64 = lotes.iter().map(|l| l.itens.len() as u64).sum();
                    assert_eq!(r.total.acessos, acessos);
                    assert_eq!(r.total.hits + r.total.misses, r.total.acessos, "{p:?}");
                    assert_eq!(r.eventos.len() as u64, r.total.acessos);
                    // bytes transferidos = soma dos bytes de TODAS as faltas, recomputada dos eventos
                    let b_ev: u64 = r.eventos.iter().filter(|e| !e.hit).map(|e| tam[e.item as usize]).sum();
                    assert_eq!(r.total.bytes_transferidos, b_ev, "{p:?} orc {orc}");
                    assert_eq!(r.bytes_por_classe.iter().sum::<u64>(), b_ev);
                    assert_eq!(r.bytes_por_passo.iter().sum::<u64>(), b_ev);
                    assert_eq!(r.por_fase[0].misses + r.por_fase[1].misses, r.total.misses);
                    assert_eq!(r.por_camada.iter().map(|c| c[0].misses + c[1].misses).sum::<u64>(), r.total.misses);
                    // replay: o conjunto residente nunca passa do orçamento, nem do pool; hit só em item residente
                    let mut res = vec![false; 12];
                    let (mut usado, mut pico) = (0u64, 0u64);
                    let mut por_classe = [0u64; 3];
                    let caps: Vec<u64> = match part {
                        Particao::Global => vec![orc],
                        Particao::PorClasse => (0..3).map(|k| (orc as u128 * cat.bytes_da_classe(k) as u128 / cat.bytes_total() as u128) as u64).collect(),
                    };
                    for e in &r.eventos {
                        let i = e.item as usize;
                        if e.hit {
                            assert!(res[i], "hit em item não residente");
                            continue;
                        }
                        assert!(!res[i], "falta em item residente");
                        for &v in &e.despejados {
                            assert!(res[v as usize]);
                            res[v as usize] = false;
                            usado -= tam[v as usize];
                            por_classe[v as usize % 3] -= tam[v as usize];
                            assert!(!lotes[e.lote].itens.contains(&v), "despejou item em uso");
                        }
                        if e.admitido {
                            res[i] = true;
                            usado += tam[i];
                            por_classe[i % 3] += tam[i];
                        } else {
                            assert!(e.despejados.is_empty());
                        }
                        match part {
                            Particao::Global => assert!(usado <= orc),
                            Particao::PorClasse => (0..3).for_each(|k| assert!(por_classe[k] <= caps[k])),
                        }
                        pico = pico.max(usado);
                    }
                    assert_eq!(pico, r.pico_residencia_bytes);
                    assert_eq!(r.eventos.iter().filter(|e| !e.hit && !e.admitido).count() as u64, r.total.bypass);
                    assert_eq!(r.eventos.iter().map(|e| e.despejados.len() as u64).sum::<u64>(), r.total.despejos);
                }
            }
        }
    }
}

/// Mínimo de faltas por programação dinâmica (itens uniformes de 1 byte, capacidade `cap`, mesma regra de lote: os acertos do lote ficam,
/// qualquer subconjunto das faltas pode ser admitido, bypass permitido). Itens < 8 (máscara de bits).
fn otimo_forca_bruta(lotes: &[Vec<u32>], cap: u32) -> u64 {
    fn go(b: usize, mask: u32, lotes: &[Vec<u32>], cap: u32, memo: &mut std::collections::HashMap<(usize, u32), u64>) -> u64 {
        if b == lotes.len() {
            return 0;
        }
        if let Some(&v) = memo.get(&(b, mask)) {
            return v;
        }
        let lote = lotes[b].iter().fold(0u32, |a, &i| a | (1 << i));
        let faltas = (lote & !mask).count_ones() as u64;
        let acertos = lote & mask;
        // próximo conjunto: contém os acertos, sai de (mask | lote), cabe em cap
        let univ = mask | lote;
        let mut melhor = u64::MAX;
        for s in 0..256u32 {
            if s & !univ == 0 && s & acertos == acertos && s.count_ones() <= cap {
                melhor = melhor.min(go(b + 1, s, lotes, cap, memo));
            }
        }
        let r = faltas + melhor;
        memo.insert((b, mask), r);
        r
    }
    let mut memo = std::collections::HashMap::new();
    go(0, 0, lotes, cap, &mut memo)
}

#[test]
fn belady_e_otimo_contra_forca_bruta_e_limita_as_outras() {
    let mut rng = Lcg(2026);
    for rodada in 0..60 {
        let n_itens = 3 + rng.prox(4); // 3..6
        let lotes = lotes_aleatorios(&mut rng, n_itens, 7, 3);
        let brutos: Vec<Vec<u32>> = lotes.iter().map(|l| l.itens.clone()).collect();
        for cap in 1..=3u32 {
            let otimo = otimo_forca_bruta(&brutos, cap);
            let c = uniforme(8, 1);
            let min = simular(&c, &lotes, 3, &cfg(Politica::Belady, cap as u64, 1)).unwrap().total.misses;
            assert_eq!(min, otimo, "rodada {rodada} cap {cap}: MIN {min} contra ótimo por força bruta {otimo}");
            for p in POLITICAS {
                let m = simular(&c, &lotes, 3, &cfg(p, cap as u64, 1)).unwrap().total.misses;
                assert!(m >= otimo, "{p:?} com {m} faltas abaixo do ótimo {otimo}");
            }
        }
    }
}

#[test]
fn inventario_sintetico_e_plano_vram() {
    let tsv = "nome\ttipo\tdims\toffset\tbytes\n\
output.weight\tQ8_0\t4x10\t0\t1000\n\
token_embd.weight\tQ8_0\t4x10\t0\t2000\n\
output_norm.weight\tF32\t4\t0\t16\n\
blk.0.attn_k.weight\tQ8_0\t4x2\t0\t100\n\
blk.0.attn_v.weight\tQ8_0\t4x2\t0\t100\n\
blk.0.ffn_gate_exps.weight\tQ8_0\t4x4x8\t0\t800\n\
blk.0.ffn_up_exps.weight\tQ8_0\t4x4x8\t0\t800\n\
blk.0.ffn_down_exps.weight\tQ8_0\t4x4x8\t0\t800\n\
blk.1.ssm_a\tF32\t2\t0\t8\n\
blk.1.ffn_gate_exps.weight\tQ8_0\t4x4x8\t0\t1600\n\
blk.1.ffn_up_exps.weight\tQ8_0\t4x4x8\t0\t1600\n\
blk.1.ffn_down_exps.weight\tQ8_0\t4x4x8\t0\t1600\n\
blk.2.ffn_gate_exps.weight\tQ8_0\t4x4x8\t0\t9999\n";
    let inv = Inventario::de_tsv(tsv, 2).unwrap();
    assert_eq!((inv.n_experts, inv.camadas_atencao.clone(), inv.camadas_lineares.clone()), (8, vec![0], vec![1]));
    assert_eq!((inv.bytes_expert(0), inv.bytes_expert(1)), (300, 600));
    assert_eq!(inv.mtp_bytes_ignorados, 9999);
    let cat = inv.catalogo().unwrap();
    assert_eq!((cat.len(), cat.n_classes(), cat.bytes_da_classe(0), cat.bytes_da_classe(1)), (16, 2, 8 * 300, 8 * 600));
    assert_eq!(cat.tamanho(8), 600);
    let p = ParamsVram { vram_total: 20_000, reserva: 100, ctx_tokens: 10, bytes_por_elem_kv: 2, embedding_na_gpu: true, area_pouso: 30, estado_gdn_por_camada: 50 };
    let v = plano_vram(&inv, &p);
    // denso: 100+100+8 (camadas) ; lm_head 1016; embedding 2000; kv 1 camada * 10 * (2+2) * 2 = 80; gdn 50; reserva 100; pouso 30
    assert_eq!((v.denso, v.lm_head, v.embedding, v.kv, v.estado_gdn), (208, 1016, 2000, 80, 50));
    assert_eq!(v.residente_total, 208 + 1016 + 2000 + 80 + 50 + 100 + 30);
    assert_eq!(v.sobra_para_cache, 20_000 - v.residente_total);
    let p2 = ParamsVram { vram_total: 10, ..p };
    assert_eq!(plano_vram(&inv, &p2).sobra_para_cache, 0);
}

#[test]
fn lotes_prefill_inteiro_chunk_e_camada_truncada() {
    // 2 camadas, 4 experts, k=2; prefill de 3 tokens; a camada 1 só tem o último token; um passo de decode
    let c0 = CamadaTraco { k: 2, n_tokens: 3, ids: vec![0, 1, 1, 2, 2, 3] };
    let c1 = CamadaTraco { k: 2, n_tokens: 1, ids: vec![3, 0] };
    let d0 = CamadaTraco { k: 2, n_tokens: 1, ids: vec![0, 1] };
    let d1 = CamadaTraco { k: 2, n_tokens: 1, ids: vec![2, 3] };
    let t = Traco { n_camadas: 2, n_experts: 4, passos: vec![vec![c0, c1], vec![d0, d1]] };
    assert_eq!((t.tokens_prefill(), t.tokens_decode()), (3, 1));
    let inteiro = t.lotes(Regime { prefill_chunk: None }).unwrap();
    assert_eq!(inteiro.len(), 4);
    // camada 0: contagens 1:2, 0:1, 2:2, 3:1 -> (tokens desc, id asc) = 1, 2, 0, 3
    assert_eq!(inteiro[0].itens, vec![1, 2, 0, 3]);
    assert_eq!(inteiro[1].itens, vec![4 + 0, 4 + 3]); // camada 1, ids 3 e 0: ambos 1 token -> id asc: 0, 3
    assert_eq!(inteiro[1].tokens, 1);
    let ch = t.lotes(Regime { prefill_chunk: Some(2) }).unwrap();
    // chunk 0 = tokens 0..2 (camada 0 só), chunk 1 = token 2 (camadas 0 e 1), depois decode (2 lotes)
    assert_eq!(ch.len(), 1 + 2 + 2);
    assert_eq!(ch[0].itens, vec![1, 0, 2]); // tokens 0 e 1 da camada 0: 1 duas vezes, 0 e 2 uma
    assert_eq!(ch[1].itens, vec![2, 3]);
    assert_eq!((ch[1].geracao, ch[3].geracao, ch[3].fase), (1, 2, Fase::Decode));
    // sobreposição: camada 0 do decode compara {0,1} com o último token do prefill {2,3}: 0
    let s = t.sobreposicao_consecutiva();
    assert_eq!(s[0], Some(0.0));
    assert_eq!(s[1], Some(0.5)); // {2,3} contra {3,0}: 1 de 2 em comum
}

// ---------------------------------------------------------------------------------------------------------------------
// Traço real
// ---------------------------------------------------------------------------------------------------------------------

fn exige() -> bool {
    std::env::var("LASTRO_EXIGE_MODELOS").as_deref() == Ok("1")
}

fn pasta_dump(n: u32) -> Option<PathBuf> {
    std::env::var_os(format!("G1_DUMP_P{n}"))
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("TMPDIR").map(|t| PathBuf::from(t).join(format!("g1-p{n}"))))
        .filter(|p| p.join("s0-ffn_moe_topk-0.shape").exists())
}

fn raiz_repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

const GIB: f64 = 1073741824.0;

#[test]
fn traco_real_do_groot() {
    let manifesto = raiz_repo().join("qual-runs/G1-REFERENCIA-20261114/manifesto-A-groot-q8.tsv");
    let inv = Inventario::ler_manifesto(&manifesto, 40).expect("manifesto do Groot");
    assert_eq!((inv.n_camadas, inv.n_experts, inv.camadas_atencao.len(), inv.camadas_lineares.len()), (40, 128, 10, 30));
    assert_eq!(inv.kv_elems_por_token_camada, 1024); // K 2x256 + V 2x256
    assert!((0..40).all(|l| inv.bytes_expert(l) == 3 * 1114112));
    assert_eq!(inv.bytes_experts_total(), 40 * 3 * 142606336);
    let cat = inv.catalogo().unwrap();
    assert_eq!((cat.len(), cat.n_classes()), (40 * 128, 1));

    let dumps: Vec<(u32, PathBuf)> = (1..=3).filter_map(|n| pasta_dump(n).map(|p| (n, p))).collect();
    assert!(dumps.len() == 3 || !exige(), "LASTRO_EXIGE_MODELOS=1 e dump p1, p2 ou p3 ausente");
    if dumps.len() < 3 {
        eprintln!("IGNORADO: dumps do G-1 ausentes ({} de 3)", dumps.len());
        return;
    }

    // estado recorrente medido nos dumps do p1: new_state (F32 128x128x32) e conv (F32 3x8192), por camada linear
    let estado_gdn = (128 * 128 * 32 + 3 * 8192) as u64 * 4;
    let params = ParamsVram { vram_total: (12.0 * GIB) as u64, reserva: (1.5 * GIB) as u64, ctx_tokens: 4096, bytes_por_elem_kv: 2, embedding_na_gpu: true, area_pouso: 256 * 1024 * 1024, estado_gdn_por_camada: estado_gdn };
    let plano = plano_vram(&inv, &params);
    let plano_sem_emb = plano_vram(&inv, &ParamsVram { embedding_na_gpu: false, ..params.clone() });

    let orcamentos: [f64; 10] = [0.0, 1.0, 2.0, 4.0, 6.0, 8.0, 9.0, 10.0, 12.0, 16.0];
    let regimes: [(&str, Regime); 2] = [("inteiro", Regime { prefill_chunk: None }), ("chunk512", Regime { prefill_chunk: Some(512) })];
    let staging = 256 * 1024 * 1024u64;
    assert_eq!(params.area_pouso, staging, "área de pouso declarada = staging");
    let mut resumo = String::from("traco\tregime\tpolitica\torcamento_gib\tcabe_12gib\tfase\ttokens\tacessos\thits\tmisses\ttaxa_acerto\tbypass\tdespejos\tbytes_transferidos\tbytes_por_token\tondas\tmax_ondas_lote\tpico_residencia_bytes\tpico_itens\n");
    let mut camadas = String::from("traco\tregime\tpolitica\torcamento_gib\tcamada\tfase\tacessos\thits\ttaxa_acerto\tbytes_transferidos\n");
    let mut sobrep = String::from("traco\tcamada\tsobreposicao_media\n");
    let mut classes = String::from("traco\tregime\tpolitica\torcamento_gib\tclasse\titens_da_classe\tbytes_por_item\tbytes_transferidos\tmisses\tpico_residencia_bytes\tpico_slots\n");
    let mut passos = String::from("traco\tregime\tpolitica\torcamento_gib\tpasso\tacessos\thits\ttaxa_acerto\tbytes_transferidos\n");
    let mut compuls = String::from("traco\tregime\ttokens_prefill\ttokens_decode\titens_distintos\tbytes_compulsorios\n");

    for (n, dir) in &dumps {
        let nome = format!("p{n}");
        let traco = Traco::de_dump(dir, 40, 128).expect("traço");
        assert_eq!(traco.passos.len(), 5, "{nome}: prefill + 4 passos de decode");
        for (l, s) in traco.sobreposicao_consecutiva().iter().enumerate() {
            let _ = writeln!(sobrep, "{nome}\t{l}\t{:.4}", s.unwrap_or(f64::NAN));
        }
        for (rn, rg) in regimes {
            let lotes = traco.lotes(rg).expect("lotes");
            let (tp, td) = (traco.tokens_prefill(), traco.tokens_decode());
            let (itens_dist, bytes_comp) = compulsorios(&cat, &lotes);
            let _ = writeln!(compuls, "{nome}\t{rn}\t{tp}\t{td}\t{itens_dist}\t{bytes_comp}");
            let acessos: u64 = lotes.iter().map(|l| l.itens.len() as u64).sum();
            let mut min_por_orc: Vec<u64> = Vec::new();
            for &g in &orcamentos {
                let orc = (g * GIB) as u64;
                let mut min_faltas = 0;
                let mut faltas_pol: Vec<(Politica, u64)> = Vec::new();
                for p in [Politica::Belady, Politica::Lru, Politica::Lfu, Politica::Protegida { geracoes: 1 }, Politica::Segmentada, Politica::SemDespejoNoPrefill] {
                    let c = Config { orcamento_bytes: orc, politica: p, particao: Particao::Global, staging_bytes: staging, registrar_eventos: false };
                    let r = simular(&cat, &lotes, 40, &c).expect("simular");
                    assert_eq!(r.total.acessos, acessos);
                    assert_eq!(r.total.hits + r.total.misses, r.total.acessos);
                    assert_eq!(r.total.bytes_transferidos, r.total.misses * 3 * 1114112);
                    assert_eq!(r.bytes_por_classe.iter().sum::<u64>(), r.total.bytes_transferidos);
                    assert!(r.pico_residencia_bytes <= orc);
                    // PorClasse com uma classe só = Global
                    let cp = Config { particao: Particao::PorClasse, ..c.clone() };
                    let rp = simular(&cat, &lotes, 40, &cp).unwrap();
                    assert_eq!(rp.total, r.total, "{nome} {rn} {p:?}: PorClasse difere de Global com uma classe");
                    if p == Politica::Belady {
                        min_faltas = r.total.misses;
                        min_por_orc.push(r.total.misses);
                    } else {
                        assert!(r.total.misses >= min_faltas, "{nome} {rn} {p:?} {g} GiB: {} faltas abaixo do MIN {min_faltas}", r.total.misses);
                    }
                    faltas_pol.push((p, r.total.misses));
                    let cabe = (orc <= plano.sobra_para_cache) as u8;
                    let fases = [("prefill", Some(0usize), tp as u64), ("decode", Some(1), td as u64), ("total", None, (tp + td) as u64)];
                    for (fnome, fi, toks) in fases {
                        let m = match fi {
                            Some(i) => r.por_fase[i].clone(),
                            None => r.total.clone(),
                        };
                        let bpt = if toks > 0 { m.bytes_transferidos as f64 / toks as f64 } else { 0.0 };
                        let (pr, pi) = if fi.is_none() { (r.pico_residencia_bytes, r.pico_residencia_itens) } else { (0, 0) };
                        let _ = writeln!(resumo, "{nome}\t{rn}\t{}\t{g:.1}\t{cabe}\t{fnome}\t{toks}\t{}\t{}\t{}\t{:.4}\t{}\t{}\t{}\t{:.0}\t{}\t{}\t{pr}\t{pi}", p.nome(), m.acessos, m.hits, m.misses, m.taxa_acerto(), m.bypass, m.despejos, m.bytes_transferidos, bpt, m.ondas, if fi.is_none() { r.max_ondas_lote } else { 0 });
                    }
                    if g == 4.0 || g == 6.0 {
                        for (l, pc) in r.por_camada.iter().enumerate() {
                            for (fi, fnome) in [(0usize, "prefill"), (1, "decode")] {
                                let m = &pc[fi];
                                let _ = writeln!(camadas, "{nome}\t{rn}\t{}\t{g:.1}\t{l}\t{fnome}\t{}\t{}\t{:.4}\t{}", p.nome(), m.acessos, m.hits, m.taxa_acerto(), m.bytes_transferidos);
                            }
                        }
                    }
                    if g == 4.0 || g == 6.0 {
                        for k in 0..cat.n_classes() {
                            let (qi, bi) = cat.itens_da_classe(k);
                            let _ = writeln!(classes, "{nome}\t{rn}\t{}\t{g:.1}\t{k}\t{qi}\t{bi}\t{}\t{}\t{}\t{}", p.nome(), r.bytes_por_classe[k], r.misses_por_classe[k], r.pico_por_classe[k], r.pico_por_classe[k] / bi);
                        }
                        for (ps, b) in r.bytes_por_passo.iter().enumerate() {
                            let m = &r.por_passo[ps];
                            let _ = writeln!(passos, "{nome}\t{rn}\t{}\t{g:.1}\t{ps}\t{}\t{}\t{:.4}\t{b}", p.nome(), m.acessos, m.hits, m.taxa_acerto());
                        }
                    }
                }
                // com o orçamento que guarda tudo, só sobram as faltas compulsórias
                if orc >= cat.bytes_total() {
                    for (p, f) in &faltas_pol {
                        assert_eq!(*f, itens_dist, "{nome} {rn} {p:?}: com cache de {g} GiB só deveria faltar o compulsório");
                    }
                }
            }
            assert!(min_por_orc.windows(2).all(|w| w[1] <= w[0]), "{nome} {rn}: faltas do MIN crescem com o orçamento: {min_por_orc:?}");
        }
    }

    let mut vram = String::from("item\tbytes\tgib\n");
    let mut linha = |k: &str, v: u64| {
        let _ = writeln!(vram, "{k}\t{v}\t{:.3}", v as f64 / GIB);
    };
    linha("vram_total_declarada", params.vram_total);
    linha("denso_camadas_e_outros_q8_f32", plano.denso);
    linha("lm_head_e_output_norm", plano.lm_head);
    linha("embedding_na_gpu", plano.embedding);
    linha("kv_f16_ctx4096_10_camadas", plano.kv);
    linha("estado_gdn_conv_f32_30_camadas", plano.estado_gdn);
    linha("reserva_declarada", plano.reserva);
    linha("area_de_pouso_bypass_na_vram_igual_ao_staging", plano.area_pouso);
    linha("residente_total", plano.residente_total);
    linha("sobra_para_cache_com_embedding", plano.sobra_para_cache);
    linha("sobra_para_cache_sem_embedding", plano_sem_emb.sobra_para_cache);
    linha("experts_total_quantizados", inv.bytes_experts_total());
    linha("bytes_de_um_expert_3_tensores", inv.bytes_expert(0));
    linha("camada_mtp_ignorada", inv.mtp_bytes_ignorados);

    let saida = std::env::var_os("LASTRO_G3A_SAIDA").map(PathBuf::from);
    if let Some(saida) = saida.filter(|s| s.is_dir()) {
        for (arq, txt) in [("resumo.tsv", &resumo), ("por-camada.tsv", &camadas), ("sobreposicao-decode.tsv", &sobrep), ("classes.tsv", &classes), ("bytes-por-passo.tsv", &passos), ("compulsorios.tsv", &compuls), ("vram.tsv", &vram)] {
            std::fs::write(saida.join(arq), txt).unwrap_or_else(|e| panic!("gravar {arq}: {e}"));
        }
    } else {
        eprintln!("LASTRO_G3A_SAIDA ausente ou não é pasta: TSV não gravada");
    }
}
