//! G12: integração do `ea` (v2a, BM 8 U 8) ao caminho dos EXPERTS roteados, medida no modelo completo (Groot-19B-A3B Q8_0, mesmo carregamento, mesmo orçamento
//! de 12 GiB e mesmo cache de experts do G4e/G6/G9) com as DUAS chaves dos experts (`LASTRO_GEMV_EXPERT` = `v1` e `v2a`, `gemv_despacho`) alternadas na mesma
//! execução e sobre o mesmo modelo carregado. O gemv DENSO fica na chave `v2a` (o padrão do motor) nos DOIS modos, para isolar o efeito dos experts.
//! Critério: `qual-runs/G12-INTEGRA-EXPERTS-20261116/CRITERIO.md` (congelado antes dos dados). É uma MEDIDA com regra fixa, não uma aprovação de produto.
//!
//! O carregamento, as constantes, a leitura do dump e as regras de VRAM e de logits são os de `fechamento_g4e.rs` (incluído como módulo, como em
//! `perfil_g6.rs`; nada é copiado). A chave dos experts é fixada por pedido com `gemv_despacho::define_chave_expert` e a do denso com `define_chave` (v2a);
//! `LASTRO_GEMV` e `LASTRO_GEMV_EXPERT` NÃO podem estar definidas no ambiente. Neste arquivo `Chave` é a chave DOS EXPERTS (alias de `ChaveExpert`).
//!
//! Variáveis (as do G4e, mais uma): `LASTRO_G12_SAIDA` = prefixo dos arquivos de saída (dois arquivos NOVOS: `.resumo.tsv` e `.passos.tsv`).
//! Teste de GPU (`#[ignore]`, só com `LASTRO_GPU_TESTES=1`): `gpu_g12_integra` (caso p2, 53 tokens de prompt + 16 de decode por pedido).
//! Os testes puros (sem GPU) conferem o roteiro, os limites cruzados e a regra de divergência de ids.
#![allow(dead_code)]
#[path = "fechamento_g4e.rs"]
mod g4e;

use g4e::*;
use moe_rt::cache_experts::*;
use moe_rt::gemv_despacho::{chave_expert as chave, define_chave as define_chave_densa, define_chave_expert as define_chave, Chave as ChaveDensa, ChaveExpert as Chave};
use moe_rt::gguf::{ConjuntoGguf, ParamsQwen35Moe};
use moe_rt::modelo_gpu::ModeloGpu;
use moe_rt::orcamento_g4::*;
use moe_rt::perfil_g6::{self as perfil, Modo};
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

/// Passos de decode por pedido (os mesmos da G6: 1 a 4 forçados com o argmax do dump; o resto é greedy livre).
const DECODE_G12: usize = 16;
/// Passos forçados pelo dump (ids e logits comparáveis com o dump); os demais são greedy livre.
const FORCADOS: usize = 5;

/// Um pedido do roteiro: a chave e se o pedido é DESCARTADO da estatística (JIT do kernel da chave, página fria, cache de experts vazio).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Pedido {
    chave: Chave,
    descartado: bool,
}

/// Roteiro fixo (congelado no critério): um descartado por chave (o JIT do v2a acontece no seu), depois a ordem v1, v2a, v2a, v1 (cada chave
/// uma vez antes e uma depois da outra), 2 medidas por chave. Todos sem sonda (`Modo::Desligado`): só relógio de parede ao redor de cada `decode`.
fn roteiro() -> Vec<Pedido> {
    let p = |chave, descartado| Pedido { chave, descartado };
    vec![p(Chave::V1, true), p(Chave::V2a, true), p(Chave::V1, false), p(Chave::V2a, false), p(Chave::V2a, false), p(Chave::V1, false)]
}

/// Limites do cruzamento v2a contra v1 (mesmos logits dos 5 passos forçados): TOLERÂNCIA EXPERIMENTAL escolhida antes dos dados, igual ao dobro do erro
/// do modelo contra o f64 observado na calibração (`-1 logits f64` e `-1 logit_abs f64`, medido com o kernel anterior), com o piso `ATOL`/`ATOL_LOGIT` do G4e.
/// É uma hipótese de aceitação a TESTAR na janela, NÃO uma garantia: a profundidade de soma menor do v2a limita o arredondamento local do gemv, mas não
/// prova que o erro dos logits finais (propagação por camadas, não linearidades, roteamento) fique dentro dele. NÃO altera nem amplia os limites D (contra o dump).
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

/// Resultado do cruzamento de um pedido com o pedido de referência (o primeiro v1).
#[derive(Debug, PartialEq)]
struct Cruzamento {
    l2_max: f64,
    abs_max: f64,
    /// Primeiro passo (0 a 16) em que o id difere da referência.
    div_passo: Option<usize>,
    /// Gap, no PRIMEIRO passo divergente (contexto comum até ali): logit máximo da referência v1 menos o logit que a referência dá ao id escolhido por este pedido.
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

/// O pedido da chave v2a passa no cruzamento?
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
fn roteiro_tem_um_descartado_por_chave_e_duas_medidas_por_chave_em_ordem_cruzada() {
    let r = roteiro();
    assert_eq!(r.len(), 6);
    for c in [Chave::V1, Chave::V2a] {
        assert_eq!(r.iter().filter(|p| p.chave == c && p.descartado).count(), 1);
        assert_eq!(r.iter().filter(|p| p.chave == c && !p.descartado).count(), 2);
    }
    assert!(r[0].descartado && r[0].chave == Chave::V1, "o primeiro pedido é o v1 descartado e é a referência do cruzamento");
    assert!(r[1].descartado && r[1].chave == Chave::V2a);
    let m: Vec<Chave> = r.iter().filter(|p| !p.descartado).map(|p| p.chave).collect();
    assert_eq!(m, vec![Chave::V1, Chave::V2a, Chave::V2a, Chave::V1], "ordem cruzada das medidas");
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

fn executa_g12() {
    let caso = "p2";
    let Some(s) = sessao() else { return };
    let gguf = std::env::var_os("GROOT_GGUF").map(PathBuf::from).filter(|p| p.is_file());
    let calib = std::env::var_os("LASTRO_G4E_CALIB_TSV").map(PathBuf::from);
    let prefixo = std::env::var_os("LASTRO_G12_SAIDA").map(PathBuf::from);
    let base_bytes = std::env::var("LASTRO_G4E_BASE_BYTES").ok().and_then(|v| v.trim().parse::<u64>().ok());
    let (Some(gguf), Some(calib), Some(prefixo), Some(base_bytes)) = (gguf, calib, prefixo, base_bytes) else {
        sem_prova("GROOT_GGUF, LASTRO_G4E_CALIB_TSV, LASTRO_G12_SAIDA ou LASTRO_G4E_BASE_BYTES ausente ou inválida");
    };
    if std::env::var_os("LASTRO_GEMV").is_some() || std::env::var_os("LASTRO_GEMV_EXPERT").is_some() {
        sem_prova("LASTRO_GEMV e LASTRO_GEMV_EXPERT não podem estar definidas: o harness da G12 fixa as chaves (denso v2a nos dois modos; experts por pedido)");
    }
    // o gemv denso fica no padrão do motor (v2a) em TODOS os pedidos: só os experts mudam entre os modos
    define_chave_densa(ChaveDensa::V2a);
    let com_sufixo = |suf: &str| -> PathBuf {
        let mut o = prefixo.clone().into_os_string();
        o.push(suf);
        PathBuf::from(o)
    };
    let (p_resumo, p_passos) = (com_sufixo(".resumo.tsv"), com_sufixo(".passos.tsv"));
    if [&p_resumo, &p_passos].iter().any(|p| p.exists()) {
        sem_prova("LASTRO_G12_SAIDA já tem tabela (uma execução por prefixo)");
    }
    if std::env::var_os("LASTRO_G4E_CTX").is_some() || std::env::var_os("LASTRO_G4E_KV").is_some() {
        sem_prova("LASTRO_G4E_CTX e LASTRO_G4E_KV não valem no G12 (o orçamento é o do G4e)");
    }
    let (fmt, ctx) = (FormatoKv::F32, CTX_PADRAO);
    let lim = le_limites_d(&calib).unwrap_or_else(|e| sem_prova(&format!("calibração: {e}")));
    let lc = limites_cruzados(&std::fs::read_to_string(&calib).unwrap_or_else(|e| sem_prova(&format!("calibração: {e}")))).unwrap_or_else(|e| sem_prova(&format!("calibração: {e}")));
    let dir = dir_dump(caso);
    let ids = le_ids(&dir).unwrap_or_else(|e| sem_prova(&format!("{caso}: {e}")));
    let plano = roteiro();
    if ids.prompt.len() as u64 + DECODE_G12 as u64 > ctx {
        sem_prova(&format!("{caso}: prompt de {} tokens mais {DECODE_G12} de decode passam do contexto {ctx}", ids.prompt.len()));
    }
    let dump_logits: Vec<Vec<f32>> = (0..FORCADOS).map(|st| le_logits_dump(&dir, st).unwrap_or_else(|e| sem_prova(&format!("{caso}: {e}")))).collect();
    for st in 0..FORCADOS {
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
    println!("CACHE: orcamento {} bytes, alocado {cache_alocado} bytes", o.sobra_cache);
    let mut pico = u2;

    let mut t_resumo = cria_tabela(&p_resumo, "pedido\tchave\tdescartado\tcampo\tvalor\n");
    let mut t_passos = cria_tabela(&p_passos, "pedido\tchave\tdescartado\tpasso\tms\tid\tmargem\n");
    let n = ids.prompt.len();
    let mut falhas: Vec<String> = Vec::new();
    // referência do cruzamento: o PRIMEIRO pedido (v1 descartado)
    let mut referencia: Option<(Vec<Vec<f32>>, Vec<u32>)> = None;
    let mut hash_v1_ref: Option<u64> = None;
    let mut v1_hashes_iguais = true;
    let mut v1_ids_iguais = true;

    for (k, ped) in plano.iter().enumerate() {
        let pedido = k + 1;
        let nome = ped.chave.nome();
        define_chave(ped.chave);
        if chave().ok() != Some(ped.chave) {
            falhas.push(format!("pedido {pedido}: a chave dos experts efetiva não é {nome}"));
        }
        if moe_rt::gemv_despacho::chave().ok() != Some(ChaveDensa::V2a) {
            falhas.push(format!("pedido {pedido}: a chave do gemv denso efetiva não é v2a"));
        }
        if k > 0 {
            modelo.reset(&s).unwrap_or_else(|e| reprova(&format!("erro de GPU: reset antes do pedido {pedido}: {e}")));
        }
        perfil::define_modo(Modo::Desligado);
        let t_ped = Instant::now();
        let t = Instant::now();
        let r1 = modelo.prefill(&s, &mut cache, &ids.prompt[..1]).unwrap_or_else(|e| reprova(&format!("erro de GPU: prefill: {e}")));
        let mut seg_pre = t.elapsed().as_secs_f64();
        let mut ultimo = r1;
        if n > 1 {
            let t = Instant::now();
            ultimo = modelo.prefill(&s, &mut cache, &ids.prompt[1..]).unwrap_or_else(|e| reprova(&format!("erro de GPU: prefill: {e}")));
            seg_pre += t.elapsed().as_secs_f64();
        }
        pico = pico.max(usado());
        let logits0 = ultimo.pop().and_then(|t| t.logits).unwrap_or_else(|| reprova("prefill sem logits no último token"));
        let h0 = hash_f32(&logits0);
        let (a0, m0) = argmax_de(&logits0);
        let mut logits_passos: Vec<Vec<f32>> = vec![logits0.clone()];
        let mut logits_todos: Vec<Vec<f32>> = vec![logits0];
        let mut argmax_gpu: Vec<u32> = vec![a0];
        let mut margens: Vec<f32> = vec![m0];
        let mut tempos_ms: Vec<f64> = Vec::new();
        let mut proximo = ids.argmax[0];
        for passo in 1..=DECODE_G12 {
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

        // correção contra o dump (limite D do G4d2, SEM ampliação), em TODO pedido de TODA chave
        let mut falhas_ped: Vec<String> = Vec::new();
        let mut l2_dump_max = 0f64;
        for st in 0..FORCADOS {
            let l2 = l2_rel(&logits_passos[st], &dump_logits[st]);
            let ab = abs_max(&logits_passos[st], &dump_logits[st]);
            let (a, _) = argmax_de(&logits_passos[st]);
            let ok_arg = argmax_ok(a, ids.argmax[st], ids.margem[st], 0.0);
            l2_dump_max = l2_dump_max.max(l2);
            if !(l2 <= lim.logits) || !(ab <= lim.logit_abs) || !ok_arg {
                falhas_ped.push(format!("pedido {pedido} ({nome}) passo {st}: contra o dump L2 {l2:.3e}, abs {ab:.3e}, argmax_ok {ok_arg}"));
            }
        }
        // cruzamento com a referência (o primeiro pedido, v1)
        let cr = match &referencia {
            None => Cruzamento { l2_max: 0.0, abs_max: 0.0, div_passo: None, div_gap: None, div_aceita: true },
            Some((rl, ri)) => cruza(rl, ri, &logits_passos, &argmax_gpu, &lc),
        };
        if ped.chave == Chave::V2a && !cruzamento_ok(&cr, &lc) {
            falhas_ped.push(format!(
                "pedido {pedido} (v2a): contra o v1 L2 {:.3e} (limite {:.3e}), abs {:.3e} (limite {:.3e}), divergência de id no passo {:?} (gap {:?}) aceita={}",
                cr.l2_max, lc.l2, cr.abs_max, lc.abs, cr.div_passo, cr.div_gap, cr.div_aceita
            ));
        }
        if ped.chave == Chave::V1 && referencia.is_some() {
            if Some(h0) != hash_v1_ref {
                v1_hashes_iguais = false;
            }
            if cr.div_passo.is_some() {
                v1_ids_iguais = false;
            }
        }
        if referencia.is_none() {
            hash_v1_ref = Some(h0);
            referencia = Some((logits_todos.clone(), argmax_gpu.clone()));
        }
        falhas.extend(falhas_ped.iter().cloned());

        for (i, ms) in tempos_ms.iter().enumerate() {
            anexa(&mut t_passos, &format!("{pedido}\t{nome}\t{}\t{}\t{ms:.4}\t{}\t{:e}\n", ped.descartado as u8, i + 1, argmax_gpu[i + 1], margens[i + 1] as f64));
        }
        anexa(&mut t_passos, &format!("{pedido}\t{nome}\t{}\t0\tn/d\t{}\t{:e}\n", ped.descartado as u8, argmax_gpu[0], margens[0] as f64));
        let tok_s = |tokens: usize, seg: f64| taxa(tokens, seg).map_or("n/d".to_string(), |v| format!("{v:.4}"));
        let linhas: Vec<(&str, String)> = vec![
            ("prefill_tokens", n.to_string()),
            ("prefill_s", format!("{seg_pre:.6}")),
            ("decode_passos", DECODE_G12.to_string()),
            ("decode_s", format!("{seg_dec:.6}")),
            ("decode_tok_s", tok_s(DECODE_G12, seg_dec)),
            ("decode_mediana_ms", format!("{med:.4}")),
            ("fora_do_motor_s", format!("{seg_fora:.6}")),
            ("logits_prefill_hash", format!("{h0:016x}")),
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
            anexa(&mut t_resumo, &format!("{pedido}\t{nome}\t{}\t{kk}\t{v}\n", ped.descartado as u8));
        }
        println!("PEDIDO {pedido} ({nome}{}): prefill {n} tokens em {seg_pre:.2} s; decode {DECODE_G12} passos em {seg_dec:.3} s = {} tok/s (mediana {med:.2} ms); cruzado L2 {:.2e} abs {:.2e} div {:?}", if ped.descartado { ", descartado" } else { "" }, tok_s(DECODE_G12, seg_dec), cr.l2_max, cr.abs_max, cr.div_passo);
    }

    // VRAM (a mesma conta do G4e): o teto de 12 GiB nominais tem de ter sido respeitado em todos os pedidos e chaves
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
        ("v1_hashes_iguais", v1_hashes_iguais.to_string()),
        ("v1_ids_iguais", v1_ids_iguais.to_string()),
        ("pedidos", plano.len().to_string()),
    ] {
        anexa(&mut t_resumo, &format!("0\tgeral\t0\t{kk}\t{v}\n"));
    }
    let dg = cache.diagnostico();
    println!("CACHE-DIAGNOSTICO: {dg:?}");
    if dg.lotes_abertos != 0 || dg.pinos != 0 || dg.pouso_ocupados != 0 {
        falhas.push(format!("o cache terminou com lote, pino ou pouso preso: lotes {}, pinos {}, pouso ocupado {}", dg.lotes_abertos, dg.pinos, dg.pouso_ocupados));
    }
    println!("V1-HASHES-IGUAIS: {v1_hashes_iguais} (relato: bit a bit entre os pedidos v1)");
    println!("V1-IDS-IGUAIS: {v1_ids_iguais} (relato)");
    if falhas.is_empty() {
        println!("VEREDITO: PASSA ({caso}: medido com v1 e v2a na mesma execução; VRAM dentro do orçamento, logits dentro do limite D e dos limites cruzados, ids conforme a regra; ganho de velocidade decidido pelo analisador)");
    } else {
        for f in &falhas {
            println!("REPROVA-MOTIVO: {f}");
        }
        reprova(&format!("{} motivo(s) acima", falhas.len()));
    }
}

#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1 (janela controlada da G12, v1 e v2a no modelo completo)"]
fn gpu_g12_integra() {
    executa_g12();
}
