//! G4e: FECHAMENTO da fase A na GPU (o modelo completo do Qwen3.5 de `moe_rt::modelo_gpu`, sem código novo de motor nem de kernel).
//! Critério: `qual-runs/G4E-FECHAMENTO-GPU-20261115/CRITERIO.md`.
//!
//! O que este arquivo contém:
//! 1. Regras puras (CPU, rodam sempre): avaliação da VRAM medida contra o orçamento declarado, taxa de tokens por segundo, regra do argmax do p3, leitura do
//!    formato de KV pedido e a conta de tempo do p3. Nenhuma depende de GPU, de modelo nem de dump.
//! 2. `gpu_g4e_fechamento` (GPU, `#[ignore]`, só com `LASTRO_GPU_TESTES=1`): o perfil `base` do critério. Sobe o Groot com KV de `LASTRO_G4E_CTX` posições
//!    (padrão 32.768, F32) e o cache de experts com TODA a sobra do orçamento, roda o p2 (prefill de 53 tokens e decode) e mede a VRAM por `cuMemGetInfo`
//!    nos pontos P0 a P3 e o tempo de prefill e de decode. Confere o argmax e os logits contra o dump (o mesmo limite D do G4d2).
//! 3. `gpu_g4e_p3` (GPU, `#[ignore]`): o perfil `p3` (2.217 tokens token a token, teto maior). Mesma montagem, contra o dump do p3 (só `result_output`).
//!
//! Nenhum caminho de máquina, UUID ou nome de arquivo de modelo mora aqui: tudo vem de variáveis de ambiente.
use moe_rt::atn_gpu::{DimsAtn, PesosAtn};
use moe_rt::cache_experts::*;
use moe_rt::camada_gpu::{PesosCamada, PesosMixer};
use moe_rt::gdn_gpu::{DimsGdn, PesosGdn};
use moe_rt::gguf::{ConjuntoGguf, ParamsQwen35Moe};
use moe_rt::modelo_gpu::{top1_top2, DimsModelo, ModeloGpu, PesosModelo};
use moe_rt::moe_gpu::{DimsMoe, PesosMoe};
use moe_rt::orcamento_g4::*;
use moe_rt::quant::{bytes_linha_q8_0, f32_de_bytes};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

pub(crate) const D: usize = 2048;
pub(crate) const NV: usize = 32;
pub(crate) const NK: usize = 16;
pub(crate) const HEAD: usize = 128;
pub(crate) const DI: usize = NV * HEAD;
pub(crate) const C: usize = DI + 2 * NK * HEAD;
pub(crate) const DCONV: usize = 4;
pub(crate) const NH: usize = 16;
pub(crate) const NKV: usize = 2;
pub(crate) const HD: usize = 256;
pub(crate) const QD: usize = NH * HD;
pub(crate) const KVD: usize = NKV * HD;
pub(crate) const NROT: usize = 64;
pub(crate) const SECOES: [usize; 4] = [11, 11, 10, 0];
pub(crate) const NE: usize = 128;
pub(crate) const NU: usize = 8;
pub(crate) const NFF: usize = 512;
pub(crate) const NSH: usize = 512;
pub(crate) const NCAM: usize = 40;
pub(crate) const VOCAB: usize = 248_320;
pub(crate) const INTERVALO_ATENCAO: usize = 4;

// -------------------------------------------------------------------------------------------------------------------------------
// Constantes do critério (escolhidas ANTES de qualquer dado; nenhuma deriva de resultado de GPU)

/// Capacidade nominal da placa de medida (RTX 3080 Ti, 12 GiB). O orçamento usa o MENOR entre isto e o total que a CUDA reporta.
pub(crate) const VRAM_NOMINAL: u64 = 12 * GIB;
/// Folga declarada do DESENHO (contexto CUDA, cuBLAS, fragmentação): é o que a janela testa, não uma medida.
pub(crate) const FOLGA: u64 = GIB;
/// Pouso do bypass declarado do DESENHO.
pub(crate) const POUSO: u64 = 256 * MIB;
/// Passo de prefill do DESENHO que define o workspace declarado (o motor atual roda token a token, então o real é bem menor; o declarado é limite superior).
pub(crate) const PASSO_PREFILL: u64 = 512;
/// Contexto máximo alvo da fase A (decisão por delegação de 14/11): 32.768 tokens.
pub(crate) const CTX_PADRAO: u64 = 32_768;
/// Cache de staging do dispositivo (host fixado, fora da VRAM); o mesmo do G4d2.
pub(crate) const STAGING: usize = 16 << 20;
/// Passos de decode do perfil `base` (o 1 a 4 são os forçados do dump; o resto é greedy livre).
pub(crate) const DECODE_BASE: usize = 16;
/// Piso do limite D em L2 relativo e em erro absoluto de logit; K_D: os mesmos do G4d2.
pub(crate) const ATOL: f64 = 1e-6;
pub(crate) const ATOL_LOGIT: f64 = 1e-5;
pub(crate) const K_D: f64 = 2.0;
/// Milissegundos por token-camada medidos na G4d1 (17 s para 4.280 token-camadas), só para a CONTA de tempo do p3 (não é limite de nada).
pub(crate) const MS_TOKEN_CAMADA_G4D1: f64 = 17_000.0 / 4_280.0;

// -------------------------------------------------------------------------------------------------------------------------------
// Regras puras

/// Pontos de VRAM usada (bytes de `total - livre` do `cuMemGetInfo`, que inclui outros processos) e o que o orçamento declara.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MedidaVram {
    /// Usada por OUTROS (desktop, compositor) antes de qualquer contexto nosso, por `nvidia-smi` no roteiro (arredondada para cima em MiB).
    pub(crate) base_outros: u64,
    /// P0: depois de criar o dispositivo e a stream (contexto CUDA já existe).
    pub(crate) u0: u64,
    /// P1: depois de `ModeloGpu::novo` (pesos, KV, estado da GDN, rascunho).
    pub(crate) u1: u64,
    /// P2: depois de criar o cache de experts.
    pub(crate) u2: u64,
    /// Maior valor amostrado depois do primeiro token (P3 em diante; amostra por token do decode e depois do prefill).
    pub(crate) pico: u64,
}

/// Conta declarada que a medida confronta (tudo em bytes, vinda de `orcamento_g4` e de `ModeloGpu`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct ContaDeclarada {
    pub(crate) pesos: u64,
    pub(crate) kv: u64,
    pub(crate) estado_gdn: u64,
    pub(crate) workspace: u64,
    pub(crate) folga: u64,
    pub(crate) pouso: u64,
    /// Orçamento dado ao cache (`sobra_cache` do orçamento).
    pub(crate) cache: u64,
    /// `vram_total` do orçamento (o que o processo pode ocupar).
    pub(crate) vram_total: u64,
}

/// Veredito de VRAM: lista de violações (vazia = passa) e os números do relato.
#[derive(Debug, PartialEq)]
pub(crate) struct ResultadoVram {
    pub(crate) violacoes: Vec<String>,
    /// Bytes do processo no pico: `pico - base_outros`.
    pub(crate) pico_processo: u64,
    /// O que passou do contado (pesos + KV + estado + cache orçado + pouso): contexto CUDA, módulos, rascunho, fragmentação.
    pub(crate) sobrecusto_real: u64,
    /// Parte de `u1 - u0` que não é pesos, KV nem estado (rascunho + alinhamento).
    pub(crate) aux_do_modelo: u64,
}

/// Limites (todos declarados no CRITERIO.md):
/// V1: o modelo ocupou NA VRAM pelo menos pesos + KV + estado da GDN (senão a conta declara o que não está lá);
/// (V2 virou RELATO: `aux_do_modelo` não reprova; o alocador e o JIT caem na folga do DESENHO e V4 já a confere);
/// V3: o cache ocupou pelo menos o seu orçamento alocado (`pools + pouso`), conferido por quem chama com `cache.bytes_vram()`;
/// V4: o sobrecusto real do processo (pico menos tudo que foi contado) cabe em folga + workspace declarados;
/// V5: o processo no pico não passa do `vram_total` do orçamento;
/// V6: o cache não alocou mais que o seu orçamento somado ao pouso.
/// Aritmética saturada: nunca pânico.
pub(crate) fn avalia_vram(m: &MedidaVram, c: &ContaDeclarada, cache_alocado: u64) -> ResultadoVram {
    let contado_modelo = c.pesos.saturating_add(c.kv).saturating_add(c.estado_gdn);
    let modelo_real = m.u1.saturating_sub(m.u0);
    let cache_real = m.u2.saturating_sub(m.u1);
    let pico_processo = m.pico.saturating_sub(m.base_outros);
    let contado_total = contado_modelo.saturating_add(cache_alocado);
    let sobrecusto_real = pico_processo.saturating_sub(contado_total);
    let aux_do_modelo = modelo_real.saturating_sub(contado_modelo);
    let mut v = Vec::new();
    if m.u0 > m.u1 || m.u1 > m.u2 || m.u2 > m.pico {
        v.push(format!("pontos fora de ordem (u0 {}, u1 {}, u2 {}, pico {}): a medida não é confiável", m.u0, m.u1, m.u2, m.pico));
    }
    if modelo_real < contado_modelo {
        v.push(format!("V1: o modelo ocupou {modelo_real} bytes, menos que pesos + KV + estado ({contado_modelo})"));
    }
    if cache_real < cache_alocado {
        v.push(format!("V3: o cache ocupou {cache_real} bytes, menos que os {cache_alocado} que alocou"));
    }
    let teto_sobrecusto = c.folga.saturating_add(c.workspace);
    if sobrecusto_real > teto_sobrecusto {
        v.push(format!("V4: sobrecusto real {sobrecusto_real} bytes passa de folga + workspace declarados ({teto_sobrecusto})"));
    }
    if cache_alocado > c.cache.saturating_add(c.pouso) {
        v.push(format!("V6: o cache alocou {cache_alocado} bytes, mais que o orçamento {} somado ao pouso {}", c.cache, c.pouso));
    }
    if pico_processo > c.vram_total {
        v.push(format!("V5: o processo chegou a {pico_processo} bytes; o orçamento tem {}", c.vram_total));
    }
    ResultadoVram { violacoes: v, pico_processo, sobrecusto_real, aux_do_modelo }
}

/// Tokens por segundo; `None` se o tempo não é finito e positivo ou não há tokens (a medida vira SEM PROVA, nunca um número inventado).
pub(crate) fn taxa(tokens: usize, segundos: f64) -> Option<f64> {
    (tokens > 0 && segundos.is_finite() && segundos > 0.0).then(|| tokens as f64 / segundos)
}

/// Mediana de uma lista (média dos dois do meio se par); `None` se vazia ou com valor não finito.
pub(crate) fn mediana(v: &[f64]) -> Option<f64> {
    if v.is_empty() || v.iter().any(|x| !x.is_finite()) {
        return None;
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let n = s.len();
    Some(if n % 2 == 1 { s[n / 2] } else { (s[n / 2 - 1] + s[n / 2]) / 2.0 })
}

/// Formato de KV pedido. Só F32 existe na GPU; F16 é recusado com a mensagem do motivo (decisão do Breno e kernel próprio), nunca aceito em silêncio.
pub(crate) fn formato_kv(pedido: Option<&str>) -> Result<FormatoKv, String> {
    match pedido.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        None | Some("") | Some("f32") => Ok(FormatoKv::F32),
        Some("f16") => Err("KV em F16 não existe na GPU (atn_gpu recusa): é unidade própria, depois da decisão do Breno".into()),
        Some(o) => Err(format!("LASTRO_G4E_KV '{o}' inválido (f32)")),
    }
}

/// Contexto pedido: inteiro positivo, múltiplo de 64 (o `max_len` do KV), até o que o orçamento comporta é conferido depois.
pub(crate) fn contexto(pedido: Option<&str>) -> Result<u64, String> {
    let v = match pedido {
        None => CTX_PADRAO,
        Some(s) => s.trim().parse::<u64>().map_err(|e| format!("LASTRO_G4E_CTX '{s}': {e}"))?,
    };
    if v == 0 || v % 64 != 0 || v > u32::MAX as u64 {
        return Err(format!("LASTRO_G4E_CTX {v}: precisa ser múltiplo de 64, positivo e até u32::MAX"));
    }
    Ok(v)
}

/// Segundos estimados de um prefill token a token: `tokens * camadas * ms_por_token_camada / 1000`.
pub(crate) fn segundos_token_a_token(tokens: u64, camadas: u64, ms_token_camada: f64) -> f64 {
    tokens as f64 * camadas as f64 * ms_token_camada / 1000.0
}

/// Regra do argmax contra o dump: igual, ou a margem do dump cabe em `2 * lim_abs` (cada logit pode andar o limite).
pub(crate) fn argmax_ok(gpu: u32, dump: u32, margem_dump: f32, lim_abs: f64) -> bool {
    gpu == dump || (margem_dump as f64) <= 2.0 * lim_abs
}

/// L2 relativo `||a - r|| / ||r||` em f64; `INFINITY` se algo não é finito.
pub(crate) fn l2_rel(a: &[f32], r: &[f32]) -> f64 {
    assert_eq!(a.len(), r.len(), "tamanhos diferentes");
    let (mut num, mut den) = (0f64, 0f64);
    for (&x, &y) in a.iter().zip(r) {
        let d = x as f64 - y as f64;
        num += d * d;
        den += (y as f64) * (y as f64);
    }
    if !num.is_finite() || !den.is_finite() {
        return f64::INFINITY;
    }
    if den > 0.0 {
        (num / den).sqrt()
    } else {
        num.sqrt()
    }
}

pub(crate) fn abs_max(a: &[f32], r: &[f32]) -> f64 {
    let m = a.iter().zip(r).map(|(&x, &y)| (x as f64 - y as f64).abs()).fold(0.0, f64::max);
    if a.iter().chain(r).all(|v| v.is_finite()) {
        m
    } else {
        f64::INFINITY
    }
}

/// Limites D do G4d2 lidos da calibração congelada: L2 dos logits e erro absoluto de logit.
pub(crate) struct LimitesD {
    pub(crate) logits: f64,
    pub(crate) logit_abs: f64,
}

pub(crate) fn le_limites_d(caminho: &Path) -> Result<LimitesD, String> {
    let txt = std::fs::read_to_string(caminho).map_err(|e| format!("{}: {e}", caminho.display()))?;
    let mut m: BTreeMap<(String, String), f64> = BTreeMap::new();
    for l in txt.lines().skip(1).filter(|l| !l.trim().is_empty()) {
        let f: Vec<&str> = l.split('\t').collect();
        if f.len() != 4 {
            return Err(format!("linha mal formada: {l}"));
        }
        if f[0] == "-1" {
            m.insert((f[1].to_string(), f[2].to_string()), f[3].parse::<f64>().map_err(|e| format!("{l}: {e}"))?);
        }
    }
    let pega = |op: &str| -> Result<f64, String> {
        let v = *m.get(&(op.to_string(), "dump".to_string())).ok_or_else(|| format!("calibração sem (-1, {op}, dump)"))?;
        if v.is_finite() && v >= 0.0 {
            Ok(v)
        } else {
            Err(format!("calibração com valor inválido em {op}"))
        }
    };
    Ok(LimitesD { logits: ATOL.max(K_D * pega("logits")?), logit_abs: ATOL_LOGIT.max(K_D * pega("logit_abs")?) })
}

// -------------------------------------------------------------------------------------------------------------------------------
// Testes das regras (CPU, sempre)

pub(crate) fn conta_exemplo() -> ContaDeclarada {
    ContaDeclarada { pesos: 2_636_237_312, kv: 1_342_177_280, estado_gdn: 65_863_680, workspace: 104_146_944, folga: GIB, pouso: POUSO, cache: 6_000_000_000, vram_total: 12 * GIB }
}

pub(crate) fn medida_exemplo(c: &ContaDeclarada, cache_alocado: u64) -> MedidaVram {
    let contado_modelo = c.pesos + c.kv + c.estado_gdn;
    let u0 = 400 * MIB;
    let u1 = u0 + contado_modelo + 30 * MIB;
    let u2 = u1 + cache_alocado;
    MedidaVram { base_outros: 100 * MIB, u0, u1, u2, pico: u2 + 5 * MIB }
}

#[test]
pub(crate) fn vram_dentro_dos_limites_passa_e_relata() {
    let c = conta_exemplo();
    let cache = 5_000_000_000;
    let m = medida_exemplo(&c, cache);
    let r = avalia_vram(&m, &c, cache);
    assert!(r.violacoes.is_empty(), "{:?}", r.violacoes);
    assert_eq!(r.aux_do_modelo, 30 * MIB);
    assert_eq!(r.pico_processo, m.pico - 100 * MIB);
    // 300 MiB de contexto sobre a base de 100 MiB, mais 30 MiB de rascunho, mais 5 MiB de pico
    assert_eq!(r.sobrecusto_real, (400 - 100 + 30 + 5) * MIB);
}

#[test]
pub(crate) fn cada_limite_de_vram_reprova_no_proprio_ponto() {
    let c = conta_exemplo();
    let cache = 5_000_000_000;
    let ok = medida_exemplo(&c, cache);
    // V1: o modelo ocupou menos do que a conta diz
    let m = MedidaVram { u1: ok.u1 - 100 * MIB, ..ok };
    assert!(avalia_vram(&m, &c, cache).violacoes.iter().any(|v| v.starts_with("V1")));
    // V2 é relato: aux acima do workspace com V4 dentro NÃO reprova e aparece em aux_do_modelo
    let extra = c.workspace + 1;
    let m = MedidaVram { u1: ok.u1 + extra, u2: ok.u2 + extra, pico: ok.pico + extra, ..ok };
    let r = avalia_vram(&m, &c, cache);
    assert!(r.violacoes.is_empty(), "{:?}", r.violacoes);
    assert_eq!(r.aux_do_modelo, 30 * MIB + extra);
    // V3: o cache ocupou menos do que alocou
    let m = MedidaVram { u2: ok.u1 + cache - 1, pico: ok.u1 + cache - 1, ..ok };
    assert!(avalia_vram(&m, &c, cache).violacoes.iter().any(|v| v.starts_with("V3")));
    // V4: sobrecusto exatamente no teto passa; um byte acima reprova
    let teto = c.folga + c.workspace;
    let base_sobre = avalia_vram(&ok, &c, cache).sobrecusto_real;
    let m = MedidaVram { pico: ok.pico + (teto - base_sobre), ..ok };
    let r = avalia_vram(&m, &c, cache);
    assert_eq!(r.sobrecusto_real, teto);
    assert!(!r.violacoes.iter().any(|v| v.starts_with("V4")), "{:?}", r.violacoes);
    let m = MedidaVram { pico: ok.pico + (teto - base_sobre) + 1, ..ok };
    assert!(avalia_vram(&m, &c, cache).violacoes.iter().any(|v| v.starts_with("V4")));
    // V6: o cache alocou mais do que o orçado
    let r = avalia_vram(&ok, &c, c.cache + c.pouso + 1);
    assert!(r.violacoes.iter().any(|v| v.starts_with("V6")), "{:?}", r.violacoes);
    // V5: o processo passa do total do orçamento
    let pequeno = ContaDeclarada { vram_total: 4 * GIB, ..c };
    assert!(avalia_vram(&ok, &pequeno, cache).violacoes.iter().any(|v| v.starts_with("V5")));
}

#[test]
pub(crate) fn vram_com_pontos_fora_de_ordem_ou_extremos_nunca_entra_em_panico() {
    let c = conta_exemplo();
    let ok = medida_exemplo(&c, 1);
    let m = MedidaVram { u1: ok.u0 - 1, ..ok };
    assert!(avalia_vram(&m, &c, 1).violacoes.iter().any(|v| v.contains("fora de ordem")));
    let m = MedidaVram { base_outros: u64::MAX, u0: 0, u1: u64::MAX, u2: u64::MAX, pico: u64::MAX };
    let cm = ContaDeclarada { pesos: u64::MAX, kv: u64::MAX, estado_gdn: u64::MAX, workspace: u64::MAX, folga: u64::MAX, pouso: u64::MAX, cache: u64::MAX, vram_total: u64::MAX };
    let _ = avalia_vram(&m, &cm, u64::MAX);
}

#[test]
pub(crate) fn taxa_e_mediana_recusam_o_que_nao_e_medida() {
    assert_eq!(taxa(53, 10.0), Some(5.3));
    assert_eq!(taxa(0, 1.0), None);
    assert_eq!(taxa(5, 0.0), None);
    assert_eq!(taxa(5, -1.0), None);
    assert_eq!(taxa(5, f64::NAN), None);
    assert_eq!(taxa(5, f64::INFINITY), None);
    assert_eq!(mediana(&[3.0, 1.0, 2.0]), Some(2.0));
    assert_eq!(mediana(&[4.0, 1.0, 2.0, 3.0]), Some(2.5));
    assert_eq!(mediana(&[]), None);
    assert_eq!(mediana(&[1.0, f64::NAN]), None);
}

#[test]
pub(crate) fn kv_f16_e_contexto_invalido_sao_recusados() {
    assert_eq!(formato_kv(None), Ok(FormatoKv::F32));
    assert_eq!(formato_kv(Some("F32")), Ok(FormatoKv::F32));
    assert!(formato_kv(Some("f16")).unwrap_err().contains("F16"));
    assert!(formato_kv(Some("bf16")).is_err());
    assert_eq!(contexto(None), Ok(32_768));
    assert_eq!(contexto(Some("4096")), Ok(4096));
    for ruim in ["0", "100", "-1", "abc", "", "4294967360"] {
        assert!(contexto(Some(ruim)).is_err(), "{ruim}");
    }
}

#[test]
pub(crate) fn conta_de_tempo_do_p3_passa_do_teto_de_300_s_e_cabe_em_600() {
    let s = segundos_token_a_token(2217, 40, MS_TOKEN_CAMADA_G4D1);
    assert!((350.0..360.0).contains(&s), "{s}");
    assert!(s > 300.0, "token a token não cabe na janela base");
    // carga de pesos (60 a 150 s estimados na G4d2), os 4 decodes e a margem: o teto de 600 s cobre com folga declarada de ~1,3x no pior caso
    assert!(s + 150.0 + 5.0 <= 600.0 / 1.1);
}

#[test]
pub(crate) fn regra_do_argmax_aceita_empate_dentro_da_margem() {
    assert!(argmax_ok(7, 7, 100.0, 0.0));
    assert!(!argmax_ok(7, 8, 3.0, 1.0));
    assert!(argmax_ok(7, 8, 2.0, 1.0));
    assert!(!argmax_ok(7, 8, 2.0001, 1.0));
}

#[test]
pub(crate) fn limites_d_vem_da_calibracao_e_recusam_arquivo_ruim() {
    let dir = std::env::temp_dir().join(format!("g4e-calib-teste-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let boa = dir.join("boa.tsv");
    std::fs::write(&boa, "camada\top\treferencia\tl2_rel_max\n-1\tlogits\tdump\t0.05\n-1\tlogit_abs\tdump\t1.0\n3\tlogits\tdump\t9.0\n").unwrap();
    let l = le_limites_d(&boa).unwrap();
    assert!((l.logits - 0.1).abs() < 1e-12 && (l.logit_abs - 2.0).abs() < 1e-12);
    let zero = dir.join("zero.tsv");
    std::fs::write(&zero, "camada\top\treferencia\tl2_rel_max\n-1\tlogits\tdump\t0\n-1\tlogit_abs\tdump\t0\n").unwrap();
    let l = le_limites_d(&zero).unwrap();
    assert_eq!((l.logits, l.logit_abs), (ATOL, ATOL_LOGIT));
    let sem = dir.join("sem.tsv");
    std::fs::write(&sem, "camada\top\treferencia\tl2_rel_max\n-1\tlogits\tdump\t0.05\n").unwrap();
    assert!(le_limites_d(&sem).is_err());
    let nan = dir.join("nan.tsv");
    std::fs::write(&nan, "camada\top\treferencia\tl2_rel_max\n-1\tlogits\tdump\tNaN\n-1\tlogit_abs\tdump\t1\n").unwrap();
    assert!(le_limites_d(&nan).is_err());
    let mal = dir.join("mal.tsv");
    std::fs::write(&mal, "camada\top\treferencia\tl2_rel_max\n-1\tlogits\n").unwrap();
    assert!(le_limites_d(&mal).is_err());
    assert!(le_limites_d(&dir.join("nao-existe.tsv")).is_err());
    // limpeza: arquivos conhecidos pelo nome literal, dentro da pasta temporária criada acima
    for n in ["boa.tsv", "zero.tsv", "sem.tsv", "nan.tsv", "mal.tsv"] {
        let _ = std::fs::remove_file(dir.join(n));
    }
    let _ = std::fs::remove_dir(&dir);
}

#[test]
pub(crate) fn orcamento_soma_ao_total_quando_o_cache_recebe_a_sobra() {
    // inventário sintético com os tamanhos do DESENHO: residente + sobra = vram_total, e o KV F32 de 32.768 tokens é 1,25 GiB
    let inv = InventarioBytes { denso: 1_000_000_000, experts: 17_112_760_320, output: 540_000_000, output_norm: 352_512, embedding: 540_344_320, outros: 555_540_480, mtp_ignorado: 0 };
    let estado = PlanoEstado { camadas: (0..40).map(|il| if il % 4 == 3 { EstadoCamada::Atencao { kv_heads: 2, dim_k: 256, dim_v: 256 } } else { EstadoCamada::Gdn { conv_elems: 3 * 8192, ssm_elems: 32 * 128 * 128 } }).collect() };
    let p = ParamsOrcamento { vram_total: VRAM_NOMINAL, contexto_tokens: CTX_PADRAO, formato_kv: FormatoKv::F32, embedding_na_gpu: true, folga: FOLGA, pouso: POUSO, tokens_por_passo: PASSO_PREFILL };
    let o = orcamento(&inv, &estado, Some(104_146_944), &p);
    assert!(!o.estoura && !o.invalido);
    assert_eq!(o.kv, 10 * 32_768 * 1024 * 4);
    assert_eq!(o.kv, 1_342_177_280);
    assert_eq!(o.residente_total + o.sobra_cache, VRAM_NOMINAL);
}

// -------------------------------------------------------------------------------------------------------------------------------
// Leitura de pesos (mesma montagem do G4d2; copiada porque cada arquivo de teste é um crate)

pub(crate) fn f32_tensor(c: &ConjuntoGguf, nome: &str, dims: &[u64]) -> Vec<f32> {
    let t = c.tensor(nome).unwrap_or_else(|| panic!("tensor ausente: {nome}"));
    assert_eq!(t.dims, dims, "{nome}: dims");
    f32_de_bytes(t.tipo, &c.ler_tensor_bytes(nome).unwrap_or_else(|e| panic!("{nome}: {e}"))).unwrap_or_else(|e| panic!("{nome}: {e}"))
}

pub(crate) fn q8_bytes(c: &ConjuntoGguf, nome: &str, dims: &[usize]) -> Vec<u8> {
    let t = c.tensor(nome).unwrap_or_else(|| panic!("tensor ausente: {nome}"));
    let esp: Vec<u64> = dims.iter().map(|&v| v as u64).collect();
    assert_eq!((t.tipo.0, t.dims.clone()), (8, esp), "{nome}: esperado Q8_0 {dims:?}");
    let b = c.ler_tensor_bytes(nome).unwrap_or_else(|e| panic!("{nome}: {e}"));
    let linhas: usize = dims[1..].iter().product();
    assert_eq!(b.len(), bytes_linha_q8_0(dims[0]).unwrap() * linhas, "{nome}: bytes");
    b
}

pub(crate) enum MixerHost {
    Gdn { qkv: Vec<u8>, gate: Vec<u8>, ssm_out: Vec<u8>, alpha: Vec<f32>, beta: Vec<f32>, conv1d: Vec<f32>, dt_bias: Vec<f32>, ssm_a: Vec<f32>, norm: Vec<f32> },
    Atn { q: Vec<u8>, k: Vec<u8>, v: Vec<u8>, o: Vec<u8>, q_norm: Vec<f32>, k_norm: Vec<f32> },
}

pub(crate) struct PesosHost {
    attn_norm: Vec<f32>,
    post_norm: Vec<f32>,
    mixer: MixerHost,
    router: Vec<f32>,
    porta: Vec<f32>,
    gate_sh: Vec<u8>,
    up_sh: Vec<u8>,
    down_sh: Vec<u8>,
}

pub(crate) fn eh_gdn(il: usize) -> bool {
    (il + 1) % INTERVALO_ATENCAO != 0
}

impl PesosHost {
    fn carrega(c: &ConjuntoGguf, il: usize, gdn: bool) -> Self {
        let n = |s: &str| format!("blk.{il}.{s}");
        let mixer = if gdn {
            MixerHost::Gdn {
                qkv: q8_bytes(c, &n("attn_qkv.weight"), &[D, C]),
                gate: q8_bytes(c, &n("attn_gate.weight"), &[D, DI]),
                ssm_out: q8_bytes(c, &n("ssm_out.weight"), &[DI, D]),
                alpha: f32_tensor(c, &n("ssm_alpha.weight"), &[D as u64, NV as u64]),
                beta: f32_tensor(c, &n("ssm_beta.weight"), &[D as u64, NV as u64]),
                conv1d: f32_tensor(c, &n("ssm_conv1d.weight"), &[DCONV as u64, C as u64]),
                dt_bias: f32_tensor(c, &n("ssm_dt.bias"), &[NV as u64]),
                ssm_a: f32_tensor(c, &n("ssm_a"), &[NV as u64]),
                norm: f32_tensor(c, &n("ssm_norm.weight"), &[HEAD as u64]),
            }
        } else {
            MixerHost::Atn {
                q: q8_bytes(c, &n("attn_q.weight"), &[D, 2 * QD]),
                k: q8_bytes(c, &n("attn_k.weight"), &[D, KVD]),
                v: q8_bytes(c, &n("attn_v.weight"), &[D, KVD]),
                o: q8_bytes(c, &n("attn_output.weight"), &[QD, D]),
                q_norm: f32_tensor(c, &n("attn_q_norm.weight"), &[HD as u64]),
                k_norm: f32_tensor(c, &n("attn_k_norm.weight"), &[HD as u64]),
            }
        };
        PesosHost {
            attn_norm: f32_tensor(c, &n("attn_norm.weight"), &[D as u64]),
            post_norm: f32_tensor(c, &n("post_attention_norm.weight"), &[D as u64]),
            mixer,
            router: f32_tensor(c, &n("ffn_gate_inp.weight"), &[D as u64, NE as u64]),
            porta: f32_tensor(c, &n("ffn_gate_inp_shexp.weight"), &[D as u64]),
            gate_sh: q8_bytes(c, &n("ffn_gate_shexp.weight"), &[D, NSH]),
            up_sh: q8_bytes(c, &n("ffn_up_shexp.weight"), &[D, NSH]),
            down_sh: q8_bytes(c, &n("ffn_down_shexp.weight"), &[NSH, D]),
        }
    }

    fn pesos(&self) -> PesosCamada<'_> {
        let mixer = match &self.mixer {
            MixerHost::Gdn { qkv, gate, ssm_out, alpha, beta, conv1d, dt_bias, ssm_a, norm } => PesosMixer::Gdn { qkv, gate, ssm_out, alpha, beta, nucleo: PesosGdn { conv1d, dt_bias, ssm_a, norm } },
            MixerHost::Atn { q, k, v, o, q_norm, k_norm } => PesosMixer::Atn { q, k, v, o, nucleo: PesosAtn { q_norm, k_norm } },
        };
        PesosCamada {
            attn_norm: &self.attn_norm,
            post_norm: &self.post_norm,
            mixer,
            moe: PesosMoe { router: &self.router, gate_inp_shexp: &self.porta, gate_shexp: &self.gate_sh, up_shexp: &self.up_sh, down_shexp: &self.down_sh },
        }
    }
}

pub(crate) struct PesosGroot {
    embd: Vec<u8>,
    out_norm: Vec<f32>,
    output: Vec<u8>,
    camadas: Vec<PesosHost>,
}

impl PesosGroot {
    pub(crate) fn carrega(c: &ConjuntoGguf) -> Self {
        PesosGroot {
            embd: q8_bytes(c, "token_embd.weight", &[D, VOCAB]),
            out_norm: f32_tensor(c, "output_norm.weight", &[D as u64]),
            output: q8_bytes(c, "output.weight", &[D, VOCAB]),
            camadas: (0..NCAM).map(|il| PesosHost::carrega(c, il, eh_gdn(il))).collect(),
        }
    }
    pub(crate) fn pesos(&self) -> PesosModelo<'_> {
        PesosModelo { token_embd: &self.embd, output_norm: &self.out_norm, output: &self.output, camadas: self.camadas.iter().map(|h| h.pesos()).collect() }
    }
}

pub(crate) fn dims_modelo(p: &ParamsQwen35Moe, n_vocab: usize, max_len: usize, formato: FormatoKv) -> DimsModelo {
    let eps = p.rms_eps as f32;
    DimsModelo {
        n_embd: D,
        n_vocab,
        eps,
        n_camadas: p.camadas_sem_mtp() as usize,
        intervalo_atencao: p.full_attention_interval.unwrap_or(0) as usize,
        gdn: DimsGdn { d_conv: DCONV, n_k: NK, n_v: NV, head: HEAD, eps },
        atn: DimsAtn { n_head: NH, n_kv: NKV, head: HD, n_rot: NROT, rope_base: p.rope_freq_base as f32, sections: SECOES, eps, max_len, formato },
        moe: DimsMoe { n_embd: D, n_expert: NE, n_usados: NU, n_ff_exp: NFF, n_ff_shexp: NSH },
    }
}

// -------------------------------------------------------------------------------------------------------------------------------
// Dump do llama.cpp (só o que a G4e lê: ids.txt e result_output)

pub(crate) struct IdsDump {
    pub(crate) prompt: Vec<u32>,
    pub(crate) argmax: Vec<u32>,
    pub(crate) margem: Vec<f32>,
}

pub(crate) fn le_ids(dir: &Path) -> Result<IdsDump, String> {
    let txt = std::fs::read_to_string(dir.join("ids.txt")).map_err(|e| format!("ids.txt: {e}"))?;
    let (mut prompt, mut argmax, mut margem) = (Vec::new(), Vec::new(), Vec::new());
    for l in txt.lines() {
        if let Some(r) = l.strip_prefix("prompt_ids:") {
            prompt = r.split_whitespace().map(|v| v.parse::<u32>().map_err(|e| format!("ids.txt: {e}"))).collect::<Result<_, _>>()?;
        } else if l.starts_with("step ") {
            let f: Vec<&str> = l.split_whitespace().collect();
            if f.len() < 10 {
                return Err(format!("ids.txt: linha de passo curta: {l}"));
            }
            argmax.push(f[3].parse::<u32>().map_err(|e| format!("ids.txt: {e}"))?);
            margem.push(f[9].parse::<f32>().map_err(|e| format!("ids.txt: {e}"))?);
        }
    }
    if prompt.is_empty() || argmax.len() != 5 {
        return Err(format!("ids.txt: prompt com {} ids e {} passos (esperado 5)", prompt.len(), argmax.len()));
    }
    Ok(IdsDump { prompt, argmax, margem })
}

/// `s<passo>-result_output` do dump: `[VOCAB]` floats contíguos (confere `ne` e o tamanho do arquivo).
pub(crate) fn le_logits_dump(dir: &Path, passo: usize) -> Result<Vec<f32>, String> {
    let nome = format!("s{passo}-result_output");
    let shape = std::fs::read_to_string(dir.join(format!("{nome}.shape"))).map_err(|e| format!("{nome}.shape: {e}"))?;
    let campo = |k: &str| shape.split_whitespace().find_map(|t| t.strip_prefix(k)).map(|s| s.to_string()).ok_or_else(|| format!("{nome}: campo {k} ausente"));
    if campo("type=")? != "f32" {
        return Err(format!("{nome}: tipo diferente de f32"));
    }
    let ne: Vec<usize> = campo("ne=")?.split(',').map(|v| v.parse::<usize>().map_err(|e| format!("{nome}: {e}"))).collect::<Result<_, _>>()?;
    if ne.first() != Some(&VOCAB) || ne.iter().skip(1).any(|&n| n != 1) {
        return Err(format!("{nome}: ne {ne:?} diferente de [{VOCAB},1,1,1]"));
    }
    let raw = std::fs::read(dir.join(format!("{nome}.raw"))).map_err(|e| format!("{nome}.raw: {e}"))?;
    if raw.len() != VOCAB * 4 {
        return Err(format!("{nome}.raw: {} bytes, esperado {}", raw.len(), VOCAB * 4));
    }
    Ok(raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
}

// -------------------------------------------------------------------------------------------------------------------------------
// GPU

pub(crate) fn sessao() -> Option<Arc<cuda_core::Stream>> {
    if std::env::var("LASTRO_GPU_TESTES").as_deref() != Ok("1") {
        eprintln!("IGNORADO: LASTRO_GPU_TESTES=1 não definida (o teste de GPU não tocou o device)");
        return None;
    }
    match cuda_core::Device::new(0) {
        Ok(d) => {
            d.bind_to_thread().expect("bind_to_thread");
            Some(d.new_stream().expect("stream"))
        }
        Err(e) => {
            eprintln!("IGNORADO: sem GPU ({e:?})");
            None
        }
    }
}

pub(crate) fn reprova(msg: &str) -> ! {
    println!("VEREDITO: REPROVA ({msg})");
    panic!("REPROVA: {msg}");
}

pub(crate) fn sem_prova(msg: &str) -> ! {
    println!("VEREDITO: SEM PROVA ({msg})");
    panic!("SEM PROVA: {msg}");
}

pub(crate) fn usado() -> u64 {
    let (livre, total) = DispositivoCuda::memoria_livre_total().unwrap_or_else(|e| reprova(&format!("cuMemGetInfo: {e}")));
    total.saturating_sub(livre)
}

pub(crate) fn dir_dump(caso: &str) -> PathBuf {
    if let Some(d) = std::env::var_os(format!("G1_DUMP_{}", caso.to_uppercase())) {
        return PathBuf::from(d);
    }
    let home = std::env::var_os("LASTRO_TESTES_DIR").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(std::env::var_os("HOME").expect("HOME")).join(".cache/lastro-testes"));
    home.join(format!("g1-{caso}"))
}

pub(crate) fn argmax_de(l: &[f32]) -> (u32, f32) {
    let (i, a, b) = top1_top2(l).unwrap_or_else(|| reprova("logits sem argmax (vazios ou não finitos)"));
    (i, a - b)
}

/// O corpo comum dos dois perfis: `caso` é `p2` (base) ou `p3`. Devolve só depois de imprimir o veredito.
pub(crate) fn executa(caso: &str, decode_total: usize) {
    let Some(s) = sessao() else { return };
    let gguf = std::env::var_os("GROOT_GGUF").map(PathBuf::from).filter(|p| p.is_file());
    let calib = std::env::var_os("LASTRO_G4E_CALIB_TSV").map(PathBuf::from);
    let saida = std::env::var_os("LASTRO_G4E_SAIDA").map(PathBuf::from);
    let base_bytes = std::env::var("LASTRO_G4E_BASE_BYTES").ok().and_then(|v| v.trim().parse::<u64>().ok());
    let (Some(gguf), Some(calib), Some(saida), Some(base_bytes)) = (gguf, calib, saida, base_bytes) else {
        sem_prova("GROOT_GGUF, LASTRO_G4E_CALIB_TSV, LASTRO_G4E_SAIDA ou LASTRO_G4E_BASE_BYTES ausente ou inválida");
    };
    if saida.exists() {
        sem_prova("LASTRO_G4E_SAIDA já existe (uma execução por tabela)");
    }
    let fmt = formato_kv(std::env::var("LASTRO_G4E_KV").ok().as_deref()).unwrap_or_else(|e| sem_prova(&e));
    let ctx = contexto(std::env::var("LASTRO_G4E_CTX").ok().as_deref()).unwrap_or_else(|e| sem_prova(&e));
    let lim = le_limites_d(&calib).unwrap_or_else(|e| sem_prova(&format!("calibração: {e}")));
    let dir = dir_dump(caso);
    let ids = le_ids(&dir).unwrap_or_else(|e| sem_prova(&format!("{caso}: {e}")));
    if ids.prompt.len() as u64 + decode_total as u64 > ctx {
        sem_prova(&format!("{caso}: prompt de {} tokens mais {decode_total} de decode passam do contexto {ctx}", ids.prompt.len()));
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
    // orçamento declarado, com o total que a CUDA reporta e a base de outros processos medida de fora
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
    if Some(modelo.vram_pesos() as u64) != o.denso.checked_add(o.output_e_norm).and_then(|v| v.checked_add(o.embedding)) {
        reprova(&format!("VRAM de pesos {} diferente da conta do orçamento (denso + output + embedding)", modelo.vram_pesos()));
    }
    let dev = DispositivoCuda::novo(s.clone(), STAGING).unwrap_or_else(|e| reprova(&format!("erro de GPU: dispositivo: {e}")));
    let cfg = ConfigCache { orcamento_bytes: o.sobra_cache, pouso_bytes: POUSO, politica: PoliticaCache::SemDespejoNoPrefill, registrar_eventos: false };
    let mut cache = CacheExperts::novo(f.clone(), cfg, dev).unwrap_or_else(|e| reprova(&format!("erro de GPU: cache: {e}")));
    let u2 = usado();
    let cache_alocado = cache.bytes_vram();
    println!("CACHE: orcamento {} bytes, alocado {cache_alocado} bytes ({:.0} slots do tamanho do expert da camada 0)", o.sobra_cache, cache_alocado as f64 / f.bytes_expert(0) as f64);
    let mut pico = u2;

    // prefill: primeiro token sozinho (amostra a VRAM depois de os módulos CUDA carregarem), depois o resto; o tempo é o total
    let n = ids.prompt.len();
    let t_pre = Instant::now();
    let r1 = modelo.prefill(&s, &mut cache, &ids.prompt[..1]).unwrap_or_else(|e| reprova(&format!("erro de GPU: prefill: {e}")));
    let seg_pre1 = t_pre.elapsed().as_secs_f64();
    pico = pico.max(usado());
    let mut ultimo = r1;
    if n > 1 {
        ultimo = modelo.prefill(&s, &mut cache, &ids.prompt[1..]).unwrap_or_else(|e| reprova(&format!("erro de GPU: prefill: {e}")));
    }
    let seg_pre = t_pre.elapsed().as_secs_f64();
    let seg_pre_resto = (seg_pre - seg_pre1).max(0.0);
    pico = pico.max(usado());
    let mut logits_passos: Vec<Vec<f32>> = Vec::new();
    logits_passos.push(ultimo.pop().and_then(|t| t.logits).unwrap_or_else(|| reprova("prefill sem logits no último token")));

    // decode: passos 1 a 4 forçados com o argmax do dump (iguais ao da GPU, conferido abaixo); depois greedy livre
    let mut tempos_ms: Vec<f64> = Vec::new();
    let mut proximo = ids.argmax[0];
    let mut argmax_gpu: Vec<u32> = vec![argmax_de(&logits_passos[0]).0];
    let t_dec = Instant::now();
    for passo in 1..=decode_total {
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
    let seg_dec = t_dec.elapsed().as_secs_f64();
    pico = pico.max(usado());

    // correção contra o dump (o mesmo limite D do G4d2): argmax dos passos 0 a 4 e logits
    let mut falhas: Vec<String> = Vec::new();
    for st in 0..5usize.min(logits_passos.len()) {
        let l2 = l2_rel(&logits_passos[st], &dump_logits[st]);
        let ab = abs_max(&logits_passos[st], &dump_logits[st]);
        let (a, _) = argmax_de(&logits_passos[st]);
        // p2: igualdade exata (a G4d2 teve os 5 argmax iguais ao dump, margens 2,2 a 10,7); p3: a regra da G4d2 (sem referência CPU de 2.217 tokens)
        let lim_arg = if caso == "p2" { 0.0 } else { lim.logit_abs };
        let ok_arg = argmax_ok(a, ids.argmax[st], ids.margem[st], lim_arg);
        println!("PASSO {caso} {st}: argmax gpu {a} dump {} margem {:.4}; logits L2 {l2:.3e} (limite {:.3e}); logit_abs {ab:.3e} (limite {:.3e})", ids.argmax[st], ids.margem[st], lim.logits, lim.logit_abs);
        if !(l2 <= lim.logits) || !(ab <= lim.logit_abs) || !ok_arg {
            falhas.push(format!("passo {st}: L2 {l2:.3e}, abs {ab:.3e}, argmax_ok {ok_arg}"));
        }
    }
    if logits_passos.len() != 5 {
        falhas.push(format!("só {} dos 5 passos com logits", logits_passos.len()));
    }

    // VRAM
    let conta = ContaDeclarada { pesos: modelo.vram_pesos() as u64, kv: o.kv, estado_gdn: o.estado_gdn, workspace: o.workspace, folga: o.folga, pouso: o.pouso, cache: o.sobra_cache, vram_total: o.vram_total };
    let m = MedidaVram { base_outros: base_bytes, u0, u1, u2, pico };
    let rv = avalia_vram(&m, &conta, cache_alocado);
    println!("VRAM: base_outros={base_bytes} u0={u0} u1={u1} u2={u2} pico={pico} pico_processo={} sobrecusto_real={} aux_do_modelo={} (folga declarada {}, workspace declarado {})", rv.pico_processo, rv.sobrecusto_real, rv.aux_do_modelo, conta.folga, conta.workspace);
    println!("VRAM-CONTEXTO-CUDA: u0 - base_outros = {} bytes", u0.saturating_sub(base_bytes));
    for v in &rv.violacoes {
        println!("VRAM-VIOLACAO: {v}");
        falhas.push(v.clone());
    }

    // velocidade: MEDIDA, sem limite (CRITERIO.md, seção 3)
    let t_pre_s = taxa(n, seg_pre).unwrap_or_else(|| sem_prova("tempo de prefill inválido"));
    let t_dec_s = taxa(decode_total, seg_dec).unwrap_or_else(|| sem_prova("tempo de decode inválido"));
    let t_pre_resto = if n > 1 { taxa(n - 1, seg_pre_resto) } else { None };
    println!("VELOCIDADE-PREFILL-RELATO {caso}: primeiro token {seg_pre1:.3} s (frio); tokens 2..{n}: {} tok/s", t_pre_resto.map_or("n/d".to_string(), |v| format!("{v:.2}")));
    println!("VRAM-RELATO: aux_do_modelo={} (workspace declarado {}); sem limite", rv.aux_do_modelo, conta.workspace);
    let med = mediana(&tempos_ms).unwrap_or_else(|| sem_prova("tempos de decode inválidos"));
    let primeiro = tempos_ms.first().copied().unwrap_or(f64::NAN);
    println!("VELOCIDADE {caso}: prefill {n} tokens em {seg_pre:.2} s = {t_pre_s:.2} tok/s; decode {decode_total} passos em {seg_dec:.2} s = {t_dec_s:.2} tok/s (mediana {med:.1} ms/passo, primeiro {primeiro:.1} ms)");
    println!("VELOCIDADE-LIMITE: nenhum (medida registrada; ver CRITERIO.md seção 3)");
    println!("CACHE-METRICAS: {:?}", cache.metricas());
    println!("ARGMAX gpu: {argmax_gpu:?}");

    let mut tsv = String::from("chave\tvalor\n");
    for (k, v) in [
        ("caso", caso.to_string()),
        ("ctx", ctx.to_string()),
        ("formato_kv", format!("{fmt:?}")),
        ("prefill_tokens", n.to_string()),
        ("prefill_s", format!("{seg_pre:.6}")),
        ("prefill_tok_s", format!("{t_pre_s:.4}")),
        ("prefill_primeiro_s", format!("{seg_pre1:.6}")),
        ("prefill_tok_s_2_a_n", t_pre_resto.map_or("n/d".to_string(), |v| format!("{v:.4}"))),
        ("decode_passos", decode_total.to_string()),
        ("decode_s", format!("{seg_dec:.6}")),
        ("decode_tok_s", format!("{t_dec_s:.4}")),
        ("decode_mediana_ms", format!("{med:.3}")),
        ("vram_base_outros", base_bytes.to_string()),
        ("vram_u0", u0.to_string()),
        ("vram_u1", u1.to_string()),
        ("vram_u2", u2.to_string()),
        ("vram_pico", pico.to_string()),
        ("vram_pico_processo", rv.pico_processo.to_string()),
        ("vram_sobrecusto_real", rv.sobrecusto_real.to_string()),
        ("vram_aux_do_modelo", rv.aux_do_modelo.to_string()),
        ("vram_cache_alocado", cache_alocado.to_string()),
        ("orc_vram_total", o.vram_total.to_string()),
        ("orc_kv", o.kv.to_string()),
        ("orc_workspace", o.workspace.to_string()),
        ("orc_folga", o.folga.to_string()),
    ] {
        tsv.push_str(&format!("{k}\t{v}\n"));
    }
    let mut f = std::fs::OpenOptions::new().write(true).create_new(true).open(&saida).unwrap_or_else(|e| sem_prova(&format!("gravar a tabela: {e}")));
    f.write_all(tsv.as_bytes()).expect("gravar a tabela");

    // sem lote nem pino presos no cache ao fim
    let dg = cache.diagnostico();
    println!("CACHE-DIAGNOSTICO: {dg:?}");
    if dg.lotes_abertos != 0 || dg.pinos != 0 || dg.pouso_ocupados != 0 {
        falhas.push(format!("o cache terminou com lote, pino ou pouso preso: lotes {}, pinos {}, pouso ocupado {}", dg.lotes_abertos, dg.pinos, dg.pouso_ocupados));
    }
    if falhas.is_empty() {
        println!("VEREDITO: PASSA ({caso}: VRAM dentro do orçamento e logits dentro do limite D; velocidade só medida)");
    } else {
        for f in &falhas {
            println!("REPROVA-MOTIVO: {f}");
        }
        reprova(&format!("{} motivo(s) acima", falhas.len()));
    }
}

#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1 (janela controlada, perfil base)"]
pub(crate) fn gpu_g4e_fechamento() {
    executa("p2", DECODE_BASE);
}

#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1 (janela controlada, perfil p3, teto maior)"]
pub(crate) fn gpu_g4e_p3() {
    executa("p3", 4);
}
