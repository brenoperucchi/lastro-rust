//! G16: microbench da JANELA 1 (plano `qual-runs/G16-KERNELS-DECODE-20261119/PLANO.md`, critério `CRITERIO.md` ao lado, congelado por sha256 ANTES de qualquer dado).
//! NÃO toca o motor: chama os mesmos kernels do `moe-rt` direto (`gemv_q8_v2` v2a, `grade_kernels`, `cam_kernels`, `gdn_kernels`, `atn_kernels`, `moe_kernels`) nas formas do Groot,
//! com os pesos reais do GGUF (camada 0 = GDN e MoE, camada 3 = atenção) replicados em CONJUNTOS (anel de pesos maior que 4 L2: leitura fria como no passo real).
//!
//! Modos (por cenário):
//! - `b`: espera por lançamento (um `sync_on` por kernel, como o motor hoje); `a`: encadeado, só `async_on`, uma espera no fim; `g`: grafo CUDA (`CudaGraph::scope` + `Scope::record`, replay com
//!   `GraphLaunch::async_on`). Se a captura do grafo falhar, o harness IMPRIME `GRAFO-INDISPONIVEL: <motivo>` e grava `grafo\tdisponivel\t0` no resumo (resultado explícito, nunca silencioso): B e A continuam valendo.
//! - Cenários: isolados (`alfabeta`, `norma`, `roteador`, `porta`, `shared`, `experts`, `gdn_proj`; só b e a), `gdn` (a camada GDN real, S1: norma + mixer, 11 kernels + 5 cópias = 16 nós),
//!   `cauda` (a cauda MoE real: experts em 4 grades + shared 6 + `moe_soma` = 11 lançamentos; a tabela de endereços sobe FORA do grafo) e `token` (40 camadas sintéticas: 30 GDN e 10 atenção; a
//!   atenção só encadeada, nunca no grafo; 970 kernels por token, sem soma residual e sem viagens ao host, que o motor tem: o resultado é TETO da integração).
//! - 9 repetições medidas mais 1 descartada por modo, ordem dos modos ENTRELAÇADA entre as rodadas, mediana, mínimo, máximo e dispersão (desvio padrão amostral / média) em us por unidade.
//! - Equivalência: um unidade a partir de estado zerado em cada modo; a saída tem de ser IGUAL bit a bit à do modo `b` (relatado por cenário; a decisão é do analisador).
//! Saída: prefixo de DOIS arquivos NOVOS por estágio (`.tsv` e `.resumo.tsv`; `LASTRO_G16_MICRO_SAIDA`). Testes de GPU `#[ignore]`, só com `LASTRO_GPU_TESTES=1`.
#![allow(unsafe_code)]
use cuda_async::cuda_graph::{CudaGraph, Scope};
use cuda_async::device_operation::GraphNode;
use cuda_core::{Device, Stream};
use cutile::prelude::*;
use cutile::tensor::{PartitionMut, Reshape};
use cutile::tile_kernel::DevicePointer;
use moe_rt::atn_gpu::{atn_kernels, rope_tabela, ATTN_BN, ATTN_NS};
use moe_rt::camada_gpu::cam_kernels;
use moe_rt::experts_grade::{self, grade_kernels, PlanoGemv, N_EXPERTS_GRADE};
use moe_rt::gdn_gpu::{gdn_kernels, planos_conv, DimsGdn, RB};
use moe_rt::gguf::ConjuntoGguf;
use moe_rt::moe_gpu::{moe_kernels, ROUTER_BK, ROUTER_BM};
use moe_rt::q8_gpu::{bytes_linha, LayoutExpert, Mat};
use moe_rt::q8_gpu_v2::{confere, generics, q8v2_kernels, Candidato};
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

pub const REPS: usize = 9;
pub const DESCARTE: usize = 1;
pub const FATOR_L2: usize = 4;
pub const ANEL_MAX: usize = 768 << 20;
pub const N_CONJ_MIN: usize = 8;
pub const N_CONJ_MAX: usize = 16;
/// Unidades por repetição: isolados (operações), `gdn` (camadas GDN = as 30 do token), `cauda` (caudas = as 40 do token) e `token` (tokens).
pub const N_ISO: usize = 64;
pub const N_GDN_REP: usize = 30;
pub const N_CAUDA_REP: usize = 40;
pub const N_TOKEN_REP: usize = 16;
pub const CAMADAS: usize = 40;
pub const CAMADAS_GDN: usize = 30;
pub const CAMADAS_ATN: usize = 10;
/// Posição fixa do token de atenção no cache (o cache tem `ATN_MAX_LEN` posições; `lens = ATN_POS + 1`).
pub const ATN_POS: usize = 64;
pub const ATN_MAX_LEN: usize = 128;
pub const CABECALHO_TSV: &str = "cenario\tmodo\trep\tdescartado\tordem\tn_unid\ttempo_ms\tus_unid\tevento_ms";

// Dimensões do Groot (qwen35moe) conferidas contra o GGUF na carga.
pub const E: usize = 2048;
pub const NV: usize = 32;
pub const NK: usize = 16;
pub const HEAD: usize = 128;
pub const CANAIS: usize = 8192;
pub const DN: usize = 4096;
pub const EPS: f32 = 1e-6;
pub const N_EXPERT: usize = 128;
pub const F_EXP: usize = 512;
pub const N_HEAD: usize = 16;
pub const N_KV: usize = 2;
pub const HD: usize = 256;
pub const QD: usize = N_HEAD * HD;
pub const KVD: usize = N_KV * HD;
pub const MEIO: usize = 32;
pub const LAYOUT: LayoutExpert = LayoutExpert { hidden: 2048, inter: 512 };
pub const PESOS: [f32; N_EXPERTS_GRADE] = [0.3, 0.2, 0.15, 0.1, 0.1, 0.05, 0.05, 0.05];

// Lançamentos por segmento (kernels) e cópias por segmento: as constantes que o analisador recalcula.
pub const KERN_S1_GDN: usize = 11;
pub const COP_S1_GDN: usize = 5;
pub const KERN_S2: usize = 2;
pub const KERN_S3: usize = 11;
pub const KERN_A1_ATN: usize = 12;
pub const COP_A1_ATN: usize = 6;
pub const COP_TAB: usize = 1;

// ---------------------------------------------------------------------------------------------------------------------
// Planos e utilitários puros

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Modo {
    B,
    A,
    G,
}

impl Modo {
    pub fn nome(self) -> &'static str {
        match self {
            Modo::B => "b",
            Modo::A => "a",
            Modo::G => "g",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cena {
    Alfabeta,
    Norma,
    Roteador,
    Porta,
    Shared,
    Experts,
    GdnProj,
    Gdn,
    Cauda,
    Token,
}

impl Cena {
    pub fn nome(self) -> &'static str {
        match self {
            Cena::Alfabeta => "alfabeta",
            Cena::Norma => "norma",
            Cena::Roteador => "roteador",
            Cena::Porta => "porta",
            Cena::Shared => "shared",
            Cena::Experts => "experts",
            Cena::GdnProj => "gdn_proj",
            Cena::Gdn => "gdn",
            Cena::Cauda => "cauda",
            Cena::Token => "token",
        }
    }
    pub fn tem_grafo(self) -> bool {
        matches!(self, Cena::Gdn | Cena::Cauda | Cena::Token)
    }
    /// Unidades por repetição.
    pub fn n_unid(self) -> usize {
        match self {
            Cena::Gdn => N_GDN_REP,
            Cena::Cauda => N_CAUDA_REP,
            Cena::Token => N_TOKEN_REP,
            _ => N_ISO,
        }
    }
    /// Kernels por unidade nos modos `b` e `a` (e, no `g`, os gravados no grafo mais os diretos).
    pub fn kernels_por_unid(self) -> usize {
        match self {
            Cena::Alfabeta => 2,
            Cena::Norma | Cena::Roteador | Cena::Porta => 1,
            Cena::Shared => 6,
            Cena::Experts => 4,
            Cena::GdnProj => 5,
            Cena::Gdn => KERN_S1_GDN,
            Cena::Cauda => KERN_S3,
            Cena::Token => kernels_do_token(),
        }
    }
    /// Cópias de GPU/host por unidade (dtod ou htod, contadas pelo harness).
    pub fn copias_por_unid(self) -> usize {
        match self {
            Cena::Experts | Cena::Cauda => COP_TAB,
            Cena::Gdn => COP_S1_GDN,
            Cena::Token => copias_do_token(),
            _ => 0,
        }
    }
    /// Replays por unidade no modo `g`.
    pub fn replays_g(self) -> usize {
        match self {
            Cena::Gdn | Cena::Cauda => 1,
            Cena::Token => 3 * CAMADAS_GDN + 2 * CAMADAS_ATN,
            _ => 0,
        }
    }
    /// Kernels lançados FORA do grafo no modo `g` (a atenção do token).
    pub fn kernels_diretos_g(self) -> usize {
        if self == Cena::Token {
            CAMADAS_ATN * KERN_A1_ATN
        } else {
            0
        }
    }
    /// Cópias feitas FORA do grafo no modo `g`: a tabela de endereços (uma por cauda) e as cópias da atenção.
    pub fn copias_diretas_g(self) -> usize {
        match self {
            Cena::Cauda => COP_TAB,
            Cena::Token => CAMADAS * COP_TAB + CAMADAS_ATN * COP_A1_ATN,
            _ => 0,
        }
    }
    /// Bytes de pesos lidos por unidade (para a % do pico no analisador).
    pub fn bytes_por_unid(self) -> usize {
        let q8 = |l: usize, c: usize| l * bytes_linha(c).unwrap();
        match self {
            Cena::Alfabeta => 2 * NV * E * 4,
            Cena::Norma => 0,
            Cena::Roteador => N_EXPERT * E * 4,
            Cena::Porta => E * 4,
            Cena::Shared => 2 * q8(F_EXP, E) + q8(E, F_EXP) + E * 4,
            Cena::Experts => N_EXPERTS_GRADE * 3 * q8(F_EXP, E),
            Cena::GdnProj => q8(CANAIS, E) + q8(DN, E) + q8(E, DN) + 2 * NV * E * 4,
            Cena::Gdn => q8(CANAIS, E) + q8(DN, E) + q8(E, DN) + 2 * NV * E * 4,
            Cena::Cauda => N_EXPERTS_GRADE * 3 * q8(F_EXP, E) + 2 * q8(F_EXP, E) + q8(E, F_EXP) + E * 4,
            Cena::Token => {
                CAMADAS_GDN * (q8(CANAIS, E) + q8(DN, E) + q8(E, DN) + 2 * NV * E * 4)
                    + CAMADAS_ATN * (q8(2 * QD, E) + 2 * q8(KVD, E) + q8(E, QD))
                    + CAMADAS * (N_EXPERTS_GRADE * 3 * q8(F_EXP, E) + 2 * q8(F_EXP, E) + q8(E, F_EXP) + E * 4 + N_EXPERT * E * 4)
            }
        }
    }
}

pub fn eh_atn(i: usize) -> bool {
    i % 4 == 3
}

pub fn kernels_do_token() -> usize {
    CAMADAS_GDN * (KERN_S1_GDN + KERN_S2 + KERN_S3) + CAMADAS_ATN * (KERN_A1_ATN + KERN_S2 + KERN_S3)
}

pub fn copias_do_token() -> usize {
    CAMADAS_GDN * (COP_S1_GDN + COP_TAB) + CAMADAS_ATN * (COP_A1_ATN + COP_TAB)
}

/// Ordem dos modos na rodada `rodada`: rotação da lista (cada modo passa por todas as posições; a rodada 0 é a descartada).
pub fn ordem_modos(rodada: usize, modos: &[Modo]) -> Vec<Modo> {
    let n = modos.len();
    (0..n).map(|i| modos[(i + rodada) % n]).collect()
}

/// Cópias de um conjunto de bytes `bytes` para passar de `FATOR_L2` L2, entre `minimo` e o teto de `ANEL_MAX` bytes (nunca abaixo de `minimo`).
pub fn plano_copias(bytes: usize, l2: usize, minimo: usize, maximo: usize) -> usize {
    let b = bytes.max(1);
    let quer = (FATOR_L2 * l2).div_ceil(b);
    let teto = (ANEL_MAX / b).max(1);
    quer.min(teto).min(maximo).max(minimo)
}

/// Anel de slots de expert (como a G13): `(copias, n_tabelas)`; `copias` múltiplo de 8 e `n_tabelas = copias / 8`.
pub fn plano_slots(slot_bytes: usize, l2: usize) -> (usize, usize) {
    let quer = (FATOR_L2 * l2).div_ceil(slot_bytes.max(1)).max(1);
    let teto = (ANEL_MAX / slot_bytes.max(1)).max(1);
    let copias = (quer.min(teto).div_ceil(N_EXPERTS_GRADE) * N_EXPERTS_GRADE).max(N_EXPERTS_GRADE);
    (copias, copias / N_EXPERTS_GRADE)
}

pub fn mediana(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = s.len();
    if n == 0 {
        f64::NAN
    } else if n % 2 == 1 {
        s[n / 2]
    } else {
        (s[n / 2 - 1] + s[n / 2]) / 2.0
    }
}

/// Dispersão: desvio padrão amostral dividido pela média (0 com menos de 2 valores).
pub fn dispersao(v: &[f64]) -> f64 {
    let n = v.len();
    if n < 2 {
        return 0.0;
    }
    let m = v.iter().sum::<f64>() / n as f64;
    if m == 0.0 {
        return f64::NAN;
    }
    (v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (n as f64 - 1.0)).sqrt() / m
}

/// Igualdade bit a bit (compara os bits). Devolve a 1a posição diferente.
pub fn primeira_diferenca(a: &[f32], b: &[f32]) -> Option<usize> {
    if a.len() != b.len() {
        return Some(a.len().min(b.len()));
    }
    a.iter().zip(b).position(|(x, y)| x.to_bits() != y.to_bits())
}

/// Posições diferentes bit a bit (mais a diferença de tamanho).
pub fn posicoes_diferentes(a: &[f32], b: &[f32]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count() + a.len().abs_diff(b.len())
}

pub fn linha_tsv(cenario: &str, modo: Modo, rep: usize, ordem: usize, n_unid: usize, tempo_ms: f64, evento_ms: Option<f64>) -> String {
    let us = tempo_ms * 1e3 / n_unid as f64;
    let ev = evento_ms.map(|v| format!("{v:.4}")).unwrap_or_else(|| "NA".into());
    format!("{cenario}\t{}\t{rep}\t{}\t{ordem}\t{n_unid}\t{tempo_ms:.4}\t{us:.4}\t{ev}", modo.nome(), (rep < DESCARTE) as u8)
}

fn lcg(s: &mut u64) -> f32 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*s >> 40) as f32 / 16777216.0) * 2.0 - 1.0
}

fn vec_lcg(n: usize, seed: u64, amp: f32) -> Vec<f32> {
    let mut s = seed;
    (0..n).map(|_| lcg(&mut s) * amp).collect()
}

// ---------------------------------------------------------------------------------------------------------------------
// Testes puros (rodam sempre; não tocam a GPU)

#[test]
fn constantes_do_groot_e_contagens_do_token() {
    // 30 GDN + 10 atenção, a atenção na camada 4k+3
    assert_eq!((0..CAMADAS).filter(|&i| eh_atn(i)).count(), CAMADAS_ATN);
    assert_eq!((0..CAMADAS).filter(|&i| !eh_atn(i)).count(), CAMADAS_GDN);
    assert!(!eh_atn(0) && !eh_atn(2) && eh_atn(3) && eh_atn(39));
    // kernels: GDN 11 + 2 + 11 = 24 (x30), atenção 12 + 2 + 11 = 25 (x10): 970, 2 a menos que os 972 da G15 (norma final e cabeça de saída ficam fora do microbench)
    assert_eq!(kernels_do_token(), 970);
    assert_eq!(copias_do_token(), 250);
    assert_eq!(972 - kernels_do_token(), 2);
    assert_eq!(KERN_S1_GDN + KERN_S2 + KERN_S3, 24);
    assert_eq!(KERN_A1_ATN + KERN_S2 + KERN_S3, 25);
    assert_eq!(Cena::Token.kernels_por_unid(), 970);
    assert_eq!(Cena::Token.copias_por_unid(), 250);
    // grafo do token: 3 replays por camada GDN, 2 por camada de atenção; atenção direta
    assert_eq!(Cena::Token.replays_g(), 110);
    assert_eq!(Cena::Token.kernels_diretos_g(), 120);
    assert_eq!(Cena::Token.copias_diretas_g(), 40 + 60);
    // a camada GDN tem 16 nós (11 kernels + 5 cópias), a cauda 11
    assert_eq!(KERN_S1_GDN + COP_S1_GDN, 16);
    assert_eq!(Cena::Cauda.kernels_por_unid(), 11);
    // dimensões derivadas
    assert_eq!(NV * HEAD, DN);
    assert_eq!(DN + 2 * NK * HEAD, CANAIS);
    assert_eq!(QD, 4096);
    assert_eq!(KVD, 512);
    assert_eq!(HD / MEIO, 8);
    let d = DimsGdn { d_conv: 4, n_k: NK, n_v: NV, head: HEAD, eps: EPS };
    assert_eq!((d.canais(), d.d_inner(), d.cb()), (CANAIS, DN, 256));
    assert_eq!(2 * NK * HEAD / RB, 256);
    assert_eq!(HEAD / RB, 8);
    assert!(ATN_POS < ATN_MAX_LEN && ATN_MAX_LEN % ATTN_BN == 0 && ATTN_NS == 64);
}

#[test]
fn bytes_por_unidade_dos_alvos() {
    let q8 = |l: usize, c: usize| l * bytes_linha(c).unwrap();
    assert_eq!(Cena::Experts.bytes_por_unid(), 8 * 3 * 512 * 64 * 34);
    assert_eq!(q8(F_EXP, E), 512 * 64 * 34);
    assert_eq!(Cena::GdnProj.bytes_por_unid(), 8192 * 64 * 34 + 4096 * 64 * 34 + 2048 * 128 * 34 + 2 * 32 * 2048 * 4);
    assert_eq!(Cena::Shared.bytes_por_unid(), 3 * 512 * 64 * 34 + 2048 * 4);
    assert!(Cena::Token.bytes_por_unid() > 1_000_000_000);
}

#[test]
fn ordem_dos_modos_e_entrelacada() {
    let tres = [Modo::B, Modo::A, Modo::G];
    for r in 0..12 {
        let o = ordem_modos(r, &tres);
        let mut v: Vec<&str> = o.iter().map(|m| m.nome()).collect();
        v.sort();
        assert_eq!(v, ["a", "b", "g"], "rodada {r}");
    }
    // em 9 rodadas medidas (1..=9) cada modo abre exatamente 3 vezes e fecha 3 vezes
    for m in tres {
        assert_eq!((1..=9).filter(|&r| ordem_modos(r, &tres)[0] == m).count(), 3);
        assert_eq!((1..=9).filter(|&r| ordem_modos(r, &tres)[2] == m).count(), 3);
    }
    let dois = [Modo::B, Modo::A];
    assert_eq!(ordem_modos(0, &dois), vec![Modo::B, Modo::A]);
    assert_eq!(ordem_modos(1, &dois), vec![Modo::A, Modo::B]);
    assert_ne!(ordem_modos(1, &tres), ordem_modos(2, &tres));
}

#[test]
fn planos_de_conjuntos_e_de_slots() {
    let conj_bytes = 40_000_000usize;
    for l2 in [32usize << 20, 96 << 20, 128 << 20] {
        let n = plano_copias(conj_bytes, l2, N_CONJ_MIN, N_CONJ_MAX);
        assert!((N_CONJ_MIN..=N_CONJ_MAX).contains(&n));
        assert!(n * conj_bytes >= FATOR_L2 * l2 || n == N_CONJ_MAX, "L2 {} MiB: {n}", l2 >> 20);
    }
    assert_eq!(plano_copias(conj_bytes, 96 << 20, N_CONJ_MIN, N_CONJ_MAX), 11);
    // pesos pequenos: teto de 768 MiB e mínimo respeitado
    assert!(plano_copias(1 << 20, 96 << 20, 8, 1 << 20) * (1 << 20) <= ANEL_MAX);
    assert_eq!(plano_copias(1 << 30, 96 << 20, 8, 16), 8);
    let slot = LAYOUT.bytes_expert().unwrap();
    for l2 in [32usize << 20, 64 << 20, 96 << 20, 128 << 20] {
        let (k, t) = plano_slots(slot, l2);
        assert!(k % N_EXPERTS_GRADE == 0 && t * N_EXPERTS_GRADE == k);
        assert!(k * slot >= FATOR_L2 * l2 && k * slot <= ANEL_MAX + N_EXPERTS_GRADE * slot);
    }
    assert_eq!(plano_slots(slot, 96 << 20).0 % 8, 0);
}

#[test]
fn comparador_bit_a_bit_e_estatisticas() {
    let a = vec![1.0f32, 2.0, -0.0, f32::NAN];
    let mut b = a.clone();
    assert_eq!(primeira_diferenca(&a, &b), None, "NaN com os mesmos bits e igual");
    assert_eq!(posicoes_diferentes(&a, &b), 0);
    b[2] = 0.0;
    assert_eq!(primeira_diferenca(&a, &b), Some(2));
    assert_eq!(posicoes_diferentes(&a, &b), 1);
    b[2] = -0.0;
    b[1] = f32::from_bits(2.0f32.to_bits() + 1);
    assert_eq!(primeira_diferenca(&a, &b), Some(1));
    assert_eq!(primeira_diferenca(&a, &a[..2]), Some(2));
    assert_eq!(posicoes_diferentes(&a, &a[..2]), 2);
    assert_eq!(mediana(&[3.0, 1.0, 2.0]), 2.0);
    assert_eq!(mediana(&[4.0, 1.0, 2.0, 3.0]), 2.5);
    assert!(mediana(&[]).is_nan());
    assert_eq!(dispersao(&[2.0]), 0.0);
    assert!((dispersao(&[1.0, 3.0]) - (2.0f64).sqrt() / 2.0).abs() < 1e-12);
    assert!(dispersao(&[5.0, 5.0, 5.0]) == 0.0);
}

#[test]
fn formato_da_linha_tsv() {
    let l = linha_tsv("gdn", Modo::G, 0, 2, 30, 1.5, Some(1.25));
    let c: Vec<&str> = l.split('\t').collect();
    assert_eq!(c.len(), CABECALHO_TSV.split('\t').count());
    assert_eq!(&c[..6], ["gdn", "g", "0", "1", "2", "30"]);
    assert_eq!(c[7], "50.0000");
    assert_eq!(c[8], "1.2500");
    let l = linha_tsv("token", Modo::B, 3, 0, 16, 10.0, None);
    let c: Vec<&str> = l.split('\t').collect();
    assert_eq!((c[3], c[8]), ("0", "NA"));
}

#[test]
fn saida_so_em_arquivo_novo_por_prefixo() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("g16-saida-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let pref = dir.join("p").to_string_lossy().into_owned();
    let s = Saida::abre_ou_erro(&pref).unwrap();
    drop(s);
    assert!(Saida::abre_ou_erro(&pref).is_err(), "o prefixo ja existe: nao pode sobrescrever");
    let txt = std::fs::read_to_string(format!("{pref}.tsv")).unwrap();
    assert_eq!(txt.trim_end(), CABECALHO_TSV);
    let _ = std::fs::remove_file(format!("{pref}.tsv"));
    let _ = std::fs::remove_file(format!("{pref}.resumo.tsv"));
    let _ = std::fs::remove_dir(&dir);
}

#[test]
fn plano_das_fases_da_cauda() {
    let (_, l, c) = LAYOUT.matriz(0, Mat::Gate).unwrap();
    let p = experts_grade::plano_gemv(2 * N_EXPERTS_GRADE, l, c, 0, false).unwrap();
    assert_eq!((p.blocos, p.y_len(), p.x_len()), (1024, 16 * 512, 2048));
    let (_, l, c) = LAYOUT.matriz(0, Mat::Down).unwrap();
    let p = experts_grade::plano_gemv(N_EXPERTS_GRADE, l, c, 2 * N_EXPERTS_GRADE, true).unwrap();
    assert_eq!((p.blocos, p.y_len(), p.x_len()), (2048, 8 * 2048, 8 * 512));
}

#[test]
fn sem_a_variavel_de_gate_a_sessao_nao_abre_contexto() {
    if std::env::var("LASTRO_GPU_TESTES").as_deref() == Ok("1") {
        return;
    }
    assert!(sessao().is_none());
}

/// Os kernels que o G13/G8 ainda não levaram ao cubin nas formas do microbench (norma, alpha/beta F32, porta) compilam até o IR e, com `tileiras`, até o cubin `sm_120`.
/// Imprime `cubin ok: N` (`LASTRO_EXIGE_TILEIRAS=1` torna o `tileiras` obrigatório).
#[test]
fn kernels_do_microbench_compilam_ate_o_ir_e_ate_o_cubin() {
    use cutile::compile_api::KernelCompiler;
    use cutile::cutile_compiler::compiler::utils::CompileOptions;
    use cutile::cutile_compiler::cuda_tile_runtime_utils::{run_tileiras, tileiras_binary, TileirasOptions};
    use cutile::cutile_compiler::hints::DebugInfoLevel;
    let tileiras = tileiras_binary();
    let existe = tileiras.is_file() || std::process::Command::new(&tileiras).arg("--version").output().map(|o| o.status.success()).unwrap_or(false);
    let exige = std::env::var("LASTRO_EXIGE_TILEIRAS").as_deref() == Ok("1");
    if !existe {
        assert!(!exige, "LASTRO_EXIGE_TILEIRAS=1 mas o tileiras nao foi encontrado ({})", tileiras.display());
        println!("PULOU: tileiras ausente; so a geracao do IR do Tile foi testada");
    }
    std::thread::Builder::new()
        .stack_size(16_000_000)
        .spawn(move || {
            type Estr = Vec<(&'static str, Vec<i32>)>;
            let bk = ROUTER_BK as i32;
            let nk = (E / ROUTER_BK) as i32;
            let casos: Vec<(&str, Vec<String>, Estr, bool)> = vec![
                ("cam_rms", vec![E.to_string()], vec![("out", vec![1]), ("x", vec![1]), ("w", vec![1])], true),
                ("cam_matvec", vec![ROUTER_BM.to_string(), ROUTER_BK.to_string(), nk.to_string()], vec![("y", vec![1]), ("w", vec![bk * nk, 1]), ("x", vec![1])], true),
                ("moe_router", vec!["1".into(), ROUTER_BK.to_string(), nk.to_string()], vec![("y", vec![1]), ("w", vec![bk * nk, 1]), ("x", vec![1])], false),
                ("moe_router", vec![ROUTER_BM.to_string(), ROUTER_BK.to_string(), nk.to_string()], vec![("y", vec![1]), ("w", vec![bk * nk, 1]), ("x", vec![1])], false),
            ];
            let mut cubins = 0usize;
            for (entrada, generics, strides, cam) in &casos {
                let s: Vec<(&str, &[i32])> = strides.iter().map(|(n, v)| (*n, v.as_slice())).collect();
                let c = KernelCompiler::new(
                    if *cam { cam_kernels::__module_ast_self } else { moe_kernels::__module_ast_self },
                    if *cam { "cam_kernels" } else { "moe_kernels" },
                    entrada,
                )
                .target("sm_120")
                .generics(generics.clone())
                .strides(&s)
                .options(CompileOptions::default().debug_info(DebugInfoLevel::None))
                .compile()
                .unwrap_or_else(|e| panic!("{entrada} {generics:?}: {e}"));
                assert!(c.ir_text().contains("reduce"), "{entrada}: IR sem redução");
                if existe {
                    let bc = c.bytecode().unwrap_or_else(|e| panic!("{entrada} {generics:?}: bytecode: {e}"));
                    let cubin = run_tileiras(&bc, "sm_120", &TileirasOptions::default()).unwrap_or_else(|e| panic!("{entrada} {generics:?}: tileiras: {e}"));
                    assert!(!cubin.is_empty(), "{entrada}: cubin vazio");
                    cubins += 1;
                }
            }
            if existe {
                assert_eq!(cubins, casos.len());
                println!("cubin ok: {cubins} kernels do microbench compilados ate o cubin sm_120 sem GPU");
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

// ---------------------------------------------------------------------------------------------------------------------
// GPU (só com LASTRO_GPU_TESTES=1)

fn sessao() -> Option<(Arc<Device>, Arc<Stream>)> {
    if std::env::var("LASTRO_GPU_TESTES").as_deref() != Ok("1") {
        eprintln!("IGNORADO: LASTRO_GPU_TESTES=1 não definida (o teste de GPU não tocou o device)");
        return None;
    }
    match Device::new(0) {
        Ok(d) => {
            d.bind_to_thread().expect("bind_to_thread");
            let s = d.new_stream().expect("stream");
            Some((d, s))
        }
        Err(e) => {
            eprintln!("IGNORADO: sem GPU ({e:?})");
            None
        }
    }
}

fn sem_prova(motivo: &str) -> ! {
    println!("VEREDITO: SEM PROVA ({motivo})");
    panic!("SEM PROVA: {motivo}");
}

fn reprova(motivo: &str) -> ! {
    println!("VEREDITO: REPROVA ({motivo})");
    panic!("REPROVA: {motivo}");
}

fn ck(code: cuda_core::sys::cudaError_enum, o_que: &str) {
    if code != cuda_core::sys::cudaError_enum_CUDA_SUCCESS {
        sem_prova(&format!("CUDA {o_que}: código {code:?}"));
    }
}

fn atributo(dev: cuda_core::sys::CUdevice, a: cuda_core::sys::CUdevice_attribute) -> i64 {
    let mut v: i32 = 0;
    // SAFETY: `dev` é o handle do device aberto; `v` é um inteiro local.
    ck(unsafe { cuda_core::sys::cuDeviceGetAttribute(&mut v, a, dev) }, "cuDeviceGetAttribute");
    v as i64
}

struct Eventos(cuda_core::sys::CUevent, cuda_core::sys::CUevent);
impl Eventos {
    fn novo() -> Self {
        let (mut a, mut b): (cuda_core::sys::CUevent, cuda_core::sys::CUevent) = (std::ptr::null_mut(), std::ptr::null_mut());
        // SAFETY: cria dois eventos com cronometragem (flags 0); o contexto está ativo na thread.
        unsafe {
            ck(cuda_core::sys::cuEventCreate(&mut a, 0), "cuEventCreate");
            ck(cuda_core::sys::cuEventCreate(&mut b, 0), "cuEventCreate");
        }
        Eventos(a, b)
    }
    fn grava_a(&self, s: &Arc<Stream>) {
        // SAFETY: evento e stream válidos.
        ck(unsafe { cuda_core::sys::cuEventRecord(self.0, s.cu_stream()) }, "cuEventRecord(a)");
    }
    fn fecha_ms(&self, s: &Arc<Stream>) -> f64 {
        // SAFETY: evento e stream válidos; `cuEventSynchronize` espera o evento final.
        unsafe {
            ck(cuda_core::sys::cuEventRecord(self.1, s.cu_stream()), "cuEventRecord(b)");
            ck(cuda_core::sys::cuEventSynchronize(self.1), "cuEventSynchronize");
            let mut ms = 0f32;
            ck(cuda_core::sys::cuEventElapsedTime_v2(&mut ms, self.0, self.1), "cuEventElapsedTime");
            ms as f64
        }
    }
}
impl Drop for Eventos {
    fn drop(&mut self) {
        // SAFETY: eventos criados em `novo`.
        unsafe {
            cuda_core::sys::cuEventDestroy_v2(self.0);
            cuda_core::sys::cuEventDestroy_v2(self.1);
        }
    }
}

struct Saida {
    tsv: std::fs::File,
    resumo: std::fs::File,
}

impl Saida {
    fn abre_ou_erro(prefixo: &str) -> Result<Saida, String> {
        let novo = |sufixo: &str| std::fs::OpenOptions::new().write(true).create_new(true).open(format!("{prefixo}{sufixo}")).map_err(|e| format!("saída {prefixo}{sufixo}: {e}"));
        let mut s = Saida { tsv: novo(".tsv")?, resumo: novo(".resumo.tsv")? };
        writeln!(s.tsv, "{CABECALHO_TSV}").map_err(|e| e.to_string())?;
        writeln!(s.resumo, "forma\tchave\tvalor").map_err(|e| e.to_string())?;
        Ok(s)
    }
    fn abre(prefixo: &str) -> Saida {
        Self::abre_ou_erro(prefixo).unwrap_or_else(|e| sem_prova(&e))
    }
    fn resumo(&mut self, forma: &str, chave: &str, valor: impl std::fmt::Display) {
        writeln!(self.resumo, "{forma}\t{chave}\t{valor}").unwrap();
        self.resumo.flush().unwrap();
    }
}

// --- contadores (o que o harness efetivamente lançou) ---
static KERN_DIRETOS: AtomicU64 = AtomicU64::new(0);
static KERN_GRAVADOS: AtomicU64 = AtomicU64::new(0);
static COP_DIRETAS: AtomicU64 = AtomicU64::new(0);
static COP_GRAVADAS: AtomicU64 = AtomicU64::new(0);
static REPLAYS: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
struct Cont {
    kd: u64,
    kg: u64,
    cd: u64,
    cg: u64,
    rp: u64,
}

fn cont() -> Cont {
    Cont {
        kd: KERN_DIRETOS.load(Ordering::SeqCst),
        kg: KERN_GRAVADOS.load(Ordering::SeqCst),
        cd: COP_DIRETAS.load(Ordering::SeqCst),
        cg: COP_GRAVADAS.load(Ordering::SeqCst),
        rp: REPLAYS.load(Ordering::SeqCst),
    }
}

fn menos(a: Cont, b: Cont) -> Cont {
    Cont { kd: a.kd - b.kd, kg: a.kg - b.kg, cd: a.cd - b.cd, cg: a.cg - b.cg, rp: a.rp - b.rp }
}

type R = Result<(), String>;

fn er<E: std::fmt::Debug>(x: E) -> String {
    format!("{x:?}")
}

/// Como o lançamento sai: esperando a stream (b), só enfileirando (a) ou gravando num grafo em captura (g).
enum Via<'a> {
    Sync,
    Async,
    Grafo(&'a Scope),
}

fn exec<T: Send, N: GraphNode + DeviceOp<Output = T>>(v: &Via<'_>, s: &Arc<Stream>, op: N) -> R {
    match v {
        Via::Sync => {
            KERN_DIRETOS.fetch_add(1, Ordering::SeqCst);
            op.sync_on(s).map(|_| ()).map_err(er)
        }
        Via::Async => {
            KERN_DIRETOS.fetch_add(1, Ordering::SeqCst);
            // SAFETY: todos os tensores e pesos vivem no `Banco` até a espera final da stream do modo `a`.
            unsafe { op.async_on(s) }.map(|_| ()).map_err(er)
        }
        Via::Grafo(sc) => {
            KERN_GRAVADOS.fetch_add(1, Ordering::SeqCst);
            sc.record(op).map(|_| ()).map_err(er)
        }
    }
}

fn dptr<T: DType>(t: &Tensor<T>) -> u64 {
    t.device_pointer().cu_deviceptr() as u64
}

/// Cópia device-para-device enfileirada na stream do modo (`n` elementos de `T`).
fn copia<T: DType>(v: &Via<'_>, s: &Arc<Stream>, dst: u64, src: u64, n: usize) -> R {
    match v {
        Via::Grafo(_) => COP_GRAVADAS.fetch_add(1, Ordering::SeqCst),
        _ => COP_DIRETAS.fetch_add(1, Ordering::SeqCst),
    };
    // SAFETY: `dst` e `src` apontam para `n` elementos vivos e distintos de tensores do `Banco`; mesma stream, em ordem.
    unsafe { cuda_core::memcpy_dtod_async::<T>(dst, src, n, s) }.map_err(er)
}

fn k_norma(v: &Via<'_>, s: &Arc<Stream>, out: &mut Tensor<f32>, x: &Tensor<f32>, w: &Tensor<f32>) -> R {
    // SAFETY: `unchecked_accesses`; `out`, `x` e `w` têm `E` floats (conferido na carga), `E` é potência de dois.
    unsafe { exec(v, s, cam_kernels::cam_rms(out.partition([E]), x, w, EPS).generics(vec![E.to_string()])) }
}

fn gen_router(n_linhas_bloco: usize) -> Vec<String> {
    vec![n_linhas_bloco.to_string(), ROUTER_BK.to_string(), (E / ROUTER_BK).to_string()]
}

fn k_matvec_cam(v: &Via<'_>, s: &Arc<Stream>, y: &mut Tensor<f32>, w: &Tensor<f32>, x: &Tensor<f32>) -> R {
    // SAFETY: `w` é `[n_v, E]`, `y` tem `n_v` (múltiplo de `ROUTER_BM`), `x` tem `E` (múltiplo de `ROUTER_BK`).
    unsafe { exec(v, s, cam_kernels::cam_matvec(y.partition([ROUTER_BM]), w, x).generics(gen_router(ROUTER_BM))) }
}

fn k_router(v: &Via<'_>, s: &Arc<Stream>, y: &mut Tensor<f32>, w: &Tensor<f32>, x: &Tensor<f32>, bm: usize) -> R {
    // SAFETY: `w` é `[bm * k, E]`, `y` tem `bm * k` valores, `x` tem `E`.
    unsafe { exec(v, s, moe_kernels::moe_router(y.partition([bm]), w, x).generics(gen_router(bm))) }
}

/// `y = W x` Q8_0 (o v2a do motor, `gemv_q8_sel`), assíncrono ou gravado conforme a via.
fn k_gemv(v: &Via<'_>, s: &Arc<Stream>, w: &Tensor<u8>, linhas: usize, colunas: usize, x: &Tensor<f32>, y: &mut Tensor<f32>) -> R {
    let w_addr = dptr(w);
    let (bm, u) = confere(Candidato::V2a, w_addr, linhas, colunas, x, y).map_err(|e| e.to_string())?;
    // SAFETY: `w` tem `linhas * bytes_linha(colunas)` bytes vivos (conferido na carga), alinhados; `x` e `y` têm as formas conferidas; a grade `linhas / bm` cobre `y`.
    unsafe {
        let wp = DevicePointer::<i8>::from_cu_deviceptr(w_addr as cuda_core::sys::CUdeviceptr);
        exec(v, s, q8v2_kernels::gemv_q8_v2(y.partition([bm]), wp, x).generics(generics(bm, u, colunas)))
    }
}

fn k_silu(v: &Via<'_>, s: &Arc<Stream>, out: &mut Tensor<f32>, g: &Tensor<f32>, u: &Tensor<f32>, n: usize) -> R {
    // SAFETY: `out`, `g` e `u` têm `n` floats (potência de dois).
    unsafe { exec(v, s, moe_kernels::moe_silu_mul(out.partition([n]), g, u).generics(vec![n.to_string()])) }
}

fn gemv_grade(v: &Via<'_>, s: &Arc<Stream>, p: &PlanoGemv, tab: &Tensor<i64>, x: &Tensor<f32>, y: &mut Tensor<f32>) -> R {
    // SAFETY: a tabela tem 24 endereços válidos de slots vivos no anel (conferido no preparo), `y` e `x` têm `p.y_len()` e `p.x_len()` valores.
    unsafe { exec(v, s, grade_kernels::gemv_q8_v2_grade(y.partition([8]), tab, x).generics(p.generics())) }
}

#[allow(clippy::too_many_arguments)]
fn experts(v: &Via<'_>, s: &Arc<Stream>, tab: &Tensor<i64>, x: &Tensor<f32>, gu: &mut Tensor<f32>, h: &mut Tensor<f32>, dn: &mut Tensor<f32>, zero: &Tensor<f32>, out: &mut Tensor<f32>) -> R {
    let (_, l_gu, c_gu) = LAYOUT.matriz(0, Mat::Gate).map_err(|e| e.to_string())?;
    let (_, l_dn, c_dn) = LAYOUT.matriz(0, Mat::Down).map_err(|e| e.to_string())?;
    let p_gu = experts_grade::plano_gemv(2 * N_EXPERTS_GRADE, l_gu, c_gu, 0, false).map_err(|e| e.to_string())?;
    let p_dn = experts_grade::plano_gemv(N_EXPERTS_GRADE, l_dn, c_dn, 2 * N_EXPERTS_GRADE, true).map_err(|e| e.to_string())?;
    gemv_grade(v, s, &p_gu, tab, x, gu)?;
    // SAFETY: `h` tem `8 * inter` e `gu` tem `16 * inter` floats; `inter` é potência de dois.
    unsafe { exec(v, s, grade_kernels::moe_silu_mul_grade(h.partition([F_EXP]), &*gu).generics(vec![F_EXP.to_string(), N_EXPERTS_GRADE.to_string()]))? };
    gemv_grade(v, s, &p_dn, tab, h, dn)?;
    let w = PESOS;
    // SAFETY: `out` e `zero` têm `E` floats, `dn` tem `8 * E`; os 8 pesos são finitos (constante).
    unsafe { exec(v, s, grade_kernels::moe_acc_grade(out.partition([E]), zero, &*dn, w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]).generics(vec![E.to_string()])) }
}

/// O que cada camada tem de peso (cópia de um conjunto do anel de pesos).
struct Conj {
    attn_norm: Tensor<f32>,
    qkv: Tensor<u8>,
    gate: Tensor<u8>,
    out: Tensor<u8>,
    alpha: Tensor<f32>,
    beta: Tensor<f32>,
    conv_w: Tensor<f32>,
    dt_bias: Tensor<f32>,
    ssm_a: Tensor<f32>,
    gnorma: Tensor<f32>,
    conv_st: Arc<Tensor<f32>>,
    ssm: Arc<Tensor<f32>>,
    aq: Tensor<u8>,
    ak: Tensor<u8>,
    av: Tensor<u8>,
    ao: Tensor<u8>,
    atn_norm: Tensor<f32>,
    q_norm: Tensor<f32>,
    k_norm: Tensor<f32>,
    kc: Tensor<f32>,
    vc: Tensor<f32>,
    post_norm: Tensor<f32>,
    router: Tensor<f32>,
    porta_w: Tensor<f32>,
    gate_sh: Tensor<u8>,
    up_sh: Tensor<u8>,
    down_sh: Tensor<u8>,
}

/// Rascunho único (como o do motor): todos os segmentos usam estes buffers; os endereços ficam presos no grafo.
struct Scr {
    x: Tensor<f32>,
    xn: Tensor<f32>,
    xn2: Tensor<f32>,
    t_qkv: Tensor<f32>,
    t_z: Tensor<f32>,
    t_al: Tensor<f32>,
    t_be: Tensor<f32>,
    conv_bloco: Tensor<f32>,
    ssm_novo: Tensor<f32>,
    portas: Tensor<f32>,
    gate: Arc<Tensor<f32>>,
    bsig: Arc<Tensor<f32>>,
    conv_silu: Tensor<f32>,
    gdn_out: Tensor<f32>,
    gn: Tensor<f32>,
    sa: Tensor<f32>,
    q1: Tensor<f32>,
    k1: Tensor<f32>,
    v1: Tensor<f32>,
    qfull: Tensor<f32>,
    k_in: Tensor<f32>,
    v_in: Tensor<f32>,
    q_norm_o: Tensor<f32>,
    k_norm_o: Tensor<f32>,
    q_rope: Tensor<f32>,
    k_rope: Tensor<f32>,
    att: Tensor<f32>,
    att_porta: Tensor<f32>,
    part: Tensor<f32>,
    rope_tab: Tensor<f32>,
    lens: Tensor<i32>,
    ap1: Tensor<f32>,
    logits: Tensor<f32>,
    sg: Tensor<f32>,
    su: Tensor<f32>,
    sh: Tensor<f32>,
    shd: Tensor<f32>,
    porta: Tensor<f32>,
    shg: Tensor<f32>,
    gu8: Tensor<f32>,
    h8: Tensor<f32>,
    dn8: Tensor<f32>,
    zero: Tensor<f32>,
    acc_a: Tensor<f32>,
    out: Tensor<f32>,
    tab_d: Tensor<i64>,
}

/// S1 da camada GDN: norma + mixer (`mixer_passo` e `GdnGpu::passo` do motor): 11 kernels e 5 cópias.
fn s1_gdn(v: &Via<'_>, s: &Arc<Stream>, c: &Conj, scr: &mut Scr) -> R {
    k_norma(v, s, &mut scr.xn, &scr.x, &c.attn_norm)?;
    k_gemv(v, s, &c.qkv, CANAIS, E, &scr.xn, &mut scr.t_qkv)?;
    k_gemv(v, s, &c.gate, DN, E, &scr.xn, &mut scr.t_z)?;
    k_matvec_cam(v, s, &mut scr.t_al, &c.alpha, &scr.xn)?;
    k_matvec_cam(v, s, &mut scr.t_be, &c.beta, &scr.xn)?;
    let d = DimsGdn { d_conv: 4, n_k: NK, n_v: NV, head: HEAD, eps: EPS };
    let cb = d.cb();
    let (rb, hk, nk, svb, voff) = (RB, HEAD, NK, HEAD / RB, 2 * NK * HEAD / RB);
    // SAFETY (todos os lançamentos): as formas são as do `GdnRascunho` e do `GdnGpu` (conferidas na carga); `unchecked_accesses`.
    unsafe {
        exec(v, s, gdn_kernels::gdn_gates((&mut scr.portas).partition([2, NV]), &scr.t_al, &scr.t_be, &c.dt_bias, &c.ssm_a).generics(vec![NV.to_string()]))?;
        exec(v, s, gdn_kernels::gdn_conv((&mut scr.conv_bloco).partition([4, cb]), &c.conv_st, &c.conv_w, &scr.t_qkv).generics(vec![cb.to_string()]))?;
    }
    let blk = dptr(&scr.conv_bloco);
    copia::<f32>(v, s, dptr(&c.conv_st), blk, 3 * CANAIS)?;
    copia::<f32>(v, s, dptr(&scr.conv_silu), blk + (3 * CANAIS * 4) as u64, CANAIS)?;
    let pt = dptr(&scr.portas);
    copia::<f32>(v, s, dptr(&scr.gate), pt, NV)?;
    copia::<f32>(v, s, dptr(&scr.bsig), pt + (NV * 4) as u64, NV)?;
    // SAFETY: idem.
    unsafe {
        exec(
            v,
            s,
            gdn_kernels::gdn_estado((&mut scr.ssm_novo).partition([rb, hk]), &c.ssm, &scr.conv_silu, &scr.gate, &scr.bsig, EPS)
                .generics(vec![rb.to_string(), hk.to_string(), nk.to_string(), svb.to_string(), voff.to_string()]),
        )?;
    }
    copia::<f32>(v, s, dptr(&c.ssm), dptr(&scr.ssm_novo), NV * HEAD * HEAD)?;
    // SAFETY: idem.
    unsafe {
        exec(
            v,
            s,
            gdn_kernels::gdn_saida((&mut scr.gdn_out).partition([rb]), &c.ssm, &scr.conv_silu, EPS, 1.0f32 / (HEAD as f32).sqrt()).generics(vec![rb.to_string(), hk.to_string(), nk.to_string(), svb.to_string()]),
        )?;
        exec(v, s, gdn_kernels::gdn_norma_porta((&mut scr.gn).partition([HEAD]), &scr.gdn_out, &scr.t_z, &c.gnorma, EPS).generics(vec![HEAD.to_string()]))?;
    }
    k_gemv(v, s, &c.out, E, DN, &scr.gn, &mut scr.sa)
}

/// Frente da camada de atenção: norma + q/k/v + núcleo (norma x2, rope x2, cópias no KV, split, combine, porta) + saída: 12 kernels e 6 cópias (o motor faz três subidas e uma descida pelo host,
/// aqui são cópias de device).
fn a1_atn(v: &Via<'_>, s: &Arc<Stream>, c: &Conj, scr: &mut Scr) -> R {
    let (h, meio) = (HD, MEIO);
    let nch = h / meio;
    let g = N_HEAD / N_KV;
    let escala = 1.0f32 / (h as f32).sqrt();
    let off_bytes = ATN_POS * KVD * 4;
    k_norma(v, s, &mut scr.xn, &scr.x, &c.atn_norm)?;
    k_gemv(v, s, &c.aq, 2 * QD, E, &scr.xn, &mut scr.q1)?;
    k_gemv(v, s, &c.ak, KVD, E, &scr.xn, &mut scr.k1)?;
    k_gemv(v, s, &c.av, KVD, E, &scr.xn, &mut scr.v1)?;
    copia::<f32>(v, s, dptr(&scr.qfull), dptr(&scr.q1), 2 * QD)?;
    copia::<f32>(v, s, dptr(&scr.k_in), dptr(&scr.k1), KVD)?;
    copia::<f32>(v, s, dptr(&scr.v_in), dptr(&scr.v1), KVD)?;
    // SAFETY (todos os lançamentos): formas do `AtnRascunho` (conferidas na carga); `pos < max_len`; `lens = pos + 1`; `unchecked_accesses`.
    unsafe {
        exec(v, s, atn_kernels::atn_norma((&mut scr.q_norm_o).partition([1, h]), &scr.qfull, &c.q_norm, EPS, 0i32).generics(vec![h.to_string()]))?;
        exec(v, s, atn_kernels::atn_norma((&mut scr.k_norm_o).partition([1, h]), &scr.k_in, &c.k_norm, EPS, 0i32).generics(vec![h.to_string()]))?;
        let gen_rope = vec![h.to_string(), meio.to_string(), nch.to_string()];
        exec(v, s, atn_kernels::atn_rope((&mut scr.q_rope).partition([1, h]), &scr.q_norm_o, &scr.rope_tab).generics(gen_rope.clone()))?;
        exec(v, s, atn_kernels::atn_rope((&mut scr.k_rope).partition([1, h]), &scr.k_norm_o, &scr.rope_tab).generics(gen_rope))?;
    }
    copia::<f32>(v, s, dptr(&c.kc) + off_bytes as u64, dptr(&scr.k_rope), KVD)?;
    copia::<f32>(v, s, dptr(&c.vc) + off_bytes as u64, dptr(&scr.v_in), KVD)?;
    // SAFETY: idem.
    unsafe {
        exec(
            v,
            s,
            atn_kernels::atn_split((&mut scr.part).partition([2, h]), &scr.q_rope, &c.kc, &c.vc, &scr.lens, escala, ATTN_NS as i32).generics(vec![ATTN_BN.to_string(), h.to_string(), g.to_string()]),
        )?;
        exec(v, s, atn_kernels::atn_combine((&mut scr.att).partition([1, h]), &scr.part, &scr.lens, ATTN_NS as i32).generics(vec![ATTN_BN.to_string(), h.to_string()]))?;
        exec(v, s, atn_kernels::atn_porta((&mut scr.att_porta).partition([1, h]), &scr.att, &scr.qfull).generics(vec![h.to_string()]))?;
    }
    copia::<f32>(v, s, dptr(&scr.ap1), dptr(&scr.att_porta), QD)?;
    k_gemv(v, s, &c.ao, E, QD, &scr.ap1, &mut scr.sa)
}

/// S2: norma pós-atenção + logits do roteador (2 kernels).
fn s2(v: &Via<'_>, s: &Arc<Stream>, c: &Conj, scr: &mut Scr) -> R {
    k_norma(v, s, &mut scr.xn2, &scr.x, &c.post_norm)?;
    k_router(v, s, &mut scr.logits, &c.router, &scr.xn2, ROUTER_BM)
}

/// O shared expert com a porta (6 lançamentos, `MoeGpu::shared`).
fn shared(v: &Via<'_>, s: &Arc<Stream>, c: &Conj, scr: &mut Scr) -> R {
    k_gemv(v, s, &c.gate_sh, F_EXP, E, &scr.xn2, &mut scr.sg)?;
    k_gemv(v, s, &c.up_sh, F_EXP, E, &scr.xn2, &mut scr.su)?;
    k_silu(v, s, &mut scr.sh, &scr.sg, &scr.su, F_EXP)?;
    k_gemv(v, s, &c.down_sh, E, F_EXP, &scr.sh, &mut scr.shd)?;
    k_router(v, s, &mut scr.porta, &c.porta_w, &scr.xn2, 1)?;
    // SAFETY: `shg` e `shd` têm `E` floats; `porta` tem 1.
    unsafe { exec(v, s, moe_kernels::moe_porta((&mut scr.shg).partition([E]), &scr.shd, &scr.porta).generics(vec![E.to_string()])) }
}

/// S3: a cauda MoE (experts em 4 grades + shared 6 + `moe_soma`): 11 kernels. A tabela já está em `scr.tab_d`.
fn s3(v: &Via<'_>, s: &Arc<Stream>, c: &Conj, scr: &mut Scr) -> R {
    experts(v, s, &scr.tab_d, &scr.xn2, &mut scr.gu8, &mut scr.h8, &mut scr.dn8, &scr.zero, &mut scr.acc_a)?;
    shared(v, s, c, scr)?;
    // SAFETY: `out`, `acc_a` e `shg` têm `E` floats.
    unsafe { exec(v, s, moe_kernels::moe_soma((&mut scr.out).partition([E]), &scr.acc_a, &scr.shg).generics(vec![E.to_string()])) }
}

fn gdn_proj(v: &Via<'_>, s: &Arc<Stream>, c: &Conj, scr: &mut Scr) -> R {
    k_gemv(v, s, &c.qkv, CANAIS, E, &scr.xn, &mut scr.t_qkv)?;
    k_gemv(v, s, &c.gate, DN, E, &scr.xn, &mut scr.t_z)?;
    k_matvec_cam(v, s, &mut scr.t_al, &c.alpha, &scr.xn)?;
    k_matvec_cam(v, s, &mut scr.t_be, &c.beta, &scr.xn)?;
    k_gemv(v, s, &c.out, E, DN, &scr.gn, &mut scr.sa)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Seg {
    S1,
    S2,
    S3,
}

struct Grafos {
    s1: Vec<CudaGraph<()>>,
    s2: Vec<CudaGraph<()>>,
    s3: Vec<CudaGraph<()>>,
    /// (kernels, cópias) gravados no primeiro grafo de cada segmento.
    nos: [(usize, usize); 3],
}

/// Anéis de pesos pequenos para os isolados (um tensor por cópia).
struct Aneis {
    ab_alpha: Vec<Tensor<f32>>,
    ab_beta: Vec<Tensor<f32>>,
    router: Vec<Tensor<f32>>,
    sh: Vec<[Tensor<u8>; 3]>,
}

struct Banco {
    // os grafos antes dos tensores: caem primeiro
    grafos: Option<Grafos>,
    s: Arc<Stream>,
    conjs: Vec<Conj>,
    scr: Scr,
    aneis: Aneis,
    slots_base: cuda_core::sys::CUdeviceptr,
    slots_bytes: usize,
    n_tab: usize,
    tabs_h: Vec<Vec<i64>>,
    tabs_d: Vec<Tensor<i64>>,
    visita: usize,
    _orig: Tensor<u8>,
}

impl Drop for Banco {
    fn drop(&mut self) {
        // SAFETY: espera a stream antes de soltar qualquer buffer; libera o anel de slots alocado por `cuMemAlloc`.
        unsafe {
            let _ = self.s.synchronize();
        }
        self.grafos = None;
        // SAFETY: bloco alocado em `novo`; a stream já foi esperada.
        unsafe {
            cuda_core::sys::cuMemFree_v2(self.slots_base);
        }
    }
}

fn sobe_f32(s: &Arc<Stream>, v: &[f32]) -> Tensor<f32> {
    api::copy_host_vec_to_device(&Arc::new(v.to_vec())).sync_on(s).unwrap_or_else(|e| sem_prova(&format!("subir f32: {e:?}")))
}

fn sobe_f32_2d(s: &Arc<Stream>, v: &[f32], dims: &[usize]) -> Tensor<f32> {
    sobe_f32(s, v).reshape(dims).unwrap_or_else(|e| sem_prova(&format!("reshape {dims:?}: {e:?}")))
}

fn sobe_u8(s: &Arc<Stream>, v: &[u8]) -> Tensor<u8> {
    api::copy_host_vec_to_device(&Arc::new(v.to_vec())).sync_on(s).unwrap_or_else(|e| sem_prova(&format!("subir bytes: {e:?}")))
}

fn sobe_i64(s: &Arc<Stream>, v: &[i64]) -> Tensor<i64> {
    api::copy_host_vec_to_device(&Arc::new(v.to_vec())).sync_on(s).unwrap_or_else(|e| sem_prova(&format!("subir i64: {e:?}")))
}

fn zeros(s: &Arc<Stream>, dims: &[usize]) -> Tensor<f32> {
    api::zeros::<f32>(dims).sync_on(s).unwrap_or_else(|e| sem_prova(&format!("zeros {dims:?}: {e:?}")))
}

fn baixa(s: &Arc<Stream>, t: &Tensor<f32>) -> Vec<f32> {
    let n: usize = t.shape().iter().map(|&v| v as usize).product();
    let mut v = vec![0f32; n];
    // SAFETY: `v` tem `n` floats graváveis; `t` tem `n`; a espera abaixo termina a cópia antes de `v` ser usado.
    unsafe {
        cuda_core::memcpy_dtoh_async::<f32>(v.as_mut_ptr(), t.device_pointer().cu_deviceptr(), n, s).and_then(|_| s.synchronize()).unwrap_or_else(|e| sem_prova(&format!("baixar: {e:?}")));
    }
    v
}

fn zera_tensor(t: &Tensor<f32>) {
    let n: usize = t.shape().iter().map(|&v| v as usize).product();
    // SAFETY: zera `n` floats do tensor (device pointer vivo); a cópia é síncrona.
    ck(unsafe { cuda_core::sys::cuMemsetD32_v2(t.device_pointer().cu_deviceptr(), 0, n) }, "cuMemsetD32");
}

struct Gguf<'a>(&'a ConjuntoGguf);

impl Gguf<'_> {
    fn f32(&self, nome: &str, dims: &[u64]) -> Vec<f32> {
        let t = self.0.tensor(nome).unwrap_or_else(|| sem_prova(&format!("tensor ausente: {nome}")));
        if t.tipo.0 != 0 || t.dims != dims {
            sem_prova(&format!("{nome}: tipo {} dims {:?} fora do esperado (F32 {:?})", t.tipo.0, t.dims, dims));
        }
        let b = self.0.ler_tensor_bytes(nome).unwrap_or_else(|e| sem_prova(&format!("{nome}: {e}")));
        let v: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        if v.iter().any(|x| !x.is_finite()) {
            sem_prova(&format!("{nome}: valor não finito no GGUF"));
        }
        v
    }
    fn q8(&self, nome: &str, linhas: usize, colunas: usize) -> Vec<u8> {
        let t = self.0.tensor(nome).unwrap_or_else(|| sem_prova(&format!("tensor ausente: {nome}")));
        if t.tipo.0 != 8 || t.dims != vec![colunas as u64, linhas as u64] {
            sem_prova(&format!("{nome}: tipo {} dims {:?} fora do esperado (Q8_0 {colunas}x{linhas})", t.tipo.0, t.dims));
        }
        let b = self.0.ler_tensor_bytes(nome).unwrap_or_else(|e| sem_prova(&format!("{nome}: {e}")));
        if b.len() != linhas * bytes_linha(colunas).unwrap() {
            sem_prova(&format!("{nome}: {} bytes, esperado {}", b.len(), linhas * bytes_linha(colunas).unwrap()));
        }
        b
    }
}

/// Pesos do host (a leitura do GGUF acontece UMA vez por estágio).
struct Pesos {
    attn_norm: Vec<f32>,
    qkv: Vec<u8>,
    gate: Vec<u8>,
    out: Vec<u8>,
    alpha: Vec<f32>,
    beta: Vec<f32>,
    conv_w: Vec<f32>,
    dt_bias: Vec<f32>,
    ssm_a: Vec<f32>,
    gnorma: Vec<f32>,
    aq: Vec<u8>,
    ak: Vec<u8>,
    av: Vec<u8>,
    ao: Vec<u8>,
    atn_norm: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    post_norm: Vec<f32>,
    router: Vec<f32>,
    porta_w: Vec<f32>,
    gate_sh: Vec<u8>,
    up_sh: Vec<u8>,
    down_sh: Vec<u8>,
    experts: Vec<u8>,
}

fn le_pesos(c: &ConjuntoGguf) -> Pesos {
    let g = Gguf(c);
    let (e, nv, h) = (E as u64, NV as u64, HEAD as u64);
    let slot = LAYOUT.bytes_expert().unwrap();
    let gu = LAYOUT.matriz(0, Mat::Up).unwrap().0;
    let mut por_mat: Vec<Vec<u8>> = Vec::new();
    for (tensor, linhas, colunas) in [("ffn_gate_exps.weight", F_EXP, E), ("ffn_up_exps.weight", F_EXP, E), ("ffn_down_exps.weight", E, F_EXP)] {
        let nome = format!("blk.0.{tensor}");
        let t = c.tensor(&nome).unwrap_or_else(|| sem_prova(&format!("tensor ausente: {nome}")));
        if t.tipo.0 != 8 || t.dims != vec![colunas as u64, linhas as u64, N_EXPERT as u64] {
            sem_prova(&format!("{nome}: tipo {} dims {:?} fora do esperado", t.tipo.0, t.dims));
        }
        por_mat.push(c.ler_tensor_bytes(&nome).unwrap_or_else(|e| sem_prova(&format!("{nome}: {e}"))));
    }
    let mut experts = Vec::with_capacity(N_EXPERTS_GRADE * slot);
    for ex in 0..N_EXPERTS_GRADE {
        for m in &por_mat {
            assert_eq!(m.len(), N_EXPERT * gu);
            experts.extend_from_slice(&m[ex * gu..(ex + 1) * gu]);
        }
    }
    assert_eq!(experts.len(), N_EXPERTS_GRADE * slot);
    Pesos {
        attn_norm: g.f32("blk.0.attn_norm.weight", &[e]),
        qkv: g.q8("blk.0.attn_qkv.weight", CANAIS, E),
        gate: g.q8("blk.0.attn_gate.weight", DN, E),
        out: g.q8("blk.0.ssm_out.weight", E, DN),
        alpha: g.f32("blk.0.ssm_alpha.weight", &[e, nv]),
        beta: g.f32("blk.0.ssm_beta.weight", &[e, nv]),
        conv_w: planos_conv(&g.f32("blk.0.ssm_conv1d.weight", &[4, CANAIS as u64]), CANAIS, 4),
        dt_bias: g.f32("blk.0.ssm_dt.bias", &[nv]),
        ssm_a: g.f32("blk.0.ssm_a", &[nv]),
        gnorma: g.f32("blk.0.ssm_norm.weight", &[h]),
        aq: g.q8("blk.3.attn_q.weight", 2 * QD, E),
        ak: g.q8("blk.3.attn_k.weight", KVD, E),
        av: g.q8("blk.3.attn_v.weight", KVD, E),
        ao: g.q8("blk.3.attn_output.weight", E, QD),
        atn_norm: g.f32("blk.3.attn_norm.weight", &[e]),
        q_norm: g.f32("blk.3.attn_q_norm.weight", &[HD as u64]),
        k_norm: g.f32("blk.3.attn_k_norm.weight", &[HD as u64]),
        post_norm: g.f32("blk.0.post_attention_norm.weight", &[e]),
        router: g.f32("blk.0.ffn_gate_inp.weight", &[e, N_EXPERT as u64]),
        porta_w: g.f32("blk.0.ffn_gate_inp_shexp.weight", &[e]),
        gate_sh: g.q8("blk.0.ffn_gate_shexp.weight", F_EXP, E),
        up_sh: g.q8("blk.0.ffn_up_shexp.weight", F_EXP, E),
        down_sh: g.q8("blk.0.ffn_down_shexp.weight", E, F_EXP),
        experts,
    }
}

/// Bytes de peso que UMA visita a uma camada GDN toca (a medida do plano de conjuntos).
fn bytes_conj(p: &Pesos) -> usize {
    p.qkv.len() + p.gate.len() + p.out.len() + 4 * (p.alpha.len() + p.beta.len() + p.router.len()) + p.gate_sh.len() + p.up_sh.len() + p.down_sh.len()
}

fn sobe_conj(s: &Arc<Stream>, p: &Pesos) -> Conj {
    Conj {
        attn_norm: sobe_f32(s, &p.attn_norm),
        qkv: sobe_u8(s, &p.qkv),
        gate: sobe_u8(s, &p.gate),
        out: sobe_u8(s, &p.out),
        alpha: sobe_f32_2d(s, &p.alpha, &[NV, E]),
        beta: sobe_f32_2d(s, &p.beta, &[NV, E]),
        conv_w: sobe_f32_2d(s, &p.conv_w, &[4, CANAIS]),
        dt_bias: sobe_f32(s, &p.dt_bias),
        ssm_a: sobe_f32(s, &p.ssm_a),
        gnorma: sobe_f32(s, &p.gnorma),
        conv_st: Arc::new(zeros(s, &[3, CANAIS])),
        ssm: Arc::new(zeros(s, &[NV * HEAD, HEAD])),
        aq: sobe_u8(s, &p.aq),
        ak: sobe_u8(s, &p.ak),
        av: sobe_u8(s, &p.av),
        ao: sobe_u8(s, &p.ao),
        atn_norm: sobe_f32(s, &p.atn_norm),
        q_norm: sobe_f32(s, &p.q_norm),
        k_norm: sobe_f32(s, &p.k_norm),
        kc: zeros(s, &[ATN_MAX_LEN, KVD]),
        vc: zeros(s, &[ATN_MAX_LEN, KVD]),
        post_norm: sobe_f32(s, &p.post_norm),
        router: sobe_f32_2d(s, &p.router, &[N_EXPERT, E]),
        porta_w: sobe_f32_2d(s, &p.porta_w, &[1, E]),
        gate_sh: sobe_u8(s, &p.gate_sh),
        up_sh: sobe_u8(s, &p.up_sh),
        down_sh: sobe_u8(s, &p.down_sh),
    }
}

impl Banco {
    fn novo(s: &Arc<Stream>, c: &ConjuntoGguf, l2: usize) -> (Banco, usize, usize) {
        let p = le_pesos(c);
        let n_conj = plano_copias(bytes_conj(&p), l2, N_CONJ_MIN, N_CONJ_MAX);
        let conjs: Vec<Conj> = (0..n_conj).map(|_| sobe_conj(s, &p)).collect();
        // anel de slots de expert (experts 0 a 7 da camada 0, como a G13) e as tabelas de endereços
        let slot = LAYOUT.bytes_expert().unwrap();
        let (copias, n_tab) = plano_slots(slot, l2);
        let orig = sobe_u8(s, &p.experts);
        let mut base: cuda_core::sys::CUdeviceptr = 0;
        // SAFETY: aloca `slot * copias` bytes e copia device-para-device dos 8 slots vivos para cada fatia; espera a stream.
        unsafe {
            ck(cuda_core::sys::cuMemAlloc_v2(&mut base, slot * copias), "cuMemAlloc(anel de slots)");
            for i in 0..copias {
                let src = dptr(&orig) + ((i % N_EXPERTS_GRADE) * slot) as u64;
                ck(cuda_core::sys::cuMemcpyDtoDAsync_v2(base + (i * slot) as u64, src as cuda_core::sys::CUdeviceptr, slot, s.cu_stream()), "cuMemcpyDtoD(anel de slots)");
            }
            ck(cuda_core::sys::cuStreamSynchronize(s.cu_stream()), "cuStreamSynchronize(anel de slots)");
        }
        let mut tabs_h = Vec::new();
        let mut tabs_d = Vec::new();
        for k in 0..n_tab {
            let fatias: Vec<u64> = (0..N_EXPERTS_GRADE).map(|j| base + ((k * N_EXPERTS_GRADE + j) * slot) as u64).collect();
            let t = experts_grade::tabela_enderecos(&fatias, LAYOUT).unwrap_or_else(|e| sem_prova(&format!("tabela: {e}")));
            tabs_d.push(sobe_i64(s, &t));
            tabs_h.push(t);
        }
        // anéis dos isolados
        let n_ab = plano_copias(2 * NV * E * 4, l2, 8, 4096);
        let n_rt = plano_copias(N_EXPERT * E * 4, l2, 8, 4096);
        let n_sh = plano_copias(p.gate_sh.len() + p.up_sh.len() + p.down_sh.len(), l2, 8, 4096);
        let aneis = Aneis {
            ab_alpha: (0..n_ab).map(|_| sobe_f32_2d(s, &p.alpha, &[NV, E])).collect(),
            ab_beta: (0..n_ab).map(|_| sobe_f32_2d(s, &p.beta, &[NV, E])).collect(),
            router: (0..n_rt).map(|_| sobe_f32_2d(s, &p.router, &[N_EXPERT, E])).collect(),
            sh: (0..n_sh).map(|_| [sobe_u8(s, &p.gate_sh), sobe_u8(s, &p.up_sh), sobe_u8(s, &p.down_sh)]).collect(),
        };
        let z = |dims: &[usize]| zeros(s, dims);
        let tabela_rope = rope_tabela(ATN_POS, 1e7, 64, [11, 11, 10, 0]);
        let scr = Scr {
            x: sobe_f32(s, &vec_lcg(E, 4242, 1.0)),
            xn: z(&[E]),
            xn2: z(&[E]),
            t_qkv: z(&[CANAIS]),
            t_z: z(&[DN]),
            t_al: z(&[NV]),
            t_be: z(&[NV]),
            conv_bloco: z(&[4, CANAIS]),
            ssm_novo: z(&[NV * HEAD, HEAD]),
            portas: z(&[2, NV]),
            gate: Arc::new(z(&[NV])),
            bsig: Arc::new(z(&[NV])),
            conv_silu: z(&[CANAIS]),
            gdn_out: z(&[DN]),
            gn: sobe_f32(s, &vec_lcg(DN, 99, 1.0)),
            sa: z(&[E]),
            q1: z(&[2 * QD]),
            k1: z(&[KVD]),
            v1: z(&[KVD]),
            qfull: z(&[N_HEAD, 2 * HD]),
            k_in: z(&[N_KV, HD]),
            v_in: z(&[KVD]),
            q_norm_o: z(&[N_HEAD, HD]),
            k_norm_o: z(&[N_KV, HD]),
            q_rope: z(&[N_HEAD, HD]),
            k_rope: z(&[N_KV, HD]),
            att: z(&[N_HEAD, HD]),
            att_porta: z(&[N_HEAD, HD]),
            part: z(&[N_HEAD * ATTN_NS * 2, HD]),
            rope_tab: sobe_f32_2d(s, &tabela_rope, &[2, MEIO]),
            lens: api::copy_host_vec_to_device(&Arc::new(vec![(ATN_POS + 1) as i32])).sync_on(s).unwrap_or_else(|e| sem_prova(&format!("lens: {e:?}"))),
            ap1: z(&[QD]),
            logits: z(&[N_EXPERT]),
            sg: z(&[F_EXP]),
            su: z(&[F_EXP]),
            sh: z(&[F_EXP]),
            shd: z(&[E]),
            porta: z(&[1]),
            shg: z(&[E]),
            gu8: z(&[2 * N_EXPERTS_GRADE * F_EXP]),
            h8: z(&[N_EXPERTS_GRADE * F_EXP]),
            dn8: z(&[N_EXPERTS_GRADE * E]),
            zero: z(&[E]),
            acc_a: z(&[E]),
            out: z(&[E]),
            tab_d: sobe_i64(s, &tabs_h[0]),
        };
        let b = Banco { grafos: None, s: s.clone(), conjs, scr, aneis, slots_base: base, slots_bytes: slot, n_tab, tabs_h, tabs_d, visita: 0, _orig: orig };
        (b, n_conj, copias)
    }

    /// Estado de partida: GDN e KV zerados, saídas zeradas, contador de visitas em zero.
    fn reinicia(&mut self) {
        // SAFETY: só espera a stream.
        unsafe { self.s.synchronize().unwrap_or_else(|e| sem_prova(&format!("synchronize: {e:?}"))) };
        for c in &self.conjs {
            zera_tensor(&c.conv_st);
            zera_tensor(&c.ssm);
            zera_tensor(&c.kc);
            zera_tensor(&c.vc);
        }
        for t in [&self.scr.sa, &self.scr.out, &self.scr.acc_a, &self.scr.shg, &self.scr.dn8, &self.scr.gu8, &self.scr.h8, &self.scr.logits, &self.scr.t_al, &self.scr.t_be, &self.scr.porta] {
            zera_tensor(t);
        }
        // entradas NAO nulas e fixas (senao o cenario da cauda, dos isolados e a equivalencia bit a bit seriam triviais: tudo zero)
        for (t, seed) in [(&self.scr.xn, 777u64), (&self.scr.xn2, 888u64)] {
            let h = vec_lcg(E, seed, 1.0);
            // SAFETY: copia sincrona de `E` floats do host para o tensor (E floats, device pointer vivo).
            ck(unsafe { cuda_core::sys::cuMemcpyHtoD_v2(t.device_pointer().cu_deviceptr(), h.as_ptr() as *const std::ffi::c_void, E * 4) }, "cuMemcpyHtoD(entrada)");
        }
        self.visita = 0;
    }

    fn via<'a>(modo: Modo) -> Via<'a> {
        match modo {
            Modo::B => Via::Sync,
            _ => Via::Async,
        }
    }

    /// Sobe a tabela de endereços da visita para `tab_d`: o modo `b` como o motor (cópia do host, sem esperar), os outros por cópia de device a partir da tabela já no device.
    fn tabela(&mut self, via: &Via<'_>, modo: Modo, k: usize) -> R {
        let k = k % self.n_tab;
        if modo == Modo::B {
            COP_DIRETAS.fetch_add(1, Ordering::SeqCst);
            // SAFETY: `tabs_h[k]` vive no `Banco` até a próxima espera da stream (o próximo kernel do modo `b` espera); `tab_d` tem 24 entradas.
            unsafe { moe_rt::rascunho_fixo::enfileira_em(&self.s, &mut self.scr.tab_d, &self.tabs_h[k]) }
        } else {
            copia::<i64>(via, &self.s, dptr(&self.scr.tab_d), dptr(&self.tabs_d[k]), 3 * N_EXPERTS_GRADE)
        }
    }

    fn captura<F: FnOnce(&Scope) -> R>(&self, f: F) -> Result<CudaGraph<()>, String> {
        let s = self.s.clone();
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| CudaGraph::scope(&s, |sc| f(sc).map_err(cuda_async::error::DeviceError::Internal))));
        match r {
            Ok(Ok(g)) => Ok(g),
            Ok(Err(e)) => Err(format!("captura: {e:?}")),
            Err(_) => Err("captura: pânico dentro da captura".to_string()),
        }
    }

    /// Captura os grafos dos segmentos pedidos, um por conjunto de pesos. O primeiro erro devolve o motivo (o chamador registra GRAFO-INDISPONIVEL).
    fn prepara_grafos(&mut self, segs: &[Seg]) -> Result<(), String> {
        let n = self.conjs.len();
        let mut g = Grafos { s1: Vec::new(), s2: Vec::new(), s3: Vec::new(), nos: [(0, 0); 3] };
        let s = self.s.clone();
        for &seg in segs {
            for j in 0..n {
                let (k0, c0) = (KERN_GRAVADOS.load(Ordering::SeqCst), COP_GRAVADAS.load(Ordering::SeqCst));
                // as referências ao banco são desmembradas campo a campo para o empréstimo do `scr` mutável
                let conj: *const Conj = &self.conjs[j];
                let scr: *mut Scr = &mut self.scr;
                // SAFETY: `conj` e `scr` apontam para campos distintos do `Banco`, vivos e sem outro acesso durante a captura (single thread, stream em captura).
                let gr = self.captura(|sc| {
                    let v = Via::Grafo(sc);
                    match seg {
                        Seg::S1 => s1_gdn(&v, &s, unsafe { &*conj }, unsafe { &mut *scr }),
                        Seg::S2 => s2(&v, &s, unsafe { &*conj }, unsafe { &mut *scr }),
                        Seg::S3 => s3(&v, &s, unsafe { &*conj }, unsafe { &mut *scr }),
                    }
                })?;
                if j == 0 {
                    let idx = match seg {
                        Seg::S1 => 0,
                        Seg::S2 => 1,
                        Seg::S3 => 2,
                    };
                    g.nos[idx] = ((KERN_GRAVADOS.load(Ordering::SeqCst) - k0) as usize, (COP_GRAVADAS.load(Ordering::SeqCst) - c0) as usize);
                }
                match seg {
                    Seg::S1 => g.s1.push(gr),
                    Seg::S2 => g.s2.push(gr),
                    Seg::S3 => g.s3.push(gr),
                }
            }
        }
        self.grafos = Some(g);
        Ok(())
    }

    fn replay(&self, seg: Seg, j: usize) -> R {
        let g = self.grafos.as_ref().ok_or("sem grafos")?;
        let gr = match seg {
            Seg::S1 => &g.s1[j],
            Seg::S2 => &g.s2[j],
            Seg::S3 => &g.s3[j],
        };
        REPLAYS.fetch_add(1, Ordering::SeqCst);
        // SAFETY: os buffers do grafo vivem no `Banco`; a espera final é da stream do modo.
        unsafe { gr.launch().async_on(&self.s) }.map_err(er)
    }

    /// Uma camada completa do token sintético (frente, S2, tabela, S3) no modo pedido. `i` = índice da camada, `visita` = contador global de caudas.
    fn camada(&mut self, modo: Modo, i: usize) -> R {
        let n = self.conjs.len();
        let j = i % n;
        let s = self.s.clone();
        let via = Self::via(modo);
        let k = self.visita;
        self.visita += 1;
        if eh_atn(i) {
            a1_atn(&via, &s, &self.conjs[j], &mut self.scr)?;
        } else if modo == Modo::G {
            self.replay(Seg::S1, j)?;
        } else {
            s1_gdn(&via, &s, &self.conjs[j], &mut self.scr)?;
        }
        if modo == Modo::G {
            self.replay(Seg::S2, j)?;
            self.tabela(&via, modo, k)?;
            self.replay(Seg::S3, j)
        } else {
            s2(&via, &s, &self.conjs[j], &mut self.scr)?;
            self.tabela(&via, modo, k)?;
            s3(&via, &s, &self.conjs[j], &mut self.scr)
        }
    }

    /// `n` unidades do cenário no modo pedido (sem a espera final: ela é do chamador).
    fn executa(&mut self, cena: Cena, modo: Modo, n: usize) -> R {
        let s = self.s.clone();
        let via = Self::via(modo);
        let nc = self.conjs.len();
        for _ in 0..n {
            let k = self.visita;
            self.visita += 1;
            match cena {
                Cena::Alfabeta => {
                    let j = k % self.aneis.ab_alpha.len();
                    k_matvec_cam(&via, &s, &mut self.scr.t_al, &self.aneis.ab_alpha[j], &self.scr.xn)?;
                    k_matvec_cam(&via, &s, &mut self.scr.t_be, &self.aneis.ab_beta[j], &self.scr.xn)?;
                }
                Cena::Norma => k_norma(&via, &s, &mut self.scr.xn, &self.scr.x, &self.conjs[k % nc].attn_norm)?,
                Cena::Roteador => {
                    let j = k % self.aneis.router.len();
                    k_router(&via, &s, &mut self.scr.logits, &self.aneis.router[j], &self.scr.xn2, ROUTER_BM)?;
                }
                Cena::Porta => k_router(&via, &s, &mut self.scr.porta, &self.conjs[k % nc].porta_w, &self.scr.xn2, 1)?,
                Cena::Shared => {
                    let j = k % self.aneis.sh.len();
                    let w = &self.aneis.sh[j];
                    k_gemv(&via, &s, &w[0], F_EXP, E, &self.scr.xn2, &mut self.scr.sg)?;
                    k_gemv(&via, &s, &w[1], F_EXP, E, &self.scr.xn2, &mut self.scr.su)?;
                    k_silu(&via, &s, &mut self.scr.sh, &self.scr.sg, &self.scr.su, F_EXP)?;
                    k_gemv(&via, &s, &w[2], E, F_EXP, &self.scr.sh, &mut self.scr.shd)?;
                    k_router(&via, &s, &mut self.scr.porta, &self.conjs[k % nc].porta_w, &self.scr.xn2, 1)?;
                    // SAFETY: `shg` e `shd` têm `E` floats; `porta` tem 1.
                    unsafe { exec(&via, &s, moe_kernels::moe_porta((&mut self.scr.shg).partition([E]), &self.scr.shd, &self.scr.porta).generics(vec![E.to_string()]))? };
                }
                Cena::Experts => {
                    self.tabela(&via, modo, k)?;
                    let sc = &mut self.scr;
                    experts(&via, &s, &sc.tab_d, &sc.xn2, &mut sc.gu8, &mut sc.h8, &mut sc.dn8, &sc.zero, &mut sc.acc_a)?;
                }
                Cena::GdnProj => gdn_proj(&via, &s, &self.conjs[k % nc], &mut self.scr)?,
                Cena::Gdn => {
                    if modo == Modo::G {
                        self.replay(Seg::S1, k % nc)?;
                    } else {
                        s1_gdn(&via, &s, &self.conjs[k % nc], &mut self.scr)?;
                    }
                }
                Cena::Cauda => {
                    self.tabela(&via, modo, k)?;
                    if modo == Modo::G {
                        self.replay(Seg::S3, k % nc)?;
                    } else {
                        s3(&via, &s, &self.conjs[k % nc], &mut self.scr)?;
                    }
                }
                Cena::Token => {
                    self.visita = k; // `camada` avança o contador por camada
                    for i in 0..CAMADAS {
                        self.camada(modo, i)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn espera(&self) {
        // SAFETY: só espera a stream.
        unsafe { self.s.synchronize().unwrap_or_else(|e| sem_prova(&format!("synchronize: {e:?}"))) };
    }

    /// O que o cenário produz (saídas finais e estados), no host, para a igualdade bit a bit e a checagem de finitude.
    fn observa(&self, cena: Cena) -> Vec<f32> {
        let s = &self.s;
        let sc = &self.scr;
        let mut v = Vec::new();
        match cena {
            Cena::Alfabeta => {
                v.extend(baixa(s, &sc.t_al));
                v.extend(baixa(s, &sc.t_be));
            }
            Cena::Norma => v.extend(baixa(s, &sc.xn)),
            Cena::Roteador => v.extend(baixa(s, &sc.logits)),
            Cena::Porta => v.extend(baixa(s, &sc.porta)),
            Cena::Shared => v.extend(baixa(s, &sc.shg)),
            Cena::Experts => {
                v.extend(baixa(s, &sc.dn8));
                v.extend(baixa(s, &sc.acc_a));
            }
            Cena::GdnProj => {
                v.extend(baixa(s, &sc.t_qkv));
                v.extend(baixa(s, &sc.t_z));
                v.extend(baixa(s, &sc.t_al));
                v.extend(baixa(s, &sc.t_be));
                v.extend(baixa(s, &sc.sa));
            }
            Cena::Gdn => {
                v.extend(baixa(s, &sc.sa));
                v.extend(baixa(s, &sc.gn));
                v.extend(baixa(s, &self.conjs[0].ssm));
                v.extend(baixa(s, &self.conjs[0].conv_st));
            }
            Cena::Cauda => {
                v.extend(baixa(s, &sc.out));
                v.extend(baixa(s, &sc.acc_a));
                v.extend(baixa(s, &sc.shg));
                v.extend(baixa(s, &sc.dn8));
            }
            Cena::Token => {
                v.extend(baixa(s, &sc.out));
                v.extend(baixa(s, &sc.sa));
                for c in &self.conjs {
                    v.extend(baixa(s, &c.ssm));
                    v.extend(baixa(s, &c.conv_st));
                    v.extend(baixa(s, &c.kc));
                    v.extend(baixa(s, &c.vc));
                }
            }
        }
        v
    }

    /// Leitura barata de finitude depois de uma repetição (saída principal e, nos cenários com estado, o estado da primeira camada).
    fn finito(&self, cena: Cena) -> bool {
        let s = &self.s;
        let sc = &self.scr;
        let ok = |t: &Tensor<f32>| baixa(s, t).iter().all(|x| x.is_finite());
        match cena {
            Cena::Alfabeta => ok(&sc.t_al) && ok(&sc.t_be),
            Cena::Norma => ok(&sc.xn),
            Cena::Roteador => ok(&sc.logits),
            Cena::Porta => ok(&sc.porta),
            Cena::Shared => ok(&sc.shg),
            Cena::Experts => ok(&sc.acc_a),
            Cena::GdnProj => ok(&sc.sa) && ok(&sc.t_qkv),
            Cena::Gdn => ok(&sc.sa) && ok(&self.conjs[0].ssm),
            Cena::Cauda => ok(&sc.out),
            Cena::Token => ok(&sc.out) && ok(&sc.sa) && self.conjs.iter().all(|c| ok(&c.ssm)),
        }
    }
}

fn confere_ambiente() {
    // o microbench chama os kernels direto: nenhuma chave de motor pode estar no ambiente (o roteiro as remove; a trava é dupla)
    for k in ["LASTRO_GEMV", "LASTRO_GEMV_EXPERT", "LASTRO_EXPERTS_GRADE", "LASTRO_RASCUNHO", "LASTRO_CACHE", "LASTRO_CACHE_FIOS", "LASTRO_LANC"] {
        if std::env::var_os(k).is_some() {
            sem_prova(&format!("{k} não pode estar definida no microbench (ele chama os kernels direto)"));
        }
    }
}

fn estagio(estagio: &str, cenas: &[Cena]) {
    let Some((dev, s)) = sessao() else { return };
    let gguf = std::env::var_os("GROOT_GGUF").map(PathBuf::from).filter(|p| p.is_file()).unwrap_or_else(|| sem_prova("GROOT_GGUF ausente ou inválida"));
    let prefixo = std::env::var("LASTRO_G16_MICRO_SAIDA").unwrap_or_else(|_| sem_prova("LASTRO_G16_MICRO_SAIDA ausente"));
    confere_ambiente();
    let mut out = Saida::abre(&prefixo);
    let c = ConjuntoGguf::abrir(&gguf).unwrap_or_else(|e| sem_prova(&format!("abrir o Groot: {e}")));
    let cu = dev.cu_device();
    use cuda_core::sys::*;
    let l2 = atributo(cu, CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE) as usize;
    let sms = atributo(cu, CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT);
    if l2 == 0 {
        sem_prova("consulta de L2 inválida");
    }
    out.resumo("_placa", "nome", dev.name().unwrap_or_else(|_| "desconhecido".into()));
    out.resumo("_placa", "sms", sms);
    out.resumo("_placa", "l2_bytes", l2);
    out.resumo("_placa", "reps", REPS);
    out.resumo("_placa", "descarte", DESCARTE);
    out.resumo("_placa", "estagio", estagio);
    let (mut b, n_conj, copias) = Banco::novo(&s, &c, l2);
    out.resumo("_plano", "conjuntos_de_pesos", n_conj);
    out.resumo("_plano", "copias_anel_slots", copias);
    out.resumo("_plano", "tabelas", b.n_tab);
    out.resumo("_plano", "slot_bytes", b.slots_bytes);

    // aquecimento (JIT dos kernels fora da captura e fora da medida): UMA unidade de cada cenário em `a`
    for &cena in cenas {
        b.reinicia();
        b.executa(cena, Modo::A, 1).unwrap_or_else(|e| sem_prova(&format!("aquecimento {}: {e}", cena.nome())));
        b.espera();
    }
    // grafos: só os cenários que têm o modo `g`
    let mut segs: Vec<Seg> = Vec::new();
    for &cena in cenas {
        let ps: &[Seg] = match cena {
            Cena::Gdn => &[Seg::S1],
            Cena::Cauda => &[Seg::S3],
            Cena::Token => &[Seg::S1, Seg::S2, Seg::S3],
            _ => &[],
        };
        for p in ps {
            if !segs.contains(p) {
                segs.push(*p);
            }
        }
    }
    let mut grafo_ok = false;
    if !segs.is_empty() {
        b.reinicia();
        match b.prepara_grafos(&segs) {
            Ok(()) => {
                grafo_ok = true;
                out.resumo("grafo", "disponivel", 1);
                let g = b.grafos.as_ref().unwrap();
                out.resumo("grafo", "nos_s1_kernels", g.nos[0].0);
                out.resumo("grafo", "nos_s1_copias", g.nos[0].1);
                out.resumo("grafo", "nos_s2_kernels", g.nos[1].0);
                out.resumo("grafo", "nos_s3_kernels", g.nos[2].0);
                out.resumo("grafo", "grafos_capturados", g.s1.len() + g.s2.len() + g.s3.len());
                println!("GRAFO-DISPONIVEL: {} grafos capturados", g.s1.len() + g.s2.len() + g.s3.len());
            }
            Err(m) => {
                let m = m.replace(['\n', '\t'], " ");
                println!("GRAFO-INDISPONIVEL: {m}");
                out.resumo("grafo", "disponivel", 0);
                out.resumo("grafo", "motivo", m);
                // a stream pode ter ficado em estado estranho depois de uma captura que falhou
                b.espera();
            }
        }
    }
    let ev = Eventos::novo();
    for &cena in cenas {
        let nome = cena.nome();
        let n = cena.n_unid();
        let mut modos = vec![Modo::B, Modo::A];
        if cena.tem_grafo() && grafo_ok {
            modos.push(Modo::G);
        }
        out.resumo(nome, "n_unid", n);
        out.resumo(nome, "kernels_por_unid_esperado", cena.kernels_por_unid());
        out.resumo(nome, "copias_por_unid_esperado", cena.copias_por_unid());
        out.resumo(nome, "bytes_por_unid", cena.bytes_por_unid());
        // equivalência: UMA unidade a partir do estado de partida em cada modo
        // falha de LANCAMENTO do replay de G (em qualquer das tres fases): espera, registra o motivo e tira G do cenario; B e A seguem
        // (um contexto CUDA pegajoso continua derrubando tudo: a promessa e so a de erro recuperavel no lancamento)
        let modos_todos = modos.clone();
        let mut falha_g: Option<String> = None;
        let mut obs: Vec<(Modo, Vec<f32>)> = Vec::new();
        for &m in &modos_todos {
            b.reinicia();
            let r = b.executa(cena, m, 1);
            b.espera();
            if let Err(e) = r {
                if m == Modo::G {
                    falha_g = Some(format!("replay: {e}").replace(['\n', '\t'], " "));
                    modos.retain(|&x| x != Modo::G);
                    continue;
                }
                sem_prova(&format!("{nome} {}: {e}", m.nome()));
            }
            obs.push((m, b.observa(cena)));
        }
        if obs[0].1.iter().any(|x| !x.is_finite()) {
            reprova(&format!("{nome}: valor não finito na saída do modo b"));
        }
        for (m, o) in &obs[1..] {
            let pos = posicoes_diferentes(o, &obs[0].1);
            out.resumo(nome, &format!("pos_diferentes_b_{}", m.nome()), pos);
            out.resumo(nome, &format!("igual_b_{}", m.nome()), (pos == 0) as u8);
            println!("IGUAL-BIT-A-BIT {nome} b/{}: {}", m.nome(), if pos == 0 { "sim".to_string() } else { format!("NAO ({pos} posicoes)") });
        }
        out.resumo(nome, "observacao_floats", obs[0].1.len());
        // contadores por modo (uma execução de n unidades, a partir do estado de partida)
        for m in modos.clone() {
            b.reinicia();
            let a0 = cont();
            let r = b.executa(cena, m, n);
            b.espera();
            if let Err(e) = r {
                if m == Modo::G {
                    falha_g = Some(format!("replay: {e}").replace(['\n', '\t'], " "));
                    modos.retain(|&x| x != Modo::G);
                    continue;
                }
                sem_prova(&format!("{nome} {}: {e}", m.nome()));
            }
            let d = menos(cont(), a0);
            out.resumo(nome, &format!("kernels_diretos_por_unid_{}", m.nome()), d.kd as f64 / n as f64);
            out.resumo(nome, &format!("copias_diretas_por_unid_{}", m.nome()), d.cd as f64 / n as f64);
            if m == Modo::G {
                out.resumo(nome, "replays_por_unid_g", d.rp as f64 / n as f64);
            }
            if d.kg != 0 || d.cg != 0 {
                sem_prova(&format!("{nome} {}: contador de gravação mudou fora da captura", m.nome()));
            }
        }
        // repetições: rodada 0 descartada, ordem dos modos rotacionada a cada rodada
        let mut linhas: Vec<(Modo, String)> = Vec::new();
        let mut us: Vec<(Modo, Vec<f64>)> = modos_todos.iter().map(|&m| (m, Vec::new())).collect();
        let mut evs: Vec<(Modo, Vec<f64>)> = modos_todos.iter().map(|&m| (m, Vec::new())).collect();
        b.reinicia();
        for rodada in 0..(DESCARTE + REPS) {
            for (ordem, m) in ordem_modos(rodada, &modos_todos).into_iter().enumerate() {
                if m == Modo::G && falha_g.is_some() {
                    continue;
                }
                let t = Instant::now();
                if m != Modo::B {
                    ev.grava_a(&s);
                }
                let r = b.executa(cena, m, n);
                let evms = if r.is_ok() && m != Modo::B { Some(ev.fecha_ms(&s)) } else { None };
                b.espera();
                let tempo_ms = t.elapsed().as_secs_f64() * 1e3;
                if let Err(e) = r {
                    if m == Modo::G {
                        falha_g = Some(format!("replay: {e}").replace(['\n', '\t'], " "));
                        continue;
                    }
                    sem_prova(&format!("{nome} {}: {e}", m.nome()));
                }
                if !b.finito(cena) {
                    reprova(&format!("{nome} {}: valor não finito depois da rodada {rodada}", m.nome()));
                }
                linhas.push((m, linha_tsv(nome, m, rodada, ordem, n, tempo_ms, evms)));
                if rodada >= DESCARTE {
                    us.iter_mut().find(|(x, _)| *x == m).unwrap().1.push(tempo_ms * 1e3 / n as f64);
                    if let Some(e) = evms {
                        evs.iter_mut().find(|(x, _)| *x == m).unwrap().1.push(e * 1e3 / n as f64);
                    }
                }
            }
        }
        if let Some(m) = &falha_g {
            println!("GRAFO-INDISPONIVEL: {nome}: {m}");
            out.resumo(nome, "grafo_falha_no_replay", m);
            b.espera();
        }
        for (m, l) in &linhas {
            if *m == Modo::G && falha_g.is_some() {
                continue;
            }
            writeln!(out.tsv, "{l}").unwrap();
        }
        out.tsv.flush().unwrap();
        for (m, v) in &us {
            if *m == Modo::G && falha_g.is_some() {
                continue;
            }
            let mn = m.nome();
            out.resumo(nome, &format!("{mn}_reps_medidas"), v.len());
            out.resumo(nome, &format!("{mn}_us_unid_mediana"), format!("{:.4}", mediana(v)));
            out.resumo(nome, &format!("{mn}_us_unid_min"), format!("{:.4}", v.iter().cloned().fold(f64::INFINITY, f64::min)));
            out.resumo(nome, &format!("{mn}_us_unid_max"), format!("{:.4}", v.iter().cloned().fold(0.0, f64::max)));
            out.resumo(nome, &format!("{mn}_dispersao"), format!("{:.5}", dispersao(v)));
        }
        println!("ok {nome}: {n} unidades por repetição, modos {:?}", modos.iter().map(|m| m.nome()).collect::<Vec<_>>());
    }
    drop(ev);
    out.resumo("_geral", "estagio_concluido", 1);
    println!("VEREDITO: PASSA (medida válida: harness, finitude e repetições completas; a equivalência bit a bit e a regra de decisão são do analisador)");
}

#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1 (janela controlada)"]
fn gpu_g16_isolados() {
    estagio("isolados", &[Cena::Alfabeta, Cena::Norma, Cena::Roteador, Cena::Porta, Cena::Shared, Cena::Experts, Cena::GdnProj]);
}

#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1 (janela controlada)"]
fn gpu_g16_gdn() {
    estagio("gdn", &[Cena::Gdn]);
}

#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1 (janela controlada)"]
fn gpu_g16_cauda() {
    estagio("cauda", &[Cena::Cauda]);
}

#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1 (janela controlada)"]
fn gpu_g16_token() {
    estagio("token", &[Cena::Token]);
}
