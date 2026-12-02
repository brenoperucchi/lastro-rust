//! G4c: o bloco MoE do Qwen3.5 (`qwen35moe`, Groot) na GPU, em F32 nas ativações: roteador, top-k, normalização dos pesos, os `k` experts
//! (gate/up/down Q8_0 vindos dos slots do [`CacheExperts`] do G3b, kernel Q8_0 do G1g), SwiGLU, soma ponderada, shared expert com porta
//! sigmoide e a soma final. Plano e critério: `qual-runs/G4C-MOE-GPU-20261115/`.
//!
//! # Divisão entre GPU e host (decisão do G4c)
//! - GPU: os logits do roteador (produto F32 `[n_expert, n_embd] x [n_embd]`), os produtos Q8_0 dos experts e do shared expert, `silu * up`,
//!   a soma ponderada, a porta do shared expert (`sigmoid(dot(gate_inp_shexp, x))`) e a soma final.
//! - Host: softmax dos logits, top-k (empate: o menor índice) e normalização dos pesos ([`decide`]), em F32, com as MESMAS contas de
//!   `qwen35.rs` (cópias locais, provadas bit a bit contra o CPU no teste). O host precisa dos ids de qualquer jeito para pedir os experts ao
//!   cache; assim o top-k é uma função determinística dos logits e a única diferença possível entre CPU e GPU na escolha dos experts vem dos
//!   logits (o critério mede isso à parte, com a regra do quase-empate do G2a).
//!
//! # Cache
//! [`com_lote`] pede o lote ao cache, confere cada entrada com [`CacheExperts::valida`], roda o trabalho e SEMPRE libera o lote, também no
//! erro (se o cache recusar a liberação o lote volta dentro do erro, [`ErroMoeGpu::LiberarFalhou`]). Os experts são acumulados na ordem do
//! top-k (a ordem do CPU); a entrada de cada expert é achada por `Entrada::expert()` (o lote lista os acertos primeiro).
//!
//! # Segurança
//! Os kernels usam `unchecked_accesses`; as formas de tudo que eles tocam são fixadas na construção ([`DimsMoe::valida`]) e os buffers e
//! pesos são campos PRIVADOS. [`Roteamento`] só se constrói por [`decide`] e é conferido de novo em [`MoeGpu::bloco`]. Divisões dos kernels são
//! `/` (IEEE), nunca `true_div`. Aritmética de tamanhos com `checked_*`. A ordem das somas da GPU não é fixada; o critério mede o efeito.
//!
//! # Fora do escopo
//! Velocidade (cada lançamento espera a stream), sobreposição de cópia com cálculo, desempenho do cache, prefill em lote, integração ao
//! motor (G4d/G4e).
#![allow(unsafe_code)]
use crate::cache_experts::{CacheExperts, Dispositivo, DispositivoCuda, ErroCache, Lote};
use crate::cache_sim::Fase;
use crate::encadeia::{Lanc, Lanca, EsperaStream, Pendencia};
use crate::gemv_despacho::gemv_q8_sel_l;
use crate::gemv_despacho::gemv_q8_expert_sel;
use crate::q8_gpu::{LayoutExpert, Mat};
use cuda_core::Stream;
use crate::perfil_g6::{Op as OpPerfil, SyncOp};
use cutile::prelude::*;
use cutile::tensor::{PartitionMut, Reshape};
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

/// Colunas por passo do produto do roteador (o kernel percorre `n_embd / ROUTER_BK` fatias).
pub const ROUTER_BK: usize = 256;
/// Linhas por bloco do produto do roteador.
pub const ROUTER_BM: usize = 8;

#[cutile::module]
pub mod moe_kernels {
    use cutile::core::*;

    /// `y[r] = sum_c W[r][c] * x[c]` em F32, `BM` linhas por bloco, colunas em `NK` fatias de `BK`. A soma por pista é sequencial nas fatias e a
    /// redução das `BK` pistas é a do compilador (a ordem não é fixada).
    #[cutile::entry(unchecked_accesses = true)]
    unsafe fn moe_router<const BM: i32, const BK: i32, const NK: i32>(y: &mut Tensor<f32, { [BM] }>, w: &Tensor<f32, { [-1, -1] }>, x: &Tensor<f32, { [-1] }>) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let pw = w.partition(const_shape![BM, BK]);
        let px = x.partition(const_shape![BK]);
        let mut acc: Tile<f32, { [BM, BK] }> = constant(0.0f32, const_shape![BM, BK]);
        for j in 0i32..NK {
            let tw: Tile<f32, { [BM, BK] }> = pw.load([pid.0, j]);
            let tx: Tile<f32, { [BK] }> = px.load([j]);
            let tx: Tile<f32, { [1, BK] }> = tx.reshape(const_shape![1, BK]);
            acc = acc + tw * tx.broadcast(const_shape![BM, BK]);
        }
        let r: Tile<f32, { [BM] }> = reduce_sum(acc, 1i32);
        y.store(r.reshape(const_shape![BM]));
    }

    /// `out = silu(g) * u` com `silu(x) = x / (1 + exp(-x))` (divisão IEEE).
    #[cutile::entry(unchecked_accesses = true)]
    unsafe fn moe_silu_mul<const N: i32>(out: &mut Tensor<f32, { [N] }>, g: &Tensor<f32, { [-1] }>, u: &Tensor<f32, { [-1] }>) {
        let tg: Tile<f32, { [N] }> = g.partition(const_shape![N]).load([0i32]);
        let tu: Tile<f32, { [N] }> = u.partition(const_shape![N]).load([0i32]);
        let one: Tile<f32, { [N] }> = constant(1.0f32, const_shape![N]);
        out.store((tg / (one + exp(negf(tg)))) * tu);
    }

    /// `out = a + dn * w` (a soma ponderada de um expert; `w` é o peso normalizado do expert).
    #[cutile::entry(unchecked_accesses = true)]
    unsafe fn moe_acc<const N: i32>(out: &mut Tensor<f32, { [N] }>, a: &Tensor<f32, { [-1] }>, dn: &Tensor<f32, { [-1] }>, w: f32) {
        let ta: Tile<f32, { [N] }> = a.partition(const_shape![N]).load([0i32]);
        let td: Tile<f32, { [N] }> = dn.partition(const_shape![N]).load([0i32]);
        out.store(ta + td * w.broadcast(const_shape![N]));
    }

    /// `out = sh * sigmoid(p)` com `p` o escalar de `porta` (tensor de um elemento): a porta do shared expert.
    #[cutile::entry(unchecked_accesses = true)]
    unsafe fn moe_porta<const N: i32>(out: &mut Tensor<f32, { [N] }>, sh: &Tensor<f32, { [-1] }>, porta: &Tensor<f32, { [-1] }>) {
        let ts: Tile<f32, { [N] }> = sh.partition(const_shape![N]).load([0i32]);
        let p: Tile<f32, { [1] }> = porta.partition(const_shape![1]).load([0i32]);
        let p: f32 = tile_to_scalar(p.reshape(const_shape![]));
        let pb: Tile<f32, { [N] }> = p.broadcast(const_shape![N]);
        let one: Tile<f32, { [N] }> = constant(1.0f32, const_shape![N]);
        out.store(ts * (one / (one + exp(negf(pb)))));
    }

    /// `out = a + b`.
    #[cutile::entry(unchecked_accesses = true)]
    unsafe fn moe_soma<const N: i32>(out: &mut Tensor<f32, { [N] }>, a: &Tensor<f32, { [-1] }>, b: &Tensor<f32, { [-1] }>) {
        let ta: Tile<f32, { [N] }> = a.partition(const_shape![N]).load([0i32]);
        let tb: Tile<f32, { [N] }> = b.partition(const_shape![N]).load([0i32]);
        out.store(ta + tb);
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Erros

/// Erro do módulo: forma recusada no host, falha do cutile/CUDA, erro do cache ou liberação recusada (o lote volta no erro).
#[derive(Debug)]
pub enum ErroMoeGpu {
    Forma(String),
    Cuda(String),
    Cache(ErroCache),
    /// O cache recusou `liberar`; o lote é devolvido para o chamador levá-lo ao cache dono. `anterior` é o erro do trabalho, se houve.
    LiberarFalhou { erro: ErroCache, lote: Lote, anterior: Option<String> },
}

impl std::fmt::Display for ErroMoeGpu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ErroMoeGpu::Forma(m) => write!(f, "moe_gpu: {m}"),
            ErroMoeGpu::Cuda(e) => write!(f, "moe_gpu: {e}"),
            ErroMoeGpu::Cache(e) => write!(f, "moe_gpu: {e}"),
            ErroMoeGpu::LiberarFalhou { erro, anterior, .. } => write!(f, "moe_gpu: o cache recusou liberar o lote ({erro}); erro anterior: {anterior:?}"),
        }
    }
}

impl std::error::Error for ErroMoeGpu {}

fn cuda<E: std::fmt::Debug>(e: E) -> ErroMoeGpu {
    ErroMoeGpu::Cuda(format!("{e:?}"))
}

fn forma(m: impl Into<String>) -> ErroMoeGpu {
    ErroMoeGpu::Forma(m.into())
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Dimensões

/// Dimensões do bloco MoE (lidas do GGUF pelo chamador; Groot: 2048, 128 experts, 8 usados, 512 por expert).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DimsMoe {
    pub n_embd: usize,
    pub n_expert: usize,
    pub n_usados: usize,
    pub n_ff_exp: usize,
    pub n_ff_shexp: usize,
}

impl DimsMoe {
    /// Confere o que os kernels e o host supõem; erro (nunca pânico) se não vale.
    pub fn valida(&self) -> Result<(), ErroMoeGpu> {
        let p2 = |v: usize| v > 0 && v.is_power_of_two();
        if !p2(self.n_embd) || !p2(self.n_ff_exp) || !p2(self.n_ff_shexp) {
            return Err(forma(format!("n_embd {}, n_ff_exp {} e n_ff_shexp {} precisam ser potências de dois (o tile do kernel)", self.n_embd, self.n_ff_exp, self.n_ff_shexp)));
        }
        if self.n_embd < ROUTER_BK || self.n_embd % ROUTER_BK != 0 || self.n_ff_exp % 32 != 0 || self.n_ff_shexp % 32 != 0 || self.n_embd % 32 != 0 {
            return Err(forma(format!("n_embd {} precisa ser múltiplo de {ROUTER_BK}; n_ff_* múltiplos de 32 (blocos Q8_0)", self.n_embd)));
        }
        if self.n_expert == 0 || self.n_expert % ROUTER_BM != 0 {
            return Err(forma(format!("n_expert {} precisa ser múltiplo de {ROUTER_BM}", self.n_expert)));
        }
        if self.n_usados == 0 || self.n_usados > self.n_expert {
            return Err(forma(format!("n_usados {} fora de 1..={}", self.n_usados, self.n_expert)));
        }
        if self.n_expert > (1 << 20) || self.n_embd > (1 << 20) || self.n_ff_exp > (1 << 20) || self.n_ff_shexp > (1 << 20) {
            return Err(forma("dimensão grande demais (limite 2^20)"));
        }
        self.bytes_pesos().ok_or_else(|| forma("bytes dos pesos transbordam"))?;
        Ok(())
    }

    /// `(bytes do roteador F32, bytes da porta F32, bytes de gate/up do shared, bytes do down do shared)`; `None` se transborda.
    fn bytes_pesos(&self) -> Option<(usize, usize, usize, usize)> {
        let router = self.n_expert.checked_mul(self.n_embd)?.checked_mul(4)?;
        let porta = self.n_embd.checked_mul(4)?;
        let gu = self.n_ff_shexp.checked_mul(self.n_embd / 32)?.checked_mul(34)?;
        let dn = self.n_embd.checked_mul(self.n_ff_shexp / 32)?.checked_mul(34)?;
        // as matrizes do shared expert passam pelo kernel Q8_0 com índices de byte `i32`
        if gu > i32::MAX as usize || dn > i32::MAX as usize {
            return None;
        }
        Some((router, porta, gu, dn))
    }

    /// Layout do slot de um expert (`gate`, `up`, `down` contíguos).
    pub fn layout(&self) -> LayoutExpert {
        LayoutExpert { hidden: self.n_embd, inter: self.n_ff_exp }
    }

    /// Bytes de VRAM dos pesos de UMA camada que o módulo guarda (roteador, porta e as três matrizes do shared expert).
    pub fn bytes_vram_pesos(&self) -> Option<usize> {
        let (r, p, gu, dn) = self.bytes_pesos()?;
        r.checked_add(p)?.checked_add(gu.checked_mul(2)?)?.checked_add(dn)
    }

    /// Bytes de VRAM do rascunho (todos os tensores F32 de [`MoeRascunho`]).
    pub fn bytes_rascunho(&self) -> Option<usize> {
        let (e, f, s) = (self.n_embd, self.n_ff_exp, self.n_ff_shexp);
        // x, logits, g, u, h, dn, (G13: gu8 = 16 f, h8 = 8 f, dn8 = 8 e, zero = e), acc_a, acc_b, sg, su, sh, shd, porta, shg, out
        let ne = crate::experts_grade::N_EXPERTS_GRADE;
        let soma = [e, self.n_expert, f, f, f, e, 2 * ne * f, ne * f, ne * e, e, e, e, s, s, s, e, 1, e, e].iter().try_fold(0usize, |a, &v| a.checked_add(v))?;
        // unidade A: a tabela fixa de endereços (24 `i64` = 192 bytes) soma à conta dos tensores F32
        soma.checked_mul(4)?.checked_add(8 * 3 * ne)
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Decisão do roteador no host (as contas de `qwen35.rs::ffn_impl`, fora do modo emulado)

/// Probabilidades, ids e pesos normalizados de um token.
#[derive(Clone, Debug)]
pub struct Roteamento {
    probs: Vec<f32>,
    ids: Vec<usize>,
    pesos: Vec<f32>,
}

impl Roteamento {
    /// Softmax dos logits, `[n_expert]`.
    pub fn probs(&self) -> &[f32] {
        &self.probs
    }
    /// Os `n_usados` experts escolhidos, em ordem decrescente de probabilidade (empate: o menor índice primeiro).
    pub fn ids(&self) -> &[usize] {
        &self.ids
    }
    /// Pesos normalizados, um por id.
    pub fn pesos(&self) -> &[f32] {
        &self.pesos
    }
}

/// Cópia local de `qwen35.rs::softmax`: máximo, `exp(x - max)`, soma em f64, inverso em f64 convertido para f32.
fn softmax(x: &mut [f32]) {
    let mx = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut soma = 0f64;
    for v in x.iter_mut() {
        *v = (*v - mx).exp();
        soma += *v as f64;
    }
    let inv = (1.0 / soma) as f32;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

/// Dos logits do roteador (`[n_expert]`, finitos) ao top-`n_usados`: softmax, ordenação decrescente com desempate pelo menor índice, soma dos
/// pesos em F32 (mínimo `6,103515625e-5`) e divisão IEEE.
pub fn decide(logits: &[f32], n_usados: usize) -> Result<Roteamento, ErroMoeGpu> {
    if logits.is_empty() || n_usados == 0 || n_usados > logits.len() {
        return Err(forma(format!("decide: {} logits e {n_usados} usados", logits.len())));
    }
    if let Some(i) = logits.iter().position(|v| !v.is_finite()) {
        return Err(forma(format!("decide: logit não finito no índice {i}")));
    }
    let mut probs = logits.to_vec();
    softmax(&mut probs);
    if let Some(i) = probs.iter().position(|v| !v.is_finite()) {
        return Err(forma(format!("decide: probabilidade não finita no índice {i}")));
    }
    let mut ordem: Vec<usize> = (0..probs.len()).collect();
    ordem.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
    let ids: Vec<usize> = ordem[..n_usados].to_vec();
    let mut pesos: Vec<f32> = ids.iter().map(|&i| probs[i]).collect();
    let soma = pesos.iter().sum::<f32>().max(6.103515625e-5);
    pesos.iter_mut().for_each(|p| *p /= soma);
    Ok(Roteamento { probs, ids, pesos })
}

// SÓ TESTE: gancho de falha dentro do segmento S3 encadeado (ver `segmento_experts`).
static FALHA_SEGMENTO: AtomicBool = AtomicBool::new(false);
static INJECAO_PENDENTE: AtomicBool = AtomicBool::new(false);
static INJECAO_LOTE: AtomicUsize = AtomicUsize::new(0);
static INJECOES: AtomicU64 = AtomicU64::new(0);

/// SÓ TESTE: arma (ou desarma) uma falha no PRÓXIMO segmento S3 encadeado, logo depois de os experts serem lançados `Async` (kernels pendentes, lote aberto).
#[doc(hidden)]
pub fn injeta_falha_no_segmento(arma: bool) {
    FALHA_SEGMENTO.store(arma, Ordering::SeqCst);
}

/// SÓ TESTE: `(injeções ocorridas, a pendência estava marcada na injeção, entradas do lote aberto na injeção)`.
#[doc(hidden)]
pub fn estado_da_injecao() -> (u64, bool, usize) {
    (INJECOES.load(Ordering::SeqCst), INJECAO_PENDENTE.load(Ordering::SeqCst), INJECAO_LOTE.load(Ordering::SeqCst))
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Cache: pedir, conferir, trabalhar, liberar sempre

/// Pede `experts` da `camada` ao cache, confere as entradas, roda `trabalho` e libera o lote em QUALQUER saída (sucesso ou erro do trabalho).
/// O `trabalho` tem de ter esperado todos os lançamentos que leem o lote antes de devolver (o `liberar` do cache é só contabilidade no host).
/// Um panic do `trabalho` não é capturado (o lote ficaria preso; os kernels deste módulo não entram em pânico).
pub fn com_lote<D: Dispositivo, R>(
    cache: &mut CacheExperts<D>,
    camada: usize,
    experts: &[usize],
    fase: Fase,
    geracao: u64,
    trabalho: impl FnOnce(&Lote) -> Result<R, ErroMoeGpu>,
) -> Result<R, ErroMoeGpu> {
    let lote = {
        let _perfil = crate::perfil_g6::cache(crate::perfil_g6::Op::CachePedir);
        cache.pedir(camada, experts, fase, geracao).map_err(ErroMoeGpu::Cache)?
    };
    if crate::perfil_g6::modo() != crate::perfil_g6::Modo::Desligado {
        let (mut h, mut m, mut b) = (0u64, 0u64, 0u64);
        for e in lote.entradas() {
            if e.acerto() {
                h += 1;
            } else if matches!(e.onde(), crate::cache_experts::Onde::Pouso { .. }) {
                b += 1;
            } else {
                m += 1;
            }
        }
        crate::perfil_g6::conta_lote(camada, h, m, b, (m + b) * cache.fonte().bytes_expert(camada));
    }
    let r = if lote.entradas().len() != experts.len() || lote.entradas().iter().any(|e| !cache.valida(e)) {
        Err(forma("o lote devolvido pelo cache não bate com o pedido ou tem entrada inválida"))
    } else {
        trabalho(&lote)
    };
    let _perfil_liberar = crate::perfil_g6::cache(crate::perfil_g6::Op::CacheLiberar);
    match cache.liberar(lote) {
        Ok(()) => r,
        Err((erro, lote)) => Err(ErroMoeGpu::LiberarFalhou { erro, lote, anterior: r.err().map(|e| e.to_string()) }),
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// GPU

fn sobe(s: &Arc<Stream>, v: &[f32], dims: &[usize]) -> Result<Tensor<f32>, ErroMoeGpu> {
    let t = api::copy_host_vec_to_device(&Arc::new(v.to_vec())).sync_op(s, OpPerfil::Sobe).map_err(cuda)?;
    if dims.len() == 1 {
        Ok(t)
    } else {
        t.reshape(dims).map_err(cuda)
    }
}

/// A chave `LASTRO_RASCUNHO` vigente é `fixo` (unidade A)? Valor inválido da variável é erro (nunca vira `ref` em silêncio).
fn fixo_ativo() -> Result<bool, ErroMoeGpu> {
    crate::rascunho_fixo::fixo().map_err(ErroMoeGpu::Cuda)
}

fn baixa(s: &Arc<Stream>, t: &Tensor<f32>, n: usize) -> Result<Vec<f32>, ErroMoeGpu> {
    let total: usize = t.shape().iter().map(|&v| v as usize).product();
    if n == 0 {
        return Ok(Vec::new());
    }
    if n > total {
        return Err(forma(format!("leitura de {n} floats de um tensor de {total}")));
    }
    if fixo_ativo()? {
        return crate::rascunho_fixo::baixa_direta(s, t, n).map_err(ErroMoeGpu::Cuda);
    }
    let tmp = api::zeros::<f32>(&[n]).sync_op(s, OpPerfil::Aloca).map_err(cuda)?;
    // SAFETY: `tmp` tem `n` floats e `t` tem `total >= n`; a cópia é na mesma stream e o `sync_on` abaixo espera.
    unsafe { cuda_core::memcpy_dtod_async::<f32>(tmp.device_pointer().cu_deviceptr() as u64, t.device_pointer().cu_deviceptr() as u64, n, s).map_err(cuda)? };
    api::copy_device_to_host_vec(&Arc::new(tmp)).sync_op(s, OpPerfil::Baixa).map_err(cuda)
}

fn zeros(s: &Arc<Stream>, n: usize) -> Result<Tensor<f32>, ErroMoeGpu> {
    api::zeros::<f32>(&[n]).sync_op(s, OpPerfil::Aloca).map_err(cuda)
}

fn finito(v: &[f32]) -> bool {
    v.iter().all(|x| x.is_finite())
}

/// Pesos de uma camada MoE no layout do GGUF: roteador `[n_expert][n_embd]` (F32), porta do shared expert `[n_embd]` (F32) e as três matrizes
/// Q8_0 do shared expert (gate e up `n_ff_shexp` linhas de `n_embd`, down `n_embd` linhas de `n_ff_shexp`).
pub struct PesosMoe<'a> {
    pub router: &'a [f32],
    pub gate_inp_shexp: &'a [f32],
    pub gate_shexp: &'a [u8],
    pub up_shexp: &'a [u8],
    pub down_shexp: &'a [u8],
}

/// Saídas de um token (cópias no host).
#[derive(Clone, Debug)]
pub struct SaidasMoe {
    /// Soma ponderada dos experts (`lastro.ffn_moe_out`).
    pub moe_out: Vec<f32>,
    /// Shared expert vezes a porta (`ffn_shexp_gated`).
    pub shexp_gated: Vec<f32>,
    /// `moe_out + shexp_gated` (`ffn_out`).
    pub ffn_out: Vec<f32>,
}

/// R3: os kernels do roteamento na GPU e os buffers que eles escrevem (um por motor, no rascunho compartilhado).
struct R3Scratch {
    route: crate::route_gpu::RouteKernel,
    gather: crate::resident::GatherKernel,
    probs: Tensor<f32>,
    ids: Tensor<u32>,
    weights: Tensor<f32>,
    bad_route: Tensor<u32>,
    bad_gather: Tensor<u32>,
}

/// Rascunho dos lançamentos (um por motor, compartilhável entre as camadas: cada passo o usa e termina antes do próximo). Campos privados.
pub struct MoeRascunho {
    x: Tensor<f32>,
    logits: Tensor<f32>,
    g: Tensor<f32>,
    u: Tensor<f32>,
    h: Tensor<f32>,
    dn: Tensor<f32>,
    // G13: buffers do caminho agrupado (`LASTRO_EXPERTS_GRADE=grade`): gate||up dos 8 experts, h dos 8, down dos 8 e um tensor de zeros (entrada da acumulação)
    gu8: Tensor<f32>,
    h8: Tensor<f32>,
    dn8: Tensor<f32>,
    zero: Tensor<f32>,
    acc_a: Tensor<f32>,
    acc_b: Tensor<f32>,
    sg: Tensor<f32>,
    su: Tensor<f32>,
    sh: Tensor<f32>,
    shd: Tensor<f32>,
    porta: Tensor<f32>,
    shg: Tensor<f32>,
    out: Tensor<f32>,
    /// Unidade A (`LASTRO_RASCUNHO=fixo`): a tabela de endereços dos 8 experts (24 `i64`, 192 bytes) fixa no device e o espelho no host que a alimenta.
    tab_d: Tensor<i64>,
    tab_h: [i64; 3 * crate::experts_grade::N_EXPERTS_GRADE],
    r3: Option<R3Scratch>,
    d: DimsMoe,
}

impl MoeRascunho {
    pub fn novo(s: &Arc<Stream>, d: DimsMoe) -> Result<Self, ErroMoeGpu> {
        d.valida()?;
        let (e, f, sx) = (d.n_embd, d.n_ff_exp, d.n_ff_shexp);
        Ok(Self {
            x: zeros(s, e)?,
            logits: zeros(s, d.n_expert)?,
            g: zeros(s, f)?,
            u: zeros(s, f)?,
            h: zeros(s, f)?,
            dn: zeros(s, e)?,
            gu8: zeros(s, 2 * crate::experts_grade::N_EXPERTS_GRADE * f)?,
            h8: zeros(s, crate::experts_grade::N_EXPERTS_GRADE * f)?,
            dn8: zeros(s, crate::experts_grade::N_EXPERTS_GRADE * e)?,
            zero: zeros(s, e)?,
            acc_a: zeros(s, e)?,
            acc_b: zeros(s, e)?,
            sg: zeros(s, sx)?,
            su: zeros(s, sx)?,
            sh: zeros(s, sx)?,
            shd: zeros(s, e)?,
            porta: zeros(s, 1)?,
            shg: zeros(s, e)?,
            out: zeros(s, e)?,
            tab_d: api::zeros::<i64>(&[3 * crate::experts_grade::N_EXPERTS_GRADE]).sync_op(s, OpPerfil::Aloca).map_err(cuda)?,
            tab_h: [0; 3 * crate::experts_grade::N_EXPERTS_GRADE],
            r3: None,
            d,
        })
    }
}

impl MoeRascunho {
    /// R3: carrega `route_topk` e `gather_addrs` e aloca os buffers do roteamento na GPU. Idempotente.
    pub fn enable_resident(&mut self, s: &Arc<Stream>) -> Result<(), ErroMoeGpu> {
        if self.r3.is_some() {
            return Ok(());
        }
        let k = crate::experts_grade::N_EXPERTS_GRADE;
        let zu = |n: usize| api::zeros::<u32>(&[n]).sync_op(s, OpPerfil::Aloca).map_err(cuda);
        self.r3 = Some(R3Scratch {
            route: crate::route_gpu::RouteKernel::load().map_err(ErroMoeGpu::Cuda)?,
            gather: crate::resident::GatherKernel::load().map_err(ErroMoeGpu::Cuda)?,
            probs: zeros(s, self.d.n_expert)?,
            ids: zu(k)?,
            weights: zeros(s, k)?,
            bad_route: zu(1)?,
            bad_gather: zu(1)?,
        });
        Ok(())
    }
}

/// Uma camada MoE na GPU: o roteador, a porta e o shared expert (os experts vêm do cache). Campos privados.
pub struct MoeGpu {
    d: DimsMoe,
    camada: usize,
    router: Tensor<f32>,
    porta_w: Tensor<f32>,
    gate_sh: Tensor<u8>,
    up_sh: Tensor<u8>,
    down_sh: Tensor<u8>,
    /// R3: (id do cache, tabela desta camada de `layer_table`), de `enable_resident`.
    res: Option<(u64, Tensor<i64>)>,
}

impl MoeGpu {
    /// Sobe os pesos da camada `camada` (o índice que o cache usa para os experts desta camada).
    pub fn novo(s: &Arc<Stream>, d: DimsMoe, camada: usize, w: &PesosMoe) -> Result<Self, ErroMoeGpu> {
        d.valida()?;
        let (_, _, gu, dn) = d.bytes_pesos().ok_or_else(|| forma("bytes dos pesos transbordam"))?;
        let rtam = d.n_expert.checked_mul(d.n_embd).ok_or_else(|| forma("roteador transborda"))?;
        if w.router.len() != rtam || w.gate_inp_shexp.len() != d.n_embd {
            return Err(forma(format!("roteador com {} valores (esperado {rtam}) ou porta com {} (esperado {})", w.router.len(), w.gate_inp_shexp.len(), d.n_embd)));
        }
        if !finito(w.router) || !finito(w.gate_inp_shexp) {
            return Err(forma("peso do roteador ou da porta não finito"));
        }
        for (nome, b, esp) in [("gate_shexp", w.gate_shexp, gu), ("up_shexp", w.up_shexp, gu), ("down_shexp", w.down_shexp, dn)] {
            if b.len() != esp {
                return Err(forma(format!("{nome} com {} bytes, esperado {esp}", b.len())));
            }
        }
        let bytes = |b: &[u8]| api::copy_host_vec_to_device(&Arc::new(b.to_vec())).sync_op(s, OpPerfil::Sobe).map_err(cuda);
        Ok(Self {
            d,
            camada,
            router: sobe(s, w.router, &[d.n_expert, d.n_embd])?,
            porta_w: sobe(s, w.gate_inp_shexp, &[1, d.n_embd])?,
            gate_sh: bytes(w.gate_shexp)?,
            up_sh: bytes(w.up_shexp)?,
            down_sh: bytes(w.down_shexp)?,
            res: None,
        })
    }

    pub fn dims(&self) -> DimsMoe {
        self.d
    }

    pub fn camada(&self) -> usize {
        self.camada
    }

    /// R3: sobe a tabela desta camada, montada de `CacheExperts::address_table` (`addresses`). `cache_id` = `CacheExperts::instance_id` desse cache.
    pub fn enable_resident(&mut self, s: &Arc<Stream>, addresses: &[u64], cache_id: u64) -> Result<(), ErroMoeGpu> {
        let t = crate::resident::layer_table(addresses, self.camada, self.d.n_expert, self.d.layout()).map_err(ErroMoeGpu::Cuda)?;
        let td = api::copy_host_vec_to_device(&Arc::new(t)).sync_op(s, OpPerfil::Sobe).map_err(cuda)?;
        self.res = Some((cache_id, td));
        Ok(())
    }

    fn confere_x(&self, scr: &MoeRascunho, xn: &[f32]) -> Result<(), ErroMoeGpu> {
        if scr.d != self.d {
            return Err(forma("rascunho de outras dimensões"));
        }
        if xn.len() != self.d.n_embd {
            return Err(forma(format!("entrada com {} valores, esperado {}", xn.len(), self.d.n_embd)));
        }
        if !finito(xn) {
            return Err(forma("entrada não finita"));
        }
        Ok(())
    }

    /// Logits do roteador (`[n_expert]`) do `xn` (a entrada já normalizada por `attn_post_norm`).
    pub fn logits(&self, s: &Arc<Stream>, scr: &mut MoeRascunho, xn: &[f32]) -> Result<Vec<f32>, ErroMoeGpu> {
        self.logits_l(s, Lanc::Sync, scr, xn)
    }

    /// [`Self::logits`] com o modo de lançamento (G16 etapa 4): em `Async` (só com `LASTRO_RASCUNHO=fixo`, conferido pelo chamador) a subida de `xn` é
    /// ENFILEIRADA e o roteador é lançado sem esperar; a descida dos logits espera a stream (e `xn` vive até lá). Um erro espera a stream antes de soltar.
    pub fn logits_l(&self, s: &Arc<Stream>, lanc: Lanc, scr: &mut MoeRascunho, xn: &[f32]) -> Result<Vec<f32>, ErroMoeGpu> {
        self.confere_x(scr, xn)?;
        let d = self.d;
        let _perfil = crate::perfil_g6::escopo(crate::perfil_g6::Comp::Roteador);
        let mut pend = Pendencia::nova(EsperaStream(s));
        if lanc == Lanc::Async {
            if !fixo_ativo()? {
                return Err(forma("LASTRO_ENCADEIA=on exige LASTRO_RASCUNHO=fixo"));
            }
            pend.lancou();
            // SAFETY: `xn` (parâmetro) vive e não é escrito até a descida dos logits abaixo, que espera a stream; `scr.x` tem `n_embd` floats (conferido).
            unsafe { crate::rascunho_fixo::enfileira_em(s, &mut scr.x, xn).map_err(ErroMoeGpu::Cuda)? };
        } else if fixo_ativo()? {
            crate::rascunho_fixo::sobe_em(s, &mut scr.x, xn).map_err(ErroMoeGpu::Cuda)?;
        } else {
            scr.x = sobe(s, xn, &[d.n_embd])?;
        }
        let gen = vec![ROUTER_BM.to_string(), ROUTER_BK.to_string(), (d.n_embd / ROUTER_BK).to_string()];
        // SAFETY: `unchecked_accesses`; `router` é `[n_expert, n_embd]` (fixado em `novo`), `x` tem `n_embd`, `logits` tem `n_expert` (múltiplo de
        // `ROUTER_BM`, `n_embd` múltiplo de `ROUTER_BK`: `valida`); campos privados; o lançamento espera a stream.
        unsafe {
            moe_kernels::moe_router((&mut scr.logits).partition([ROUTER_BM]), &self.router, &scr.x).generics(gen).lanca(s, lanc, OpPerfil::Kernel).map_err(cuda)?;
        }
        let r = baixa(s, &scr.logits, d.n_expert);
        // a descida esperou a stream (ou falhou: o Drop da pendência espera)
        if r.is_ok() {
            pend.esperou();
        }
        r
    }

    /// Roteador completo de um token: logits na GPU, depois [`decide`] no host.
    pub fn roteia(&self, s: &Arc<Stream>, scr: &mut MoeRascunho, xn: &[f32]) -> Result<Roteamento, ErroMoeGpu> {
        self.roteia_l(s, Lanc::Sync, scr, xn)
    }

    /// [`Self::roteia`] com o modo de lançamento ([`Self::logits_l`]).
    pub fn roteia_l(&self, s: &Arc<Stream>, lanc: Lanc, scr: &mut MoeRascunho, xn: &[f32]) -> Result<Roteamento, ErroMoeGpu> {
        let l = self.logits_l(s, lanc, scr, xn)?;
        crate::perfil_seg::marca(crate::perfil_seg::Seg::Roteador);
        let _perfil_cpu = crate::perfil_g6::cpu(crate::perfil_g6::Comp::Roteador);
        decide(&l, self.d.n_usados)
    }

    /// Os experts do roteamento (pelo cache), o shared expert, a porta e a soma, para o `xn` (enviado ao rascunho de novo a cada chamada).
    /// Cada lançamento espera a stream. O lote do cache é liberado em qualquer saída.
    /// Só aceita o cache com o dispositivo CUDA REAL: os endereços dos slots vão para kernels `unsafe` que não conferem limites, e um
    /// backend simulado (`Dispositivo` é um trait seguro) devolveria endereços que não são de device (achado P1 da revisão 226).
    ///
    /// ```compile_fail
    /// use moe_rt::cache_experts::{CacheExperts, Dispositivo, ErroCache};
    /// use moe_rt::cache_sim::Fase;
    /// use moe_rt::moe_gpu::{MoeGpu, MoeRascunho};
    /// struct Falso;
    /// impl Dispositivo for Falso {
    ///     fn alocar(&mut self, _: u64) -> Result<u64, ErroCache> { Ok(0) }
    ///     fn staging_bytes(&self) -> u64 { 0 }
    ///     fn copiar_para_device(&mut self, _: u64, _: &[&[u8]]) -> Result<(), ErroCache> { Ok(()) }
    ///     fn sincronizar(&mut self) -> Result<(), ErroCache> { Ok(()) }
    ///     fn ler_device(&mut self, _: u64, _: &mut [u8]) -> Result<(), ErroCache> { Ok(()) }
    /// }
    /// fn f(g: &MoeGpu, s: &std::sync::Arc<cuda_core::Stream>, r: &mut MoeRascunho, c: &mut CacheExperts<Falso>, x: &[f32]) {
    ///     let _ = g.passo(s, r, c, x, Fase::Decode, 0);
    /// }
    /// ```
    ///
    /// O mesmo cache com o backend simulado continua aceito por [`com_lote`] (a prova de que o erro acima vem do tipo do dispositivo):
    ///
    /// ```no_run
    /// use moe_rt::cache_experts::{CacheExperts, Dispositivo, ErroCache};
    /// use moe_rt::cache_sim::Fase;
    /// use moe_rt::moe_gpu::com_lote;
    /// struct Falso;
    /// impl Dispositivo for Falso {
    ///     fn alocar(&mut self, _: u64) -> Result<u64, ErroCache> { Ok(0) }
    ///     fn staging_bytes(&self) -> u64 { 0 }
    ///     fn copiar_para_device(&mut self, _: u64, _: &[&[u8]]) -> Result<(), ErroCache> { Ok(()) }
    ///     fn sincronizar(&mut self) -> Result<(), ErroCache> { Ok(()) }
    ///     fn ler_device(&mut self, _: u64, _: &mut [u8]) -> Result<(), ErroCache> { Ok(()) }
    /// }
    /// fn f(c: &mut CacheExperts<Falso>) {
    ///     let _ = com_lote(c, 0, &[0], Fase::Decode, 0, |_| Ok(()));
    /// }
    /// ```
    #[allow(clippy::too_many_arguments)]
    pub fn bloco(&self, s: &Arc<Stream>, scr: &mut MoeRascunho, cache: &mut CacheExperts<DispositivoCuda>, xn: &[f32], rot: &Roteamento, fase: Fase, geracao: u64) -> Result<SaidasMoe, ErroMoeGpu> {
        self.bloco_com(s, scr, cache, xn, rot, fase, geracao, false, Lanc::Sync)
    }

    /// [`Self::bloco`]; `x_no_device` = o roteador acabou de subir este mesmo `xn` para `scr.x` (só `passo`), e com `LASTRO_RASCUNHO=fixo` a subida não é repetida.
    #[allow(clippy::too_many_arguments)]
    fn bloco_com(&self, s: &Arc<Stream>, scr: &mut MoeRascunho, cache: &mut CacheExperts<DispositivoCuda>, xn: &[f32], rot: &Roteamento, fase: Fase, geracao: u64, x_no_device: bool, lanc: Lanc) -> Result<SaidasMoe, ErroMoeGpu> {
        self.confere_x(scr, xn)?;
        let d = self.d;
        if rot.ids.len() != d.n_usados || rot.pesos.len() != d.n_usados || !finito(&rot.pesos) {
            return Err(forma("roteamento com tamanho errado ou pesos não finitos"));
        }
        let mut vistos = BTreeSet::new();
        if rot.ids.iter().any(|&e| e >= d.n_expert || !vistos.insert(e)) {
            return Err(forma("roteamento com expert fora do intervalo ou repetido"));
        }
        let fonte = cache.fonte().clone();
        if self.camada >= fonte.n_camadas() || fonte.n_experts() != d.n_expert || fonte.layout(self.camada) != d.layout() {
            return Err(forma(format!("o cache não bate com a camada {} (experts, layout ou camadas)", self.camada)));
        }
        if lanc == Lanc::Async {
            // G16 etapa 4: o segmento dos experts até as descidas num só trecho, TODO dentro do lote (a espera precede o `liberar`)
            return self.bloco_encadeado(s, scr, cache, rot, fase, geracao, d.layout(), x_no_device);
        }
        let perfil_exp = crate::perfil_g6::escopo(crate::perfil_g6::Comp::Experts);
        let lay = d.layout();
        let fx = fixo_ativo()?;
        if fx {
            if !x_no_device {
                crate::rascunho_fixo::sobe_em(s, &mut scr.x, xn).map_err(ErroMoeGpu::Cuda)?;
            }
            // o caminho agrupado escreve TODO o `acc_a` (`moe_acc_grade`: out = zero + ...): não precisa de acumulador novo; o laço por expert acumula em ping-pong
            // a partir de zeros e continua com o tensor novo
            if self.caminho(lay)? != crate::experts_grade::ChaveGrade::Grade {
                scr.acc_a = zeros(s, d.n_embd)?;
            }
        } else {
            scr.x = sobe(s, xn, &[d.n_embd])?;
            scr.acc_a = zeros(s, d.n_embd)?;
        }
        let camada = self.camada;
        let r = com_lote(cache, camada, &rot.ids, fase, geracao, |lote| {
            let r = self.experts(s, scr, lote, rot, lay, Lanc::Sync, false);
            if r.is_err() {
                // SAFETY: só espera a stream; lançamentos pendentes não podem ler o slot depois do `liberar`.
                let _ = unsafe { s.synchronize() };
            }
            r
        });
        if r.is_err() {
            // SAFETY: idem; também cobre o erro do próprio pedido.
            let _ = unsafe { s.synchronize() };
        }
        r?;
        drop(perfil_exp);
        let r = self.shared(s, scr, Lanc::Sync, false);
        if r.is_err() {
            // SAFETY: só espera a stream.
            let _ = unsafe { s.synchronize() };
        }
        r?;
        let n = d.n_embd;
        let _perfil_soma = crate::perfil_g6::escopo(crate::perfil_g6::Comp::MoeSoma);
        // SAFETY: `unchecked_accesses`; `out`, `acc_a` e `shg` têm `n_embd` floats (rascunho validado), N = `n_embd` potência de dois; espera a stream.
        let r = unsafe { moe_kernels::moe_soma((&mut scr.out).partition([n]), &scr.acc_a, &scr.shg).generics(vec![n.to_string()]).lanca(s, Lanc::Sync, OpPerfil::Kernel).map_err(cuda) };
        r?;
        if fx {
            // as três descidas viram três cópias e UMA espera
            let mut v = crate::rascunho_fixo::baixa_varias(s, &[(&scr.acc_a, n), (&scr.shg, n), (&scr.out, n)]).map_err(ErroMoeGpu::Cuda)?.into_iter();
            let (moe_out, shexp_gated, ffn_out) = (v.next(), v.next(), v.next());
            return match (moe_out, shexp_gated, ffn_out) {
                (Some(moe_out), Some(shexp_gated), Some(ffn_out)) => Ok(SaidasMoe { moe_out, shexp_gated, ffn_out }),
                _ => Err(forma("baixa_varias devolveu menos de três vetores")),
            };
        }
        Ok(SaidasMoe { moe_out: baixa(s, &scr.acc_a, n)?, shexp_gated: baixa(s, &scr.shg, n)?, ffn_out: baixa(s, &scr.out, n)? })
    }

    /// Roteador e bloco de um token (o caminho real). Devolve o roteamento junto das saídas.
    #[allow(clippy::too_many_arguments)]
    pub fn passo(&self, s: &Arc<Stream>, scr: &mut MoeRascunho, cache: &mut CacheExperts<DispositivoCuda>, xn: &[f32], fase: Fase, geracao: u64) -> Result<(Roteamento, SaidasMoe), ErroMoeGpu> {
        self.passo_l(s, Lanc::Sync, scr, cache, xn, fase, geracao)
    }

    /// [`Self::passo`] com o modo de lançamento do passo (G16 etapa 4, lido UMA vez por `CamadaGpu`): `Async` encadeia o roteador e o bloco, esperando só nas
    /// descidas (logits do roteador e `baixa_varias` do fim do bloco). `Sync` é o passo de sempre.
    #[allow(clippy::too_many_arguments)]
    pub fn passo_l(&self, s: &Arc<Stream>, lanc: Lanc, scr: &mut MoeRascunho, cache: &mut CacheExperts<DispositivoCuda>, xn: &[f32], fase: Fase, geracao: u64) -> Result<(Roteamento, SaidasMoe), ErroMoeGpu> {
        let chave = crate::rascunho_fixo::chave().map_err(ErroMoeGpu::Cuda)?;
        crate::rascunho_fixo::conta(chave);
        if crate::resident::key().map_err(ErroMoeGpu::Cuda)? == crate::resident::ResidentKey::On {
            if lanc != Lanc::Async {
                return Err(forma("LASTRO_R3=on exige LASTRO_ENCADEIA=on"));
            }
            return self.passo_resident(s, scr, cache, xn);
        }
        let rot = self.roteia_l(s, lanc, scr, xn)?;
        crate::perfil_seg::marca(crate::perfil_seg::Seg::TopK);
        let out = self.bloco_com(s, scr, cache, xn, &rot, fase, geracao, true, lanc)?;
        Ok((rot, out))
    }

    /// R3 (`LASTRO_R3=on`, só no passo encadeado): roteador, `route_topk`, `gather_addrs`, experts com os pesos do device, shared e soma, tudo enfileirado
    /// na stream, e UMA espera no fim (a descida das saídas, das probabilidades, dos pesos, dos ids e dos dois `bad`). O host não lê os logits nem pede lote
    /// ao cache: a tabela da camada (de `enable_resident`) vale porque o cache está em residência total (sem falta não há despejo), conferido pelo id.
    fn passo_resident(&self, s: &Arc<Stream>, scr: &mut MoeRascunho, cache: &CacheExperts<DispositivoCuda>, xn: &[f32]) -> Result<(Roteamento, SaidasMoe), ErroMoeGpu> {
        use crate::experts_grade as g;
        self.confere_x(scr, xn)?;
        let d = self.d;
        let n = d.n_embd;
        let Some((cache_id, table)) = &self.res else {
            return Err(forma("LASTRO_R3=on sem enable_resident nesta camada"));
        };
        if *cache_id != cache.instance_id() {
            return Err(forma("LASTRO_R3=on: a tabela desta camada é de outro cache"));
        }
        if scr.r3.is_none() {
            return Err(forma("LASTRO_R3=on sem enable_resident no rascunho"));
        }
        if !fixo_ativo()? || !self.usa_grade()? || d.n_usados != g::N_EXPERTS_GRADE {
            return Err(forma("LASTRO_R3=on exige LASTRO_RASCUNHO=fixo, o caminho dos experts grade e 8 experts"));
        }
        let fuse = crate::s3_fuse::decide_segment().map_err(ErroMoeGpu::Cuda)?;
        let lay = d.layout();
        let gen = vec![ROUTER_BM.to_string(), ROUTER_BK.to_string(), (n / ROUTER_BK).to_string()];
        // declarada ANTES do primeiro lançamento: um `?` daqui até a descida espera a stream no Drop
        let mut pend = Pendencia::nova(EsperaStream(s));
        pend.lancou();
        // SAFETY (todos os lançamentos até a descida): `xn` (parâmetro), os campos do rascunho e a tabela em `self` vivem até a descida no fim, que espera a
        // stream (ou até o Drop da pendência, num erro); formas fixadas na construção e conferidas por cada lançador; `table` vem de `layer_table` sobre o
        // `address_table` de um cache em residência total (conferido pelo id), então os 24 endereços escritos pelo `gather_addrs` são de slots que não mudam.
        unsafe {
            crate::rascunho_fixo::enfileira_em(s, &mut scr.x, xn).map_err(ErroMoeGpu::Cuda)?;
            moe_kernels::moe_router((&mut scr.logits).partition([ROUTER_BM]), &self.router, &scr.x).generics(gen).lanca(s, Lanc::Async, OpPerfil::Kernel).map_err(cuda)?;
            let r3 = scr.r3.as_mut().ok_or_else(|| forma("LASTRO_R3=on sem enable_resident no rascunho"))?;
            r3.route.launch(s, &scr.logits, g::N_EXPERTS_GRADE, &mut r3.probs, &mut r3.ids, &mut r3.weights, &mut r3.bad_route).map_err(ErroMoeGpu::Cuda)?;
            r3.gather.launch(s, table, &r3.ids, d.n_expert, &mut scr.tab_d, &mut r3.bad_gather).map_err(ErroMoeGpu::Cuda)?;
            g::lanca_experts_to_down(s, Lanc::Async, lay, &scr.tab_d, &scr.x, &mut scr.gu8, &mut scr.h8, &mut scr.dn8).map_err(|e| ErroMoeGpu::Cuda(e.to_string()))?;
        }
        self.shared(s, scr, Lanc::Async, fuse)?;
        // SAFETY: idem; `weights` vive no rascunho até a descida.
        unsafe {
            let r3 = scr.r3.as_ref().ok_or_else(|| forma("LASTRO_R3=on sem enable_resident no rascunho"))?;
            if fuse {
                g::tail_fused_dev(s, Lanc::Async, &mut scr.acc_a, &mut scr.shg, &mut scr.out, &scr.zero, &scr.dn8, &scr.shd, &scr.porta, &r3.weights, n).map_err(|e| ErroMoeGpu::Cuda(e.to_string()))?;
                crate::s3_fuse::count_call();
            } else {
                g::acc_grade_dev(s, Lanc::Async, &mut scr.acc_a, &scr.zero, &scr.dn8, &r3.weights, n).map_err(|e| ErroMoeGpu::Cuda(e.to_string()))?;
                moe_kernels::moe_soma((&mut scr.out).partition([n]), &scr.acc_a, &scr.shg).generics(vec![n.to_string()]).lanca(s, Lanc::Async, OpPerfil::Kernel).map_err(cuda)?;
            }
        }
        let r3 = scr.r3.as_ref().ok_or_else(|| forma("LASTRO_R3=on sem enable_resident no rascunho"))?;
        let (fv, uv) = crate::rascunho_fixo::baixa_f32_u32(
            s,
            &[(&scr.acc_a, n), (&scr.shg, n), (&scr.out, n), (&r3.probs, d.n_expert), (&r3.weights, g::N_EXPERTS_GRADE)],
            &[(&r3.ids, g::N_EXPERTS_GRADE), (&r3.bad_route, 1), (&r3.bad_gather, 1)],
        )
        .map_err(ErroMoeGpu::Cuda)?;
        pend.esperou();
        crate::resident::count_call();
        let mut fv = fv.into_iter();
        let (Some(moe_out), Some(shexp_gated), Some(ffn_out), Some(probs), Some(pesos)) = (fv.next(), fv.next(), fv.next(), fv.next(), fv.next()) else {
            return Err(forma("R3: descida incompleta (f32)"));
        };
        let [ids_u, bad_r, bad_g] = &uv[..] else {
            return Err(forma("R3: descida incompleta (u32)"));
        };
        if bad_r[0] != 0 {
            return Err(forma("R3: logit não finito no roteador (route_topk)"));
        }
        if bad_g[0] != 0 {
            return Err(forma("R3: id fora do intervalo no gather_addrs"));
        }
        let ids: Vec<usize> = ids_u.iter().map(|&i| i as usize).collect();
        Ok((Roteamento { probs, ids, pesos }, SaidasMoe { moe_out, shexp_gated, ffn_out }))
    }

    /// O caminho efetivo dos experts é o `grade`? (pré-requisito de `LASTRO_ENCADEIA=on`; chave inválida é erro).
    pub fn usa_grade(&self) -> Result<bool, ErroMoeGpu> {
        Ok(self.caminho(self.d.layout())? == crate::experts_grade::ChaveGrade::Grade)
    }

    /// G16 etapa 4 (`LASTRO_ENCADEIA=on`): o bloco inteiro depois do roteador, encadeado. Dentro do `com_lote`: tabela enfileirada, 4 fases dos experts, 6 do shared,
    /// `moe_soma` e `baixa_varias` (a ÚNICA espera). O `liberar` do cache vem depois dela (invariante 1) e, num erro, depois da espera da [`Pendencia`] e da
    /// espera explícita. Exige `LASTRO_RASCUNHO=fixo`, `x` já no device (o roteador o subiu) e o caminho `grade`.
    #[allow(clippy::too_many_arguments)]
    fn bloco_encadeado(&self, s: &Arc<Stream>, scr: &mut MoeRascunho, cache: &mut CacheExperts<DispositivoCuda>, rot: &Roteamento, fase: Fase, geracao: u64, lay: LayoutExpert, x_no_device: bool) -> Result<SaidasMoe, ErroMoeGpu> {
        if !x_no_device || !fixo_ativo()? || !self.usa_grade()? {
            return Err(forma("LASTRO_ENCADEIA=on exige LASTRO_RASCUNHO=fixo, o caminho dos experts grade e x já no device"));
        }
        let n = self.d.n_embd;
        com_lote(cache, self.camada, &rot.ids, fase, geracao, |lote| {
            crate::perfil_seg::marca(crate::perfil_seg::Seg::CacheH2d);
            // declarada DEPOIS de tudo que o segmento usa e ANTES do primeiro lançamento: um `?` no meio espera a stream antes de o lote ser liberado
            let mut pend = Pendencia::nova(EsperaStream(s));
            pend.lancou();
            let _release_guard = crate::event_profile::release_guard();
            let r = self.segmento_experts(s, scr, lote, rot, lay, n, &mut pend);
            crate::event_profile::release();
            // erro: espera a stream (lançamentos pendentes não podem ler o slot depois do `liberar`, que o `com_lote` faz ao sair) e limpa a pendência
            crate::encadeia::fecha_segmento(r, &mut pend)
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn segmento_experts(&self, s: &Arc<Stream>, scr: &mut MoeRascunho, lote: &Lote, rot: &Roteamento, lay: LayoutExpert, n: usize, pend: &mut Pendencia<EsperaStream<'_>>) -> Result<SaidasMoe, ErroMoeGpu> {
        // G16 S3 fusion (F2): the key is read ONCE for the whole segment (and the events are refused here, before anything is queued); the three phases use this decision
        let fuse = crate::s3_fuse::decide_segment().map_err(ErroMoeGpu::Cuda)?;
        crate::event_profile::open_layer();
        self.experts(s, scr, lote, rot, lay, Lanc::Async, fuse)?;
        // SÓ TESTE: falha injetada com os kernels dos experts PENDENTES lendo os slots do lote aberto (o teste de GPU confere a espera antes do `liberar`)
        if FALHA_SEGMENTO.load(Ordering::SeqCst) && FALHA_SEGMENTO.swap(false, Ordering::SeqCst) {
            INJECAO_PENDENTE.store(pend.pendente(), Ordering::SeqCst);
            INJECAO_LOTE.store(lote.entradas().len(), Ordering::SeqCst);
            INJECOES.fetch_add(1, Ordering::SeqCst);
            return Err(forma("falha injetada no segmento S3 (so teste)"));
        }
        self.shared(s, scr, Lanc::Async, fuse)?;
        if fuse {
            // G16 S3 fusion (F2): acc + porta + soma in ONE launch (the experts and the shared skipped their own tail kernels above)
            self.tail_fused(s, scr, rot, n)?;
        } else {
            crate::event_profile::before(s, crate::event_profile::Stage::Sum);
            // SAFETY: `unchecked_accesses`; `out`, `acc_a` e `shg` têm `n_embd` floats (rascunho validado), N = `n_embd` potência de dois; `Async`: os campos vivem no rascunho
            // até a `baixa_varias` abaixo, que espera a stream.
            unsafe { moe_kernels::moe_soma((&mut scr.out).partition([n]), &scr.acc_a, &scr.shg).generics(vec![n.to_string()]).lanca(s, Lanc::Async, OpPerfil::Kernel).map_err(cuda)? };
            crate::event_profile::after(s, crate::event_profile::Stage::Sum);
        }
        crate::event_profile::descent_start();
        let mut v = crate::rascunho_fixo::baixa_varias(s, &[(&scr.acc_a, n), (&scr.shg, n), (&scr.out, n)]).map_err(ErroMoeGpu::Cuda)?.into_iter();
        crate::event_profile::descent_end();
        pend.esperou();
        crate::event_profile::close_layer();
        crate::perfil_seg::marca(crate::perfil_seg::Seg::S3);
        match (v.next(), v.next(), v.next()) {
            (Some(moe_out), Some(shexp_gated), Some(ffn_out)) => Ok(SaidasMoe { moe_out, shexp_gated, ffn_out }),
            _ => Err(forma("baixa_varias devolveu menos de três vetores")),
        }
    }

    /// Os `n_usados` experts do roteamento, pela chave `LASTRO_EXPERTS_GRADE` (G13): `grade` (padrão) = os 8 experts em 4 grades
    /// ([`Self::experts_grade`]); `ref` = o laço por expert [`Self::experts_ref`]. No padrão IMPLÍCITO, experts em `v1`, `n_usados != 8` ou forma não suportada pelo grade ([`crate::experts_grade::forma_suportada`]) caem no `ref`
    /// ([`crate::experts_grade::caminho_efetivo`]); `grade` explícito nesses casos é erro. Chave inválida é erro. O resultado fica em `acc_a` nos dois caminhos.
    fn experts(&self, s: &Arc<Stream>, scr: &mut MoeRascunho, lote: &Lote, rot: &Roteamento, lay: LayoutExpert, lanc: Lanc, fuse: bool) -> Result<(), ErroMoeGpu> {
        match self.caminho(lay)? {
            crate::experts_grade::ChaveGrade::Ref => {
                if lanc == Lanc::Async {
                    return Err(forma("LASTRO_ENCADEIA=on exige o caminho dos experts grade (o laço por expert não é encadeado)"));
                }
                crate::experts_grade::conta_ref();
                self.experts_ref(s, scr, lote, rot, lay)
            }
            crate::experts_grade::ChaveGrade::Grade => {
                crate::experts_grade::conta_grade();
                self.experts_grade(s, scr, lote, rot, lay, lanc, fuse)
            }
        }
    }

    /// O caminho dos experts que `experts()` segue (a chave `LASTRO_EXPERTS_GRADE` e a regra de queda do padrão implícito).
    fn caminho(&self, lay: LayoutExpert) -> Result<crate::experts_grade::ChaveGrade, ErroMoeGpu> {
        let (chave, explicita) = crate::experts_grade::chave_grade_e_explicita().map_err(|e| ErroMoeGpu::Cuda(e.to_string()))?;
        let v2a = crate::gemv_despacho::chave_expert().map_err(|e| ErroMoeGpu::Cuda(e.to_string()))? == crate::gemv_despacho::ChaveExpert::V2a;
        let forma_ok = crate::experts_grade::forma_suportada(lay);
        Ok(crate::experts_grade::caminho_efetivo(chave, explicita, v2a, self.d.n_usados, forma_ok))
    }

    /// G13: os 8 experts em 4 lançamentos (gate+up, silu, down, acumulação ponderada) com a tabela de endereços dos slots (ver `experts_grade`). Exige os
    /// experts em `v2a` (o `ea`) e `n_usados == 8`; qualquer outro caso é erro (nunca cai para o laço em silêncio).
    fn experts_grade(&self, s: &Arc<Stream>, scr: &mut MoeRascunho, lote: &Lote, rot: &Roteamento, lay: LayoutExpert, lanc: Lanc, fuse: bool) -> Result<(), ErroMoeGpu> {
        use crate::experts_grade as g;
        let d = self.d;
        if d.n_usados != g::N_EXPERTS_GRADE || rot.ids.len() != g::N_EXPERTS_GRADE {
            return Err(forma(format!("LASTRO_EXPERTS_GRADE=grade exige {} experts por token (n_usados {})", g::N_EXPERTS_GRADE, d.n_usados)));
        }
        if crate::gemv_despacho::chave_expert().map_err(|e| ErroMoeGpu::Cuda(e.to_string()))? != crate::gemv_despacho::ChaveExpert::V2a {
            return Err(forma("LASTRO_EXPERTS_GRADE=grade exige LASTRO_GEMV_EXPERT=v2a (o kernel agrupado é o ea)"));
        }
        let mut fatias = Vec::with_capacity(g::N_EXPERTS_GRADE);
        for &e in rot.ids.iter() {
            let ent = lote.entradas().iter().find(|en| en.expert() == e).ok_or_else(|| forma(format!("o lote não tem o expert {e}")))?;
            if ent.camada() != self.camada || ent.addr() % 2 != 0 {
                return Err(forma(format!("entrada do expert {e}: camada {} ou endereço {:#x} inválidos", ent.camada(), ent.addr())));
            }
            fatias.push(ent.addr());
        }
        let fx = fixo_ativo()?;
        if lanc == Lanc::Async && !fx {
            return Err(forma("LASTRO_ENCADEIA=on exige LASTRO_RASCUNHO=fixo (a tabela dos experts precisa do buffer fixo)"));
        }
        let tab_local;
        let tab_d: &Tensor<i64> = if fx {
            // unidade A: a tabela é escrita no espelho fixo e a cópia para o buffer fixo do device é ENFILEIRADA, sem espera própria: o primeiro lançamento do
            // agrupamento espera a stream (`Lanc::Sync`), e o espelho no host só é reescrito na próxima camada, depois dessa espera
            g::escreve_tabela(&mut scr.tab_h, &fatias, lay).map_err(|e| ErroMoeGpu::Cuda(e.to_string()))?;
            // SAFETY: `scr.tab_h` vive no rascunho (campo do `&mut scr`) até depois da espera do primeiro lançamento abaixo (`lanca_experts` com `Lanc::Sync`);
            // um erro antes dessa espera passa por `bloco`, que espera a stream no caminho de erro; `tab_d` tem 24 entradas como o espelho (conferido).
            unsafe { crate::rascunho_fixo::enfileira_em(s, &mut scr.tab_d, &scr.tab_h).map_err(ErroMoeGpu::Cuda)? };
            &scr.tab_d
        } else {
            let tab = g::tabela_enderecos(&fatias, lay).map_err(|e| ErroMoeGpu::Cuda(e.to_string()))?;
            tab_local = api::copy_host_vec_to_device(&Arc::new(tab)).sync_op(s, OpPerfil::Sobe).map_err(cuda)?;
            &tab_local
        };
        let w: [f32; g::N_EXPERTS_GRADE] = std::array::from_fn(|i| rot.pesos[i]);
        // SAFETY: cada slot tem os bytes de um expert inteiro (`bytes_expert`, layout conferido em `bloco`), a entrada foi validada por `com_lote` e fica em uso até o
        // `liberar` que vem DEPOIS de o trabalho esperar a stream (cada fase espera: `Lanc::Sync`); `tab_d` vive até o fim desta função, depois da última espera;
        // formas dos tensores fixadas na construção do rascunho e conferidas de novo em cada fase.
        unsafe {
            if lanc == Lanc::Async && fuse {
                // G16 S3 fusion (F2): the weighted sum is done by the fused tail of the segment
                g::lanca_experts_to_down(s, lanc, lay, tab_d, &scr.x, &mut scr.gu8, &mut scr.h8, &mut scr.dn8).map_err(|e| ErroMoeGpu::Cuda(e.to_string()))?;
            } else {
                g::lanca_experts(s, lanc, lay, tab_d, &scr.x, &mut scr.gu8, &mut scr.h8, &mut scr.dn8, &scr.zero, &mut scr.acc_a, &w).map_err(|e| ErroMoeGpu::Cuda(e.to_string()))?;
            }
        }
        Ok(())
    }

    /// Os `n_usados` experts, na ordem do top-k, acumulando em `acc_a` (ping-pong com `acc_b`): o laço por expert (o comportamento anterior à G13).
    fn experts_ref(&self, s: &Arc<Stream>, scr: &mut MoeRascunho, lote: &Lote, rot: &Roteamento, lay: LayoutExpert) -> Result<(), ErroMoeGpu> {
        let d = self.d;
        let (n, f) = (d.n_embd, d.n_ff_exp);
        for (slot, &e) in rot.ids.iter().enumerate() {
            let ent = lote.entradas().iter().find(|en| en.expert() == e).ok_or_else(|| forma(format!("o lote não tem o expert {e}")))?;
            if ent.camada() != self.camada || ent.addr() % 2 != 0 {
                return Err(forma(format!("entrada do expert {e}: camada {} ou endereço {:#x} inválidos", ent.camada(), ent.addr())));
            }
            // SAFETY (todos os lançamentos): o slot tem os bytes de um expert inteiro (`bytes_expert`, layout conferido em `bloco`), a entrada foi
            // validada por `com_lote` e fica em uso até o `liberar` que vem DEPOIS de o trabalho esperar a stream; formas dos tensores fixadas na
            // construção; `unchecked_accesses`: tamanhos de tile potências de dois e múltiplos conferidos em `valida`.
            unsafe {
                gemv_q8_expert_sel(s, ent.addr(), lay, 0, Mat::Gate, &scr.x, &mut scr.g).map_err(|e| ErroMoeGpu::Cuda(e.to_string()))?;
                gemv_q8_expert_sel(s, ent.addr(), lay, 0, Mat::Up, &scr.x, &mut scr.u).map_err(|e| ErroMoeGpu::Cuda(e.to_string()))?;
                moe_kernels::moe_silu_mul((&mut scr.h).partition([f]), &scr.g, &scr.u).generics(vec![f.to_string()]).sync_op(s, OpPerfil::Kernel).map_err(cuda)?;
                gemv_q8_expert_sel(s, ent.addr(), lay, 0, Mat::Down, &scr.h, &mut scr.dn).map_err(|e| ErroMoeGpu::Cuda(e.to_string()))?;
                moe_kernels::moe_acc((&mut scr.acc_b).partition([n]), &scr.acc_a, &scr.dn, rot.pesos[slot]).generics(vec![n.to_string()]).sync_op(s, OpPerfil::Kernel).map_err(cuda)?;
            }
            std::mem::swap(&mut scr.acc_a, &mut scr.acc_b);
        }
        Ok(())
    }

    /// Shared expert com a porta: `shg = down(silu(gate x) * up x) * sigmoid(dot(porta, x))`.
    fn shared(&self, s: &Arc<Stream>, scr: &mut MoeRascunho, lanc: Lanc, fuse: bool) -> Result<(), ErroMoeGpu> {
        let _perfil = crate::perfil_g6::escopo(crate::perfil_g6::Comp::Shared);
        let d = self.d;
        let (n, sx) = (d.n_embd, d.n_ff_shexp);
        let addr = |t: &Tensor<u8>| t.device_pointer().cu_deviceptr() as u64;
        let gen = vec![ROUTER_BM.to_string(), ROUTER_BK.to_string(), (n / ROUTER_BK).to_string()];
        // SAFETY: as três matrizes têm exatamente os bytes que `novo` conferiu (`n_ff_shexp x n_embd` e `n_embd x n_ff_shexp` em Q8_0, cabem em
        // 2 GiB) e vivem em `self`; os endereços de `cudaMalloc` são alinhados; x/g/u/h/sh têm as formas do rascunho; espera a stream a cada passo.
        unsafe {
            crate::event_profile::before(s, crate::event_profile::Stage::ShGate);
            gemv_q8_sel_l(s, lanc, addr(&self.gate_sh), sx, n, &scr.x, &mut scr.sg).map_err(|e| ErroMoeGpu::Cuda(e.to_string()))?;
            crate::event_profile::after(s, crate::event_profile::Stage::ShGate);
            crate::event_profile::before(s, crate::event_profile::Stage::ShUp);
            gemv_q8_sel_l(s, lanc, addr(&self.up_sh), sx, n, &scr.x, &mut scr.su).map_err(|e| ErroMoeGpu::Cuda(e.to_string()))?;
            crate::event_profile::after(s, crate::event_profile::Stage::ShUp);
            crate::event_profile::before(s, crate::event_profile::Stage::ShSilu);
            moe_kernels::moe_silu_mul((&mut scr.sh).partition([sx]), &scr.sg, &scr.su).generics(vec![sx.to_string()]).lanca(s, lanc, OpPerfil::Kernel).map_err(cuda)?;
            crate::event_profile::after(s, crate::event_profile::Stage::ShSilu);
            crate::event_profile::before(s, crate::event_profile::Stage::ShDown);
            gemv_q8_sel_l(s, lanc, addr(&self.down_sh), n, sx, &scr.sh, &mut scr.shd).map_err(|e| ErroMoeGpu::Cuda(e.to_string()))?;
            crate::event_profile::after(s, crate::event_profile::Stage::ShDown);
            // a porta é uma linha só do mesmo produto F32 do roteador (`BM` = 1)
            crate::event_profile::before(s, crate::event_profile::Stage::ShRouter);
            moe_kernels::moe_router((&mut scr.porta).partition([1]), &self.porta_w, &scr.x).generics(vec!["1".to_string(), ROUTER_BK.to_string(), gen[2].clone()]).lanca(s, lanc, OpPerfil::Kernel).map_err(cuda)?;
            crate::event_profile::after(s, crate::event_profile::Stage::ShRouter);
            if !(lanc == Lanc::Async && fuse) {   // G16 S3 fusion (F2): the fused tail does the gate
                crate::event_profile::before(s, crate::event_profile::Stage::ShRouterMul);
                moe_kernels::moe_porta((&mut scr.shg).partition([n]), &scr.shd, &scr.porta).generics(vec![n.to_string()]).lanca(s, lanc, OpPerfil::Kernel).map_err(cuda)?;
                crate::event_profile::after(s, crate::event_profile::Stage::ShRouterMul);
            }
        }
        Ok(())
    }

    /// G16 S3 fusion (F2, `LASTRO_S3_FUSE=on`, only in the chained segment): the weighted sum of the experts, the shared gate and the final sum in ONE launch. The experts
    /// already skipped `moe_acc_grade` and the shared skipped `moe_porta`; the three results (`acc_a`, `shg`, `out`) are the ones the separate kernels wrote. Never with the events on (refused once by `decide_segment`, at the start of the segment).
    fn tail_fused(&self, s: &Arc<Stream>, scr: &mut MoeRascunho, rot: &Roteamento, n: usize) -> Result<(), ErroMoeGpu> {
        if rot.pesos.len() != crate::experts_grade::N_EXPERTS_GRADE {
            return Err(forma(format!("fused tail needs {} expert weights (got {})", crate::experts_grade::N_EXPERTS_GRADE, rot.pesos.len())));
        }
        let w: [f32; crate::experts_grade::N_EXPERTS_GRADE] = std::array::from_fn(|i| rot.pesos[i]);
        // SAFETY: shapes fixed when the scratch was built (`n_embd` floats, `8 n_embd` for `dn8`, one float for `porta`) and checked again by `tail_fused`; `Async`: the fields
        // live in the scratch until the `baixa_varias` of the segment, which waits for the stream.
        unsafe { crate::experts_grade::tail_fused(s, Lanc::Async, &mut scr.acc_a, &mut scr.shg, &mut scr.out, &scr.zero, &scr.dn8, &scr.shd, &scr.porta, &w, n).map_err(|e| ErroMoeGpu::Cuda(e.to_string()))? };
        crate::s3_fuse::count_call();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn groot() -> DimsMoe {
        DimsMoe { n_embd: 2048, n_expert: 128, n_usados: 8, n_ff_exp: 512, n_ff_shexp: 512 }
    }

    #[test]
    fn dimensoes_do_groot_e_bytes() {
        let d = groot();
        d.valida().unwrap();
        assert_eq!(d.bytes_vram_pesos(), Some(128 * 2048 * 4 + 2048 * 4 + 3 * (512 * 64 * 34)));
        assert_eq!(d.layout().bytes_expert().unwrap(), 3 * 512 * 64 * 34);
        assert_eq!(d.bytes_rascunho(), Some(4 * (7 * 2048 + 128 + 3 * 512 + 3 * 512 + 1 + (16 * 512 + 8 * 512 + 8 * 2048 + 2048)) + 192));
    }

    #[test]
    fn dimensoes_recusadas_sem_panic() {
        let g = groot();
        for d in [
            DimsMoe { n_embd: 0, ..g },
            DimsMoe { n_embd: 1000, ..g },
            DimsMoe { n_embd: 128, ..g },
            DimsMoe { n_expert: 0, ..g },
            DimsMoe { n_expert: 12, ..g },
            DimsMoe { n_usados: 0, ..g },
            DimsMoe { n_usados: 129, ..g },
            DimsMoe { n_ff_exp: 48, ..g },
            DimsMoe { n_ff_shexp: 0, ..g },
            DimsMoe { n_embd: 1 << 30, ..g },
            DimsMoe { n_expert: usize::MAX - 7, ..g },
        ] {
            assert!(d.valida().is_err(), "{d:?}");
        }
        let _ = DimsMoe { n_embd: 1 << 40, n_expert: usize::MAX / 2 + 8, ..g }.bytes_vram_pesos();
    }

    #[test]
    fn decide_ordena_com_desempate_pelo_menor_indice_e_normaliza() {
        let mut logits = vec![0f32; 16];
        logits[5] = 3.0;
        logits[2] = 3.0; // empate com o 5: o índice 2 vem antes
        logits[9] = 2.0;
        let r = decide(&logits, 3).unwrap();
        assert_eq!(r.ids(), &[2, 5, 9]);
        let soma: f32 = r.pesos().iter().sum();
        assert!((soma - 1.0).abs() < 1e-6);
        assert_eq!(r.pesos()[0].to_bits(), r.pesos()[1].to_bits());
        assert!((r.probs().iter().map(|&p| p as f64).sum::<f64>() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn decide_recusa_entradas_ruins() {
        assert!(decide(&[], 1).is_err());
        assert!(decide(&[1.0, 2.0], 0).is_err());
        assert!(decide(&[1.0, 2.0], 3).is_err());
        assert!(decide(&[1.0, f32::NAN], 1).is_err());
        assert!(decide(&[f32::INFINITY, 0.0], 1).is_err());
        assert!(decide(&[f32::NEG_INFINITY, 0.0], 1).is_err());
    }

    #[test]
    fn decide_soma_zero_usa_o_piso_e_nao_divide_por_zero() {
        // logits muito separados: o 2o colocado tem probabilidade 0 em F32; a soma dos pesos vale pelo menos o piso
        let mut l = vec![-1000f32; 8];
        l[3] = 0.0;
        let r = decide(&l, 2).unwrap();
        assert!(r.pesos().iter().all(|p| p.is_finite()));
        assert_eq!(r.ids()[0], 3);
    }
}
