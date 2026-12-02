//! G4d1: uma CAMADA completa do Qwen3.5 (`qwen35moe`, Groot) na GPU, juntando os blocos aprovados de G4a (`gdn_gpu`), G4b (`atn_gpu`) e G4c
//! (`moe_gpu`) com o kernel Q8_0 do G1g (`q8_gpu`) nas projeções densas. Plano e critério: `qual-runs/G4D-FORWARD-GPU-20261115/`.
//!
//! Ordem das contas (a de `qwen35.rs::Camada::forward_impl`, fora do modo emulado):
//! `xn = rms(x) * attn_norm`; mixer (GDN ou atenção; projeções Q8_0 na GPU, `ssm_out` ou `attn_output` Q8_0 na GPU); `x1 = x + mixer`;
//! `xn2 = rms(x1) * post_norm`; MoE com shared expert (`moe_gpu`); `l_out = x1 + ffn`.
//!
//! # Divisão entre GPU e host (decisão do G4d1)
//! - GPU: as duas normas RMS ([`cam_kernels::cam_rms`]), as projeções Q8_0 (`attn_qkv`, `attn_gate`, `ssm_out`, `attn_q`, `attn_k`, `attn_v`,
//!   `attn_output`), `ssm_alpha` e `ssm_beta` (F32), o núcleo GDN ou de atenção e o MoE inteiro (roteador, experts do `CacheExperts`,
//!   shared expert).
//! - Host: as duas somas residuais (soma IEEE de F32, a mesma operação do CPU, elemento a elemento) e as fronteiras que as APIs dos blocos
//!   aprovados impõem (a atenção recebe q/k/v e devolve `att_porta` no host; o MoE recebe `xn2` e devolve `ffn_out` no host). Cada fronteira
//!   do host é conferida como FINITA antes de ser usada. Os módulos de G4a a G4c NÃO foram alterados (estão congelados), então esses
//!   viajam pelo host; remover os trajetos e as esperas por lançamento é trabalho de velocidade (G4e).
//!
//! # Estado
//! O estado da GDN (convolução e matriz recorrente, F32) e o KV da atenção (F32, `max_len` fixo na construção) são da própria GPU. Um erro
//! depois de qualquer lançamento que muda estado deixa a camada INUTILIZADA (`ErroCamadaGpu::Inutil` até `reset`): o estado pode estar pela
//! metade. O cache de experts é liberado em qualquer saída por [`crate::moe_gpu::com_lote`].
//!
//! # Segurança
//! Os kernels usam `unchecked_accesses` e `gemv_q8` é `unsafe` (não confere limites): todas as formas são fixadas em [`DimsCamada::valida`] e
//! na construção (bytes dos pesos exatos), os buffers e pesos são campos PRIVADOS, os tamanhos usam `checked_*`, divisões dos kernels são `/`
//! (IEEE, nunca `true_div`) e o MoE só aceita `CacheExperts<DispositivoCuda>` (restrição herdada de `MoeGpu::passo`).
//!
//! # Fora do escopo
//! Velocidade, prefill em lote, embedding, `output_norm`, `lm_head` e o encadeamento de camadas (G4d2), VRAM medida (G4e).
#![allow(unsafe_code)]
use crate::atn_gpu::{AtnGpu, AtnRascunho, DimsAtn, PesosAtn};
use crate::cache_experts::{CacheExperts, DispositivoCuda};
use crate::cache_sim::Fase;
use crate::gdn_gpu::{DimsGdn, GdnGpu, GdnRascunho, PesosGdn};
use crate::moe_gpu::{DimsMoe, ErroMoeGpu, MoeGpu, MoeRascunho, PesosMoe, Roteamento, SaidasMoe, ROUTER_BK, ROUTER_BM};
use crate::encadeia::{Lanc, Lanca, Prereq};
use crate::gemv_despacho::gemv_q8_sel_l;
use crate::q8_gpu::bytes_linha;
use cuda_core::Stream;
use crate::perfil_g6::{Op as OpPerfil, SyncOp};
use cutile::prelude::*;
use cutile::tensor::{PartitionMut, Reshape};
use std::sync::Arc;

#[cutile::module]
pub mod cam_kernels {
    use cutile::core::*;

    /// Norma RMS com peso: `out = x * (1 / sqrt(sum(x^2) / N + eps)) * w` (um bloco, `N` valores; divisão IEEE). A soma dos quadrados é F32 em
    /// árvore do compilador (o CPU soma em f64); o critério mede o efeito.
    #[cutile::entry(unchecked_accesses = true)]
    unsafe fn cam_rms<const N: i32>(out: &mut Tensor<f32, { [N] }>, x: &Tensor<f32, { [-1] }>, w: &Tensor<f32, { [-1] }>, eps: f32) {
        let tx: Tile<f32, { [N] }> = x.partition(const_shape![N]).load([0i32]);
        let tw: Tile<f32, { [N] }> = w.partition(const_shape![N]).load([0i32]);
        let sq: Tile<f32, { [1, N] }> = (tx * tx).reshape(const_shape![1, N]);
        let ss: Tile<f32, { [1] }> = reduce_sum(sq, 1i32);
        let ss: Tile<f32, { [] }> = ss.reshape(shape![]);
        let ss: f32 = tile_to_scalar(ss);
        let n: f32 = convert_scalar(N);
        let r: Tile<f32, { [] }> = sqrt(scalar_to_tile(ss / n + eps), rounding::NearestEven, ftz::Disabled);
        let r: f32 = tile_to_scalar(r);
        let r: f32 = 1.0f32 / r;
        out.store((tx * r.broadcast(const_shape![N])) * tw);
    }

    /// `y[r] = sum_c W[r][c] * x[c]` em F32 (`ssm_alpha` e `ssm_beta`): `BM` linhas por bloco, colunas em `NK` fatias de `BK` (mesma conta do
    /// `moe_router` do G4c, escrita aqui para não depender de um módulo congelado).
    #[cutile::entry(unchecked_accesses = true)]
    unsafe fn cam_matvec<const BM: i32, const BK: i32, const NK: i32>(y: &mut Tensor<f32, { [BM] }>, w: &Tensor<f32, { [-1, -1] }>, x: &Tensor<f32, { [-1] }>) {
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
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Erros

/// Erro do módulo. `Moe` guarda o erro do MoE por inteiro (o lote do cache recusado em `LiberarFalhou` volta ao chamador).
#[derive(Debug)]
pub enum ErroCamadaGpu {
    Forma(String),
    Cuda(String),
    Gdn(String),
    Atn(String),
    Moe(ErroMoeGpu),
    /// A camada falhou depois de mudar estado: chame `reset` antes de qualquer novo passo.
    Inutil,
}

impl std::fmt::Display for ErroCamadaGpu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ErroCamadaGpu::Forma(m) => write!(f, "camada_gpu: {m}"),
            ErroCamadaGpu::Cuda(e) => write!(f, "camada_gpu: {e}"),
            ErroCamadaGpu::Gdn(e) => write!(f, "camada_gpu (gdn): {e}"),
            ErroCamadaGpu::Atn(e) => write!(f, "camada_gpu (atenção): {e}"),
            ErroCamadaGpu::Moe(e) => write!(f, "camada_gpu (moe): {e}"),
            ErroCamadaGpu::Inutil => write!(f, "camada_gpu: camada inutilizada por um erro anterior (chame reset)"),
        }
    }
}

impl std::error::Error for ErroCamadaGpu {}

fn cuda<E: std::fmt::Debug>(e: E) -> ErroCamadaGpu {
    ErroCamadaGpu::Cuda(format!("{e:?}"))
}

fn forma(m: impl Into<String>) -> ErroCamadaGpu {
    ErroCamadaGpu::Forma(m.into())
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Dimensões e pesos

/// O mixer de uma camada: GDN (camadas recorrentes) ou atenção (a cada `full_attention_interval`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DimsMixer {
    Gdn(DimsGdn),
    Atn(DimsAtn),
}

/// Dimensões de uma camada (lidas do GGUF pelo chamador; Groot: `n_embd` 2048, `eps` 1e-6).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DimsCamada {
    pub n_embd: usize,
    pub eps: f32,
    pub mixer: DimsMixer,
    pub moe: DimsMoe,
}

/// `(d_inner, canais)` da GDN com aritmética verificada (`n_v * head`, `2 * n_k * head` e a soma); `None` se algum transborda. Tem de rodar ANTES
/// de qualquer método de `DimsGdn` que faça essas contas sem verificação (`valida`, `canais`, `d_inner`).
fn gdn_dims_checadas(g: &DimsGdn) -> Option<(usize, usize)> {
    let d_inner = g.n_v.checked_mul(g.head)?;
    let qk = g.n_k.checked_mul(g.head)?.checked_mul(2)?;
    Some((d_inner, d_inner.checked_add(qk)?))
}

/// Bytes de uma matriz Q8_0 `linhas x colunas`; `None` se transborda ou passa de 2 GiB (índices de byte `i32` no kernel).
fn bytes_q8(linhas: usize, colunas: usize) -> Option<usize> {
    let por = bytes_linha(colunas).ok()?;
    let t = linhas.checked_mul(por)?;
    (t <= i32::MAX as usize).then_some(t)
}

impl DimsCamada {
    /// Linhas e colunas das matrizes Q8_0 do mixer, na ordem em que [`PesosMixer`] as lista.
    fn matrizes_mixer(&self) -> Option<Vec<(usize, usize)>> {
        let e = self.n_embd;
        Some(match &self.mixer {
            DimsMixer::Gdn(g) => {
                let (di, canais) = gdn_dims_checadas(g)?;
                vec![(canais, e), (di, e), (e, di)]
            }
            DimsMixer::Atn(a) => {
                let (qd, kvd) = (a.n_head.checked_mul(a.head)?, a.n_kv.checked_mul(a.head)?);
                vec![(qd.checked_mul(2)?, e), (kvd, e), (kvd, e), (e, qd)]
            }
        })
    }

    /// Confere o que os kernels e o host supõem; erro (nunca pânico) se não vale.
    pub fn valida(&self) -> Result<(), ErroCamadaGpu> {
        if self.n_embd == 0 || !self.n_embd.is_power_of_two() || self.n_embd % ROUTER_BK != 0 || self.n_embd > (1 << 20) {
            return Err(forma(format!("n_embd {} precisa ser potência de dois, múltiplo de {ROUTER_BK} e até 2^20", self.n_embd)));
        }
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(forma(format!("eps {} inválido", self.eps)));
        }
        if self.moe.n_embd != self.n_embd {
            return Err(forma(format!("o MoE tem n_embd {} e a camada {}", self.moe.n_embd, self.n_embd)));
        }
        self.moe.valida().map_err(ErroCamadaGpu::Moe)?;
        match &self.mixer {
            DimsMixer::Gdn(g) => {
                gdn_dims_checadas(g).ok_or_else(|| forma("GDN: n_v * head, 2 * n_k * head ou a soma dos canais transbordam"))?;
                g.valida().map_err(|e| ErroCamadaGpu::Gdn(e.to_string()))?;
                if g.n_v % ROUTER_BM != 0 || g.eps != self.eps {
                    return Err(forma(format!("GDN: n_v {} precisa ser múltiplo de {ROUTER_BM} e o eps ({}) igual ao da camada ({})", g.n_v, g.eps, self.eps)));
                }
            }
            DimsMixer::Atn(a) => {
                a.valida().map_err(|e| ErroCamadaGpu::Atn(e.to_string()))?;
                if a.eps != self.eps {
                    return Err(forma(format!("atenção: eps {} diferente do da camada {}", a.eps, self.eps)));
                }
            }
        }
        let mats = self.matrizes_mixer().ok_or_else(|| forma("as dimensões do mixer transbordam"))?;
        for (l, c) in mats {
            bytes_q8(l, c).ok_or_else(|| forma(format!("matriz Q8_0 {l}x{c} inválida ou com mais de 2 GiB")))?;
        }
        self.bytes_vram_pesos().ok_or_else(|| forma("bytes dos pesos transbordam"))?;
        Ok(())
    }

    /// Bytes de VRAM dos pesos de UMA camada que o módulo guarda (normas, projeções do mixer, alpha e beta, roteador e shared expert; sem os
    /// experts, que vivem no cache). `None` se transborda.
    pub fn bytes_vram_pesos(&self) -> Option<usize> {
        let mut t = self.n_embd.checked_mul(4)?.checked_mul(2)?;
        for (l, c) in self.matrizes_mixer()? {
            t = t.checked_add(l.checked_mul(bytes_linha(c).ok()?)?)?;
        }
        match &self.mixer {
            DimsMixer::Gdn(g) => {
                t = t.checked_add(g.n_v.checked_mul(self.n_embd)?.checked_mul(8)?)?;
                // pesos do núcleo (`GdnGpu`): conv `[d_conv, canais]`, dt_bias, ssm_a e a norma `[head]`, todos F32
                let (_, canais) = gdn_dims_checadas(g)?;
                let n = canais.checked_mul(g.d_conv)?.checked_add(g.n_v.checked_mul(2)?)?.checked_add(g.head)?;
                t = t.checked_add(n.checked_mul(4)?)?;
            }
            DimsMixer::Atn(a) => {
                // pesos do núcleo (`AtnGpu`): `q_norm` e `k_norm` `[head]`, F32
                t = t.checked_add(a.head.checked_mul(8)?)?;
            }
        }
        t.checked_add(self.moe.bytes_vram_pesos()?)
    }
}

/// Bytes do mixer: as matrizes Q8_0 e, na GDN, `alpha` e `beta` F32 `[n_v][n_embd]`; os pesos pequenos vão em `nucleo`.
pub enum PesosMixer<'a> {
    /// `qkv` `[canais][n_embd]`, `gate` `[d_inner][n_embd]`, `ssm_out` `[n_embd][d_inner]` (Q8_0); `alpha`, `beta` F32.
    Gdn { qkv: &'a [u8], gate: &'a [u8], ssm_out: &'a [u8], alpha: &'a [f32], beta: &'a [f32], nucleo: PesosGdn<'a> },
    /// `q` `[2 * n_head * head][n_embd]`, `k` e `v` `[n_kv * head][n_embd]`, `o` `[n_embd][n_head * head]` (Q8_0).
    Atn { q: &'a [u8], k: &'a [u8], v: &'a [u8], o: &'a [u8], nucleo: PesosAtn<'a> },
}

/// Pesos de uma camada no layout do GGUF.
pub struct PesosCamada<'a> {
    pub attn_norm: &'a [f32],
    pub post_norm: &'a [f32],
    pub mixer: PesosMixer<'a>,
    pub moe: PesosMoe<'a>,
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Ajudantes

fn sobe(s: &Arc<Stream>, v: &[f32]) -> Result<Tensor<f32>, ErroCamadaGpu> {
    api::copy_host_vec_to_device(&Arc::new(v.to_vec())).sync_op(s, OpPerfil::Sobe).map_err(cuda)
}

fn sobe2d(s: &Arc<Stream>, v: &[f32], dims: &[usize]) -> Result<Tensor<f32>, ErroCamadaGpu> {
    sobe(s, v)?.reshape(dims).map_err(cuda)
}

fn sobe_bytes(s: &Arc<Stream>, b: &[u8]) -> Result<Tensor<u8>, ErroCamadaGpu> {
    api::copy_host_vec_to_device(&Arc::new(b.to_vec())).sync_op(s, OpPerfil::Sobe).map_err(cuda)
}

fn zeros(s: &Arc<Stream>, n: usize) -> Result<Tensor<f32>, ErroCamadaGpu> {
    api::zeros::<f32>(&[n]).sync_op(s, OpPerfil::Aloca).map_err(cuda)
}

/// A chave `LASTRO_RASCUNHO` vigente é `fixo` (unidade A)? Valor inválido da variável é erro.
fn fixo_ativo() -> Result<bool, ErroCamadaGpu> {
    crate::rascunho_fixo::fixo().map_err(|e| forma(e))
}

/// Entrada do passo no tensor do rascunho: `ref` aloca um tensor novo a cada subida; `fixo` copia para o que já existe (mesmos bytes, sem alocar).
fn sobe_em(s: &Arc<Stream>, dst: &mut Tensor<f32>, v: &[f32]) -> Result<(), ErroCamadaGpu> {
    if fixo_ativo()? {
        crate::rascunho_fixo::sobe_em(s, dst, v).map_err(|e| forma(e))
    } else {
        *dst = sobe(s, v)?;
        Ok(())
    }
}

/// [`sobe_em`] com o modo de lançamento do passo (G16 etapa 4): `Async` ENFILEIRA a cópia sem esperar (só com `LASTRO_RASCUNHO=fixo`, conferido por
/// `lanc_do_passo`); `v` é um buffer do chamador que vive até a descida que fecha o segmento.
fn sobe_em_l(s: &Arc<Stream>, dst: &mut Tensor<f32>, v: &[f32], lanc: Lanc) -> Result<(), ErroCamadaGpu> {
    match lanc {
        Lanc::Sync => sobe_em(s, dst, v),
        Lanc::Async => {
            if !fixo_ativo()? {
                return Err(forma("LASTRO_ENCADEIA=on exige LASTRO_RASCUNHO=fixo"));
            }
            // SAFETY: `v` (entrada do passo ou `x1`, ambos locais de `passo_interno`) vive e não é escrito até a descida que espera a stream (`baixa` de `sa`
            // ou de `xn2`); `dst` tem exatamente `v.len()` floats (conferido por `enfileira_em`).
            unsafe { crate::rascunho_fixo::enfileira_em(s, dst, v).map_err(|e| forma(e)) }
        }
    }
}

fn baixa(s: &Arc<Stream>, t: &Tensor<f32>, n: usize) -> Result<Vec<f32>, ErroCamadaGpu> {
    let total: usize = t.shape().iter().map(|&v| v as usize).product();
    if n == 0 || n > total {
        return Err(forma(format!("leitura de {n} floats de um tensor de {total}")));
    }
    if fixo_ativo()? {
        return crate::rascunho_fixo::baixa_direta(s, t, n).map_err(|e| forma(e));
    }
    let tmp = api::zeros::<f32>(&[n]).sync_op(s, OpPerfil::Aloca).map_err(cuda)?;
    // SAFETY: `tmp` tem `n` floats e `t` tem `total >= n`; a cópia é na mesma stream e o `sync_on` abaixo espera.
    unsafe { cuda_core::memcpy_dtod_async::<f32>(tmp.device_pointer().cu_deviceptr() as u64, t.device_pointer().cu_deviceptr() as u64, n, s).map_err(cuda)? };
    api::copy_device_to_host_vec(&Arc::new(tmp)).sync_op(s, OpPerfil::Baixa).map_err(cuda)
}

#[cfg(test)]
fn finito(v: &[f32]) -> bool {
    v.iter().all(|x| x.is_finite())
}

fn confere_finito(nome: &str, v: &[f32]) -> Result<(), ErroCamadaGpu> {
    match v.iter().position(|x| !x.is_finite()) {
        None => Ok(()),
        Some(i) => Err(forma(format!("{nome}: valor não finito no índice {i}"))),
    }
}

fn addr(t: &Tensor<u8>) -> u64 {
    t.device_pointer().cu_deviceptr() as u64
}

/// Marca `inutil` antes de `reset` rodar e só a limpa se ele terminar com sucesso.
fn reset_marcando(inutil: &mut bool, reset: impl FnOnce() -> Result<(), ErroCamadaGpu>) -> Result<(), ErroCamadaGpu> {
    *inutil = true;
    reset()?;
    *inutil = false;
    Ok(())
}

fn q8err(e: crate::q8_gpu::ErroQ8Gpu) -> ErroCamadaGpu {
    ErroCamadaGpu::Cuda(e.to_string())
}

/// `a + b` elemento a elemento em F32 (a soma residual do CPU).
fn soma(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b).map(|(x, y)| x + y).collect()
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Rascunho

/// Rascunho compartilhável entre as camadas (cada passo o usa e termina antes do próximo). Campos privados. Tem a parte da GDN e/ou da
/// atenção conforme as dimensões pedidas na construção.
pub struct CamadaRascunho {
    x: Tensor<f32>,
    xn: Tensor<f32>,
    sa: Tensor<f32>,
    qkv: Option<Tensor<f32>>,
    z: Option<Tensor<f32>>,
    alpha: Option<Tensor<f32>>,
    beta: Option<Tensor<f32>>,
    qfull: Option<Tensor<f32>>,
    kp: Option<Tensor<f32>>,
    vp: Option<Tensor<f32>>,
    ap: Option<Tensor<f32>>,
    /// G17: os quatro contadores de não finitos (q, k, v, `att_porta`; um float cada) do caminho encadeado da atenção.
    chain_flags: Option<[Tensor<f32>; 4]>,
    gdn: Option<GdnRascunho>,
    atn: Option<AtnRascunho>,
    moe: MoeRascunho,
    n_embd: usize,
    eps: f32,
    dims_gdn: Option<DimsGdn>,
    dims_atn: Option<DimsAtn>,
    dims_moe: DimsMoe,
}

impl CamadaRascunho {
    /// `gdn` e `atn` são as dimensões dos mixers que as camadas servidas por este rascunho terão (`None` se nenhuma camada daquele tipo).
    pub fn novo(s: &Arc<Stream>, n_embd: usize, eps: f32, gdn: Option<DimsGdn>, atn: Option<DimsAtn>, moe: DimsMoe) -> Result<Self, ErroCamadaGpu> {
        if gdn.is_none() && atn.is_none() {
            return Err(forma("rascunho sem GDN nem atenção"));
        }
        // valida as dimensões pelas mesmas regras de uma camada (usa o mixer que existir)
        for m in [gdn.map(DimsMixer::Gdn), atn.map(DimsMixer::Atn)].into_iter().flatten() {
            DimsCamada { n_embd, eps, mixer: m, moe }.valida()?;
        }
        let z = |n: usize| zeros(s, n);
        let (qkv, zz, alpha, beta) = match gdn {
            Some(g) => (Some(z(g.canais())?), Some(z(g.d_inner())?), Some(z(g.n_v)?), Some(z(g.n_v)?)),
            None => (None, None, None, None),
        };
        let (qfull, kp, vp, ap) = match atn {
            Some(a) => {
                let (qd, kvd) = (a.n_head.checked_mul(a.head).ok_or_else(|| forma("q_dim transborda"))?, a.n_kv.checked_mul(a.head).ok_or_else(|| forma("kv_dim transborda"))?);
                (Some(z(qd.checked_mul(2).ok_or_else(|| forma("2 * q_dim transborda"))?)?), Some(z(kvd)?), Some(z(kvd)?), Some(z(qd)?))
            }
            None => (None, None, None, None),
        };
        let chain_flags = match atn {
            Some(_) => Some([z(1)?, z(1)?, z(1)?, z(1)?]),
            None => None,
        };
        Ok(Self {
            x: z(n_embd)?,
            xn: z(n_embd)?,
            sa: z(n_embd)?,
            qkv,
            z: zz,
            alpha,
            beta,
            qfull,
            kp,
            vp,
            ap,
            chain_flags,
            gdn: match gdn {
                Some(g) => Some(GdnRascunho::novo(s, g).map_err(|e| ErroCamadaGpu::Gdn(e.to_string()))?),
                None => None,
            },
            atn: match atn {
                Some(a) => Some(AtnRascunho::novo(s, a).map_err(|e| ErroCamadaGpu::Atn(e.to_string()))?),
                None => None,
            },
            moe: MoeRascunho::novo(s, moe).map_err(ErroCamadaGpu::Moe)?,
            n_embd,
            eps,
            dims_gdn: gdn,
            dims_atn: atn,
            dims_moe: moe,
        })
    }

    /// R3: os kernels e buffers do roteamento na GPU (ver `MoeRascunho::enable_resident`).
    pub fn enable_resident(&mut self, s: &Arc<Stream>) -> Result<(), ErroCamadaGpu> {
        self.moe.enable_resident(s).map_err(ErroCamadaGpu::Moe)
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Camada

/// Saídas de um token (cópias no host).
#[derive(Clone, Debug)]
pub struct SaidasCamada {
    /// `x + mixer` (o `attn_residual` do dump).
    pub attn_residual: Vec<f32>,
    /// `rms(attn_residual) * post_norm`, a entrada da FFN (`attn_post_norm` do dump).
    pub attn_post_norm: Vec<f32>,
    /// O roteamento do token (probabilidades, ids e pesos).
    pub roteamento: Roteamento,
    /// As saídas do MoE.
    pub moe: SaidasMoe,
    /// `attn_residual + ffn_out` (o `l_out` do dump).
    pub l_out: Vec<f32>,
}

enum Mixer {
    Gdn { gdn: GdnGpu, qkv: Tensor<u8>, gate: Tensor<u8>, out: Tensor<u8>, alpha: Tensor<f32>, beta: Tensor<f32> },
    Atn { atn: AtnGpu, q: Tensor<u8>, k: Tensor<u8>, v: Tensor<u8>, o: Tensor<u8> },
}

/// Uma camada na GPU: pesos e estado próprios. Campos privados.
pub struct CamadaGpu {
    d: DimsCamada,
    camada: usize,
    attn_norm: Tensor<f32>,
    post_norm: Tensor<f32>,
    mixer: Mixer,
    moe: MoeGpu,
    inutil: bool,
}

impl CamadaGpu {
    /// Sobe os pesos da camada `camada` (o índice que o cache de experts usa) e zera o estado.
    pub fn novo(s: &Arc<Stream>, d: DimsCamada, camada: usize, w: &PesosCamada) -> Result<Self, ErroCamadaGpu> {
        d.valida()?;
        let e = d.n_embd;
        for (nome, v) in [("attn_norm", w.attn_norm), ("post_norm", w.post_norm)] {
            if v.len() != e {
                return Err(forma(format!("{nome} com {} valores, esperado {e}", v.len())));
            }
            confere_finito(nome, v)?;
        }
        let mats = d.matrizes_mixer().ok_or_else(|| forma("as dimensões do mixer transbordam"))?;
        let q8 = |nome: &str, b: &[u8], (l, c): (usize, usize)| -> Result<Tensor<u8>, ErroCamadaGpu> {
            let esp = bytes_q8(l, c).ok_or_else(|| forma(format!("{nome}: matriz {l}x{c} inválida")))?;
            if b.len() != esp {
                return Err(forma(format!("{nome} com {} bytes, esperado {esp} ({l}x{c} Q8_0)", b.len())));
            }
            sobe_bytes(s, b)
        };
        let mixer = match (&d.mixer, &w.mixer) {
            (DimsMixer::Gdn(g), PesosMixer::Gdn { qkv, gate, ssm_out, alpha, beta, nucleo }) => {
                let n = g.n_v.checked_mul(e).ok_or_else(|| forma("alpha transborda"))?;
                for (nome, v) in [("alpha", *alpha), ("beta", *beta)] {
                    if v.len() != n {
                        return Err(forma(format!("{nome} com {} valores, esperado {n}", v.len())));
                    }
                    confere_finito(nome, v)?;
                }
                Mixer::Gdn {
                    gdn: GdnGpu::novo(s, *g, nucleo).map_err(|e| ErroCamadaGpu::Gdn(e.to_string()))?,
                    qkv: q8("attn_qkv", qkv, mats[0])?,
                    gate: q8("attn_gate", gate, mats[1])?,
                    out: q8("ssm_out", ssm_out, mats[2])?,
                    alpha: sobe2d(s, alpha, &[g.n_v, e])?,
                    beta: sobe2d(s, beta, &[g.n_v, e])?,
                }
            }
            (DimsMixer::Atn(a), PesosMixer::Atn { q, k, v, o, nucleo }) => Mixer::Atn {
                atn: AtnGpu::novo(s, *a, nucleo).map_err(|e| ErroCamadaGpu::Atn(e.to_string()))?,
                q: q8("attn_q", q, mats[0])?,
                k: q8("attn_k", k, mats[1])?,
                v: q8("attn_v", v, mats[2])?,
                o: q8("attn_output", o, mats[3])?,
            },
            _ => return Err(forma("pesos do mixer de outro tipo que as dimensões")),
        };
        Ok(Self {
            d,
            camada,
            attn_norm: sobe(s, w.attn_norm)?,
            post_norm: sobe(s, w.post_norm)?,
            mixer,
            moe: MoeGpu::novo(s, d.moe, camada, &w.moe).map_err(ErroCamadaGpu::Moe)?,
            inutil: false,
        })
    }

    pub fn dims(&self) -> DimsCamada {
        self.d
    }

    pub fn camada(&self) -> usize {
        self.camada
    }

    pub fn eh_gdn(&self) -> bool {
        matches!(self.mixer, Mixer::Gdn { .. })
    }

    /// Tokens já vistos pela atenção (0 numa camada GDN, que não tem posição).
    pub fn posicoes(&self) -> usize {
        match &self.mixer {
            Mixer::Atn { atn, .. } => atn.posicoes(),
            Mixer::Gdn { .. } => 0,
        }
    }

    pub fn inutilizada(&self) -> bool {
        self.inutil
    }

    /// Sequência nova: estado da GDN a zero ou KV da atenção vazio; a camada volta a ser utilizável. A camada é marcada como INUTILIZADA antes de
    /// o reset do mixer começar e a marca só sai depois de todo o reset ter dado certo: o reset da GDN troca a convolução e depois o estado
    /// recorrente (duas alocações falíveis), então uma falha na segunda deixa o estado misturado e a camada recusa o passo até outro `reset`.
    pub fn reset(&mut self, s: &Arc<Stream>) -> Result<(), ErroCamadaGpu> {
        let mixer = &mut self.mixer;
        reset_marcando(&mut self.inutil, || match mixer {
            Mixer::Gdn { gdn, .. } => gdn.reset(s).map_err(|e| ErroCamadaGpu::Gdn(e.to_string())),
            Mixer::Atn { atn, .. } => {
                atn.reset();
                // G17 (review 318): uma linha do cache K/V que pode ter NaN/Inf e não foi zerada deixa a camada inutilizada; o reset falha em vez de dizer Ok
                if atn.has_dirty_row() {
                    return Err(ErroCamadaGpu::Atn("uma linha do cache K/V pode ter valor não finito e não pôde ser zerada: recrie a camada".into()));
                }
                Ok(())
            }
        })
    }

    /// SÓ TESTE: o reset real do mixer seguido de uma falha injetada (a segunda operação falhando depois de a primeira ter mudado estado), pelo
    /// mesmo caminho de marca de [`Self::reset`].
    #[doc(hidden)]
    pub fn reset_com_falha_injetada(&mut self, s: &Arc<Stream>) -> Result<(), ErroCamadaGpu> {
        let mixer = &mut self.mixer;
        reset_marcando(&mut self.inutil, || {
            match mixer {
                Mixer::Gdn { gdn, .. } => gdn.reset(s).map_err(|e| ErroCamadaGpu::Gdn(e.to_string()))?,
                Mixer::Atn { atn, .. } => atn.reset(),
            }
            Err(forma("falha injetada depois de o reset do mixer ter mudado o estado"))
        })
    }

    /// Estado da convolução e recorrente da GDN no layout do CPU (`[canal][3]` e `[n_v * head * head]`); erro numa camada de atenção.
    pub fn le_estado_gdn(&self, s: &Arc<Stream>) -> Result<(Vec<f32>, Vec<f32>), ErroCamadaGpu> {
        match &self.mixer {
            Mixer::Gdn { gdn, .. } => Ok((gdn.le_conv(s).map_err(|e| ErroCamadaGpu::Gdn(e.to_string()))?, gdn.le_ssm(s).map_err(|e| ErroCamadaGpu::Gdn(e.to_string()))?)),
            Mixer::Atn { .. } => Err(forma("camada de atenção não tem estado GDN")),
        }
    }

    /// K e V guardados, `[posicoes, n_kv * head]` cada; erro numa camada GDN.
    pub fn le_kv(&self, s: &Arc<Stream>) -> Result<(Vec<f32>, Vec<f32>), ErroCamadaGpu> {
        match &self.mixer {
            Mixer::Atn { atn, .. } => atn.le_kv(s).map_err(|e| ErroCamadaGpu::Atn(e.to_string())),
            Mixer::Gdn { .. } => Err(forma("camada GDN não tem KV")),
        }
    }

    fn confere_rascunho(&self, scr: &CamadaRascunho) -> Result<(), ErroCamadaGpu> {
        let ok = scr.n_embd == self.d.n_embd && scr.eps == self.d.eps && scr.dims_moe == self.d.moe
            && match &self.d.mixer {
                DimsMixer::Gdn(g) => scr.dims_gdn == Some(*g),
                DimsMixer::Atn(a) => scr.dims_atn == Some(*a),
            };
        if ok {
            Ok(())
        } else {
            Err(forma("rascunho de outras dimensões"))
        }
    }

    /// `rms(entrada) * peso` na GPU, resultado em `scr.xn`. `entrada` já foi enviada a `scr.x`.
    fn norma(&self, s: &Arc<Stream>, lanc: Lanc, scr: &mut CamadaRascunho, peso: &Tensor<f32>) -> Result<(), ErroCamadaGpu> {
        let _perfil = crate::perfil_g6::escopo(crate::perfil_g6::Comp::Norma);
        let n = self.d.n_embd;
        // SAFETY: `unchecked_accesses`; `xn`, `x` e `peso` têm `n_embd` floats (rascunho e construção validados), `n_embd` é potência de dois
        // (`valida`); campos privados; em `Sync` o lançamento espera a stream, em `Async` o campo vive até a descida do segmento.
        unsafe {
            cam_kernels::cam_rms((&mut scr.xn).partition([n]), &scr.x, peso, self.d.eps).generics(vec![n.to_string()]).lanca(s, lanc, OpPerfil::Kernel).map_err(cuda)?;
        }
        Ok(())
    }

    /// Um token: `x` (a entrada da camada, `n_embd` valores finitos) até o `l_out`. A camada recusa o passo se foi inutilizada.
    /// Cada lançamento espera a stream. O cache de experts é liberado em qualquer saída.
    /// Só aceita o cache com o dispositivo CUDA REAL (os endereços dos slots vão para kernels `unsafe` que não conferem limites; achado P1 da
    /// revisão 226): com um dispositivo simulado o código não compila.
    ///
    /// ```compile_fail
    /// use moe_rt::cache_experts::{CacheExperts, Dispositivo, ErroCache};
    /// use moe_rt::cache_sim::Fase;
    /// use moe_rt::camada_gpu::{CamadaGpu, CamadaRascunho};
    /// struct Falso;
    /// impl Dispositivo for Falso {
    ///     fn alocar(&mut self, _: u64) -> Result<u64, ErroCache> { Ok(0) }
    ///     fn staging_bytes(&self) -> u64 { 0 }
    ///     fn copiar_para_device(&mut self, _: u64, _: &[&[u8]]) -> Result<(), ErroCache> { Ok(()) }
    ///     fn sincronizar(&mut self) -> Result<(), ErroCache> { Ok(()) }
    ///     fn ler_device(&mut self, _: u64, _: &mut [u8]) -> Result<(), ErroCache> { Ok(()) }
    /// }
    /// fn f(g: &mut CamadaGpu, s: &std::sync::Arc<cuda_core::Stream>, r: &mut CamadaRascunho, c: &mut CacheExperts<Falso>, x: &[f32]) {
    ///     let _ = g.passo(s, r, c, x, Fase::Decode, 0);
    /// }
    /// ```
    ///
    /// A mesma chamada com o dispositivo CUDA real compila (a prova de que o erro acima vem do tipo do dispositivo):
    ///
    /// ```no_run
    /// use moe_rt::cache_experts::{CacheExperts, DispositivoCuda};
    /// use moe_rt::cache_sim::Fase;
    /// use moe_rt::camada_gpu::{CamadaGpu, CamadaRascunho};
    /// fn f(g: &mut CamadaGpu, s: &std::sync::Arc<cuda_core::Stream>, r: &mut CamadaRascunho, c: &mut CacheExperts<DispositivoCuda>, x: &[f32]) {
    ///     let _ = g.passo(s, r, c, x, Fase::Decode, 0);
    /// }
    /// ```
    pub fn passo(&mut self, s: &Arc<Stream>, scr: &mut CamadaRascunho, cache: &mut CacheExperts<DispositivoCuda>, x: &[f32], fase: Fase, geracao: u64) -> Result<SaidasCamada, ErroCamadaGpu> {
        if self.inutil {
            return Err(ErroCamadaGpu::Inutil);
        }
        self.confere_rascunho(scr)?;
        if x.len() != self.d.n_embd {
            return Err(forma(format!("entrada com {} valores, esperado {}", x.len(), self.d.n_embd)));
        }
        confere_finito("entrada", x)?;
        // as conferências acima não tocam a GPU nem o estado; daqui em diante um erro pode deixar o estado pela metade
        let r = self.passo_interno(s, scr, cache, x, fase, geracao);
        if r.is_err() {
            self.inutil = true;
            // SAFETY: só espera a stream; lançamentos pendentes não podem sobreviver a tensores soltos no erro.
            let _ = unsafe { s.synchronize() };
        }
        r
    }

    /// Os pré-requisitos de `LASTRO_ENCADEIA=on` resolvidos para esta camada (só chamada em `on`).
    pub(crate) fn prereq_encadeia(&self) -> Result<Prereq, String> {
        Ok(Prereq {
            rascunho_fixo: crate::rascunho_fixo::fixo()?,
            experts_grade: self.moe.usa_grade().map_err(|e| e.to_string())?,
            perfil_desligado: crate::perfil_g6::modo() == crate::perfil_g6::Modo::Desligado,
        })
    }

    /// R3: sobe a tabela de endereços desta camada (ver `MoeGpu::enable_resident`).
    pub fn enable_resident(&mut self, s: &Arc<Stream>, addresses: &[u64], cache_id: u64) -> Result<(), ErroCamadaGpu> {
        self.moe.enable_resident(s, addresses, cache_id).map_err(ErroCamadaGpu::Moe)
    }

    fn passo_interno(&mut self, s: &Arc<Stream>, scr: &mut CamadaRascunho, cache: &mut CacheExperts<DispositivoCuda>, x: &[f32], fase: Fase, geracao: u64) -> Result<SaidasCamada, ErroCamadaGpu> {
        let e = self.d.n_embd;
        // a chave `LASTRO_ENCADEIA` é lida UMA vez por passo (aqui) e vira o `Lanc` passado aos segmentos; `ref` devolve `Sync` e nada mais muda
        let lanc = crate::encadeia::lanc_do_passo(|| self.prereq_encadeia()).map_err(forma)?;
        crate::perfil_seg::tipo(!self.eh_gdn());
        // G17: a chave `LASTRO_ATTN_CHAIN` é lida UMA vez por passo (aqui, só numa camada de atenção); `on` sem `LASTRO_ENCADEIA=on` é erro explícito
        let chain = crate::attn_chain::decide_step(!self.eh_gdn(), lanc).map_err(forma)?;
        // na camada de atenção (etapa 4a) a norma e as projeções q/k/v ficam esperando a stream: só os kernels internos da atenção são encadeados (com
        // `LASTRO_ATTN_CHAIN=on`, a atenção inteira é encadeada como a GDN)
        let lanc_mixer = if self.eh_gdn() || chain { lanc } else { Lanc::Sync };
        sobe_em_l(s, &mut scr.x, x, lanc)?;
        self.norma(s, lanc_mixer, scr, &self.attn_norm)?;
        let saida = self.mixer_passo(s, scr, lanc, chain)?;
        crate::perfil_seg::marca(crate::perfil_seg::Seg::MixerFim);
        let _perfil_cpu = crate::perfil_g6::cpu(crate::perfil_g6::Comp::Outro);
        confere_finito("saída do mixer", &saida)?;
        let x1 = soma(x, &saida);
        confere_finito("attn_residual", &x1)?;
        drop(_perfil_cpu);
        sobe_em_l(s, &mut scr.x, &x1, lanc)?;
        self.norma(s, lanc, scr, &self.post_norm)?;
        let xn2 = baixa(s, &scr.xn, e)?;
        let _perfil_cpu = crate::perfil_g6::cpu(crate::perfil_g6::Comp::Outro);
        confere_finito("attn_post_norm", &xn2)?;
        drop(_perfil_cpu);
        crate::perfil_seg::marca(crate::perfil_seg::Seg::PosMixer);
        let (rot, moe) = self.moe.passo_l(s, lanc, &mut scr.moe, cache, &xn2, fase, geracao).map_err(ErroCamadaGpu::Moe)?;
        let _perfil_cpu = crate::perfil_g6::cpu(crate::perfil_g6::Comp::Outro);
        confere_finito("ffn_out", &moe.ffn_out)?;
        let l_out = soma(&x1, &moe.ffn_out);
        confere_finito("l_out", &l_out)?;
        drop(_perfil_cpu);
        crate::perfil_seg::marca(crate::perfil_seg::Seg::HostMoe);
        Ok(SaidasCamada { attn_residual: x1, attn_post_norm: xn2, roteamento: rot, moe, l_out })
    }

    /// O mixer sobre `scr.xn`; devolve a saída da projeção final (`n_embd` valores) no host.
    fn mixer_passo(&mut self, s: &Arc<Stream>, scr: &mut CamadaRascunho, lanc: Lanc, chain: bool) -> Result<Vec<f32>, ErroCamadaGpu> {
        let e = self.d.n_embd;
        match (&mut self.mixer, &self.d.mixer) {
            (Mixer::Gdn { gdn, qkv, gate, out, alpha, beta }, DimsMixer::Gdn(g)) => {
                let (Some(t_qkv), Some(t_z), Some(t_al), Some(t_be), Some(rg)) = (scr.qkv.as_mut(), scr.z.as_mut(), scr.alpha.as_mut(), scr.beta.as_mut(), scr.gdn.as_mut()) else {
                    return Err(forma("rascunho sem a parte da GDN"));
                };
                let gen = vec![ROUTER_BM.to_string(), ROUTER_BK.to_string(), (e / ROUTER_BK).to_string()];
                let perfil_proj = crate::perfil_g6::escopo(crate::perfil_g6::Comp::GdnProj);
                // SAFETY: as matrizes têm exatamente os bytes que `novo` conferiu (`bytes_q8`, cabem em 2 GiB) e vivem em `self`; os endereços de
                // `cudaMalloc` são alinhados; `xn`, `qkv`, `z`, `alpha`, `beta` têm as formas do rascunho (`canais`, `d_inner`, `n_v` x2);
                // `alpha` e `beta` são `[n_v, n_embd]` (conferidos em `novo`), `n_v` múltiplo de `ROUTER_BM`, `n_embd` de `ROUTER_BK` (`valida`);
                // em `Sync` cada lançamento espera a stream; em `Async` os campos do rascunho vivem até a descida de `sa`.
                unsafe {
                    gemv_q8_sel_l(s, lanc, addr(qkv), g.canais(), e, &scr.xn, t_qkv).map_err(q8err)?;
                    gemv_q8_sel_l(s, lanc, addr(gate), g.d_inner(), e, &scr.xn, t_z).map_err(q8err)?;
                    cam_kernels::cam_matvec((&mut *t_al).partition([ROUTER_BM]), &*alpha, &scr.xn).generics(gen.clone()).lanca(s, lanc, OpPerfil::Kernel).map_err(cuda)?;
                    cam_kernels::cam_matvec((&mut *t_be).partition([ROUTER_BM]), &*beta, &scr.xn).generics(gen).lanca(s, lanc, OpPerfil::Kernel).map_err(cuda)?;
                }
                drop(perfil_proj);
                // SAFETY: contrato de `passo_l`: `rg`, `t_*` e `gdn` vivem até a descida de `sa` (a espera do S1, em `passo_interno`, antes de qualquer leitura de `gn`/estado
                // ou de soltar o rascunho); este é o único acesso ao estado e ao rascunho da camada (`&mut`), e a espera é na mesma stream `s`; um erro propaga por `?`
                // e `CamadaGpu::passo` espera a stream e marca a camada inutilizada antes de soltar qualquer coisa. Em `Sync` nada fica pendente.
                unsafe { gdn.passo_l(s, lanc, rg, t_qkv, t_z, t_al, t_be) }.map_err(|er| ErroCamadaGpu::Gdn(er.to_string()))?;
                let _perfil_proj = crate::perfil_g6::escopo(crate::perfil_g6::Comp::GdnProj);
                // SAFETY: `ssm_out` `[n_embd][d_inner]` conferida em `novo`; `gn` tem `d_inner` floats (rascunho da GDN); `sa` tem `n_embd`.
                unsafe { gemv_q8_sel_l(s, lanc, addr(out), e, g.d_inner(), rg.gn(), &mut scr.sa).map_err(q8err)? };
                baixa(s, &scr.sa, e)
            }
            (Mixer::Atn { atn, q, k, v, o }, DimsMixer::Atn(a)) => {
                if chain {
                    return attn_chained(s, scr, atn, [&*q, &*k, &*v, &*o], a, e);
                }
                let (Some(t_q), Some(t_k), Some(t_v), Some(t_ap), Some(ra)) = (scr.qfull.as_mut(), scr.kp.as_mut(), scr.vp.as_mut(), scr.ap.as_mut(), scr.atn.as_mut()) else {
                    return Err(forma("rascunho sem a parte da atenção"));
                };
                let (qd, kvd) = (a.q_dim(), a.kv_dim());
                let perfil_proj = crate::perfil_g6::escopo(crate::perfil_g6::Comp::AtnProj);
                // SAFETY: como acima; `attn_q` `[2 * qd][n_embd]`, `attn_k` e `attn_v` `[kvd][n_embd]` conferidas em `novo`.
                unsafe {
                    gemv_q8_sel_l(s, Lanc::Sync, addr(q), 2 * qd, e, &scr.xn, t_q).map_err(q8err)?;
                    gemv_q8_sel_l(s, Lanc::Sync, addr(k), kvd, e, &scr.xn, t_k).map_err(q8err)?;
                    gemv_q8_sel_l(s, Lanc::Sync, addr(v), kvd, e, &scr.xn, t_v).map_err(q8err)?;
                }
                let (hq, hk, hv) = (baixa(s, t_q, 2 * qd)?, baixa(s, t_k, kvd)?, baixa(s, t_v, kvd)?);
                let perfil_cpu = crate::perfil_g6::cpu(crate::perfil_g6::Comp::AtnProj);
                confere_finito("q/k/v", &hq)?;
                confere_finito("q/k/v", &hk)?;
                confere_finito("q/k/v", &hv)?;
                drop(perfil_cpu);
                drop(perfil_proj);
                crate::perfil_seg::marca(crate::perfil_seg::Seg::AtnQkv);
                let perfil_nucleo = crate::perfil_g6::escopo(crate::perfil_g6::Comp::AtnNucleo);
                // SAFETY: contrato de `passo_l`: `ra`, `atn` e os vetores do host vivem até `le_saidas` logo abaixo (descida que espera `s`); nenhum outro acesso ao rascunho
                // ou ao cache K/V antes disso (`&mut`); mesma stream; em erro `passo_l` já espera a stream e marca a camada inutilizada.
                unsafe { atn.passo_l(s, lanc, ra, &hq, &hk, &hv) }.map_err(|er| ErroCamadaGpu::Atn(er.to_string()))?;
                let ap = ra.le_saidas(s).map_err(|er| ErroCamadaGpu::Atn(er.to_string()))?.att_porta;
                if ap.len() != qd {
                    return Err(forma(format!("att_porta com {} valores, esperado {qd}", ap.len())));
                }
                confere_finito("att_porta", &ap)?;
                crate::perfil_seg::marca(crate::perfil_seg::Seg::AtnNucleo);
                drop(perfil_nucleo);
                let _perfil_proj = crate::perfil_g6::escopo(crate::perfil_g6::Comp::AtnProj);
                sobe_em(s, t_ap, &ap)?;
                // SAFETY: `attn_output` `[n_embd][qd]` conferida em `novo`; `ap` tem `qd` floats; `sa` tem `n_embd`.
                unsafe { gemv_q8_sel_l(s, Lanc::Sync, addr(o), e, qd, t_ap, &mut scr.sa).map_err(q8err)? };
                baixa(s, &scr.sa, e)
            }
            _ => Err(forma("mixer de outro tipo que as dimensões")),
        }
    }
}

/// G17 (`LASTRO_ATTN_CHAIN=on`, só com `LASTRO_ENCADEIA=on`): o mixer de atenção inteiro na stream, com UMA descida. Mesmos kernels, mesmos argumentos e
/// mesma ordem do caminho `off`; o que muda: q, k e v ficam no device (cópias device a device para o rascunho da atenção no lugar de descer e subir), a tabela
/// RoPE e `lens` sobem sem esperar, `att_porta` vai por cópia device a device para a entrada de `o`, e as quatro conferências de finitude viram contadores no
/// device lidos na mesma descida de `sa` (ver `attn_chain`). `w` = pesos `[q, k, v, o]`.
fn attn_chained(s: &Arc<Stream>, scr: &mut CamadaRascunho, atn: &mut AtnGpu, w: [&Tensor<u8>; 4], a: &DimsAtn, e: usize) -> Result<Vec<f32>, ErroCamadaGpu> {
    let (Some(t_q), Some(t_k), Some(t_v), Some(t_ap), Some(ra), Some(flags)) = (scr.qfull.as_mut(), scr.kp.as_mut(), scr.vp.as_mut(), scr.ap.as_mut(), scr.atn.as_mut(), scr.chain_flags.as_mut()) else {
        return Err(forma("rascunho sem a parte da atenção"));
    };
    let [wq, wk, wv, wo] = w;
    let [f_q, f_k, f_v, f_ap] = flags;
    let (qd, kvd) = (a.q_dim(), a.kv_dim());
    // os buffers do host das subidas enfileiradas são declarados ANTES da pendência: no erro ela espera a stream (Drop) antes de eles serem soltos
    let table = atn.rope_table_next();
    let lens = [i32::try_from(atn.posicoes() + 1).map_err(|_| forma("posição não cabe em i32"))?];
    let mut pend = crate::encadeia::Pendencia::nova(crate::encadeia::EsperaStream(s));
    pend.lancou();
    // gancho só de teste (`attn_chain::inject_nonfinite_once`): um NaN plantado no device no vetor de um dos contadores
    let inject = crate::attn_chain::take_injection();
    let perfil_proj = crate::perfil_g6::escopo(crate::perfil_g6::Comp::AtnProj);
    // SAFETY: as matrizes têm os bytes conferidos em `novo` (`attn_q` `[2 * qd][n_embd]`, `attn_k` e `attn_v` `[kvd][n_embd]`, `attn_output` `[n_embd][qd]`) e
    // vivem em `self`; os destinos têm as formas do rascunho (`qfull` 2 * qd, `kp`/`vp` kvd, `ap` qd, `sa` n_embd, contadores 1); tudo fica pendente na stream
    // `s` e os campos do rascunho, o estado da atenção e `table`/`lens` vivem e não são escritos por mais ninguém até a `baixa_varias` abaixo (ou até a espera
    // da pendência no erro); contrato de `step_chained`: `table` e `lens` são os da posição corrente; em erro, `CamadaGpu::passo` espera a stream e marca a
    // camada inutilizada.
    let perfil_nucleo;
    unsafe {
        gemv_q8_sel_l(s, Lanc::Async, addr(wq), 2 * qd, e, &scr.xn, t_q).map_err(q8err)?;
        gemv_q8_sel_l(s, Lanc::Async, addr(wk), kvd, e, &scr.xn, t_k).map_err(q8err)?;
        gemv_q8_sel_l(s, Lanc::Async, addr(wv), kvd, e, &scr.xn, t_v).map_err(q8err)?;
        match inject {
            Some(0) => crate::attn_chain::poison_first(s, t_q).map_err(forma)?,
            Some(1) => crate::attn_chain::poison_first(s, t_k).map_err(forma)?,
            Some(2) => crate::attn_chain::poison_first(s, t_v).map_err(forma)?,
            _ => {}
        }
        crate::attn_chain::count_nonfinite(s, Lanc::Async, f_q, t_q).map_err(forma)?;
        crate::attn_chain::count_nonfinite(s, Lanc::Async, f_k, t_k).map_err(forma)?;
        crate::attn_chain::count_nonfinite(s, Lanc::Async, f_v, t_v).map_err(forma)?;
        drop(perfil_proj);
        crate::perfil_seg::marca(crate::perfil_seg::Seg::AtnQkv);
        perfil_nucleo = crate::perfil_g6::escopo(crate::perfil_g6::Comp::AtnNucleo);
        atn.step_chained(s, ra, t_q, t_k, t_v, &table, &lens).map_err(|er| ErroCamadaGpu::Atn(er.to_string()))?;
    }
    // Daqui em diante o núcleo já está na fila para gravar a linha desta posição no cache. QUALQUER erro (CUDA na fila, na descida ou na forma) passa pelo
    // descarte da linha antes de voltar: um NaN ou Inf deixado nela contaminaria o primeiro passo depois do `reset` (peso zero vezes NaN é NaN).
    let rest = (|| -> Result<(Vec<f32>, [f32; 4]), ErroCamadaGpu> {
        // SAFETY: o mesmo contrato do bloco acima (tudo na stream `s`, vivo até a `baixa_varias` ou até a espera da pendência no erro).
        unsafe {
            ra.copy_att_porta(s, t_ap).map_err(|er| ErroCamadaGpu::Atn(er.to_string()))?;
            if inject == Some(3) {
                crate::attn_chain::poison_first(s, t_ap).map_err(forma)?;
            }
            crate::attn_chain::count_nonfinite(s, Lanc::Async, f_ap, t_ap).map_err(forma)?;
            crate::perfil_seg::marca(crate::perfil_seg::Seg::AtnNucleo);
            drop(perfil_nucleo);
            let _perfil_proj = crate::perfil_g6::escopo(crate::perfil_g6::Comp::AtnProj);
            gemv_q8_sel_l(s, Lanc::Async, addr(wo), e, qd, t_ap, &mut scr.sa).map_err(q8err)?;
        }
        // a ÚNICA espera do mixer: `sa` e os quatro contadores
        let mut v = crate::rascunho_fixo::baixa_varias(s, &[(&scr.sa, e), (&*f_q, 1), (&*f_k, 1), (&*f_v, 1), (&*f_ap, 1)]).map_err(forma)?.into_iter();
        pend.esperou();
        let (Some(sa), Some(cq), Some(ck), Some(cv), Some(cap)) = (v.next(), v.next(), v.next(), v.next(), v.next()) else {
            return Err(forma("baixa_varias devolveu menos de cinco vetores"));
        };
        Ok((sa, [cq[0], ck[0], cv[0], cap[0]]))
    })();
    let (sa, counts) = match rest {
        Ok(v) => v,
        Err(er) => {
            // a pendência ainda não foi marcada como esperada se a descida falhou: o descarte abaixo espera a stream antes de zerar
            return Err(match atn.discard_last_position(s) {
                Ok(()) => er,
                Err(d) => forma(format!("{er}; e a linha do cache não pôde ser zerada: {d}")),
            });
        }
    };
    if let Err(m) = crate::attn_chain::check_counts(&counts) {
        // o núcleo já gravou a linha desta posição no cache com o valor não finito: zera de novo (o cache só guarda finitos) antes de devolver o erro
        return Err(match atn.discard_last_position(s) {
            Ok(()) => forma(m),
            Err(er) => forma(format!("{m}; e a linha do cache não pôde ser zerada: {er}")),
        });
    }
    crate::attn_chain::count_call();
    Ok(sa)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::orcamento_g4::FormatoKv;

    fn gdn() -> DimsGdn {
        DimsGdn { d_conv: 4, n_k: 16, n_v: 32, head: 128, eps: 1e-6 }
    }
    fn atn() -> DimsAtn {
        DimsAtn { n_head: 16, n_kv: 2, head: 256, n_rot: 64, rope_base: 1e7, sections: [11, 11, 10, 0], eps: 1e-6, max_len: 64, formato: FormatoKv::F32 }
    }
    fn moe() -> DimsMoe {
        DimsMoe { n_embd: 2048, n_expert: 128, n_usados: 8, n_ff_exp: 512, n_ff_shexp: 512 }
    }
    fn camada(m: DimsMixer) -> DimsCamada {
        DimsCamada { n_embd: 2048, eps: 1e-6, mixer: m, moe: moe() }
    }

    #[test]
    fn dimensoes_do_groot_validam_e_os_bytes_batem() {
        let g = camada(DimsMixer::Gdn(gdn()));
        g.valida().unwrap();
        // normas 2 x 2048 x 4; qkv 8192x2048, gate 4096x2048, out 2048x4096 em Q8_0; alpha e beta 32x2048 F32; roteador, porta e shared expert
        let q8 = |l: usize, c: usize| l * (c / 32 * 34);
        let nucleo_gdn = 4 * (8192 * 4 + 32 + 32 + 128);
        assert_eq!(nucleo_gdn, 131_840);
        let esp = 2 * 2048 * 4 + q8(8192, 2048) + q8(4096, 2048) + q8(2048, 4096) + 2 * 32 * 2048 * 4 + nucleo_gdn + moe().bytes_vram_pesos().unwrap();
        assert_eq!(g.bytes_vram_pesos(), Some(esp));
        let a = camada(DimsMixer::Atn(atn()));
        a.valida().unwrap();
        let nucleo_atn = 4 * (256 + 256);
        assert_eq!(nucleo_atn, 2048);
        let esp = 2 * 2048 * 4 + q8(8192, 2048) + 2 * q8(512, 2048) + q8(2048, 4096) + nucleo_atn + moe().bytes_vram_pesos().unwrap();
        // acréscimo total sobre a conta sem os núcleos: 30 camadas GDN e 10 de atenção
        assert_eq!(30 * 131_840 + 10 * 2048, 3_975_680);
        assert_eq!(a.bytes_vram_pesos(), Some(esp));
    }

    #[test]
    fn dimensoes_recusadas_sem_panic() {
        let g = camada(DimsMixer::Gdn(gdn()));
        let a = camada(DimsMixer::Atn(atn()));
        for d in [
            DimsCamada { n_embd: 0, ..g },
            DimsCamada { n_embd: 1000, ..g },
            DimsCamada { n_embd: 128, ..g },
            DimsCamada { eps: 0.0, ..g },
            DimsCamada { eps: f32::NAN, ..g },
            DimsCamada { eps: 1e-5, ..g },
            DimsCamada { moe: DimsMoe { n_embd: 1024, ..moe() }, ..g },
            DimsCamada { mixer: DimsMixer::Gdn(DimsGdn { n_v: 4, n_k: 4, ..gdn() }), ..g },
            DimsCamada { mixer: DimsMixer::Atn(DimsAtn { formato: FormatoKv::F16, ..atn() }), ..a },
            DimsCamada { mixer: DimsMixer::Atn(DimsAtn { eps: 1e-5, ..atn() }), ..a },
            DimsCamada { n_embd: usize::MAX, ..g },
        ] {
            assert!(d.valida().is_err(), "{d:?}");
        }
        assert!(DimsCamada { n_embd: 1 << 40, ..g }.bytes_vram_pesos().is_none() || DimsCamada { n_embd: 1 << 40, ..g }.valida().is_err());
    }

    #[test]
    fn gdn_dims_com_overflow_dao_erro_e_none_sem_panic() {
        let g = camada(DimsMixer::Gdn(gdn()));
        let casos = [
            // n_v * head transborda (n_v potência de dois)
            DimsGdn { n_v: 1usize << 63, n_k: 16, head: 128, ..gdn() },
            // 2 * n_k * head transborda
            DimsGdn { n_v: 1, n_k: 2, head: 1usize << 62, ..gdn() },
            // cada parcela cabe, a soma dos canais não
            DimsGdn { n_v: 2, n_k: 1, head: 1usize << 62, ..gdn() },
        ];
        for d in casos {
            assert!(gdn_dims_checadas(&d).is_none(), "{d:?}");
            let c = DimsCamada { mixer: DimsMixer::Gdn(d), ..g };
            assert!(matches!(c.valida(), Err(ErroCamadaGpu::Forma(_))), "{d:?}");
            assert!(c.bytes_vram_pesos().is_none(), "{d:?}");
        }
        assert_eq!(gdn_dims_checadas(&gdn()), Some((4096, 8192)));
    }

    #[test]
    fn reset_marca_antes_e_so_limpa_no_sucesso() {
        let mut inutil = false;
        let mut viu = None;
        // sucesso: a marca está ligada durante o reset e sai depois
        reset_marcando(&mut inutil, || Ok(())).unwrap();
        assert!(!inutil);
        // falha na segunda operação: a marca fica
        let mut feitas = 0;
        let r = reset_marcando(&mut inutil, || {
            feitas += 1;
            viu = Some(true);
            Err(forma("segunda operação falhou"))
        });
        assert!(r.is_err() && inutil && feitas == 1 && viu == Some(true));
        // uma camada já inutilizada continua assim se o reset seguinte também falhar, e se recupera quando ele dá certo
        assert!(reset_marcando(&mut inutil, || Err(forma("x"))).is_err() && inutil);
        reset_marcando(&mut inutil, || Ok(())).unwrap();
        assert!(!inutil);
    }

    #[test]
    fn soma_e_a_soma_ieee_elemento_a_elemento() {
        let a = [1.0f32, 1e30, -0.0];
        let b = [2.0f32, 1e30, 0.0];
        let s = soma(&a, &b);
        assert_eq!(s[0], 3.0);
        assert_eq!(s[1], 2e30);
        assert!(s[2] == 0.0);
        assert!(finito(&s));
        assert!(confere_finito("x", &[1.0, f32::NAN]).is_err());
        assert!(confere_finito("x", &[f32::INFINITY]).is_err());
    }

    #[test]
    fn bytes_q8_recusa_zero_nao_multiplo_e_mais_de_2_gib() {
        assert_eq!(bytes_q8(8, 64), Some(8 * 2 * 34));
        assert_eq!(bytes_q8(8, 0), None);
        assert_eq!(bytes_q8(8, 33), None);
        assert_eq!(bytes_q8(usize::MAX, 64), None);
        assert_eq!(bytes_q8(1 << 24, 4096), None);
    }
}
