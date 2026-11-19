//! G4a: o núcleo recorrente da camada Gated DeltaNet (GDN) do `qwen35moe` (Groot) na GPU, em F32, com o estado por camada na VRAM.
//!
//! Escopo (e só ele): da saída das projeções (`qkv`, `z`, `alpha`, `beta`, já calculadas) até a entrada da projeção de saída
//! (`ssm_out`): porta (`sigmoid(beta)`, `softplus(alpha + dt_bias) * ssm_a`), convolução causal de janela 4 com SiLU e estado de
//! 3 passos, normalização L2 de q e k, regra delta recorrente com o estado `S[j][i]` por cabeça de v, e a norma RMS com porta
//! `rms(out_h) * ssm_norm * silu(z)`. As projeções Q8_0 (kernel do G1g) e a ligação ao `motor/` ficam para as etapas seguintes
//! (`qual-runs/G4-GPU-20261115/PLANO-ETAPAS.md`). A referência de cada fórmula é `qwen35.rs::Camada::gdn` (CPU, F32); este módulo
//! não importa nem altera esse arquivo.
//!
//! Padrão do crate: kernels Tile do cutile-rs (como `gpu::kernels` e `q8_gpu::q8_kernels`), sem `.cu`, sem `build.rs`.
//!
//! # Layouts na VRAM (diferem do CPU de propósito; os ajudantes [`planos_conv`] e [`conv_estado_de_planos`] fazem a ida e a volta)
//! - pesos da convolução: `[4, canais]` (plano `i` = peso `i` de cada canal; o GGUF e o CPU guardam `[canal][4]`);
//! - estado da convolução: `[3, canais]` (plano `i` = o `i`-ésimo passo guardado, o mais antigo primeiro; o CPU guarda `[canal][3]`);
//! - estado recorrente: `[n_v * head, head]`, linha `h * head + j`, coluna `i` (= `estado[j][i]` do CPU, mesmo layout do `new_state` despejado).
//!
//! # Estado e rascunho
//! Cada kernel tem UMA saída (o cutile não foi exercitado com duas saídas `&mut` neste crate). O estado novo sai num rascunho
//! ([`GdnRascunho`], compartilhável entre camadas: 2 MiB + 128 KiB + vetores) e é copiado device-para-device para o estado da camada
//! (mesmo padrão da cópia do KV em `gpu_model`). O custo é uma cópia de ~2 MiB por camada GDN por token.
//!
//! # Ordem das somas
//! Os produtos escalares (`S·k`, `S·q`, soma dos quadrados) são `reduce_sum` do Tile IR: a árvore é do compilador e NÃO é fixada
//! aqui, como no G1g. O CPU usa 8 acumuladores (`dot_f32`) e soma dos quadrados em f64; a diferença entre as duas ordens é o que o
//! critério da janela mede, com limite tirado da calibração em CPU (ver `CRITERIO.md`).
#![allow(unsafe_code)]
use cuda_core::Stream;
use crate::encadeia::{Lanc, Lanca};
use crate::perfil_g6::{Op as OpPerfil, SyncOp};
use cutile::prelude::*;
use cutile::tensor::{PartitionMut, Reshape};
use std::sync::Arc;

/// Linhas de estado (índices `j`) por bloco de lançamento do kernel recorrente.
pub const RB: usize = 16;
/// Largura de passos da janela da convolução (o kernel é fixo em 3 passos de estado + o token novo).
pub const D_CONV: usize = 4;

#[cutile::module]
pub mod gdn_kernels {
    use cutile::core::*;

    /// Portas por cabeça de v: linha 0 = `softplus(alpha + dt_bias) * ssm_a` (a conta do `ggml_softplus`: `x` acima de 20, senão
    /// `ln(1 + e^x)`, com `ln_1p` por Kahan), linha 1 = `sigmoid(beta)`. Um bloco, `NV` cabeças.
    #[cutile::entry(unchecked_accesses = true)]
    unsafe fn gdn_gates<const NV: i32>(
        out: &mut Tensor<f32, { [2, NV] }>,
        alpha: &Tensor<f32, { [-1] }>,
        beta: &Tensor<f32, { [-1] }>,
        dt_bias: &Tensor<f32, { [-1] }>,
        ssm_a: &Tensor<f32, { [-1] }>,
    ) {
        let ta: Tile<f32, { [NV] }> = alpha.partition(const_shape![NV]).load([0i32]);
        let tb: Tile<f32, { [NV] }> = beta.partition(const_shape![NV]).load([0i32]);
        let td: Tile<f32, { [NV] }> = dt_bias.partition(const_shape![NV]).load([0i32]);
        let tm: Tile<f32, { [NV] }> = ssm_a.partition(const_shape![NV]).load([0i32]);
        let one: Tile<f32, { [NV] }> = constant(1.0f32, const_shape![NV]);
        let lim: Tile<f32, { [NV] }> = constant(20.0f32, const_shape![NV]);
        let sig: Tile<f32, { [NV] }> = one / (one + exp(negf(tb)));
        let x: Tile<f32, { [NV] }> = ta + td;
        // ln(1 + t) com t = e^x pelo truque de Kahan (`t * ln(u) / (u - 1)`, u = 1 + t arredondado): `log(1 + t)` direto perde
        // dígitos quando t é pequeno e estourava o limite nas portas reais (medido em CPU, ver tests/gdn_gpu.rs)
        let t: Tile<f32, { [NV] }> = exp(x);
        let u: Tile<f32, { [NV] }> = one + t;
        let du: Tile<f32, { [NV] }> = u - one;
        let zero: Tile<f32, { [NV] }> = constant(0.0f32, const_shape![NV]);
        let pos: Tile<bool, { [NV] }> = gt_tile(du, zero);
        let sp: Tile<f32, { [NV] }> = select(pos, (log(u) * t) / du, t);
        let big: Tile<bool, { [NV] }> = gt_tile(x, lim);
        let sp: Tile<f32, { [NV] }> = select(big, x, sp);
        let gate: Tile<f32, { [NV] }> = sp * tm;
        let mut po: PartitionMut<f32, { [1, NV] }> = out.partition_mut(const_shape![1, NV]);
        po.store(gate.reshape(const_shape![1, NV]), [0i32, 0i32]);
        po.store(sig.reshape(const_shape![1, NV]), [1i32, 0i32]);
    }

    /// Convolução causal por canal, `CB` canais por bloco. Entradas: estado `[3, canais]`, pesos `[4, canais]`, `x = qkv` `[canais]`.
    /// Saída `[4, canais]`: linhas 0 a 2 = estado novo (`est1`, `est2`, `x`), linha 3 = `silu(est0*w0 + est1*w1 + est2*w2 + x*w3)`,
    /// somado nessa ordem (a do CPU). A grade tem um bloco de linhas e `canais / CB` de colunas: o bloco é `pid.1`.
    #[cutile::entry(unchecked_accesses = true)]
    unsafe fn gdn_conv<const CB: i32>(out: &mut Tensor<f32, { [4, CB] }>, st: &Tensor<f32, { [-1, -1] }>, w: &Tensor<f32, { [-1, -1] }>, x: &Tensor<f32, { [-1] }>) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let pst = st.partition(const_shape![1, CB]);
        let pw = w.partition(const_shape![1, CB]);
        let e0: Tile<f32, { [1, CB] }> = pst.load([0i32, pid.1]);
        let e1: Tile<f32, { [1, CB] }> = pst.load([1i32, pid.1]);
        let e2: Tile<f32, { [1, CB] }> = pst.load([2i32, pid.1]);
        let w0: Tile<f32, { [1, CB] }> = pw.load([0i32, pid.1]);
        let w1: Tile<f32, { [1, CB] }> = pw.load([1i32, pid.1]);
        let w2: Tile<f32, { [1, CB] }> = pw.load([2i32, pid.1]);
        let w3: Tile<f32, { [1, CB] }> = pw.load([3i32, pid.1]);
        let tx: Tile<f32, { [1, CB] }> = x.partition(const_shape![CB]).load([pid.1]).reshape(const_shape![1, CB]);
        let mut s: Tile<f32, { [1, CB] }> = e0 * w0;
        s = s + e1 * w1;
        s = s + e2 * w2;
        s = s + tx * w3;
        let one: Tile<f32, { [1, CB] }> = constant(1.0f32, const_shape![1, CB]);
        let sil: Tile<f32, { [1, CB] }> = s / (one + exp(negf(s)));
        let mut po: PartitionMut<f32, { [1, CB] }> = out.partition_mut(const_shape![1, CB]);
        po.store(e1, [0i32, 0i32]);
        po.store(e2, [1i32, 0i32]);
        po.store(tx, [2i32, 0i32]);
        po.store(sil, [3i32, 0i32]);
    }

    /// Estado novo da regra delta: para a cabeça `h` de v e o bloco `rb` de `RB` linhas `j`:
    /// `S = S * exp(gate[h])`; `delta[j] = (v[j] - S[j]·k) * beta[h]`; `S[j][i] += k[i] * delta[j]`, com `k` = cabeça `h % NK` de k
    /// normalizada (`x / sqrt(sum(x^2) + eps)`). `conv` = saída da convolução `[q (NK*HK), k (NK*HK), v (NV*HK)]`; `VOFF` = índice
    /// (em tiles de `RB`) onde começa v; `SVB = HK / RB` blocos por cabeça. Grade: `NV * SVB`.
    #[cutile::entry(unchecked_accesses = true)]
    unsafe fn gdn_estado<const RB: i32, const HK: i32, const NK: i32, const SVB: i32, const VOFF: i32>(
        out: &mut Tensor<f32, { [RB, HK] }>,
        s: &Tensor<f32, { [-1, HK] }>,
        conv: &Tensor<f32, { [-1] }>,
        gate: &Tensor<f32, { [-1] }>,
        beta: &Tensor<f32, { [-1] }>,
        eps: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let h: i32 = pid.0 / SVB;
        let rb: i32 = pid.0 - h * SVB;
        let hk: i32 = h - (h / NK) * NK;
        let pc = conv.partition(const_shape![HK]);
        let k: Tile<f32, { [HK] }> = pc.load([NK + hk]);
        let k2: Tile<f32, { [1, HK] }> = (k * k).reshape(const_shape![1, HK]);
        let ss: Tile<f32, { [1] }> = reduce_sum(k2, 1i32);
        let ss: Tile<f32, { [] }> = ss.reshape(shape![]);
        let ss: f32 = tile_to_scalar(ss);
        let r: Tile<f32, { [] }> = sqrt(scalar_to_tile(ss + eps), rounding::NearestEven, ftz::Disabled);
        let r: f32 = tile_to_scalar(r);
        let r: f32 = 1.0f32 / r;
        let kn: Tile<f32, { [HK] }> = k * r.broadcast(const_shape![HK]);
        let kb: Tile<f32, { [RB, HK] }> = kn.reshape(const_shape![1, HK]).broadcast(const_shape![RB, HK]);
        let v: Tile<f32, { [RB] }> = conv.partition(const_shape![RB]).load([VOFF + h * SVB + rb]);
        let v: Tile<f32, { [RB, 1] }> = v.reshape(const_shape![RB, 1]);
        let g: Tile<f32, { [1, 1] }> = gate.partition(const_shape![1]).load([h]).reshape(const_shape![1, 1]);
        let b: Tile<f32, { [1, 1] }> = beta.partition(const_shape![1]).load([h]).reshape(const_shape![1, 1]);
        let st: Tile<f32, { [RB, HK] }> = s.partition(const_shape![RB, HK]).load([pid.0, 0i32]);
        let st: Tile<f32, { [RB, HK] }> = st * exp(g).broadcast(const_shape![RB, HK]);
        let kd: Tile<f32, { [RB] }> = reduce_sum(st * kb, 1i32);
        let kd: Tile<f32, { [RB, 1] }> = kd.reshape(const_shape![RB, 1]);
        let delta: Tile<f32, { [RB, 1] }> = (v - kd) * b.broadcast(const_shape![RB, 1]);
        let novo: Tile<f32, { [RB, HK] }> = st + kb * delta.broadcast(const_shape![RB, HK]);
        out.store(novo);
    }

    /// Saída da regra delta: `out[h*HK + j] = (S'[j] · q_h) * escala`, com `q` = cabeça `h % NK` de q normalizada como a de k, sobre o
    /// estado JÁ atualizado. Grade: `NV * SVB`; saída `[d_inner]` em tiles de `RB`.
    #[cutile::entry(unchecked_accesses = true)]
    unsafe fn gdn_saida<const RB: i32, const HK: i32, const NK: i32, const SVB: i32>(
        out: &mut Tensor<f32, { [RB] }>,
        s: &Tensor<f32, { [-1, HK] }>,
        conv: &Tensor<f32, { [-1] }>,
        eps: f32,
        escala: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let h: i32 = pid.0 / SVB;
        let hk: i32 = h - (h / NK) * NK;
        let q: Tile<f32, { [HK] }> = conv.partition(const_shape![HK]).load([hk]);
        let q2: Tile<f32, { [1, HK] }> = (q * q).reshape(const_shape![1, HK]);
        let ss: Tile<f32, { [1] }> = reduce_sum(q2, 1i32);
        let ss: Tile<f32, { [] }> = ss.reshape(shape![]);
        let ss: f32 = tile_to_scalar(ss);
        let r: Tile<f32, { [] }> = sqrt(scalar_to_tile(ss + eps), rounding::NearestEven, ftz::Disabled);
        let r: f32 = tile_to_scalar(r);
        let r: f32 = 1.0f32 / r;
        let qn: Tile<f32, { [HK] }> = q * r.broadcast(const_shape![HK]);
        let qb: Tile<f32, { [RB, HK] }> = qn.reshape(const_shape![1, HK]).broadcast(const_shape![RB, HK]);
        let st: Tile<f32, { [RB, HK] }> = s.partition(const_shape![RB, HK]).load([pid.0, 0i32]);
        let o: Tile<f32, { [RB] }> = reduce_sum(st * qb, 1i32);
        let o: Tile<f32, { [RB] }> = o.reshape(const_shape![RB]);
        out.store(o * escala.broadcast(const_shape![RB]));
    }

    /// Norma RMS com porta, uma cabeça de v por bloco: `rms(x_h) * w * silu(z_h)` (`rms(x) = x / sqrt(media(x^2) + eps)`), `HK` valores
    /// por cabeça. Soma dos quadrados em F32 (o CPU soma em f64).
    #[cutile::entry(unchecked_accesses = true)]
    unsafe fn gdn_norma_porta<const HK: i32>(out: &mut Tensor<f32, { [HK] }>, x: &Tensor<f32, { [-1] }>, z: &Tensor<f32, { [-1] }>, w: &Tensor<f32, { [-1] }>, eps: f32) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let tx: Tile<f32, { [HK] }> = x.partition(const_shape![HK]).load([pid.0]);
        let tz: Tile<f32, { [HK] }> = z.partition(const_shape![HK]).load([pid.0]);
        let tw: Tile<f32, { [HK] }> = w.partition(const_shape![HK]).load([0i32]);
        let sq: Tile<f32, { [1, HK] }> = (tx * tx).reshape(const_shape![1, HK]);
        let ss: Tile<f32, { [1] }> = reduce_sum(sq, 1i32);
        let ss: Tile<f32, { [] }> = ss.reshape(shape![]);
        let ss: f32 = tile_to_scalar(ss);
        let n: f32 = convert_scalar(HK);
        let r: Tile<f32, { [] }> = sqrt(scalar_to_tile(ss / n + eps), rounding::NearestEven, ftz::Disabled);
        let r: f32 = tile_to_scalar(r);
        let r: f32 = 1.0f32 / r;
        let one: Tile<f32, { [HK] }> = constant(1.0f32, const_shape![HK]);
        let sil: Tile<f32, { [HK] }> = tz / (one + exp(negf(tz)));
        out.store((tx * r.broadcast(const_shape![HK])) * tw * sil);
    }
}

/// Erro do módulo (forma recusada no host ou falha do cutile/CUDA).
#[derive(Debug)]
pub enum ErroGdnGpu {
    Forma(String),
    Cuda(String),
}

impl std::fmt::Display for ErroGdnGpu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ErroGdnGpu::Forma(m) => write!(f, "gdn_gpu: {m}"),
            ErroGdnGpu::Cuda(e) => write!(f, "gdn_gpu: {e}"),
        }
    }
}

impl std::error::Error for ErroGdnGpu {}

fn cuda<E: std::fmt::Debug>(e: E) -> ErroGdnGpu {
    ErroGdnGpu::Cuda(format!("{e:?}"))
}

fn forma(m: impl Into<String>) -> ErroGdnGpu {
    ErroGdnGpu::Forma(m.into())
}

/// Dimensões do GDN (lidas do GGUF pelo chamador: `ssm_conv_kernel`, `ssm_inner_size`, `ssm_state_size`, `ssm_group_count`,
/// `ssm_time_step_rank`; Groot: 4, 4096, 128, 16, 32).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DimsGdn {
    pub d_conv: usize,
    pub n_k: usize,
    pub n_v: usize,
    pub head: usize,
    pub eps: f32,
}

impl DimsGdn {
    pub fn d_inner(&self) -> usize {
        self.n_v * self.head
    }
    pub fn canais(&self) -> usize {
        self.d_inner() + 2 * self.n_k * self.head
    }
    /// Canais por bloco da convolução: a maior potência de dois até 256 que divide `canais`.
    pub fn cb(&self) -> usize {
        [256usize, 128, 64, 32, 16, 8, 4, 2, 1].into_iter().find(|c| self.canais() % c == 0).unwrap_or(1)
    }
    /// Confere o que os kernels supõem; erro (nunca pânico) se não vale.
    pub fn valida(&self) -> Result<(), ErroGdnGpu> {
        let p2 = |v: usize| v > 0 && v.is_power_of_two();
        if self.d_conv != D_CONV {
            return Err(forma(format!("d_conv {} (o kernel é fixo em {D_CONV})", self.d_conv)));
        }
        if self.n_k == 0 || self.n_v == 0 || self.n_v % self.n_k != 0 {
            return Err(forma(format!("cabeças n_k {} n_v {} incoerentes", self.n_k, self.n_v)));
        }
        if !p2(self.head) || self.head % RB != 0 {
            return Err(forma(format!("head {} precisa ser potência de dois e múltiplo de {RB}", self.head)));
        }
        if !p2(self.n_v) {
            return Err(forma(format!("n_v {} precisa ser potência de dois (tile das portas)", self.n_v)));
        }
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(forma(format!("eps {} inválido", self.eps)));
        }
        let cb = self.cb();
        if cb < 8 {
            return Err(forma(format!("{} canais: nenhum tile de 8 ou mais divide", self.canais())));
        }
        Ok(())
    }
    fn svb(&self) -> usize {
        self.head / RB
    }
    fn voff(&self) -> usize {
        2 * self.n_k * self.head / RB
    }
}

/// `[canal][d_conv]` (CPU/GGUF) para `[d_conv, canais]` (planos, o que o kernel lê).
pub fn planos_conv(w: &[f32], canais: usize, d_conv: usize) -> Vec<f32> {
    assert_eq!(w.len(), canais * d_conv);
    let mut p = vec![0f32; w.len()];
    for c in 0..canais {
        for i in 0..d_conv {
            p[i * canais + c] = w[c * d_conv + i];
        }
    }
    p
}

/// `[passos, canais]` (planos da GPU) para `[canal][passos]` (o layout do CPU e do dump `conv_state_last`).
pub fn conv_estado_de_planos(p: &[f32], canais: usize, passos: usize) -> Vec<f32> {
    assert_eq!(p.len(), canais * passos);
    let mut w = vec![0f32; p.len()];
    for c in 0..canais {
        for i in 0..passos {
            w[c * passos + i] = p[i * canais + c];
        }
    }
    w
}

/// Pesos F32 do GDN de uma camada, no layout do CPU/GGUF.
pub struct PesosGdn<'a> {
    /// `[canal][d_conv]` (GGUF `ssm_conv1d.weight`, dims `[d_conv, canais]`).
    pub conv1d: &'a [f32],
    pub dt_bias: &'a [f32],
    pub ssm_a: &'a [f32],
    /// `[head]` (`ssm_norm.weight`).
    pub norm: &'a [f32],
}

/// Rascunho dos lançamentos (um por motor, compartilhável entre as camadas GDN: cada passo o usa e termina antes da próxima camada).
pub struct GdnRascunho {
    conv_bloco: Tensor<f32>,
    ssm_novo: Tensor<f32>,
    portas: Tensor<f32>,
    gate: Arc<Tensor<f32>>,
    bsig: Arc<Tensor<f32>>,
    /// Saída da convolução com SiLU, `[canais]`.
    conv_silu: Tensor<f32>,
    /// Saída da regra delta antes da norma, `[d_inner]` (o `attn_output` do dump).
    gdn_out: Tensor<f32>,
    /// Saída da norma com porta, `[d_inner]` (entrada de `ssm_out`).
    gn: Tensor<f32>,
    d: DimsGdn,
}

/// Bytes de VRAM do rascunho: bloco da convolução `[4, canais]`, estado novo, `portas` + `gate` + `bsig` (4 * n_v floats), `conv_silu`, `gdn_out` e `gn`.
pub fn bytes_rascunho(d: &DimsGdn) -> usize {
    4 * (4 * d.canais() + d.n_v * d.head * d.head + 4 * d.n_v + d.canais() + 2 * d.d_inner())
}

/// Bytes de VRAM do estado de UMA camada GDN (conv `[3, canais]` + recorrente), sem rascunho nem pesos.
pub fn bytes_estado(d: &DimsGdn) -> usize {
    4 * (3 * d.canais() + d.n_v * d.head * d.head)
}

impl GdnRascunho {
    /// Saída da convolução com SiLU, `[canais]` (só leitura: a capacidade é do construtor).
    pub fn conv_silu(&self) -> &Tensor<f32> {
        &self.conv_silu
    }
    /// Saída da regra delta antes da norma, `[d_inner]` (o `attn_output` do dump).
    pub fn gdn_out(&self) -> &Tensor<f32> {
        &self.gdn_out
    }
    /// Saída da norma com porta, `[d_inner]` (entrada de `ssm_out`).
    pub fn gn(&self) -> &Tensor<f32> {
        &self.gn
    }
    pub fn novo(s: &Arc<Stream>, d: DimsGdn) -> Result<Self, ErroGdnGpu> {
        d.valida()?;
        let z = |dims: &[usize]| api::zeros::<f32>(dims).sync_op(s, OpPerfil::Aloca).map_err(cuda);
        Ok(Self {
            conv_bloco: z(&[4, d.canais()])?,
            ssm_novo: z(&[d.n_v * d.head, d.head])?,
            portas: z(&[2, d.n_v])?,
            gate: Arc::new(z(&[d.n_v])?),
            bsig: Arc::new(z(&[d.n_v])?),
            conv_silu: z(&[d.canais()])?,
            gdn_out: z(&[d.d_inner()])?,
            gn: z(&[d.d_inner()])?,
            d,
        })
    }
}

/// Uma camada GDN na GPU: pesos pequenos F32 e o estado (convolução e recorrente), tudo em F32.
pub struct GdnGpu {
    d: DimsGdn,
    conv_w: Tensor<f32>,
    dt_bias: Tensor<f32>,
    ssm_a: Tensor<f32>,
    norma: Tensor<f32>,
    conv_st: Arc<Tensor<f32>>,
    ssm: Arc<Tensor<f32>>,
}

fn sobe(s: &Arc<Stream>, v: &[f32], dims: &[usize]) -> Result<Tensor<f32>, ErroGdnGpu> {
    let t = api::copy_host_vec_to_device(&Arc::new(v.to_vec())).sync_op(s, OpPerfil::Sobe).map_err(cuda)?;
    if dims.len() == 1 {
        Ok(t)
    } else {
        t.reshape(dims).map_err(cuda)
    }
}

fn dim(t: &Tensor<f32>) -> Vec<usize> {
    t.shape().iter().map(|&v| v as usize).collect()
}

impl GdnGpu {
    /// Sobe os pesos e zera o estado (sequência nova).
    pub fn novo(s: &Arc<Stream>, d: DimsGdn, w: &PesosGdn) -> Result<Self, ErroGdnGpu> {
        d.valida()?;
        let (c, nv, h) = (d.canais(), d.n_v, d.head);
        for (nome, len, esp) in [("conv1d", w.conv1d.len(), c * d.d_conv), ("dt_bias", w.dt_bias.len(), nv), ("ssm_a", w.ssm_a.len(), nv), ("norm", w.norm.len(), h)] {
            if len != esp {
                return Err(forma(format!("{nome} com {len} valores, esperado {esp}")));
            }
        }
        if [w.conv1d, w.dt_bias, w.ssm_a, w.norm].iter().any(|v| v.iter().any(|x| !x.is_finite())) {
            return Err(forma("peso não finito"));
        }
        Ok(Self {
            d,
            conv_w: sobe(s, &planos_conv(w.conv1d, c, d.d_conv), &[d.d_conv, c])?,
            dt_bias: sobe(s, w.dt_bias, &[nv])?,
            ssm_a: sobe(s, w.ssm_a, &[nv])?,
            norma: sobe(s, w.norm, &[h])?,
            conv_st: Arc::new(api::zeros::<f32>(&[3, c]).sync_op(s, OpPerfil::Aloca).map_err(cuda)?),
            ssm: Arc::new(api::zeros::<f32>(&[nv * h, h]).sync_op(s, OpPerfil::Aloca).map_err(cuda)?),
        })
    }

    /// Volta o estado a zero (sequência nova).
    pub fn reset(&mut self, s: &Arc<Stream>) -> Result<(), ErroGdnGpu> {
        self.conv_st = Arc::new(api::zeros::<f32>(&[3, self.d.canais()]).sync_op(s, OpPerfil::Aloca).map_err(cuda)?);
        self.ssm = Arc::new(api::zeros::<f32>(&[self.d.n_v * self.d.head, self.d.head]).sync_op(s, OpPerfil::Aloca).map_err(cuda)?);
        Ok(())
    }

    /// Estado da convolução no layout do CPU (`[canal][3]`).
    pub fn le_conv(&self, s: &Arc<Stream>) -> Result<Vec<f32>, ErroGdnGpu> {
        let p = api::copy_device_to_host_vec(&self.conv_st).sync_op(s, OpPerfil::Baixa).map_err(cuda)?;
        Ok(conv_estado_de_planos(&p, self.d.canais(), 3))
    }

    /// Estado recorrente (`[n_v * head * head]`, o layout do `new_state`).
    pub fn le_ssm(&self, s: &Arc<Stream>) -> Result<Vec<f32>, ErroGdnGpu> {
        api::copy_device_to_host_vec(&self.ssm).sync_op(s, OpPerfil::Baixa).map_err(cuda)
    }

    /// Um token: do `qkv`, `z`, `alpha` e `beta` (brutos, antes de sigmoid e softplus) até `scr.gn`, atualizando o estado da camada.
    /// Cada lançamento espera a stream (`sync_on`): o objetivo desta etapa é medir a correção, não a latência.
    /// Saídas em `scr`: `conv_silu`, `gdn_out`, `gn`; as portas ficam em [`Self::le_portas`].
    pub fn passo(&mut self, s: &Arc<Stream>, scr: &mut GdnRascunho, qkv: &Tensor<f32>, z: &Tensor<f32>, alpha: &Tensor<f32>, beta: &Tensor<f32>) -> Result<(), ErroGdnGpu> {
        // SAFETY: `Sync` espera a stream a cada lançamento e no fim: nada fica pendente quando esta função retorna (o contrato de `passo_l` é trivial).
        unsafe { self.passo_l(s, Lanc::Sync, scr, qkv, z, alpha, beta) }
    }

    /// [`Self::passo`] com o modo de lançamento (G16 etapa 4): `Sync` é o passo de sempre (cada lançamento espera e o fim espera a stream); `Async` só enfileira os
    /// cinco kernels e as quatro cópias, SEM esperar.
    ///
    /// # Safety
    /// Em `Async` a função retorna com kernels e cópias PENDENTES na stream `s`, sem reter os empréstimos nem registrar dependência para acessos seguintes
    /// (o `async_on` libera as retenções de acesso dos tensores ao retornar). O chamador garante: (1) vida útil: `scr`, `qkv`, `z`, `alpha`, `beta` e `self`
    /// vivem, e nenhum é solto, até uma espera da MESMA stream `s`; (2) exclusão de acessos: nenhum outro acesso (host ou outra stream) lê ou escreve o
    /// estado (`conv_st`, `ssm`), `scr.gn` ou os buffers do rascunho antes dessa espera; (3) espera: uma descida (que sincroniza `s`) antes de ler `gn` ou o
    /// estado, e antes de soltar o rascunho; (4) erro: se retornar `Err` com lançamentos já enfileirados, o chamador espera `s` antes de soltar qualquer coisa.
    /// Em `Sync` nenhuma dessas obrigações existe.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn passo_l(&mut self, s: &Arc<Stream>, lanc: Lanc, scr: &mut GdnRascunho, qkv: &Tensor<f32>, z: &Tensor<f32>, alpha: &Tensor<f32>, beta: &Tensor<f32>) -> Result<(), ErroGdnGpu> {
        let d = self.d;
        if scr.d != d {
            return Err(forma("rascunho de outras dimensões"));
        }
        let (c, nv, h, dn) = (d.canais(), d.n_v, d.head, d.d_inner());
        for (nome, t, esp) in [("qkv", qkv, c), ("z", z, dn), ("alpha", alpha, nv), ("beta", beta, nv)] {
            if dim(t) != [esp] {
                return Err(forma(format!("{nome} com forma {:?}, esperado [{esp}]", dim(t))));
            }
        }
        let cb = d.cb();
        let _perfil = crate::perfil_g6::escopo(crate::perfil_g6::Comp::GdnNucleo);
        // SAFETY (todos os lançamentos e cópias): `unchecked_accesses`: as formas foram conferidas acima e na construção (múltiplos dos
        // tiles); cada lançamento espera a stream, então nada fica pendente quando um tensor sai de escopo; as cópias são na mesma
        // stream, em ordem, e os tamanhos são os das alocações.
        unsafe {
            gdn_kernels::gdn_gates((&mut scr.portas).partition([2, nv]), alpha, beta, &self.dt_bias, &self.ssm_a)
                .generics(vec![nv.to_string()])
                .lanca(s, lanc, OpPerfil::Kernel)
                .map_err(cuda)?;
            gdn_kernels::gdn_conv((&mut scr.conv_bloco).partition([4, cb]), &self.conv_st, &self.conv_w, qkv)
                .generics(vec![cb.to_string()])
                .lanca(s, lanc, OpPerfil::Kernel)
                .map_err(cuda)?;
            let blk = scr.conv_bloco.device_pointer().cu_deviceptr() as u64;
            cuda_core::memcpy_dtod_async::<f32>(self.conv_st.device_pointer().cu_deviceptr() as u64, blk, 3 * c, s).map_err(cuda)?;
            cuda_core::memcpy_dtod_async::<f32>(scr.conv_silu.device_pointer().cu_deviceptr() as u64, blk + (3 * c * 4) as u64, c, s).map_err(cuda)?;
            // as portas: linha 0 = gate, linha 1 = beta; os kernels leem cada uma como vetor `[nv]` por ponteiro de tensor, então
            // copio as duas linhas para tensores próprios
            let pt = scr.portas.device_pointer().cu_deviceptr() as u64;
            cuda_core::memcpy_dtod_async::<f32>(scr.gate.device_pointer().cu_deviceptr() as u64, pt, nv, s).map_err(cuda)?;
            cuda_core::memcpy_dtod_async::<f32>(scr.bsig.device_pointer().cu_deviceptr() as u64, pt + (nv * 4) as u64, nv, s).map_err(cuda)?;
            let (rb, hk, nk, svb, voff) = (RB, h, d.n_k, d.svb(), d.voff());
            gdn_kernels::gdn_estado((&mut scr.ssm_novo).partition([rb, hk]), &self.ssm, &scr.conv_silu, &scr.gate, &scr.bsig, d.eps)
                .generics(vec![rb.to_string(), hk.to_string(), nk.to_string(), svb.to_string(), voff.to_string()])
                .lanca(s, lanc, OpPerfil::Kernel)
                .map_err(cuda)?;
            cuda_core::memcpy_dtod_async::<f32>(self.ssm.device_pointer().cu_deviceptr() as u64, scr.ssm_novo.device_pointer().cu_deviceptr() as u64, nv * h * h, s).map_err(cuda)?;
            gdn_kernels::gdn_saida((&mut scr.gdn_out).partition([rb]), &self.ssm, &scr.conv_silu, d.eps, 1.0f32 / (h as f32).sqrt())
                .generics(vec![rb.to_string(), hk.to_string(), nk.to_string(), svb.to_string()])
                .lanca(s, lanc, OpPerfil::Kernel)
                .map_err(cuda)?;
            gdn_kernels::gdn_norma_porta((&mut scr.gn).partition([h]), &scr.gdn_out, z, &self.norma, d.eps)
                .generics(vec![h.to_string()])
                .lanca(s, lanc, OpPerfil::Kernel)
                .map_err(cuda)?;
            crate::encadeia::sincroniza_se_sync(s, lanc).map_err(cuda)?;
        }
        Ok(())
    }

    /// `(gate, sigmoid(beta))` do último passo.
    pub fn le_portas(&self, s: &Arc<Stream>, scr: &GdnRascunho) -> Result<(Vec<f32>, Vec<f32>), ErroGdnGpu> {
        let g = api::copy_device_to_host_vec(&scr.gate).sync_op(s, OpPerfil::Baixa).map_err(cuda)?;
        let b = api::copy_device_to_host_vec(&scr.bsig).sync_op(s, OpPerfil::Baixa).map_err(cuda)?;
        Ok((g, b))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn groot() -> DimsGdn {
        DimsGdn { d_conv: 4, n_k: 16, n_v: 32, head: 128, eps: 1e-6 }
    }

    #[test]
    fn dimensoes_do_groot() {
        let d = groot();
        d.valida().unwrap();
        assert_eq!(d.d_inner(), 4096);
        assert_eq!(d.canais(), 8192);
        assert_eq!(d.cb(), 256);
        assert_eq!(d.svb(), 8);
        assert_eq!(d.voff(), 2 * 16 * 128 / 16);
        // o rascunho e o estado batem com o orcamento_g4 (65.863.680 B de estado em 30 camadas, F32)
        assert_eq!(30 * bytes_estado(&d), 30 * 4 * (3 * 8192 + 32 * 128 * 128));
    }

    #[test]
    fn dimensoes_recusadas() {
        let g = groot();
        for d in [
            DimsGdn { d_conv: 3, ..g },
            DimsGdn { n_k: 0, ..g },
            DimsGdn { n_k: 5, ..g },
            DimsGdn { head: 96, ..g },
            DimsGdn { head: 8, ..g },
            DimsGdn { n_v: 24, n_k: 8, ..g },
            DimsGdn { eps: 0.0, ..g },
            DimsGdn { eps: f32::NAN, ..g },
        ] {
            assert!(d.valida().is_err(), "{d:?}");
        }
    }

    #[test]
    fn bytes_do_rascunho_somam_as_oito_alocacoes() {
        let d = groot();
        let (c, nv, h, di) = (8192usize, 32usize, 128usize, 4096usize);
        // conv_bloco [4,c], ssm_novo [nv*h,h], portas [2,nv], gate [nv], bsig [nv], conv_silu [c], gdn_out [di], gn [di]
        assert_eq!(4 * (4 * c + nv * h * h + 2 * nv + nv + nv + c + di + di), 2_294_272);
        assert_eq!(bytes_rascunho(&d), 2_294_272);
    }

    #[test]
    fn planos_ida_e_volta() {
        let (c, k) = (10usize, 4usize);
        let w: Vec<f32> = (0..c * k).map(|i| i as f32).collect();
        let p = planos_conv(&w, c, k);
        assert_eq!(p[2 * c + 7], w[7 * k + 2]);
        assert_eq!(conv_estado_de_planos(&p, c, k), w);
    }
}
