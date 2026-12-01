//! G4b: o bloco de atenção do Qwen3.5 (`qwen35moe`, Groot) na GPU, em F32, com o KV cache por camada de atenção na VRAM.
//!
//! Escopo (e só ele): das projeções `q` (com a porta, `[n_head, 2 * head]`), `k` e `v` (brutas, já calculadas) até a entrada da
//! projeção de saída `wo`: norma RMS por cabeça em Q e K (`attn_q_norm`, `attn_k_norm`), IMRoPE (rotação dos pares `(i, i + n_rot/2)`
//! das `n_rot` primeiras dimensões, ângulos da tabela [`rope_tabela`]), escrita de K e V no cache da camada, atenção de decode GQA
//! (`n_head / n_kv` cabeças de Q por cabeça de KV, cabeça 256, softmax online em duas passadas) e a porta de saída `att * sigmoid(porta)`.
//!
//! # Decisão sobre as projeções (documentada em `qual-runs/G4B-ATENCAO-GPU-20261115/PLANO.md`)
//! As projeções `attn_q`, `attn_k`, `attn_v` e `attn_output` são Q8_0 e ficam FORA desta etapa, como em G4a: o chamador entrega `q`, `k`
//! e `v` brutos (calculados em CPU com o `gemv_q8_0` de F32, o mesmo do CPU de referência) e aplica `wo` em CPU sobre o `att` com porta que a
//! GPU devolve. Assim a medida da janela isola os operadores novos (norma, RoPE, cache, atenção, porta) com a MESMA entrada que o CPU de
//! referência, sem misturar o kernel Q8_0 do G1g (já validado em G1g; a integração dele é G4c/G4d).
//!
//! # KV cache
//! Por camada, dois tensores `[max_len, n_kv * head]` (K depois do RoPE e V cru), F32. [`FormatoKv`] vem do `orcamento_g4`: o caminho F16
//! existe só nas contas de bytes e no CPU (`Camada::usa_kv_f16`); na GPU é RECUSADO (`ErroAtnGpu::Forma`) porque a escolha de 32 ou 16
//! bits é do Breno e não foi tomada. `max_len` é múltiplo de [`ATTN_BN`] (a fatia da atenção) e a capacidade é conferida antes de qualquer
//! lançamento: o passo com `posicoes() == max_len` devolve erro sem tocar a GPU.
//!
//! # Segurança
//! Os kernels usam `unchecked_accesses`; as formas de tudo que eles tocam são fixadas na construção (`DimsAtn::valida`) e todos os buffers
//! de trabalho e o cache são campos PRIVADOS (só leitura por métodos que copiam para o host). Nada que o chamador possa substituir
//! muda uma capacidade depois de validada (achado P1 da revisão 222 do G4a).
//!
//! # Aritmética
//! Divisões são `/` (IEEE, `nearest_even`), nunca `true_div` (aproximada, com flush-to-zero; achado P3 da revisão 222). A ordem das somas
//! (`reduce_sum`, `reduce_max`) é do compilador e NÃO é fixada; o critério da janela mede o efeito, com limite tirado da calibração em CPU.
#![allow(unsafe_code)]
use crate::orcamento_g4::FormatoKv;
use cuda_core::Stream;
use crate::encadeia::{Lanc, Lanca};
use crate::perfil_g6::{Op as OpPerfil, SyncOp};
use cutile::prelude::*;
use cutile::tensor::{PartitionMut, Reshape};
use std::sync::Arc;

/// Posições do cache por fatia da atenção (o mesmo `BN` de `gpu_model`).
pub const ATTN_BN: usize = 64;
/// Blocos por cabeça na primeira passada da atenção (o mesmo `ATTN_NS` de `gpu_model`).
pub const ATTN_NS: usize = 64;

#[cutile::module]
pub mod atn_kernels {
    use cutile::core::*;

    /// Norma RMS por cabeça com peso: `x * (1 / sqrt(mean(x^2) + eps)) * w`, uma cabeça por bloco (a linha `pid.0` de `x`, coluna de
    /// tiles `col`: 0 para o Q de `[n_head, 2 * HD]` e para K, 1 seria a porta). `HD` valores por cabeça.
    #[cutile::entry(unchecked_accesses = true)]
    unsafe fn atn_norma<const HD: i32>(out: &mut Tensor<f32, { [1, HD] }>, x: &Tensor<f32, { [-1, -1] }>, w: &Tensor<f32, { [-1] }>, eps: f32, col: i32) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let tx: Tile<f32, { [1, HD] }> = x.partition(const_shape![1, HD]).load([pid.0, col]);
        let tw: Tile<f32, { [HD] }> = w.partition(const_shape![HD]).load([0i32]);
        let sq: Tile<f32, { [1, HD] }> = tx * tx;
        let ss: Tile<f32, { [1] }> = reduce_sum(sq, 1i32);
        let ss: Tile<f32, { [] }> = ss.reshape(shape![]);
        let ss: f32 = tile_to_scalar(ss);
        let n: f32 = convert_scalar(HD);
        let r: Tile<f32, { [] }> = sqrt(scalar_to_tile(ss / n + eps), rounding::NearestEven, ftz::Disabled);
        let r: f32 = tile_to_scalar(r);
        let r: f32 = 1.0f32 / r;
        out.store((tx * r.broadcast(const_shape![1, HD])) * tw.reshape(const_shape![1, HD]));
    }

    /// IMRoPE de uma cabeça por bloco: rotação dos pares `(i, i + HALF)` de `i` em `0..HALF` (`HALF = n_rot / 2`) com `cs = [cos; sin]`
    /// (`[2, HALF]`); as dimensões de `n_rot` em diante passam sem mudança (`NCH = HD / HALF` pedaços de `HALF`).
    /// `a = x0*c - x1*s`, `b = x0*s + x1*c` (sem FMA explícito, como o CPU fora do modo emulado).
    #[cutile::entry(unchecked_accesses = true)]
    unsafe fn atn_rope<const HD: i32, const HALF: i32, const NCH: i32>(out: &mut Tensor<f32, { [1, HD] }>, x: &Tensor<f32, { [-1, -1] }>, cs: &Tensor<f32, { [-1, -1] }>) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let px = x.partition(const_shape![1, HALF]);
        let x0: Tile<f32, { [1, HALF] }> = px.load([pid.0, 0i32]);
        let x1: Tile<f32, { [1, HALF] }> = px.load([pid.0, 1i32]);
        let pc = cs.partition(const_shape![1, HALF]);
        let c: Tile<f32, { [1, HALF] }> = pc.load([0i32, 0i32]);
        let s: Tile<f32, { [1, HALF] }> = pc.load([1i32, 0i32]);
        let mut po: PartitionMut<f32, { [1, HALF] }> = out.partition_mut(const_shape![1, HALF]);
        po.store(x0 * c - x1 * s, [0i32, 0i32]);
        po.store(x0 * s + x1 * c, [0i32, 1i32]);
        for j in 2i32..NCH {
            let resto: Tile<f32, { [1, HALF] }> = px.load([pid.0, j]);
            po.store(resto, [0i32, j]);
        }
    }

    /// Porta de saída: `out = att * sigmoid(porta)`, uma cabeça por bloco; a porta é a metade `[HD, 2 * HD)` da linha `pid.0` de `qf`
    /// (`[n_head, 2 * HD]`, a saída bruta de `attn_q`).
    #[cutile::entry(unchecked_accesses = true)]
    unsafe fn atn_porta<const HD: i32>(out: &mut Tensor<f32, { [1, HD] }>, att: &Tensor<f32, { [-1, -1] }>, qf: &Tensor<f32, { [-1, -1] }>) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let a: Tile<f32, { [1, HD] }> = att.partition(const_shape![1, HD]).load([pid.0, 0i32]);
        let g: Tile<f32, { [1, HD] }> = qf.partition(const_shape![1, HD]).load([pid.0, 1i32]);
        let one: Tile<f32, { [1, HD] }> = constant(1.0f32, const_shape![1, HD]);
        out.store(a * (one / (one + exp(negf(g)))));
    }

    /// Atenção de decode, primeira passada (divisão do KV, como o `attn_split` de `gpu.rs`, com a divisão final IEEE): o bloco `h * ns + sp`
    /// cuida da cabeça de Q `h` (cabeça de KV `h / G`) contra a fatia `sp` das posições do cache `[posições, kv * D]`. Escreve a saída
    /// normalizada na linha 0 e `m + ln l` na linha 1; um bloco sem posições sai com 0 e -inf (a segunda passada não o lê).
    #[cutile::entry(unchecked_accesses = true)]
    unsafe fn atn_split<const BN: i32, const D: i32, const G: i32>(
        out: &mut Tensor<f32, { [2, D] }>,
        q: &Tensor<f32, { [-1, D] }>,
        kc: &Tensor<f32, { [-1, -1] }>,
        vc: &Tensor<f32, { [-1, -1] }>,
        lens: &Tensor<i32, { [-1] }>,
        scale: f32,
        ns: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let h: i32 = pid.0 / ns;
        let sp: i32 = pid.0 - h * ns;
        let kvh: i32 = h / G;
        let len: i32 = tile_to_scalar(lens.partition(const_shape![1]).load([0i32]).reshape(const_shape![]));
        let tq: Tile<f32, { [1, D] }> = q.partition(const_shape![1, D]).load([h, 0i32]);
        let tq: Tile<f32, { [BN, D] }> = tq.broadcast(const_shape![BN, D]);
        let part_k = kc.partition(const_shape![BN, D]);
        let part_v = vc.partition(const_shape![BN, D]);
        let offs: Tile<i32, { [BN] }> = iota(const_shape![BN]);
        let offs: Tile<i32, { [1, BN] }> = offs.reshape(const_shape![1, BN]);
        let len_t: Tile<i32, { [1, BN] }> = broadcast_scalar(len, const_shape![1, BN]);
        let zero: Tile<f32, { [1, BN] }> = constant(0.0f32, const_shape![1, BN]);
        let ninf: Tile<f32, { [1, BN] }> = constant(f32::NEG_INFINITY, const_shape![1, BN]);
        let ts: Tile<f32, { [1, BN] }> = broadcast_scalar(scale, const_shape![1, BN]);
        let mut m_i: Tile<f32, { [1, 1] }> = constant(f32::NEG_INFINITY, const_shape![1, 1]);
        let mut l_i: Tile<f32, { [1, 1] }> = constant(0.0f32, const_shape![1, 1]);
        let mut acc: Tile<f32, { [1, D] }> = constant(0.0f32, const_shape![1, D]);
        let nb: i32 = ceil_div(len, BN);
        let per: i32 = ceil_div(nb, ns);
        let j0: i32 = sp * per;
        let j1: i32 = min(j0 + per, nb);
        for j in j0..j1 {
            let kt: Tile<f32, { [BN, D] }> = part_k.load([j, kvh]);
            let sc: Tile<f32, { [BN] }> = reduce_sum(kt * tq, 1i32);
            let sc: Tile<f32, { [1, BN] }> = sc.reshape(const_shape![1, BN]);
            let pos: Tile<i32, { [1, BN] }> = broadcast_scalar(j * BN, const_shape![1, BN]) + offs;
            let mask: Tile<bool, { [1, BN] }> = lt_tile(pos, len_t);
            let sc: Tile<f32, { [1, BN] }> = sc * ts + select(mask, zero, ninf);
            let mx: Tile<f32, { [1] }> = reduce_max(sc, 1i32);
            let m_new: Tile<f32, { [1, 1] }> = max_tile(m_i, mx.reshape(const_shape![1, 1]));
            let p: Tile<f32, { [1, BN] }> = exp(sc - m_new.broadcast(const_shape![1, BN]));
            let ps: Tile<f32, { [1] }> = reduce_sum(p, 1i32);
            let alpha: Tile<f32, { [1, 1] }> = exp(m_i - m_new);
            l_i = l_i * alpha + ps.reshape(const_shape![1, 1]);
            let vt: Tile<f32, { [BN, D] }> = part_v.load([j, kvh]);
            let pv: Tile<f32, { [BN, D] }> = p.reshape(const_shape![BN, 1]).broadcast(const_shape![BN, D]) * vt;
            let pv: Tile<f32, { [D] }> = reduce_sum(pv, 0i32);
            acc = acc * alpha.broadcast(const_shape![1, D]) + pv.reshape(const_shape![1, D]);
            m_i = m_new;
        }
        let tiny: Tile<f32, { [1, 1] }> = constant(1e-30f32, const_shape![1, 1]);
        let l_g: Tile<f32, { [1, 1] }> = max_tile(l_i, tiny);
        let lse: Tile<f32, { [1, 1] }> = m_i + log(l_g);
        let mut part_out: PartitionMut<f32, { [1, D] }> = out.partition_mut(const_shape![1, D]);
        part_out.store(acc / l_g.broadcast(const_shape![1, D]), [0i32, 0i32]);
        part_out.store(lse.broadcast(const_shape![1, D]), [1i32, 0i32]);
    }

    /// Atenção de decode, segunda passada (como o `attn_combine` de `gpu.rs`, com a divisão final IEEE): uma cabeça por bloco junta, em ordem,
    /// os blocos de `atn_split` que têm alguma posição antes de `len`, com o softmax online sobre os `lse`.
    #[cutile::entry(unchecked_accesses = true)]
    unsafe fn atn_combine<const BN: i32, const D: i32>(out: &mut Tensor<f32, { [1, D] }>, part: &Tensor<f32, { [-1, D] }>, lens: &Tensor<i32, { [-1] }>, ns: i32) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let len: i32 = tile_to_scalar(lens.partition(const_shape![1]).load([0i32]).reshape(const_shape![]));
        let nb: i32 = ceil_div(len, BN);
        let used: i32 = ceil_div(nb, ceil_div(nb, ns));
        let pp = part.partition(const_shape![1, D]);
        let base: i32 = pid.0 * ns * 2;
        let mut acc: Tile<f32, { [1, D] }> = pp.load([base, 0i32]);
        let mut m: Tile<f32, { [1, D] }> = pp.load([base + 1i32, 0i32]);
        let mut den: Tile<f32, { [1, D] }> = constant(1.0f32, const_shape![1, D]);
        for sp in 1i32..used {
            let o: Tile<f32, { [1, D] }> = pp.load([base + 2i32 * sp, 0i32]);
            let lse: Tile<f32, { [1, D] }> = pp.load([base + 2i32 * sp + 1i32, 0i32]);
            let m_new: Tile<f32, { [1, D] }> = max_tile(m, lse);
            let a: Tile<f32, { [1, D] }> = exp(m - m_new);
            let w: Tile<f32, { [1, D] }> = exp(lse - m_new);
            acc = acc * a + o * w;
            den = den * a + w;
            m = m_new;
        }
        out.store(acc / den);
    }
}

/// Erro do módulo (forma ou capacidade recusada no host, ou falha do cutile/CUDA).
#[derive(Debug)]
pub enum ErroAtnGpu {
    Forma(String),
    Cuda(String),
}

impl std::fmt::Display for ErroAtnGpu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ErroAtnGpu::Forma(m) => write!(f, "atn_gpu: {m}"),
            ErroAtnGpu::Cuda(e) => write!(f, "atn_gpu: {e}"),
        }
    }
}

impl std::error::Error for ErroAtnGpu {}

fn cuda<E: std::fmt::Debug>(e: E) -> ErroAtnGpu {
    ErroAtnGpu::Cuda(format!("{e:?}"))
}

fn forma(m: impl Into<String>) -> ErroAtnGpu {
    ErroAtnGpu::Forma(m.into())
}

/// Dimensões da atenção (lidas do GGUF pelo chamador; Groot: 16 cabeças de Q, 2 de KV, cabeça 256, `n_rot` 64, setores `[11, 11, 10, 0]`)
/// e a capacidade do cache.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DimsAtn {
    pub n_head: usize,
    pub n_kv: usize,
    pub head: usize,
    pub n_rot: usize,
    pub rope_base: f32,
    pub sections: [usize; 4],
    pub eps: f32,
    /// Posições do cache (múltiplo de [`ATTN_BN`]).
    pub max_len: usize,
    pub formato: FormatoKv,
}

impl DimsAtn {
    /// `n_head * head`; só chame depois de `valida()` (os produtos são verificados lá, em `dims_checadas`).
    pub fn q_dim(&self) -> usize {
        self.n_head.wrapping_mul(self.head)
    }
    /// `n_kv * head`; só chame depois de `valida()`.
    pub fn kv_dim(&self) -> usize {
        self.n_kv.wrapping_mul(self.head)
    }
    /// `(n_head * head, n_kv * head)` com produtos verificados; `None` se transbordam.
    fn dims_checadas(&self) -> Option<(usize, usize)> {
        Some((self.n_head.checked_mul(self.head)?, self.n_kv.checked_mul(self.head)?))
    }
    pub fn meio(&self) -> usize {
        self.n_rot / 2
    }
    /// Bytes de VRAM do cache de UMA camada (K e V), no formato pedido; `None` se a conta transborda. Igual a
    /// `EstadoCamada::Atencao { kv_heads, dim_k: head, dim_v: head }.bytes_kv(max_len, formato)` do `orcamento_g4`.
    pub fn bytes_kv(&self) -> Option<u64> {
        let kvd = self.n_kv.checked_mul(self.head)?;
        (self.max_len as u64).checked_mul(2)?.checked_mul(u64::try_from(kvd).ok()?)?.checked_mul(self.formato.bytes())
    }
    /// Confere o que os kernels e o host supõem; erro (nunca pânico) se não vale.
    pub fn valida(&self) -> Result<(), ErroAtnGpu> {
        let p2 = |v: usize| v > 0 && v.is_power_of_two();
        if self.formato != FormatoKv::F32 {
            return Err(forma("KV em F16 não existe na GPU nesta etapa (a escolha de 32 ou 16 bits é do Breno); só F32"));
        }
        if self.n_head == 0 || self.n_kv == 0 || self.n_head % self.n_kv != 0 {
            return Err(forma(format!("cabeças n_head {} n_kv {} incoerentes", self.n_head, self.n_kv)));
        }
        if !p2(self.head) || self.head > 256 {
            return Err(forma(format!("head {} precisa ser potência de dois até 256", self.head)));
        }
        if self.n_rot < 4 || self.n_rot % 2 != 0 || !p2(self.meio()) || self.n_rot > self.head || self.head % self.meio() != 0 || self.head / self.meio() < 2 {
            return Err(forma(format!("n_rot {} incoerente com head {} (meio potência de dois, n_rot <= head, ao menos dois pedaços)", self.n_rot, self.head)));
        }
        let soma = self.sections.iter().try_fold(0usize, |a, &v| a.checked_add(v)).ok_or_else(|| forma(format!("soma dos setores {:?} transborda", self.sections)))?;
        if soma == 0 || soma > self.meio() {
            return Err(forma(format!("setores do RoPE {:?} incoerentes com n_rot {}", self.sections, self.n_rot)));
        }
        if !self.eps.is_finite() || self.eps <= 0.0 || !self.rope_base.is_finite() || self.rope_base <= 1.0 {
            return Err(forma(format!("eps {} ou base do RoPE {} inválidos", self.eps, self.rope_base)));
        }
        if self.max_len == 0 || self.max_len % ATTN_BN != 0 || self.max_len > (1 << 24) {
            return Err(forma(format!("max_len {} precisa ser múltiplo de {ATTN_BN} e no máximo 2^24 (posição exata em F32)", self.max_len)));
        }
        let (qd, kvd) = self.dims_checadas().ok_or_else(|| forma("n_head * head ou n_kv * head transborda"))?;
        if self.bytes_rascunho_checado(qd, kvd).is_none() {
            return Err(forma("bytes do rascunho transbordam"));
        }
        let kv_bytes = self.bytes_kv().ok_or_else(|| forma("bytes do cache transbordam"))?;
        if kv_bytes / 2 > (isize::MAX as u64) / 2 || self.max_len.checked_mul(kvd).is_none_or(|v| v > (1usize << 31)) {
            return Err(forma("cache grande demais para os índices do kernel"));
        }
        Ok(())
    }
    fn bytes_rascunho_checado(&self, qd: usize, kvd: usize) -> Option<usize> {
        let part = self.n_head.checked_mul(ATTN_NS * 2)?.checked_mul(self.head)?;
        let qfull = qd.checked_mul(2)?;
        let soma = [qfull, kvd, kvd, qd, kvd, qd, kvd, qd, qd, part, self.n_rot, 1].iter().try_fold(0usize, |a, &v| a.checked_add(v))?;
        soma.checked_mul(4)
    }
    fn grupo(&self) -> usize {
        self.n_head / self.n_kv
    }
}

/// Tabela `[cos(0..meio); sin(0..meio)]` do IMRoPE para a posição `pos` (a regra do `ggml_mrope_cache_init`): o ângulo acumula
/// `theta_scale = base^(-2 / n_rot)` por par; as posições t/h/w valem `pos` (texto) e a extra vale 0; o setor do par `ic` é
/// `ic % soma(setores)` e escolhe qual das quatro posições o ângulo usa. Mesmas contas F32 do CPU de referência (`qwen35.rs`).
pub fn rope_tabela(pos: usize, base: f32, n_rot: usize, sections: [usize; 4]) -> Vec<f32> {
    let sect_dims: usize = sections.iter().sum();
    assert!(n_rot >= 2 && n_rot % 2 == 0 && sect_dims > 0, "rope_tabela: n_rot {n_rot}, setores {sections:?}");
    let theta_scale = base.powf(-2.0 / n_rot as f32);
    let s = sections;
    let (mut tt, mut th, mut tw, mut te) = (pos as f32, pos as f32, pos as f32, 0f32);
    let meio = n_rot / 2;
    let mut cos = Vec::with_capacity(meio);
    let mut sin = Vec::with_capacity(meio);
    for ic in 0..meio {
        let sector = ic % sect_dims;
        let theta = if sector % 3 == 1 && sector < 3 * s[1] {
            th
        } else if sector % 3 == 2 && sector < 3 * s[2] {
            tw
        } else if sector % 3 == 0 && sector < 3 * s[0] {
            tt
        } else {
            te
        };
        cos.push(theta.cos());
        sin.push(theta.sin());
        tt *= theta_scale;
        th *= theta_scale;
        tw *= theta_scale;
        te *= theta_scale;
    }
    cos.extend(sin);
    cos
}

/// A posição do próximo token cabe no cache? Erro (sem tocar a GPU) se `pos >= max_len`.
pub fn confere_posicao(pos: usize, max_len: usize) -> Result<(), ErroAtnGpu> {
    if pos >= max_len {
        return Err(forma(format!("cache KV cheio: posição {pos} com capacidade de {max_len} posições")));
    }
    Ok(())
}

/// Bytes de VRAM do rascunho: `qfull`, `k`, `v` de entrada, `q_norm`, `k_norm`, `q_rope`, `k_rope`, `att`, `att_porta`, `part`, a tabela do RoPE e `lens`.
pub fn bytes_rascunho(d: &DimsAtn) -> Option<usize> {
    let (qd, kvd) = d.dims_checadas()?;
    d.bytes_rascunho_checado(qd, kvd)
}

/// Pesos F32 pequenos da camada de atenção, no layout do GGUF.
pub struct PesosAtn<'a> {
    /// `[head]` (`attn_q_norm.weight`).
    pub q_norm: &'a [f32],
    /// `[head]` (`attn_k_norm.weight`).
    pub k_norm: &'a [f32],
}

fn sobe(s: &Arc<Stream>, v: &[f32], dims: &[usize]) -> Result<Tensor<f32>, ErroAtnGpu> {
    let t = api::copy_host_vec_to_device(&Arc::new(v.to_vec())).sync_op(s, OpPerfil::Sobe).map_err(cuda)?;
    if dims.len() == 1 {
        Ok(t)
    } else {
        t.reshape(dims).map_err(cuda)
    }
}

/// Copia `n` floats de `t` para o host (o tensor pertence a um objeto que o guarda; leio por um buffer intermediário device-para-device).
/// A chave `LASTRO_RASCUNHO` vigente é `fixo` (unidade A)? Valor inválido da variável é erro.
fn fixo_ativo() -> Result<bool, ErroAtnGpu> {
    crate::rascunho_fixo::fixo().map_err(forma)
}

/// Subida de `v` para o tensor do rascunho: `ref` aloca um tensor novo (com as dimensões `dims`); `fixo` copia para o existente.
fn sobe_em(s: &Arc<Stream>, dst: &mut Tensor<f32>, v: &[f32], dims: &[usize]) -> Result<(), ErroAtnGpu> {
    if fixo_ativo()? {
        crate::rascunho_fixo::sobe_em(s, dst, v).map_err(forma)
    } else {
        *dst = sobe(s, v, dims)?;
        Ok(())
    }
}

fn baixa(s: &Arc<Stream>, t: &Tensor<f32>, n: usize) -> Result<Vec<f32>, ErroAtnGpu> {
    let total: usize = t.shape().iter().map(|&v| v as usize).product();
    if n == 0 {
        return Ok(Vec::new());
    }
    if n > total {
        return Err(forma(format!("leitura de {n} floats de um tensor de {total}")));
    }
    if fixo_ativo()? {
        return crate::rascunho_fixo::baixa_direta(s, t, n).map_err(forma);
    }
    let tmp = api::zeros::<f32>(&[n.max(1)]).sync_op(s, OpPerfil::Aloca).map_err(cuda)?;
    // SAFETY: `tmp` tem `n.max(1) >= n` floats e `t` tem `total >= n`; a cópia é na mesma stream e o `sync_on` abaixo espera.
    unsafe { cuda_core::memcpy_dtod_async::<f32>(tmp.device_pointer().cu_deviceptr() as u64, t.device_pointer().cu_deviceptr() as u64, n, s).map_err(cuda)? };
    let mut v = api::copy_device_to_host_vec(&Arc::new(tmp)).sync_op(s, OpPerfil::Baixa).map_err(cuda)?;
    v.truncate(n);
    Ok(v)
}

fn dim(t: &Tensor<f32>) -> Vec<usize> {
    t.shape().iter().map(|&v| v as usize).collect()
}

/// Saídas intermediárias do último passo (cópias no host).
#[derive(Clone, Debug)]
pub struct SaidasAtn {
    /// Q depois da norma, `[n_head * head]`.
    pub q_norm: Vec<f32>,
    /// K depois da norma, `[n_kv * head]`.
    pub k_norm: Vec<f32>,
    /// Q depois do RoPE.
    pub q_rope: Vec<f32>,
    /// K depois do RoPE (o que vai para o cache).
    pub k_rope: Vec<f32>,
    /// Saída da atenção antes da porta, `[n_head * head]`.
    pub att: Vec<f32>,
    /// `att * sigmoid(porta)`, a entrada de `wo`.
    pub att_porta: Vec<f32>,
}

/// Rascunho dos lançamentos (um por motor, compartilhável entre as camadas de atenção: cada passo o usa e termina antes da próxima camada).
/// Todos os campos são privados.
pub struct AtnRascunho {
    qfull: Tensor<f32>,
    k_in: Tensor<f32>,
    v_in: Tensor<f32>,
    q_norm: Tensor<f32>,
    k_norm: Tensor<f32>,
    q_rope: Tensor<f32>,
    k_rope: Tensor<f32>,
    att: Tensor<f32>,
    att_porta: Tensor<f32>,
    part: Tensor<f32>,
    tab: Tensor<f32>,
    lens: Tensor<i32>,
    d: DimsAtn,
}

impl AtnRascunho {
    pub fn novo(s: &Arc<Stream>, d: DimsAtn) -> Result<Self, ErroAtnGpu> {
        d.valida()?;
        let (kvd, h) = (d.kv_dim(), d.head);
        let z = |dims: &[usize]| api::zeros::<f32>(dims).sync_op(s, OpPerfil::Aloca).map_err(cuda);
        Ok(Self {
            qfull: z(&[d.n_head, 2 * h])?,
            k_in: z(&[d.n_kv, h])?,
            v_in: z(&[kvd])?,
            q_norm: z(&[d.n_head, h])?,
            k_norm: z(&[d.n_kv, h])?,
            q_rope: z(&[d.n_head, h])?,
            k_rope: z(&[d.n_kv, h])?,
            att: z(&[d.n_head, h])?,
            att_porta: z(&[d.n_head, h])?,
            part: z(&[d.n_head * ATTN_NS * 2, h])?,
            tab: z(&[2, d.meio()])?,
            lens: api::zeros::<i32>(&[1]).sync_op(s, OpPerfil::Aloca).map_err(cuda)?,
            d,
        })
    }

    /// G17: enfileira a cópia de `att_porta` (`[n_head, head]`) para `dst` (1-D de `q_dim` floats, a entrada da projeção `o`), sem esperar.
    ///
    /// # Safety
    /// `dst` e `self` vivem e ninguém os escreve até uma espera da MESMA stream `s`.
    pub(crate) unsafe fn copy_att_porta(&self, s: &Arc<Stream>, dst: &mut Tensor<f32>) -> Result<(), ErroAtnGpu> {
        let qd = self.d.q_dim();
        if dim(dst) != [qd] {
            return Err(forma(format!("destino de att_porta com forma {:?}, esperado [{qd}]", dim(dst))));
        }
        // SAFETY: `att_porta` tem `n_head * head = qd` floats e `dst` tem `qd` (conferido); contrato acima.
        unsafe { cuda_core::memcpy_dtod_async::<f32>(dst.device_pointer().cu_deviceptr() as u64, self.att_porta.device_pointer().cu_deviceptr() as u64, qd, s).map_err(cuda) }
    }

    /// Saídas intermediárias do último passo.
    pub fn le_saidas(&self, s: &Arc<Stream>) -> Result<SaidasAtn, ErroAtnGpu> {
        let (qd, kvd) = (self.d.q_dim(), self.d.kv_dim());
        Ok(SaidasAtn {
            q_norm: baixa(s, &self.q_norm, qd)?,
            k_norm: baixa(s, &self.k_norm, kvd)?,
            q_rope: baixa(s, &self.q_rope, qd)?,
            k_rope: baixa(s, &self.k_rope, kvd)?,
            att: baixa(s, &self.att, qd)?,
            att_porta: baixa(s, &self.att_porta, qd)?,
        })
    }
}

/// Uma camada de atenção na GPU: os dois pesos de norma e o KV cache (K e V `[max_len, n_kv * head]`, F32). Todos os campos são privados.
pub struct AtnGpu {
    d: DimsAtn,
    q_norm: Tensor<f32>,
    k_norm: Tensor<f32>,
    kc: Tensor<f32>,
    vc: Tensor<f32>,
    pos: usize,
    /// Verdadeiro depois de um erro com lançamentos já feitos: o cache pode estar pela metade e a camada recusa novos passos.
    inutil: bool,
    /// G17: linha do cache que pode ter valor não finito e que não pôde ser zerada (falha de CUDA no descarte). Enquanto existir, `reset` NÃO reabilita a
    /// camada: o `atn_split` lê as posições antigas com peso zero, e zero vezes NaN propaga.
    dirty_row: Option<usize>,
}

impl AtnGpu {
    /// Sobe os pesos e aloca o cache zerado (sequência nova).
    pub fn novo(s: &Arc<Stream>, d: DimsAtn, w: &PesosAtn) -> Result<Self, ErroAtnGpu> {
        d.valida()?;
        for (nome, v) in [("q_norm", w.q_norm), ("k_norm", w.k_norm)] {
            if v.len() != d.head {
                return Err(forma(format!("{nome} com {} valores, esperado {}", v.len(), d.head)));
            }
            if v.iter().any(|x| !x.is_finite()) {
                return Err(forma(format!("{nome}: peso não finito")));
            }
        }
        let kvd = d.kv_dim();
        Ok(Self {
            d,
            q_norm: sobe(s, w.q_norm, &[d.head])?,
            k_norm: sobe(s, w.k_norm, &[d.head])?,
            kc: api::zeros::<f32>(&[d.max_len, kvd]).sync_op(s, OpPerfil::Aloca).map_err(cuda)?,
            vc: api::zeros::<f32>(&[d.max_len, kvd]).sync_op(s, OpPerfil::Aloca).map_err(cuda)?,
            pos: 0,
            inutil: false,
            dirty_row: None,
        })
    }

    /// Posições já guardadas (a posição do próximo token).
    pub fn posicoes(&self) -> usize {
        self.pos
    }

    pub fn dims(&self) -> DimsAtn {
        self.d
    }

    /// Sequência nova: o contador volta a zero (as posições antigas ficam no cache e o `atn_split` as carrega, mas a máscara zera o peso delas; vale porque tudo no cache é finito, com Inf viraria NaN).
    /// G17: há uma linha do cache que pode ter valor não finito e não pôde ser zerada? (o `reset` não reabilita; recrie a camada)
    pub fn has_dirty_row(&self) -> bool {
        self.dirty_row.is_some()
    }

    /// G17: com uma linha do cache contaminada e não zerada ([`Self::discard_last_position`] falhou), a camada continua inutilizada: recrie-a.
    pub fn reset(&mut self) {
        self.pos = 0;
        self.inutil = self.dirty_row.is_some();
    }

    /// K e V guardados até agora, `[posicoes, n_kv * head]` cada, no host.
    pub fn le_kv(&self, s: &Arc<Stream>) -> Result<(Vec<f32>, Vec<f32>), ErroAtnGpu> {
        let n = self.pos * self.d.kv_dim();
        Ok((baixa(s, &self.kc, n)?, baixa(s, &self.vc, n)?))
    }

    /// Um token na posição `posicoes()`: de `q` bruto com porta (`[n_head * 2 * head]`, a saída de `attn_q`), `k` e `v` brutos (`[n_kv * head]`)
    /// até `att_porta` (a entrada de `wo`) em `scr`, gravando K (depois do RoPE) e V no cache. Cada lançamento espera a stream (`sync_on`):
    /// o objetivo desta etapa é medir a correção, não a latência. A capacidade e as formas são conferidas ANTES de qualquer lançamento.
    pub fn passo(&mut self, s: &Arc<Stream>, scr: &mut AtnRascunho, qfull: &[f32], k: &[f32], v: &[f32]) -> Result<(), ErroAtnGpu> {
        // SAFETY: `Sync` espera a stream a cada lançamento: nada fica pendente quando esta função retorna.
        unsafe { self.passo_l(s, Lanc::Sync, scr, qfull, k, v) }
    }

    /// [`Self::passo`] com o modo de lançamento (G16 etapa 4a): `Sync` é o passo de sempre; `Async` enfileira só os kernels internos (norma, RoPE, split, combine,
    /// porta) e as duas cópias para o cache, sem esperar; as subidas continuam esperando. O chamador espera a stream numa descida (`le_saidas`) antes de ler
    /// `att_porta`; um erro espera a stream aqui mesmo antes de soltar qualquer coisa.
    ///
    /// # Safety
    /// Em `Async` a função retorna com kernels e cópias PENDENTES na stream `s`, sem reter os empréstimos nem registrar dependência para acessos seguintes.
    /// O chamador garante: (1) vida útil: `scr` e `self` (inclusive os caches `kc`/`vc`) vivem, e nada é solto, até uma espera da MESMA stream `s`;
    /// (2) exclusão de acessos: nenhum outro acesso (host ou outra stream) lê ou escreve `att_porta`, os campos do rascunho ou o cache K/V antes dessa espera;
    /// (3) espera: uma descida (`le_saidas`, que sincroniza `s`) antes de ler qualquer saída e antes da próxima camada escrever o rascunho;
    /// (4) erro: em `Err` esta função já espera `s` e marca a camada inutilizada (o chamador exige `reset`). Em `Sync` nenhuma obrigação existe.
    pub(crate) unsafe fn passo_l(&mut self, s: &Arc<Stream>, lanc: Lanc, scr: &mut AtnRascunho, qfull: &[f32], k: &[f32], v: &[f32]) -> Result<(), ErroAtnGpu> {
        let d = self.d;
        if self.inutil {
            return Err(forma("camada inutilizada por um erro anterior (chame reset)"));
        }
        if scr.d != d {
            return Err(forma("rascunho de outras dimensões"));
        }
        confere_posicao(self.pos, d.max_len)?;
        let (qd, kvd) = (d.q_dim(), d.kv_dim());
        for (nome, len, esp) in [("q", qfull.len(), 2 * qd), ("k", k.len(), kvd), ("v", v.len(), kvd)] {
            if len != esp {
                return Err(forma(format!("{nome} com {len} valores, esperado {esp}")));
            }
        }
        if [qfull, k, v].iter().any(|x| x.iter().any(|y| !y.is_finite())) {
            return Err(forma("entrada não finita"));
        }
        let off_bytes = self.pos.checked_mul(kvd).and_then(|e| e.checked_mul(4)).ok_or_else(|| forma("deslocamento do cache transborda"))?;
        let r = self.lanca(s, lanc, scr, qfull, k, v, off_bytes);
        if r.is_err() {
            self.inutil = true;
            // SAFETY: só espera a stream; tensores soltos no erro podem ter lançamentos pendentes.
            let _ = unsafe { s.synchronize() };
        } else {
            self.pos += 1;
        }
        r
    }

    fn lanca(&mut self, s: &Arc<Stream>, lanc: Lanc, scr: &mut AtnRascunho, qfull: &[f32], k: &[f32], v: &[f32], off_bytes: usize) -> Result<(), ErroAtnGpu> {
        let d = self.d;
        let (nh, nkv, h, kvd) = (d.n_head, d.n_kv, d.head, d.kv_dim());
        let meio = d.meio();
        sobe_em(s, &mut scr.qfull, qfull, &[nh, 2 * h])?;
        sobe_em(s, &mut scr.k_in, k, &[nkv, h])?;
        sobe_em(s, &mut scr.v_in, v, &[kvd])?;
        let tabela = {
            let _perfil_cpu = crate::perfil_g6::cpu(crate::perfil_g6::Comp::AtnNucleo);
            rope_tabela(self.pos, d.rope_base, d.n_rot, d.sections)
        };
        sobe_em(s, &mut scr.tab, &tabela, &[2, meio])?;
        if fixo_ativo()? {
            crate::rascunho_fixo::sobe_em(s, &mut scr.lens, &[(self.pos + 1) as i32]).map_err(forma)?;
        } else {
            scr.lens = api::copy_host_vec_to_device(&Arc::new(vec![(self.pos + 1) as i32])).sync_op(s, OpPerfil::Sobe).map_err(cuda)?;
        }
        debug_assert_eq!(dim(&scr.qfull), [nh, 2 * h]);
        self.kernels(s, lanc, scr, off_bytes)
    }

    /// Os 7 kernels internos e as 2 cópias para o cache, sobre `scr.qfull`, `scr.k_in`, `scr.v_in`, `scr.tab` e `scr.lens` já no device (a mesma sequência de
    /// sempre; `lanca` e `step_chained` a chamam depois de pôr as entradas no lugar).
    fn kernels(&mut self, s: &Arc<Stream>, lanc: Lanc, scr: &mut AtnRascunho, off_bytes: usize) -> Result<(), ErroAtnGpu> {
        let d = self.d;
        let (h, kvd) = (d.head, d.kv_dim());
        let meio = d.meio();
        let nch = h / meio;
        let g = d.grupo();
        let escala = 1.0f32 / (h as f32).sqrt();
        // SAFETY (todos os lançamentos e cópias): `unchecked_accesses`: as formas de todos os tensores tocados foram fixadas na construção
        // (`valida`: `head` e `meio` potências de dois, `head % meio == 0`, `max_len` múltiplo de `ATTN_BN`) e conferidas acima; os
        // tensores são campos privados (o chamador não substitui nenhum); `pos < max_len` (conferido em `passo`), então a linha de destino
        // `pos * kvd * 4` bytes + `kvd * 4` cabe no cache de `max_len * kvd` floats; `lens = pos + 1 <= max_len`; cada lançamento espera a
        // stream, então nada fica pendente quando um tensor sai de escopo; as cópias são na mesma stream, em ordem.
        unsafe {
            atn_kernels::atn_norma((&mut scr.q_norm).partition([1, h]), &scr.qfull, &self.q_norm, d.eps, 0i32).generics(vec![h.to_string()]).lanca(s, lanc, OpPerfil::Kernel).map_err(cuda)?;
            atn_kernels::atn_norma((&mut scr.k_norm).partition([1, h]), &scr.k_in, &self.k_norm, d.eps, 0i32).generics(vec![h.to_string()]).lanca(s, lanc, OpPerfil::Kernel).map_err(cuda)?;
            let gen_rope = vec![h.to_string(), meio.to_string(), nch.to_string()];
            atn_kernels::atn_rope((&mut scr.q_rope).partition([1, h]), &scr.q_norm, &scr.tab).generics(gen_rope.clone()).lanca(s, lanc, OpPerfil::Kernel).map_err(cuda)?;
            atn_kernels::atn_rope((&mut scr.k_rope).partition([1, h]), &scr.k_norm, &scr.tab).generics(gen_rope).lanca(s, lanc, OpPerfil::Kernel).map_err(cuda)?;
            cuda_core::memcpy_dtod_async::<f32>(self.kc.device_pointer().cu_deviceptr() as u64 + off_bytes as u64, scr.k_rope.device_pointer().cu_deviceptr() as u64, kvd, s).map_err(cuda)?;
            cuda_core::memcpy_dtod_async::<f32>(self.vc.device_pointer().cu_deviceptr() as u64 + off_bytes as u64, scr.v_in.device_pointer().cu_deviceptr() as u64, kvd, s).map_err(cuda)?;
            atn_kernels::atn_split((&mut scr.part).partition([2, h]), &scr.q_rope, &self.kc, &self.vc, &scr.lens, escala, ATTN_NS as i32)
                .generics(vec![ATTN_BN.to_string(), h.to_string(), g.to_string()])
                .lanca(s, lanc, OpPerfil::Kernel)
                .map_err(cuda)?;
            atn_kernels::atn_combine((&mut scr.att).partition([1, h]), &scr.part, &scr.lens, ATTN_NS as i32).generics(vec![ATTN_BN.to_string(), h.to_string()]).lanca(s, lanc, OpPerfil::Kernel).map_err(cuda)?;
            atn_kernels::atn_porta((&mut scr.att_porta).partition([1, h]), &scr.att, &scr.qfull).generics(vec![h.to_string()]).lanca(s, lanc, OpPerfil::Kernel).map_err(cuda)?;
            crate::encadeia::sincroniza_se_sync(s, lanc).map_err(cuda)?;
        }
        Ok(())
    }

    /// A tabela RoPE da posição do próximo passo (a mesma conta de `lanca`), para o caminho encadeado subir sem esperar.
    pub(crate) fn rope_table_next(&self) -> Vec<f32> {
        let _perfil_cpu = crate::perfil_g6::cpu(crate::perfil_g6::Comp::AtnNucleo);
        rope_tabela(self.pos, self.d.rope_base, self.d.n_rot, self.d.sections)
    }

    /// G17 (`LASTRO_ATTN_CHAIN=on`): o passo com q (com a porta), k e v JÁ no device (as saídas das projeções, tensores 1-D de `2 * q_dim`, `kv_dim` e `kv_dim`
    /// floats). Enfileira, sem esperar: as 3 cópias device a device para as entradas do rascunho, a subida da tabela RoPE e de `lens`, e os mesmos kernels e
    /// cópias de [`Self::passo_l`]. Não confere finitude (o chamador conta os não finitos no device e confere na descida). Exige `LASTRO_RASCUNHO=fixo`.
    ///
    /// # Safety
    /// Retorna com tudo PENDENTE na stream `s`. O chamador garante: (1) `q`, `k`, `v`, `table`, `lens`, `scr` e `self` vivem e ninguém os escreve até uma espera
    /// da MESMA stream; (2) nenhum acesso a `att_porta`, ao rascunho ou ao cache K/V antes dessa espera; (3) `table` é [`Self::rope_table_next`] e `lens` é
    /// `[posicoes() + 1]` (de `table` só o comprimento é conferido aqui; o valor é responsabilidade do chamador, `lens` é conferido por valor); (4) em `Err`
    /// esta função já espera `s`, zera de novo a linha `posicoes()` do cache (os kernels podem tê-la gravado) e marca a camada inutilizada.
    pub(crate) unsafe fn step_chained(&mut self, s: &Arc<Stream>, scr: &mut AtnRascunho, q: &Tensor<f32>, k: &Tensor<f32>, v: &Tensor<f32>, table: &[f32], lens: &[i32]) -> Result<(), ErroAtnGpu> {
        let d = self.d;
        if self.inutil {
            return Err(forma("camada inutilizada por um erro anterior (chame reset)"));
        }
        if scr.d != d {
            return Err(forma("rascunho de outras dimensões"));
        }
        confere_posicao(self.pos, d.max_len)?;
        let (qd, kvd) = (d.q_dim(), d.kv_dim());
        for (nome, t, esp) in [("q", q, 2 * qd), ("k", k, kvd), ("v", v, kvd)] {
            if dim(t) != [esp] {
                return Err(forma(format!("{nome} com forma {:?}, esperado [{esp}]", dim(t))));
            }
        }
        if table.len() != 2 * d.meio() {
            return Err(forma(format!("tabela RoPE com {} valores, esperado {}", table.len(), 2 * d.meio())));
        }
        if lens != [(self.pos + 1) as i32] {
            return Err(forma(format!("lens {lens:?}, esperado [{}]", self.pos + 1)));
        }
        if !fixo_ativo()? {
            return Err(forma("LASTRO_ATTN_CHAIN=on exige LASTRO_RASCUNHO=fixo"));
        }
        let off_bytes = self.pos.checked_mul(kvd).and_then(|e| e.checked_mul(4)).ok_or_else(|| forma("deslocamento do cache transborda"))?;
        let r = self.enqueue_chained(s, scr, q, k, v, table, lens, off_bytes);
        self.pos += 1;
        if let Err(e) = r {
            // SAFETY: só espera a stream; tensores soltos no erro podem ter lançamentos pendentes.
            let _ = unsafe { s.synchronize() };
            // parte dos kernels pode ter gravado a linha desta posição: zera de novo e volta a posição (marca inutilizada)
            return Err(match self.discard_last_position(s) {
                Ok(()) => e,
                Err(er) => forma(format!("{e}; e a linha do cache não pôde ser zerada: {er}")),
            });
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_chained(&mut self, s: &Arc<Stream>, scr: &mut AtnRascunho, q: &Tensor<f32>, k: &Tensor<f32>, v: &Tensor<f32>, table: &[f32], lens: &[i32], off_bytes: usize) -> Result<(), ErroAtnGpu> {
        let (qd, kvd) = (self.d.q_dim(), self.d.kv_dim());
        // SAFETY: os destinos têm exatamente os floats copiados (`qfull` `[n_head, 2 * head]` = `2 * qd`, `k_in` `[n_kv, head]` e `v_in` `[kvd]`, fixados em
        // `AtnRascunho::novo`; as origens conferidas em `step_chained`); tudo na mesma stream, em ordem, antes dos kernels que leem os destinos; `table` e `lens`
        // vivem até a espera do chamador (contrato de `step_chained`) e `tab`/`lens` têm os tamanhos conferidos por `enfileira_em`.
        unsafe {
            cuda_core::memcpy_dtod_async::<f32>(scr.qfull.device_pointer().cu_deviceptr() as u64, q.device_pointer().cu_deviceptr() as u64, 2 * qd, s).map_err(cuda)?;
            cuda_core::memcpy_dtod_async::<f32>(scr.k_in.device_pointer().cu_deviceptr() as u64, k.device_pointer().cu_deviceptr() as u64, kvd, s).map_err(cuda)?;
            cuda_core::memcpy_dtod_async::<f32>(scr.v_in.device_pointer().cu_deviceptr() as u64, v.device_pointer().cu_deviceptr() as u64, kvd, s).map_err(cuda)?;
            crate::rascunho_fixo::enfileira_em(s, &mut scr.tab, table).map_err(forma)?;
            crate::rascunho_fixo::enfileira_em(s, &mut scr.lens, lens).map_err(forma)?;
        }
        self.kernels(s, Lanc::Async, scr, off_bytes)
    }

    /// G17, caminho de erro (finitude detectada na descida, depois de o núcleo já ter gravado a linha `posicoes() - 1` do cache): zera de novo essa linha de K
    /// e de V (o cache só guarda valores finitos), volta a posição e marca a camada inutilizada (o chamador exige `reset`). Espera a stream.
    pub(crate) fn discard_last_position(&mut self, s: &Arc<Stream>) -> Result<(), ErroAtnGpu> {
        self.inutil = true;
        let p = self.pos.checked_sub(1).ok_or_else(|| forma("nenhuma posição para descartar"))?;
        let kvd = self.d.kv_dim();
        let off = (p * kvd * 4) as u64;
        let zeros = vec![0.0f32; kvd];
        // SAFETY: `p < max_len`, então a linha `p` (`kvd` floats a partir de `p * kvd * 4` bytes) cabe em `kc` e `vc`; `zeros` vive até a espera logo abaixo.
        let r = unsafe {
            cuda_core::memcpy_htod_async::<f32>(self.kc.device_pointer().cu_deviceptr() + off as cuda_core::sys::CUdeviceptr, zeros.as_ptr(), kvd, s)
                .and_then(|_| cuda_core::memcpy_htod_async::<f32>(self.vc.device_pointer().cu_deviceptr() + off as cuda_core::sys::CUdeviceptr, zeros.as_ptr(), kvd, s))
                .and_then(|_| s.synchronize())
        };
        match r {
            Ok(()) => {
                self.pos = p;
                Ok(())
            }
            Err(e) => {
                std::mem::forget(zeros);
                self.dirty_row = Some(p);
                Err(cuda(e))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::orcamento_g4::EstadoCamada;

    fn groot(max_len: usize) -> DimsAtn {
        DimsAtn { n_head: 16, n_kv: 2, head: 256, n_rot: 64, rope_base: 1e7, sections: [11, 11, 10, 0], eps: 1e-6, max_len, formato: FormatoKv::F32 }
    }

    #[test]
    fn dimensoes_do_groot() {
        let d = groot(4096);
        d.valida().unwrap();
        assert_eq!((d.q_dim(), d.kv_dim(), d.meio(), d.grupo()), (4096, 512, 32, 8));
    }

    #[test]
    fn bytes_do_kv_batem_com_o_orcamento_nos_dois_formatos() {
        let est = EstadoCamada::Atencao { kv_heads: 2, dim_k: 256, dim_v: 256 };
        for ctx in [64usize, 4096, 16384, 32768] {
            for fmt in [FormatoKv::F32, FormatoKv::F16] {
                let d = DimsAtn { formato: fmt, ..groot(ctx) };
                assert_eq!(d.bytes_kv(), est.bytes_kv(ctx as u64, fmt), "ctx {ctx} {fmt:?}");
            }
        }
        // 10 camadas em 32.768 posições, F32: 10 * 32768 * 1024 * 4 = 1.342.177.280 bytes
        assert_eq!(10 * groot(32768).bytes_kv().unwrap(), 1_342_177_280);
    }

    #[test]
    fn f16_e_recusado_na_gpu_mas_conta_bytes() {
        let d = DimsAtn { formato: FormatoKv::F16, ..groot(4096) };
        assert!(matches!(d.valida(), Err(ErroAtnGpu::Forma(m)) if m.contains("F16")));
        assert_eq!(d.bytes_kv().unwrap() * 2, groot(4096).bytes_kv().unwrap());
    }

    #[test]
    fn dimensoes_recusadas() {
        let g = groot(64);
        for d in [
            DimsAtn { n_head: 0, ..g },
            DimsAtn { n_kv: 0, ..g },
            DimsAtn { n_kv: 3, ..g },
            DimsAtn { head: 96, ..g },
            DimsAtn { head: 512, ..g },
            DimsAtn { n_rot: 0, ..g },
            DimsAtn { n_rot: 3, ..g },
            DimsAtn { n_rot: 96, ..g },
            DimsAtn { n_rot: 512, ..g },
            DimsAtn { sections: [0; 4], ..g },
            DimsAtn { sections: [20, 20, 20, 0], ..g },
            DimsAtn { eps: 0.0, ..g },
            DimsAtn { eps: f32::NAN, ..g },
            DimsAtn { rope_base: 1.0, ..g },
            DimsAtn { rope_base: f32::INFINITY, ..g },
            DimsAtn { max_len: 0, ..g },
            DimsAtn { max_len: 100, ..g },
            DimsAtn { max_len: (1 << 24) + 64, ..g },
        ] {
            assert!(d.valida().is_err(), "{d:?}");
        }
    }

    #[test]
    fn overflow_das_dimensoes_vira_none_ou_erro_sem_panic() {
        let g = groot(64);
        // n_head = n_kv = 2^56: n_kv * head = 2^64 transborda
        let a = DimsAtn { n_head: 1 << 56, n_kv: 1 << 56, ..g };
        assert_eq!(a.bytes_kv(), None);
        assert!(matches!(a.valida(), Err(ErroAtnGpu::Forma(_))));
        assert_eq!(bytes_rascunho(&a), None);
        // n_head * head transborda com KV pequeno (grupo n_head / n_kv inteiro)
        let b = DimsAtn { n_head: 1 << 56, n_kv: 2, ..g };
        assert!(b.valida().is_err());
        assert_eq!(bytes_rascunho(&b), None);
        assert!(b.bytes_kv().is_some(), "o cache pequeno continua calculável");
        // soma dos setores
        let c = DimsAtn { sections: [usize::MAX, 1, 0, 0], ..g };
        assert!(c.valida().is_err());
        // o Groot continua válido e com os mesmos bytes
        groot(64).valida().unwrap();
    }

    #[test]
    fn capacidade_e_conferida_antes_de_qualquer_lancamento() {
        assert!(confere_posicao(0, 64).is_ok());
        assert!(confere_posicao(63, 64).is_ok());
        assert!(matches!(confere_posicao(64, 64), Err(ErroAtnGpu::Forma(m)) if m.contains("cheio")));
        assert!(confere_posicao(usize::MAX, 64).is_err());
    }

    #[test]
    fn bytes_do_rascunho_somam_as_doze_alocacoes() {
        let d = groot(64);
        let (nh, nkv, h, qd, kvd) = (16usize, 2usize, 256usize, 4096usize, 512usize);
        // qfull [nh, 2h], k_in [nkv, h], v_in [kvd], q_norm, k_norm, q_rope, k_rope, att, att_porta, part [nh*NS*2, h], tab [2, 32], lens [1]
        let soma = nh * 2 * h + nkv * h + kvd + qd + kvd + qd + kvd + qd + qd + nh * ATTN_NS * 2 * h + 2 * 32 + 1;
        assert_eq!(bytes_rascunho(&d), Some(4 * soma));
        assert_eq!(bytes_rascunho(&d), Some(4 * (8192 + 512 + 512 + 4096 + 512 + 4096 + 512 + 4096 + 4096 + 524_288 + 64 + 1)));
    }

    #[test]
    fn rope_posicao_zero_e_identidade() {
        let t = rope_tabela(0, 1e7, 64, [11, 11, 10, 0]);
        assert_eq!(t.len(), 64);
        assert!(t[..32].iter().all(|&c| c == 1.0) && t[32..].iter().all(|&s| s == 0.0));
    }

    #[test]
    fn rope_texto_segue_a_formula_fechada_por_par() {
        // texto: as posições t, h e w valem `pos`, a extra vale 0; com setores [11, 11, 10, 0] e 32 pares todo par usa `pos`
        // (setor 31 % 3 == 1 < 33 usa `h`): theta_i = pos * base^(-2 i / n_rot)
        let (base, n_rot) = (1e7f32, 64usize);
        for pos in [1usize, 5, 57, 300, 4095] {
            let t = rope_tabela(pos, base, n_rot, [11, 11, 10, 0]);
            for i in 0..32usize {
                let theta = pos as f64 * (base as f64).powf(-2.0 * i as f64 / n_rot as f64);
                // o acumulado multiplicativo em F32 desvia do fechado em f64 por poucos ulps do ângulo
                let tol = 1e-6 * theta.abs().max(1.0);
                assert!((t[i] as f64 - theta.cos()).abs() <= tol, "cos pos {pos} par {i}");
                assert!((t[32 + i] as f64 - theta.sin()).abs() <= tol, "sin pos {pos} par {i}");
            }
        }
    }

    #[test]
    fn rope_setores_escolhem_a_posicao_extra_so_onde_manda() {
        // setores [1, 0, 0, 1], n_rot 8 (4 pares), soma 2: setor = ic % 2; setor 0 usa t (0 % 3 == 0 < 3), setor 1 usa a extra (1 % 3 == 1 mas 1 >= 3 * 0)
        let t = rope_tabela(7, 100.0, 8, [1, 0, 0, 1]);
        let esc = 100f32.powf(-2.0 / 8.0);
        // par 0: setor 0 -> t = 7; par 1: setor 1 -> extra = 0 (cos 1, sin 0); par 2: setor 0 -> 7 * esc^2; par 3: extra = 0
        assert_eq!(t[1], 1.0);
        assert_eq!(t[4 + 1], 0.0);
        assert_eq!(t[3], 1.0);
        assert!((t[0] - 7f32.cos()).abs() < 1e-6);
        assert!((t[2] - (7.0 * esc * esc).cos()).abs() < 1e-5);
    }
}
