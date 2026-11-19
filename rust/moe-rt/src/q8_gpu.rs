//! G1g: produto matriz-vetor Q8_0 x F32 na GPU, com os pesos em bytes na VRAM exatamente como estão no GGUF (blocos de 34 bytes:
//! escala f16 little-endian + 32 `i8`), sem expandir nada, e a ativação em F32 sem requantizar (a decisão do Breno do G1c).
//!
//! Padrão do crate: kernel Tile do cutile-rs (como `gpu::kernels`), sem `.cu`, sem `build.rs`, sem feature nova. O cutile não
//! expõe `__shfl_*`: a redução dentro de um bloco de 32 é a do `reduce_sum` do Tile IR, que o compilador implementa na GPU com
//! soma em registrador por thread e árvore de warp (shuffle). A ordem exata dessa árvore é do compilador e NÃO é fixada aqui;
//! o que o módulo fixa e a tolerância cobre é a estrutura (abaixo).
//!
//! # Ordem das somas (o que é garantido pelo código; a tolerância do teste cobre qualquer ordem dentro destas fronteiras)
//!
//! Um bloco de lançamento (`BM` linhas, `BM` em {8, 4, 2, 1}: o maior que divide as linhas) calcula `BM` saídas. Para a linha `r`
//! e a pista `l` (0..32, a posição dentro do bloco Q8_0):
//! 1. `acc[r][l] = 0`; para `b` = 0..`K/32` em sequência: `acc[r][l] += (d[r][b] * q[r][b][l]) * x[32b + l]`, com `d` a escala f16
//!    convertida (exato) para f32 e `q` o `i8` convertido (exato). `d * q` cabe em 19 bits de mantissa, logo é exato em f32; o
//!    produto por `x` e a soma arredondam, e o compilador pode fundir os dois em um `fma`.
//! 2. `y[r] = reduce_sum(acc[r][0..32])`: soma das 32 pistas na ordem da árvore do compilador.
//!
//! Profundidade máxima de soma de qualquer parcela: `K/32` (sequencial, passo 1) + 5 (árvore de 32 pistas, passo 2), mais o
//! arredondamento do produto. É a partir dessa profundidade que o teste fixa a tolerância (ver `tests/q8_gpu_kernel.rs`).
//!
//! # Experts
//! No arquivo GGUF do Groot, gate, up e down de cada camada são tensores 3D separados (`ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`).
//! [`LayoutExpert`] descreve o layout do SLOT do cache da GPU (as três matrizes de um expert juntas, montado pelo carregador); a variante
//! de expert é só a conta do deslocamento em bytes de cada matriz nesse slot mais o mesmo kernel: o ponteiro do kernel já chega somado ao deslocamento, então os
//! índices de bytes dentro do kernel são `i32` relativos à matriz (limite conferido em [`gemv_q8`]: a matriz tem de caber em 2 GiB).
//!
//! # Fora do escopo (G4)
//! Este módulo NÃO integra o produto à camada de atenção nem ao motor; `gpu_model` segue com o caminho BF16.
#![allow(unsafe_code)]
use cuda_core::Stream;
use crate::encadeia::{Lanc, Lanca};
use crate::perfil_g6::Op as OpPerfil;
use cutile::prelude::*;
use cutile::tensor::PartitionMut;
use cutile::tile_kernel::DevicePointer;
use std::sync::Arc;

/// Elementos por bloco Q8_0.
pub const QK8_0: usize = 32;
/// Bytes por bloco Q8_0.
pub const BYTES_BLOCO: usize = 34;

#[cutile::module]
pub mod q8_kernels {
    use cutile::core::*;

    /// `y[r] = Σ_c W[r][c] * x[c]` com `W` em Q8_0 (bytes do GGUF, linha a linha, `K` colunas, `K` múltiplo de 32) e `x` em F32.
    /// Grade: `linhas / BM` blocos, o bloco `p` calcula as linhas `p·BM .. p·BM + BM`. Cada pista lê os bytes por ponteiro
    /// (as linhas têm 34·K/32 bytes, que não é potência de dois e não casa com uma partição de tile): `i8` das quantizações
    /// em `byte_da_linha + 34·b + 2 + l` e a escala f16 em `byte_da_linha + 34·b` (endereço par).
    #[cutile::entry(unchecked_accesses = true)]
    unsafe fn gemv_q8<const BM: i32, const K: i32>(y: &mut Tensor<f32, { [BM] }>, w_p: *mut i8, x: &Tensor<f32, { [K] }>) {
        let part_x = x.partition(const_shape![32]);
        let pid: (i32, i32, i32) = get_tile_block_id();
        let row_bytes: i32 = K / 32 * 34;
        let base: PointerTile<*mut i8, { [] }> = pointer_to_tile(w_p);
        let base11: PointerTile<*mut i8, { [1, 1] }> = reshape_ptr(base, const_shape![1, 1]);
        let base_q: PointerTile<*mut i8, { [BM, 32] }> = broadcast_ptr(base11, const_shape![BM, 32]);
        let base_s: PointerTile<*mut i8, { [BM, 1] }> = broadcast_ptr(base11, const_shape![BM, 1]);
        let iota_r: Tile<i32, { [BM] }> = iota(const_shape![BM]);
        let rows: Tile<i32, { [BM] }> = iota_r + broadcast_scalar(pid.0 * BM, const_shape![BM]);
        let rows: Tile<i32, { [BM, 1] }> = rows.reshape(const_shape![BM, 1]);
        let row_off_s: Tile<i32, { [BM, 1] }> = rows * broadcast_scalar(row_bytes, const_shape![BM, 1]);
        let row_off_q: Tile<i32, { [BM, 32] }> = row_off_s.broadcast(const_shape![BM, 32]);
        let lane: Tile<i32, { [32] }> = iota(const_shape![32]);
        let lane: Tile<i32, { [1, 32] }> = lane.reshape(const_shape![1, 32]);
        let lane_q: Tile<i32, { [BM, 32] }> = lane.broadcast(const_shape![BM, 32]) + broadcast_scalar(2i32, const_shape![BM, 32]);
        let mut acc: Tile<f32, { [BM, 32] }> = constant(0.0f32, const_shape![BM, 32]);
        for b in 0i32..(K / 32) {
            let off_q: Tile<i32, { [BM, 32] }> = row_off_q + lane_q + broadcast_scalar(b * 34, const_shape![BM, 32]);
            let pq: PointerTile<*mut i8, { [BM, 32] }> = base_q.offset_tile(off_q);
            let (qi, _tq): (Tile<i8, { [BM, 32] }>, Token) =
                load_ptr_tko(pq, ordering::Weak, None::<scope::TileBlock>, None, None, None, Latency::<0>);
            let off_s: Tile<i32, { [BM, 1] }> = row_off_s + broadcast_scalar(b * 34, const_shape![BM, 1]);
            let ps8: PointerTile<*mut i8, { [BM, 1] }> = base_s.offset_tile(off_s);
            let ps: PointerTile<*mut f16, { [BM, 1] }> = ptr_to_ptr(ps8);
            let (sd, _ts): (Tile<f16, { [BM, 1] }>, Token) = load_ptr_tko(ps, ordering::Weak, None::<scope::TileBlock>, None, None, None, Latency::<0>);
            let d: Tile<f32, { [BM, 1] }> = convert_tile(sd);
            let q: Tile<f32, { [BM, 32] }> = convert_tile(qi);
            let tx: Tile<f32, { [1, 32] }> = part_x.load([b]).reshape(const_shape![1, 32]);
            acc = acc + (q * d.broadcast(const_shape![BM, 32])) * tx.broadcast(const_shape![BM, 32]);
        }
        let r: Tile<f32, { [BM] }> = reduce_sum(acc, 1i32);
        y.store(r.reshape(const_shape![BM]));
    }
}

/// Erro do lançamento (forma recusada no host ou falha do cutile/CUDA).
#[derive(Debug)]
pub enum ErroQ8Gpu {
    Forma(String),
    Cuda(String),
}

impl std::fmt::Display for ErroQ8Gpu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ErroQ8Gpu::Forma(m) => write!(f, "q8_gpu: {m}"),
            ErroQ8Gpu::Cuda(e) => write!(f, "q8_gpu: {e}"),
        }
    }
}

impl std::error::Error for ErroQ8Gpu {}

/// Bytes de uma linha Q8_0 de `colunas` elementos; erro se `colunas` não é múltiplo de 32 ou é zero.
pub fn bytes_linha(colunas: usize) -> Result<usize, ErroQ8Gpu> {
    if colunas == 0 || colunas % QK8_0 != 0 {
        return Err(ErroQ8Gpu::Forma(format!("{colunas} colunas: precisa ser múltiplo de {QK8_0} e maior que zero")));
    }
    Ok(colunas / QK8_0 * BYTES_BLOCO)
}

/// `BM` do lançamento: o maior de {8, 4, 2, 1} que divide as linhas.
pub fn bm_para(linhas: usize) -> usize {
    [8, 4, 2, 1].into_iter().find(|bm| linhas % bm == 0).unwrap_or(1)
}

/// `y = W·x` na GPU, `W` = `linhas` x `colunas` em Q8_0 a partir do endereço de device `w_addr` (primeiro byte da matriz), `x` com
/// `colunas` floats e `y` com `linhas` floats, ambos na GPU. Espera a stream terminar (`sync_on`).
///
/// # Safety
/// `w_addr` tem de apontar para `linhas * bytes_linha(colunas)` bytes legíveis do device, vivos durante a chamada, e alinhados em
/// 2 bytes (a escala f16 é lida como `f16`). O kernel não confere limites.
pub unsafe fn gemv_q8(s: &Arc<Stream>, w_addr: u64, linhas: usize, colunas: usize, x: &Tensor<f32>, y: &mut Tensor<f32>) -> Result<(), ErroQ8Gpu> {
    // SAFETY: o contrato é o mesmo; `Sync` espera a stream (o comportamento de sempre).
    unsafe { gemv_q8_l(s, Lanc::Sync, w_addr, linhas, colunas, x, y) }
}

/// [`gemv_q8`] com o modo de lançamento (G16 etapa 4): `Sync` espera a stream; `Async` só enfileira.
///
/// # Safety
/// O de [`gemv_q8`]; em `Async` também o contrato de `encadeia::lanca` (tensores vivos até a espera da stream).
pub unsafe fn gemv_q8_l(s: &Arc<Stream>, lanc: Lanc, w_addr: u64, linhas: usize, colunas: usize, x: &Tensor<f32>, y: &mut Tensor<f32>) -> Result<(), ErroQ8Gpu> {
    let por_linha = bytes_linha(colunas)?;
    if linhas == 0 {
        return Err(ErroQ8Gpu::Forma("0 linhas".into()));
    }
    if linhas.checked_mul(por_linha).map_or(true, |t| t > i32::MAX as usize) {
        return Err(ErroQ8Gpu::Forma(format!("matriz de {linhas}x{colunas} passa de 2 GiB (índices de byte são i32 no kernel)")));
    }
    if w_addr % 2 != 0 {
        return Err(ErroQ8Gpu::Forma(format!("endereço dos pesos {w_addr:#x} não é par")));
    }
    let dim = |t: &Tensor<f32>| t.shape().iter().map(|&v| v as usize).collect::<Vec<_>>();
    if dim(x) != [colunas] {
        return Err(ErroQ8Gpu::Forma(format!("x com forma {:?}, esperado [{colunas}]", dim(x))));
    }
    if dim(y) != [linhas] {
        return Err(ErroQ8Gpu::Forma(format!("y com forma {:?}, esperado [{linhas}]", dim(y))));
    }
    let bm = bm_para(linhas);
    // SAFETY: `w_addr` é do chamador (contrato acima); `x` e `y` têm as formas conferidas; a grade `linhas / bm` cobre `y`.
    let w = unsafe { DevicePointer::<i8>::from_cu_deviceptr(w_addr as cuda_core::sys::CUdeviceptr) };
    unsafe {
        q8_kernels::gemv_q8(y.partition([bm]), w, x)
            .generics(vec![bm.to_string(), colunas.to_string()])
            .lanca(s, lanc, OpPerfil::Kernel)
            .map_err(|e| ErroQ8Gpu::Cuda(format!("{e:?}")))?;
    }
    Ok(())
}

/// As três matrizes de um expert numa fatia contígua: gate e up com `inter` linhas de `hidden` colunas, down com `hidden` linhas de
/// `inter` colunas; por expert, nessa ordem (gate, up, down), os experts um depois do outro.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayoutExpert {
    pub hidden: usize,
    pub inter: usize,
}

/// Qual das três matrizes do expert.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mat {
    Gate,
    Up,
    Down,
}

impl LayoutExpert {
    fn bytes_gate_up(&self) -> Result<usize, ErroQ8Gpu> {
        Ok(self.inter * bytes_linha(self.hidden)?)
    }
    fn bytes_down(&self) -> Result<usize, ErroQ8Gpu> {
        Ok(self.hidden * bytes_linha(self.inter)?)
    }
    /// Bytes de um expert inteiro (gate + up + down).
    pub fn bytes_expert(&self) -> Result<usize, ErroQ8Gpu> {
        Ok(2 * self.bytes_gate_up()? + self.bytes_down()?)
    }
    /// `(deslocamento em bytes desde o começo da fatia, linhas, colunas)` da matriz `m` do expert `e`.
    pub fn matriz(&self, e: usize, m: Mat) -> Result<(usize, usize, usize), ErroQ8Gpu> {
        let ini = e * self.bytes_expert()?;
        let gu = self.bytes_gate_up()?;
        Ok(match m {
            Mat::Gate => (ini, self.inter, self.hidden),
            Mat::Up => (ini + gu, self.inter, self.hidden),
            Mat::Down => (ini + 2 * gu, self.hidden, self.inter),
        })
    }
}

/// [`gemv_q8`] sobre a matriz `m` do expert `e` de uma fatia contígua que começa em `fatia_addr`.
///
/// # Safety
/// `fatia_addr` aponta para pelo menos `(e + 1) * layout.bytes_expert()` bytes legíveis do device, alinhados em 2 bytes.
pub unsafe fn gemv_q8_expert(s: &Arc<Stream>, fatia_addr: u64, layout: LayoutExpert, e: usize, m: Mat, x: &Tensor<f32>, y: &mut Tensor<f32>) -> Result<(), ErroQ8Gpu> {
    let (off, linhas, colunas) = layout.matriz(e, m)?;
    unsafe { gemv_q8(s, fatia_addr + off as u64, linhas, colunas, x, y) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colunas_fora_do_bloco_sao_recusadas_no_host() {
        assert!(bytes_linha(2048).is_ok());
        assert_eq!(bytes_linha(2048).unwrap(), 64 * 34);
        for c in [0usize, 1, 31, 33, 2047, 2049] {
            assert!(bytes_linha(c).is_err(), "{c}");
        }
    }

    #[test]
    fn bm_divide_as_linhas() {
        for (l, bm) in [(2048, 8), (512, 8), (12, 4), (6, 2), (7, 1)] {
            assert_eq!(bm_para(l), bm);
            assert_eq!(l % bm_para(l), 0);
        }
    }

    #[test]
    fn layout_do_expert_e_contiguo_e_sem_buraco() {
        let l = LayoutExpert { hidden: 2048, inter: 512 };
        let (g, up, dn) = (l.matriz(1, Mat::Gate).unwrap(), l.matriz(1, Mat::Up).unwrap(), l.matriz(1, Mat::Down).unwrap());
        assert_eq!(g.0, l.bytes_expert().unwrap());
        assert_eq!(up.0, g.0 + 512 * 64 * 34);
        assert_eq!(dn.0, up.0 + 512 * 64 * 34);
        assert_eq!((dn.1, dn.2), (2048, 512));
        assert_eq!(l.matriz(2, Mat::Gate).unwrap().0, dn.0 + 2048 * 16 * 34);
    }
}
