//! G8: candidatos a `gemv_q8` v2 (produto matriz-vetor Q8_0 x F32), SELECIONÁVEIS em tempo de execução, ao lado do kernel atual
//! (`q8_gpu::gemv_q8`, que NÃO é tocado e segue sendo o único que o motor usa). Mesma assinatura lógica, mesmos bytes de pesos "exatamente como
//! no GGUF" (decisão G1c: nada é reempacotado), mesmo teto de VRAM, F32 em tudo. Esta unidade só mede os candidatos isolados.
//!
//! # Por que o kernel atual é lento (medida G7, forma real, leitura fria)
//! O laço percorre os `K/32` blocos Q8_0 em SEQUÊNCIA e cada iteração carrega só `BM x 32` bytes (BM = 8: 256 bytes) com a conta dependente da
//! carga: o tempo de uma iteração é a latência da DRAM. 512x2048 (64 iterações, 64 blocos de grade para 170 SMs) leva 20,3 us; 2048x512 (16
//! iterações, 256 blocos) leva 3,3 us com os mesmos bytes. Os candidatos aumentam os bytes em voo por iteração e/ou o número de blocos.
//!
//! # Estrutura dos candidatos (um só kernel, generics `BM`, `K`, `U`, `UK = 32 U`)
//! Um bloco de lançamento calcula `BM` linhas. Cada iteração `j` carrega, em UMA operação, os `U` blocos Q8_0 consecutivos `b = U j .. U j + U - 1`
//! das `BM` linhas (tile `[BM, U, 32]`, ponteiros por byte como no kernel atual) e as `U` escalas f16, e acumula
//! `acc[r][u][l] += (d[r][b] * q[r][b][l]) * x[32 b + l]` com `b = U j + u`. Ao fim: `y[r] = reduce_sum_u( reduce_sum_l acc[r][u][l] )`.
//! Candidatos: `V2a` (BM = 8, U = 8: só mais bytes em voo), `V2b` (BM = 2, U = 8: 4x mais blocos de grade e bytes em voo), `V2c` (BM = 1, U = 16:
//! máximo de blocos e de bytes em voo por linha). BM efetivo = o maior de {BM do candidato, ..., 1} que divide as linhas; U efetivo = o maior de
//! {U do candidato, ..., 1} que divide `K/32` (todas as formas do Groot: K em {512, 2048, 4096}, `K/32` em {16, 64, 128}).
//!
//! # Contrato numérico (declarado ANTES de qualquer dado)
//! A acumulação continua em F32 e `d * q` continua exato (19 bits de mantissa). MUDA a ORDEM das somas, logo o resultado NÃO é bit a bit igual ao
//! do kernel atual (a medida reporta quantas linhas diferem e de quanto). Cada termo `t = (d q) x` entra no acumulador `acc[r][u][l]` do seu `b mod U`,
//! que soma `K/(32 U)` termos em sequência; depois a redução das 32 pistas (árvore de 5 níveis) e a das `U` posições (árvore de `log2 U` níveis).
//! Profundidade máxima de soma de qualquer termo: `K/(32 U) + 5 + log2 U`, mais o arredondamento do produto e a margem de fusão em `fma` (+2 como no
//! kernel atual). O kernel atual declara `K/32 + 5 + 2`. Como `U | K/32`, `K/(32 U) + log2 U <= K/32` sempre que `K/32 >= U`, ou seja a
//! profundidade dos candidatos é MENOR OU IGUAL à do atual e a análise padrão de soma (`|y - exato| <= gamma(prof) soma|termos|`, `gamma(n) = n u / (1 - n u)`)
//! dá, para QUALQUER ordem de árvore dentro dessas fronteiras, um limite menor ou igual ao do atual. Logo os limites D de `tests/q8_gpu_kernel.rs`
//! (que usam `prof = K/32 + 5 + 2`) valem SEM AMPLIAÇÃO para os três candidatos; o teste puro de `microbench_g8.rs` confere a desigualdade para as 11
//! formas. Premissa herdada (não nova): a árvore de `reduce_sum` do compilador não passa de `log2` do tamanho do eixo.
#![allow(unsafe_code)]
use crate::q8_gpu::{bytes_linha, ErroQ8Gpu};
use cuda_core::Stream;
use cutile::prelude::*;
use cutile::tensor::PartitionMut;
use cutile::tile_kernel::DevicePointer;
use std::sync::Arc;

#[cutile::module]
pub mod q8v2_kernels {
    use cutile::core::*;

    /// `y[r] = Σ_c W[r][c] * x[c]` com `W` em Q8_0 (bytes do GGUF). Grade: `linhas / BM` blocos. Ver a documentação do módulo.
    #[cutile::entry(unchecked_accesses = true)]
    unsafe fn gemv_q8_v2<const BM: i32, const K: i32, const U: i32, const UK: i32>(y: &mut Tensor<f32, { [BM] }>, w_p: *mut i8, x: &Tensor<f32, { [K] }>) {
        let part_x = x.partition(const_shape![UK]);
        let pid: (i32, i32, i32) = get_tile_block_id();
        let row_bytes: i32 = K / 32 * 34;
        let base: PointerTile<*mut i8, { [] }> = pointer_to_tile(w_p);
        let base111: PointerTile<*mut i8, { [1, 1, 1] }> = reshape_ptr(base, const_shape![1, 1, 1]);
        let base_q: PointerTile<*mut i8, { [BM, U, 32] }> = broadcast_ptr(base111, const_shape![BM, U, 32]);
        let base_s: PointerTile<*mut i8, { [BM, U, 1] }> = broadcast_ptr(base111, const_shape![BM, U, 1]);
        let iota_r: Tile<i32, { [BM] }> = iota(const_shape![BM]);
        let rows: Tile<i32, { [BM] }> = iota_r + broadcast_scalar(pid.0 * BM, const_shape![BM]);
        let rows3: Tile<i32, { [BM, 1, 1] }> = rows.reshape(const_shape![BM, 1, 1]);
        let row_off: Tile<i32, { [BM, 1, 1] }> = rows3 * broadcast_scalar(row_bytes, const_shape![BM, 1, 1]);
        let row_off_q: Tile<i32, { [BM, U, 32] }> = row_off.broadcast(const_shape![BM, U, 32]);
        let row_off_s: Tile<i32, { [BM, U, 1] }> = row_off.broadcast(const_shape![BM, U, 1]);
        let lane: Tile<i32, { [32] }> = iota(const_shape![32]);
        let lane3: Tile<i32, { [1, 1, 32] }> = lane.reshape(const_shape![1, 1, 32]);
        let lane_q: Tile<i32, { [BM, U, 32] }> = lane3.broadcast(const_shape![BM, U, 32]) + broadcast_scalar(2i32, const_shape![BM, U, 32]);
        let iu: Tile<i32, { [U] }> = iota(const_shape![U]);
        let iu_bytes: Tile<i32, { [U] }> = iu * broadcast_scalar(34i32, const_shape![U]);
        let iu3: Tile<i32, { [1, U, 1] }> = iu_bytes.reshape(const_shape![1, U, 1]);
        let u_q: Tile<i32, { [BM, U, 32] }> = iu3.broadcast(const_shape![BM, U, 32]);
        let u_s: Tile<i32, { [BM, U, 1] }> = iu3.broadcast(const_shape![BM, U, 1]);
        let fixo_q: Tile<i32, { [BM, U, 32] }> = row_off_q + lane_q + u_q;
        let fixo_s: Tile<i32, { [BM, U, 1] }> = row_off_s + u_s;
        let mut acc: Tile<f32, { [BM, U, 32] }> = constant(0.0f32, const_shape![BM, U, 32]);
        for j in 0i32..(K / UK) {
            let off_q: Tile<i32, { [BM, U, 32] }> = fixo_q + broadcast_scalar(j * U * 34, const_shape![BM, U, 32]);
            let pq: PointerTile<*mut i8, { [BM, U, 32] }> = base_q.offset_tile(off_q);
            let (qi, _tq): (Tile<i8, { [BM, U, 32] }>, Token) =
                load_ptr_tko(pq, ordering::Weak, None::<scope::TileBlock>, None, None, None, Latency::<0>);
            let off_s: Tile<i32, { [BM, U, 1] }> = fixo_s + broadcast_scalar(j * U * 34, const_shape![BM, U, 1]);
            let ps8: PointerTile<*mut i8, { [BM, U, 1] }> = base_s.offset_tile(off_s);
            let ps: PointerTile<*mut f16, { [BM, U, 1] }> = ptr_to_ptr(ps8);
            let (sd, _ts): (Tile<f16, { [BM, U, 1] }>, Token) = load_ptr_tko(ps, ordering::Weak, None::<scope::TileBlock>, None, None, None, Latency::<0>);
            let d: Tile<f32, { [BM, U, 1] }> = convert_tile(sd);
            let q: Tile<f32, { [BM, U, 32] }> = convert_tile(qi);
            let tx: Tile<f32, { [UK] }> = part_x.load([j]);
            let tx3: Tile<f32, { [1, U, 32] }> = tx.reshape(const_shape![1, U, 32]);
            acc = acc + (q * d.broadcast(const_shape![BM, U, 32])) * tx3.broadcast(const_shape![BM, U, 32]);
        }
        let r1: Tile<f32, { [BM, U] }> = reduce_sum(acc, 2i32);
        let r: Tile<f32, { [BM] }> = reduce_sum(r1, 1i32);
        y.store(r.reshape(const_shape![BM]));
    }
}

/// Os candidatos, selecionáveis em tempo de execução.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Candidato {
    V2a,
    V2b,
    V2c,
}

impl Candidato {
    pub const TODOS: [Candidato; 3] = [Candidato::V2a, Candidato::V2b, Candidato::V2c];
    pub fn nome(self) -> &'static str {
        match self {
            Candidato::V2a => "v2a",
            Candidato::V2b => "v2b",
            Candidato::V2c => "v2c",
        }
    }
    /// `(BM, U)` pedidos pelo candidato (antes do ajuste à forma).
    pub fn pedido(self) -> (usize, usize) {
        match self {
            Candidato::V2a => (8, 8),
            Candidato::V2b => (2, 8),
            Candidato::V2c => (1, 16),
        }
    }
}

/// `(BM, U)` efetivos para a forma: o maior `BM <= pedido` em {8, 4, 2, 1} que divide as linhas e o maior `U <= pedido` em {16, 8, 4, 2, 1} que
/// divide `colunas / 32`.
pub fn parametros(c: Candidato, linhas: usize, colunas: usize) -> (usize, usize) {
    let (bm0, u0) = c.pedido();
    let bm = [8, 4, 2, 1].into_iter().find(|&b| b <= bm0 && linhas % b == 0).unwrap_or(1);
    let nb = colunas / 32;
    let u = [16, 8, 4, 2, 1].into_iter().find(|&u| u <= u0 && nb % u == 0).unwrap_or(1);
    (bm, u)
}

/// Profundidade de soma declarada do candidato: `K/(32 U) + 5 + log2 U + 2` (o atual declara `K/32 + 5 + 2`).
pub fn profundidade(colunas: usize, u: usize) -> usize {
    colunas / 32 / u + 5 + u.trailing_zeros() as usize + 2
}

/// Valida a forma como `gemv_q8` e devolve `(BM, U)`.
pub fn confere(c: Candidato, w_addr: u64, linhas: usize, colunas: usize, x: &Tensor<f32>, y: &Tensor<f32>) -> Result<(usize, usize), ErroQ8Gpu> {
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
    Ok(parametros(c, linhas, colunas))
}

/// Generics do kernel para `(BM, U, K)`: `[BM, K, U, 32 U]`.
pub fn generics(bm: usize, u: usize, colunas: usize) -> Vec<String> {
    vec![bm.to_string(), colunas.to_string(), u.to_string(), (32 * u).to_string()]
}

/// `y = W·x` com o candidato `c`; lança e ESPERA a stream (`sync_on`), como `gemv_q8`.
///
/// # Safety
/// Mesmo contrato de `q8_gpu::gemv_q8`: `w_addr` aponta para `linhas * bytes_linha(colunas)` bytes legíveis do device, vivos durante a chamada,
/// alinhados em 2 bytes. O kernel não confere limites.
pub unsafe fn gemv_q8_v2(s: &Arc<Stream>, c: Candidato, w_addr: u64, linhas: usize, colunas: usize, x: &Tensor<f32>, y: &mut Tensor<f32>) -> Result<(), ErroQ8Gpu> {
    let (bm, u) = confere(c, w_addr, linhas, colunas, x, y)?;
    // SAFETY: contrato acima; `x` e `y` têm as formas conferidas; a grade `linhas / bm` cobre `y`.
    let w = unsafe { DevicePointer::<i8>::from_cu_deviceptr(w_addr as cuda_core::sys::CUdeviceptr) };
    unsafe {
        q8v2_kernels::gemv_q8_v2(y.partition([bm]), w, x).generics(generics(bm, u, colunas)).sync_on(s).map_err(|e| ErroQ8Gpu::Cuda(format!("{e:?}")))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parametros_dividem_linhas_e_blocos() {
        for (l, c) in [(512, 2048), (2048, 512), (8192, 2048), (2048, 4096), (248_320, 2048), (6, 64), (7, 96)] {
            for cand in Candidato::TODOS {
                let (bm, u) = parametros(cand, l, c);
                assert_eq!(l % bm, 0);
                assert_eq!((c / 32) % u, 0);
                assert!(bm <= cand.pedido().0 && u <= cand.pedido().1);
            }
        }
        assert_eq!(parametros(Candidato::V2c, 512, 2048), (1, 16));
        assert_eq!(parametros(Candidato::V2a, 512, 2048), (8, 8));
        assert_eq!(parametros(Candidato::V2b, 2048, 512), (2, 8));
    }

    #[test]
    fn profundidade_nunca_passa_da_do_kernel_atual() {
        for c in [512usize, 2048, 4096] {
            for cand in Candidato::TODOS {
                let (_, u) = parametros(cand, 512, c);
                assert!(profundidade(c, u) <= c / 32 + 5 + 2, "K={c} U={u}");
            }
        }
    }
}
