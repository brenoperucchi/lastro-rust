//! G13: os 8 experts de um token (de uma camada) em poucas grades, em vez de 5 lançamentos síncronos por expert (1600 lançamentos por token).
//! Atrás da chave PRÓPRIA `LASTRO_EXPERTS_GRADE` = `grade` (PADRÃO desde a troca de 16/11/2026: este módulo) ou `ref` (o laço por expert de
//! `moe_gpu::experts`, intocado); valor inválido é ERRO (nunca vira outra chave em silêncio). Critério e plano: `qual-runs/G13-EXPERTS-GRADE-20261116/`;
//! troca do padrão: `qual-runs/TROCA-EXPERTS-GRADE-PADRAO-20261116/NOTA.md`.
//!
//! # Padrão `grade` e o que ele exige (comportamento definido na troca)
//! O caminho agrupado só existe para 8 experts por token e com os experts em `LASTRO_GEMV_EXPERT=v2a` (o kernel é o `ea`). Com a chave AUSENTE (padrão
//! implícito), se esse requisito não vale (experts em `v1` ou `n_usados != 8`) o motor usa o laço `ref` (ver [`caminho_efetivo`]): quem pediu `v1` quer o
//! laço, e um modelo com outro `n_usados` continua funcionando. Com `LASTRO_EXPERTS_GRADE=grade` EXPLÍCITO (variável ou [`define_chave_grade`]) o requisito
//! não atendido continua sendo ERRO, como na G13. O grade NÃO é bit a bit igual ao `ref`: só a tolerância C2 da G13 foi provada.
//!
//! # Fases (4 lançamentos por camada em vez de 40)
//! 1. `gemv_q8_v2_grade` sobre a tabela das 16 matrizes gate (8) e up (8): `y = gu` de `16 x n_ff_exp`, `gu[e] = gate_e x`, `gu[8 + e] = up_e x`.
//! 2. `moe_silu_mul_grade`: `h[e] = silu(gu[e]) * gu[8 + e]` (8 blocos, um por expert; a MESMA expressão de `moe_silu_mul`).
//! 3. `gemv_q8_v2_grade` sobre a tabela dos 8 down, com `x = h` de `8 x n_ff_exp` (um vetor por expert): `dn[e] = down_e h[e]`.
//! 4. `moe_acc_grade`: `acc = ((0 + dn[0] w0) + dn[1] w1) + ... + dn[7] w7`, na ordem do top-k (a MESMA ordem e a mesma expressão de `moe_acc`, que o
//!    laço por expert aplica 8 vezes em ping-pong; a entrada inicial é um tensor de zeros, como no laço, para a mesma conta `0 + dn w`).
//!
//! # A tabela de endereços
//! Os 8 slots do cache de experts estão em endereços distintos, escolhidos pelo roteador a cada token: o kernel do laço recebe UM ponteiro `w_p`; o
//! novo recebe a tabela de `i64` no device (24 entradas: gate x 8, up x 8, down x 8, na ordem do top-k) e lê o ponteiro do seu bloco com `int_to_ptr`.
//! A tabela sobe por token e por camada (uma cópia síncrona pequena, 192 bytes) e é a única operação nova fora dos 4 lançamentos.
//!
//! # Contrato numérico (declarado ANTES de qualquer dado)
//! O corpo do `gemv_q8_v2` (`q8_gpu_v2::q8v2_kernels`, intocado, o `ea` BM = 8, U = 8) é copiado SEM alteração aritmética em `gemv_q8_v2_grade`: o que
//! muda é só de onde vem o ponteiro dos pesos (da tabela) e o deslocamento do vetor `x` (por expert no down). Cada bloco de grade faz as mesmas contas,
//! na mesma ordem, que o bloco equivalente do `ea` por expert; por isso se ESPERA igualdade bit a bit por expert e de ponta a ponta com o laço `ref`
//! (com os experts em `v2a`). Isso é uma expectativa, NÃO uma garantia (o compilador pode contrair `mul`/`add` em `fma` de modo diferente em
//! `moe_acc_grade`, que tem 8 somas em sequência no mesmo bloco): o critério da G13 exige só a tolerância C2 (a mesma da G12) e REGISTRA se o resultado
//! foi bit a bit igual. A queda para o laço é por chave, não por forma: com `grade`, forma ou `n_usados` fora do suportado é ERRO.
#![allow(unsafe_code)]
use crate::perfil_g6::{Op as OpPerfil, SyncOp};
use crate::q8_gpu::{bytes_linha, ErroQ8Gpu, LayoutExpert, Mat};
use cuda_core::Stream;
use cutile::prelude::*;
use cutile::tensor::PartitionMut;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;

/// Experts por token que o kernel agrupado suporta (os pesos do `moe_acc_grade` são 8 escalares). O Groot usa 8.
pub const N_EXPERTS_GRADE: usize = 8;
/// `BM` e `U` do `ea` (a regra de queda de `gemv_despacho::usa_ea`, que aqui vira erro).
const BM: usize = 8;
const U: usize = 8;

#[cutile::module]
pub mod grade_kernels {
    use cutile::core::*;

    /// O corpo de `q8v2_kernels::gemv_q8_v2` (mesmas contas, mesma ordem) para uma grade de `NM x (linhas / BM)` blocos. O bloco `pid.0` calcula as
    /// linhas `[rb BM, rb BM + BM)` da matriz `m = pid.0 / NB` (`rb = pid.0 - m NB`); o ponteiro dos pesos é `tab[TOFF + m]` (endereço do device em
    /// `i64`) e o vetor é `x[m XP * UK .. ]` (`XP = 0`: o mesmo `x` para todas as matrizes; `XP = K / UK`: um `x` de `K` valores por matriz).
    /// A saída é `y[m linhas + r]` (`y` é `NM x linhas` contíguo).
    #[cutile::entry(unchecked_accesses = true)]
    unsafe fn gemv_q8_v2_grade<const BM: i32, const K: i32, const U: i32, const UK: i32, const NB: i32, const TOFF: i32, const XP: i32>(
        y: &mut Tensor<f32, { [BM] }>,
        tab: &Tensor<i64, { [-1] }>,
        x: &Tensor<f32, { [-1] }>,
    ) {
        let part_x = x.partition(const_shape![UK]);
        let pid: (i32, i32, i32) = get_tile_block_id();
        let m: i32 = pid.0 / NB;
        let rb: i32 = pid.0 - m * NB;
        let tw: Tile<i64, { [1] }> = tab.partition(const_shape![1]).load([TOFF + m]);
        let tw3: Tile<i64, { [1, 1, 1] }> = tw.reshape(const_shape![1, 1, 1]);
        let base111: PointerTile<*mut i8, { [1, 1, 1] }> = int_to_ptr(tw3);
        let row_bytes: i32 = K / 32 * 34;
        let base_q: PointerTile<*mut i8, { [BM, U, 32] }> = broadcast_ptr(base111, const_shape![BM, U, 32]);
        let base_s: PointerTile<*mut i8, { [BM, U, 1] }> = broadcast_ptr(base111, const_shape![BM, U, 1]);
        let iota_r: Tile<i32, { [BM] }> = iota(const_shape![BM]);
        let rows: Tile<i32, { [BM] }> = iota_r + broadcast_scalar(rb * BM, const_shape![BM]);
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
            let tx: Tile<f32, { [UK] }> = part_x.load([m * XP + j]);
            let tx3: Tile<f32, { [1, U, 32] }> = tx.reshape(const_shape![1, U, 32]);
            acc = acc + (q * d.broadcast(const_shape![BM, U, 32])) * tx3.broadcast(const_shape![BM, U, 32]);
        }
        let r1: Tile<f32, { [BM, U] }> = reduce_sum(acc, 2i32);
        let r: Tile<f32, { [BM] }> = reduce_sum(r1, 1i32);
        y.store(r.reshape(const_shape![BM]));
    }

    /// `out[e] = silu(gu[e]) * gu[NE + e]`, um bloco por expert `e` (a expressão exata de `moe_silu_mul`: `(g / (1 + exp(-g))) * u`).
    #[cutile::entry(unchecked_accesses = true)]
    unsafe fn moe_silu_mul_grade<const N: i32, const NE: i32>(out: &mut Tensor<f32, { [N] }>, gu: &Tensor<f32, { [-1] }>) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let pg = gu.partition(const_shape![N]);
        let tg: Tile<f32, { [N] }> = pg.load([pid.0]);
        let tu: Tile<f32, { [N] }> = pg.load([pid.0 + NE]);
        let one: Tile<f32, { [N] }> = constant(1.0f32, const_shape![N]);
        out.store((tg / (one + exp(negf(tg)))) * tu);
    }

    /// `out = ((a0 + dn[0] w0) + dn[1] w1) + ... + dn[7] w7` (a expressão exata de `moe_acc`, `a + d * w`, 8 vezes na ordem do top-k); `a0` = zeros.
    #[cutile::entry(unchecked_accesses = true)]
    unsafe fn moe_acc_grade<const N: i32>(
        out: &mut Tensor<f32, { [N] }>,
        a0: &Tensor<f32, { [-1] }>,
        dn: &Tensor<f32, { [-1] }>,
        w0: f32,
        w1: f32,
        w2: f32,
        w3: f32,
        w4: f32,
        w5: f32,
        w6: f32,
        w7: f32,
    ) {
        let pd = dn.partition(const_shape![N]);
        let mut a: Tile<f32, { [N] }> = a0.partition(const_shape![N]).load([0i32]);
        let d0: Tile<f32, { [N] }> = pd.load([0i32]);
        a = a + d0 * w0.broadcast(const_shape![N]);
        let d1: Tile<f32, { [N] }> = pd.load([1i32]);
        a = a + d1 * w1.broadcast(const_shape![N]);
        let d2: Tile<f32, { [N] }> = pd.load([2i32]);
        a = a + d2 * w2.broadcast(const_shape![N]);
        let d3: Tile<f32, { [N] }> = pd.load([3i32]);
        a = a + d3 * w3.broadcast(const_shape![N]);
        let d4: Tile<f32, { [N] }> = pd.load([4i32]);
        a = a + d4 * w4.broadcast(const_shape![N]);
        let d5: Tile<f32, { [N] }> = pd.load([5i32]);
        a = a + d5 * w5.broadcast(const_shape![N]);
        let d6: Tile<f32, { [N] }> = pd.load([6i32]);
        a = a + d6 * w6.broadcast(const_shape![N]);
        let d7: Tile<f32, { [N] }> = pd.load([7i32]);
        a = a + d7 * w7.broadcast(const_shape![N]);
        out.store(a);
    }


    /// [`moe_acc_grade`] com os 8 pesos lidos do tensor `w` do device (escrito pelo `route_topk` na mesma stream). Mesmas contas, mesma ordem.
    #[cutile::entry(unchecked_accesses = true)]
    unsafe fn moe_acc_grade_dev<const N: i32>(
        out: &mut Tensor<f32, { [N] }>,
        a0: &Tensor<f32, { [-1] }>,
        dn: &Tensor<f32, { [-1] }>,
        w: &Tensor<f32, { [-1] }>,
    ) {
        let pw = w.partition(const_shape![1]);
        let w0: f32 = tile_to_scalar(pw.load([0i32]).reshape(const_shape![]));
        let w1: f32 = tile_to_scalar(pw.load([1i32]).reshape(const_shape![]));
        let w2: f32 = tile_to_scalar(pw.load([2i32]).reshape(const_shape![]));
        let w3: f32 = tile_to_scalar(pw.load([3i32]).reshape(const_shape![]));
        let w4: f32 = tile_to_scalar(pw.load([4i32]).reshape(const_shape![]));
        let w5: f32 = tile_to_scalar(pw.load([5i32]).reshape(const_shape![]));
        let w6: f32 = tile_to_scalar(pw.load([6i32]).reshape(const_shape![]));
        let w7: f32 = tile_to_scalar(pw.load([7i32]).reshape(const_shape![]));
        let pd = dn.partition(const_shape![N]);
        let mut a: Tile<f32, { [N] }> = a0.partition(const_shape![N]).load([0i32]);
        let d0: Tile<f32, { [N] }> = pd.load([0i32]);
        a = a + d0 * w0.broadcast(const_shape![N]);
        let d1: Tile<f32, { [N] }> = pd.load([1i32]);
        a = a + d1 * w1.broadcast(const_shape![N]);
        let d2: Tile<f32, { [N] }> = pd.load([2i32]);
        a = a + d2 * w2.broadcast(const_shape![N]);
        let d3: Tile<f32, { [N] }> = pd.load([3i32]);
        a = a + d3 * w3.broadcast(const_shape![N]);
        let d4: Tile<f32, { [N] }> = pd.load([4i32]);
        a = a + d4 * w4.broadcast(const_shape![N]);
        let d5: Tile<f32, { [N] }> = pd.load([5i32]);
        a = a + d5 * w5.broadcast(const_shape![N]);
        let d6: Tile<f32, { [N] }> = pd.load([6i32]);
        a = a + d6 * w6.broadcast(const_shape![N]);
        let d7: Tile<f32, { [N] }> = pd.load([7i32]);
        a = a + d7 * w7.broadcast(const_shape![N]);
        out.store(a);
    }

    /// G16 S3 fusion (F2, `LASTRO_S3_FUSE=on`): the three tail kernels of a layer in ONE launch, every expression the one of the separate kernels and in the same order.
    /// `acc_out = ((a0 + dn[0] w0) + ... ) + dn[7] w7` (`moe_acc_grade`), `shg_out = shd * (1 / (1 + exp(-p)))` with `p` the one element of `porta` (`moe_porta`) and
    /// `out = acc + shg` (`moe_soma`). The three results are written (the descent reads all of them); one block of `N` elements; the 8 weights stay scalars.
    #[cutile::entry(unchecked_accesses = true)]
    unsafe fn moe_tail_fused<const N: i32>(
        acc_out: &mut Tensor<f32, { [N] }>,
        shg_out: &mut Tensor<f32, { [N] }>,
        out: &mut Tensor<f32, { [N] }>,
        a0: &Tensor<f32, { [-1] }>,
        dn: &Tensor<f32, { [-1] }>,
        shd: &Tensor<f32, { [-1] }>,
        porta: &Tensor<f32, { [-1] }>,
        w0: f32,
        w1: f32,
        w2: f32,
        w3: f32,
        w4: f32,
        w5: f32,
        w6: f32,
        w7: f32,
    ) {
        let pd = dn.partition(const_shape![N]);
        let mut a: Tile<f32, { [N] }> = a0.partition(const_shape![N]).load([0i32]);
        let d0: Tile<f32, { [N] }> = pd.load([0i32]);
        a = a + d0 * w0.broadcast(const_shape![N]);
        let d1: Tile<f32, { [N] }> = pd.load([1i32]);
        a = a + d1 * w1.broadcast(const_shape![N]);
        let d2: Tile<f32, { [N] }> = pd.load([2i32]);
        a = a + d2 * w2.broadcast(const_shape![N]);
        let d3: Tile<f32, { [N] }> = pd.load([3i32]);
        a = a + d3 * w3.broadcast(const_shape![N]);
        let d4: Tile<f32, { [N] }> = pd.load([4i32]);
        a = a + d4 * w4.broadcast(const_shape![N]);
        let d5: Tile<f32, { [N] }> = pd.load([5i32]);
        a = a + d5 * w5.broadcast(const_shape![N]);
        let d6: Tile<f32, { [N] }> = pd.load([6i32]);
        a = a + d6 * w6.broadcast(const_shape![N]);
        let d7: Tile<f32, { [N] }> = pd.load([7i32]);
        a = a + d7 * w7.broadcast(const_shape![N]);
        acc_out.store(a);
        let ts: Tile<f32, { [N] }> = shd.partition(const_shape![N]).load([0i32]);
        let p: Tile<f32, { [1] }> = porta.partition(const_shape![1]).load([0i32]);
        let p: f32 = tile_to_scalar(p.reshape(const_shape![]));
        let pb: Tile<f32, { [N] }> = p.broadcast(const_shape![N]);
        let one: Tile<f32, { [N] }> = constant(1.0f32, const_shape![N]);
        let sg: Tile<f32, { [N] }> = ts * (one / (one + exp(negf(pb))));
        shg_out.store(sg);
        out.store(a + sg);
    }

    /// [`moe_tail_fused`] com os 8 pesos lidos do tensor `w` do device (escrito pelo `route_topk` na mesma stream). Mesmas contas, mesma ordem.
    #[cutile::entry(unchecked_accesses = true)]
    unsafe fn moe_tail_fused_dev<const N: i32>(
        acc_out: &mut Tensor<f32, { [N] }>,
        shg_out: &mut Tensor<f32, { [N] }>,
        out: &mut Tensor<f32, { [N] }>,
        a0: &Tensor<f32, { [-1] }>,
        dn: &Tensor<f32, { [-1] }>,
        shd: &Tensor<f32, { [-1] }>,
        porta: &Tensor<f32, { [-1] }>,
        w: &Tensor<f32, { [-1] }>,
    ) {
        let pw = w.partition(const_shape![1]);
        let w0: f32 = tile_to_scalar(pw.load([0i32]).reshape(const_shape![]));
        let w1: f32 = tile_to_scalar(pw.load([1i32]).reshape(const_shape![]));
        let w2: f32 = tile_to_scalar(pw.load([2i32]).reshape(const_shape![]));
        let w3: f32 = tile_to_scalar(pw.load([3i32]).reshape(const_shape![]));
        let w4: f32 = tile_to_scalar(pw.load([4i32]).reshape(const_shape![]));
        let w5: f32 = tile_to_scalar(pw.load([5i32]).reshape(const_shape![]));
        let w6: f32 = tile_to_scalar(pw.load([6i32]).reshape(const_shape![]));
        let w7: f32 = tile_to_scalar(pw.load([7i32]).reshape(const_shape![]));
        let pd = dn.partition(const_shape![N]);
        let mut a: Tile<f32, { [N] }> = a0.partition(const_shape![N]).load([0i32]);
        let d0: Tile<f32, { [N] }> = pd.load([0i32]);
        a = a + d0 * w0.broadcast(const_shape![N]);
        let d1: Tile<f32, { [N] }> = pd.load([1i32]);
        a = a + d1 * w1.broadcast(const_shape![N]);
        let d2: Tile<f32, { [N] }> = pd.load([2i32]);
        a = a + d2 * w2.broadcast(const_shape![N]);
        let d3: Tile<f32, { [N] }> = pd.load([3i32]);
        a = a + d3 * w3.broadcast(const_shape![N]);
        let d4: Tile<f32, { [N] }> = pd.load([4i32]);
        a = a + d4 * w4.broadcast(const_shape![N]);
        let d5: Tile<f32, { [N] }> = pd.load([5i32]);
        a = a + d5 * w5.broadcast(const_shape![N]);
        let d6: Tile<f32, { [N] }> = pd.load([6i32]);
        a = a + d6 * w6.broadcast(const_shape![N]);
        let d7: Tile<f32, { [N] }> = pd.load([7i32]);
        a = a + d7 * w7.broadcast(const_shape![N]);
        acc_out.store(a);
        let ts: Tile<f32, { [N] }> = shd.partition(const_shape![N]).load([0i32]);
        let p: Tile<f32, { [1] }> = porta.partition(const_shape![1]).load([0i32]);
        let p: f32 = tile_to_scalar(p.reshape(const_shape![]));
        let pb: Tile<f32, { [N] }> = p.broadcast(const_shape![N]);
        let one: Tile<f32, { [N] }> = constant(1.0f32, const_shape![N]);
        let sg: Tile<f32, { [N] }> = ts * (one / (one + exp(negf(pb))));
        shg_out.store(sg);
        out.store(a + sg);
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// A chave `LASTRO_EXPERTS_GRADE`

/// A chave de execução dos experts roteados (agrupamento).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChaveGrade {
    /// O laço por expert (5 lançamentos por expert), o comportamento anterior; por `LASTRO_EXPERTS_GRADE=ref`.
    Ref,
    /// Os 8 experts em 4 grades por camada (o padrão).
    Grade,
}

impl ChaveGrade {
    pub fn nome(self) -> &'static str {
        match self {
            ChaveGrade::Ref => "ref",
            ChaveGrade::Grade => "grade",
        }
    }
}

/// Lê o texto da chave: `ref` ou `grade` (exatamente, minúsculas). Qualquer outro texto é erro.
pub fn le_chave_grade(texto: &str) -> Result<ChaveGrade, ErroQ8Gpu> {
    match texto {
        "ref" => Ok(ChaveGrade::Ref),
        "grade" => Ok(ChaveGrade::Grade),
        outro => Err(ErroQ8Gpu::Forma(format!("LASTRO_EXPERTS_GRADE inválida '{outro}' (use ref ou grade)"))),
    }
}

/// Chave a partir do valor (opcional) da variável: ausente = `grade` (o padrão); presente = [`le_chave_grade`].
pub fn chave_grade_do_texto(t: Option<&str>) -> Result<ChaveGrade, ErroQ8Gpu> {
    match t {
        None => Ok(ChaveGrade::Grade),
        Some(t) => le_chave_grade(t),
    }
}

// UM estado atômico para a chave e a explicitude (publicados juntos, lidos de uma vez):
// 0 = ainda não definido (lê o ambiente na primeira chamada), 1 = ref (sempre explícito: não existe padrão ref), 2 = grade IMPLÍCITO (padrão),
// 3 = grade EXPLÍCITO (variável `grade` ou [`define_chave_grade`]).
const E_NAO_DEF: u8 = 0;
const E_REF: u8 = 1;
const E_GRADE_IMPL: u8 = 2;
const E_GRADE_EXPL: u8 = 3;
static ESTADO_GRADE: AtomicU8 = AtomicU8::new(E_NAO_DEF);

/// Estado inicial pelo texto da variável (ausente = grade implícito; `ref` e `grade` presentes = explícitos; outro texto = erro).
fn estado_do_texto(t: Option<&str>) -> Result<u8, ErroQ8Gpu> {
    Ok(match (chave_grade_do_texto(t)?, t.is_some()) {
        (ChaveGrade::Ref, _) => E_REF,
        (ChaveGrade::Grade, false) => E_GRADE_IMPL,
        (ChaveGrade::Grade, true) => E_GRADE_EXPL,
    })
}

fn decodifica(e: u8) -> Option<(ChaveGrade, bool)> {
    match e {
        E_REF => Some((ChaveGrade::Ref, true)),
        E_GRADE_IMPL => Some((ChaveGrade::Grade, false)),
        E_GRADE_EXPL => Some((ChaveGrade::Grade, true)),
        _ => None,
    }
}

/// Estado vigente da célula: se ainda não definido, publica `inicial()` em UM `compare_exchange` (quem perde a corrida usa o estado de quem ganhou; nenhum
/// estado intermediário é visível). O texto do ambiente só é lido quando a célula está vazia.
fn resolve(cell: &AtomicU8, inicial: impl FnOnce() -> Result<u8, ErroQ8Gpu>) -> Result<(ChaveGrade, bool), ErroQ8Gpu> {
    if let Some(r) = decodifica(cell.load(Ordering::SeqCst)) {
        return Ok(r);
    }
    let novo = inicial()?;
    let vigente = match cell.compare_exchange(E_NAO_DEF, novo, Ordering::SeqCst, Ordering::SeqCst) {
        Ok(_) => novo,
        Err(outro) => outro,
    };
    decodifica(vigente).ok_or_else(|| ErroQ8Gpu::Forma("LASTRO_EXPERTS_GRADE: estado interno inválido".into()))
}

/// Fixa a chave no processo, como pedido EXPLÍCITO (usado pelo harness da G13 para alternar `ref` e `grade` na mesma execução; o motor só lê o ambiente).
pub fn define_chave_grade(c: ChaveGrade) {
    ESTADO_GRADE.store(if c == ChaveGrade::Ref { E_REF } else { E_GRADE_EXPL }, Ordering::SeqCst);
}

fn inicial_do_ambiente() -> Result<u8, ErroQ8Gpu> {
    match std::env::var("LASTRO_EXPERTS_GRADE") {
        Ok(t) => estado_do_texto(Some(&t)),
        Err(std::env::VarError::NotPresent) => estado_do_texto(None),
        Err(e) => Err(ErroQ8Gpu::Forma(format!("LASTRO_EXPERTS_GRADE ilegível: {e}"))),
    }
}

/// A chave vigente E se foi pedida explicitamente, de uma só leitura do estado atômico: a fixada por [`define_chave_grade`] ou, na primeira chamada sem
/// fixação, `LASTRO_EXPERTS_GRADE` (ausente = `grade` implícito). Inválida = erro.
pub fn chave_grade_e_explicita() -> Result<(ChaveGrade, bool), ErroQ8Gpu> {
    resolve(&ESTADO_GRADE, inicial_do_ambiente)
}

/// A chave vigente (ver [`chave_grade_e_explicita`]).
pub fn chave_grade() -> Result<ChaveGrade, ErroQ8Gpu> {
    chave_grade_e_explicita().map(|(c, _)| c)
}

/// A forma do expert que o caminho agrupado suporta: as MESMAS condições de [`plano_gemv`] (gate/up `inter x hidden`, down `hidden x inter`: `usa_ea`,
/// limites de 2 GiB e de índices), mais as de [`silu_grade`] e [`acc_grade`] (`inter` e `hidden` potências de dois). Pura (sem GPU).
pub fn forma_suportada(layout: LayoutExpert) -> bool {
    let p2 = |v: usize| v > 0 && v.is_power_of_two();
    if !p2(layout.inter) || !p2(layout.hidden) {
        return false;
    }
    let (Ok((_, l_gu, c_gu)), Ok((_, l_dn, c_dn))) = (layout.matriz(0, Mat::Gate), layout.matriz(0, Mat::Down)) else {
        return false;
    };
    plano_gemv(2 * N_EXPERTS_GRADE, l_gu, c_gu, 0, false).is_ok() && plano_gemv(N_EXPERTS_GRADE, l_dn, c_dn, 2 * N_EXPERTS_GRADE, true).is_ok()
}

/// Caminho que o motor segue: a chave, salvo no padrão IMPLÍCITO (`explicita == false`) com `grade` quando os experts não estão em `v2a`,
/// `n_usados != 8` ou a forma não é suportada (`forma_ok`, de [`forma_suportada`]), que cai no laço `ref`. Chave explícita nunca é trocada (o caminho
/// agrupado recusa com erro o que não suporta).
pub fn caminho_efetivo(chave: ChaveGrade, explicita: bool, experts_v2a: bool, n_usados: usize, forma_ok: bool) -> ChaveGrade {
    if chave == ChaveGrade::Grade && !explicita && (!experts_v2a || n_usados != N_EXPERTS_GRADE || !forma_ok) {
        ChaveGrade::Ref
    } else {
        chave
    }
}

// Contadores de chamadas de `experts()` por caminho (evidência de que o caminho agrupado rodou: o resultado pode ser bit a bit igual ao do laço).
static CHAMADAS_REF: AtomicU64 = AtomicU64::new(0);
static CHAMADAS_GRADE: AtomicU64 = AtomicU64::new(0);

pub fn conta_ref() {
    CHAMADAS_REF.fetch_add(1, Ordering::SeqCst);
}

pub fn conta_grade() {
    CHAMADAS_GRADE.fetch_add(1, Ordering::SeqCst);
}

/// `(chamadas do laço por expert, chamadas do caminho agrupado)` de `experts()` desde o início do processo (uma por camada MoE e por token).
pub fn contadores() -> (u64, u64) {
    (CHAMADAS_REF.load(Ordering::SeqCst), CHAMADAS_GRADE.load(Ordering::SeqCst))
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Plano, tabela e lançamentos

/// Como se lança uma fase: esperando a stream (o motor, com a atribuição do perfil G6) ou só enfileirando (o microbench encadeado).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lanc {
    Sync,
    Async,
}

/// Parâmetros de uma fase de gemv agrupado.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlanoGemv {
    /// Matrizes na fase (16 em gate+up, 8 no down).
    pub nm: usize,
    pub linhas: usize,
    pub colunas: usize,
    /// Primeira entrada da tabela de endereços usada pela fase.
    pub toff: usize,
    /// `x` por matriz (down) em vez de um só `x` (gate+up).
    pub x_por_matriz: bool,
    /// Blocos de grade por matriz (`linhas / BM`).
    pub nb: usize,
    /// Blocos de grade da fase (`nm x nb`).
    pub blocos: usize,
}

/// Valida a fase e calcula a grade. Só vale o que o `ea` vale (`usa_ea`: `linhas % 8 == 0`, `colunas % 256 == 0`); o resto é ERRO (a chave `grade` não cai em silêncio).
pub fn plano_gemv(nm: usize, linhas: usize, colunas: usize, toff: usize, x_por_matriz: bool) -> Result<PlanoGemv, ErroQ8Gpu> {
    if nm == 0 || !crate::gemv_despacho::usa_ea(linhas, colunas) {
        return Err(ErroQ8Gpu::Forma(format!("grade: fase de {nm} matrizes {linhas}x{colunas} fora do que o ea suporta (linhas % 8 == 0, colunas % 256 == 0)")));
    }
    let por_linha = bytes_linha(colunas)?;
    if linhas.checked_mul(por_linha).map_or(true, |t| t > i32::MAX as usize) {
        return Err(ErroQ8Gpu::Forma(format!("grade: matriz de {linhas}x{colunas} passa de 2 GiB (índices de byte são i32 no kernel)")));
    }
    let nb = linhas / BM;
    let blocos = nm.checked_mul(nb).filter(|&b| b <= i32::MAX as usize / 2).ok_or_else(|| ErroQ8Gpu::Forma("grade: blocos de grade demais".into()))?;
    let xp_ok = colunas / (32 * U);
    if toff.checked_add(nm).map_or(true, |t| t > i32::MAX as usize) || nm.checked_mul(xp_ok).map_or(true, |t| t > i32::MAX as usize) {
        return Err(ErroQ8Gpu::Forma("grade: índice da tabela ou do vetor transborda".into()));
    }
    Ok(PlanoGemv { nm, linhas, colunas, toff, x_por_matriz, nb, blocos })
}

impl PlanoGemv {
    /// Generics do kernel: `[BM, K, U, 32 U, NB, TOFF, XP]` (`XP` = iterações por vetor quando o `x` é por matriz, senão 0).
    pub fn generics(&self) -> Vec<String> {
        let xp = if self.x_por_matriz { self.colunas / (32 * U) } else { 0 };
        vec![BM.to_string(), self.colunas.to_string(), U.to_string(), (32 * U).to_string(), self.nb.to_string(), self.toff.to_string(), xp.to_string()]
    }
    /// Floats de `y` (`nm x linhas`) e de `x` (`nm x colunas` ou `colunas`).
    pub fn y_len(&self) -> usize {
        self.nm * self.linhas
    }
    pub fn x_len(&self) -> usize {
        if self.x_por_matriz {
            self.nm * self.colunas
        } else {
            self.colunas
        }
    }
}

/// A tabela de endereços das matrizes: 24 entradas `i64` (gate x 8, up x 8, down x 8), na ordem de `fatias` (a do top-k). Cada endereço de fatia
/// tem de ser par e positivo e o fim do slot tem de caber em `i64`.
pub fn tabela_enderecos(fatias: &[u64], layout: LayoutExpert) -> Result<Vec<i64>, ErroQ8Gpu> {
    let mut t = vec![0i64; 3 * N_EXPERTS_GRADE];
    escreve_tabela(&mut t, fatias, layout)?;
    Ok(t)
}

/// A mesma tabela de [`tabela_enderecos`] escrita num buffer EXISTENTE de 24 entradas (a unidade A: a tabela fixa do `MoeRascunho`, sem alocar um `Vec` por
/// camada e por token). O conteúdo é idêntico entre as duas funções; erro deixa `destino` como estava.
pub fn escreve_tabela(destino: &mut [i64], fatias: &[u64], layout: LayoutExpert) -> Result<(), ErroQ8Gpu> {
    if fatias.len() != N_EXPERTS_GRADE {
        return Err(ErroQ8Gpu::Forma(format!("grade: {} experts (esperado {N_EXPERTS_GRADE})", fatias.len())));
    }
    if destino.len() != 3 * N_EXPERTS_GRADE {
        return Err(ErroQ8Gpu::Forma(format!("grade: destino da tabela com {} entradas (esperado {})", destino.len(), 3 * N_EXPERTS_GRADE)));
    }
    let bytes = layout.bytes_expert()? as u64;
    let mut t = [0i64; 3 * N_EXPERTS_GRADE];
    let mut k = 0;
    for m in [Mat::Gate, Mat::Up, Mat::Down] {
        let off = layout.matriz(0, m)?.0 as u64;
        for &a in fatias {
            if a == 0 || a % 2 != 0 || a.checked_add(bytes).map_or(true, |f| f > i64::MAX as u64) {
                return Err(ErroQ8Gpu::Forma(format!("grade: endereço de slot {a:#x} inválido (zero, ímpar ou transborda)")));
            }
            t[k] = (a + off) as i64;
            k += 1;
        }
    }
    destino.copy_from_slice(&t);
    Ok(())
}

fn dim(t: &Tensor<f32>) -> usize {
    t.shape().iter().map(|&v| v as usize).product()
}

/// Uma fase de gemv agrupado: `y[m] = W_m x` (ou `W_m x[m]`) para as `nm` matrizes da tabela a partir de `toff`.
///
/// # Safety
/// As `nm` entradas `tab[toff..toff + nm]` são endereços de device pares de matrizes Q8_0 de `linhas x colunas` (conferido por [`tabela_enderecos`] e pelo
/// slot do cache), vivas durante a chamada (até a espera da stream); o kernel não confere limites.
pub unsafe fn gemv_grade(s: &Arc<Stream>, lanc: Lanc, p: &PlanoGemv, tab: &Tensor<i64>, x: &Tensor<f32>, y: &mut Tensor<f32>) -> Result<(), ErroQ8Gpu> {
    let tab_len: usize = tab.shape().iter().map(|&v| v as usize).product();
    if tab_len < p.toff + p.nm {
        return Err(ErroQ8Gpu::Forma(format!("grade: tabela com {tab_len} entradas, a fase usa até {}", p.toff + p.nm)));
    }
    if dim(y) != p.y_len() || dim(x) != p.x_len() {
        return Err(ErroQ8Gpu::Forma(format!("grade: y com {} e x com {} valores, esperado {} e {}", dim(y), dim(x), p.y_len(), p.x_len())));
    }
    let g = p.generics();
    // SAFETY: contrato acima; a grade `nm x linhas / 8` cobre `y` (`nm x linhas`); `tab` e `x` têm os tamanhos conferidos.
    unsafe {
        match lanc {
            Lanc::Sync => { grade_kernels::gemv_q8_v2_grade(y.partition([BM]), tab, x).generics(g).sync_op(s, OpPerfil::Kernel).map_err(|e| ErroQ8Gpu::Cuda(format!("{e:?}")))?; }
            Lanc::Async => { grade_kernels::gemv_q8_v2_grade(y.partition([BM]), tab, x).generics(g).async_on(s).map_err(|e| ErroQ8Gpu::Cuda(format!("{e:?}")))?; }
        }
    }
    Ok(())
}

/// `h[e] = silu(gu[e]) * gu[8 + e]` para os 8 experts (`gu` tem `16 f`, `h` tem `8 f`).
///
/// # Safety
/// `gu` e `h` têm os tamanhos conferidos aqui; o kernel não confere limites e `f` é potência de dois (o tile).
pub unsafe fn silu_grade(s: &Arc<Stream>, lanc: Lanc, h: &mut Tensor<f32>, gu: &Tensor<f32>, f: usize) -> Result<(), ErroQ8Gpu> {
    if f == 0 || !f.is_power_of_two() || dim(h) != N_EXPERTS_GRADE * f || dim(gu) != 2 * N_EXPERTS_GRADE * f {
        return Err(ErroQ8Gpu::Forma(format!("grade: silu com f {f}, h {} e gu {} valores", dim(h), dim(gu))));
    }
    let g = vec![f.to_string(), N_EXPERTS_GRADE.to_string()];
    // SAFETY: contrato acima; a grade `8 f / f` = 8 blocos cobre `h`.
    unsafe {
        match lanc {
            Lanc::Sync => { grade_kernels::moe_silu_mul_grade(h.partition([f]), gu).generics(g).sync_op(s, OpPerfil::Kernel).map_err(|e| ErroQ8Gpu::Cuda(format!("{e:?}")))?; }
            Lanc::Async => { grade_kernels::moe_silu_mul_grade(h.partition([f]), gu).generics(g).async_on(s).map_err(|e| ErroQ8Gpu::Cuda(format!("{e:?}")))?; }
        }
    }
    Ok(())
}

/// `out = ((zero + dn[0] w0) + ...) + dn[7] w7`, com `zero` um tensor de zeros de `n` floats.
///
/// # Safety
/// `out`, `zero` têm `n` floats e `dn` tem `8 n` (conferido aqui); `n` potência de dois; o kernel não confere limites.
pub unsafe fn acc_grade(s: &Arc<Stream>, lanc: Lanc, out: &mut Tensor<f32>, zero: &Tensor<f32>, dn: &Tensor<f32>, w: &[f32; N_EXPERTS_GRADE], n: usize) -> Result<(), ErroQ8Gpu> {
    if n == 0 || !n.is_power_of_two() || dim(out) != n || dim(zero) != n || dim(dn) != N_EXPERTS_GRADE * n {
        return Err(ErroQ8Gpu::Forma(format!("grade: acc com n {n}, out {}, zero {} e dn {} valores", dim(out), dim(zero), dim(dn))));
    }
    if w.iter().any(|v| !v.is_finite()) {
        return Err(ErroQ8Gpu::Forma("grade: peso de expert não finito".into()));
    }
    let g = vec![n.to_string()];
    // SAFETY: contrato acima; a grade `n / n` = 1 bloco cobre `out`.
    unsafe {
        match lanc {
            Lanc::Sync => { grade_kernels::moe_acc_grade(out.partition([n]), zero, dn, w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]).generics(g).sync_op(s, OpPerfil::Kernel).map_err(|e| ErroQ8Gpu::Cuda(format!("{e:?}")))?; }
            Lanc::Async => { grade_kernels::moe_acc_grade(out.partition([n]), zero, dn, w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]).generics(g).async_on(s).map_err(|e| ErroQ8Gpu::Cuda(format!("{e:?}")))?; }
        }
    }
    Ok(())
}


/// [`acc_grade`] com os pesos no device: `w` tem 8 floats (conferido). A finitude dos pesos não é conferida aqui (está no device): quem escreve `w`
/// é o `route_topk`, que só escreve com logits finitos (contador `bad`).
///
/// # Safety
/// O de [`acc_grade`], e `w` vive e não é escrito por outra stream até a espera da stream.
pub unsafe fn acc_grade_dev(s: &Arc<Stream>, lanc: Lanc, out: &mut Tensor<f32>, zero: &Tensor<f32>, dn: &Tensor<f32>, w: &Tensor<f32>, n: usize) -> Result<(), ErroQ8Gpu> {
    if n == 0 || !n.is_power_of_two() || dim(out) != n || dim(zero) != n || dim(dn) != N_EXPERTS_GRADE * n || dim(w) != N_EXPERTS_GRADE {
        return Err(ErroQ8Gpu::Forma(format!("grade: acc_dev com n {n}, out {}, zero {}, dn {} e w {} valores", dim(out), dim(zero), dim(dn), dim(w))));
    }
    let g = vec![n.to_string()];
    // SAFETY: contrato acima; a grade `n / n` = 1 bloco cobre `out`.
    unsafe {
        match lanc {
            Lanc::Sync => { grade_kernels::moe_acc_grade_dev(out.partition([n]), zero, dn, w).generics(g).sync_op(s, OpPerfil::Kernel).map_err(|e| ErroQ8Gpu::Cuda(format!("{e:?}")))?; }
            Lanc::Async => { grade_kernels::moe_acc_grade_dev(out.partition([n]), zero, dn, w).generics(g).async_on(s).map_err(|e| ErroQ8Gpu::Cuda(format!("{e:?}")))?; }
        }
    }
    Ok(())
}

/// G16 S3 fusion (F2): the tail of a layer in ONE launch (see `moe_tail_fused`): `acc` = the weighted sum of the 8 experts, `shg` = `shd * sigmoid(porta)`, `out` = `acc + shg`.
///
/// # Safety
/// `acc`, `shg`, `out`, `zero` and `shd` have `n` floats, `dn` has `8 n` and `porta` has one float (checked here); `n` is a power of two; the kernel checks no bounds; with
/// `Lanc::Async` every tensor lives until the stream is waited for (the descent of the segment).
#[allow(clippy::too_many_arguments)]
pub unsafe fn tail_fused(s: &Arc<Stream>, lanc: Lanc, acc: &mut Tensor<f32>, shg: &mut Tensor<f32>, out: &mut Tensor<f32>, zero: &Tensor<f32>, dn: &Tensor<f32>, shd: &Tensor<f32>, porta: &Tensor<f32>, w: &[f32; N_EXPERTS_GRADE], n: usize) -> Result<(), ErroQ8Gpu> {
    if n == 0 || !n.is_power_of_two() || [dim(acc), dim(shg), dim(out), dim(zero), dim(shd)] != [n; 5] || dim(dn) != N_EXPERTS_GRADE * n || dim(porta) != 1 {
        return Err(ErroQ8Gpu::Forma(format!("fused tail: n {n}, acc {}, shg {}, out {}, zero {}, shd {}, dn {} and porta {} values", dim(acc), dim(shg), dim(out), dim(zero), dim(shd), dim(dn), dim(porta))));
    }
    if w.iter().any(|v| !v.is_finite()) {
        return Err(ErroQ8Gpu::Forma("fused tail: non-finite expert weight".into()));
    }
    let g = vec![n.to_string()];
    // SAFETY: contract above; the grid `n / n` = 1 block covers the three outputs.
    unsafe {
        match lanc {
            Lanc::Sync => { grade_kernels::moe_tail_fused(acc.partition([n]), shg.partition([n]), out.partition([n]), zero, dn, shd, porta, w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]).generics(g).sync_op(s, OpPerfil::Kernel).map_err(|e| ErroQ8Gpu::Cuda(format!("{e:?}")))?; }
            Lanc::Async => { grade_kernels::moe_tail_fused(acc.partition([n]), shg.partition([n]), out.partition([n]), zero, dn, shd, porta, w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]).generics(g).async_on(s).map_err(|e| ErroQ8Gpu::Cuda(format!("{e:?}")))?; }
        }
    }
    Ok(())
}


/// [`tail_fused`] com os pesos no device (`w` com 8 floats, conferido). Safety: a de [`tail_fused`] e a de [`acc_grade_dev`].
#[allow(clippy::too_many_arguments)]
pub unsafe fn tail_fused_dev(s: &Arc<Stream>, lanc: Lanc, acc: &mut Tensor<f32>, shg: &mut Tensor<f32>, out: &mut Tensor<f32>, zero: &Tensor<f32>, dn: &Tensor<f32>, shd: &Tensor<f32>, porta: &Tensor<f32>, w: &Tensor<f32>, n: usize) -> Result<(), ErroQ8Gpu> {
    if n == 0 || !n.is_power_of_two() || [dim(acc), dim(shg), dim(out), dim(zero), dim(shd)] != [n; 5] || dim(dn) != N_EXPERTS_GRADE * n || dim(porta) != 1 || dim(w) != N_EXPERTS_GRADE {
        return Err(ErroQ8Gpu::Forma(format!("fused tail_dev: n {n}, acc {}, shg {}, out {}, zero {}, shd {}, dn {}, porta {} and w {} values", dim(acc), dim(shg), dim(out), dim(zero), dim(shd), dim(dn), dim(porta), dim(w))));
    }
    let g = vec![n.to_string()];
    // SAFETY: contrato acima; a grade `n / n` = 1 bloco cobre as três saídas.
    unsafe {
        match lanc {
            Lanc::Sync => { grade_kernels::moe_tail_fused_dev(acc.partition([n]), shg.partition([n]), out.partition([n]), zero, dn, shd, porta, w).generics(g).sync_op(s, OpPerfil::Kernel).map_err(|e| ErroQ8Gpu::Cuda(format!("{e:?}")))?; }
            Lanc::Async => { grade_kernels::moe_tail_fused_dev(acc.partition([n]), shg.partition([n]), out.partition([n]), zero, dn, shd, porta, w).generics(g).async_on(s).map_err(|e| ErroQ8Gpu::Cuda(format!("{e:?}")))?; }
        }
    }
    Ok(())
}

/// Os 4 lançamentos dos 8 experts de um token: gate+up, silu, down, acumulação ponderada (resultado em `out`).
///
/// # Safety
/// Os 24 endereços de `tab` (de [`tabela_enderecos`]) apontam para os slots de 8 experts com os bytes de [`LayoutExpert::bytes_expert`], vivos até a espera
/// da stream; `x` tem `hidden` floats, `gu` `16 inter`, `h` `8 inter`, `dn` `8 hidden`, `zero` e `out` `hidden` (tamanhos conferidos nas fases).
#[allow(clippy::too_many_arguments)]
pub unsafe fn lanca_experts(
    s: &Arc<Stream>,
    lanc: Lanc,
    layout: LayoutExpert,
    tab: &Tensor<i64>,
    x: &Tensor<f32>,
    gu: &mut Tensor<f32>,
    h: &mut Tensor<f32>,
    dn: &mut Tensor<f32>,
    zero: &Tensor<f32>,
    out: &mut Tensor<f32>,
    w: &[f32; N_EXPERTS_GRADE],
) -> Result<(), ErroQ8Gpu> {
    let (_, l_gu, c_gu) = layout.matriz(0, Mat::Gate)?;
    let (_, l_dn, c_dn) = layout.matriz(0, Mat::Down)?;
    let p_gu = plano_gemv(2 * N_EXPERTS_GRADE, l_gu, c_gu, 0, false)?;
    let p_dn = plano_gemv(N_EXPERTS_GRADE, l_dn, c_dn, 2 * N_EXPERTS_GRADE, true)?;
    // SAFETY: contrato acima, repassado a cada fase.
    unsafe {
        crate::event_profile::before(s, crate::event_profile::Stage::ExpGateUp);
        gemv_grade(s, lanc, &p_gu, tab, x, gu)?;
        crate::event_profile::after(s, crate::event_profile::Stage::ExpGateUp);
        crate::event_profile::before(s, crate::event_profile::Stage::ExpSilu);
        silu_grade(s, lanc, h, gu, layout.inter)?;
        crate::event_profile::after(s, crate::event_profile::Stage::ExpSilu);
        crate::event_profile::before(s, crate::event_profile::Stage::ExpDown);
        gemv_grade(s, lanc, &p_dn, tab, h, dn)?;
        crate::event_profile::after(s, crate::event_profile::Stage::ExpDown);
        crate::event_profile::before(s, crate::event_profile::Stage::ExpAcc);
        acc_grade(s, lanc, out, zero, dn, w, layout.hidden)?;
        crate::event_profile::after(s, crate::event_profile::Stage::ExpAcc);
    }
    Ok(())
}

/// The first three launches of the 8 experts of a token (gate+up, silu, down) WITHOUT the weighted sum: the fused tail of the layer (`LASTRO_S3_FUSE=on`) does the sum.
/// The per-kernel events are not taken (the fused path runs only with the events off).
///
/// # Safety
/// The contract of [`lanca_experts`] (the result of the down phase is in `dn`).
#[allow(clippy::too_many_arguments)]
pub unsafe fn lanca_experts_to_down(s: &Arc<Stream>, lanc: Lanc, layout: LayoutExpert, tab: &Tensor<i64>, x: &Tensor<f32>, gu: &mut Tensor<f32>, h: &mut Tensor<f32>, dn: &mut Tensor<f32>) -> Result<(), ErroQ8Gpu> {
    let (_, l_gu, c_gu) = layout.matriz(0, Mat::Gate)?;
    let (_, l_dn, c_dn) = layout.matriz(0, Mat::Down)?;
    let p_gu = plano_gemv(2 * N_EXPERTS_GRADE, l_gu, c_gu, 0, false)?;
    let p_dn = plano_gemv(N_EXPERTS_GRADE, l_dn, c_dn, 2 * N_EXPERTS_GRADE, true)?;
    // SAFETY: contract above, passed on to each phase.
    unsafe {
        gemv_grade(s, lanc, &p_gu, tab, x, gu)?;
        silu_grade(s, lanc, h, gu, layout.inter)?;
        gemv_grade(s, lanc, &p_dn, tab, h, dn)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const L: LayoutExpert = LayoutExpert { hidden: 2048, inter: 512 };

    #[test]
    fn chave_ausente_e_grade_o_padrao_ref_por_chave_e_valor_invalido_e_erro() {
        assert_eq!(chave_grade_do_texto(None).unwrap(), ChaveGrade::Grade);
        assert_eq!(chave_grade_do_texto(Some("ref")).unwrap(), ChaveGrade::Ref);
        assert_eq!(chave_grade_do_texto(Some("grade")).unwrap(), ChaveGrade::Grade);
        for ruim in ["", "Grade", "GRADE", "v2a", "grade ", " ref", "1", "true", "refgrade"] {
            assert!(chave_grade_do_texto(Some(ruim)).is_err(), "{ruim:?}");
        }
        assert_eq!(ChaveGrade::Ref.nome(), "ref");
        assert_eq!(ChaveGrade::Grade.nome(), "grade");
    }

    #[test]
    fn escreve_tabela_e_identica_a_tabela_enderecos_e_erro_nao_toca_o_destino() {
        let fatias: Vec<u64> = (0..8).map(|i| 0x7000_0000_0000 + (i as u64) * 0x10_0000).collect();
        let ref_t = tabela_enderecos(&fatias, L).unwrap();
        let mut d = [0x55i64; 24];
        escreve_tabela(&mut d, &fatias, L).unwrap();
        assert_eq!(d.to_vec(), ref_t);
        // reescrever com outros endereços substitui TUDO (nenhuma entrada fica da camada anterior)
        let outras: Vec<u64> = fatias.iter().map(|a| a + 0x1000).collect();
        escreve_tabela(&mut d, &outras, L).unwrap();
        assert_eq!(d.to_vec(), tabela_enderecos(&outras, L).unwrap());
        // erro (endereço ímpar, tamanho errado) deixa o destino intacto
        let antes = d;
        let mut ruim = fatias.clone();
        ruim[3] += 1;
        assert!(escreve_tabela(&mut d, &ruim, L).is_err());
        assert!(escreve_tabela(&mut d, &fatias[..7], L).is_err());
        assert!(escreve_tabela(&mut [0i64; 23], &fatias, L).is_err());
        assert_eq!(d, antes);
    }

    #[test]
    fn variavel_ausente_e_grade() {
        assert_eq!(chave_grade_do_texto(None).unwrap(), ChaveGrade::Grade);
    }

    #[test]
    fn padrao_implicito_cai_no_ref_com_experts_v1_n_usados_ou_forma_fora_do_suportado_e_explicito_nunca() {
        use ChaveGrade::{Grade, Ref};
        assert_eq!(caminho_efetivo(Grade, false, true, 8, true), Grade);
        assert_eq!(caminho_efetivo(Grade, false, false, 8, true), Ref); // experts em v1
        assert_eq!(caminho_efetivo(Grade, false, true, 4, true), Ref); // n_usados != 8
        assert_eq!(caminho_efetivo(Grade, false, true, 8, false), Ref); // forma fora do suportado
        assert_eq!(caminho_efetivo(Grade, true, false, 8, true), Grade); // explícito: o motor recusa com erro, não troca
        assert_eq!(caminho_efetivo(Grade, true, true, 4, true), Grade);
        assert_eq!(caminho_efetivo(Grade, true, true, 8, false), Grade);
        assert_eq!(caminho_efetivo(Ref, false, true, 8, true), Ref);
        assert_eq!(caminho_efetivo(Ref, true, false, 4, false), Ref);
    }

    #[test]
    fn forma_suportada_groot_fica_e_as_outras_caem() {
        assert!(forma_suportada(L)); // Groot 2048 x 512
        // DimsMoe { n_embd 256, n_expert 8, n_usados 8, n_ff_exp 128, n_ff_shexp 128 } passa em valida(), mas o down 256x128 não é ea (colunas % 256)
        let pequeno = crate::moe_gpu::DimsMoe { n_embd: 256, n_expert: 8, n_usados: 8, n_ff_exp: 128, n_ff_shexp: 128 };
        assert!(pequeno.valida().is_ok());
        assert!(!forma_suportada(pequeno.layout()));
        assert!(plano_gemv(8, 256, 128, 16, true).is_err()); // a mesma recusa que o explícito encontra
        assert!(!forma_suportada(LayoutExpert { hidden: 2048, inter: 96 })); // inter = 96: não potência de dois e 96 % 256 != 0
        assert!(!forma_suportada(LayoutExpert { hidden: 3072, inter: 512 })); // hidden não potência de dois
        assert!(!forma_suportada(LayoutExpert { hidden: 0, inter: 512 }));
        // decisão ponta a ponta: implícito cai no ref, explícito segue grade (e erra no plano)
        assert_eq!(caminho_efetivo(ChaveGrade::Grade, false, true, 8, forma_suportada(pequeno.layout())), ChaveGrade::Ref);
        assert_eq!(caminho_efetivo(ChaveGrade::Grade, true, true, 8, forma_suportada(pequeno.layout())), ChaveGrade::Grade);
        assert_eq!(caminho_efetivo(ChaveGrade::Grade, false, true, 8, forma_suportada(L)), ChaveGrade::Grade);
    }

    #[test]
    fn estado_da_chave_publicado_de_uma_vez_nenhum_leitor_ve_grade_explicito_na_init_implicita() {
        use std::sync::Barrier;
        // ambiente ausente, experts v1 e n_usados != 8: todo leitor, durante e depois da init concorrente, tem de cair no ref
        for (v2a, n_usados) in [(false, 8usize), (true, 4), (false, 4)] {
            let cell = Arc::new(AtomicU8::new(E_NAO_DEF));
            let barreira = Arc::new(Barrier::new(8));
            let hs: Vec<_> = (0..8)
                .map(|_| {
                    let (cell, barreira) = (cell.clone(), barreira.clone());
                    std::thread::spawn(move || {
                        barreira.wait();
                        let mut vistos = Vec::new();
                        for _ in 0..50 {
                            vistos.push(cell.load(Ordering::SeqCst));
                            let (c, expl) = resolve(&cell, || estado_do_texto(None)).unwrap();
                            assert_eq!(caminho_efetivo(c, expl, v2a, n_usados, true), ChaveGrade::Ref, "leitor viu grade explícito");
                        }
                        vistos
                    })
                })
                .collect();
            for h in hs {
                // a célula só passa por 0 (não definida) e 2 (grade implícito): nunca 1 nem 3 na init implícita
                assert!(h.join().unwrap().iter().all(|&v| v == E_NAO_DEF || v == E_GRADE_IMPL));
            }
            assert_eq!(cell.load(Ordering::SeqCst), E_GRADE_IMPL);
        }
    }

    #[test]
    fn estado_do_texto_e_o_setter_explicito() {
        assert_eq!(estado_do_texto(None).unwrap(), E_GRADE_IMPL);
        assert_eq!(estado_do_texto(Some("grade")).unwrap(), E_GRADE_EXPL);
        assert_eq!(estado_do_texto(Some("ref")).unwrap(), E_REF);
        assert!(estado_do_texto(Some("v2a")).is_err());
        // o setter do harness escolhe explícito cada via (célula local; o global é do processo)
        let c = AtomicU8::new(E_REF);
        assert_eq!(resolve(&c, || unreachable!()).unwrap(), (ChaveGrade::Ref, true));
        let c = AtomicU8::new(E_GRADE_EXPL);
        assert_eq!(resolve(&c, || unreachable!()).unwrap(), (ChaveGrade::Grade, true));
        // init com ambiente inválido é erro e não publica nada
        let c = AtomicU8::new(E_NAO_DEF);
        assert!(resolve(&c, || estado_do_texto(Some("x"))).is_err());
        assert_eq!(c.load(Ordering::SeqCst), E_NAO_DEF);
    }

    #[test]
    fn plano_das_fases_do_groot() {
        let gu = plano_gemv(16, 512, 2048, 0, false).unwrap();
        assert_eq!((gu.nb, gu.blocos, gu.y_len(), gu.x_len()), (64, 1024, 8192, 2048));
        assert_eq!(gu.generics(), ["8", "2048", "8", "256", "64", "0", "0"]);
        let dn = plano_gemv(8, 2048, 512, 16, true).unwrap();
        assert_eq!((dn.nb, dn.blocos, dn.y_len(), dn.x_len()), (256, 2048, 16384, 4096));
        assert_eq!(dn.generics(), ["8", "512", "8", "256", "256", "16", "2"]);
    }

    #[test]
    fn plano_recusa_forma_fora_do_ea_sem_cair_em_silencio() {
        assert!(plano_gemv(16, 512, 96, 0, false).is_err()); // 3 blocos Q8_0: U = 8 não divide
        assert!(plano_gemv(16, 513, 2048, 0, false).is_err()); // BM = 8 não divide
        assert!(plano_gemv(0, 512, 2048, 0, false).is_err());
        assert!(plano_gemv(16, 0, 2048, 0, false).is_err());
        assert!(plano_gemv(16, 512, 0, 0, false).is_err());
        assert!(plano_gemv(16, 1 << 20, 4096, 0, false).is_err()); // matriz passa de 2 GiB
    }

    #[test]
    fn tabela_tem_24_entradas_na_ordem_gate_up_down_e_com_os_deslocamentos_do_layout() {
        let fatias: Vec<u64> = (0..8).map(|i| 0x1000_0000 + i * 0x40_0000).collect();
        let t = tabela_enderecos(&fatias, L).unwrap();
        assert_eq!(t.len(), 24);
        let gu_bytes = 1_114_112i64;
        for e in 0..8 {
            assert_eq!(t[e], fatias[e] as i64);
            assert_eq!(t[8 + e], fatias[e] as i64 + gu_bytes);
            assert_eq!(t[16 + e], fatias[e] as i64 + 2 * gu_bytes);
        }
        // a ordem do top-k vira a ordem das entradas (o peso e a posição de acumulação seguem a mesma posição)
        let mut troca = fatias.clone();
        troca.swap(0, 7);
        assert_eq!(tabela_enderecos(&troca, L).unwrap()[0], fatias[7] as i64);
    }

    #[test]
    fn tabela_recusa_endereco_ruim_e_contagem_errada() {
        let bom: Vec<u64> = (0..8).map(|i| 0x1000_0000 + i * 0x40_0000).collect();
        assert!(tabela_enderecos(&bom[..7], L).is_err());
        let mut v = bom.clone();
        v.push(0x2000_0000);
        assert!(tabela_enderecos(&v, L).is_err());
        for ruim in [0u64, 0x1000_0001, u64::MAX - 1, (i64::MAX as u64) - 1_000_000] {
            let mut t = bom.clone();
            t[3] = ruim;
            assert!(tabela_enderecos(&t, L).is_err(), "{ruim:#x}");
        }
    }

    #[test]
    fn contadores_so_crescem_e_separam_os_caminhos() {
        let (r0, g0) = contadores();
        conta_ref();
        conta_ref();
        conta_grade();
        let (r1, g1) = contadores();
        assert!(r1 >= r0 + 2 && g1 >= g0 + 1);
    }

    #[test]
    fn oito_experts_e_o_unico_valor_suportado() {
        assert_eq!(N_EXPERTS_GRADE, 8);
        assert_eq!((BM, U), (8, 8));
    }
}
