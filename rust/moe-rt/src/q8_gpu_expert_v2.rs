//! G11: candidatos `gemv_q8_expert_v2*` (produto matriz-vetor Q8_0 x F32 de UMA matriz de um expert roteado), SELECIONÁVEIS em tempo de execução,
//! ao lado de `q8_gpu::gemv_q8_expert` (que NÃO é tocado). O motor usa o `ea` por [`crate::gemv_despacho::gemv_q8_expert_sel`] só com `LASTRO_GEMV_EXPERT=v2a` (padrão `v2a` desde 16/11/2026; `v1` por `LASTRO_GEMV_EXPERT=v1`). Mesma assinatura lógica de
//! `gemv_q8_expert` mais o candidato; mesmos bytes de pesos "exatamente como no GGUF" (G1c: nada é reempacotado, o cache de experts não muda), mesmo
//! teto de VRAM, F32 em tudo. A G11 mediu os candidatos isolados; a G12 plugou o `ea` no motor atrás da chave.
//!
//! # O que roda hoje por expert (lido do código, `moe_gpu::experts`)
//! 5 lançamentos síncronos por expert: gate (512x2048), up (512x2048), `moe_silu_mul`, down (2048x512), `moe_acc`; 8 experts por token e por camada,
//! 40 camadas: 1600 lançamentos por token (960 de gemv: 640 gate/up e 320 down). `experts.kernel` do perfil é a soma dos kernels sob `Comp::Experts`.
//!
//! # Estrutura
//! Reusa o kernel `q8v2_kernels::gemv_q8_v2<BM, K, U, UK>` da G8 (tile `[BM, U, 32]`, F32, `U` acumuladores parciais por pista) sem alterá-lo; o que
//! muda é a tabela `(BM, U)` por MATRIZ do expert (gate/up têm K = 2048 e 512 linhas; down tem K = 512 e 2048 linhas), que a G8 mostrou serem
//! formas com ótimos diferentes (v2a: gate/up 5,7x, down 1,02x; v2b e v2c perdem mais de 5% no down).
//! Candidatos (pedidos; o efetivo é o maior que divide as linhas e `K/32`): `Ea` = (8, 8) em todas (o v2a da G8, para comparação), `Eb` = gate/up
//! (2, 32), down (4, 16): mais blocos de grade e mais bytes em voo por bloco; `Ec` = gate/up (4, 16), down (8, 16).
//!
//! # Contrato numérico (declarado ANTES de qualquer dado)
//! Igual ao de `q8_gpu_v2`: F32; a profundidade de soma de qualquer termo é `K/(32 U) + 5 + log2 U (+2)` e `U | K/32`, logo é menor ou igual à do
//! kernel atual (`K/32 + 5 + 2`) e os limites D de `tests/q8_gpu_kernel.rs` valem SEM ampliação. Para `U = 32` (K = 2048): 2 + 5 + 5 + 2 = 14 contra 71
//! do atual; para `U = 16` (K = 512): 1 + 5 + 4 + 2 = 12 contra 23. É uma tolerância EXPERIMENTAL testada (premissa: a árvore de `reduce_sum` do
//! compilador não passa de `log2` do tamanho do eixo), não uma garantia; o resultado NÃO é bit a bit igual ao atual (a medida reporta quantas linhas diferem).
//!
//! # Lançar os 8 experts de um token numa só grade (descrito, NÃO implementado)
//! Exigiria um kernel que recebesse uma tabela de 8 ponteiros (os 8 slots do cache de experts estão em endereços distintos, escolhidos pelo
//! roteador a cada token) e um `y` de 8 vetores: muda a CHAMADA (`experts()` passaria a montar a tabela e a esperar o roteamento inteiro antes do
//! gate) e o contrato de entrada/saída, e o `silu_mul`/`down` de cada expert dependem do gate/up do mesmo expert. Pela regra da G11 isso é decisão do Breno.
#![allow(unsafe_code)]
use crate::perfil_g6::{Op as OpPerfil, SyncOp};
use crate::q8_gpu::{ErroQ8Gpu, LayoutExpert, Mat};
use crate::q8_gpu_v2::{self, q8v2_kernels};
use cuda_core::Stream;
use cutile::prelude::*;
use cutile::tensor::PartitionMut;
use cutile::tile_kernel::DevicePointer;
use std::sync::Arc;

/// Os candidatos para os experts, selecionáveis em tempo de execução.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CandExp {
    Ea,
    Eb,
    Ec,
}

impl CandExp {
    pub const TODOS: [CandExp; 3] = [CandExp::Ea, CandExp::Eb, CandExp::Ec];
    pub fn nome(self) -> &'static str {
        match self {
            CandExp::Ea => "ea",
            CandExp::Eb => "eb",
            CandExp::Ec => "ec",
        }
    }
    /// `(BM, U)` pedidos para a matriz `m` (antes do ajuste à forma).
    pub fn pedido(self, m: Mat) -> (usize, usize) {
        let gate_up = !matches!(m, Mat::Down);
        match (self, gate_up) {
            (CandExp::Ea, _) => (8, 8),
            (CandExp::Eb, true) => (2, 32),
            (CandExp::Eb, false) => (4, 16),
            (CandExp::Ec, true) => (4, 16),
            (CandExp::Ec, false) => (8, 16),
        }
    }
}

/// `(BM, U)` efetivos: o maior `BM <= pedido` em {8, 4, 2, 1} que divide as linhas e o maior `U <= pedido` em {32, 16, 8, 4, 2, 1} que divide `colunas / 32`.
pub fn parametros(c: CandExp, m: Mat, linhas: usize, colunas: usize) -> (usize, usize) {
    let (bm0, u0) = c.pedido(m);
    let bm = [8, 4, 2, 1].into_iter().find(|&b| b <= bm0 && linhas % b == 0).unwrap_or(1);
    let nb = colunas / 32;
    let u = [32, 16, 8, 4, 2, 1].into_iter().find(|&u| u <= u0 && nb % u == 0).unwrap_or(1);
    (bm, u)
}

/// `y = W·x` da matriz `m` do expert `e` de uma fatia contígua que começa em `fatia_addr`, com o candidato `c`; lança e ESPERA a stream.
///
/// # Safety
/// Mesmo contrato de `q8_gpu::gemv_q8_expert`: `fatia_addr` aponta para pelo menos `(e + 1) * layout.bytes_expert()` bytes legíveis do device,
/// vivos durante a chamada, alinhados em 2 bytes. O kernel não confere limites.
pub unsafe fn gemv_q8_expert_v2(s: &Arc<Stream>, c: CandExp, fatia_addr: u64, layout: LayoutExpert, e: usize, m: Mat, x: &Tensor<f32>, y: &mut Tensor<f32>) -> Result<(), ErroQ8Gpu> {
    let (off, linhas, colunas) = layout.matriz(e, m)?;
    let w_addr = fatia_addr + off as u64;
    // a validação de forma é a do v2 (o candidato do v2 só entra aqui como argumento da conferência; o `(BM, U)` usado é o da tabela dos experts)
    q8_gpu_v2::confere(q8_gpu_v2::Candidato::V2a, w_addr, linhas, colunas, x, y)?;
    let (bm, u) = parametros(c, m, linhas, colunas);
    // SAFETY: contrato acima; `x` e `y` têm as formas conferidas; a grade `linhas / bm` cobre `y`.
    let w = unsafe { DevicePointer::<i8>::from_cu_deviceptr(w_addr as cuda_core::sys::CUdeviceptr) };
    unsafe {
        q8v2_kernels::gemv_q8_v2(y.partition([bm]), w, x).generics(q8_gpu_v2::generics(bm, u, colunas)).sync_op(s, OpPerfil::Kernel).map_err(|e| ErroQ8Gpu::Cuda(format!("{e:?}")))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const L: LayoutExpert = LayoutExpert { hidden: 2048, inter: 512 };

    #[test]
    fn parametros_dividem_linhas_e_blocos_nas_tres_matrizes() {
        for m in [Mat::Gate, Mat::Up, Mat::Down] {
            let (_, l, c) = L.matriz(0, m).unwrap();
            for cand in CandExp::TODOS {
                let (bm, u) = parametros(cand, m, l, c);
                assert_eq!(l % bm, 0);
                assert_eq!((c / 32) % u, 0);
                assert!(bm <= cand.pedido(m).0 && u <= cand.pedido(m).1);
                assert!(q8_gpu_v2::profundidade(c, u) <= c / 32 + 5 + 2, "{cand:?} {m:?}");
            }
        }
    }

    #[test]
    fn tabela_efetiva_do_groot() {
        assert_eq!(parametros(CandExp::Ea, Mat::Gate, 512, 2048), (8, 8));
        assert_eq!(parametros(CandExp::Eb, Mat::Up, 512, 2048), (2, 32));
        assert_eq!(parametros(CandExp::Eb, Mat::Down, 2048, 512), (4, 16));
        assert_eq!(parametros(CandExp::Ec, Mat::Gate, 512, 2048), (4, 16));
        assert_eq!(parametros(CandExp::Ec, Mat::Down, 2048, 512), (8, 16));
    }

    #[test]
    fn u_pedido_que_nao_divide_cai_para_o_maior_divisor() {
        // K = 96 -> 3 blocos: U pedido 32 cai para 1; K = 192 -> 6 blocos: U = 2
        assert_eq!(parametros(CandExp::Eb, Mat::Gate, 512, 96).1, 1);
        assert_eq!(parametros(CandExp::Eb, Mat::Gate, 512, 192).1, 2);
    }
}
