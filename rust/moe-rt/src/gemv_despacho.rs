//! G9: despacho ÚNICO de `gemv_q8` (kernel atual, `v1`) e `gemv_q8` v2a (BM = 8, U = 8, `q8_gpu_v2`) por uma CHAVE de execução.
//!
//! A chave é `LASTRO_GEMV` = `v2a` (padrão desde a decisão do Breno de 16/11/2026, 01:52; `v1` é o kernel anterior e fica disponível pela chave) ou `v1`; um valor diferente destes é ERRO (nunca vira `v1` em silêncio). Os pontos de chamada do
//! motor (`camada_gpu`: gdn qkv/gate/out e atn q/k/v/o; `moe_gpu`: experts compartilhados gate/up/down; `modelo_gpu`: `lm_head`) chamam só
//! [`gemv_q8_sel`]; o kernel `q8_gpu::gemv_q8` NÃO foi tocado. A rota dos experts roteados passa, desde a G12, por [`gemv_q8_expert_sel`] (chave própria `LASTRO_GEMV_EXPERT`, padrão `v2a` = o `ea` da G11 desde a decisão do Breno de 16/11/2026, 16:40; `v1` = `gemv_q8_expert`, disponível pela chave); o dense e os experts têm chaves independentes.
//!
//! # Regra de queda para o atual (explícita e testada por [`usa_v2a`])
//! Com a chave `v2a` o v2a só é usado quando `linhas % 8 == 0` (BM = 8 divide as linhas), `colunas % 32 == 0` e `(colunas / 32) % 8 == 0` (U = 8
//! divide os blocos Q8_0 por linha, isto é, `colunas % 256 == 0`) e `linhas > 0`. Em qualquer outro caso o despacho usa o kernel atual: nunca os
//! parâmetros reduzidos que `q8_gpu_v2::parametros` escolheria, para que `v2a` signifique sempre `(BM, U) = (8, 8)`. Todas as formas do Groot
//! (K em {512, 2048, 4096}, todos múltiplos de 256) cumprem a regra; a queda só vale para formas fora do modelo.
//!
//! # Contrato numérico
//! A ordem das somas muda (ver `q8_gpu_v2`): com `v2a` o resultado NÃO é bit a bit igual ao de `v1`. Os limites D de `tests/q8_gpu_kernel.rs` valem sem
//! ampliação; o critério de ponta a ponta está em `qual-runs/G9-INTEGRA-V2A-20261115/CRITERIO.md`.
use crate::encadeia::{Lanc, Lanca};
use crate::perfil_g6::Op as OpPerfil;
use crate::q8_gpu::{gemv_q8_l, gemv_q8_expert, ErroQ8Gpu, LayoutExpert, Mat};
use crate::q8_gpu_expert_v2::{gemv_q8_expert_v2, CandExp};
use crate::q8_gpu_v2::{confere, generics, q8v2_kernels, Candidato};
use cuda_core::Stream;
use cutile::prelude::*;
use cutile::tensor::PartitionMut;
use cutile::tile_kernel::DevicePointer;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;

/// A chave de execução do `gemv_q8`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Chave {
    V1,
    V2a,
}

impl Chave {
    pub fn nome(self) -> &'static str {
        match self {
            Chave::V1 => "v1",
            Chave::V2a => "v2a",
        }
    }
}

/// Lê o texto da chave: `v1` ou `v2a` (exatamente, minúsculas). Qualquer outro texto é erro.
pub fn le_chave(texto: &str) -> Result<Chave, ErroQ8Gpu> {
    match texto {
        "v1" => Ok(Chave::V1),
        "v2a" => Ok(Chave::V2a),
        outro => Err(ErroQ8Gpu::Forma(format!("LASTRO_GEMV inválida '{outro}' (use v1 ou v2a)"))),
    }
}

/// Chave a partir do valor (opcional) da variável: ausente = `v2a` (o padrão); presente = [`le_chave`].
pub fn chave_do_texto(t: Option<&str>) -> Result<Chave, ErroQ8Gpu> {
    match t {
        None => Ok(Chave::V2a),
        Some(t) => le_chave(t),
    }
}

// 0 = ainda não definida (lê o ambiente na primeira chamada), 1 = v1, 2 = v2a
static CHAVE: AtomicU8 = AtomicU8::new(0);

/// Fixa a chave no processo (usado pelo harness da G9 para alternar `v1` e `v2a` na mesma execução; o motor só lê o ambiente).
pub fn define_chave(c: Chave) {
    CHAVE.store(if c == Chave::V1 { 1 } else { 2 }, Ordering::SeqCst);
}

/// A chave vigente: a fixada por [`define_chave`] ou, na primeira chamada sem fixação, `LASTRO_GEMV` (ausente = `v2a`). Variável inválida = erro.
pub fn chave() -> Result<Chave, ErroQ8Gpu> {
    match CHAVE.load(Ordering::SeqCst) {
        1 => Ok(Chave::V1),
        2 => Ok(Chave::V2a),
        _ => {
            let c = match std::env::var("LASTRO_GEMV") {
                Ok(t) => chave_do_texto(Some(&t))?,
                Err(std::env::VarError::NotPresent) => chave_do_texto(None)?,
                Err(e) => return Err(ErroQ8Gpu::Forma(format!("LASTRO_GEMV ilegível: {e}"))),
            };
            define_chave(c);
            Ok(c)
        }
    }
}

/// Regra de queda: o v2a (BM = 8, U = 8) só vale quando as duas divisões são exatas; senão o despacho cai para o kernel atual.
pub fn usa_v2a(linhas: usize, colunas: usize) -> bool {
    linhas > 0 && linhas % 8 == 0 && colunas > 0 && colunas % 32 == 0 && (colunas / 32) % 8 == 0
}

/// `y = W·x` pelo kernel escolhido pela chave (e pela regra de queda); lança e ESPERA a stream, como `gemv_q8` (com a atribuição do perfil G6).
///
/// # Safety
/// Mesmo contrato de `q8_gpu::gemv_q8`: `w_addr` aponta para `linhas * bytes_linha(colunas)` bytes legíveis do device, vivos durante a chamada,
/// alinhados em 2 bytes. O kernel não confere limites.
pub unsafe fn gemv_q8_sel(s: &Arc<Stream>, w_addr: u64, linhas: usize, colunas: usize, x: &Tensor<f32>, y: &mut Tensor<f32>) -> Result<(), ErroQ8Gpu> {
    // SAFETY: o contrato é o mesmo; `Sync` espera a stream (o comportamento de sempre).
    unsafe { gemv_q8_sel_l(s, Lanc::Sync, w_addr, linhas, colunas, x, y) }
}

/// [`gemv_q8_sel`] com o modo de lançamento (G16 etapa 4): `Sync` espera a stream; `Async` só enfileira.
///
/// # Safety
/// O de [`gemv_q8_sel`]; em `Async` também o contrato de `encadeia::lanca` (tensores vivos até a espera da stream).
pub unsafe fn gemv_q8_sel_l(s: &Arc<Stream>, lanc: Lanc, w_addr: u64, linhas: usize, colunas: usize, x: &Tensor<f32>, y: &mut Tensor<f32>) -> Result<(), ErroQ8Gpu> {
    if chave()? == Chave::V2a && usa_v2a(linhas, colunas) {
        let (bm, u) = confere(Candidato::V2a, w_addr, linhas, colunas, x, y)?;
        debug_assert_eq!((bm, u), (8, 8));
        // SAFETY: contrato acima; `x` e `y` têm as formas conferidas; a grade `linhas / 8` cobre `y`.
        let w = unsafe { DevicePointer::<i8>::from_cu_deviceptr(w_addr as cuda_core::sys::CUdeviceptr) };
        unsafe {
            q8v2_kernels::gemv_q8_v2(y.partition([bm]), w, x)
                .generics(generics(bm, u, colunas))
                .lanca(s, lanc, OpPerfil::Kernel)
                .map_err(|e| ErroQ8Gpu::Cuda(format!("{e:?}")))?;
        }
        return Ok(());
    }
    // SAFETY: o contrato é o mesmo.
    unsafe { gemv_q8_l(s, lanc, w_addr, linhas, colunas, x, y) }
}

// ---------------------------------------------------------------------------------------------------------------------
// G12: chave PRÓPRIA dos experts roteados (`LASTRO_GEMV_EXPERT`), independente da `LASTRO_GEMV` do gemv denso.
//
// `v2a` (PADRÃO desde a decisão do Breno de 16/11/2026, 16:40, depois do SUCESSO da G12; na G12 o padrão era `v1`; `v1` = o `q8_gpu::gemv_q8_expert` anterior, segue disponível por `LASTRO_GEMV_EXPERT=v1`) usa `q8_gpu_expert_v2::gemv_q8_expert_v2` com o candidato `ea` (BM = 8, U = 8, o
// SUCESSO da G11). Valor inválido é ERRO. A regra de queda para o atual é [`usa_ea`] (testada). Mesmo contrato numérico do v2a denso: a ordem das somas muda,
// o resultado NÃO é bit a bit igual ao de `v1`; limites D sem ampliação; o critério de ponta a ponta é o da G12.

/// A chave de execução dos experts roteados.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChaveExpert {
    V1,
    V2a,
}

impl ChaveExpert {
    pub fn nome(self) -> &'static str {
        match self {
            ChaveExpert::V1 => "v1",
            ChaveExpert::V2a => "v2a",
        }
    }
}

/// Lê o texto da chave: `v1` ou `v2a` (exatamente, minúsculas). Qualquer outro texto é erro.
pub fn le_chave_expert(texto: &str) -> Result<ChaveExpert, ErroQ8Gpu> {
    match texto {
        "v1" => Ok(ChaveExpert::V1),
        "v2a" => Ok(ChaveExpert::V2a),
        outro => Err(ErroQ8Gpu::Forma(format!("LASTRO_GEMV_EXPERT inválida '{outro}' (use v1 ou v2a)"))),
    }
}

/// Chave a partir do valor (opcional) da variável: ausente = `v2a` (o padrão); presente = [`le_chave_expert`].
pub fn chave_expert_do_texto(t: Option<&str>) -> Result<ChaveExpert, ErroQ8Gpu> {
    match t {
        None => Ok(ChaveExpert::V2a),
        Some(t) => le_chave_expert(t),
    }
}

// 0 = ainda não definida (lê o ambiente na primeira chamada), 1 = v1, 2 = v2a
static CHAVE_EXPERT: AtomicU8 = AtomicU8::new(0);

/// Fixa a chave dos experts no processo (usado pelo harness da G12; o motor só lê o ambiente).
pub fn define_chave_expert(c: ChaveExpert) {
    CHAVE_EXPERT.store(if c == ChaveExpert::V1 { 1 } else { 2 }, Ordering::SeqCst);
}

/// A chave vigente dos experts: a fixada por [`define_chave_expert`] ou, na primeira chamada sem fixação, `LASTRO_GEMV_EXPERT` (ausente = `v2a`). Inválida = erro.
pub fn chave_expert() -> Result<ChaveExpert, ErroQ8Gpu> {
    match CHAVE_EXPERT.load(Ordering::SeqCst) {
        1 => Ok(ChaveExpert::V1),
        2 => Ok(ChaveExpert::V2a),
        _ => {
            let c = match std::env::var("LASTRO_GEMV_EXPERT") {
                Ok(t) => chave_expert_do_texto(Some(&t))?,
                Err(std::env::VarError::NotPresent) => chave_expert_do_texto(None)?,
                Err(e) => return Err(ErroQ8Gpu::Forma(format!("LASTRO_GEMV_EXPERT ilegível: {e}"))),
            };
            define_chave_expert(c);
            Ok(c)
        }
    }
}

/// Regra de queda dos experts: o `ea` (BM = 8, U = 8) só vale quando as duas divisões são exatas (a mesma regra de [`usa_v2a`]); senão o despacho cai para o
/// `gemv_q8_expert` atual, nunca para os parâmetros reduzidos de `q8_gpu_expert_v2::parametros`.
pub fn usa_ea(linhas: usize, colunas: usize) -> bool {
    usa_v2a(linhas, colunas)
}

/// `y = W·x` da matriz `m` do expert `e` da fatia em `fatia_addr`, pelo kernel escolhido pela chave `LASTRO_GEMV_EXPERT` e pela regra de queda; lança e ESPERA
/// a stream (com a atribuição do perfil da G6). É o ÚNICO ponto de despacho dos experts roteados.
///
/// # Safety
/// Mesmo contrato de `q8_gpu::gemv_q8_expert`: `fatia_addr` aponta para pelo menos `(e + 1) * layout.bytes_expert()` bytes legíveis do device, vivos durante
/// a chamada, alinhados em 2 bytes.
pub unsafe fn gemv_q8_expert_sel(s: &Arc<Stream>, fatia_addr: u64, layout: LayoutExpert, e: usize, m: Mat, x: &Tensor<f32>, y: &mut Tensor<f32>) -> Result<(), ErroQ8Gpu> {
    if chave_expert()? == ChaveExpert::V2a {
        let (_, linhas, colunas) = layout.matriz(e, m)?;
        if usa_ea(linhas, colunas) {
            // SAFETY: contrato acima.
            return unsafe { gemv_q8_expert_v2(s, CandExp::Ea, fatia_addr, layout, e, m, x, y) };
        }
    }
    // SAFETY: o contrato é o mesmo.
    unsafe { gemv_q8_expert(s, fatia_addr, layout, e, m, x, y) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chave_so_aceita_v1_e_v2a() {
        assert_eq!(le_chave("v1").unwrap(), Chave::V1);
        assert_eq!(le_chave("v2a").unwrap(), Chave::V2a);
        for ruim in ["", "V1", "v2", "v2b", "v2a ", "1", "v1,v2a"] {
            assert!(le_chave(ruim).is_err(), "{ruim:?}");
        }
    }

    #[test]
    fn variavel_ausente_e_v2a_o_padrao() {
        assert_eq!(chave_do_texto(None).unwrap(), Chave::V2a);
        assert_eq!(chave_do_texto(Some("v1")).unwrap(), Chave::V1);
        assert_eq!(chave_do_texto(Some("v2a")).unwrap(), Chave::V2a);
        assert!(chave_do_texto(Some("")).is_err());
    }

    #[test]
    fn queda_para_o_atual_por_regra_explicita() {
        // formas do Groot: todas usam o v2a
        for (l, k) in [(512, 2048), (2048, 512), (8192, 2048), (4096, 2048), (2048, 4096), (248_320, 2048), (512, 512)] {
            assert!(usa_v2a(l, k), "{l}x{k}");
        }
        // linhas que BM = 8 não divide, K que U = 8 não divide (K/32 não múltiplo de 8) ou K que não é múltiplo de 32, ou vazio
        for (l, k) in [(12, 2048), (7, 2048), (512, 96), (512, 128), (512, 160), (512, 192), (512, 2050), (512, 0), (0, 2048), (6, 64), (8, 32), (8, 224)] {
            assert!(!usa_v2a(l, k), "{l}x{k}");
        }
        assert!(usa_v2a(8, 256) && !usa_v2a(8, 255));
    }

    #[test]
    fn nomes_das_chaves() {
        assert_eq!((Chave::V1.nome(), Chave::V2a.nome()), ("v1", "v2a"));
    }

    #[test]
    fn chave_dos_experts_so_aceita_v1_e_v2a() {
        assert_eq!(le_chave_expert("v1").unwrap(), ChaveExpert::V1);
        assert_eq!(le_chave_expert("v2a").unwrap(), ChaveExpert::V2a);
        for ruim in ["", "V1", "v2", "v2b", "ea", "v2a ", "1", "v1,v2a"] {
            assert!(le_chave_expert(ruim).is_err(), "{ruim:?}");
        }
        assert_eq!(chave_expert_do_texto(Some("v2a")).unwrap(), ChaveExpert::V2a);
        assert!(chave_expert_do_texto(Some("")).is_err());
        assert_eq!((ChaveExpert::V1.nome(), ChaveExpert::V2a.nome()), ("v1", "v2a"));
    }

    #[test]
    fn variavel_dos_experts_ausente_e_v2a_o_padrao() {
        assert_eq!(chave_expert_do_texto(None).unwrap(), ChaveExpert::V2a);
        assert_eq!(chave_expert_do_texto(Some("v1")).unwrap(), ChaveExpert::V1);
        assert_eq!(chave_expert_do_texto(Some("v2a")).unwrap(), ChaveExpert::V2a);
        assert!(chave_expert_do_texto(Some("")).is_err());
        assert!(chave_expert_do_texto(Some("ea")).is_err());
    }

    #[test]
    fn queda_dos_experts_para_o_atual_por_regra_explicita() {
        let l = LayoutExpert { hidden: 2048, inter: 512 };
        for m in [Mat::Gate, Mat::Up, Mat::Down] {
            let (_, li, co) = l.matriz(0, m).unwrap();
            assert!(usa_ea(li, co), "{m:?} {li}x{co}");
        }
        for (li, co) in [(12, 2048), (512, 96), (512, 160), (512, 2050), (0, 2048), (8, 224)] {
            assert!(!usa_ea(li, co), "{li}x{co}");
        }
        // com a regra cumprida, o candidato `ea` pedido vira exatamente (8, 8)
        assert_eq!(crate::q8_gpu_expert_v2::parametros(CandExp::Ea, Mat::Gate, 512, 2048), (8, 8));
        assert_eq!(crate::q8_gpu_expert_v2::parametros(CandExp::Ea, Mat::Down, 2048, 512), (8, 8));
    }
}
