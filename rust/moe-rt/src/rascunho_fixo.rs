//! Unidade A (lançamentos por token): menos alocação, subida, descida e espera por token, SEM mudar nenhuma conta numérica. Atrás da chave PRÓPRIA
//! `LASTRO_RASCUNHO` = `fixo` (PADRÃO desde a troca de 18/11/2026) ou `ref` (o comportamento anterior, intocado, disponível por variável); valor inválido é ERRO (nunca vira outra chave em silêncio).
//! Plano e critério: `qual-runs/A-LANCAMENTOS-20261117/`. A troca do padrão para `fixo` (decisão do Breno, 18/11/2026, após a janela AB-JUNTAS) está em `qual-runs/TROCA-AB-PADRAO-20261118/`.
//!
//! # O que a chave `fixo` muda (e o que não muda)
//! Só movimentação de dados e sincronização; os MESMOS kernels, com os mesmos argumentos, na mesma ordem (o `moe_acc_grade` continua somando os 8 experts
//! na ordem do top-k). Em `fixo`:
//! - descida direta ([`baixa_direta`]): `cuMemcpyDtoHAsync` do tensor para o `Vec` + uma espera, sem o tensor temporário de `api::zeros` e a cópia
//!   device-para-device que a descida de `ref` faz (a descida de `ref` aloca um tensor por leitura; a direta não aloca nada na GPU);
//! - subida no lugar ([`sobe_em`]): a entrada do passo (`x`, `x1`, `q/k/v`, tabela do RoPE, `lens`, `att_porta`) é copiada para o tensor que o rascunho já
//!   tem, em vez de alocar um tensor novo a cada subida;
//! - a tabela de 192 bytes do agrupamento dos experts vai para um buffer fixo do `MoeRascunho` sem espera própria ([`enfileira_em`]): a cópia é enfileirada
//!   na stream e a espera do primeiro kernel do agrupamento a cobre;
//! - `MoeGpu::passo` sobe `xn` UMA vez por camada (o roteador já deixou `x` no device: `bloco` não repete a subida), o acumulador dos experts do agrupamento
//!   não é zerado de novo (o kernel `moe_acc_grade` escreve todo o `out`), e as três descidas do `moe_soma` viram três cópias e uma espera.
//! O que continua igual: cada kernel espera a stream (`Lanc::Sync`), a ordem das contas, o cache de experts, o teto de 12 GiB.
#![allow(unsafe_code)]
use crate::perfil_g6::{Linha, Op as OpPerfil};
use cuda_core::{DType, Stream};
use cutile::prelude::*;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;

/// A chave de execução dos lançamentos por token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChaveRascunho {
    /// O comportamento anterior (tensor temporário em cada descida, tensor novo em cada subida); por `LASTRO_RASCUNHO=ref`.
    Ref,
    /// Descida direta, subida no lugar, tabela fixa e menos esperas; por `LASTRO_RASCUNHO=fixo` ou sem a variável (padrão).
    Fixo,
}

impl ChaveRascunho {
    pub fn nome(self) -> &'static str {
        match self {
            ChaveRascunho::Ref => "ref",
            ChaveRascunho::Fixo => "fixo",
        }
    }
}

/// Lê o texto da chave: `ref` ou `fixo` (exatamente, minúsculas). Qualquer outro texto é erro.
pub fn le_chave(texto: &str) -> Result<ChaveRascunho, String> {
    match texto {
        "ref" => Ok(ChaveRascunho::Ref),
        "fixo" => Ok(ChaveRascunho::Fixo),
        outro => Err(format!("LASTRO_RASCUNHO inválida '{outro}' (use ref ou fixo)")),
    }
}

/// Chave a partir do valor (opcional) da variável: ausente = `fixo` (o padrão); presente = [`le_chave`].
pub fn chave_do_texto(t: Option<&str>) -> Result<ChaveRascunho, String> {
    match t {
        None => Ok(ChaveRascunho::Fixo),
        Some(t) => le_chave(t),
    }
}

// Estado atômico: 0 = ainda não definido (lê o ambiente na primeira chamada), 1 = ref, 2 = fixo.
const E_NAO_DEF: u8 = 0;
const E_REF: u8 = 1;
const E_FIXO: u8 = 2;
static ESTADO: AtomicU8 = AtomicU8::new(E_NAO_DEF);

fn codigo(c: ChaveRascunho) -> u8 {
    match c {
        ChaveRascunho::Ref => E_REF,
        ChaveRascunho::Fixo => E_FIXO,
    }
}

fn decodifica(e: u8) -> Option<ChaveRascunho> {
    match e {
        E_REF => Some(ChaveRascunho::Ref),
        E_FIXO => Some(ChaveRascunho::Fixo),
        _ => None,
    }
}

/// Estado vigente da célula: se ainda não definido, publica `inicial()` em UM `compare_exchange` (quem perde a corrida usa o estado de quem ganhou).
fn resolve(cell: &AtomicU8, inicial: impl FnOnce() -> Result<ChaveRascunho, String>) -> Result<ChaveRascunho, String> {
    if let Some(c) = decodifica(cell.load(Ordering::SeqCst)) {
        return Ok(c);
    }
    let novo = codigo(inicial()?);
    let vigente = match cell.compare_exchange(E_NAO_DEF, novo, Ordering::SeqCst, Ordering::SeqCst) {
        Ok(_) => novo,
        Err(outro) => outro,
    };
    decodifica(vigente).ok_or_else(|| "LASTRO_RASCUNHO: estado interno inválido".to_string())
}

/// Fixa a chave no processo (usado pelo harness da unidade A para alternar `ref` e `fixo` na mesma execução; o motor só lê o ambiente).
pub fn define_chave(c: ChaveRascunho) {
    ESTADO.store(codigo(c), Ordering::SeqCst);
}

fn inicial_do_ambiente() -> Result<ChaveRascunho, String> {
    match std::env::var("LASTRO_RASCUNHO") {
        Ok(t) => chave_do_texto(Some(&t)),
        Err(std::env::VarError::NotPresent) => chave_do_texto(None),
        Err(e) => Err(format!("LASTRO_RASCUNHO ilegível: {e}")),
    }
}

/// A chave vigente: a fixada por [`define_chave`] ou, na primeira chamada sem fixação, `LASTRO_RASCUNHO` (ausente = `fixo`). Inválida = erro.
pub fn chave() -> Result<ChaveRascunho, String> {
    resolve(&ESTADO, inicial_do_ambiente)
}

/// A chave vigente é `fixo`?
pub fn fixo() -> Result<bool, String> {
    chave().map(|c| c == ChaveRascunho::Fixo)
}

// Contadores de chamadas de `MoeGpu::passo` por caminho (evidência de que cada caminho rodou: o resultado de `fixo` é esperado bit a bit igual ao de `ref`,
// então o hash dos logits não prova nada).
static CHAMADAS_REF: AtomicU64 = AtomicU64::new(0);
static CHAMADAS_FIXO: AtomicU64 = AtomicU64::new(0);

pub fn conta(c: ChaveRascunho) {
    match c {
        ChaveRascunho::Ref => CHAMADAS_REF.fetch_add(1, Ordering::SeqCst),
        ChaveRascunho::Fixo => CHAMADAS_FIXO.fetch_add(1, Ordering::SeqCst),
    };
}

/// `(chamadas de passo em ref, chamadas de passo em fixo)` desde o início do processo (uma por camada MoE e por token).
pub fn contadores() -> (u64, u64) {
    (CHAMADAS_REF.load(Ordering::SeqCst), CHAMADAS_FIXO.load(Ordering::SeqCst))
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Cópias diretas

/// Elementos de um tensor (produto das dimensões).
pub fn n_elementos<T: DType>(t: &Tensor<T>) -> usize {
    t.shape().iter().map(|&v| v as usize).product()
}

fn dev<T: DType>(t: &Tensor<T>) -> u64 {
    t.device_pointer().cu_deviceptr() as u64
}

/// `n` elementos do início de `t` para o host, sem tensor temporário: uma cópia `cuMemcpyDtoHAsync` para o `Vec` e UMA espera. `n == 0` devolve vazio sem tocar
/// a GPU. Registra uma operação `baixa` no perfil (no componente corrente).
pub fn baixa_direta<T: DType + Copy + Default>(s: &Arc<Stream>, t: &Tensor<T>, n: usize) -> Result<Vec<T>, String> {
    let total = n_elementos(t);
    if n > total {
        return Err(format!("leitura de {n} elementos de um tensor de {total}"));
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    let _m = crate::perfil_g6::mede(OpPerfil::Baixa);
    let mut v = vec![T::default(); n];
    // SAFETY: `v` tem `n` elementos graváveis; `t` tem `total >= n` elementos válidos na stream `s`; a espera abaixo termina a cópia antes de `v` ser devolvido.
    let r = unsafe {
        cuda_core::memcpy_dtoh_async::<T>(v.as_mut_ptr(), t.device_pointer().cu_deviceptr(), n, s).and_then(|_| s.synchronize())
    };
    match r {
        Ok(()) => Ok(v),
        Err(e) => {
            // a cópia pode ter ficado pendente: o buffer do host NUNCA é liberado (vaza, sem escrita depois do free)
            std::mem::forget(v);
            Err(format!("{e:?}"))
        }
    }
}

/// Várias leituras em UMA espera: cada `(tensor, n)` vira uma cópia enfileirada e a stream é esperada uma vez. Conta como UMA operação `baixa` no perfil.
pub fn baixa_varias<T: DType + Copy + Default>(s: &Arc<Stream>, itens: &[(&Tensor<T>, usize)]) -> Result<Vec<Vec<T>>, String> {
    for (t, n) in itens {
        if *n == 0 || *n > n_elementos(t) {
            return Err(format!("leitura de {n} elementos de um tensor de {}", n_elementos(t)));
        }
    }
    let _m = crate::perfil_g6::mede(OpPerfil::Baixa);
    let mut saidas: Vec<Vec<T>> = itens.iter().map(|(_, n)| vec![T::default(); *n]).collect();
    let mut r: Result<(), cuda_core::DriverError> = Ok(());
    for ((t, n), v) in itens.iter().zip(saidas.iter_mut()) {
        // SAFETY: como em `baixa_direta`; todas as cópias são esperadas pela `synchronize` abaixo antes de qualquer `Vec` ser devolvido.
        r = r.and_then(|_| unsafe { cuda_core::memcpy_dtoh_async::<T>(v.as_mut_ptr(), t.device_pointer().cu_deviceptr(), *n, s) });
    }
    // SAFETY: só espera a stream.
    let r = r.and_then(|_| unsafe { s.synchronize() });
    match r {
        Ok(()) => Ok(saidas),
        Err(e) => {
            saidas.into_iter().for_each(std::mem::forget);
            Err(format!("{e:?}"))
        }
    }
}

/// [`baixa_varias`] com tensores `f32` e `u32` na MESMA espera (R3: saídas, probabilidades e pesos, mais os ids e os dois `bad`). Conta como UMA operação `baixa`.
pub fn baixa_f32_u32(s: &Arc<Stream>, f: &[(&Tensor<f32>, usize)], u: &[(&Tensor<u32>, usize)]) -> Result<(Vec<Vec<f32>>, Vec<Vec<u32>>), String> {
    for (t, n) in f {
        if *n == 0 || *n > n_elementos(t) {
            return Err(format!("leitura de {n} elementos de um tensor de {}", n_elementos(t)));
        }
    }
    for (t, n) in u {
        if *n == 0 || *n > n_elementos(t) {
            return Err(format!("leitura de {n} elementos de um tensor de {}", n_elementos(t)));
        }
    }
    let _m = crate::perfil_g6::mede(OpPerfil::Baixa);
    let mut sf: Vec<Vec<f32>> = f.iter().map(|(_, n)| vec![0f32; *n]).collect();
    let mut su: Vec<Vec<u32>> = u.iter().map(|(_, n)| vec![0u32; *n]).collect();
    let mut r: Result<(), cuda_core::DriverError> = Ok(());
    for ((t, n), v) in f.iter().zip(sf.iter_mut()) {
        // SAFETY: como em `baixa_varias`; todas as cópias são esperadas pela `synchronize` abaixo antes de qualquer `Vec` ser devolvido.
        r = r.and_then(|_| unsafe { cuda_core::memcpy_dtoh_async::<f32>(v.as_mut_ptr(), t.device_pointer().cu_deviceptr(), *n, s) });
    }
    for ((t, n), v) in u.iter().zip(su.iter_mut()) {
        // SAFETY: idem.
        r = r.and_then(|_| unsafe { cuda_core::memcpy_dtoh_async::<u32>(v.as_mut_ptr(), t.device_pointer().cu_deviceptr(), *n, s) });
    }
    // SAFETY: só espera a stream.
    let r = r.and_then(|_| unsafe { s.synchronize() });
    match r {
        Ok(()) => Ok((sf, su)),
        Err(e) => {
            sf.into_iter().for_each(std::mem::forget);
            su.into_iter().for_each(std::mem::forget);
            Err(format!("{e:?}"))
        }
    }
}

/// Copia `v` para o início de `dst` (o tensor já existente do rascunho) e espera a stream. `v.len()` tem de ser o tamanho EXATO de `dst`. Registra uma `sobe`.
pub fn sobe_em<T: DType + Copy>(s: &Arc<Stream>, dst: &mut Tensor<T>, v: &[T]) -> Result<(), String> {
    confere_tamanho(n_elementos(dst), v.len())?;
    let _m = crate::perfil_g6::mede(OpPerfil::Sobe);
    // SAFETY: `dst` tem exatamente `v.len()` elementos (conferido); a espera abaixo termina a cópia antes de `v` ser solto pelo chamador.
    let r = unsafe { cuda_core::memcpy_htod_async::<T>(dst.device_pointer().cu_deviceptr(), v.as_ptr(), v.len(), s).and_then(|_| s.synchronize()) };
    r.map_err(|e| format!("{e:?}"))
}

/// Enfileira a cópia de `v` para `dst` SEM esperar a stream.
///
/// # Safety
/// `v` tem de continuar vivo e sem escrita até uma espera da MESMA stream que ocorra depois desta chamada (o chamador lança um kernel esperado em seguida);
/// `dst` tem de ter exatamente `v.len()` elementos (conferido aqui).
pub unsafe fn enfileira_em<T: DType + Copy>(s: &Arc<Stream>, dst: &mut Tensor<T>, v: &[T]) -> Result<(), String> {
    confere_tamanho(n_elementos(dst), v.len())?;
    // SAFETY: contrato acima.
    unsafe { cuda_core::memcpy_htod_async::<T>(dev(dst), v.as_ptr(), v.len(), s) }.map_err(|e| format!("{e:?}"))
}

fn confere_tamanho(destino: usize, origem: usize) -> Result<(), String> {
    if destino != origem {
        return Err(format!("subida no lugar de {origem} elementos num tensor de {destino}"));
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Contagem de operações (do perfil) e o modelo esperado

/// Operações de GPU de uma fase, por tipo: `[kernel, aloca, sobe, baixa, sync]`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Contagem {
    pub kernel: u64,
    pub aloca: u64,
    pub sobe: u64,
    pub baixa: u64,
    pub sync: u64,
}

impl Contagem {
    pub fn total(&self) -> u64 {
        self.kernel + self.aloca + self.sobe + self.baixa + self.sync
    }
}

/// Soma, nas linhas do perfil (`perfil_g6::tira`), as operações de GPU (não inclusivas) de TODOS os componentes e camadas.
pub fn contagem_de_linhas(linhas: &[Linha]) -> Contagem {
    let mut c = Contagem::default();
    for l in linhas.iter().filter(|l| !l.inclusivo) {
        match l.op {
            "kernel" => c.kernel += l.n,
            "aloca" => c.aloca += l.n,
            "sobe" => c.sobe += l.n,
            "baixa" => c.baixa += l.n,
            "sync" => c.sync += l.n,
            _ => {}
        }
    }
    c
}

/// Forma do modelo para o modelo de contagem: camadas, camadas de atenção (o resto é GDN).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FormaContagem {
    pub camadas: u64,
    pub atencao: u64,
}

/// Operações por TOKEN DE DECODE que o plano declara (as contagens da G14 no decode, 972/372/262/333/40, são as de `ref`; as de `fixo` são derivadas camada a
/// camada do código). Pura (sem GPU): o teste da biblioteca confere `ref` contra a G14 e `fixo` contra o plano.
///
/// `ref`, por camada: `outro` sobe 2 (x e x1) + aloca 1 + baixa 1 (xn2); roteador sobe 1, aloca 1, baixa 1; experts sobe 2 (x e tabela) + aloca 1 (acc_a);
/// moe_soma aloca 3 + baixa 3; GDN: aloca 1 + baixa 1 (sa); atenção: atn_proj aloca 4 + baixa 4 + sobe 1, atn_nucleo sobe 5, aloca 6, baixa 6, sync 1;
/// por token: embedding e lm_head somam 2 alocas, 2 subidas e 3 baixas (em `ref`).
///
/// `fixo`: nenhuma alocação; as subidas passam a ser no lugar (mesma contagem), `bloco` deixa de repetir a subida de `x` (-1 por camada), a tabela não tem
/// espera própria (-1 sobe por camada) e o `moe_soma` baixa uma vez (3 -> 1).
pub fn contagem_decode(forma: FormaContagem, fixo: bool) -> Contagem {
    let (c, a) = (forma.camadas, forma.atencao);
    let g = c - a;
    // kernels e esperas explícitas não mudam. Por token de decode: experts 4, shared 6, norma 2, roteador 1, moe_soma 1 por camada (14), GDN 5 + 5 (proj e núcleo),
    // atenção 4 + 7 (proj e núcleo) e 2 no lm_head (norma e gemv): 560 + 300 + 110 + 2 = 972 no Groot (G14)
    let kernel = 14 * c + 10 * g + 11 * a + 2;
    let sync = c; // um por camada: gdn_nucleo (GDN) ou atn_nucleo (atenção): 30 + 10 no Groot
    if !fixo {
        // por camada: outro (sobe 2, aloca 1, baixa 1) + roteador (1, 1, 1) + experts (sobe 2, aloca 1) + moe_soma (aloca 3, baixa 3) = aloca 6, sobe 5, baixa 5
        let (comum_aloca, comum_sobe, comum_baixa) = (6, 5, 5);
        let gdn = (1, 0, 1); // (aloca, sobe, baixa): `sa`
        let atn = (10, 6, 10); // atn_proj (baixas q, k, v, sa = 4; sobe 1) + atn_nucleo (6 baixas, 6 alocas, 5 subidas)
        // fixas por token: lm_head 2 alocas e 2 baixas (result_norm e logits), embedding e lm_head 1 sobe cada, embedding 1 baixa
        Contagem { kernel, aloca: c * comum_aloca + g * gdn.0 + a * atn.0 + 2, sobe: c * comum_sobe + g * gdn.1 + a * atn.1 + 2, baixa: c * comum_baixa + g * gdn.2 + a * atn.2 + 3, sync }
    } else {
        let comum_sobe = 3; // x e x1 no lugar e x do roteador no lugar; `bloco` e a tabela não contam subida
        let comum_baixa = 3; // xn2, logits, moe_soma (uma espera)
        let (gdn, atn) = ((0, 0, 1), (0, 6, 10));
        Contagem { kernel, aloca: 0, sobe: c * comum_sobe + g * gdn.1 + a * atn.1 + 2, baixa: c * comum_baixa + g * gdn.2 + a * atn.2 + 3, sync }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GROOT: FormaContagem = FormaContagem { camadas: 40, atencao: 10 };

    #[test]
    fn chave_ausente_e_fixo_o_padrao_ref_so_com_o_texto_exato_e_valor_invalido_e_erro() {
        assert_eq!(chave_do_texto(None).unwrap(), ChaveRascunho::Fixo);
        assert_eq!(chave_do_texto(Some("ref")).unwrap(), ChaveRascunho::Ref);
        assert_eq!(chave_do_texto(Some("fixo")).unwrap(), ChaveRascunho::Fixo);
        for ruim in ["", "Fixo", "FIXO", "grade", "fixo ", " ref", "1", "true", "reffixo", "off"] {
            assert!(chave_do_texto(Some(ruim)).is_err(), "{ruim:?}");
        }
        assert_eq!(ChaveRascunho::Ref.nome(), "ref");
        assert_eq!(ChaveRascunho::Fixo.nome(), "fixo");
    }

    #[test]
    fn resolve_publica_uma_vez_e_o_ambiente_so_vale_na_primeira_leitura() {
        let cell = AtomicU8::new(E_NAO_DEF);
        assert_eq!(resolve(&cell, || Ok(ChaveRascunho::Fixo)).unwrap(), ChaveRascunho::Fixo);
        // a segunda leitura não consulta o inicializador
        assert_eq!(resolve(&cell, || panic!("não devia ler o ambiente de novo")).unwrap(), ChaveRascunho::Fixo);
        let vazia = AtomicU8::new(E_NAO_DEF);
        assert!(resolve(&vazia, || Err("ruim".into())).is_err());
        assert_eq!(vazia.load(Ordering::SeqCst), E_NAO_DEF, "erro não publica estado");
        assert_eq!(decodifica(7), None);
    }

    #[test]
    fn confere_tamanho_recusa_origem_diferente_do_destino() {
        assert!(confere_tamanho(8, 8).is_ok());
        assert!(confere_tamanho(8, 7).is_err());
        assert!(confere_tamanho(8, 9).is_err());
        assert!(confere_tamanho(0, 1).is_err());
    }

    fn linha(op: &'static str, n: u64, inclusivo: bool) -> Linha {
        Linha { camada: 0, comp: "outro", op, inclusivo, n, soma_ns: 1, max_ns: 1, primeiro_ns: 1, lentas: 0, ker_ns: 0, lanc_ns: 0, est_ns: 0, ker_n: 0 }
    }

    #[test]
    fn contagem_de_linhas_soma_so_as_cinco_operacoes_de_gpu_e_ignora_inclusivas_e_cpu() {
        let ls = [
            linha("kernel", 10, false),
            linha("kernel", 5, false),
            linha("aloca", 3, false),
            linha("sobe", 2, false),
            linha("baixa", 4, false),
            linha("sync", 1, false),
            linha("cpu", 99, false),
            linha("camada", 40, true),
            linha("token", 1, true),
            linha("cache_pedir", 40, true),
        ];
        assert_eq!(contagem_de_linhas(&ls), Contagem { kernel: 15, aloca: 3, sobe: 2, baixa: 4, sync: 1 });
        assert_eq!(contagem_de_linhas(&[]).total(), 0);
    }

    #[test]
    fn modelo_de_contagem_ref_reproduz_as_contagens_da_g14_no_decode() {
        // G14, p2/decode: aloca 372, sobe 262, baixa 333, sync 40 por token (parede)
        let r = contagem_decode(GROOT, false);
        assert_eq!((r.aloca, r.sobe, r.baixa, r.sync), (372, 262, 333, 40));
    }

    #[test]
    fn modelo_de_contagem_fixo_zera_a_alocacao_e_corta_sobe_e_baixa_como_o_plano() {
        let r = contagem_decode(GROOT, false);
        let f = contagem_decode(GROOT, true);
        assert_eq!(f.aloca, 0);
        assert_eq!(f.kernel, r.kernel, "os kernels não mudam");
        assert_eq!(f.sync, r.sync, "as esperas explícitas não mudam");
        assert_eq!(r.sobe - f.sobe, 80, "bloco não repete x (40) e a tabela não conta subida (40)");
        assert_eq!(r.baixa - f.baixa, 80, "moe_soma: 3 descidas viram 1 (2 x 40)");
        assert_eq!((f.sobe, f.baixa), (182, 253));
        // o total cai de 1979 para 1447 operações de GPU por token (27%)
        assert_eq!(r.total() - f.total(), 372 + 80 + 80);
        assert!(f.total() * 100 <= r.total() * 74);
    }

    #[test]
    fn modelo_de_contagem_nao_depende_de_camadas_de_atencao_para_a_aloca_zero() {
        for (c, a) in [(1u64, 0u64), (4, 1), (40, 10), (48, 12)] {
            let f = contagem_decode(FormaContagem { camadas: c, atencao: a }, true);
            assert_eq!(f.aloca, 0, "camadas {c} atenção {a}");
        }
    }
}
