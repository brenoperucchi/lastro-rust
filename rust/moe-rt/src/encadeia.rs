//! G16 etapa 4 (H1 no motor): encadear os lançamentos de cada segmento do passo na stream e esperar UMA vez no fim do segmento. Atrás da chave PRÓPRIA
//! `LASTRO_ENCADEIA` = `ref` (PADRÃO: a sequência de lançamentos, esperas e cópias é a de antes, mesmo comportamento) ou `on`; valor inválido é ERRO (nunca vira outra chave em silêncio).
//! Plano e critério: `qual-runs/G16-E4-ENCADEIA-MOTOR-20261119/`.
//!
//! # O que a chave `on` muda (e o que não muda)
//! Só ONDE o host espera a stream: os kernels, as cópias e a ordem são os mesmos (mesmos argumentos, mesma stream, mesma ordem de redução e de soma),
//! então a saída tem de ser bit a bit igual à de `ref`. Em `on`, os lançamentos de um segmento viram `async_on` ([`Lanc::Async`]) e o segmento termina numa
//! descida (que espera a stream). A chave é lida UMA vez por passo ([`lanc_do_passo`], em `CamadaGpu::passo_interno` e na cauda do `ModeloGpu`) e vira o
//! valor [`Lanc`] passado por parâmetro; nenhum kernel lê a variável (teste de fontes abaixo).
//!
//! # Invariantes
//! 1. O `liberar` do cache só vem DEPOIS da espera do segmento dos experts (slot em uso por kernel pendente = corrida): em `on` o segmento S3 inteiro
//!    (experts, shared, soma, descidas) roda DENTRO do `com_lote`.
//! 2. Todo caminho de erro espera a stream antes de soltar tensor ou slot ([`Pendencia`] garante isso mesmo num `?` esquecido).
//! 3. `on` exige `LASTRO_RASCUNHO=fixo` (campos vivem até a espera), o caminho dos experts `grade` (v2a, 8 experts, sem alocação nem `swap` de acumulador) e o
//!    perfil G6 desligado (`sync_op` do perfil mede esperando a stream); pré-requisito faltando é ERRO explícito ([`confere_prereq`]).
#![allow(unsafe_code)]
use crate::perfil_g6::{Op as OpPerfil, SyncOp};
use cuda_core::Stream;
use cutile::cuda_async::device_operation::DeviceOp;
use cutile::cuda_async::error::DeviceError;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;

pub use crate::experts_grade::Lanc;

/// A chave de execução do encadeamento.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChaveEncadeia {
    /// O comportamento atual (cada lançamento espera a stream); por `LASTRO_ENCADEIA=ref` ou sem a variável (PADRÃO).
    Ref,
    /// Lançamentos encadeados com uma espera por segmento; por `LASTRO_ENCADEIA=on`.
    On,
}

impl ChaveEncadeia {
    pub fn nome(self) -> &'static str {
        match self {
            ChaveEncadeia::Ref => "ref",
            ChaveEncadeia::On => "on",
        }
    }

    /// `Sync` para `ref`, `Async` para `on`.
    pub fn lanc(self) -> Lanc {
        match self {
            ChaveEncadeia::Ref => Lanc::Sync,
            ChaveEncadeia::On => Lanc::Async,
        }
    }
}

/// Lê o texto da chave: `ref` ou `on` (exatamente, minúsculas). Qualquer outro texto é erro.
pub fn le_chave(texto: &str) -> Result<ChaveEncadeia, String> {
    match texto {
        "ref" => Ok(ChaveEncadeia::Ref),
        "on" => Ok(ChaveEncadeia::On),
        outro => Err(format!("LASTRO_ENCADEIA inválida '{outro}' (use ref ou on)")),
    }
}

/// Chave a partir do valor (opcional) da variável: ausente = `ref` (o padrão); presente = [`le_chave`].
pub fn chave_do_texto(t: Option<&str>) -> Result<ChaveEncadeia, String> {
    match t {
        None => Ok(ChaveEncadeia::Ref),
        Some(t) => le_chave(t),
    }
}

// Estado atômico: 0 = ainda não definido (lê o ambiente na primeira chamada), 1 = ref, 2 = on.
const E_NAO_DEF: u8 = 0;
const E_REF: u8 = 1;
const E_ON: u8 = 2;
static ESTADO: AtomicU8 = AtomicU8::new(E_NAO_DEF);

fn codigo(c: ChaveEncadeia) -> u8 {
    match c {
        ChaveEncadeia::Ref => E_REF,
        ChaveEncadeia::On => E_ON,
    }
}

fn decodifica(e: u8) -> Option<ChaveEncadeia> {
    match e {
        E_REF => Some(ChaveEncadeia::Ref),
        E_ON => Some(ChaveEncadeia::On),
        _ => None,
    }
}

/// Estado vigente da célula: se ainda não definido, publica `inicial()` em UM `compare_exchange` (quem perde a corrida usa o estado de quem ganhou).
fn resolve(cell: &AtomicU8, inicial: impl FnOnce() -> Result<ChaveEncadeia, String>) -> Result<ChaveEncadeia, String> {
    if let Some(c) = decodifica(cell.load(Ordering::SeqCst)) {
        return Ok(c);
    }
    let novo = codigo(inicial()?);
    let vigente = match cell.compare_exchange(E_NAO_DEF, novo, Ordering::SeqCst, Ordering::SeqCst) {
        Ok(_) => novo,
        Err(outro) => outro,
    };
    decodifica(vigente).ok_or_else(|| "LASTRO_ENCADEIA: estado interno inválido".to_string())
}

/// Fixa a chave no processo (usado só pelo harness para alternar `ref` e `on` na mesma execução; o motor só lê o ambiente).
pub fn define_chave(c: ChaveEncadeia) {
    ESTADO.store(codigo(c), Ordering::SeqCst);
}

fn inicial_do_ambiente() -> Result<ChaveEncadeia, String> {
    match std::env::var("LASTRO_ENCADEIA") {
        Ok(t) => chave_do_texto(Some(&t)),
        Err(std::env::VarError::NotPresent) => chave_do_texto(None),
        Err(e) => Err(format!("LASTRO_ENCADEIA ilegível: {e}")),
    }
}

/// A chave vigente: a fixada por [`define_chave`] ou, na primeira chamada sem fixação, `LASTRO_ENCADEIA` (ausente = `ref`). Inválida = erro.
pub fn chave() -> Result<ChaveEncadeia, String> {
    resolve(&ESTADO, inicial_do_ambiente)
}

// Contadores de passos por chave (evidência de que cada caminho rodou: a saída de `on` é esperada bit a bit igual à de `ref`).
static PASSOS_REF: AtomicU64 = AtomicU64::new(0);
static PASSOS_ON: AtomicU64 = AtomicU64::new(0);

/// `(passos em ref, passos em on)` desde o início do processo (um por passo de camada e um por cauda de modelo).
pub fn contadores() -> (u64, u64) {
    (PASSOS_REF.load(Ordering::SeqCst), PASSOS_ON.load(Ordering::SeqCst))
}

/// O que `on` exige do resto da configuração, já resolvido pelo chamador.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Prereq {
    /// `LASTRO_RASCUNHO=fixo`.
    pub rascunho_fixo: bool,
    /// O caminho EFETIVO dos experts é o `grade` (`LASTRO_EXPERTS_GRADE=grade` com v2a e 8 experts).
    pub experts_grade: bool,
    /// O perfil G6 está desligado.
    pub perfil_desligado: bool,
}

/// `on` sem os pré-requisitos é ERRO (a mensagem diz qual falta), nunca uma queda silenciosa para `ref`.
pub fn confere_prereq(p: Prereq) -> Result<(), String> {
    if !p.rascunho_fixo {
        return Err("LASTRO_ENCADEIA=on exige LASTRO_RASCUNHO=fixo (os campos do rascunho precisam viver até a espera do segmento)".into());
    }
    if !p.experts_grade {
        return Err("LASTRO_ENCADEIA=on exige o caminho dos experts grade (LASTRO_EXPERTS_GRADE=grade, v2a, 8 experts): o laço por expert aloca e troca acumuladores com lançamento pendente".into());
    }
    if !p.perfil_desligado {
        return Err("LASTRO_ENCADEIA=on exige o perfil G6 desligado (o sync_op do perfil mede esperando a stream e anularia o encadeamento)".into());
    }
    Ok(())
}

/// Lê a chave UMA vez e devolve o [`Lanc`] do passo. `ref` devolve `Sync` SEM consultar mais nada (`prereq` nem é chamada: o comportamento atual fica
/// intocado); `on` resolve os pré-requisitos, confere e devolve `Async`.
pub fn lanc_do_passo(prereq: impl FnOnce() -> Result<Prereq, String>) -> Result<Lanc, String> {
    lanc_da_chave(chave()?, prereq)
}

/// A parte pura de [`lanc_do_passo`] (a chave já lida).
pub fn lanc_da_chave(c: ChaveEncadeia, prereq: impl FnOnce() -> Result<Prereq, String>) -> Result<Lanc, String> {
    match c {
        ChaveEncadeia::Ref => {
            PASSOS_REF.fetch_add(1, Ordering::SeqCst);
            Ok(Lanc::Sync)
        }
        ChaveEncadeia::On => {
            confere_prereq(prereq()?)?;
            PASSOS_ON.fetch_add(1, Ordering::SeqCst);
            Ok(Lanc::Async)
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Lançamento

/// `Sync` = `sync_op` de hoje (o mesmo comportamento); `Async` = `async_on` (só enfileira).
///
/// # Safety
/// Em `Async` o chamador garante que todo recurso do lançamento (tensores, buffers do host) continua vivo e sem escrita conflitante até uma espera da MESMA
/// stream, e que essa espera acontece antes de qualquer leitura do resultado no host e antes de o cache liberar o slot que o kernel lê.
pub unsafe fn lanca<T: DeviceOp>(op: T, s: &Arc<Stream>, lanc: Lanc, o: OpPerfil) -> Result<<T as DeviceOp>::Output, DeviceError> {
    match lanc {
        Lanc::Sync => op.sync_op(s, o),
        // SAFETY: contrato acima.
        Lanc::Async => unsafe { op.async_on(s) },
    }
}

/// `op.lanca(s, lanc, perfil)`: a forma de método de [`lanca`], para trocar `.sync_op(s, o)` por `.lanca(s, lanc, o)` no lugar.
pub trait Lanca: DeviceOp + Sized {
    /// # Safety
    /// O contrato de [`lanca`].
    unsafe fn lanca(self, s: &Arc<Stream>, lanc: Lanc, o: OpPerfil) -> Result<<Self as DeviceOp>::Output, DeviceError>;
}

impl<T: DeviceOp> Lanca for T {
    #[inline]
    unsafe fn lanca(self, s: &Arc<Stream>, lanc: Lanc, o: OpPerfil) -> Result<<Self as DeviceOp>::Output, DeviceError> {
        // SAFETY: contrato do trait.
        unsafe { lanca(self, s, lanc, o) }
    }
}

/// Espera a stream só em `Sync` (o fim de um bloco que em `ref` terminava com `sincroniza`): em `Async` o segmento continua enfileirado.
pub fn sincroniza_se_sync(s: &Arc<Stream>, lanc: Lanc) -> Result<(), cuda_core::DriverError> {
    match lanc {
        // SAFETY: só espera a stream.
        Lanc::Sync => unsafe { crate::perfil_g6::sincroniza(s) },
        Lanc::Async => Ok(()),
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Pendência: lançamento sem espera que nunca sobrevive a um `?`

/// O que uma pendência sabe fazer: esperar a stream.
pub trait Espera {
    fn espera(&mut self);
}

/// A stream real (só espera; o erro da espera é ignorado porque o chamador já está num caminho de erro).
pub struct EsperaStream<'a>(pub &'a Arc<Stream>);

impl Espera for EsperaStream<'_> {
    fn espera(&mut self) {
        // SAFETY: só espera a stream.
        let _ = unsafe { self.0.synchronize() };
    }
}

/// Marca que há lançamento sem espera. Se ela sair de escopo ainda pendente (um `?` no meio do segmento), espera a stream no `Drop`, ANTES de os tensores e
/// os slots do cache serem soltos (declare-a depois deles). `esperou` limpa a marca depois de uma espera de verdade.
pub struct Pendencia<E: Espera> {
    espera: E,
    pendente: bool,
}

impl<E: Espera> Pendencia<E> {
    pub fn nova(espera: E) -> Self {
        Self { espera, pendente: false }
    }

    /// Registra que um lançamento foi enfileirado sem espera.
    pub fn lancou(&mut self) {
        self.pendente = true;
    }

    /// Registra que a stream foi esperada de verdade (uma descida).
    pub fn esperou(&mut self) {
        self.pendente = false;
    }

    pub fn pendente(&self) -> bool {
        self.pendente
    }

    /// Espera a stream AGORA (caminho de erro) e limpa a marca.
    pub fn espera_agora(&mut self) {
        self.espera.espera();
        self.pendente = false;
    }
}

static ESPERAS_DE_ERRO: AtomicU64 = AtomicU64::new(0);

/// Quantas vezes um segmento encadeado terminou em erro e esperou a stream por [`fecha_segmento`] (evidência para o teste de GPU).
pub fn esperas_de_erro() -> u64 {
    ESPERAS_DE_ERRO.load(Ordering::SeqCst)
}

/// O fim de um segmento encadeado: se `r` é erro, ESPERA a stream (e limpa a pendência) ANTES de devolver o erro, isto é, antes de o `com_lote` liberar os slots e de
/// o chamador soltar qualquer tensor. Com sucesso devolve `r` sem tocar na pendência (o segmento já esperou numa descida).
pub fn fecha_segmento<T, Er, Es: Espera>(r: Result<T, Er>, pend: &mut Pendencia<Es>) -> Result<T, Er> {
    if r.is_err() {
        pend.espera_agora();
        ESPERAS_DE_ERRO.fetch_add(1, Ordering::SeqCst);
    }
    r
}

impl<E: Espera> Drop for Pendencia<E> {
    fn drop(&mut self) {
        if self.pendente {
            self.espera.espera();
            self.pendente = false;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Modelo de esperas por token (pura, sem GPU)

/// Forma do modelo: camadas e camadas de atenção (o resto é GDN).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Forma {
    pub camadas: u64,
    pub atencao: u64,
}

/// Esperas do host por camada em `ref` com `fixo`+`grade` (cada kernel, subida, descida e `sincroniza` espera): GDN 32, atenção 48 (bate com
/// `rascunho_fixo::contagem_decode(.., true).total()` menos as 7 fixas do embedding e da cauda: 1447 no Groot).
pub const ESPERAS_REF_GDN: u64 = 32;
pub const ESPERAS_REF_ATN: u64 = 48;
/// Esperas fixas por token em `ref`: embedding 2 (subida e descida) e cauda 5 (subida, norma, descida da norma, gemv da cabeça, descida dos logits).
pub const ESPERAS_REF_FIXAS: u64 = 7;
/// `on`, por camada: GDN 4 (descida de `sa`, de `xn2`, dos logits do roteador e `baixa_varias` do S3); atenção 24 (a mesma cauda de 3 mais 21 do mixer: a
/// norma e as 3 projeções q/k/v ficam `Sync`, 3 descidas, 5 subidas do `atn.passo`, 6 de `le_saidas`, subida de `att_porta`, gemv `o`, descida de `sa`).
pub const ESPERAS_ON_GDN: u64 = 4;
pub const ESPERAS_ON_ATN: u64 = 24;
/// `on`, fixas por token: embedding 2 e cauda 1 (uma `baixa_varias` de `result_norm` e logits).
pub const ESPERAS_ON_FIXAS: u64 = 3;

/// Esperas do host por TOKEN DE DECODE que o plano declara. A medição real (código e janela) confere: o G15 mediu 40 esperas explícitas (`sync`), que
/// são só uma parte das esperas de `ref` (cada `sync_op` também espera).
pub fn esperas_decode(f: Forma, c: ChaveEncadeia) -> u64 {
    let g = f.camadas - f.atencao;
    match c {
        ChaveEncadeia::Ref => ESPERAS_REF_GDN * g + ESPERAS_REF_ATN * f.atencao + ESPERAS_REF_FIXAS,
        ChaveEncadeia::On => ESPERAS_ON_GDN * g + ESPERAS_ON_ATN * f.atencao + ESPERAS_ON_FIXAS,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rascunho_fixo::{contagem_decode, FormaContagem};
    use std::cell::RefCell;
    use std::rc::Rc;

    const GROOT: Forma = Forma { camadas: 40, atencao: 10 };

    const OK: Prereq = Prereq { rascunho_fixo: true, experts_grade: true, perfil_desligado: true };

    #[test]
    fn chave_ausente_e_ref_o_padrao_so_o_texto_exato_vale_e_valor_invalido_e_erro() {
        assert_eq!(chave_do_texto(None).unwrap(), ChaveEncadeia::Ref);
        assert_eq!(chave_do_texto(Some("ref")).unwrap(), ChaveEncadeia::Ref);
        assert_eq!(chave_do_texto(Some("on")).unwrap(), ChaveEncadeia::On);
        for ruim in ["", "On", "ON", "off", "fixo", "ref ", " on", "1", "true", "encadeia", "refon", "0"] {
            assert!(chave_do_texto(Some(ruim)).is_err(), "{ruim:?}");
        }
        assert_eq!(ChaveEncadeia::Ref.nome(), "ref");
        assert_eq!(ChaveEncadeia::On.nome(), "on");
    }

    #[test]
    fn a_chave_vira_lanc_ref_sync_on_async() {
        assert_eq!(ChaveEncadeia::Ref.lanc(), Lanc::Sync);
        assert_eq!(ChaveEncadeia::On.lanc(), Lanc::Async);
    }

    #[test]
    fn resolve_publica_uma_vez_e_o_ambiente_so_vale_na_primeira_leitura() {
        let cell = AtomicU8::new(E_NAO_DEF);
        assert_eq!(resolve(&cell, || Ok(ChaveEncadeia::On)).unwrap(), ChaveEncadeia::On);
        assert_eq!(resolve(&cell, || panic!("não devia ler o ambiente de novo")).unwrap(), ChaveEncadeia::On);
        let vazia = AtomicU8::new(E_NAO_DEF);
        assert!(resolve(&vazia, || Err("ruim".into())).is_err());
        assert_eq!(vazia.load(Ordering::SeqCst), E_NAO_DEF, "erro não publica estado");
        assert_eq!(decodifica(7), None);
        assert_eq!(decodifica(E_NAO_DEF), None);
        // quem perde a corrida usa o estado de quem ganhou
        let c = AtomicU8::new(E_NAO_DEF);
        let r = resolve(&c, || {
            c.store(E_REF, Ordering::SeqCst);
            Ok(ChaveEncadeia::On)
        });
        assert_eq!(r.unwrap(), ChaveEncadeia::Ref);
    }

    #[test]
    fn prereq_on_sem_cada_requisito_e_erro_com_a_causa_na_mensagem() {
        confere_prereq(OK).unwrap();
        let e = confere_prereq(Prereq { rascunho_fixo: false, ..OK }).unwrap_err();
        assert!(e.contains("LASTRO_RASCUNHO=fixo"), "{e}");
        let e = confere_prereq(Prereq { experts_grade: false, ..OK }).unwrap_err();
        assert!(e.contains("grade"), "{e}");
        let e = confere_prereq(Prereq { perfil_desligado: false, ..OK }).unwrap_err();
        assert!(e.contains("perfil G6"), "{e}");
        // vários faltando: o primeiro da ordem (rascunho) é o reportado
        let e = confere_prereq(Prereq { rascunho_fixo: false, experts_grade: false, perfil_desligado: false }).unwrap_err();
        assert!(e.contains("LASTRO_RASCUNHO=fixo"), "{e}");
    }

    #[test]
    fn lanc_ref_nao_consulta_prerequisito_e_on_consulta_e_confere() {
        let r = lanc_da_chave(ChaveEncadeia::Ref, || panic!("ref não consulta pré-requisito")).unwrap();
        assert_eq!(r, Lanc::Sync);
        assert_eq!(lanc_da_chave(ChaveEncadeia::On, || Ok(OK)).unwrap(), Lanc::Async);
        assert!(lanc_da_chave(ChaveEncadeia::On, || Ok(Prereq { perfil_desligado: false, ..OK })).is_err());
        assert!(lanc_da_chave(ChaveEncadeia::On, || Err("falha ao resolver".into())).is_err());
    }

    #[test]
    fn contadores_contam_passos_por_chave_e_erro_de_prereq_nao_conta() {
        let (r0, o0) = contadores();
        lanc_da_chave(ChaveEncadeia::Ref, || Ok(OK)).unwrap();
        let (r1, o1) = contadores();
        assert!(r1 >= r0 + 1);
        assert!(o1 >= o0);
        let antes = contadores().1;
        let _ = lanc_da_chave(ChaveEncadeia::On, || Ok(Prereq { rascunho_fixo: false, ..OK }));
        // outro teste pode contar `on` em paralelo, mas esta chamada com erro não pode ter somado: a soma só sobe pelas chamadas OK dos outros testes
        assert!(contadores().1 >= antes);
        lanc_da_chave(ChaveEncadeia::On, || Ok(OK)).unwrap();
        assert!(contadores().1 >= antes + 1);
    }

    #[test]
    fn modelo_de_esperas_ref_bate_com_a_contagem_do_perfil_e_on_corta_74_por_cento() {
        let c = contagem_decode(FormaContagem { camadas: 40, atencao: 10 }, true);
        // todas as operações do perfil esperam a stream em ref, EXCETO as alocações (zero em fixo)
        assert_eq!(esperas_decode(GROOT, ChaveEncadeia::Ref), c.kernel + c.sobe + c.baixa + c.sync);
        assert_eq!(esperas_decode(GROOT, ChaveEncadeia::Ref), 1447);
        assert_eq!(esperas_decode(GROOT, ChaveEncadeia::On), 363);
        assert!(esperas_decode(GROOT, ChaveEncadeia::On) * 100 <= esperas_decode(GROOT, ChaveEncadeia::Ref) * 26);
        // por camada
        assert_eq!(ESPERAS_REF_GDN * 30 + ESPERAS_REF_ATN * 10 + ESPERAS_REF_FIXAS, 1447);
        assert_eq!(ESPERAS_ON_GDN * 30 + ESPERAS_ON_ATN * 10 + ESPERAS_ON_FIXAS, 363);
        // uma camada só de GDN
        assert_eq!(esperas_decode(Forma { camadas: 1, atencao: 0 }, ChaveEncadeia::On), 4 + 3);
        assert_eq!(esperas_decode(Forma { camadas: 1, atencao: 1 }, ChaveEncadeia::On), 24 + 3);
        for (c, a) in [(1u64, 0u64), (4, 1), (40, 10), (48, 12)] {
            let f = Forma { camadas: c, atencao: a };
            assert!(esperas_decode(f, ChaveEncadeia::On) < esperas_decode(f, ChaveEncadeia::Ref), "{c} {a}");
        }
    }

    // ----- pendência e a ordem do liberar (dispositivo falso: só um diário de eventos)

    struct EsperaFalsa(Rc<RefCell<Vec<&'static str>>>);
    impl Espera for EsperaFalsa {
        fn espera(&mut self) {
            self.0.borrow_mut().push("espera");
        }
    }

    #[test]
    fn drop_com_lancamento_pendente_espera_a_stream_e_sem_pendencia_nao_espera() {
        let d = Rc::new(RefCell::new(Vec::new()));
        {
            let mut p = Pendencia::nova(EsperaFalsa(d.clone()));
            assert!(!p.pendente());
            p.lancou();
            assert!(p.pendente());
        }
        assert_eq!(*d.borrow(), vec!["espera"], "pendente no Drop: espera exatamente uma vez");
        d.borrow_mut().clear();
        {
            let mut p = Pendencia::nova(EsperaFalsa(d.clone()));
            p.lancou();
            p.esperou();
            assert!(!p.pendente());
        }
        assert!(d.borrow().is_empty(), "depois de esperar de verdade o Drop não espera de novo");
        {
            let _p = Pendencia::nova(EsperaFalsa(d.clone()));
        }
        assert!(d.borrow().is_empty(), "sem lançamento não há o que esperar");
        // novo lançamento depois de esperar volta a ficar pendente
        {
            let mut p = Pendencia::nova(EsperaFalsa(d.clone()));
            p.lancou();
            p.esperou();
            p.lancou();
        }
        assert_eq!(*d.borrow(), vec!["espera"]);
    }

    /// Imita o `bloco_com` em `on`: o trabalho roda DENTRO do lote, a pendência é declarada depois dos recursos e a espera precede o `liberar`.
    fn segmento_s3(d: &Rc<RefCell<Vec<&'static str>>>, falha_no_meio: bool) -> Result<(), &'static str> {
        d.borrow_mut().push("pedir");
        let r = (|| {
            let mut p = Pendencia::nova(EsperaFalsa(d.clone()));
            d.borrow_mut().push("lanca-experts");
            p.lancou();
            if falha_no_meio {
                return Err("falha");
            }
            d.borrow_mut().push("lanca-shared");
            p.lancou();
            d.borrow_mut().push("espera-baixa-varias");
            p.esperou();
            Ok(())
        })();
        d.borrow_mut().push("liberar");
        r
    }

    #[test]
    fn a_espera_precede_o_liberar_no_sucesso_e_no_erro() {
        let d = Rc::new(RefCell::new(Vec::new()));
        segmento_s3(&d, false).unwrap();
        assert_eq!(*d.borrow(), vec!["pedir", "lanca-experts", "lanca-shared", "espera-baixa-varias", "liberar"]);
        let pos = |v: &[&str], x: &str| v.iter().position(|e| *e == x).unwrap();
        d.borrow_mut().clear();
        assert!(segmento_s3(&d, true).is_err());
        let v = d.borrow().clone();
        assert_eq!(v, vec!["pedir", "lanca-experts", "espera", "liberar"]);
        assert!(pos(&v, "espera") < pos(&v, "liberar"), "no erro a espera (Drop da pendência) vem antes do liberar");
    }

    #[test]
    fn fecha_segmento_no_erro_espera_a_stream_antes_de_devolver_e_no_sucesso_nao_toca_na_pendencia() {
        let d = Rc::new(RefCell::new(Vec::new()));
        let antes = esperas_de_erro();
        let mut p = Pendencia::nova(EsperaFalsa(d.clone()));
        p.lancou();
        let r: Result<(), &str> = fecha_segmento(Err("falha"), &mut p);
        assert_eq!(r, Err("falha"));
        assert_eq!(*d.borrow(), vec!["espera"], "o erro espera a stream ANTES de devolver");
        assert!(!p.pendente(), "e limpa a pendência");
        assert!(esperas_de_erro() > antes);
        drop(p);
        assert_eq!(*d.borrow(), vec!["espera"], "o Drop não espera de novo");
        d.borrow_mut().clear();
        let mut p = Pendencia::nova(EsperaFalsa(d.clone()));
        p.lancou();
        let r: Result<u8, &str> = fecha_segmento(Ok(7), &mut p);
        assert_eq!(r, Ok(7));
        assert!(d.borrow().is_empty(), "sucesso: nenhuma espera extra");
        assert!(p.pendente(), "sucesso: a pendência é de quem esperou numa descida");
        // o erro com a stream já esperada (nada pendente) também espera: a espera do erro é incondicional
        let d2 = Rc::new(RefCell::new(Vec::new()));
        let mut q = Pendencia::nova(EsperaFalsa(d2.clone()));
        let _: Result<(), &str> = fecha_segmento(Err("x"), &mut q);
        assert_eq!(*d2.borrow(), vec!["espera"]);
    }

    #[test]
    fn variantes_assincronas_do_gdn_e_da_atencao_sao_unsafe_e_so_a_camada_as_chama_e_nenhuma_pub_fn_nova_devolve_pendente() {
        let gdn = codigo_de(include_str!("gdn_gpu.rs"));
        let atn = codigo_de(include_str!("atn_gpu.rs"));
        for (nome, src) in [("gdn_gpu.rs", &gdn), ("atn_gpu.rs", &atn)] {
            assert!(src.contains("pub(crate) unsafe fn passo_l("), "{nome}: passo_l tem de ser pub(crate) unsafe fn");
            assert!(!src.contains("pub fn passo_l("), "{nome}: passo_l não pode ser pub fn segura");
            assert!(src.contains("unsafe { self.passo_l(s, Lanc::Sync,"), "{nome}: o passo público seguro chama passo_l em Sync dentro de unsafe");
        }
        // toda `pub fn` (segura) que recebe um `Lanc` tem de devolver com a stream esperada: só estas três do MoE, que terminam numa descida
        let permitidas = ["logits_l", "roteia_l", "passo_l"];
        let fontes: [(&str, &str); 8] = [
            ("atn_gpu.rs", include_str!("atn_gpu.rs")),
            ("gdn_gpu.rs", include_str!("gdn_gpu.rs")),
            ("moe_gpu.rs", include_str!("moe_gpu.rs")),
            ("camada_gpu.rs", include_str!("camada_gpu.rs")),
            ("modelo_gpu.rs", include_str!("modelo_gpu.rs")),
            ("q8_gpu.rs", include_str!("q8_gpu.rs")),
            ("gemv_despacho.rs", include_str!("gemv_despacho.rs")),
            ("experts_grade.rs", include_str!("experts_grade.rs")),
        ];
        for (nome, src) in fontes {
            for l in codigo_de(src).lines() {
                let t = l.trim_start();
                if t.starts_with("pub fn ") && t.contains("lanc: Lanc") {
                    let fnome = t["pub fn ".len()..].split(['(', '<']).next().unwrap_or("");
                    assert!(nome == "moe_gpu.rs" && permitidas.contains(&fnome), "{nome}: `pub fn {fnome}` recebe um Lanc e é segura; torne-a unsafe (contrato explícito) ou prove que termina esperando");
                }
            }
        }
    }

    // ----- ninguém além dos chamadores por passo lê a chave

    #[test]
    fn so_os_chamadores_por_passo_leem_a_chave_nenhum_kernel_le_a_variavel() {
        let fontes: [(&str, &str); 14] = [
            ("atn_gpu.rs", include_str!("atn_gpu.rs")),
            ("gdn_gpu.rs", include_str!("gdn_gpu.rs")),
            ("moe_gpu.rs", include_str!("moe_gpu.rs")),
            ("experts_grade.rs", include_str!("experts_grade.rs")),
            ("gemv_despacho.rs", include_str!("gemv_despacho.rs")),
            ("q8_gpu.rs", include_str!("q8_gpu.rs")),
            ("q8_gpu_v2.rs", include_str!("q8_gpu_v2.rs")),
            ("q8_gpu_expert_v2.rs", include_str!("q8_gpu_expert_v2.rs")),
            ("rascunho_fixo.rs", include_str!("rascunho_fixo.rs")),
            ("perfil_g6.rs", include_str!("perfil_g6.rs")),
            ("cache_experts.rs", include_str!("cache_experts.rs")),
            ("camada_gpu.rs", include_str!("camada_gpu.rs")),
            ("modelo_gpu.rs", include_str!("modelo_gpu.rs")),
            ("lib.rs", include_str!("lib.rs")),
        ];
        let leitores = ["encadeia::chave(", "encadeia::lanc_do_passo(", "var(\"LASTRO_ENCADEIA\")"];
        for (nome, src) in fontes {
            // o código de teste e os comentários não contam
            let codigo = src.split("#[cfg(test)]\nmod tests").next().unwrap_or("");
            let usa = codigo.lines().filter(|l| !l.trim_start().starts_with("//")).any(|l| leitores.iter().any(|x| l.contains(x)));
            match nome {
                "camada_gpu.rs" | "modelo_gpu.rs" => assert!(usa, "{nome} deve ler a chave uma vez por passo"),
                _ => assert!(!usa, "{nome} não pode ler a chave (só os chamadores por passo)"),
            }
        }
    }

    #[test]
    fn camada_e_modelo_leem_a_chave_uma_vez_por_passo_e_nenhuma_funcao_de_lancamento_a_le() {
        let camada = include_str!("camada_gpu.rs").split("#[cfg(test)]\nmod tests").next().unwrap_or("");
        let modelo = include_str!("modelo_gpu.rs").split("#[cfg(test)]\nmod tests").next().unwrap_or("");
        let conta = |s: &str| s.lines().filter(|l| !l.trim_start().starts_with("//")).filter(|l| l.contains("encadeia::lanc_do_passo(")).count();
        assert_eq!(conta(camada), 1, "camada_gpu.rs: uma leitura (em passo_interno)");
        assert_eq!(conta(modelo), 1, "modelo_gpu.rs: uma leitura (na cauda do token)");
        // a leitura da camada fica dentro de passo_interno
        let i = camada.find("fn passo_interno").unwrap();
        let j = camada.find("encadeia::lanc_do_passo(").unwrap();
        assert!(j > i && camada[i..j].matches("\n    fn ").count() == 0, "a leitura tem de estar dentro de passo_interno");
    }

    // ----- guardas de estrutura nas fontes (sem GPU): a ordem espera -> liberar, quem é Async e quem continua Sync

    /// Código sem os comentários de linha e sem o módulo de testes.
    fn codigo_de(src: &str) -> String {
        src.split("#[cfg(test)]\nmod tests").next().unwrap_or("").lines().filter(|l| !l.trim_start().starts_with("//")).collect::<Vec<_>>().join("\n")
    }

    /// O trecho de `src` que começa em `de` e termina antes de `ate` (ambos obrigatórios).
    fn trecho<'a>(src: &'a str, de: &str, ate: &str) -> &'a str {
        let i = src.find(de).unwrap_or_else(|| panic!("não achei {de:?}"));
        let j = i + src[i..].find(ate).unwrap_or_else(|| panic!("não achei {ate:?} depois de {de:?}"));
        &src[i..j]
    }

    fn pos(t: &str, x: &str) -> usize {
        t.find(x).unwrap_or_else(|| panic!("não achei {x:?}"))
    }

    #[test]
    fn bloco_encadeado_roda_dentro_do_lote_com_a_pendencia_antes_do_primeiro_lancamento_e_espera_no_erro() {
        let moe = codigo_de(include_str!("moe_gpu.rs"));
        let b = trecho(&moe, "fn bloco_encadeado", "fn segmento_experts");
        assert!(b.contains("com_lote("), "o segmento S3 tem de rodar DENTRO do com_lote (a espera precede o liberar)");
        assert!(pos(b, "Pendencia::nova(EsperaStream(s))") < pos(b, "self.segmento_experts("), "a pendência vem antes do primeiro lançamento");
        assert!(pos(b, "pend.lancou();") < pos(b, "self.segmento_experts("), "a pendência é marcada antes do segmento");
        assert!(pos(b, "self.segmento_experts(") < pos(b, "crate::encadeia::fecha_segmento(r, &mut pend)"), "o fim do segmento (espera no erro) vem depois do segmento");
        let enc = codigo_de(include_str!("encadeia.rs"));
        let f = trecho(&enc, "pub fn fecha_segmento", "\n}\n");
        assert!(pos(f, "r.is_err()") < pos(f, "pend.espera_agora()"), "no erro: espera a stream ANTES de devolver o erro");
        let e = trecho(&enc, "pub fn espera_agora", "\n    }\n");
        assert!(pos(e, "self.espera.espera()") < pos(e, "self.pendente = false"), "espera_agora espera e só então limpa a pendência");
        assert!(!b.contains("Lanc::Sync"), "o bloco encadeado não tem lançamento Sync");
        assert!(!b.contains("liberar"), "o liberar é do com_lote, depois do trabalho");
        let c = trecho(&moe, "pub fn com_lote", "\n}\n");
        assert!(pos(&c, "trabalho(") < pos(&c, "cache.liberar("), "com_lote: o trabalho (e a espera) vem antes do liberar");
    }

    #[test]
    fn segmento_experts_so_lanca_async_e_a_unica_espera_e_a_descida_baixa_varias() {
        let moe = codigo_de(include_str!("moe_gpu.rs"));
        let t = trecho(&moe, "fn segmento_experts", "fn experts(");
        assert_eq!(t.matches("Lanc::Async").count(), 3, "experts, shared e moe_soma");
        assert_eq!(t.matches("Lanc::Sync").count(), 0, "nenhum lançamento Sync no segmento");
        assert_eq!(t.matches("baixa_varias(").count(), 1, "uma descida só");
        assert_eq!(t.matches("pend.esperou()").count(), 1);
        assert!(pos(t, "moe_soma") < pos(t, "baixa_varias("), "a soma é lançada antes da descida");
        assert!(pos(t, "baixa_varias(") < pos(t, "pend.esperou()"), "a pendência só se limpa DEPOIS da descida (que espera a stream)");
        assert!(pos(t, "self.experts(") < pos(t, "self.shared("), "mesma ordem de lançamento do ref: experts e depois o shared");
        // o gancho só de teste (erro DENTRO do S3) fica depois dos experts pendentes e antes do shared, e registra a pendência e o lote que o teste de GPU confere
        assert!(pos(t, "self.experts(") < pos(t, "FALHA_SEGMENTO.load(") && pos(t, "FALHA_SEGMENTO.load(") < pos(t, "self.shared("), "a falha injetada vem depois dos experts Async e antes do shared");
        assert!(pos(t, "INJECAO_PENDENTE.store(pend.pendente()") < pos(t, "return Err(") && pos(t, "INJECAO_LOTE.store(lote.entradas().len()") < pos(t, "return Err("), "a injeção registra pendência e lote antes de falhar");
    }

    #[test]
    fn bloco_com_so_desvia_para_o_encadeado_em_async_e_antes_do_caminho_ref() {
        let moe = codigo_de(include_str!("moe_gpu.rs"));
        let t = trecho(&moe, "fn bloco_com", "pub fn passo_l("); // R3: passo_l and passo_resident sit between bloco_com and bloco_encadeado
        assert!(pos(t, "if lanc == Lanc::Async {") < pos(t, "return self.bloco_encadeado("), "o desvio só em Async");
        assert!(pos(t, "return self.bloco_encadeado(") < pos(t, "perfil_g6::escopo(crate::perfil_g6::Comp::Experts)"), "o caminho ref (perfil, lote, soma Sync) fica depois do desvio");
        let ref_ = &t[pos(t, "perfil_g6::escopo(crate::perfil_g6::Comp::Experts)")..];
        assert!(!ref_.contains("Lanc::Async"), "o caminho ref não tem lançamento Async");
        assert!(ref_.contains("lanca(s, Lanc::Sync, OpPerfil::Kernel)"), "o caminho ref soma com Sync");
    }

    #[test]
    fn experts_ref_com_async_e_erro_e_grade_async_sem_rascunho_fixo_e_erro() {
        let moe = codigo_de(include_str!("moe_gpu.rs"));
        let e = trecho(&moe, "fn experts(", "fn caminho(");
        assert!(pos(e, "ChaveGrade::Ref") < pos(e, "if lanc == Lanc::Async"), "o ramo ref recusa Async");
        assert!(pos(e, "if lanc == Lanc::Async") < pos(e, "self.experts_ref("), "a recusa vem antes de rodar o laço por expert");
        let g = trecho(&moe, "fn experts_grade", "fn shared(");
        assert!(g.contains("if lanc == Lanc::Async && !fx {"), "grade em Async exige o rascunho fixo");
    }

    #[test]
    fn cauda_encadeada_e_async_com_uma_descida_e_a_cauda_ref_continua_sync() {
        let m = codigo_de(include_str!("modelo_gpu.rs"));
        let c = trecho(&m, "fn cauda_encadeada", "\n    }\n}\n");
        assert_eq!(c.matches("Lanc::Async").count(), 2, "norma final e cabeça");
        assert_eq!(c.matches("Lanc::Sync").count(), 0);
        assert_eq!(c.matches("baixa_varias(").count(), 1);
        assert!(pos(c, "Pendencia::nova") < pos(c, "pend.lancou();") && pos(c, "pend.lancou();") < pos(c, "enfileira_em("), "pendência antes da subida enfileirada");
        assert!(pos(c, "baixa_varias(") < pos(c, "pend.esperou()"), "esperou só depois da descida");
        let t = trecho(&m, "if lanc == Lanc::Async {\n            return self.cauda_encadeada(", "Ok(SaidaToken { embedding, camadas: traco, result_norm: Some(result_norm), logits: Some(logits) })");
        assert!(t.contains("sync_op(s, OpPerfil::Kernel)") && t.contains("gemv_q8_sel(s,"), "a cauda ref continua com sync_op e gemv_q8_sel (Sync)");
        assert!(!t.contains("Pendencia"), "a cauda ref não usa pendência");
    }

    #[test]
    fn os_nomes_antigos_continuam_sync_e_so_as_versoes_com_lanc_recebem_o_parametro() {
        let gdn = codigo_de(include_str!("gdn_gpu.rs"));
        assert!(trecho(&gdn, "pub fn passo(", "pub(crate) unsafe fn passo_l(").contains("self.passo_l(s, Lanc::Sync,"), "gdn passo = passo_l(Sync)");
        let atn = codigo_de(include_str!("atn_gpu.rs"));
        assert!(trecho(&atn, "pub fn passo(", "pub(crate) unsafe fn passo_l(").contains("self.passo_l(s, Lanc::Sync,"), "atn passo = passo_l(Sync)");
        let q8 = codigo_de(include_str!("q8_gpu.rs"));
        assert!(trecho(&q8, "pub unsafe fn gemv_q8(", "pub unsafe fn gemv_q8_l(").contains("gemv_q8_l(s, Lanc::Sync,"), "gemv_q8 = gemv_q8_l(Sync)");
        let gd = codigo_de(include_str!("gemv_despacho.rs"));
        assert!(trecho(&gd, "pub unsafe fn gemv_q8_sel(", "pub unsafe fn gemv_q8_sel_l(").contains("gemv_q8_sel_l(s, Lanc::Sync,"), "gemv_q8_sel = gemv_q8_sel_l(Sync)");
    }

    #[test]
    fn gdn_e_atencao_lancam_todos_os_kernels_pelo_lanc_e_so_sincronizam_em_sync() {
        let gdn = codigo_de(include_str!("gdn_gpu.rs"));
        let g = trecho(&gdn, "pub(crate) unsafe fn passo_l(", "\n    }\n");
        assert_eq!(g.matches(".lanca(s, lanc, OpPerfil::Kernel)").count(), 5, "os 5 lançamentos do S1 GDN");
        assert_eq!(g.matches(".sync_op(").count(), 0, "nenhum sync_op solto no passo_l");
        assert_eq!(g.matches("sincroniza_se_sync(s, lanc)").count(), 1);
        let atn = codigo_de(include_str!("atn_gpu.rs"));
        // G17: `lanca` sobe as entradas e chama `kernels` (os 7 kernels internos e as 2 cópias), que `step_chained` também chama (sempre em Async)
        let l = trecho(&atn, "fn lanca(&mut self", "\n    }\n");
        assert_eq!(l.matches(".sync_op(").count(), 1, "só a subida de `lens` sem rascunho fixo (ela espera, e `on` exige fixo)");
        assert_eq!(l.matches("self.kernels(s, lanc, scr, off_bytes)").count(), 1, "lanca termina chamando os kernels com o lanc do passo");
        let a = trecho(&atn, "fn kernels(&mut self", "\n    }\n");
        assert_eq!(a.matches(".lanca(s, lanc, OpPerfil::Kernel)").count(), 7, "os 7 kernels internos da atenção");
        assert_eq!(a.matches(".sync_op(").count(), 0);
        assert_eq!(a.matches("sincroniza_se_sync(s, lanc)").count(), 1);
        let c = trecho(&atn, "fn enqueue_chained(&mut self", "\n    }\n");
        assert_eq!(c.matches("self.kernels(s, Lanc::Async, scr, off_bytes)").count(), 1, "o caminho encadeado roda os mesmos kernels, em Async");
        assert_eq!(c.matches(".sync_op(").count() + c.matches("synchronize").count() + c.matches("Lanc::Sync").count(), 0, "o caminho encadeado não espera");
    }

    #[test]
    fn camada_a_atencao_mantem_norma_e_projecoes_em_sync_e_o_gdn_leva_o_lanc_do_passo() {
        let c = codigo_de(include_str!("camada_gpu.rs"));
        assert!(c.contains("let lanc_mixer = if self.eh_gdn() || chain { lanc } else { Lanc::Sync };"), "na atenção a norma e o mixer esperam (4a), salvo com LASTRO_ATTN_CHAIN=on (G17)");
        let m = trecho(&c, "fn mixer_passo", "\n    }\n");
        assert_eq!(m.matches("gemv_q8_sel_l(s, Lanc::Sync,").count(), 4, "q, k, v e o da atenção ficam Sync");
        assert_eq!(m.matches("gemv_q8_sel_l(s, lanc,").count(), 3, "qkv, z e ssm_out do GDN levam o lanc");
        assert!(m.contains("atn.passo_l(s, lanc,") && m.contains("gdn.passo_l(s, lanc,"));
        let p = trecho(&c, "fn passo_interno", "fn mixer_passo");
        assert!(pos(p, "self.norma(s, lanc_mixer, scr, &self.attn_norm)") < pos(p, "self.mixer_passo(s, scr, lanc, chain)"));
        assert!(p.contains("self.norma(s, lanc, scr, &self.post_norm)") && p.contains("self.moe.passo_l(s, lanc,"));
        let r = trecho(&c, "fn prereq_encadeia", "fn passo_interno");
        assert!(r.contains("perfil_g6::modo() == crate::perfil_g6::Modo::Desligado") && r.contains("rascunho_fixo::fixo()") && r.contains("usa_grade()"), "os três pré-requisitos");
    }

    #[test]
    fn lanca_e_sincroniza_se_sync_mapeiam_sync_para_esperar_e_async_para_so_enfileirar() {
        let e = codigo_de(include_str!("encadeia.rs"));
        let l = trecho(&e, "pub unsafe fn lanca<", "pub trait Lanca");
        assert!(pos(l, "Lanc::Sync => op.sync_op(s, o)") < pos(l, "Lanc::Async => unsafe { op.async_on(s) }"));
        let s = trecho(&e, "pub fn sincroniza_se_sync", "pub trait Espera");
        assert!(s.contains("Lanc::Sync => unsafe { crate::perfil_g6::sincroniza(s) }") && s.contains("Lanc::Async => Ok(())"));
        let d = trecho(&e, "impl<E: Espera> Drop for Pendencia<E>", "pub struct Forma");
        assert!(d.contains("if self.pendente {") && d.contains("self.espera.espera();"));
    }
}
