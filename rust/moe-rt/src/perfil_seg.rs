//! G16 re-perfil do decode com `LASTRO_ENCADEIA=on`: cronômetro de PAREDE por SEGMENTO do passo, atrás da chave PRÓPRIA `LASTRO_PERFIL_SEG` = `off` (PADRÃO) ou `on`.
//! Valor inválido é ERRO (nunca vira outra chave em silêncio). Plano e critério: `qual-runs/G16-REPERFIL-ENCADEIA-20261119/`.
//!
//! # Por que existe
//! O perfil por sonda da G15 (módulo `perfil_g6`) faz cada lançamento esperar a stream, o que é incompatível com `on` (pré-requisito: perfil desligado). Aqui NÃO se
//! acrescenta nenhuma espera: cada FRONTEIRA marcada já é o fim de um trecho que termina numa espera da stream (ou numa etapa só de host). O tempo entre duas marcas
//! seguidas é a parede real do trecho (GPU + espera + host), medida com `Instant` no host. Nenhum lançamento, ordem, espera ou cópia muda.
//!
//! # Regras
//! - Só vale com `LASTRO_ENCADEIA=on` e só nos passos de DECODE com logits ([`inicia`]); no caminho `ref`, no `on` sem a chave e no prefill nada é cronometrado
//!   (as chamadas de [`marca`] saem na primeira leitura de uma variável da thread).
//! - A chave é lida UMA vez por passo, em `ModeloGpu::token` ([`inicia`]); nenhuma camada, kernel ou cópia lê a variável.
//! - As chamadas de instrumentação nas fontes de produção ficam cada uma em UMA linha própria que começa em `crate::perfil_seg::`: tirando essas linhas, o código de
//!   `camada_gpu.rs`, `moe_gpu.rs` e `modelo_gpu.rs` é o de antes (teste de fontes em `tests`, com hash do texto original).
//! - Os trechos são sequenciais numa thread só: cada [`marca`] soma ao contador de (tipo da camada, segmento) o tempo desde a marca anterior. Por construção a soma dos
//!   trechos de um passo é menor ou igual à parede do passo ([`termina`]); a diferença é a parcela NÃO atribuída.
//! - Eventos CUDA por segmento ficam de fora nesta unidade: separariam GPU de host dentro de um trecho, mas inserem registros na stream e uma consulta por segmento;
//!   só entram numa unidade própria se o trecho dominante for misto e a decisão pedir a separação.
#![allow(unsafe_code)]
use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::time::Instant;

/// A chave do cronômetro por segmento.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChavePerfilSeg {
    /// Sem cronômetro; por `LASTRO_PERFIL_SEG=off` ou sem a variável (PADRÃO).
    Desligado,
    /// Cronometra os passos de decode em `LASTRO_ENCADEIA=on`; por `LASTRO_PERFIL_SEG=on`.
    Ligado,
}

impl ChavePerfilSeg {
    pub fn nome(self) -> &'static str {
        match self {
            ChavePerfilSeg::Desligado => "off",
            ChavePerfilSeg::Ligado => "on",
        }
    }
}

/// Lê o texto da chave: `off` ou `on` (exatamente, minúsculas). Qualquer outro texto é erro.
pub fn le_chave(texto: &str) -> Result<ChavePerfilSeg, String> {
    match texto {
        "off" => Ok(ChavePerfilSeg::Desligado),
        "on" => Ok(ChavePerfilSeg::Ligado),
        outro => Err(format!("LASTRO_PERFIL_SEG inválida '{outro}' (use off ou on)")),
    }
}

/// Chave a partir do valor (opcional) da variável: ausente = `off` (o padrão); presente = [`le_chave`].
pub fn chave_do_texto(t: Option<&str>) -> Result<ChavePerfilSeg, String> {
    match t {
        None => Ok(ChavePerfilSeg::Desligado),
        Some(t) => le_chave(t),
    }
}

// Estado atômico: 0 = ainda não definido (lê o ambiente na primeira chamada), 1 = off, 2 = on.
const E_NAO_DEF: u8 = 0;
const E_OFF: u8 = 1;
const E_ON: u8 = 2;
static ESTADO: AtomicU8 = AtomicU8::new(E_NAO_DEF);

fn codigo(c: ChavePerfilSeg) -> u8 {
    match c {
        ChavePerfilSeg::Desligado => E_OFF,
        ChavePerfilSeg::Ligado => E_ON,
    }
}

fn decodifica(e: u8) -> Option<ChavePerfilSeg> {
    match e {
        E_OFF => Some(ChavePerfilSeg::Desligado),
        E_ON => Some(ChavePerfilSeg::Ligado),
        _ => None,
    }
}

/// Estado vigente da célula: se ainda não definido, publica `inicial()` em UM `compare_exchange` (quem perde a corrida usa o estado de quem ganhou).
fn resolve(cell: &AtomicU8, inicial: impl FnOnce() -> Result<ChavePerfilSeg, String>) -> Result<ChavePerfilSeg, String> {
    if let Some(c) = decodifica(cell.load(Ordering::SeqCst)) {
        return Ok(c);
    }
    let novo = codigo(inicial()?);
    let vigente = match cell.compare_exchange(E_NAO_DEF, novo, Ordering::SeqCst, Ordering::SeqCst) {
        Ok(_) => novo,
        Err(outro) => outro,
    };
    decodifica(vigente).ok_or_else(|| "LASTRO_PERFIL_SEG: estado interno inválido".to_string())
}

/// Fixa a chave no processo (usado só pelo harness para alternar `off` e `on` na mesma execução; o motor só lê o ambiente).
pub fn define_chave(c: ChavePerfilSeg) {
    ESTADO.store(codigo(c), Ordering::SeqCst);
}

fn inicial_do_ambiente() -> Result<ChavePerfilSeg, String> {
    match std::env::var("LASTRO_PERFIL_SEG") {
        Ok(t) => chave_do_texto(Some(&t)),
        Err(std::env::VarError::NotPresent) => chave_do_texto(None),
        Err(e) => Err(format!("LASTRO_PERFIL_SEG ilegível: {e}")),
    }
}

/// A chave vigente: a fixada por [`define_chave`] ou, na primeira chamada sem fixação, `LASTRO_PERFIL_SEG` (ausente = `off`). Inválida = erro.
pub fn chave() -> Result<ChavePerfilSeg, String> {
    resolve(&ESTADO, inicial_do_ambiente)
}

/// Os segmentos do passo (cada um termina numa espera da stream ou numa etapa só de host).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Seg {
    /// Embedding do token (host) até o início da primeira camada.
    Embedding = 0,
    /// Fim do mixer: no GDN o mixer inteiro (subida de `x`, norma, S1 com os 5 kernels, projeção de saída, descida); na atenção só a saída (subida de `att_porta`, projeção `o`, descida).
    MixerFim = 1,
    /// Atenção: subida de `x`, norma, projeções q/k/v e as três descidas.
    AtnQkv = 2,
    /// Atenção: os kernels do núcleo (cópias dtod, rope, atenção) e a descida de `att_porta` (`le_saidas`).
    AtnNucleo = 3,
    /// Soma residual do host (mixer), subida, norma pós-atenção e descida de `xn2`.
    PosMixer = 4,
    /// Roteador: subida de `xn2`, kernel do roteador e descida dos logits.
    Roteador = 5,
    /// Top-k e softmax no host (`decide`).
    TopK = 6,
    /// Pedido do lote ao cache de experts: validação e cópias H2D dos que faltam (até entrar no segmento S3).
    CacheH2d = 7,
    /// S3: tabela, experts, shared, soma e a descida única.
    S3 = 8,
    /// Liberação do lote, conferências e a soma residual do host depois do MoE.
    HostMoe = 9,
    /// Resto do host entre camadas (cópia de `l_out`, traço).
    HostCamada = 10,
    /// Cauda do modelo: subida, norma final, cabeça e a descida de `result_norm` e logits.
    Cauda = 11,
}

/// Número de segmentos.
pub const NSEG: usize = 12;
/// Nomes estáveis (colunas da tabela de segmentos), na ordem de [`Seg`].
pub const NOMES_SEG: [&str; NSEG] = ["embedding", "mixer_fim", "atn_qkv", "atn_nucleo", "pos_mixer", "roteador", "topk", "cache_h2d", "s3", "host_moe", "host_camada", "cauda"];

/// O tipo do trecho: camada GDN, camada de atenção ou o que está fora das camadas (embedding e cauda).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tipo {
    Gdn = 0,
    Atn = 1,
    Tok = 2,
}

/// Nomes estáveis dos tipos, na ordem de [`Tipo`].
pub const NOMES_TIPO: [&str; 3] = ["gdn", "atn", "tok"];

impl Seg {
    pub fn nome(self) -> &'static str {
        NOMES_SEG[self as usize]
    }
    /// Os segmentos que existem em cada tipo (o resto fica sempre em zero).
    pub fn vale_em(self, t: Tipo) -> bool {
        match t {
            Tipo::Tok => matches!(self, Seg::Embedding | Seg::Cauda),
            Tipo::Gdn => !matches!(self, Seg::Embedding | Seg::Cauda | Seg::AtnQkv | Seg::AtnNucleo),
            Tipo::Atn => !matches!(self, Seg::Embedding | Seg::Cauda),
        }
    }
}

/// Contadores acumulados (ns por tipo e segmento, camadas por tipo, parede e número de passos cronometrados).
pub struct Contadores {
    ns: [[AtomicU64; NSEG]; 3],
    camadas: [AtomicU64; 3],
    parede_ns: AtomicU64,
    passos: AtomicU64,
}

/// Cópia dos contadores num instante.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Foto {
    pub ns: [[u64; NSEG]; 3],
    pub camadas: [u64; 3],
    pub parede_ns: u64,
    pub passos: u64,
}

impl Foto {
    /// Soma de todos os trechos (todos os tipos e segmentos).
    pub fn soma_ns(&self) -> u64 {
        self.ns.iter().flatten().sum()
    }
}

#[allow(clippy::declare_interior_mutable_const)]
const ZERO: AtomicU64 = AtomicU64::new(0);
#[allow(clippy::declare_interior_mutable_const)]
const LINHA: [AtomicU64; NSEG] = [ZERO; NSEG];

impl Contadores {
    pub const fn novo() -> Self {
        Contadores { ns: [LINHA; 3], camadas: [ZERO; 3], parede_ns: ZERO, passos: ZERO }
    }
    pub fn zera(&self) {
        for c in self.ns.iter().flatten().chain(self.camadas.iter()) {
            c.store(0, Ordering::SeqCst);
        }
        self.parede_ns.store(0, Ordering::SeqCst);
        self.passos.store(0, Ordering::SeqCst);
    }
    pub fn foto(&self) -> Foto {
        let mut f = Foto { ns: [[0; NSEG]; 3], camadas: [0; 3], parede_ns: self.parede_ns.load(Ordering::SeqCst), passos: self.passos.load(Ordering::SeqCst) };
        for t in 0..3 {
            f.camadas[t] = self.camadas[t].load(Ordering::SeqCst);
            for s in 0..NSEG {
                f.ns[t][s] = self.ns[t][s].load(Ordering::SeqCst);
            }
        }
        f
    }
}

/// Estado do cronômetro numa thread (um passo por vez).
#[derive(Debug)]
pub struct Local {
    ativo: bool,
    tipo: Tipo,
    inicio: Option<Instant>,
    ultima: Option<Instant>,
}

impl Local {
    pub const fn novo() -> Self {
        Local { ativo: false, tipo: Tipo::Tok, inicio: None, ultima: None }
    }
    pub fn ativo(&self) -> bool {
        self.ativo
    }
}

impl Contadores {
    /// Começa um passo: `ativo` liga o cronômetro (e sempre apaga o estado de um passo anterior que tenha saído por erro).
    pub fn inicia_em(&self, l: &mut Local, ativo: bool, agora: Instant) {
        *l = if ativo { Local { ativo: true, tipo: Tipo::Tok, inicio: Some(agora), ultima: Some(agora) } } else { Local::novo() };
    }
    /// Define o tipo (GDN ou atenção) das próximas marcas e conta a camada. Sem passo ativo não faz nada.
    pub fn tipo_em(&self, l: &mut Local, atencao: bool) {
        if !l.ativo {
            return;
        }
        l.tipo = if atencao { Tipo::Atn } else { Tipo::Gdn };
        self.camadas[l.tipo as usize].fetch_add(1, Ordering::SeqCst);
    }
    /// Fecha o trecho que termina agora no segmento `seg` (soma o tempo desde a marca anterior). Sem passo ativo não faz nada.
    pub fn marca_em(&self, l: &mut Local, seg: Seg, agora: Instant) {
        if !l.ativo {
            return;
        }
        let Some(ult) = l.ultima else { return };
        let tipo = if matches!(seg, Seg::Embedding | Seg::Cauda) { Tipo::Tok } else { l.tipo };
        let d = agora.saturating_duration_since(ult).as_nanos().min(u128::from(u64::MAX)) as u64;
        self.ns[tipo as usize][seg as usize].fetch_add(d, Ordering::SeqCst);
        l.ultima = Some(agora);
    }
    /// Termina o passo: com sucesso soma a parede (início até agora) e conta o passo; com erro descarta a parede. Em qualquer caso apaga o estado.
    pub fn termina_em(&self, l: &mut Local, ok: bool, agora: Instant) {
        if l.ativo && ok {
            if let Some(ini) = l.inicio {
                self.parede_ns.fetch_add(agora.saturating_duration_since(ini).as_nanos().min(u128::from(u64::MAX)) as u64, Ordering::SeqCst);
                self.passos.fetch_add(1, Ordering::SeqCst);
            }
        }
        *l = Local::novo();
    }
}

static GLOBAL: Contadores = Contadores::novo();

thread_local! {
    static LOCAL: RefCell<Local> = const { RefCell::new(Local::novo()) };
}

/// Zera os contadores do processo (o harness zera antes de cada pedido).
pub fn zera() {
    GLOBAL.zera();
}

/// Os contadores do processo agora.
pub fn tira() -> Foto {
    GLOBAL.foto()
}

/// Início de um passo do modelo (UMA leitura da chave por passo, em `ModeloGpu::token`). `decode_com_logits` = passo de decode com logits. O cronômetro só liga com a chave
/// `on`, com `LASTRO_ENCADEIA=on` e num passo de decode com logits; senão fica desligado. Chave inválida (qualquer das duas) num passo de decode é erro.
pub fn inicia(decode_com_logits: bool) -> Result<(), String> {
    let ativo = decode_com_logits && chave()? == ChavePerfilSeg::Ligado && crate::encadeia::chave()? == crate::encadeia::ChaveEncadeia::On;
    let agora = Instant::now();
    LOCAL.with(|l| GLOBAL.inicia_em(&mut l.borrow_mut(), ativo, agora));
    Ok(())
}

/// Define o tipo da camada que começa (`true` = atenção). Sem cronômetro ativo não faz nada.
pub fn tipo(atencao: bool) {
    LOCAL.with(|l| {
        let mut l = l.borrow_mut();
        if l.ativo {
            GLOBAL.tipo_em(&mut l, atencao);
        }
    });
}

/// Fecha o trecho que termina agora no segmento `seg`. Sem cronômetro ativo não faz nada (uma leitura de variável da thread).
pub fn marca(seg: Seg) {
    LOCAL.with(|l| {
        let mut l = l.borrow_mut();
        if l.ativo {
            GLOBAL.marca_em(&mut l, seg, Instant::now());
        }
    });
}

/// Fim do passo (`ok` = o passo terminou sem erro).
pub fn termina(ok: bool) {
    LOCAL.with(|l| {
        let mut l = l.borrow_mut();
        let agora = Instant::now();
        GLOBAL.termina_em(&mut l, ok, agora);
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn chave_ausente_e_off_o_padrao_so_o_texto_exato_vale_e_valor_invalido_e_erro() {
        assert_eq!(chave_do_texto(None), Ok(ChavePerfilSeg::Desligado));
        assert_eq!(chave_do_texto(Some("off")), Ok(ChavePerfilSeg::Desligado));
        assert_eq!(chave_do_texto(Some("on")), Ok(ChavePerfilSeg::Ligado));
        for ruim in ["", "ON", "On", "ref", "1", "true", " on", "on ", "off\n", "sim", "ligado"] {
            let e = chave_do_texto(Some(ruim)).unwrap_err();
            assert!(e.contains("LASTRO_PERFIL_SEG inválida"), "{ruim:?}: {e}");
        }
        assert_eq!((ChavePerfilSeg::Desligado.nome(), ChavePerfilSeg::Ligado.nome()), ("off", "on"));
    }

    #[test]
    fn resolve_publica_uma_vez_e_o_ambiente_so_vale_na_primeira_leitura() {
        let c = AtomicU8::new(E_NAO_DEF);
        assert_eq!(resolve(&c, || Ok(ChavePerfilSeg::Ligado)), Ok(ChavePerfilSeg::Ligado));
        // já publicada: o inicial não é consultado de novo
        assert_eq!(resolve(&c, || panic!("não pode ler o ambiente de novo")), Ok(ChavePerfilSeg::Ligado));
        // corrida: outra thread publica `off` enquanto esta calcula `on`; vale o que já estava publicado (compare_exchange, nunca store)
        let e = AtomicU8::new(E_NAO_DEF);
        assert_eq!(resolve(&e, || { e.store(E_OFF, Ordering::SeqCst); Ok(ChavePerfilSeg::Ligado) }), Ok(ChavePerfilSeg::Desligado));
        assert_eq!(e.load(Ordering::SeqCst), E_OFF);
        // inválida: erro e nada publicado
        let d = AtomicU8::new(E_NAO_DEF);
        assert!(resolve(&d, || Err("ruim".into())).is_err());
        assert_eq!(d.load(Ordering::SeqCst), E_NAO_DEF);
        assert!(decodifica(7).is_none() && decodifica(E_NAO_DEF).is_none());
    }

    #[test]
    fn tabela_de_segmentos_tem_os_doze_nomes_unicos_na_ordem_do_enum_e_o_que_vale_em_cada_tipo() {
        assert_eq!(NOMES_SEG.len(), NSEG);
        let mut u: Vec<_> = NOMES_SEG.to_vec();
        u.sort();
        u.dedup();
        assert_eq!(u.len(), NSEG);
        assert_eq!((Seg::Embedding as usize, Seg::Cauda as usize, Seg::S3 as usize), (0, 11, 8));
        assert_eq!(Seg::S3.nome(), "s3");
        let vale = |t| (0..NSEG).filter(|&i| [Seg::Embedding, Seg::MixerFim, Seg::AtnQkv, Seg::AtnNucleo, Seg::PosMixer, Seg::Roteador, Seg::TopK, Seg::CacheH2d, Seg::S3, Seg::HostMoe, Seg::HostCamada, Seg::Cauda][i].vale_em(t)).count();
        assert_eq!((vale(Tipo::Gdn), vale(Tipo::Atn), vale(Tipo::Tok)), (8, 10, 2));
        assert_eq!(NOMES_TIPO, ["gdn", "atn", "tok"]);
    }

    /// Um passo simulado com relógio controlado: 2 camadas (GDN e atenção) e a cauda.
    fn passo_simulado(c: &Contadores, l: &mut Local, t0: Instant) -> Instant {
        let ms = |n: u64| Duration::from_millis(n);
        c.inicia_em(l, true, t0);
        c.marca_em(l, Seg::Embedding, t0 + ms(1));
        c.tipo_em(l, false);
        c.marca_em(l, Seg::MixerFim, t0 + ms(4));
        c.marca_em(l, Seg::PosMixer, t0 + ms(5));
        c.marca_em(l, Seg::Roteador, t0 + ms(6));
        c.marca_em(l, Seg::TopK, t0 + ms(7));
        c.marca_em(l, Seg::CacheH2d, t0 + ms(9));
        c.marca_em(l, Seg::S3, t0 + ms(13));
        c.marca_em(l, Seg::HostMoe, t0 + ms(14));
        c.marca_em(l, Seg::HostCamada, t0 + ms(15));
        c.tipo_em(l, true);
        c.marca_em(l, Seg::AtnQkv, t0 + ms(17));
        c.marca_em(l, Seg::AtnNucleo, t0 + ms(20));
        c.marca_em(l, Seg::MixerFim, t0 + ms(21));
        c.marca_em(l, Seg::Cauda, t0 + ms(30));
        // 2 ms depois da última marca ficam fora de qualquer trecho (parcela não atribuída)
        let fim = t0 + ms(32);
        c.termina_em(l, true, fim);
        fim
    }

    #[test]
    fn soma_dos_trechos_e_menor_ou_igual_a_parede_e_cada_trecho_cai_no_tipo_e_segmento_certos() {
        let c = Contadores::novo();
        let mut l = Local::novo();
        passo_simulado(&c, &mut l, Instant::now());
        let f = c.foto();
        assert_eq!((f.passos, f.camadas), (1, [1, 1, 0]));
        assert_eq!(f.parede_ns, 32_000_000);
        assert_eq!(f.soma_ns(), 30_000_000);
        assert!(f.soma_ns() <= f.parede_ns);
        let ms = |t: Tipo, s: Seg| f.ns[t as usize][s as usize] / 1_000_000;
        assert_eq!((ms(Tipo::Tok, Seg::Embedding), ms(Tipo::Tok, Seg::Cauda)), (1, 9));
        assert_eq!((ms(Tipo::Gdn, Seg::MixerFim), ms(Tipo::Gdn, Seg::S3), ms(Tipo::Gdn, Seg::CacheH2d)), (3, 4, 2));
        assert_eq!((ms(Tipo::Atn, Seg::AtnQkv), ms(Tipo::Atn, Seg::AtnNucleo), ms(Tipo::Atn, Seg::MixerFim)), (2, 3, 1));
        // nenhum trecho cai num par (tipo, segmento) que não existe
        for t in [Tipo::Gdn, Tipo::Atn, Tipo::Tok] {
            for (i, s) in [Seg::Embedding, Seg::MixerFim, Seg::AtnQkv, Seg::AtnNucleo, Seg::PosMixer, Seg::Roteador, Seg::TopK, Seg::CacheH2d, Seg::S3, Seg::HostMoe, Seg::HostCamada, Seg::Cauda].into_iter().enumerate() {
                if !s.vale_em(t) {
                    assert_eq!(f.ns[t as usize][i], 0, "{t:?} {s:?}");
                }
            }
        }
        // acumula em vários passos e zera
        let mut l2 = Local::novo();
        passo_simulado(&c, &mut l2, Instant::now());
        let g = c.foto();
        assert_eq!((g.passos, g.parede_ns, g.soma_ns()), (2, 64_000_000, 60_000_000));
        c.zera();
        assert_eq!(c.foto(), Foto { ns: [[0; NSEG]; 3], camadas: [0; 3], parede_ns: 0, passos: 0 });
    }

    #[test]
    fn sem_passo_ativo_nada_e_contado_e_passo_com_erro_descarta_a_parede_e_apaga_o_estado() {
        let c = Contadores::novo();
        let mut l = Local::novo();
        let t0 = Instant::now();
        // desligado: marcas, tipo e fim não contam
        c.inicia_em(&mut l, false, t0);
        c.tipo_em(&mut l, true);
        c.marca_em(&mut l, Seg::S3, t0 + Duration::from_millis(5));
        c.termina_em(&mut l, true, t0 + Duration::from_millis(9));
        assert_eq!(c.foto(), Foto { ns: [[0; NSEG]; 3], camadas: [0; 3], parede_ns: 0, passos: 0 });
        // ativo e com erro: os trechos já marcados ficam, a parede e o passo não; o estado é apagado (a próxima marca não conta)
        c.inicia_em(&mut l, true, t0);
        c.tipo_em(&mut l, false);
        c.marca_em(&mut l, Seg::S3, t0 + Duration::from_millis(5));
        c.termina_em(&mut l, false, t0 + Duration::from_millis(9));
        assert!(!l.ativo());
        c.marca_em(&mut l, Seg::S3, t0 + Duration::from_millis(50));
        let f = c.foto();
        assert_eq!((f.passos, f.parede_ns, f.soma_ns()), (0, 0, 5_000_000));
        // um passo que sobrou aberto é apagado pelo início do seguinte
        c.inicia_em(&mut l, true, t0);
        c.inicia_em(&mut l, false, t0);
        assert!(!l.ativo());
    }

    #[test]
    fn relogio_que_anda_para_tras_nao_estoura_e_conta_zero() {
        let c = Contadores::novo();
        let mut l = Local::novo();
        let t0 = Instant::now() + Duration::from_millis(10);
        c.inicia_em(&mut l, true, t0);
        c.tipo_em(&mut l, false);
        c.marca_em(&mut l, Seg::S3, t0 - Duration::from_millis(5));
        c.termina_em(&mut l, true, t0 - Duration::from_millis(5));
        let f = c.foto();
        assert_eq!((f.soma_ns(), f.parede_ns, f.passos), (0, 0, 1));
    }

    #[test]
    fn as_chamadas_do_processo_sem_passo_ativo_nao_contam_e_ficam_desligadas() {
        // a thread do teste nunca chamou `inicia(true)` com a chave ligada: `marca`, `tipo` e `termina` são no-ops
        let antes = tira();
        tipo(true);
        marca(Seg::S3);
        termina(true);
        assert_eq!(tira(), antes);
    }

    // ----- guardas de fontes: a instrumentação não mexe em lançamento, ordem, espera nem cópia

    fn producao(src: &str) -> &str {
        src.split("#[cfg(test)]\nmod tests").next().unwrap_or("")
    }

    /// FNV-1a de 64 bits (sem dependência) do código de produção sem as linhas de instrumentação (linhas que começam em `crate::perfil_seg::`).
    fn hash_sem_marcas(src: &str) -> u64 {
        let texto = producao(src).lines().filter(|l| !l.trim_start().starts_with("crate::perfil_seg::") && !l.trim_start().starts_with("crate::event_profile::") && !l.trim_start().starts_with("let _release_guard = crate::event_profile::")).collect::<Vec<_>>().join("\n");
        let mut h: u64 = 0xcbf29ce484222325;
        for b in texto.bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x100000001b3);
        }
        h
    }

    /// Hashes do código de produção de ANTES da instrumentação (HEAD 485e2f0; normalização acima), congelados no CRITERIO.md da unidade.
    // G17-ATTN-CHAIN: camada_gpu.rs changed ON PURPOSE (the chained attention behind `LASTRO_ATTN_CHAIN`, with the same two attention marks in its branch); the value before it was 0xcb7ef9b000fcfcd6; R3 (TAREFA-07): re-hashed (was 0x91483048991f923c)
    const HASH_CAMADA_ORIGINAL: u64 = 0xf280236aaa3f42b;
    // G16-S3-FUSAO (F2): moe_gpu.rs changed ON PURPOSE (the fused tail behind `LASTRO_S3_FUSE`); the value before it was 0x59b32b2857723095; re-hashed in round 311 (was 0x65f51fbd18e3a214); R3 (TAREFA-07): re-hashed (was 0x13e974592b6656bb)
    const HASH_MOE_ORIGINAL: u64 = 0xeca94f08c2c10f50;
    // R3 (TAREFA-07): re-hashed (was 0x595b123ed8cb9ac6)
    const HASH_MODELO_ORIGINAL: u64 = 0x749675a1205d05c7;

    #[test]
    fn tirando_as_linhas_de_marca_camada_moe_e_modelo_sao_o_codigo_de_antes_da_instrumentacao() {
        for (nome, src, esperado) in [
            ("camada_gpu.rs", include_str!("camada_gpu.rs"), HASH_CAMADA_ORIGINAL),
            ("moe_gpu.rs", include_str!("moe_gpu.rs"), HASH_MOE_ORIGINAL),
            ("modelo_gpu.rs", include_str!("modelo_gpu.rs"), HASH_MODELO_ORIGINAL),
        ] {
            assert_eq!(hash_sem_marcas(src), esperado, "{nome}: o código fora das linhas de marca mudou (lançamento, ordem, espera ou cópia?)");
        }
    }

    /// As linhas de instrumentação: `(arquivo, texto exato da chamada, quantas vezes)`; cada uma é UMA linha própria terminada em `;` (a forma que o hash acima exige).
    const MARCAS: [(&str, &str, usize); 15] = [
        ("modelo_gpu.rs", "crate::perfil_seg::inicia(fase == Fase::Decode && com_logits).map_err(forma)?;", 1),
        ("modelo_gpu.rs", "crate::perfil_seg::termina(r.is_ok());", 1),
        ("modelo_gpu.rs", "crate::perfil_seg::marca(crate::perfil_seg::Seg::Embedding);", 1),
        ("modelo_gpu.rs", "crate::perfil_seg::marca(crate::perfil_seg::Seg::HostCamada);", 1),
        ("modelo_gpu.rs", "crate::perfil_seg::marca(crate::perfil_seg::Seg::Cauda);", 1),
        ("camada_gpu.rs", "crate::perfil_seg::tipo(!self.eh_gdn());", 1),
        ("camada_gpu.rs", "crate::perfil_seg::marca(crate::perfil_seg::Seg::AtnQkv);", 2),
        ("camada_gpu.rs", "crate::perfil_seg::marca(crate::perfil_seg::Seg::AtnNucleo);", 2),
        ("camada_gpu.rs", "crate::perfil_seg::marca(crate::perfil_seg::Seg::MixerFim);", 1),
        ("camada_gpu.rs", "crate::perfil_seg::marca(crate::perfil_seg::Seg::PosMixer);", 1),
        ("camada_gpu.rs", "crate::perfil_seg::marca(crate::perfil_seg::Seg::HostMoe);", 1),
        ("moe_gpu.rs", "crate::perfil_seg::marca(crate::perfil_seg::Seg::Roteador);", 1),
        ("moe_gpu.rs", "crate::perfil_seg::marca(crate::perfil_seg::Seg::TopK);", 1),
        ("moe_gpu.rs", "crate::perfil_seg::marca(crate::perfil_seg::Seg::CacheH2d);", 1),
        ("moe_gpu.rs", "crate::perfil_seg::marca(crate::perfil_seg::Seg::S3);", 1),
    ];

    #[test]
    fn cada_marca_esta_no_arquivo_e_no_numero_certo_e_nenhum_outro_uso_do_modulo_aparece_nas_fontes_dos_lancamentos() {
        let fonte = |n: &str| match n {
            "modelo_gpu.rs" => include_str!("modelo_gpu.rs"),
            "camada_gpu.rs" => include_str!("camada_gpu.rs"),
            _ => include_str!("moe_gpu.rs"),
        };
        for (arq, txt, n) in MARCAS.iter() {
            let linhas = producao(fonte(arq)).lines().filter(|l| l.trim() == *txt).count();
            assert_eq!(linhas, *n, "{arq}: {txt}");
        }
        // toda linha de produção que cita o módulo é uma das marcas acima, inteira (nada de lógica misturada com a chamada)
        for arq in ["modelo_gpu.rs", "camada_gpu.rs", "moe_gpu.rs"] {
            let validas: Vec<&str> = MARCAS.iter().filter(|(a, _, _)| a == &arq).map(|(_, t, _)| *t).collect();
            for l in producao(fonte(arq)).lines().filter(|l| l.contains("perfil_seg")) {
                assert!(validas.contains(&l.trim()) || l.trim_start().starts_with("//"), "{arq}: linha com perfil_seg fora das marcas permitidas: {l:?}");
            }
        }
        // só o modelo lê a chave (`inicia`): nenhuma outra fonte de lançamento chama `inicia` nem toca a variável
        for arq in ["camada_gpu.rs", "moe_gpu.rs", "atn_gpu.rs", "gdn_gpu.rs", "experts_grade.rs", "q8_gpu.rs", "gemv_despacho.rs", "rascunho_fixo.rs", "cache_experts.rs"] {
            let src = match arq {
                "atn_gpu.rs" => include_str!("atn_gpu.rs"),
                "gdn_gpu.rs" => include_str!("gdn_gpu.rs"),
                "experts_grade.rs" => include_str!("experts_grade.rs"),
                "q8_gpu.rs" => include_str!("q8_gpu.rs"),
                "gemv_despacho.rs" => include_str!("gemv_despacho.rs"),
                "rascunho_fixo.rs" => include_str!("rascunho_fixo.rs"),
                "cache_experts.rs" => include_str!("cache_experts.rs"),
                _ => fonte(arq),
            };
            let p = producao(src);
            assert!(!p.contains("perfil_seg::inicia(") && !p.contains("LASTRO_PERFIL_SEG") && !p.contains("perfil_seg::chave("), "{arq} não pode ler a chave do perfil por segmento");
        }
        // a chave é lida em UMA chamada de produção, no módulo e em `inicia`
        let m = producao(include_str!("perfil_seg.rs"));
        assert_eq!(m.matches("var(\"LASTRO_PERFIL_SEG\")").count(), 1);
        let i = m.find("pub fn inicia(").unwrap();
        let fim = i + m[i..].find("\n}\n").unwrap();
        assert!(m[i..fim].contains("chave()? == ChavePerfilSeg::Ligado") && m[i..fim].contains("crate::encadeia::chave()? == crate::encadeia::ChaveEncadeia::On"));
        // o cronômetro só liga com decode com logits ANTES de ler as chaves (curto-circuito: prefill e passo sem logits não leem a variável)
        assert!(m[i..fim].contains("decode_com_logits && chave()?"));
    }

    #[test]
    fn nenhuma_marca_fica_dentro_das_funcoes_do_caminho_ref_nem_dos_lancamentos() {
        // `bloco_com` (antes do desvio e o caminho ref inteiro), `experts`, `shared`, `logits_l`, `gemv_*` e `lanca` não têm marca
        let moe = producao(include_str!("moe_gpu.rs"));
        let trecho = |de: &str, ate: &str| -> String {
            let i = moe.find(de).unwrap_or_else(|| panic!("não achei {de:?}"));
            let j = i + moe[i..].find(ate).unwrap_or_else(|| panic!("não achei {ate:?}"));
            moe[i..j].to_string()
        };
        for (de, ate) in [("fn bloco_com(", "pub fn passo("), ("pub fn logits_l(", "pub fn roteia("), ("fn experts(", "fn caminho("), ("fn shared(", "\n    }\n")] {
            assert!(!trecho(de, ate).contains("perfil_seg"), "{de} não pode ter marca");
        }
        // a marca do roteador fica logo depois de `logits_l` em `roteia_l`; TopK em `passo_l` logo depois de `roteia_l`; CacheH2d é a primeira linha do trabalho do lote; S3 vem logo depois da descida única
        let r = trecho("pub fn roteia_l(", "\n    }\n");
        assert!(r.find("self.logits_l(").unwrap() < r.find("Seg::Roteador").unwrap() && r.find("Seg::Roteador").unwrap() < r.find("decide(").unwrap());
        let p = trecho("pub fn passo_l(", "\n    }\n");
        assert!(p.find("self.roteia_l(").unwrap() < p.find("Seg::TopK").unwrap() && p.find("Seg::TopK").unwrap() < p.find("self.bloco_com(").unwrap());
        let b = trecho("fn bloco_encadeado(", "fn segmento_experts");
        assert!(b.find("com_lote(").unwrap() < b.find("Seg::CacheH2d").unwrap() && b.find("Seg::CacheH2d").unwrap() < b.find("Pendencia::nova").unwrap());
        let s = trecho("fn segmento_experts(", "fn experts(");
        assert!(s.find("baixa_varias(").unwrap() < s.find("pend.esperou();").unwrap() && s.find("pend.esperou();").unwrap() < s.find("Seg::S3").unwrap() && s.find("Seg::S3").unwrap() < s.find("match (v.next()").unwrap());
        // a marca da cauda vem depois da descida (`baixa_varias`) e antes de devolver o token
        let m = producao(include_str!("modelo_gpu.rs"));
        let c = &m[m.find("fn cauda_encadeada(").unwrap()..];
        assert!(c.find("baixa_varias(").unwrap() < c.find("Seg::Cauda").unwrap() && c.find("Seg::Cauda").unwrap() < c.find("Ok(SaidaToken").unwrap());
    }
}
