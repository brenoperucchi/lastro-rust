//! G16 eventos CUDA por kernel no S3 do decode com `LASTRO_ENCADEIA=on`, atrás da chave PRÓPRIA `LASTRO_EVENT_PROFILE` = `off` (PADRÃO), `on` ou `queue`.
//! Valor inválido é ERRO (nunca vira outra chave em silêncio). Plano e critério: `qual-runs/G16-EVENTOS-S3-20261119/`.
//!
//! # Por que existe
//! O cronômetro por segmento (`perfil_seg`) mede PAREDE (GPU + espera + host) e não separa tempo de GPU. Aqui cada kernel do S3 (4 fases dos experts em grade,
//! 6 kernels do shared, `moe_soma`) leva um evento CUDA ANTES e outro DEPOIS do lançamento, enfileirados na MESMA stream (`cuEventRecord`, sem espera). Depois da
//! espera que o S3 já tem (`baixa_varias` + `pend.esperou()`) todos os eventos estão resolvidos e os tempos são lidos (`cuEventElapsedTime`, nunca bloqueia):
//! - `gpu` do kernel = `before -> fim`: o kernel MAIS tudo o que o host leva entre gravar o `before` e lançar o kernel (se a GPU está faminta, o preparo e a latência do
//!   lançamento caem aqui, não na folga);
//! - `folga` do kernel = `after` do kernel anterior `-> ini` deste: os dois eventos são linhas ADJACENTES na stream (nada do host entre eles), então a folga mede só o
//!   custo de gravar um evento e NÃO mede a GPU parada esperando lançamento (a correção da revisão 295);
//! - `span` do S3 = primeiro `before -> ` último `after` (igual a soma dos `gpu` e das `folga`, a menos do arredondamento em ns);
//! - via `queue` (controle): a stream é SEGURADA no início do S3 (`cuStreamWaitValue32` sobre uma palavra de host mapeada) e o host só a solta em [`descent_start`], com a
//!   fila inteira já enfileirada; aí `gpu` do kernel é o tempo PURO do kernel (`G_puro`) e a folga é ~0. `L = max(0, span (via normal) - G_puro)` é o RESÍDUO dentro do span (soma o delta dos intervalos `before -> fim` e a folga entre marcas; não é "tempo acrescentado pelo host"
//!   nem o tempo de lançamento de um kernel). A espera só atrasa a GPU: nenhum kernel, ordem, argumento ou cópia muda e a saída é a mesma bit a bit;
//! - evidência CAUSAL da fila cheia (revisões 297 e 298), só na via `queue`: depois da última submissão do S3, em [`descent_start`], uma stream de CONTROLE ociosa (não bloqueante) grava uma marca de tempo
//!   (`cuEventRecord`, sem nenhuma dependência da stream do S3); o host confirma a marca com `cuEventQuery` (prazo de 50 ms) e SÓ ENTÃO escreve 1 na palavra (em todo resultado: sucesso, erro, prazo esgotado).
//!   Depois da espera que o S3 já tem, [`close_layer`] lê o tempo `mark -> primeiro evento do S3` e recusa a camada se for negativo (a GPU começou antes da liberação) ou se a marca não foi confirmada
//!   (contadores `queue_order_*`). A descida cronometrada maior que o span é só coerência. Sem retenção nenhum comando CUDA novo;
//! - a descida (`baixa_varias`) e a parede do trecho são cronometradas com `Instant` no host (eventos não cobrem a cópia D2H que espera a stream).
//! Nenhum kernel, ordem, argumento, espera ou cópia muda: o código de produção sem as linhas de marca é o do HEAD anterior (teste de fontes em `tests`).
//!
//! # Regras
//! - O controle `queue` não cria espera nova no host além da consulta curta da marca (prazo de 50 ms por camada, só na via `queue`): o host nunca espera a stream por causa dele. QUEM LIBERA É SEMPRE O HOST:
//!   escreve 1 na palavra mapeada em [`descent_start`] (depois de confirmar a marca, antes de `baixa_varias`) e, DIRETO e sem nenhum comando CUDA, em [`release`] (erro e unwind, antes de qualquer
//!   espera), [`open_layer`], [`close_layer`] e [`end_step`] (sempre idempotente): a retenção nunca depende de outra stream e nunca vira impasse.
//!   Sem suporte a `cuStreamWaitValue32_v2` (alocação, ponteiro ou a chamada falham, inclusive `CUDA_ERROR_NOT_SUPPORTED`; o atributo da API v1 NÃO é consultado) conta `queue_failures` e o analisador declara SEM PROVA.
//! - Só vale com `LASTRO_ENCADEIA=on` e só nos passos de DECODE com logits ([`begin_step`]); no caminho `ref`, no `on` sem a chave e no prefill nada é gravado
//!   (as chamadas saem na primeira leitura de uma variável da thread).
//! - A chave é lida UMA vez por passo, em `ModeloGpu::token` ([`begin_step`]); nenhum kernel nem camada lê a variável.
//! - AMOSTRAGEM DE CAMADAS (`LASTRO_EVENT_PROFILE_STRIDE=K`, inteiro de 1 a 64, padrão 1, lida UMA vez por passo, só quando a chave de eventos está ligada; inválida = erro): com K > 1 só as camadas com
//!   `(índice da camada no passo + índice do passo) % K == 0` registram eventos (o deslocamento ROTATIVO por passo faz todas as camadas serem amostradas por igual ao longo dos passos). Uma camada NÃO amostrada não ganha
//!   NENHUMA chamada CUDA (nem a retenção da via `queue`, nem a marca, nem evento) e nenhum relógio do host. K = 1 é o comportamento anterior.
//! - Cada marca de produção fica em UMA linha própria que começa em `crate::event_profile::` (a forma que o teste de hash exige).
//! - Os 22 eventos (2 por etapa) são criados uma vez por thread e reaproveitados a cada camada: a leitura em [`close_layer`] acontece antes da próxima camada regravar.
//! - Falha ao criar, gravar ou ler um evento NUNCA derruba o passo: conta em `lost`, e o analisador declara a janela sem prova se `lost != 0`.
//! - O módulo NÃO cobre o mixer GDN (S1): outro ponto de espera, mais 10 eventos por camada GDN e mais um arquivo de lançamento; fica para depois (ver PLANO.md).
#![allow(unsafe_code)]
use cuda_core::Stream;
use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// A chave dos eventos por kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EventProfileKey {
    /// Sem eventos; por `LASTRO_EVENT_PROFILE=off` ou sem a variável (PADRÃO).
    Off,
    /// Eventos por kernel do S3 nos passos de decode em `LASTRO_ENCADEIA=on`; por `LASTRO_EVENT_PROFILE=on`.
    On,
    /// Os mesmos eventos mais a stream SEGURADA no início do S3 até o host soltar em `descent_start` (via de controle `queue`); por `LASTRO_EVENT_PROFILE=queue`.
    Queue,
}

impl EventProfileKey {
    pub fn name(self) -> &'static str {
        match self {
            EventProfileKey::Off => "off",
            EventProfileKey::On => "on",
            EventProfileKey::Queue => "queue",
        }
    }
}

/// Lê o texto da chave: `off`, `on` ou `queue` (exatamente, minúsculas). Qualquer outro texto é erro.
pub fn parse_key(text: &str) -> Result<EventProfileKey, String> {
    match text {
        "off" => Ok(EventProfileKey::Off),
        "on" => Ok(EventProfileKey::On),
        "queue" => Ok(EventProfileKey::Queue),
        other => Err(format!("LASTRO_EVENT_PROFILE invalid '{other}' (use off, on or queue)")),
    }
}

/// Chave a partir do valor (opcional) da variável: ausente = `off` (o padrão); presente = [`parse_key`].
pub fn key_from_text(t: Option<&str>) -> Result<EventProfileKey, String> {
    match t {
        None => Ok(EventProfileKey::Off),
        Some(t) => parse_key(t),
    }
}

// Estado atômico: 0 = ainda não definido (lê o ambiente na primeira chamada), 1 = off, 2 = on, 3 = queue.
const E_UNSET: u8 = 0;
const E_OFF: u8 = 1;
const E_ON: u8 = 2;
const E_QUEUE: u8 = 3;
static STATE: AtomicU8 = AtomicU8::new(E_UNSET);

fn code(c: EventProfileKey) -> u8 {
    match c {
        EventProfileKey::Off => E_OFF,
        EventProfileKey::On => E_ON,
        EventProfileKey::Queue => E_QUEUE,
    }
}

fn decode(e: u8) -> Option<EventProfileKey> {
    match e {
        E_OFF => Some(EventProfileKey::Off),
        E_ON => Some(EventProfileKey::On),
        E_QUEUE => Some(EventProfileKey::Queue),
        _ => None,
    }
}

/// Estado vigente da célula: se ainda não definido, publica `initial()` em UM `compare_exchange` (quem perde a corrida usa o estado de quem ganhou).
fn resolve(cell: &AtomicU8, initial: impl FnOnce() -> Result<EventProfileKey, String>) -> Result<EventProfileKey, String> {
    if let Some(c) = decode(cell.load(Ordering::SeqCst)) {
        return Ok(c);
    }
    let new = code(initial()?);
    let current = match cell.compare_exchange(E_UNSET, new, Ordering::SeqCst, Ordering::SeqCst) {
        Ok(_) => new,
        Err(other) => other,
    };
    decode(current).ok_or_else(|| "LASTRO_EVENT_PROFILE: invalid internal state".to_string())
}

/// Fixa a chave no processo (usado só pelo harness para alternar `off`, `on` e `queue` na mesma execução; o motor só lê o ambiente).
pub fn set_key(c: EventProfileKey) {
    STATE.store(code(c), Ordering::SeqCst);
}

/// Maior passo de amostragem aceito.
pub const MAX_STRIDE: u64 = 64;
/// Camadas do primeiro subconjunto da verificação de representatividade (índice da camada no passo menor que isto; as demais formam o segundo subconjunto). O Groot-19B-A3B tem 40 camadas.
pub const FIRST_HALF_LAYERS: u64 = 20;

/// Lê o texto do passo de amostragem: só inteiro decimal de 1 a 64, sem sinal, espaço nem zero à esquerda. Qualquer outro texto é erro.
pub fn parse_stride(text: &str) -> Result<u64, String> {
    let ok_shape = !text.is_empty() && text.len() <= 2 && text.bytes().all(|b| b.is_ascii_digit()) && !text.starts_with('0');
    match (ok_shape, text.parse::<u64>()) {
        (true, Ok(k)) if (1..=MAX_STRIDE).contains(&k) => Ok(k),
        _ => Err(format!("LASTRO_EVENT_PROFILE_STRIDE invalid '{text}' (use an integer from 1 to {MAX_STRIDE})")),
    }
}

/// Passo a partir do valor (opcional) da variável: ausente = 1 (o padrão); presente = [`parse_stride`].
pub fn stride_from_text(t: Option<&str>) -> Result<u64, String> {
    match t {
        None => Ok(1),
        Some(t) => parse_stride(t),
    }
}

/// Estado do passo de amostragem: 0 = ainda não definido (lê o ambiente na primeira chamada); senão o valor vigente.
static STRIDE_STATE: AtomicU64 = AtomicU64::new(0);

/// Fixa o passo de amostragem no processo (usado só pelo harness; o motor só lê o ambiente). Valor fora de 1 a 64 é recusado.
pub fn set_stride(k: u64) -> Result<(), String> {
    if (1..=MAX_STRIDE).contains(&k) {
        STRIDE_STATE.store(k, Ordering::SeqCst);
        Ok(())
    } else {
        Err(format!("LASTRO_EVENT_PROFILE_STRIDE invalid '{k}' (use an integer from 1 to {MAX_STRIDE})"))
    }
}

/// O passo de amostragem vigente: o fixado por [`set_stride`] ou, na primeira chamada sem fixação, `LASTRO_EVENT_PROFILE_STRIDE` (ausente = 1). Inválido = erro.
pub fn stride() -> Result<u64, String> {
    let current = STRIDE_STATE.load(Ordering::SeqCst);
    if current != 0 {
        return Ok(current);
    }
    let initial = match std::env::var("LASTRO_EVENT_PROFILE_STRIDE") {
        Ok(t) => stride_from_text(Some(&t))?,
        Err(std::env::VarError::NotPresent) => stride_from_text(None)?,
        Err(e) => return Err(format!("LASTRO_EVENT_PROFILE_STRIDE unreadable: {e}")),
    };
    match STRIDE_STATE.compare_exchange(0, initial, Ordering::SeqCst, Ordering::SeqCst) {
        Ok(_) => Ok(initial),
        Err(other) => Ok(other),
    }
}

/// Quantas camadas são amostradas em `steps` passos de decode (de índice 0 a `steps - 1`) com `layers` camadas por passo e o passo `stride`.
pub fn expected_sampled_layers(layers: u64, steps: u64, stride: u64) -> u64 {
    (0..steps).map(|s| (0..layers).filter(|&l| is_sampled(l, s, stride)).count() as u64).sum()
}

/// A camada `layer` (índice dentro do passo) do passo `step` (índice do passo de decode no pedido) é amostrada com o passo `stride`? `(layer + step) % stride == 0`.
pub fn is_sampled(layer: u64, step: u64, stride: u64) -> bool {
    (layer + step) % stride == 0
}

fn initial_from_env() -> Result<EventProfileKey, String> {
    match std::env::var("LASTRO_EVENT_PROFILE") {
        Ok(t) => key_from_text(Some(&t)),
        Err(std::env::VarError::NotPresent) => key_from_text(None),
        Err(e) => Err(format!("LASTRO_EVENT_PROFILE unreadable: {e}")),
    }
}

/// A chave vigente: a fixada por [`set_key`] ou, na primeira chamada sem fixação, `LASTRO_EVENT_PROFILE` (ausente = `off`). Inválida = erro.
pub fn key() -> Result<EventProfileKey, String> {
    resolve(&STATE, initial_from_env)
}

/// Os kernels do S3, na ordem de lançamento (experts em grade, shared, soma).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// Experts, fase 1: gemv gate+up em grade.
    ExpGateUp = 0,
    /// Experts, fase 2: silu em grade.
    ExpSilu = 1,
    /// Experts, fase 3: gemv down em grade.
    ExpDown = 2,
    /// Experts, fase 4: acumulação ponderada.
    ExpAcc = 3,
    /// Shared: gemv gate.
    ShGate = 4,
    /// Shared: gemv up.
    ShUp = 5,
    /// Shared: silu.
    ShSilu = 6,
    /// Shared: gemv down.
    ShDown = 7,
    /// Shared: produto da porta (roteador de uma linha).
    ShRouter = 8,
    /// Shared: multiplicação pela sigmoide da porta.
    ShRouterMul = 9,
    /// `moe_soma`.
    Sum = 10,
}

/// Número de etapas (kernels) do S3.
pub const N_STAGES: usize = 11;
/// Eventos por etapa (antes e depois).
const NEV: usize = 2 * N_STAGES;
/// Nomes estáveis (linhas da tabela de eventos), na ordem de [`Stage`].
pub const STAGE_NAMES: [&str; N_STAGES] = ["exp_gate_up", "exp_silu", "exp_down", "exp_acc", "sh_gate", "sh_up", "sh_silu", "sh_down", "sh_router", "sh_router_mul", "sum"];

impl Stage {
    pub fn name(self) -> &'static str {
        STAGE_NAMES[self as usize]
    }
}

/// Contadores acumulados (ns e lançamentos por etapa; camadas, passos, paredes e contas de eventos).
pub struct Counters {
    gpu_ns: [AtomicU64; N_STAGES],
    gap_ns: [AtomicU64; N_STAGES],
    launches: [AtomicU64; N_STAGES],
    layers: AtomicU64,
    layers_seen: AtomicU64,
    half_layers: AtomicU64,
    half_gpu_ns: [AtomicU64; N_STAGES],
    steps: AtomicU64,
    wall_ns: AtomicU64,
    span_ns: AtomicU64,
    descent_ns: AtomicU64,
    recorded: AtomicU64,
    resolved: AtomicU64,
    lost: AtomicU64,
    queue_held: AtomicU64,
    queue_released: AtomicU64,
    queue_failures: AtomicU64,
    queue_order_ok: AtomicU64,
    queue_order_violation: AtomicU64,
    queue_order_missing: AtomicU64,
}

/// Cópia dos contadores num instante.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct Snapshot {
    pub gpu_ns: [u64; N_STAGES],
    pub gap_ns: [u64; N_STAGES],
    pub launches: [u64; N_STAGES],
    /// Camadas (trechos S3) fechadas, passos de decode concluídos sem erro.
    pub layers: u64,
    pub steps: u64,
    /// Camadas vistas (todas as `open_layer` de passos ativos, amostradas ou não) e, entre as amostradas e fechadas, as do primeiro subconjunto (índice da camada < [`FIRST_HALF_LAYERS`]) com o `gpu` por etapa delas.
    pub layers_seen: u64,
    pub half_layers: u64,
    pub half_gpu_ns: [u64; N_STAGES],
    /// Parede do trecho S3 (host, de `open_layer` até depois da espera), soma dos `span` por camada, parede da descida `baixa_varias` (host).
    pub wall_ns: u64,
    pub span_ns: u64,
    pub descent_ns: u64,
    /// Eventos gravados, eventos resolvidos em intervalos lidos com sucesso, e perdidos (falha de criar, gravar ou ler; evento sem par; intervalo negativo ou não finito).
    pub recorded: u64,
    pub resolved: u64,
    pub lost: u64,
    /// Via `queue`: camadas em que a stream foi segurada, camadas em que o host soltou, e falhas (sem suporte a `cuStreamWaitValue32`, alocação ou enfileiramento).
    pub queue_held: u64,
    pub queue_released: u64,
    pub queue_failures: u64,
    /// Via `queue`, evidência CAUSAL por camada retida (marca de liberação gravada numa stream de controle antes de ela escrever o valor que solta a barreira): camadas em que o primeiro
    /// evento do S3 NÃO antecede a marca (ordem ok), em que antecede (violação: a GPU começou antes da liberação) e em que uma das marcas está indisponível (sem prova).
    pub queue_order_ok: u64,
    pub queue_order_violation: u64,
    pub queue_order_missing: u64,
}

impl Snapshot {
    pub fn sum_gpu_ns(&self) -> u64 {
        self.gpu_ns.iter().sum()
    }
    pub fn sum_gap_ns(&self) -> u64 {
        self.gap_ns.iter().sum()
    }
}

/// Resultado da conferência causal de uma camada retida da via `queue`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    /// O primeiro evento do S3 NÃO antecede a marca de liberação (tempo `releaseção -> primeiro evento` >= 0).
    Ok,
    /// O primeiro evento do S3 antecede a marca de liberação (tempo negativo): a GPU começou antes da liberação, a retenção não segurou a fila.
    Violation,
    /// Alguma das marcas não existe ou não pôde ser lida (ou o tempo não é finito): sem prova, tratado como recusa.
    Unavailable,
}

/// Ordem da camada a partir do tempo em ms da marca de liberação até o primeiro evento do S3 (`Err` = marca indisponível). Zero vale como ok.
pub fn order_from_time(t: Result<f32, ()>) -> Order {
    match t {
        Ok(ms) if ms.is_finite() && ms >= 0.0 => Order::Ok,
        Ok(ms) if ms.is_finite() => Order::Violation,
        _ => Order::Unavailable,
    }
}

#[allow(clippy::declare_interior_mutable_const)]
const ZERO: AtomicU64 = AtomicU64::new(0);

fn ns_from_ms(ms: f32) -> Option<u64> {
    if ms.is_finite() && ms >= 0.0 {
        Some((f64::from(ms) * 1e6).round() as u64)
    } else {
        None
    }
}

impl Counters {
    pub const fn new() -> Self {
        Counters {
            gpu_ns: [ZERO; N_STAGES],
            gap_ns: [ZERO; N_STAGES],
            launches: [ZERO; N_STAGES],
            layers: ZERO,
            layers_seen: ZERO,
            half_layers: ZERO,
            half_gpu_ns: [ZERO; N_STAGES],
            steps: ZERO,
            wall_ns: ZERO,
            span_ns: ZERO,
            descent_ns: ZERO,
            recorded: ZERO,
            resolved: ZERO,
            lost: ZERO,
            queue_held: ZERO,
            queue_released: ZERO,
            queue_failures: ZERO,
            queue_order_ok: ZERO,
            queue_order_violation: ZERO,
            queue_order_missing: ZERO,
        }
    }
    pub fn reset(&self) {
        for c in self.gpu_ns.iter().chain(self.gap_ns.iter()).chain(self.launches.iter()).chain(self.half_gpu_ns.iter()) {
            c.store(0, Ordering::SeqCst);
        }
        for c in [&self.layers, &self.layers_seen, &self.half_layers, &self.steps, &self.wall_ns, &self.span_ns, &self.descent_ns, &self.recorded, &self.resolved, &self.lost, &self.queue_held, &self.queue_released, &self.queue_failures, &self.queue_order_ok, &self.queue_order_violation, &self.queue_order_missing] {
            c.store(0, Ordering::SeqCst);
        }
    }
    pub fn snapshot(&self) -> Snapshot {
        let mut f = Snapshot {
            layers: self.layers.load(Ordering::SeqCst),
            layers_seen: self.layers_seen.load(Ordering::SeqCst),
            half_layers: self.half_layers.load(Ordering::SeqCst),
            steps: self.steps.load(Ordering::SeqCst),
            wall_ns: self.wall_ns.load(Ordering::SeqCst),
            span_ns: self.span_ns.load(Ordering::SeqCst),
            descent_ns: self.descent_ns.load(Ordering::SeqCst),
            recorded: self.recorded.load(Ordering::SeqCst),
            resolved: self.resolved.load(Ordering::SeqCst),
            lost: self.lost.load(Ordering::SeqCst),
            queue_held: self.queue_held.load(Ordering::SeqCst),
            queue_released: self.queue_released.load(Ordering::SeqCst),
            queue_failures: self.queue_failures.load(Ordering::SeqCst),
            queue_order_ok: self.queue_order_ok.load(Ordering::SeqCst),
            queue_order_violation: self.queue_order_violation.load(Ordering::SeqCst),
            queue_order_missing: self.queue_order_missing.load(Ordering::SeqCst),
            ..Snapshot::default()
        };
        for e in 0..N_STAGES {
            f.gpu_ns[e] = self.gpu_ns[e].load(Ordering::SeqCst);
            f.gap_ns[e] = self.gap_ns[e].load(Ordering::SeqCst);
            f.launches[e] = self.launches[e].load(Ordering::SeqCst);
            f.half_gpu_ns[e] = self.half_gpu_ns[e].load(Ordering::SeqCst);
        }
        f
    }
    /// Conta o resultado da conferência de ordem de UMA camada retida.
    pub fn count_order(&self, o: Order) {
        match o {
            Order::Ok => self.queue_order_ok.fetch_add(1, Ordering::SeqCst),
            Order::Violation => self.queue_order_violation.fetch_add(1, Ordering::SeqCst),
            Order::Unavailable => self.queue_order_missing.fetch_add(1, Ordering::SeqCst),
        };
    }
    fn lose(&self, n: u64) {
        self.lost.fetch_add(n, Ordering::SeqCst);
    }
    /// Fecha UMA camada: `reg[slot]` diz quais dos 22 eventos foram gravados (`2 e` = antes da etapa `e`, `2 e + 1` = depois); `el(a, b)` devolve o tempo em ms de `a` até `b`
    /// (um evento resolvido). Soma o `gpu` e a `folga` de cada etapa completa, o `span` (primeiro antes até último depois), a parede do trecho e a da descida. Nenhum erro aborta:
    /// o que não se leu vira `lost`.
    pub fn close_layer_with(&self, reg: &[bool; NEV], wall_ns: u64, descent_ns: u64, el: &mut dyn FnMut(usize, usize) -> Result<f32, ()>) -> [u64; N_STAGES] {
        let mut layer_gpu = [0u64; N_STAGES];
        let mut previous_end: Option<usize> = None;
        let mut first_start: Option<usize> = None;
        for e in 0..N_STAGES {
            let (i, f) = (2 * e, 2 * e + 1);
            match (reg[i], reg[f]) {
                (false, false) => {}
                (true, true) => {
                    self.recorded.fetch_add(2, Ordering::SeqCst);
                    match el(i, f).ok().and_then(ns_from_ms) {
                        Some(ns) => {
                            self.gpu_ns[e].fetch_add(ns, Ordering::SeqCst);
                            layer_gpu[e] = ns;
                            self.launches[e].fetch_add(1, Ordering::SeqCst);
                            self.resolved.fetch_add(2, Ordering::SeqCst);
                            if let Some(p) = previous_end {
                                match el(p, i).ok().and_then(ns_from_ms) {
                                    Some(g) => {
                                        self.gap_ns[e].fetch_add(g, Ordering::SeqCst);
                                    }
                                    None => self.lose(1),
                                }
                            }
                            first_start.get_or_insert(i);
                            previous_end = Some(f);
                        }
                        None => self.lose(2),
                    }
                }
                _ => {
                    self.recorded.fetch_add(1, Ordering::SeqCst);
                    self.lose(1);
                }
            }
        }
        if let (Some(a), Some(b)) = (first_start, previous_end) {
            match el(a, b).ok().and_then(ns_from_ms) {
                Some(s) => {
                    self.span_ns.fetch_add(s, Ordering::SeqCst);
                }
                None => self.lose(1),
            }
        }
        self.layers.fetch_add(1, Ordering::SeqCst);
        self.wall_ns.fetch_add(wall_ns, Ordering::SeqCst);
        self.descent_ns.fetch_add(descent_ns, Ordering::SeqCst);
        layer_gpu
    }
    /// Soma o `gpu` por etapa de UMA camada fechada no subconjunto do primeiro meio das camadas (verificação de representatividade).
    pub fn add_first_half(&self, layer_gpu: &[u64; N_STAGES]) {
        self.half_layers.fetch_add(1, Ordering::SeqCst);
        for (e, ns) in layer_gpu.iter().enumerate() {
            self.half_gpu_ns[e].fetch_add(*ns, Ordering::SeqCst);
        }
    }
}

/// O cronômetro liga com a chave `on` ou `queue`, com `LASTRO_ENCADEIA=on` e num passo de decode com logits.
pub fn enabled(decode_with_logits: bool, evt: EventProfileKey, chain_on: bool) -> bool {
    decode_with_logits && evt != EventProfileKey::Off && chain_on
}

/// Estado do passo numa thread.
struct Local {
    active: bool,
    /// Via `queue` (controle): segura a stream no início do S3 da camada.
    queue: bool,
    /// A retenção da camada foi tentada (uma tentativa por camada) e a stream está retida agora (falta soltar).
    tried: bool,
    held: bool,
    /// A retenção desta camada foi enfileirada (fica verdadeiro até `close_layer`, mesmo depois de soltar): a camada exige a conferência de ordem.
    held_in_layer: bool,
    /// A marca de liberação foi gravada na stream de controle nesta camada.
    mark_recorded: bool,
    reg: [bool; NEV],
    t_open: Option<Instant>,
    t_descent: Option<Instant>,
    descent_ns: u64,
    /// Amostragem: passo de amostragem do passo, índice do passo no pedido, próximo índice de camada, a camada atual é amostrada (grava eventos) e está no primeiro subconjunto.
    stride: u64,
    step_idx: u64,
    next_layer: u64,
    sampled: bool,
    first_half: bool,
}

impl Local {
    const fn new() -> Self {
        Local { active: false, queue: false, tried: false, held: false, held_in_layer: false, mark_recorded: false, reg: [false; NEV], t_open: None, t_descent: None, descent_ns: 0, stride: 1, step_idx: 0, next_layer: 0, sampled: true, first_half: false }
    }
}

/// Os 22 eventos da thread (criados na primeira gravação de um passo ativo).
struct Pool {
    ev: Vec<cuda_core::sys::CUevent>,
}

impl Drop for Pool {
    fn drop(&mut self) {
        // Deliberately destroys NOTHING (post-window fix, same policy as `cuda-core`, which never destroys its own streams): this destructor runs in a thread-local destructor, AFTER the
        // session `Device` released the primary context, and destroying events of a released context brings libcuda down (segfault, rc 139). The process is short and the context release reclaims them.
    }
}

impl Pool {
    fn new(s: &Arc<Stream>) -> Result<Pool, String> {
        s.device().bind_to_thread().map_err(|e| format!("bind_to_thread: {e:?}"))?;
        Ok(Pool { ev: build_pool(&mut RealOps, NEV)? })
    }
}

/// The only place where CUDA objects are destroyed or freed: the two ROLLBACK functions below (`rollback_pool`, `rollback_hold`), called from a constructor that failed halfway, with the context
/// still alive. Nothing is ever destroyed or freed from a `Drop` (see the destructors): those run after the context release.
trait RawOps {
    fn alloc_host(&mut self) -> Result<*mut std::os::raw::c_void, String>;
    fn device_pointer(&mut self, host: *mut std::os::raw::c_void) -> Result<cuda_core::sys::CUdeviceptr, String>;
    fn create_stream(&mut self) -> Result<cuda_core::sys::CUstream, String>;
    fn create_event(&mut self) -> Result<cuda_core::sys::CUevent, String>;
    fn free_host(&mut self, host: *mut std::os::raw::c_void);
    fn destroy_event(&mut self, e: cuda_core::sys::CUevent);
}

/// The real CUDA driver calls behind [`RawOps`].
struct RealOps;

impl RawOps for RealOps {
    /// Aloca a palavra mapeada. NÃO consulta o atributo da API v1 (obsoleta, desligada por padrão: vale 0 nesta máquina mesmo com a v2 funcionando); o suporte é o sucesso da alocação, do ponteiro e do
    /// próprio `cuStreamWaitValue32_v2` (um `CUDA_ERROR_NOT_SUPPORTED` conta `queue_failures`). Qualquer falha é erro (a via falha FECHADA).
    fn alloc_host(&mut self) -> Result<*mut std::os::raw::c_void, String> {
        let mut p: *mut std::os::raw::c_void = std::ptr::null_mut();
        // SAFETY: `p` é um ponteiro de saída válido; 4 bytes de memória pinned mapeada no device.
        let r = unsafe { cuda_core::sys::cuMemHostAlloc(&mut p, 4, cuda_core::sys::CU_MEMHOSTALLOC_DEVICEMAP) };
        if r != cuda_core::sys::cudaError_enum_CUDA_SUCCESS || p.is_null() {
            return Err(format!("cuMemHostAlloc -> CUDA code {}", r as u32));
        }
        Ok(p)
    }

    fn device_pointer(&mut self, host: *mut std::os::raw::c_void) -> Result<cuda_core::sys::CUdeviceptr, String> {
        let mut d: cuda_core::sys::CUdeviceptr = 0;
        // SAFETY: `host` acabou de ser alocada com `DEVICEMAP`; `d` é de saída válida.
        let r = unsafe { cuda_core::sys::cuMemHostGetDevicePointer_v2(&mut d, host, 0) };
        if r != cuda_core::sys::cudaError_enum_CUDA_SUCCESS || d == 0 {
            return Err(format!("cuMemHostGetDevicePointer -> CUDA code {}", r as u32));
        }
        Ok(d)
    }

    fn create_stream(&mut self) -> Result<cuda_core::sys::CUstream, String> {
        let mut st: cuda_core::sys::CUstream = std::ptr::null_mut();
        // SAFETY: `st` é um ponteiro de saída válido; flag NON_BLOCKING = sem sincronização implícita com a stream 0.
        let r = unsafe { cuda_core::sys::cuStreamCreate(&mut st, cuda_core::sys::CUstream_flags_enum_CU_STREAM_NON_BLOCKING as _) };
        if r != cuda_core::sys::cudaError_enum_CUDA_SUCCESS {
            return Err(format!("cuStreamCreate -> CUDA code {}", r as u32));
        }
        Ok(st)
    }

    fn create_event(&mut self) -> Result<cuda_core::sys::CUevent, String> {
        let mut e: cuda_core::sys::CUevent = std::ptr::null_mut();
        // SAFETY: `e` é um ponteiro de saída válido; flags 0 = CU_EVENT_DEFAULT (com cronometragem).
        let r = unsafe { cuda_core::sys::cuEventCreate(&mut e, 0) };
        if r != cuda_core::sys::cudaError_enum_CUDA_SUCCESS {
            return Err(format!("cuEventCreate -> CUDA code {}", r as u32));
        }
        Ok(e)
    }

    fn free_host(&mut self, host: *mut std::os::raw::c_void) {
        // SAFETY: only reached from a rollback, with the context alive, for memory allocated by `cuMemHostAlloc` and not yet freed.
        unsafe { cuda_core::sys::cuMemFreeHost(host) };
    }

    fn destroy_event(&mut self, e: cuda_core::sys::CUevent) {
        // SAFETY: only reached from a rollback, with the context alive, for an event created by `cuEventCreate` and not yet destroyed.
        unsafe { cuda_core::sys::cuEventDestroy_v2(e) };
    }
}

/// Creates the `n` pool events; if one fails, rolls back (destroys once) the ones already created, so repeated attempts never accumulate handles.
fn build_pool<O: RawOps>(o: &mut O, n: usize) -> Result<Vec<cuda_core::sys::CUevent>, String> {
    let mut ev = Vec::with_capacity(n);
    for _ in 0..n {
        match o.create_event() {
            Ok(e) => ev.push(e),
            Err(m) => {
                rollback_pool(o, &mut ev);
                return Err(m);
            }
        }
    }
    Ok(ev)
}

/// Rollback of a half-built pool (constructor failure, context alive): destroys each created event exactly once.
fn rollback_pool<O: RawOps>(o: &mut O, ev: &mut Vec<cuda_core::sys::CUevent>) {
    for e in ev.drain(..) {
        o.destroy_event(e);
    }
}

/// Builds the hold word step by step: mapped host word, device pointer, mark event, and the control STREAM LAST (so no failure path ever has a stream to destroy: no stream destroy exists in production).
/// A failure rolls back what was already acquired, once.
fn build_hold<O: RawOps>(o: &mut O) -> Result<HoldWord, String> {
    let host = o.alloc_host()?;
    let dev = match o.device_pointer(host) {
        Ok(d) => d,
        Err(m) => {
            rollback_hold(o, host, std::ptr::null_mut());
            return Err(m);
        }
    };
    let mark = match o.create_event() {
        Ok(e) => e,
        Err(m) => {
            rollback_hold(o, host, std::ptr::null_mut());
            return Err(m);
        }
    };
    let ctl = match o.create_stream() {
        Ok(st) => st,
        Err(m) => {
            rollback_hold(o, host, mark);
            return Err(m);
        }
    };
    Ok(HoldWord { host: host.cast(), dev, ctl, mark })
}

/// Rollback of a half-built hold word (constructor failure, context alive): destroys the mark event (if created, and never recorded), then frees the host word; each handle exactly once. The control stream is the LAST
/// acquisition, so when it fails there is nothing of it to return, and a stream is never destroyed.
fn rollback_hold<O: RawOps>(o: &mut O, host: *mut std::os::raw::c_void, mark: cuda_core::sys::CUevent) {
    if !mark.is_null() {
        o.destroy_event(mark);
    }
    if !host.is_null() {
        o.free_host(host);
    }
}

/// A palavra de host mapeada (pinned, `DEVICEMAP`) que segura a stream da via `queue`: `cuStreamWaitValue32(stream, dev, 1, GEQ)`; o host escreve 1 para soltar.
/// Mais a stream de CONTROLE (não bloqueante, ociosa) e o evento da marca: quem SOLTA a barreira é sempre o HOST (escreve 1 na palavra); a stream de controle só grava a marca de tempo, que o host confirma
/// com `cuEventQuery` (prazo curto) ANTES de escrever 1.
struct HoldWord {
    host: *mut u32,
    dev: cuda_core::sys::CUdeviceptr,
    ctl: cuda_core::sys::CUstream,
    mark: cuda_core::sys::CUevent,
}

impl Drop for HoldWord {
    fn drop(&mut self) {
        // Deliberately destroys and frees NOTHING (post-window fix): the control stream, the mark event and the mapped word are leaked on purpose. This destructor runs in a thread-local destructor,
        // AFTER the session `Device` released the primary context, and destroying or freeing the stream, event or pinned memory of a released context brings libcuda down (segfault,
        // rc 139), as `cuda-core` documents: it never destroys its own streams, and it records libcuda segfaults on a concurrent stream destroy and on reusing a stream after teardown. The process is short and the context release reclaims them. The host write of 1 that releases the hold is NOT done here: it is done by
        // `release_hold` and the `ReleaseGuard`, while the mapped word is still alive.
    }
}

impl HoldWord {
    /// Builds the word (see [`build_hold`]); any failure is an error (the lane fails CLOSED) and leaves nothing acquired.
    fn new(s: &Arc<Stream>) -> Result<HoldWord, String> {
        s.device().bind_to_thread().map_err(|e| format!("bind_to_thread: {e:?}"))?;
        build_hold(&mut RealOps)
    }

    /// Grava a marca de tempo na stream de CONTROLE (ociosa, sem relação com a stream do S3). Devolve `false` se o comando falhar.
    fn record_mark(&self) -> bool {
        // SAFETY: `mark` e `ctl` são do mesmo contexto e vivem enquanto `self` vive.
        unsafe { cuda_core::sys::cuEventRecord(self.mark, self.ctl) == cuda_core::sys::cudaError_enum_CUDA_SUCCESS }
    }

    /// Consulta (sem bloquear) se a marca já completou.
    fn query_mark(&self) -> MarkQuery {
        // SAFETY: `mark` é um evento válido desta thread.
        let r = unsafe { cuda_core::sys::cuEventQuery(self.mark) };
        if r == cuda_core::sys::cudaError_enum_CUDA_SUCCESS {
            MarkQuery::Done
        } else if r == cuda_core::sys::cudaError_enum_CUDA_ERROR_NOT_READY {
            MarkQuery::NotReady
        } else {
            MarkQuery::Failed
        }
    }

    fn write(&self, v: u32) {
        // SAFETY: `host` aponta para 4 bytes pinned vivos enquanto `self` vive; escrita volátil porque a GPU lê a palavra por fora do modelo de memória do Rust.
        unsafe { std::ptr::write_volatile(self.host, v) };
        std::sync::atomic::fence(Ordering::SeqCst);
    }
}

/// Estado da retenção da thread: ainda não criada, pronta ou que falhou (nunca se tenta de novo: a via vira SEM PROVA).
enum HoldState {
    Unset,
    Ready(HoldWord),
    Failed,
}

static GLOBAL: Counters = Counters::new();

thread_local! {
    static LOCAL: RefCell<Local> = const { RefCell::new(Local::new()) };
    static POOL: RefCell<Option<Pool>> = const { RefCell::new(None) };
    static HOLD: RefCell<HoldState> = const { RefCell::new(HoldState::Unset) };
}

/// Resultado da consulta (sem bloquear) da marca de liberação.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MarkQuery {
    Done,
    NotReady,
    Failed,
}

/// Prazo (fixado no CRITERIO) para a marca de liberação completar: 50 ms por camada. Estourou = a marca fica indisponível (a camada é SEM PROVA), e a palavra é liberada mesmo assim.
pub const MARK_DEADLINE: Duration = Duration::from_millis(50);

/// Consulta a marca (ou o evento) até o veredito, com o PRAZO medido pelo relógio `now` (leitura monótona). Regra de fronteira fixada no CRITERIO, INCLUSIVA: o relógio é lido DEPOIS de cada
/// consulta e um `Done` só vale se o tempo decorrido desde o início é `<= prazo` (um `Done` observado depois do prazo é recusado, mesmo que o evento tenha completado); `NotReady` desiste
/// quando o decorrido chega a `>= prazo`; `Failed` desiste na hora. Devolve `true` só para um `Done` dentro do prazo.
pub fn poll_within_deadline(query: &mut dyn FnMut() -> MarkQuery, now: &mut dyn FnMut() -> Duration, deadline: Duration) -> bool {
    let t0 = now();
    loop {
        let answer = query();
        let elapsed = now().saturating_sub(t0);
        match answer {
            MarkQuery::Done => return elapsed <= deadline,
            MarkQuery::Failed => return false,
            MarkQuery::NotReady => {
                if elapsed >= deadline {
                    return false;
                }
                std::hint::spin_loop();
            }
        }
    }
}

/// A sequência de liberação do caminho normal da via `queue`, na ordem fixa: (1) grava a marca na stream de controle; (2) consulta a marca com `cuEventQuery` até completar DENTRO do prazo
/// ([`poll_within_deadline`], relógio injetável); (3) o HOST escreve 1 na palavra, EXATAMENTE UMA VEZ, em TODO resultado (sucesso, falha de gravação, falha de consulta, prazo esgotado, `Done`
/// tardio), antes de qualquer espera da stream. Devolve `true` só se a consulta confirmou a conclusão da marca dentro do prazo (só então a marca vale como evidência causal: o primeiro evento
/// do S3 só pode rodar depois da escrita do host, que é depois da marca).
pub fn release_sequence(record: &mut dyn FnMut() -> bool, query: &mut dyn FnMut() -> MarkQuery, write1: &mut dyn FnMut(), now: &mut dyn FnMut() -> Duration, deadline: Duration) -> bool {
    let mut confirmed = false;
    if record() {
        confirmed = poll_within_deadline(query, now, deadline);
    }
    write1();
    confirmed
}

/// Solta a stream retida e conta a liberação. `with_mark` = caminho normal (`descent_start`): [`release_sequence`] (marca confirmada e depois o host escreve 1). Sem `with_mark` (erro, unwind,
/// recomeço, fim do passo) o host escreve 1 DIRETO, sem nenhum comando CUDA, antes de qualquer espera. Idempotente. Não espera nada.
fn release_hold(l: &mut Local, g: &Counters, with_mark: bool) {
    if l.held {
        l.held = false;
        let origin = Instant::now();
        let marked = HOLD.with(|r| match &*r.borrow() {
            HoldState::Ready(ret) => {
                if with_mark {
                    release_sequence(&mut || ret.record_mark(), &mut || ret.query_mark(), &mut || ret.write(1), &mut || origin.elapsed(), MARK_DEADLINE)
                } else {
                    ret.write(1);
                    false
                }
            }
            _ => false,
        });
        l.mark_recorded = marked;
        g.queue_released.fetch_add(1, Ordering::SeqCst);
    }
}

/// Segura a stream no início do S3 da camada (via `queue`): zera a palavra e enfileira a espera do valor 1. Uma tentativa por camada; falha conta `queue_failures` e o passo segue
/// sem retenção (o analisador declara a janela sem prova).
fn hold(l: &mut Local, s: &Arc<Stream>) {
    if !l.queue || l.tried {
        return;
    }
    l.tried = true;
    let r = HOLD.with(|r| {
        let mut r = r.borrow_mut();
        if matches!(&*r, HoldState::Unset) {
            *r = match HoldWord::new(s) {
                Ok(x) => HoldState::Ready(x),
                Err(_) => HoldState::Failed,
            };
        }
        match &*r {
            HoldState::Ready(ret) => {
                // a palavra anterior já foi consumida: a camada passada só terminou depois da espera da stream (fecha), e o erro espera em `fecha_segmento`
                ret.write(0);
                // SAFETY: `dev` é o ponteiro de device da palavra mapeada; `cu_stream()` é a stream do lançamento; GEQ 1 = espera o host escrever 1.
                let c = unsafe { cuda_core::sys::cuStreamWaitValue32_v2(s.cu_stream(), ret.dev, 1, cuda_core::sys::CUstreamWaitValue_flags_enum_CU_STREAM_WAIT_VALUE_GEQ as u32) };
                if c == cuda_core::sys::cudaError_enum_CUDA_SUCCESS {
                    Ok(())
                } else {
                    // a espera não foi enfileirada: deixa a palavra em 1 para que nada dependa dela
                    ret.write(1);
                    Err(())
                }
            }
            _ => Err(()),
        }
    });
    match r {
        Ok(()) => {
            l.held = true;
            l.held_in_layer = true;
            GLOBAL.queue_held.fetch_add(1, Ordering::SeqCst);
        }
        Err(()) => {
            GLOBAL.queue_failures.fetch_add(1, Ordering::SeqCst);
        }
    }
}

/// Zera os contadores do processo (o harness zera antes de cada pedido).
pub fn reset() {
    GLOBAL.reset();
}

/// Os contadores do processo agora.
pub fn take() -> Snapshot {
    GLOBAL.snapshot()
}

/// Início de um passo do modelo (UMA leitura da chave por passo, em `ModeloGpu::token`). `decode_with_logits` = passo de decode com logits. Liga só com a chave `on`,
/// `LASTRO_ENCADEIA=on` e decode com logits; senão fica desligado. Chave inválida (qualquer das duas) num passo de decode é erro.
pub fn begin_step(decode_with_logits: bool) -> Result<(), String> {
    let (active, queue, stride_now) = if decode_with_logits {
        let k = key()?;
        let on = enabled(decode_with_logits, k, crate::encadeia::chave()? == crate::encadeia::ChaveEncadeia::On);
        // o passo de amostragem só é lido (e só pode dar erro) com a chave de eventos ligada: sem ela nada muda
        (on, k == EventProfileKey::Queue, if on { stride()? } else { 1 })
    } else {
        (false, false, 1)
    };
    // o índice do passo de decode no pedido = passos já concluídos desde o último `reset` (rotaciona a amostragem)
    let step_idx = GLOBAL.steps.load(Ordering::SeqCst);
    LOCAL.with(|l| {
        let mut l = l.borrow_mut();
        release_hold(&mut l, &GLOBAL, false);
        *l = Local { active, queue: active && queue, stride: stride_now, step_idx, ..Local::new() };
    });
    Ok(())
}

/// SÓ TESTE (harness de GPU que dispensa o modelo): liga o passo ativo na thread, com ou sem a via `queue`, sem ler chave nem `LASTRO_ENCADEIA`.
pub fn begin_step_test_only(queue: bool) {
    LOCAL.with(|l| {
        let mut l = l.borrow_mut();
        release_hold(&mut l, &GLOBAL, false);
        *l = Local { active: true, queue, ..Local::new() };
    });
}

/// Fim do passo (`ok` = terminou sem erro): conta o passo e apaga o estado.
pub fn end_step(ok: bool) {
    end_step_with(&GLOBAL, ok);
}

fn end_step_with(g: &Counters, ok: bool) {
    LOCAL.with(|l| {
        let mut l = l.borrow_mut();
        if l.active && ok {
            g.steps.fetch_add(1, Ordering::SeqCst);
        }
        release_hold(&mut l, g, false);
        *l = Local::new();
    });
}

/// Abre o trecho S3 de uma camada (parede do host). Sem passo ativo não faz nada.
pub fn open_layer() {
    LOCAL.with(|l| open_layer_with(&mut l.borrow_mut(), &GLOBAL));
}

/// O corpo de [`open_layer`] sobre um estado e contadores dados (testável sem GPU). A camada é amostrada se `(índice da camada + índice do passo) % passo == 0`; a NÃO amostrada fica sem `t_open`
/// (nenhum evento, retenção, marca nem relógio do host: `record` e `close_layer` saem logo e `descent_start`/`descent_end` não fazem nada).
fn open_layer_with(l: &mut Local, g: &Counters) {
    if l.active {
        release_hold(l, g, false);
        let idx = l.next_layer;
        let sampled = is_sampled(idx, l.step_idx, l.stride);
        g.layers_seen.fetch_add(1, Ordering::SeqCst);
        *l = Local { active: true, queue: l.queue, stride: l.stride, step_idx: l.step_idx, next_layer: idx + 1, sampled, first_half: idx < FIRST_HALF_LAYERS, t_open: if sampled { Some(Instant::now()) } else { None }, ..Local::new() };
    }
}

/// Grava o evento `slot` na stream (antes ou depois de uma etapa). Falha vira `lost`.
fn record(s: &Arc<Stream>, slot: usize) {
    LOCAL.with(|l| {
        let mut l = l.borrow_mut();
        if !l.active || l.t_open.is_none() {
            return;
        }
        // via `queue`: a espera entra na stream ANTES do primeiro evento da camada (e portanto antes de todos os kernels do S3)
        hold(&mut l, s);
        let r = POOL.with(|p| {
            let mut p = p.borrow_mut();
            if p.is_none() {
                *p = Some(Pool::new(s)?);
            }
            let ev = p.as_ref().map(|p| p.ev[slot]).ok_or_else(|| "sem pool".to_string())?;
            // SAFETY: `ev` é um evento criado nesta thread no contexto da stream; `cu_stream()` é a stream do lançamento.
            let r = unsafe { cuda_core::sys::cuEventRecord(ev, s.cu_stream()) };
            if r == cuda_core::sys::cudaError_enum_CUDA_SUCCESS {
                Ok(())
            } else {
                Err(format!("cuEventRecord -> CUDA code {}", r as u32))
            }
        });
        match r {
            Ok(()) => l.reg[slot] = true,
            Err(_) => GLOBAL.lose(1),
        }
    });
}

/// Evento ANTES do lançamento da etapa `e` (na mesma stream, sem espera).
pub fn before(s: &Arc<Stream>, e: Stage) {
    record(s, slot_before(e));
}

/// Evento DEPOIS do lançamento da etapa `e` (na mesma stream, sem espera).
pub fn after(s: &Arc<Stream>, e: Stage) {
    record(s, slot_after(e));
}

/// Posição (entre os 22 eventos) do evento ANTES da etapa `e`.
const fn slot_before(e: Stage) -> usize {
    2 * e as usize
}

/// Posição (entre os 22 eventos) do evento DEPOIS da etapa `e`.
const fn slot_after(e: Stage) -> usize {
    2 * e as usize + 1
}

/// Começa a cronometrar a descida (host). Sem passo ativo não faz nada.
pub fn descent_start() {
    LOCAL.with(|l| {
        let mut l = l.borrow_mut();
        if l.active && l.sampled {
            // via `queue`: a fila do S3 está inteira enfileirada; marca confirmada e HOST solta ANTES de `baixa_varias` (que espera a stream), então nunca há impasse
            release_hold(&mut l, &GLOBAL, true);
            l.t_descent = Some(Instant::now());
        }
    });
}

/// Solta a stream retida da via `queue` (idempotente; sem passo ativo ou sem retenção não faz nada). Fica numa linha de marca em `moe_gpu.rs` ANTES de `fecha_segmento`:
/// o caminho de erro (um `?` entre `open_layer` e `descent_start`) liberaria a GPU antes de esperar a stream, sem impasse.
pub fn release() {
    LOCAL.with(|l| release_hold(&mut l.borrow_mut(), &GLOBAL, false));
}

/// SÓ TESTE (harness de GPU): abre a barreira da retenção pelo HOST, sem a marca de liberação (simula uma liberação precoce, antes da liberação marcada de `descent_start`). Sem retenção não faz nada.
pub fn open_early_test_only() {
    LOCAL.with(|l| {
        if l.borrow().held {
            HOLD.with(|r| {
                if let HoldState::Ready(ret) = &*r.borrow() {
                    ret.write(1);
                }
            });
        }
    });
}

/// SÓ TESTE (harness de GPU): consulta, com prazo, se o PRIMEIRO evento do S3 da camada (o primeiro gravado) já completou na GPU. Serve para provar que, na liberação precoce, a GPU já
/// rodou o primeiro evento antes da última submissão do S3. `false` = não completou no prazo (o harness registra falha de preparação) ou não há evento.
pub fn first_event_done_test_only(deadline: Duration) -> bool {
    let first = LOCAL.with(|l| (0..N_STAGES).map(|e| 2 * e).find(|&i| l.borrow().reg[i]));
    let Some(a) = first else { return false };
    POOL.with(|p| {
        let p = p.borrow();
        let Some(pool) = p.as_ref() else { return false };
        let origin = Instant::now();
        poll_within_deadline(
            &mut || {
                // SAFETY: `ev[a]` é um evento do pool desta thread, já gravado (`reg`).
                let r = unsafe { cuda_core::sys::cuEventQuery(pool.ev[a]) };
                if r == cuda_core::sys::cudaError_enum_CUDA_SUCCESS {
                    MarkQuery::Done
                } else if r == cuda_core::sys::cudaError_enum_CUDA_ERROR_NOT_READY {
                    MarkQuery::NotReady
                } else {
                    MarkQuery::Failed
                }
            },
            &mut || origin.elapsed(),
            deadline,
        )
    })
}

/// Guarda de liberação: o destrutor solta a retenção da via `queue` (idempotente). Declarada em `moe_gpu.rs` DEPOIS de `pend` e antes do segmento, para soltar ANTES de `Pendencia::drop`
/// (que espera a stream) também num desenrolamento por panic.
pub struct ReleaseGuard<F: FnMut()> {
    release_hold: F,
}

impl<F: FnMut()> ReleaseGuard<F> {
    pub fn new(release_hold: F) -> Self {
        ReleaseGuard { release_hold }
    }
}

impl<F: FnMut()> Drop for ReleaseGuard<F> {
    fn drop(&mut self) {
        (self.release_hold)();
    }
}

/// A guarda de produção: solta pela mesma [`release`].
pub fn release_guard() -> ReleaseGuard<fn()> {
    ReleaseGuard::new(release as fn())
}

/// Termina a cronometragem da descida (host).
pub fn descent_end() {
    LOCAL.with(|l| {
        let mut l = l.borrow_mut();
        if l.active && l.sampled {
            if let Some(t) = l.t_descent.take() {
                l.descent_ns += Instant::now().saturating_duration_since(t).as_nanos().min(u128::from(u64::MAX)) as u64;
            }
        }
    });
}

/// Fecha o trecho S3 da camada, DEPOIS da espera da stream: lê os eventos (todos resolvidos), soma nos contadores e apaga o estado da camada. Sem passo ativo não faz nada.
pub fn close_layer() {
    LOCAL.with(|l| {
        let mut l = l.borrow_mut();
        if !l.active {
            return;
        }
        release_hold(&mut l, &GLOBAL, false);
        let Some(t0) = l.t_open.take() else { return };
        let wall = Instant::now().saturating_duration_since(t0).as_nanos().min(u128::from(u64::MAX)) as u64;
        let reg = l.reg;
        let (held_layer, marked) = (l.held_in_layer, l.mark_recorded);
        POOL.with(|p| {
            let p = p.borrow();
            let mut el = |a: usize, b: usize| -> Result<f32, ()> {
                let p = p.as_ref().ok_or(())?;
                let mut ms: f32 = 0.0;
                // SAFETY: `ms` é um f32 de saída válido; os dois eventos são do pool desta thread e já foram gravados (`reg`); a stream já foi esperada.
                let r = unsafe { cuda_core::sys::cu_event_elapsed_time(&mut ms, p.ev[a], p.ev[b]) };
                if r == cuda_core::sys::cudaError_enum_CUDA_SUCCESS {
                    Ok(ms)
                } else {
                    Err(())
                }
            };
            let layer_gpu = GLOBAL.close_layer_with(&reg, wall, l.descent_ns, &mut el);
            if l.first_half {
                GLOBAL.add_first_half(&layer_gpu);
            }
            // via `queue`: evidência CAUSAL de que a retenção segurou a GPU: o primeiro evento do S3 não pode anteceder a marca de liberação (gravada e confirmada na stream de controle antes de o HOST soltar a barreira);
            // marca ausente, evento ausente ou tempo ilegível = indisponível. Só camadas retidas leem a marca: as outras vias não ganham nenhum comando CUDA.
            if held_layer {
                let first = (0..N_STAGES).map(|e| 2 * e).find(|&i| reg[i]);
                let elapsed = match (marked, first, p.as_ref()) {
                    (true, Some(a), Some(pool)) => HOLD.with(|r| match &*r.borrow() {
                        HoldState::Ready(ret) => {
                            let mut ms: f32 = 0.0;
                            // SAFETY: `ms` é um f32 de saída válido; a marca (stream de controle) e o primeiro evento do S3 já foram gravados e resolvidos (a stream foi esperada).
                            let c = unsafe { cuda_core::sys::cu_event_elapsed_time(&mut ms, ret.mark, pool.ev[a]) };
                            if c == cuda_core::sys::cudaError_enum_CUDA_SUCCESS {
                                Ok(ms)
                            } else {
                                Err(())
                            }
                        }
                        _ => Err(()),
                    }),
                    _ => Err(()),
                };
                GLOBAL.count_order(order_from_time(elapsed));
            }
        });
        l.held_in_layer = false;
        l.mark_recorded = false;
        l.reg = [false; NEV];
        l.descent_ns = 0;
        l.t_descent = None;
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_key_is_off_by_default_only_the_exact_text_counts_and_an_invalid_value_is_an_error() {
        assert_eq!(key_from_text(None), Ok(EventProfileKey::Off));
        assert_eq!(key_from_text(Some("off")), Ok(EventProfileKey::Off));
        assert_eq!(key_from_text(Some("on")), Ok(EventProfileKey::On));
        assert_eq!(key_from_text(Some("queue")), Ok(EventProfileKey::Queue));
        for bad in ["", "ON", "On", "ref", "1", "true", " on", "on ", "off\n", "sim", "ligado", "evt", "FILA", "Fila", "fila ", " fila", "fila\n", "cheia", "fila_cheia"] {
            let e = key_from_text(Some(bad)).unwrap_err();
            assert!(e.contains("LASTRO_EVENT_PROFILE invalid"), "{bad:?}: {e}");
        }
        assert_eq!((EventProfileKey::Off.name(), EventProfileKey::On.name(), EventProfileKey::Queue.name()), ("off", "on", "queue"));
        for c in [EventProfileKey::Off, EventProfileKey::On, EventProfileKey::Queue] {
            assert_eq!(key_from_text(Some(c.name())), Ok(c), "the name of each key reads back as itself");
            assert_eq!(decode(code(c)), Some(c));
        }
        assert_eq!((code(EventProfileKey::Off), code(EventProfileKey::On), code(EventProfileKey::Queue)), (E_OFF, E_ON, E_QUEUE));
        let e = key_from_text(Some("x")).unwrap_err();
        assert!(e.contains("off, on or queue"), "{e}");
    }

    #[test]
    fn resolve_publishes_once_and_the_environment_only_counts_on_the_first_read() {
        let c = AtomicU8::new(E_UNSET);
        assert_eq!(resolve(&c, || Ok(EventProfileKey::On)), Ok(EventProfileKey::On));
        assert_eq!(resolve(&c, || panic!("must not read the environment again")), Ok(EventProfileKey::On));
        let e = AtomicU8::new(E_UNSET);
        assert_eq!(resolve(&e, || { e.store(E_OFF, Ordering::SeqCst); Ok(EventProfileKey::On) }), Ok(EventProfileKey::Off));
        assert_eq!(e.load(Ordering::SeqCst), E_OFF);
        let d = AtomicU8::new(E_UNSET);
        assert!(resolve(&d, || Err("ruim".into())).is_err());
        assert_eq!(d.load(Ordering::SeqCst), E_UNSET);
        assert!(decode(7).is_none() && decode(E_UNSET).is_none());
    }

    #[test]
    fn turns_on_only_with_key_on_chain_on_and_decode_with_logits() {
        use EventProfileKey::{Off, Queue, On};
        for (decode_flag, evt, chain_flag, expected) in [
            (true, On, true, true),
            (true, Queue, true, true),
            (false, Queue, true, false),
            (true, Queue, false, false),
            (false, On, true, false),
            (true, Off, true, false),
            (true, On, false, false),
            (false, Off, false, false),
        ] {
            assert_eq!(enabled(decode_flag, evt, chain_flag), expected, "{decode_flag} {evt:?} {chain_flag}");
        }
    }

    #[test]
    fn stage_table_has_eleven_unique_names_in_enum_order() {
        assert_eq!(STAGE_NAMES.len(), N_STAGES);
        let mut u = STAGE_NAMES.to_vec();
        u.sort();
        u.dedup();
        assert_eq!(u.len(), N_STAGES);
        assert_eq!((Stage::ExpGateUp as usize, Stage::ExpAcc as usize, Stage::ShGate as usize, Stage::ShRouterMul as usize, Stage::Sum as usize), (0, 3, 4, 9, 10));
        assert_eq!((Stage::ExpGateUp.name(), Stage::Sum.name()), ("exp_gate_up", "sum"));
        assert_eq!(NEV, 22);
    }

    /// Linha do tempo simulada em ns, com a física REAL de uma stream: `before(k)` e `after(k-1)` são linhas ADJACENTES (a folga entre eles é só o custo de gravar o evento, `record_cost`),
    /// e o que o host leva entre gravar o `before` e lançar o kernel (`wait[e]`) cai DENTRO de `before -> fim`, junto com a duração `dur[e]` do kernel.
    fn timeline(dur: [u64; N_STAGES], wait: [u64; N_STAGES], record_cost: u64) -> [u64; NEV] {
        let mut t = [0u64; NEV];
        let mut now_ns = 1_000u64;
        for e in 0..N_STAGES {
            now_ns += record_cost;
            t[2 * e] = now_ns;
            now_ns += wait[e] + dur[e];
            t[2 * e + 1] = now_ns;
        }
        t
    }

    fn all_set() -> [bool; NEV] {
        [true; NEV]
    }

    fn clock(t: [u64; NEV]) -> impl FnMut(usize, usize) -> Result<f32, ()> {
        move |a, b| Ok((t[b] as f64 - t[a] as f64) as f32 / 1e6)
    }

    #[test]
    fn complete_layer_sums_gpu_and_gap_per_stage_and_the_span_closes_with_the_sum() {
        let c = Counters::new();
        let dur = [10_000, 2_000, 12_000, 3_000, 8_000, 8_000, 2_000, 6_000, 4_000, 2_000, 3_000];
        let wait = [9_000, 5_000, 6_000, 4_000, 7_000, 6_000, 5_000, 6_000, 5_000, 4_000, 3_000];
        let t = timeline(dur, wait, 0);
        c.close_layer_with(&all_set(), 150_000, 20_000, &mut clock(t));
        let f = c.snapshot();
        // `gpu` = kernel + o que o host levou entre o `before` e o lançamento; a folga é só o custo de gravar o evento (0 aqui): NÃO mede a GPU parada esperando lançamento
        let mut expected_gpu = dur;
        for e in 0..N_STAGES {
            expected_gpu[e] += wait[e];
        }
        assert_eq!(f.gpu_ns, expected_gpu);
        assert_eq!(f.gap_ns, [0; N_STAGES]);
        assert_eq!(f.launches, [1; N_STAGES]);
        assert_eq!((f.layers, f.steps, f.wall_ns, f.descent_ns), (1, 0, 150_000, 20_000));
        assert_eq!((f.recorded, f.resolved, f.lost), (22, 22, 0));
        // span = soma das durações + soma das folgas (sem a folga antes do primeiro kernel)
        assert_eq!(f.span_ns, f.sum_gpu_ns() + f.sum_gap_ns());
        // com um custo de gravar evento de 700 ns, a folga das etapas 1 a 10 é 700 e a da primeira é 0; o span continua igual à soma
        let g1 = Counters::new();
        g1.close_layer_with(&all_set(), 1, 1, &mut clock(timeline(dur, wait, 700)));
        let h = g1.snapshot();
        assert_eq!((h.gap_ns[0], h.gap_ns[1], h.gap_ns[10]), (0, 700, 700));
        assert_eq!(h.span_ns, h.sum_gpu_ns() + h.sum_gap_ns());
        assert_eq!(h.gpu_ns, expected_gpu, "the cost of recording the event does not enter the kernel gpu");
        // acumula em várias camadas e zera
        c.close_layer_with(&all_set(), 150_000, 20_000, &mut clock(t));
        let g = c.snapshot();
        assert_eq!((g.layers, g.launches, g.recorded, g.resolved), (2, [2; N_STAGES], 44, 44));
        assert_eq!(g.span_ns, 2 * f.span_ns);
        c.reset();
        assert_eq!(c.snapshot(), Snapshot::default());
    }

    #[test]
    fn an_unreadable_event_becomes_lost_and_the_stage_does_not_count() {
        let c = Counters::new();
        let t = timeline([1000; N_STAGES], [500; N_STAGES], 0);
        let mut base = clock(t);
        // o intervalo da etapa 3 (eventos 6 e 7) falha
        c.close_layer_with(&all_set(), 1, 1, &mut |a, b| if (a, b) == (6, 7) { Err(()) } else { base(a, b) });
        let f = c.snapshot();
        assert_eq!(f.launches[3], 0);
        assert_eq!(f.gpu_ns[3], 0);
        assert_eq!((f.recorded, f.resolved, f.lost), (22, 20, 2));
        // a folga que falha vira perdido (o gap da etapa 5 é o intervalo fim da 4 -> ini da 5 = eventos 9 e 10)
        let c = Counters::new();
        let mut base = clock(t);
        c.close_layer_with(&all_set(), 1, 1, &mut |a, b| if (a, b) == (9, 10) { Err(()) } else { base(a, b) });
        let f = c.snapshot();
        assert_eq!((f.launches[5], f.gap_ns[5], f.recorded, f.resolved, f.lost), (1, 0, 22, 22, 1));
        // o span que falha vira perdido
        let c = Counters::new();
        let mut base = clock(t);
        c.close_layer_with(&all_set(), 1, 1, &mut |a, b| if (a, b) == (0, 21) { Err(()) } else { base(a, b) });
        let f = c.snapshot();
        assert_eq!((f.span_ns, f.lost), (0, 1));
    }

    #[test]
    fn an_unpaired_event_and_a_negative_or_non_finite_interval_are_lost() {
        let t = timeline([1000; N_STAGES], [500; N_STAGES], 0);
        let c = Counters::new();
        let mut reg = all_set();
        reg[7] = false; // falta o depois da etapa 3
        c.close_layer_with(&reg, 1, 1, &mut clock(t));
        let f = c.snapshot();
        assert_eq!((f.recorded, f.resolved, f.lost, f.launches[3]), (21, 20, 1, 0));
        for bad in [-0.001f32, f32::NAN, f32::INFINITY] {
            let c = Counters::new();
            c.close_layer_with(&all_set(), 1, 1, &mut |_, _| Ok(bad));
            let f = c.snapshot();
            assert_eq!(f.launches, [0; N_STAGES], "{bad}");
            assert_eq!((f.resolved, f.lost), (0, 22), "{bad}");
        }
        // zero é um tempo válido
        let c = Counters::new();
        c.close_layer_with(&all_set(), 1, 1, &mut |_, _| Ok(0.0));
        assert_eq!((c.snapshot().launches, c.snapshot().lost), ([1; N_STAGES], 0));
    }

    #[test]
    fn conversion_to_ns_rounds_and_refuses_negative_and_non_finite() {
        assert_eq!(ns_from_ms(0.0), Some(0));
        assert_eq!(ns_from_ms(0.5), Some(500_000));
        assert_eq!(ns_from_ms(0.0000004), Some(0)); // 0,4 ns
        assert_eq!(ns_from_ms(0.0000006), Some(1)); // 0,6 ns
        assert_eq!(ns_from_ms(-1e-9), None);
        assert_eq!((ns_from_ms(f32::NAN), ns_from_ms(f32::INFINITY), ns_from_ms(f32::NEG_INFINITY)), (None, None, None));
    }

    #[test]
    fn before_and_after_slots_cover_the_22_events_without_repeating_and_after_follows_before() {
        use Stage::*;
        let all_stages = [ExpGateUp, ExpSilu, ExpDown, ExpAcc, ShGate, ShUp, ShSilu, ShDown, ShRouter, ShRouterMul, Sum];
        let mut seen = [0u8; NEV];
        for e in all_stages {
            assert_eq!(slot_after(e), slot_before(e) + 1);
            assert_eq!(slot_before(e), 2 * e as usize);
            seen[slot_before(e)] += 1;
            seen[slot_after(e)] += 1;
        }
        assert_eq!(seen, [1u8; NEV]);
    }

    #[test]
    fn before_records_the_before_slot_and_after_the_after_slot_of_the_same_stage() {
        // `before` e `after` precisam de uma stream (GPU): o guarda e de fonte, o corpo de cada uma e exatamente a chamada do seu slot
        let f = include_str!("event_profile.rs");
        assert!(f.contains("pub fn before(s: &Arc<Stream>, e: Stage) {\n    record(s, slot_before(e));\n}"));
        assert!(f.contains("pub fn after(s: &Arc<Stream>, e: Stage) {\n    record(s, slot_after(e));\n}"));
    }

    #[test]
    fn end_step_only_counts_an_active_error_free_step_and_always_clears_the_state() {
        let c = Counters::new();
        let activate = || LOCAL.with(|l| *l.borrow_mut() = Local { active: true, ..Local::new() });
        activate();
        end_step_with(&c, false);
        assert_eq!(c.snapshot().steps, 0, "a step with an error does not count");
        assert!(LOCAL.with(|l| !l.borrow().active), "o estado some mesmo com erro");
        activate();
        end_step_with(&c, true);
        assert_eq!(c.snapshot().steps, 1);
        assert!(LOCAL.with(|l| !l.borrow().active));
        end_step_with(&c, true);
        assert_eq!(c.snapshot().steps, 1, "sem passo ativo nada conta");
    }

    #[test]
    fn host_wait_between_before_and_launch_lands_in_gpu_not_in_gap_and_the_queue_lane_takes_it_out_of_gpu() {
        // validação do revisor 295: 50 us de espera do host entre `before(k)` e o lançamento de um kernel minúsculo de 2 us
        let dur = [2_000u64; N_STAGES];
        let mut waits = [0u64; N_STAGES];
        waits[6] = 50_000;
        // desenho normal: a espera aparece em gpu[6] (52 us), a folga fica no custo do evento
        let normal = Counters::new();
        normal.close_layer_with(&all_set(), 1, 1, &mut clock(timeline(dur, waits, 300)));
        let n = normal.snapshot();
        assert_eq!((n.gpu_ns[6], n.gpu_ns[5], n.gap_ns[6], n.gap_ns[7]), (52_000, 2_000, 300, 300));
        // via fila: a GPU só começa depois de a fila estar cheia, então a espera do host acontece ANTES da GPU: gpu[6] é o kernel puro (2 us), igual com ou sem a espera
        let queue = Counters::new();
        queue.close_layer_with(&all_set(), 1, 1, &mut clock(timeline(dur, [0; N_STAGES], 0)));
        let q = queue.snapshot();
        assert_eq!(q.gpu_ns, [2_000; N_STAGES]);
        assert_eq!(q.gap_ns, [0; N_STAGES]);
        // L = span (normal) - G_puro (fila) recupera exatamente os 50 us, e G_puro não muda com a espera
        let l = n.span_ns.saturating_sub(q.sum_gpu_ns());
        assert_eq!(l, 50_000 + 10 * 300);
        let queue2 = Counters::new();
        queue2.close_layer_with(&all_set(), 1, 1, &mut clock(timeline(dur, [0; N_STAGES], 0)));
        assert_eq!(queue2.snapshot().gpu_ns, q.gpu_ns);
    }

    #[test]
    fn release_hold_only_counts_with_a_hold_and_is_idempotent_and_end_step_always_releases_even_on_error() {
        let c = Counters::new();
        let mut l = Local { active: true, queue: true, held: true, tried: true, ..Local::new() };
        release_hold(&mut l, &c, false);
        assert!(!l.held);
        assert_eq!(c.snapshot().queue_released, 1);
        release_hold(&mut l, &c, true);
        assert_eq!(c.snapshot().queue_released, 1, "releasing again does not count");
        let mut sem = Local { active: true, queue: true, ..Local::new() };
        release_hold(&mut sem, &c, true);
        assert_eq!(c.snapshot().queue_released, 1, "with no hold nothing is released");
        // `end_step` com erro e com sucesso solta uma retenção que tenha sobrado
        for ok in [false, true] {
            let c = Counters::new();
            LOCAL.with(|l| *l.borrow_mut() = Local { active: true, queue: true, held: true, tried: true, ..Local::new() });
            end_step_with(&c, ok);
            assert_eq!(c.snapshot().queue_released, 1, "ok = {ok}");
            assert!(LOCAL.with(|l| !l.borrow().held));
        }
        // `release`, `close_layer` e `descent_start` soltam pelo contador GLOBAL (compartilhado entre os testes em paralelo): conferidos pelas guardas de fonte abaixo, não aqui
    }

    #[test]
    fn queue_counters_enter_the_snapshot_and_reset_clears_them() {
        let c = Counters::new();
        c.queue_held.fetch_add(3, Ordering::SeqCst);
        c.queue_released.fetch_add(2, Ordering::SeqCst);
        c.queue_failures.fetch_add(1, Ordering::SeqCst);
        c.count_order(Order::Ok);
        c.count_order(Order::Ok);
        c.count_order(Order::Violation);
        c.count_order(Order::Unavailable);
        let f = c.snapshot();
        assert_eq!((f.queue_held, f.queue_released, f.queue_failures), (3, 2, 1));
        assert_eq!((f.queue_order_ok, f.queue_order_violation, f.queue_order_missing), (2, 1, 1));
        c.reset();
        assert_eq!(c.snapshot(), Snapshot::default());
    }

    #[test]
    fn the_queue_lane_only_holds_with_an_active_queue_step_once_per_layer_and_open_layer_releases_before_restarting() {
        let f = production(include_str!("event_profile.rs"));
        // `hold`: só na via fila, uma tentativa por camada
        let i = f.find("fn hold(").unwrap();
        let body = &f[i..i + f[i..].find("\n}\n").unwrap()];
        assert!(body.contains("if !l.queue || l.tried {\n        return;\n    }\n    l.tried = true;"));
        // a espera é enfileirada com o valor 1 e GEQ, DEPOIS de zerar a palavra
        assert!(body.find("ret.write(0);").unwrap() < body.find("cuStreamWaitValue32_v2(").unwrap());
        assert!(body.contains("ret.dev, 1, cuda_core::sys::CUstreamWaitValue_flags_enum_CU_STREAM_WAIT_VALUE_GEQ"));
        // o suporte é o sucesso da alocação, do ponteiro e da espera v2 (falha fechada); o atributo da API v1 (desligado por padrão, 0 nesta máquina) NÃO é consultado
        let r = f.find("impl RawOps for RealOps {").unwrap();
        let rc = &f[r..r + f[r..].find("\n}\n").unwrap()];
        assert!(!rc.contains("cuDeviceGetAttribute") && !rc.contains("MEM_OPS") && !rc.contains("v == 0") && !rc.contains("cu_device"));
        assert!(rc.contains("cuMemHostAlloc(") && rc.contains("cuMemHostGetDevicePointer_v2(") && rc.matches("return Err(").count() == 4);
        assert!(body.contains("l.queue_failures") || body.contains("queue_failures"));
        // a retenção entra na stream antes do primeiro evento da camada
        let g = f.find("fn record(").unwrap();
        let gc = &f[g..g + f[g..].find("\n}\n").unwrap()];
        assert!(gc.find("hold(&mut l, s);").unwrap() < gc.find("cuEventRecord(").unwrap());
        // `open_layer` solta uma retenção que tenha sobrado antes de apagar o estado, mas mantém a via
        let a = f.find("fn open_layer_with(").unwrap();
        let ac = &f[a..a + f[a..].find("\n}\n").unwrap()];
        assert!(ac.find("release_hold(l, g, false);").unwrap() < ac.find("*l = Local {").unwrap() && ac.contains("queue: l.queue"));
        assert!(f.contains("pub fn open_layer() {\n    LOCAL.with(|l| open_layer_with(&mut l.borrow_mut(), &GLOBAL));\n}"));
        // amostragem: a camada NÃO amostrada não ganha chamada CUDA nem relógio do host (sem `t_open`, `record` e `close_layer` saem logo; `descent_start` e `descent_end` só agem em camada amostrada)
        assert!(ac.contains("t_open: if sampled { Some(Instant::now()) } else { None }") && ac.contains("let sampled = is_sampled(idx, l.step_idx, l.stride);") && ac.matches("Instant::now()").count() == 1);
        let rc0 = f.find("fn record(").unwrap();
        let rc1 = &f[rc0..rc0 + f[rc0..].find("\n}\n").unwrap()];
        assert!(rc1.contains("if !l.active || l.t_open.is_none() {\n            return;\n        }") && rc1.find("l.t_open.is_none()").unwrap() < rc1.find("hold(&mut l, s);").unwrap() && rc1.find("l.t_open.is_none()").unwrap() < rc1.find("cuEventRecord(").unwrap());
        for name in ["pub fn descent_start()", "pub fn descent_end()"] {
            let x = f.find(name).unwrap();
            assert!(f[x..x + f[x..].find("\n}\n").unwrap()].contains("if l.active && l.sampled {"), "{name} only acts on a sampled layer");
        }
        let cl0 = f.find("pub fn close_layer()").unwrap();
        let cl1 = &f[cl0..cl0 + f[cl0..].find("\n}\n").unwrap()];
        assert!(cl1.find("let Some(t0) = l.t_open.take() else { return };").unwrap() < cl1.find("POOL.with(").unwrap(), "an unsampled layer returns before touching the pool or any event");
        // o subconjunto da primeira metade só soma a camada fechada que era do primeiro subconjunto, e só nela
        assert!(cl1.contains("if l.first_half {\n                GLOBAL.add_first_half(&layer_gpu);\n            }") && cl1.matches("add_first_half(").count() == 1);
        // o índice do passo vem dos passos já concluídos (`GLOBAL.steps`), lido em `begin_step` junto da chave, e o `end_step_with` só conta o passo ativo e ok
        let b0 = f.find("pub fn begin_step(").unwrap();
        let b1 = &f[b0..b0 + f[b0..].find("\n}\n").unwrap()];
        assert!(b1.contains("let step_idx = GLOBAL.steps.load(Ordering::SeqCst);") && b1.contains("stride: stride_now, step_idx, ..Local::new()"));
        // todas as chamadas CUDA da camada ficam depois do `t_open`: a retenção só nasce em `record` (que sai sem `t_open`)
        assert_eq!(f.matches("hold(&mut l, s);").count(), 1);
        assert_eq!(f.matches("is_sampled(").count(), 3); // definição, a conta esperada (`expected_sampled_layers`) e a única chamada do motor, em `open_layer_with`
        assert_eq!(f.matches("is_sampled(idx,").count(), 1);
        // `descent_start` solta ANTES de cronometrar e antes de qualquer espera (a `baixa_varias` vem depois, em moe_gpu.rs); `close_layer`, `end_step_with` e `release` soltam
        let d = f.find("pub fn descent_start()").unwrap();
        let dc = &f[d..d + f[d..].find("\n}\n").unwrap()];
        assert!(dc.find("release_hold(&mut l, &GLOBAL, true);").unwrap() < dc.find("l.t_descent = Some(").unwrap());
        let fe = f.find("pub fn close_layer()").unwrap();
        assert!(f[fe..fe + f[fe..].find("\n}\n").unwrap()].contains("release_hold(&mut l, &GLOBAL, false);"));
        let t = f.find("fn end_step_with(").unwrap();
        assert!(f[t..t + f[t..].find("\n}\n").unwrap()].contains("release_hold(&mut l, g, false);"));
        assert!(f.contains("pub fn release() {\n    LOCAL.with(|l| release_hold(&mut l.borrow_mut(), &GLOBAL, false));\n}"));
        // a escrita que solta é o valor 1 (a espera é GEQ 1) e a que segura é 0; nenhuma outra escrita na palavra
        assert_eq!(f.matches(".write(").count(), 5);
        assert_eq!(f.matches(".write(1)").count(), 4);
        assert_eq!(f.matches(".write(0)").count(), 1);
        // a liberação é SEMPRE do host (revisão 298): nenhuma escrita de memória em stream (cuStreamWriteValue32) em produção; a stream de controle só grava a marca
        assert_eq!(f.matches("cuStreamWriteValue32").count(), 0);
        let sc = f.find("fn record_mark(").unwrap();
        let scc = &f[sc..sc + f[sc..].find("\n    }\n").unwrap()];
        assert!(scc.contains("cuEventRecord(self.mark, self.ctl)"));
        let so = f.find("fn release_hold(").unwrap();
        let soc = &f[so..so + f[so..].find("\n}\n").unwrap()];
        assert!(soc.starts_with("fn release_hold(l: &mut Local, g: &Counters, with_mark: bool) {\n    if l.held {"), "every CUDA command of the release stays inside `if l.held` (queue lane only)");
        // caminho normal: sequência marca, consulta e escrita do host; erro, unwind, recomeço e fim do passo: escrita direta do host, sem comando CUDA
        assert!(soc.contains("if with_mark {\n                    release_sequence(&mut || ret.record_mark(), &mut || ret.query_mark(), &mut || ret.write(1), &mut || origin.elapsed(), MARK_DEADLINE)\n                } else {\n                    ret.write(1);\n                    false\n                }"));
        assert!(soc.contains("l.mark_recorded = marked;"));
        // a ordem dentro da sequência: grava, consulta (com prazo) e SÓ DEPOIS o host escreve, em todo resultado
        let sq = f.find("pub fn release_sequence(").unwrap();
        let sqc = &f[sq..sq + f[sq..].find("\n}\n").unwrap()];
        assert!(sqc.find("record()").unwrap() < sqc.find("poll_within_deadline(").unwrap() && sqc.find("poll_within_deadline(").unwrap() < sqc.find("write1();").unwrap());
        assert!(sqc.ends_with("    write1();\n    confirmed"));
        assert!(sqc.contains("confirmed = poll_within_deadline(query, now, deadline);"));
        assert_eq!(f.matches("write1();").count(), 1);
        // a regra de prazo é UMA só, compartilhada pela marca (50 ms) e pela preparação precoce (200 ms): o relógio é lido DEPOIS da consulta e `Done` só vale com decorrido `<= prazo`
        let pw = f.find("pub fn poll_within_deadline(").unwrap();
        let pwc = &f[pw..pw + f[pw..].find("\n}\n").unwrap()];
        assert!(pwc.find("let answer = query();").unwrap() < pwc.find("let elapsed = now().saturating_sub(t0);").unwrap());
        assert!(pwc.contains("MarkQuery::Done => return elapsed <= deadline,") && pwc.contains("MarkQuery::Failed => return false,") && pwc.contains("if elapsed >= deadline {"));
        let fd = f.find("pub fn first_event_done_test_only(").unwrap();
        let fdc = &f[fd..fd + f[fd..].find("\n}\n").unwrap()];
        assert!(fdc.contains("poll_within_deadline(") && fdc.contains("&mut || origin.elapsed(),") && fdc.matches("Instant::now()").count() == 1);
        assert_eq!(f.matches("cuEventQuery(").count(), 2);
        assert_eq!(f.matches("const MARK_DEADLINE: Duration = Duration::from_millis(50);").count(), 1);
        // as vias sem retenção não ganham comando CUDA: a stream de controle e o evento de liberação nascem SÓ em `HoldWord::novo`, chamado SÓ de `hold` (que sai logo sem a via fila)
        // no `impl Drop` destroys or frees anything (leaking on purpose: destroying after the context release brings libcuda down)
        for imp in ["impl Drop for Pool {", "impl Drop for HoldWord {"] {
            let at = f.find(imp).unwrap();
            let blk = &f[at..at + f[at..].find("\n}\n").unwrap()];
            assert!(!blk.contains("Destroy") && !blk.contains("FreeHost") && !blk.contains("unsafe") && !blk.contains("destroy_") && !blk.contains("free_host") && !blk.contains("rollback"), "{imp}: the destructor must not destroy or free CUDA objects");
            assert!(blk.contains("libcuda") && blk.contains("segfault"), "{imp}: the reason must stay documented");
        }
        // destroy/free exist ONLY as the two raw calls of `RealOps` (event destroy, host free), and are reached ONLY from the two named rollback functions
        for (call, name) in [("cuEventDestroy_v2(", "fn destroy_event("), ("cuMemFreeHost(", "fn free_host(")] {
            assert_eq!(f.matches(call).count(), 1, "{call}");
            let at = f.find(call).unwrap();
            assert!(f[..at].rfind(name).unwrap() > f[..at].rfind("impl RawOps for RealOps {").unwrap() && f[..at].rfind(name).unwrap() + 400 > at, "{call} lives in RealOps::{name}");
        }
        assert_eq!(f.matches("cuStreamDestroy").count() + f.matches("destroy_stream").count(), 0, "a stream is never destroyed in production");
        let bh = &f[f.find("fn build_hold<").unwrap()..f.find("fn rollback_hold<").unwrap()];
        assert!(bh.find("o.create_event()").unwrap() < bh.find("o.create_stream()").unwrap(), "the stream is the LAST acquisition");
        for name in ["destroy_event(", "free_host("] {
            for (at, _) in f.match_indices(&format!(".{name}")) {
                let fn_start = f[..at].rfind("\nfn ").unwrap();
                let head = &f[fn_start..fn_start + 40];
                assert!(head.starts_with("\nfn rollback_pool<") || head.starts_with("\nfn rollback_hold<"), "{name} is only called from a rollback function, found in {head:?}");
            }
        }
        assert_eq!(f.matches("rollback_pool(").count(), 1); // the one call in `build_pool`
        assert_eq!(f.matches("rollback_hold(").count(), 3); // the three failure exits of `build_hold`
        assert_eq!(f.matches("HoldWord::new(").count(), 1);
        assert!(body.contains("HoldWord::new(s)"));
        assert_eq!(f.matches("cuStreamCreate(").count(), 1);
        assert_eq!(f.matches("cuEventRecord(self.mark").count(), 1);
        assert_eq!(f.matches("cuEventQuery(").count(), 2);
        assert_eq!(f.matches("cuEventQuery(self.mark)").count(), 1);
        assert_eq!(f.matches("cuEventCreate(").count(), 1);
        assert!(f.contains("let mark = match o.create_event() {"));
        // a conferência de ordem em `close_layer` só acontece para camada retida e compara a marca com o PRIMEIRO evento do S3
        let fe2 = f.find("pub fn close_layer()").unwrap();
        let fc2 = &f[fe2..fe2 + f[fe2..].find("\n}\n").unwrap()];
        assert!(fc2.contains("if held_layer {") && fc2.contains("cu_event_elapsed_time(&mut ms, ret.mark, pool.ev[a])") && fc2.contains("GLOBAL.count_order(order_from_time(elapsed));"));
        assert!(fc2.contains("(true, Some(a), Some(pool))") && fc2.contains(".find(|&i| reg[i])"));
        assert_eq!(f.matches("cu_event_elapsed_time(&mut ms, ret.mark").count(), 1);
    }

    #[test]
    fn release_sequence_confirms_the_mark_before_the_host_writes_and_always_writes() {
        use std::cell::{Cell, RefCell};
        // relógio injetável: cada leitura devolve o próximo valor (em ms); a última se repete
        fn clock(ms: Vec<u64>) -> impl FnMut() -> Duration {
            let mut i = 0;
            move || {
                let v = ms[i.min(ms.len() - 1)];
                i += 1;
                Duration::from_millis(v)
            }
        }
        let dl = Duration::from_millis(50);
        // marca aceita e confirmada na terceira consulta: grava, consulta até Done e só então o host escreve
        let log = RefCell::new(Vec::new());
        let mut n = 0;
        let ok = release_sequence(
            &mut || {
                log.borrow_mut().push("record");
                true
            },
            &mut || {
                n += 1;
                log.borrow_mut().push("query");
                if n < 3 { MarkQuery::NotReady } else { MarkQuery::Done }
            },
            &mut || log.borrow_mut().push("write"),
            &mut clock(vec![0, 1, 2, 3, 4, 5, 6, 7]),
            dl,
        );
        assert!(ok);
        assert_eq!(*log.borrow(), ["record", "query", "query", "query", "write"], "the host only writes after the mark is confirmed");
        // Fronteira INCLUSIVA (CRITERIO): o relógio é lido DEPOIS da consulta; `Done` com decorrido <= 50 ms vale, > 50 ms vira marca indisponível; a palavra é escrita pelo host EXATAMENTE uma vez em todos
        for (done_at, expected) in [(0u64, true), (49, true), (50, true), (51, false), (500, false)] {
            let writes = Cell::new(0);
            let ok = release_sequence(&mut || true, &mut || MarkQuery::Done, &mut || writes.set(writes.get() + 1), &mut clock(vec![0, done_at]), dl);
            assert_eq!(ok, expected, "Done observado em {done_at} ms");
            assert_eq!(writes.get(), 1, "one host write in every case (Done at {done_at} ms)");
        }
        // NotReady até expirar: a primeira leitura com decorrido >= 50 ms desiste (49 ms continua consultando; 50 ms desiste); a palavra é liberada uma vez
        for (stop_at, queries) in [(50u64, 1usize), (80, 1)] {
            let (writes, asked) = (Cell::new(0), Cell::new(0));
            let ok = release_sequence(&mut || true, &mut || { asked.set(asked.get() + 1); MarkQuery::NotReady }, &mut || writes.set(writes.get() + 1), &mut clock(vec![0, stop_at]), dl);
            assert!(!ok);
            assert_eq!((writes.get(), asked.get()), (1, queries), "NotReady until {stop_at} ms");
        }
        let (writes, asked) = (Cell::new(0), Cell::new(0));
        let ok = release_sequence(&mut || true, &mut || { asked.set(asked.get() + 1); if asked.get() < 3 { MarkQuery::NotReady } else { MarkQuery::Done } }, &mut || writes.set(writes.get() + 1), &mut clock(vec![0, 10, 49, 50]), dl);
        assert!(ok && writes.get() == 1 && asked.get() == 3, "NotReady em 10 e 49 ms continua; Done em 50 ms (fronteira) vale");
        let (writes, asked) = (Cell::new(0), Cell::new(0));
        let ok = release_sequence(&mut || true, &mut || { asked.set(asked.get() + 1); if asked.get() < 3 { MarkQuery::NotReady } else { MarkQuery::Done } }, &mut || writes.set(writes.get() + 1), &mut clock(vec![0, 10, 49, 51]), dl);
        assert!(!ok && writes.get() == 1 && asked.get() == 3, "Done read at 51 ms (after the deadline) becomes an unavailable mark");
        // o mesmo relógio e a mesma fronteira valem para a preparação precoce (200 ms): a regra é uma só
        let dl2 = Duration::from_millis(200);
        assert!(poll_within_deadline(&mut || MarkQuery::Done, &mut clock(vec![0, 200]), dl2));
        assert!(!poll_within_deadline(&mut || MarkQuery::Done, &mut clock(vec![0, 201]), dl2));
        assert!(!poll_within_deadline(&mut || MarkQuery::NotReady, &mut clock(vec![0, 100, 200]), dl2));
        assert!(!poll_within_deadline(&mut || MarkQuery::Failed, &mut clock(vec![0, 1]), dl2));
        // gravação aceita pelo driver cujo evento fica em NOT_READY até o prazo (relógio real): a palavra É liberada (sem impasse) e a marca fica indisponível
        let log = RefCell::new(Vec::new());
        let t0 = Instant::now();
        let origin = Instant::now();
        let ok = release_sequence(
            &mut || {
                log.borrow_mut().push("record");
                true
            },
            &mut || MarkQuery::NotReady,
            &mut || log.borrow_mut().push("write"),
            &mut || origin.elapsed(),
            Duration::from_millis(2),
        );
        assert!(!ok, "deadline expired: unavailable mark (the layer will be SEM PROVA)");
        assert!(Instant::now().saturating_duration_since(t0) >= Duration::from_millis(2), "waited for the deadline before giving up");
        assert_eq!(*log.borrow(), ["record", "write"], "the word is released even with the mark in NOT_READY");
        // erro na consulta e erro na gravação: o host escreve igual, a marca fica indisponível, e sem gravação nem se consulta
        let log = RefCell::new(Vec::new());
        assert!(!release_sequence(&mut || true, &mut || MarkQuery::Failed, &mut || log.borrow_mut().push("write"), &mut || Duration::ZERO, Duration::from_secs(5)));
        assert_eq!(*log.borrow(), ["write"]);
        let log = RefCell::new(Vec::new());
        let mut asked = false;
        assert!(!release_sequence(&mut || false, &mut || { asked = true; MarkQuery::Done }, &mut || log.borrow_mut().push("write"), &mut || Duration::ZERO, Duration::from_secs(5)));
        assert!(!asked, "with no record there is no query");
        assert_eq!(*log.borrow(), ["write"]);
        // a marca indisponível vira ordem indisponível (camada SEM PROVA), nunca violação nem ok
        assert_eq!(order_from_time(Err(())), Order::Unavailable);
        assert_eq!(MARK_DEADLINE, Duration::from_millis(50));
    }

    #[test]
    fn layer_order_only_counts_with_a_non_negative_time_and_an_unavailable_mark_refuses() {
        assert_eq!(order_from_time(Ok(0.0)), Order::Ok, "zero (same timestamp) counts: the boundary is >= 0");
        assert_eq!(order_from_time(Ok(0.000_001)), Order::Ok);
        assert_eq!(order_from_time(Ok(73.0)), Order::Ok);
        assert_eq!(order_from_time(Ok(-0.000_001)), Order::Violation, "the first event precedes the release mark");
        assert_eq!(order_from_time(Ok(-5.0)), Order::Violation);
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(order_from_time(Ok(bad)), Order::Unavailable, "{bad}");
        }
        assert_eq!(order_from_time(Err(())), Order::Unavailable, "unavailable mark");
        let c = Counters::new();
        for t in [Ok(1.0), Ok(0.0), Ok(-1.0), Err(()), Ok(f32::NAN)] {
            c.count_order(order_from_time(t));
        }
        let f = c.snapshot();
        assert_eq!((f.queue_order_ok, f.queue_order_violation, f.queue_order_missing), (2, 1, 2));
        c.reset();
        assert_eq!(c.snapshot(), Snapshot::default());
    }

    /// Espera instrumentada: o `Drop` registra a espera da stream (como `Pendencia::drop`).
    struct WaitOnDrop(std::rc::Rc<RefCell<Vec<&'static str>>>);
    impl Drop for WaitOnDrop {
        fn drop(&mut self) {
            self.0.borrow_mut().push("espera");
        }
    }

    #[test]
    fn the_guard_releases_before_the_pending_wait_on_normal_end_and_on_panic() {
        let log = std::rc::Rc::new(RefCell::new(Vec::new()));
        {
            let _pend = WaitOnDrop(log.clone());
            let l2 = log.clone();
            let _guard = ReleaseGuard::new(move || l2.borrow_mut().push("solta"));
        }
        assert_eq!(*log.borrow(), vec!["solta", "espera"], "declared after the pending object, the guard is dropped BEFORE it");
        // panic injetado depois de uma retenção bem-sucedida: o desenrolamento solta antes de esperar
        log.borrow_mut().clear();
        let l3 = log.clone();
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let _pend = WaitOnDrop(l3.clone());
            let l4 = l3.clone();
            let _guard = ReleaseGuard::new(move || l4.borrow_mut().push("solta"));
            l3.borrow_mut().push("retido");
            panic!("failure injected after the hold");
        }));
        assert!(r.is_err());
        assert_eq!(*log.borrow(), vec!["retido", "solta", "espera"]);
        // ordem inversa (guarda declarada ANTES da pendência) esperaria primeiro: é o impasse que a ordem de declaração evita
        log.borrow_mut().clear();
        {
            let l5 = log.clone();
            let _guard = ReleaseGuard::new(move || l5.borrow_mut().push("solta"));
            let _pend = WaitOnDrop(log.clone());
        }
        assert_eq!(*log.borrow(), vec!["espera", "solta"]);
    }

    #[test]
    fn the_production_guard_calls_release_and_sits_after_the_pending_in_moe_gpu() {
        let f = production(include_str!("event_profile.rs"));
        assert!(f.contains("pub fn release_guard() -> ReleaseGuard<fn()> {\n    ReleaseGuard::new(release as fn())\n}"));
        assert!(f.contains("impl<F: FnMut()> Drop for ReleaseGuard<F> {\n    fn drop(&mut self) {\n        (self.release_hold)();\n    }\n}"));
        let moe = production(include_str!("moe_gpu.rs"));
        let b = &moe[moe.find("fn bloco_encadeado(").unwrap()..moe.find("fn segmento_experts(").unwrap()];
        let pos = |x: &str| b.find(x).unwrap_or_else(|| panic!("not found: {x:?}"));
        assert_eq!(b.matches("release_guard()").count(), 1);
        assert!(pos("let mut pend = Pendencia::nova(") < pos("let _release_guard = crate::event_profile::release_guard();"), "the guard is declared AFTER the pending object (dropped before it)");
        assert!(pos("let _release_guard = crate::event_profile::release_guard();") < pos("self.segmento_experts("));
        // a liberação explícita do caminho de erro continua, antes de `fecha_segmento`
        assert!(pos("self.segmento_experts(") < pos("crate::event_profile::release();") && pos("crate::event_profile::release();") < pos("fecha_segmento("));
    }

    #[test]
    fn process_calls_without_an_active_step_do_not_count() {
        // a thread do teste nunca chamou `begin_step(true)` com a chave ligada: tudo é no-op (as marcas `before` e `after` precisam de stream e não são chamadas aqui)
        let before_snap = take();
        open_layer();
        descent_start();
        descent_end();
        close_layer();
        end_step(true);
        assert_eq!(take(), before_snap);
    }

    // ----- guardas de fontes: a instrumentação não mexe em lançamento, ordem, espera nem cópia

    /// A fake driver for the constructors: counts creations and releases of each resource kind, and fails the `fail_at`-th acquisition (1-based, counted over all kinds in call order).
    #[derive(Default)]
    struct FakeOps {
        fail_at: usize,
        calls: usize,
        next: usize,
        live_host: Vec<usize>,
        live_stream: Vec<usize>,
        live_event: Vec<usize>,
        double_release: usize,
    }

    impl FakeOps {
        fn failing_at(n: usize) -> FakeOps {
            FakeOps { fail_at: n, ..Default::default() }
        }
        fn step(&mut self) -> Result<usize, String> {
            self.calls += 1;
            if self.calls == self.fail_at {
                return Err(format!("injected failure at acquisition {}", self.calls));
            }
            self.next += 1;
            Ok(self.next * 16)
        }
        fn take(v: &mut Vec<usize>, id: usize, double: &mut usize) {
            match v.iter().position(|&x| x == id) {
                Some(i) => {
                    v.remove(i);
                }
                None => *double += 1,
            }
        }
        fn nothing_live(&self) -> bool {
            self.live_host.is_empty() && self.live_stream.is_empty() && self.live_event.is_empty()
        }
    }

    impl RawOps for FakeOps {
        fn alloc_host(&mut self) -> Result<*mut std::os::raw::c_void, String> {
            let id = self.step()?;
            self.live_host.push(id);
            Ok(id as *mut _)
        }
        fn device_pointer(&mut self, host: *mut std::os::raw::c_void) -> Result<cuda_core::sys::CUdeviceptr, String> {
            self.step()?;
            Ok(host as usize as u64 + 1)
        }
        fn create_stream(&mut self) -> Result<cuda_core::sys::CUstream, String> {
            let id = self.step()?;
            self.live_stream.push(id);
            Ok(id as *mut _)
        }
        fn create_event(&mut self) -> Result<cuda_core::sys::CUevent, String> {
            let id = self.step()?;
            self.live_event.push(id);
            Ok(id as *mut _)
        }
        fn free_host(&mut self, host: *mut std::os::raw::c_void) {
            let mut d = self.double_release;
            FakeOps::take(&mut self.live_host, host as usize, &mut d);
            self.double_release = d;
        }
        fn destroy_event(&mut self, e: cuda_core::sys::CUevent) {
            let mut d = self.double_release;
            FakeOps::take(&mut self.live_event, e as usize, &mut d);
            self.double_release = d;
        }
    }

    #[test]
    fn a_pool_that_fails_on_any_event_rolls_back_every_created_event_exactly_once_and_repeated_attempts_do_not_accumulate() {
        // the failure at each acquisition, including the LAST event of the pool
        for fail_at in 1..=NEV {
            let mut o = FakeOps::failing_at(fail_at);
            let r = build_pool(&mut o, NEV);
            assert!(r.is_err(), "failure at {fail_at}");
            assert!(o.live_event.is_empty(), "failure at {fail_at}: every created event was destroyed");
            assert_eq!(o.double_release, 0, "failure at {fail_at}: nothing destroyed twice");
            assert_eq!(o.next, fail_at - 1, "failure at {fail_at}: exactly the events before it were created");
        }
        // repeated failed attempts (one per mark without a pool) never accumulate live handles
        let mut o = FakeOps::failing_at(0);
        for _ in 0..5 {
            o.calls = 0;
            o.fail_at = NEV; // the last event fails each time
            assert!(build_pool(&mut o, NEV).is_err());
            assert!(o.live_event.is_empty());
        }
        assert_eq!(o.double_release, 0);
        // success: all NEV events stay alive (owned by the pool, leaked on purpose at thread exit)
        let mut o = FakeOps::failing_at(0);
        let ev = build_pool(&mut o, NEV).unwrap();
        assert_eq!((ev.len(), o.live_event.len(), o.double_release), (NEV, NEV, 0));
    }

    #[test]
    fn a_hold_word_that_fails_after_the_mapped_allocation_returns_each_acquired_resource_exactly_once() {
        // acquisitions in order: 1 mapped host word, 2 device pointer, 3 mark event, 4 control stream (LAST: never needs destroying)
        for fail_at in 1..=4 {
            let mut o = FakeOps::failing_at(fail_at);
            assert!(build_hold(&mut o).is_err(), "failure at {fail_at}");
            assert!(o.nothing_live(), "failure at {fail_at}: host {:?} stream {:?} event {:?} still live", o.live_host, o.live_stream, o.live_event);
            assert_eq!(o.double_release, 0, "failure at {fail_at}: nothing released twice");
            // the control stream is the LAST acquisition: when the mark event fails (3) it was never created, and when it fails (4) the event and the word were returned (nothing live)
            assert_eq!(o.next, fail_at - 1, "failure at {fail_at}: only the acquisitions before it happened");
        }
        // repeated failed attempts do not accumulate handles
        let mut o = FakeOps::failing_at(0);
        for fail_at in [2, 3, 4, 3, 4, 4] {
            o.calls = 0;
            o.fail_at = fail_at;
            assert!(build_hold(&mut o).is_err());
            assert!(o.nothing_live());
        }
        assert_eq!(o.double_release, 0);
        // success: exactly one of each stays alive, nothing is released
        let mut o = FakeOps::failing_at(0);
        let h = build_hold(&mut o).unwrap();
        assert_eq!((o.live_host.len(), o.live_stream.len(), o.live_event.len(), o.double_release), (1, 1, 1, 0));
        assert!(!h.ctl.is_null() && !h.mark.is_null() && !h.host.is_null() && h.dev != 0);
        // the handles are fake: never let a destructor reach the real driver with them (what the destructors may do is pinned by the source guard, not by running them here)
        std::mem::forget(h);
    }

    #[test]
    fn the_stride_key_only_accepts_an_integer_from_1_to_64_and_absent_means_1() {
        assert_eq!(stride_from_text(None), Ok(1));
        for k in 1..=64u64 {
            assert_eq!(parse_stride(&k.to_string()), Ok(k));
        }
        for bad in ["", "0", "65", "99", "100", "01", "08", "+8", "-1", " 8", "8 ", "8\n", "8.0", "abc", "eight", "0x8", "1e1", "٣", "８"] {
            let e = parse_stride(bad).unwrap_err();
            assert!(e.contains("LASTRO_EVENT_PROFILE_STRIDE invalid"), "{bad:?}: {e}");
        }
        assert!(set_stride(0).is_err() && set_stride(65).is_err());
    }

    #[test]
    fn sampling_follows_the_rotating_offset_and_stride_1_samples_every_layer() {
        for step in 0..70 {
            for layer in 0..40 {
                assert!(is_sampled(layer, step, 1));
            }
        }
        // K = 8 on 40 layers: exactly 5 sampled layers in EVERY step, at the layers l with (l + step) % 8 == 0
        for step in 0..32u64 {
            let got: Vec<u64> = (0..40).filter(|&l| is_sampled(l, step, 8)).collect();
            assert_eq!(got.len(), 5, "step {step}");
            assert!(got.iter().all(|l| (l + step) % 8 == 0));
        }
        // over K consecutive steps EVERY layer is sampled exactly once (the rotation covers the layers equally), for every K
        for k in 1..=64u64 {
            for layer in 0..40u64 {
                assert_eq!((0..k).filter(|&s| is_sampled(layer, s, k)).count(), 1, "k {k} layer {layer}");
            }
        }
        // the expected count (used by the harness and the analyzer): 16 steps x 5 = 80 at K = 8; K = 7 varies per step but over 7 steps sums to the 40 layers
        assert_eq!(expected_sampled_layers(40, 16, 8), 80);
        assert_eq!(expected_sampled_layers(40, 16, 1), 640);
        assert_eq!(expected_sampled_layers(40, 7, 7), 40);
        assert_eq!(expected_sampled_layers(40, 10, 8), 50);
        assert_eq!(expected_sampled_layers(40, 0, 8), 0);
    }

    #[test]
    fn an_unsampled_layer_gets_no_opening_time_and_every_layer_is_counted_as_seen() {
        let g = Counters::new();
        let mut l = Local { active: true, stride: 8, step_idx: 3, ..Local::new() };
        let mut sampled_at = Vec::new();
        for layer in 0..40u64 {
            open_layer_with(&mut l, &g);
            assert_eq!(l.next_layer, layer + 1);
            assert_eq!(l.sampled, l.t_open.is_some(), "an unsampled layer has no opening time (so no event, no hold, no host clock)");
            assert_eq!(l.first_half, layer < FIRST_HALF_LAYERS);
            assert!(!l.held && !l.tried && !l.mark_recorded && l.reg == [false; NEV]);
            if l.sampled {
                sampled_at.push(layer);
            }
        }
        assert_eq!(sampled_at, vec![5, 13, 21, 29, 37]);
        assert_eq!(g.snapshot().layers_seen, 40);
        // an inactive step counts nothing
        let g2 = Counters::new();
        let mut off = Local::new();
        open_layer_with(&mut off, &g2);
        assert_eq!(g2.snapshot().layers_seen, 0);
        assert!(off.t_open.is_none());
        // stride 1: every layer is sampled
        let g3 = Counters::new();
        let mut all = Local { active: true, ..Local::new() };
        for _ in 0..40 {
            open_layer_with(&mut all, &g3);
            assert!(all.sampled && all.t_open.is_some());
        }
        assert_eq!(g3.snapshot().layers_seen, 40);
    }

    #[test]
    fn unsampled_layers_do_nothing_in_the_descent_and_the_close_and_leave_the_counters_alone() {
        let g = Counters::new();
        LOCAL.with(|c| {
            *c.borrow_mut() = Local { active: true, stride: 8, step_idx: 0, next_layer: 1, ..Local::new() };
            open_layer_with(&mut c.borrow_mut(), &g); // layer 1 at step 0 with K = 8: unsampled
            assert!(!c.borrow().sampled);
        });
        let before = take();
        descent_start();
        descent_end();
        close_layer();
        LOCAL.with(|c| {
            let l = c.borrow();
            assert!(l.t_descent.is_none() && l.t_open.is_none() && l.descent_ns == 0);
        });
        assert_eq!(take().layers, before.layers, "an unsampled layer is not counted as a closed layer");
        LOCAL.with(|c| *c.borrow_mut() = Local::new());
    }

    #[test]
    fn the_first_half_subset_accumulates_only_what_it_is_given() {
        let c = Counters::new();
        let layer = c.close_layer_with(&all_set(), 1, 1, &mut clock(timeline([1000; N_STAGES], [0; N_STAGES], 0)));
        assert_eq!(layer.iter().sum::<u64>(), c.snapshot().gpu_ns.iter().sum::<u64>());
        assert!(layer.iter().all(|&n| n > 0));
        assert_eq!(c.snapshot().half_layers, 0);
        c.add_first_half(&layer);
        c.add_first_half(&layer);
        let f = c.snapshot();
        assert_eq!(f.half_layers, 2);
        for e in 0..N_STAGES {
            assert_eq!(f.half_gpu_ns[e], 2 * layer[e]);
        }
        c.layers_seen.fetch_add(3, Ordering::SeqCst);
        assert_eq!(c.snapshot().layers_seen, 3);
        c.reset();
        let z = c.snapshot();
        assert_eq!((z.half_layers, z.layers_seen), (0, 0));
        assert!(z.half_gpu_ns.iter().all(|&n| n == 0));
    }

    fn production(src: &str) -> &str {
        src.split("#[cfg(test)]\nmod tests").next().unwrap_or("")
    }

    /// FNV-1a de 64 bits (sem dependência) do código de produção sem as linhas de instrumentação (linhas que começam em `crate::event_profile::` e a linha da guarda `let _release_guard = crate::event_profile::...`).
    fn hash_without_marks(src: &str) -> u64 {
        let text = production(src).lines().filter(|l| !l.trim_start().starts_with("crate::event_profile::") && !l.trim_start().starts_with("let _release_guard = crate::event_profile::")).collect::<Vec<_>>().join("\n");
        let mut h: u64 = 0xcbf29ce484222325;
        for b in text.bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x100000001b3);
        }
        h
    }

    /// Hashes do código de produção de ANTES desta instrumentação (HEAD 649cd69, que já tem as marcas de `perfil_seg`; normalização acima), congelados no CRITERIO.md.
    // G16-S3-FUSAO (F2): moe_gpu.rs and experts_grade.rs changed ON PURPOSE (the fused tail behind `LASTRO_S3_FUSE`); the values before it were 0x2f055ed0f548eb83 (moe) and 0x64ace98bd3db91b0 (grid); moe re-hashed in round 311 (one decision per segment, `fuse` parameter; was 0x7f19b4c28ecf1d9c)
    // R3 (TAREFA-07): moe_gpu.rs and modelo_gpu.rs changed ON PURPOSE (the resident path behind `LASTRO_R3`); was 0x10a5dff52ab5bb39 (moe) and 0xa890628eafebf365 (model); grid changed in 23070f5 (TAREFA-04: moe_acc_grade_dev and moe_tail_fused_dev), was 0x909dd5b55a7508e
    const ORIGINAL_MOE_HASH: u64 = 0x65879b336e5a2740;
    const ORIGINAL_MODEL_HASH: u64 = 0x6ad1c4ad2877c020;
    const ORIGINAL_GRID_HASH: u64 = 0x8874b4950f04b54a;

    #[test]
    fn without_the_mark_lines_moe_model_and_grid_are_the_pre_instrumentation_code() {
        for (name, src, expected) in [
            ("moe_gpu.rs", include_str!("moe_gpu.rs"), ORIGINAL_MOE_HASH),
            ("modelo_gpu.rs", include_str!("modelo_gpu.rs"), ORIGINAL_MODEL_HASH),
            ("experts_grade.rs", include_str!("experts_grade.rs"), ORIGINAL_GRID_HASH),
        ] {
            assert_eq!(hash_without_marks(src), expected, "{name}: the code outside the mark lines changed (launch, order, wait or copy?)");
        }
    }

    /// As linhas de instrumentação: `(arquivo, texto exato da chamada, quantas vezes)`; cada uma é UMA linha própria terminada em `;`.
    const MARKS: [(&str, &str, usize); 30] = [
        ("modelo_gpu.rs", "crate::event_profile::begin_step(fase == Fase::Decode && com_logits).map_err(forma)?;", 1),
        ("modelo_gpu.rs", "crate::event_profile::end_step(r.is_ok());", 1),
        ("moe_gpu.rs", "crate::event_profile::open_layer();", 1),
        ("moe_gpu.rs", "crate::event_profile::close_layer();", 1),
        ("moe_gpu.rs", "crate::event_profile::release();", 1),
        ("moe_gpu.rs", "let _release_guard = crate::event_profile::release_guard();", 1),
        ("moe_gpu.rs", "crate::event_profile::descent_start();", 1),
        ("moe_gpu.rs", "crate::event_profile::descent_end();", 1),
        ("moe_gpu.rs", "crate::event_profile::before(s, crate::event_profile::Stage::ShGate);", 1),
        ("moe_gpu.rs", "crate::event_profile::after(s, crate::event_profile::Stage::ShGate);", 1),
        ("moe_gpu.rs", "crate::event_profile::before(s, crate::event_profile::Stage::ShUp);", 1),
        ("moe_gpu.rs", "crate::event_profile::after(s, crate::event_profile::Stage::ShUp);", 1),
        ("moe_gpu.rs", "crate::event_profile::before(s, crate::event_profile::Stage::ShSilu);", 1),
        ("moe_gpu.rs", "crate::event_profile::after(s, crate::event_profile::Stage::ShSilu);", 1),
        ("moe_gpu.rs", "crate::event_profile::before(s, crate::event_profile::Stage::ShDown);", 1),
        ("moe_gpu.rs", "crate::event_profile::after(s, crate::event_profile::Stage::ShDown);", 1),
        ("moe_gpu.rs", "crate::event_profile::before(s, crate::event_profile::Stage::ShRouter);", 1),
        ("moe_gpu.rs", "crate::event_profile::after(s, crate::event_profile::Stage::ShRouter);", 1),
        ("moe_gpu.rs", "crate::event_profile::before(s, crate::event_profile::Stage::ShRouterMul);", 1),
        ("moe_gpu.rs", "crate::event_profile::after(s, crate::event_profile::Stage::ShRouterMul);", 1),
        ("moe_gpu.rs", "crate::event_profile::before(s, crate::event_profile::Stage::Sum);", 1),
        ("moe_gpu.rs", "crate::event_profile::after(s, crate::event_profile::Stage::Sum);", 1),
        ("experts_grade.rs", "crate::event_profile::before(s, crate::event_profile::Stage::ExpGateUp);", 1),
        ("experts_grade.rs", "crate::event_profile::after(s, crate::event_profile::Stage::ExpGateUp);", 1),
        ("experts_grade.rs", "crate::event_profile::before(s, crate::event_profile::Stage::ExpSilu);", 1),
        ("experts_grade.rs", "crate::event_profile::after(s, crate::event_profile::Stage::ExpSilu);", 1),
        ("experts_grade.rs", "crate::event_profile::before(s, crate::event_profile::Stage::ExpDown);", 1),
        ("experts_grade.rs", "crate::event_profile::after(s, crate::event_profile::Stage::ExpDown);", 1),
        ("experts_grade.rs", "crate::event_profile::before(s, crate::event_profile::Stage::ExpAcc);", 1),
        ("experts_grade.rs", "crate::event_profile::after(s, crate::event_profile::Stage::ExpAcc);", 1),
    ];

    fn source(n: &str) -> &'static str {
        match n {
            "modelo_gpu.rs" => include_str!("modelo_gpu.rs"),
            "experts_grade.rs" => include_str!("experts_grade.rs"),
            _ => include_str!("moe_gpu.rs"),
        }
    }

    #[test]
    fn each_mark_is_in_its_file_the_right_number_of_times_and_no_other_source_cites_the_module() {
        for (file, txt, n) in MARKS.iter() {
            let lines = production(source(file)).lines().filter(|l| l.trim() == *txt).count();
            assert_eq!(lines, *n, "{file}: {txt}");
        }
        // toda linha de produção que cita o módulo é uma das marcas acima, inteira
        for file in ["modelo_gpu.rs", "moe_gpu.rs", "experts_grade.rs"] {
            let valid: Vec<&str> = MARKS.iter().filter(|(a, _, _)| a == &file).map(|(_, t, _)| *t).collect();
            for l in production(source(file)).lines().filter(|l| l.contains("event_profile")) {
                assert!(valid.contains(&l.trim()) || l.trim_start().starts_with("//"), "{file}: linha com event_profile fora das marcas permitidas: {l:?}");
            }
        }
        // só o modelo lê a chave (`begin_step`): nenhuma outra fonte de lançamento chama `begin_step` nem toca a variável
        for file in ["camada_gpu.rs", "moe_gpu.rs", "atn_gpu.rs", "gdn_gpu.rs", "experts_grade.rs", "q8_gpu.rs", "gemv_despacho.rs", "rascunho_fixo.rs", "cache_experts.rs", "perfil_seg.rs"] {
            let src = match file {
                "camada_gpu.rs" => include_str!("camada_gpu.rs"),
                "atn_gpu.rs" => include_str!("atn_gpu.rs"),
                "gdn_gpu.rs" => include_str!("gdn_gpu.rs"),
                "q8_gpu.rs" => include_str!("q8_gpu.rs"),
                "gemv_despacho.rs" => include_str!("gemv_despacho.rs"),
                "rascunho_fixo.rs" => include_str!("rascunho_fixo.rs"),
                "cache_experts.rs" => include_str!("cache_experts.rs"),
                "perfil_seg.rs" => include_str!("perfil_seg.rs"),
                _ => source(file),
            };
            let p = production(src);
            assert!(!p.contains("event_profile::begin_step(") && !p.contains("LASTRO_EVENT_PROFILE") && !p.contains("event_profile::key("), "{file} must not read the events key");
        }
        // a chave é lida em UMA chamada de produção, neste módulo e em `begin_step`
        let m = production(include_str!("event_profile.rs"));
        assert_eq!(m.matches("var(\"LASTRO_EVENT_PROFILE\")").count(), 1);
        let i = m.find("pub fn begin_step(").unwrap();
        let end_i = i + m[i..].find("\n}\n").unwrap();
        assert!(m[i..end_i].contains("enabled(decode_with_logits, k, crate::encadeia::chave()? == crate::encadeia::ChaveEncadeia::On)"));
        // o curto-circuito: prefill e passo sem logits não leem a variável
        assert!(m[i..end_i].contains("if decode_with_logits {\n        let k = key()?;"));
        // o passo de amostragem só é lido com a chave de eventos ligada (e uma vez por passo, aqui)
        assert!(m[i..end_i].contains("if on { stride()? } else { 1 }"));
        assert_eq!(m.matches("var(\"LASTRO_EVENT_PROFILE_STRIDE\")").count(), 1);
        // a via fila só nasce da chave `queue` (e só com o passo ativo)
        assert!(m[i..end_i].contains("k == EventProfileKey::Queue,") && m[i..end_i].contains("Local { active, queue: active && queue, stride: stride_now, step_idx, ..Local::new() }"));
    }

    #[test]
    fn s3_marks_follow_launch_order_and_each_pair_wraps_its_launch() {
        let moe = production(include_str!("moe_gpu.rs"));
        let excerpt = |start_marker: &str, end_marker: &str| -> String {
            let i = moe.find(start_marker).unwrap_or_else(|| panic!("not found: {start_marker:?}"));
            let j = i + moe[i..].find(end_marker).unwrap_or_else(|| panic!("not found: {end_marker:?}"));
            moe[i..j].to_string()
        };
        let pos = |t: &str, x: &str| t.find(x).unwrap_or_else(|| panic!("not found: {x:?}"));
        let segment_src = excerpt("fn segmento_experts(", "fn experts(");
        // abre antes do primeiro lançamento; fecha depois da espera e antes da marca do S3 do cronômetro por segmento
        assert!(pos(&segment_src, "event_profile::open_layer();") < pos(&segment_src, "self.experts("));
        assert!(pos(&segment_src, "event_profile::descent_start();") < pos(&segment_src, "baixa_varias(") && pos(&segment_src, "baixa_varias(") < pos(&segment_src, "event_profile::descent_end();"));
        assert!(pos(&segment_src, "event_profile::descent_end();") < pos(&segment_src, "pend.esperou();") && pos(&segment_src, "pend.esperou();") < pos(&segment_src, "event_profile::close_layer();") && pos(&segment_src, "event_profile::close_layer();") < pos(&segment_src, "Seg::S3"));
        // via fila: entre `open_layer` e `descent_start` não há NENHUMA espera da stream no host (senão a retenção viraria impasse); a espera mora depois da liberação
        let between = &segment_src[pos(&segment_src, "event_profile::open_layer();")..pos(&segment_src, "event_profile::descent_start();")];
        for forbidden in ["esperou(", "synchronize", "baixa_varias(", "sincroniza", ".esperar"] {
            assert!(!between.contains(forbidden), "{forbidden} entre abre e descent_start: a via fila travaria");
        }
        // o erro (`?`) entre os dois sai do segmento e a liberação vem ANTES de `fecha_segmento` (que espera a stream)
        let blk = excerpt("fn bloco_encadeado(", "fn segmento_experts(");
        assert!(pos(&blk, "self.segmento_experts(") < pos(&blk, "event_profile::release();") && pos(&blk, "event_profile::release();") < pos(&blk, "fecha_segmento("));
        // a soma: ini, o lançamento, fim, e só depois a descida
        assert!(pos(&segment_src, "Stage::Sum);") < pos(&segment_src, "moe_soma(") && pos(&segment_src, "moe_soma(") < pos(&segment_src, "event_profile::after(s, crate::event_profile::Stage::Sum);") && pos(&segment_src, "event_profile::after(s, crate::event_profile::Stage::Sum);") < pos(&segment_src, "event_profile::descent_start();"));
        // shared: cada par em volta do seu kernel, na ordem dos 6
        let sh = excerpt("fn shared(", "\n    }\n");
        let order_names = ["ShGate", "ShUp", "ShSilu", "ShDown", "ShRouter", "ShRouterMul"];
        let launches = ["gemv_q8_sel_l(s, lanc, addr(&self.gate_sh)", "gemv_q8_sel_l(s, lanc, addr(&self.up_sh)", "moe_silu_mul(", "gemv_q8_sel_l(s, lanc, addr(&self.down_sh)", "moe_router(", "moe_porta("];
        for (k, (e, l)) in order_names.iter().zip(launches).enumerate() {
            let (a, b) = (format!("event_profile::before(s, crate::event_profile::Stage::{e});"), format!("event_profile::after(s, crate::event_profile::Stage::{e});"));
            assert!(pos(&sh, &a) < pos(&sh, l) && pos(&sh, l) < pos(&sh, &b), "{e}: the launch must sit between the two marks");
            if k + 1 < order_names.len() {
                assert!(pos(&sh, &b) < pos(&sh, &format!("event_profile::before(s, crate::event_profile::Stage::{});", order_names[k + 1])), "{e}: order of the shared kernels");
            }
        }
        // experts em grade: os 4 pares em volta de cada fase
        let g = production(include_str!("experts_grade.rs"));
        let i = g.find("pub unsafe fn lanca_experts(").unwrap();
        let g = &g[i..];
        let phases = [("ExpGateUp", "gemv_grade(s, lanc, &p_gu"), ("ExpSilu", "silu_grade("), ("ExpDown", "gemv_grade(s, lanc, &p_dn"), ("ExpAcc", "acc_grade(")];
        for (k, (e, l)) in phases.iter().enumerate() {
            let (a, b) = (format!("event_profile::before(s, crate::event_profile::Stage::{e});"), format!("event_profile::after(s, crate::event_profile::Stage::{e});"));
            assert!(pos(g, &a) < pos(g, l) && pos(g, l) < pos(g, &b), "{e}: the launch must sit between the two marks");
            if k + 1 < phases.len() {
                assert!(pos(g, &b) < pos(g, &format!("event_profile::before(s, crate::event_profile::Stage::{});", phases[k + 1].0)), "{e}: ordem das fases");
            }
        }
    }
}
