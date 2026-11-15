//! G6: instrumentação de PERFIL do motor do modelo completo (`modelo_gpu`, `camada_gpu`, `moe_gpu`, `gdn_gpu`, `atn_gpu`, `q8_gpu`,
//! `DispositivoCuda`). Critério: `qual-runs/G6-PERFIL-LASTRO-20261115/CRITERIO.md`.
//!
//! Três modos, escolhidos em tempo de execução ([`define_modo`]); o padrão é [`Modo::Desligado`]:
//! - `Desligado`: cada ponto de medida custa UMA leitura atômica relaxada e um desvio; o lançamento é exatamente o `sync_on` original.
//! - `Parede`: cada lançamento (`sync_op`), cada cópia do cache e cada trecho de CPU marcado é cronometrado com `Instant` (relógio
//!   monotônico do sistema). Nada é adicionado à stream da GPU: o que a GPU executa é idêntico ao do modo desligado.
//! - `Eventos`: como `Parede`, e cada lançamento de KERNEL é trocado por `async_on` entre dois `cuEventRecord` seguidos de
//!   `Stream::synchronize` (o `sync_on` faz `execute`, `synchronize`, `complete`; aqui é `execute`, `complete`, `synchronize`, a mesma
//!   ordem de submissão na mesma stream). Dá o tempo de GPU do lançamento (`ker_ns`), à custa de mais chamadas do driver por lançamento
//!   (o overhead é medido e declarado, não suposto).
//!
//! Nenhuma sonda lê nem escreve dado numérico: os resultados do modelo não dependem do modo (o teste `perfil_g6` confere o hash dos
//! logits entre modos). Estado em `thread_local` (o motor roda numa thread só); `MODO` é global.
//!
//! O que a instrumentação NÃO enxerga: o tempo entre o retorno de um lançamento e o início do próximo que não esteja marcado
//! (aparece como "não atribuído" no relatório: tempo da camada menos a soma das parcelas exclusivas) e o que o driver faz em
//! outras threads.
use cuda_core::Stream;
use cutile::cuda_async::device_operation::DeviceOp;
use cutile::cuda_async::error::DeviceError;
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;
use std::time::Instant;

/// Quantas camadas cabem na tabela; o último índice (`FORA`) é "fora de camada" (embedding, lm_head, tempo do token).
pub const MAX_CAM: usize = 64;
pub const FORA: usize = MAX_CAM;
/// Lançamento mais longo que isto (ns) conta como "lento" (suspeito de JIT/carga de módulo): 10 ms.
pub const LIMITE_LENTO_NS: u64 = 10_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Modo {
    Desligado = 0,
    Parede = 1,
    Eventos = 2,
}

static MODO: AtomicU8 = AtomicU8::new(0);

pub fn define_modo(m: Modo) {
    MODO.store(m as u8, Ordering::Relaxed);
}

#[inline]
pub fn modo() -> Modo {
    match MODO.load(Ordering::Relaxed) {
        1 => Modo::Parede,
        2 => Modo::Eventos,
        _ => Modo::Desligado,
    }
}

#[inline]
fn ativo() -> bool {
    MODO.load(Ordering::Relaxed) != 0
}

/// Componente do modelo a que o tempo é atribuído (definido por [`escopo`] nos chamadores).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Comp {
    Outro = 0,
    Embedding,
    Norma,
    GdnProj,
    GdnNucleo,
    AtnProj,
    AtnNucleo,
    Roteador,
    Experts,
    Shared,
    MoeSoma,
    LmHead,
    Cache,
}
pub const N_COMP: usize = 13;
pub const NOMES_COMP: [&str; N_COMP] =
    ["outro", "embedding", "norma", "gdn_proj", "gdn_nucleo", "atn_proj", "atn_nucleo", "roteador", "experts", "shared", "moe_soma", "lm_head", "cache"];

/// O que foi cronometrado. Os `Cache*` (exceto `CachePedir` que é INCLUSIVO) e as quatro primeiras são EXCLUSIVOS entre si; `Camada` e
/// `Token` são totais (inclusivos) e servem de denominador.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Op {
    /// lançamento de kernel esperado (`sync_on`): lançar + executar + esperar
    Kernel = 0,
    /// alocação/zeragem de tensor na GPU (`api::zeros`)
    Aloca,
    /// cópia host para device pequena (`copy_host_vec_to_device`)
    Sobe,
    /// cópia device para host pequena (`copy_device_to_host_vec`)
    Baixa,
    /// `Stream::synchronize` explícito
    Sync,
    /// trecho de CPU marcado (roteamento, somas, conferências, tabela do RoPE, dequantização do embedding)
    Cpu,
    /// `CacheExperts::pedir` inteiro (INCLUSIVO: contém `CacheMemcpy`, `CacheH2D`, `CacheEspera`, `CacheSync`)
    CachePedir,
    /// cópia host (mmap do GGUF) para a área fixada de staging
    CacheMemcpy,
    /// `cuMemcpyHtoDAsync` + `cuEventRecord` (enfileirar)
    CacheH2D,
    /// `cuEventSynchronize` esperando a região do staging ficar livre
    CacheEspera,
    /// `cuStreamSynchronize` no fim do `pedir` (espera as cópias enfileiradas)
    CacheSync,
    /// `CacheExperts::liberar`
    CacheLiberar,
    /// total de uma camada (INCLUSIVO)
    Camada,
    /// total de um token, incluindo embedding e lm_head (INCLUSIVO)
    Token,
}
pub const N_OP: usize = 14;
pub const NOMES_OP: [&str; N_OP] =
    ["kernel", "aloca", "sobe", "baixa", "sync", "cpu", "cache_pedir", "cache_memcpy", "cache_h2d", "cache_espera", "cache_sync", "cache_liberar", "camada", "token"];

impl Op {
    pub fn inclusivo(self) -> bool {
        matches!(self, Op::CachePedir | Op::Camada | Op::Token)
    }
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct Celula {
    n: u64,
    soma_ns: u64,
    max_ns: u64,
    primeiro_ns: u64,
    lentas: u64,
    ker_ns: u64,
    /// tempo de host do `async_on` (preparar e lançar), só no modo eventos
    lanc_ns: u64,
    /// soma POR AMOSTRA de `ker - lanc` com piso zero (a estimativa de execução da R3)
    est_ns: u64,
    /// quantas amostras de eventos VÁLIDAS entraram em `ker_ns`
    ker_n: u64,
}

/// Contagem do cache por camada (hit, miss admitido, bypass) e bytes que vieram do host.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct ContLote {
    pub lotes: u64,
    pub hits: u64,
    pub misses: u64,
    pub bypass: u64,
    pub bytes_miss: u64,
}

struct Estado {
    cel: Vec<Celula>,
    lotes: Vec<ContLote>,
    ev: Option<(usize, usize)>,
}

impl Estado {
    fn novo() -> Self {
        Estado { cel: vec![Celula::default(); (MAX_CAM + 1) * N_COMP * N_OP], lotes: vec![ContLote::default(); MAX_CAM + 1], ev: None }
    }
}

thread_local! {
    static EST: RefCell<Estado> = RefCell::new(Estado::novo());
    static FALHAS_EV: Cell<u64> = const { Cell::new(0) };
    static CAM: Cell<usize> = const { Cell::new(FORA) };
    static COMP: Cell<Comp> = const { Cell::new(Comp::Outro) };
}

#[inline]
fn indice(cam: usize, c: Comp, o: Op) -> usize {
    (cam.min(FORA) * N_COMP + c as usize) * N_OP + o as usize
}

/// `ker` = `(b - a entre eventos, tempo de host do async_on)` de uma amostra VÁLIDA, ou `None`.
fn registra(c: Comp, o: Op, ns: u64, ker: Option<(u64, u64)>) {
    let cam = CAM.with(|x| x.get());
    EST.with(|e| {
        let mut e = e.borrow_mut();
        let k = &mut e.cel[indice(cam, c, o)];
        if k.n == 0 {
            k.primeiro_ns = ns;
        }
        k.n += 1;
        k.soma_ns = k.soma_ns.saturating_add(ns);
        k.max_ns = k.max_ns.max(ns);
        if ns > LIMITE_LENTO_NS {
            k.lentas += 1;
        }
        if let Some((kn, ln)) = ker {
            k.ker_ns = k.ker_ns.saturating_add(kn);
            k.lanc_ns = k.lanc_ns.saturating_add(ln);
            k.est_ns = k.est_ns.saturating_add(kn.saturating_sub(ln));
            k.ker_n += 1;
        }
    });
}

/// Camada em curso (chamado pelo modelo antes de cada camada e com `None` depois).
#[inline]
pub fn define_camada(il: Option<usize>) {
    if ativo() {
        CAM.with(|x| x.set(il.map_or(FORA, |v| v.min(FORA - 1))));
    }
}

/// Define o componente corrente até o fim do escopo (o anterior é restaurado no `drop`). Inerte com o perfil desligado.
pub struct Escopo(Option<Comp>);
#[inline]
pub fn escopo(c: Comp) -> Escopo {
    if !ativo() {
        return Escopo(None);
    }
    Escopo(Some(COMP.with(|x| x.replace(c))))
}
impl Drop for Escopo {
    fn drop(&mut self) {
        if let Some(a) = self.0 {
            COMP.with(|x| x.set(a));
        }
    }
}

/// Cronômetro de um trecho (host ou GPU): registra no `drop`, no componente do escopo corrente ou no dado.
pub struct Medida(Option<(Instant, Comp, Op)>);
/// Mede um trecho no componente do escopo corrente.
#[inline]
pub fn mede(o: Op) -> Medida {
    if !ativo() {
        return Medida(None);
    }
    Medida(Some((Instant::now(), COMP.with(|x| x.get()), o)))
}
/// Mede um trecho de CPU atribuído ao componente `c` (sem mudar o escopo).
#[inline]
pub fn cpu(c: Comp) -> Medida {
    if !ativo() {
        return Medida(None);
    }
    Medida(Some((Instant::now(), c, Op::Cpu)))
}
/// Mede um trecho de cache (componente `Cache`).
#[inline]
pub fn cache(o: Op) -> Medida {
    if !ativo() {
        return Medida(None);
    }
    Medida(Some((Instant::now(), Comp::Cache, o)))
}
impl Drop for Medida {
    fn drop(&mut self) {
        if let Some((t0, c, o)) = self.0 {
            registra(c, o, t0.elapsed().as_nanos().min(u64::MAX as u128) as u64, None);
        }
    }
}

/// Registra um lote do cache (chamado por `com_lote`): contagem por camada.
pub fn conta_lote(camada: usize, hits: u64, misses: u64, bypass: u64, bytes_miss: u64) {
    if !ativo() {
        return;
    }
    EST.with(|e| {
        let mut e = e.borrow_mut();
        let k = &mut e.lotes[camada.min(FORA)];
        k.lotes += 1;
        k.hits += hits;
        k.misses += misses;
        k.bypass += bypass;
        k.bytes_miss += bytes_miss;
    });
}

/// `Stream::synchronize` explícito (cronometrado como `Op::Sync`).
///
/// # Safety
/// As mesmas de `Stream::synchronize`.
#[inline]
pub unsafe fn sincroniza(s: &Arc<Stream>) -> Result<(), cuda_core::DriverError> {
    if !ativo() {
        return unsafe { s.synchronize() };
    }
    let _m = mede(Op::Sync);
    unsafe { s.synchronize() }
}

/// Trocar `.sync_on(s)` por `.sync_op(s, Op::...)`: com o perfil desligado é exatamente `sync_on`.
pub trait SyncOp: DeviceOp + Sized {
    fn sync_op(self, s: &Arc<Stream>, o: Op) -> Result<<Self as DeviceOp>::Output, DeviceError>;
}

impl<T: DeviceOp> SyncOp for T {
    #[inline]
    fn sync_op(self, s: &Arc<Stream>, o: Op) -> Result<<Self as DeviceOp>::Output, DeviceError> {
        let m = modo();
        if m == Modo::Desligado {
            return self.sync_on(s);
        }
        let comp = COMP.with(|x| x.get());
        let t0 = Instant::now();
        let mut ker = None;
        let r = if m == Modo::Eventos && o == Op::Kernel {
            let (r, k) = eventos_kernel(self, s);
            if k.is_none() {
                // falha de evento: NÃO vira tempo zero; a amostra é contada como inválida e o teste invalida o modo eventos
                FALHAS_EV.with(|x| x.set(x.get() + 1));
            }
            ker = k;
            r
        } else {
            self.sync_on(s)
        };
        registra(comp, o, t0.elapsed().as_nanos().min(u64::MAX as u128) as u64, ker);
        r
    }
}

/// Quantas amostras de eventos falharam (criação, gravação ou leitura) desde o último [`zera_falhas_eventos`]. Qualquer valor acima de zero
/// invalida o modo eventos do pedido (o teste declara SEM PROVA); nunca vira tempo de GPU zero.
pub fn falhas_eventos() -> u64 {
    FALHAS_EV.with(|x| x.get())
}

pub fn zera_falhas_eventos() {
    FALHAS_EV.with(|x| x.set(0));
}

/// `execute` + `complete` + `synchronize` entre dois eventos. Devolve `(b - a em ns, tempo de host do async_on em ns)` se TODA a medida
/// funcionou, senão `None`. O evento `a` é gravado numa stream ociosa (o motor espera a stream a cada lançamento), logo `b - a` INCLUI a
/// preparação e o lançamento no host; o tempo de host do `async_on` é medido à parte (`lanc`) para o relatório separar os dois.
fn eventos_kernel<T: DeviceOp>(op: T, s: &Arc<Stream>) -> (Result<<T as DeviceOp>::Output, DeviceError>, Option<(u64, u64)>) {
    use cuda_core::sys::*;
    let par = EST.with(|e| {
        let mut e = e.borrow_mut();
        if e.ev.is_none() {
            let (mut a, mut b): (CUevent, CUevent) = (std::ptr::null_mut(), std::ptr::null_mut());
            // SAFETY: cria dois eventos com cronometragem (flags 0); o contexto da GPU está ativo na thread (o motor só roda assim).
            let ok = unsafe {
                if cuEventCreate(&mut a, 0) != cudaError_enum_CUDA_SUCCESS {
                    false
                } else if cuEventCreate(&mut b, 0) != cudaError_enum_CUDA_SUCCESS {
                    cuEventDestroy_v2(a);
                    false
                } else {
                    true
                }
            };
            if ok {
                e.ev = Some((a as usize, b as usize));
            }
        }
        e.ev
    });
    let Some((a, b)) = par else {
        // sem eventos: o lançamento segue normal, mas a amostra é INVÁLIDA (contada em `falhas_eventos`)
        return (op.sync_on(s), None);
    };
    let (a, b) = (a as CUevent, b as CUevent);
    let st = s.cu_stream();
    // SAFETY: `a` e `b` são eventos deste módulo; o lançamento e a espera são na mesma stream, em ordem; `async_on` não retém recursos,
    // e o `synchronize` seguinte espera tudo antes de qualquer tensor sair de escopo (como no `sync_on`).
    unsafe {
        let ra = cuEventRecord(a, st);
        let t_l = Instant::now();
        let r = op.async_on(s);
        let lanc = t_l.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        let rb = cuEventRecord(b, st);
        if let Err(e) = s.synchronize() {
            return (Err(DeviceError::from(e)), None);
        }
        let mut ms = 0f32;
        let ns = if ra == cudaError_enum_CUDA_SUCCESS && rb == cudaError_enum_CUDA_SUCCESS && cuEventElapsedTime_v2(&mut ms, a, b) == cudaError_enum_CUDA_SUCCESS && ms >= 0.0 {
            Some(((ms as f64 * 1.0e6) as u64, lanc))
        } else {
            None
        };
        (r, ns)
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Saída

/// Uma linha da tabela: camada (`-1` = fora de camada), componente, operação e estatísticas.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Linha {
    pub camada: i32,
    pub comp: &'static str,
    pub op: &'static str,
    pub inclusivo: bool,
    pub n: u64,
    pub soma_ns: u64,
    pub max_ns: u64,
    pub primeiro_ns: u64,
    pub lentas: u64,
    pub ker_ns: u64,
    pub lanc_ns: u64,
    pub est_ns: u64,
    pub ker_n: u64,
}

/// Devolve as células com `n > 0` e ZERA o acumulador (inclusive a contagem do cache).
pub fn tira() -> (Vec<Linha>, Vec<ContLote>) {
    EST.with(|e| {
        let mut e = e.borrow_mut();
        let mut v = Vec::new();
        for cam in 0..=MAX_CAM {
            for c in 0..N_COMP {
                for o in 0..N_OP {
                    let k = e.cel[(cam * N_COMP + c) * N_OP + o];
                    if k.n > 0 {
                        let op = OPS[o];
                        v.push(Linha {
                            camada: if cam == FORA { -1 } else { cam as i32 },
                            comp: NOMES_COMP[c],
                            op: NOMES_OP[o],
                            inclusivo: op.inclusivo(),
                            n: k.n,
                            soma_ns: k.soma_ns,
                            max_ns: k.max_ns,
                            primeiro_ns: k.primeiro_ns,
                            lentas: k.lentas,
                            ker_ns: k.ker_ns,
                            lanc_ns: k.lanc_ns,
                            est_ns: k.est_ns,
                            ker_n: k.ker_n,
                        });
                    }
                }
            }
        }
        let lotes = e.lotes.clone();
        e.cel.iter_mut().for_each(|k| *k = Celula::default());
        e.lotes.iter_mut().for_each(|k| *k = ContLote::default());
        (v, lotes)
    })
}

/// Zera sem devolver.
pub fn zera() {
    let _ = tira();
}

const OPS: [Op; N_OP] = [
    Op::Kernel,
    Op::Aloca,
    Op::Sobe,
    Op::Baixa,
    Op::Sync,
    Op::Cpu,
    Op::CachePedir,
    Op::CacheMemcpy,
    Op::CacheH2D,
    Op::CacheEspera,
    Op::CacheSync,
    Op::CacheLiberar,
    Op::Camada,
    Op::Token,
];

pub const CABECALHO_FASES: &str = "perfil\tpedido\tmodo\tdescartado\tfase\tcamada\tcomponente\toperacao\tinclusivo\tn\tsoma_ms\tmax_ms\tprimeiro_ms\tlentas\tker_ms\tlanc_ms\test_ms\tker_n\n";
pub const CABECALHO_LOTES: &str = "perfil\tpedido\tmodo\tdescartado\tfase\tcamada\tlotes\thits\tmisses\tbypass\tbytes_miss\n";

fn ms(ns: u64) -> String {
    format!("{:.6}", ns as f64 / 1.0e6)
}

/// Linhas TSV da tabela `fases` (uma por célula). `ker_ms` é `NA` fora do modo eventos ou em operação que não é kernel.
pub fn tsv_fases(perfil: &str, pedido: usize, modo_: &str, descartado: bool, fase: &str, linhas: &[Linha]) -> String {
    let mut s = String::new();
    for l in linhas {
        let ev = modo_ == "eventos" && l.op == "kernel";
        let (ker, lanc, est, kn) = if ev { (ms(l.ker_ns), ms(l.lanc_ns), ms(l.est_ns), l.ker_n.to_string()) } else { ("NA".to_string(), "NA".to_string(), "NA".to_string(), "NA".to_string()) };
        s.push_str(&format!(
            "{perfil}\t{pedido}\t{modo_}\t{}\t{fase}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{ker}\t{lanc}\t{est}\t{kn}\n",
            descartado as u8,
            l.camada,
            l.comp,
            l.op,
            l.inclusivo as u8,
            l.n,
            ms(l.soma_ns),
            ms(l.max_ns),
            ms(l.primeiro_ns),
            l.lentas
        ));
    }
    s
}

pub fn tsv_lotes(perfil: &str, pedido: usize, modo_: &str, descartado: bool, fase: &str, lotes: &[ContLote]) -> String {
    let mut s = String::new();
    for (cam, k) in lotes.iter().enumerate() {
        if k.lotes == 0 {
            continue;
        }
        let c: i64 = if cam == FORA { -1 } else { cam as i64 };
        s.push_str(&format!("{perfil}\t{pedido}\t{modo_}\t{}\t{fase}\t{c}\t{}\t{}\t{}\t{}\t{}\n", descartado as u8, k.lotes, k.hits, k.misses, k.bypass, k.bytes_miss));
    }
    s
}

/// Soma (ns) das parcelas EXCLUSIVAS (a MESMA definição da R2 e do analisador: `cache_pedir` entra só com o que não está em suas quatro
/// sub-operações, `max(pedir - subs, 0)`), o total `Token` (denominador) e o total `Camada`. `(exclusivo, token, camada_total)`.
pub fn somas(linhas: &[Linha]) -> (u64, u64, u64) {
    let (mut excl, mut tok, mut cam, mut pedir, mut subs) = (0u64, 0u64, 0u64, 0u64, 0u64);
    for l in linhas {
        match l.op {
            "token" => tok += l.soma_ns,
            "camada" => cam += l.soma_ns,
            "cache_pedir" => pedir += l.soma_ns,
            "cache_memcpy" | "cache_h2d" | "cache_espera" | "cache_sync" => {
                subs += l.soma_ns;
                excl += l.soma_ns;
            }
            _ if !l.inclusivo => excl += l.soma_ns,
            _ => {}
        }
    }
    (excl + pedir.saturating_sub(subs), tok, cam)
}

/// Contadores do processo (Linux): faltas de página menores/maiores e tempo de CPU em ticks (100 Hz declarado).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProcStat {
    pub minflt: u64,
    pub majflt: u64,
    pub utime: u64,
    pub stime: u64,
}

pub fn proc_stat() -> Option<ProcStat> {
    parse_proc_stat(&std::fs::read_to_string("/proc/self/stat").ok()?)
}

/// Os campos 10, 12, 14 e 15 de `/proc/<pid>/stat`, contados depois do último `)` (o nome do processo pode ter espaço e parêntese).
pub fn parse_proc_stat(txt: &str) -> Option<ProcStat> {
    let resto = &txt[txt.rfind(')')? + 1..];
    let f: Vec<&str> = resto.split_whitespace().collect();
    let g = |i: usize| f.get(i).and_then(|v| v.parse::<u64>().ok());
    Some(ProcStat { minflt: g(7)?, majflt: g(9)?, utime: g(11)?, stime: g(12)? })
}

/// Custo de UMA sonda de parede (par `Instant` + registro) em ns, medido sem GPU: `n` repetições. O modo é restaurado.
pub fn custo_sonda_ns(n: u32) -> f64 {
    let anterior = modo();
    define_modo(Modo::Parede);
    let t0 = Instant::now();
    for _ in 0..n {
        let _m = cpu(Comp::Outro);
    }
    let total = t0.elapsed().as_nanos() as f64;
    define_modo(anterior);
    zera();
    total / n.max(1) as f64
}

/// Custo (ns) de gravar dois eventos e ler o tempo entre eles numa stream OCIOSA: o acréscimo por lançamento de kernel do modo eventos
/// (sem contar a conversão `sync_on` para `async_on` + `synchronize`, que é o mesmo trabalho). Usa a GPU só com eventos vazios.
pub fn custo_eventos_ns(s: &Arc<Stream>, n: u32) -> Option<f64> {
    use cuda_core::sys::*;
    let (mut a, mut b): (CUevent, CUevent) = (std::ptr::null_mut(), std::ptr::null_mut());
    // SAFETY: eventos próprios, criados e destruídos aqui; stream ociosa do chamador; contexto ativo na thread.
    unsafe {
        if cuEventCreate(&mut a, 0) != cudaError_enum_CUDA_SUCCESS || cuEventCreate(&mut b, 0) != cudaError_enum_CUDA_SUCCESS {
            return None;
        }
        let st = s.cu_stream();
        let t0 = Instant::now();
        let mut ok = true;
        for _ in 0..n {
            let mut ms = 0f32;
            ok &= cuEventRecord(a, st) == cudaError_enum_CUDA_SUCCESS && cuEventRecord(b, st) == cudaError_enum_CUDA_SUCCESS;
            ok &= cuEventSynchronize(b) == cudaError_enum_CUDA_SUCCESS && cuEventElapsedTime_v2(&mut ms, a, b) == cudaError_enum_CUDA_SUCCESS;
        }
        let total = t0.elapsed().as_nanos() as f64;
        cuEventDestroy_v2(a);
        cuEventDestroy_v2(b);
        if ok {
            Some(total / n.max(1) as f64)
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    /// O modo é global: os testes que o mudam rodam um de cada vez.
    static TRAVA: Mutex<()> = Mutex::new(());

    #[test]
    fn desligado_nao_registra_nada() {
        let _t = TRAVA.lock().unwrap_or_else(|e| e.into_inner());
        define_modo(Modo::Desligado);
        zera();
        {
            let _e = escopo(Comp::Experts);
            let _m = mede(Op::Kernel);
            let _c = cpu(Comp::Roteador);
        }
        conta_lote(3, 1, 2, 3, 4);
        let (v, l) = tira();
        assert!(v.is_empty());
        assert!(l.iter().all(|k| *k == ContLote::default()));
    }

    #[test]
    fn parede_registra_por_camada_componente_e_operacao_e_o_tira_zera() {
        let _t = TRAVA.lock().unwrap_or_else(|e| e.into_inner());
        define_modo(Modo::Parede);
        zera();
        define_camada(Some(7));
        {
            let _e = escopo(Comp::Experts);
            let _m = mede(Op::Kernel);
        }
        {
            let _c = cpu(Comp::Roteador);
        }
        define_camada(None);
        {
            let _m = cache(Op::CacheSync);
        }
        conta_lote(7, 5, 2, 1, 4096);
        define_modo(Modo::Desligado);
        let (v, l) = tira();
        assert_eq!(v.len(), 3);
        let k = v.iter().find(|x| x.camada == 7 && x.comp == "experts" && x.op == "kernel").expect("kernel do experts na camada 7");
        assert_eq!(k.n, 1);
        assert!(v.iter().any(|x| x.camada == 7 && x.comp == "roteador" && x.op == "cpu"));
        assert!(v.iter().any(|x| x.camada == -1 && x.comp == "cache" && x.op == "cache_sync"));
        assert_eq!(l[7], ContLote { lotes: 1, hits: 5, misses: 2, bypass: 1, bytes_miss: 4096 });
        assert!(tira().0.is_empty(), "o tira zera");
    }

    #[test]
    fn escopo_aninhado_restaura_o_anterior() {
        let _t = TRAVA.lock().unwrap_or_else(|e| e.into_inner());
        define_modo(Modo::Parede);
        zera();
        {
            let _a = escopo(Comp::Shared);
            {
                let _b = escopo(Comp::LmHead);
                let _m = mede(Op::Cpu);
            }
            let _m = mede(Op::Cpu);
        }
        let _m = mede(Op::Cpu);
        drop(_m);
        define_modo(Modo::Desligado);
        let (v, _) = tira();
        let comp = |c: &str| v.iter().find(|x| x.comp == c).map(|x| x.n);
        assert_eq!(comp("lm_head"), Some(1));
        assert_eq!(comp("shared"), Some(1));
        assert_eq!(comp("outro"), Some(1));
    }

    #[test]
    fn tsv_tem_as_colunas_do_cabecalho_e_ker_so_no_modo_eventos() {
        let _t = TRAVA.lock().unwrap_or_else(|e| e.into_inner());
        let l = Linha { camada: 3, comp: "experts", op: "kernel", inclusivo: false, n: 4, soma_ns: 2_000_000, max_ns: 900_000, primeiro_ns: 100_000, lentas: 0, ker_ns: 1_500_000, lanc_ns: 400_000, est_ns: 1_100_000, ker_n: 4 };
        let ncol = CABECALHO_FASES.trim_end().split('\t').count();
        for m in ["parede", "eventos"] {
            let t = tsv_fases("base", 2, m, false, "decode", std::slice::from_ref(&l));
            assert_eq!(t.trim_end().split('\t').count(), ncol, "{t}");
        }
        assert!(tsv_fases("base", 2, "parede", false, "decode", std::slice::from_ref(&l)).trim_end().ends_with("\tNA\tNA\tNA\tNA"));
        assert!(tsv_fases("base", 2, "eventos", false, "decode", std::slice::from_ref(&l)).trim_end().ends_with("\t1.500000\t0.400000\t1.100000\t4"));
        let lotes = vec![ContLote { lotes: 2, hits: 10, misses: 4, bypass: 2, bytes_miss: 99 }; 2];
        let t = tsv_lotes("p3", 1, "parede", true, "prefill", &lotes);
        assert_eq!(t.lines().count(), 2);
        assert_eq!(t.lines().next().unwrap().split('\t').count(), CABECALHO_LOTES.trim_end().split('\t').count());
    }

    #[test]
    fn somas_separa_exclusivo_de_inclusivo() {
        let _t = TRAVA.lock().unwrap_or_else(|e| e.into_inner());
        let mk = |op: &'static str, inc: bool, ns: u64| Linha { camada: 0, comp: "outro", op, inclusivo: inc, n: 1, soma_ns: ns, max_ns: ns, primeiro_ns: ns, lentas: 0, ker_ns: 0, lanc_ns: 0, est_ns: 0, ker_n: 0 };
        let v = vec![mk("kernel", false, 10), mk("cpu", false, 5), mk("cache_pedir", true, 100), mk("camada", true, 50), mk("token", true, 70)];
        assert_eq!(somas(&v), (15 + 100, 70, 50), "sem sub-operacoes, todo o cache_pedir e exclusivo");
        // os mesmos numeros do autoteste do analisador: pedido 30, subs 10 + 5 (+ cpu 5 + kernel 40) = 40 + 5 + 15 + 10 + ... = 75
        let w = vec![mk("kernel", false, 40), mk("cpu", false, 5), mk("cache_pedir", true, 30), mk("cache_memcpy", false, 10), mk("cache_sync", false, 5), mk("token", true, 100)];
        assert_eq!(somas(&w).0, 40 + 5 + 10 + 5 + (30 - 15));
        let so_subs = vec![mk("cache_pedir", true, 10), mk("cache_memcpy", false, 12)];
        assert_eq!(somas(&so_subs).0, 12, "pedir menor que as subs nao fica negativo");
    }

    #[test]
    fn amostra_de_evento_invalida_nao_vira_zero_e_a_valida_acumula_ker_e_lancamento() {
        let _t = TRAVA.lock().unwrap_or_else(|e| e.into_inner());
        define_modo(Modo::Parede);
        zera();
        zera_falhas_eventos();
        registra(Comp::Experts, Op::Kernel, 1000, Some((800, 300)));
        registra(Comp::Experts, Op::Kernel, 1000, Some((3, 1)));
        registra(Comp::Experts, Op::Kernel, 1000, Some((1, 2))); // lanc > ker: a amostra conta 0, nao desconta das outras
        registra(Comp::Experts, Op::Kernel, 1000, None); // amostra sem evento: conta a chamada, NAO conta amostra de GPU
        define_modo(Modo::Desligado);
        let (v, _) = tira();
        let k = v.iter().find(|x| x.op == "kernel").unwrap();
        assert_eq!((k.n, k.ker_n, k.ker_ns, k.lanc_ns, k.est_ns), (4, 3, 804, 303, 500 + 2 + 0));
        FALHAS_EV.with(|x| x.set(2));
        assert_eq!(falhas_eventos(), 2);
        zera_falhas_eventos();
        assert_eq!(falhas_eventos(), 0);
    }

    #[test]
    fn proc_stat_le_depois_do_ultimo_parentese() {
        let _t = TRAVA.lock().unwrap_or_else(|e| e.into_inner());
        let txt = "1234 (nome com ) espaco) S 1 2 3 4 5 6 111 8 222 10 333 444 0 0 20";
        assert_eq!(parse_proc_stat(txt), Some(ProcStat { minflt: 111, majflt: 222, utime: 333, stime: 444 }));
        assert_eq!(parse_proc_stat("sem parenteses"), None);
        assert_eq!(parse_proc_stat("1 (a) S 1"), None);
    }

    #[test]
    fn custo_da_sonda_e_finito_e_restaura_o_modo() {
        let _t = TRAVA.lock().unwrap_or_else(|e| e.into_inner());
        define_modo(Modo::Desligado);
        let c = custo_sonda_ns(2000);
        assert!(c.is_finite() && c > 0.0);
        assert_eq!(modo(), Modo::Desligado);
    }
}
