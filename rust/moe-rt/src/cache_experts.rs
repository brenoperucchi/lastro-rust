//! G3b: cache REAL de experts quantizados (Q8_0) na GPU, para o modelo maior que a placa (Groot-19B-A3B, fase A).
//!
//! Plano: `docs/PLANO-fase-modelo-maior-que-a-placa-20261114.md`, linhas G3a/G3b. O simulador (`cache_sim`) fixou a política e os
//! tamanhos; este módulo é a versão que mexe em memória de verdade.
//!
//! # Desenho
//! - **Item = um expert inteiro de uma camada** (gate + up + down), a soma das três fatias contíguas por expert dos tensores 3D
//!   `blk.N.ffn_{gate,up,down}_exps.weight`. Os tamanhos vêm do índice REAL do GGUF por (camada, tensor) ([`FonteExperts`]), nada fixo.
//! - **Orçamento em BYTES** ([`ConfigCache::orcamento_bytes`]); o número de slots é só consequência e só diagnóstico
//!   ([`Diagnostico`]). **Pools por classe de tamanho**: a classe é o tamanho total do expert; o orçamento é dividido entre as classes
//!   em proporção ao total de bytes de experts de cada uma (a mesma regra de `Particao::PorClasse` do simulador); cada pool é uma
//!   única alocação de device com `slots = cap / tamanho` fatias contíguas. Com o Groot há uma classe só (3.342.336 bytes).
//! - **Slot = fatia contígua** com gate, up e down nessa ordem, que é exatamente o layout de [`crate::q8_gpu::LayoutExpert`]: o
//!   endereço do slot vai direto em `gemv_q8_expert(.., fatia_addr = slot, e = 0, ..)`.
//! - **Backing em mmap do GGUF** ([`Mmap`], somente leitura, `MAP_PRIVATE`): o modelo não é duplicado em RAM; as páginas vêm do cache de
//!   páginas do kernel. Nada é copiado para um `Vec` do tamanho do modelo.
//! - **Staging pinned LIMITADO**: o [`DispositivoCuda`] tem um anel de `R = 4` regiões pinned (total `staging_bytes`, configurável, no
//!   mínimo o maior expert, como no simulador). Cada cópia mmap -> região -> device passa por pedaços de uma região; antes de
//!   reescrever uma região o anel espera o evento da cópia anterior que a usava. O staging nunca cresce com o modelo.
//! - **Proteção**: os experts de um [`Lote`] ficam EM USO (contador de pinos) até [`CacheExperts::liberar`]; nenhuma política despeja
//!   um expert em uso. Cada slot tem uma GERAÇÃO que sobe a cada reatribuição; uma [`Entrada`] velha (de um expert já despejado)
//!   falha em [`CacheExperts::valida`] em vez de apontar para bytes de outro expert. O parâmetro `geracao` de [`CacheExperts::pedir`] é
//!   a geração do motor (chunk de prefill ou token de decode) e fica registrada por item (diagnóstico e política de geração futura).
//! - **Bypass**: a falta que não pode ser admitida (política, ou tudo que poderia sair está em uso) passa por uma ÁREA DE POUSO na VRAM
//!   (`pouso_bytes`, fora do orçamento do cache, contada em [`CacheExperts::bytes_vram`]); fica em uso até `liberar`. Pouso cheio é
//!   erro limpo ([`ErroCache::PousoCheio`]) e o pedido volta atrás sem deixar pino.
//!
//! # Política (escolhida conforme o simulador G3a)
//! [`PoliticaCache::SemDespejoNoPrefill`]: no PREFILL só admite com slot livre (senão bypass; nada é despejado); no DECODE, LRU entre os
//! itens fora de uso. Motivo (`qual-runs/G3A-SIMULADOR-20261114/RELATORIO.md`): o prefill varre as 40 camadas ciclicamente e o LRU,
//! LFU, protegida e segmentada ficam com 0% de acerto nele; evitar o despejo na varredura capturou 72% a 90% do ganho do oráculo
//! (MIN) sobre o LRU no p3 `chunk512` (52,3 GB totais contra 76,6 do LRU e 49,2 do MIN em 6 GiB), e no decode (LRU) e no prefill
//! `inteiro` fica no nível do LRU, com 0 custo de complexidade. As demais políticas do simulador empatam com o LRU no decode curto
//! que existe como traço; não há razão medida para pagar a mais. [`PoliticaCache::Lru`] existe para comparação com o simulador.
//! O MIN não é implementável (precisa do futuro). Decisões idênticas às do simulador são conferidas em teste (eventos, faltas, bytes).
//!
//! Este módulo NÃO integra o cache ao motor (G4) e não sobrepõe cópia com cálculo: `pedir` espera a stream de cópia terminar antes de
//! devolver o lote (correto e simples; a sobreposição é assunto do G4).
#![allow(unsafe_code)]
use crate::cache_sim::{Catalogo, Evento, Fase, Metricas};
use crate::gguf::ConjuntoGguf;
use crate::q8_gpu::LayoutExpert;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::fs::File;
use std::os::fd::AsRawFd;
use std::sync::Arc;

/// Id do tipo Q8_0 no GGUF.
const TIPO_Q8_0: u32 = 8;
const NOMES: [&str; 3] = ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"];

// ---------------------------------------------------------------------------------------------------------------------
// Erros

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ErroCache {
    /// O orçamento, o pouso ou o staging não comportam o que o modelo exige (falha na construção, nada foi mantido).
    NaoCabe(String),
    /// Índice do GGUF fora do esperado (tensor ausente, tipo, forma).
    Fonte(String),
    /// Pedido inválido (camada ou expert fora do intervalo, expert repetido no lote).
    Pedido(String),
    /// Mais faltas sem slot do que a área de pouso comporta.
    PousoCheio { precisa: usize, cabe: usize },
    /// Entrada de um expert que já não está no slot (despejado/reatribuído).
    EntradaVelha,
    /// Falha do dispositivo (CUDA ou mmap).
    Dispositivo(String),
}

impl std::fmt::Display for ErroCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ErroCache::NaoCabe(m) => write!(f, "cache_experts: não cabe: {m}"),
            ErroCache::Fonte(m) => write!(f, "cache_experts: fonte: {m}"),
            ErroCache::Pedido(m) => write!(f, "cache_experts: pedido inválido: {m}"),
            ErroCache::PousoCheio { precisa, cabe } => write!(f, "cache_experts: área de pouso cheia ({precisa} faltas sem slot, cabem {cabe})"),
            ErroCache::EntradaVelha => write!(f, "cache_experts: entrada de um expert que já foi despejado do slot"),
            ErroCache::Dispositivo(m) => write!(f, "cache_experts: dispositivo: {m}"),
        }
    }
}

impl std::error::Error for ErroCache {}

// ---------------------------------------------------------------------------------------------------------------------
// mmap somente leitura (sem dependência nova: os símbolos são da libc que o std já liga)

unsafe extern "C" {
    fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
}
const PROT_READ: i32 = 1;
const MAP_PRIVATE: i32 = 2;

/// Mapeamento somente leitura de um arquivo inteiro.
pub struct Mmap {
    ptr: *const u8,
    len: usize,
}

// SAFETY: o mapeamento é somente leitura e vive até o `Drop`; o contrato de `de_arquivo` (arquivo imutável) cobre mutações externas.
unsafe impl Send for Mmap {}
unsafe impl Sync for Mmap {}

impl Mmap {
    /// Mapeia, somente leitura, o arquivo do descritor `f` (o MESMO descritor com que o índice foi lido, sem reabrir por caminho).
    /// `tamanho_esperado` é o tamanho que o índice conheceu; tamanho diferente é recusado.
    ///
    /// # Safety
    /// O arquivo (o inode, não o caminho) NÃO pode ser escrito nem truncado por ninguém, neste ou em outro processo, durante toda a
    /// vida do `Mmap` e dos `&[u8]` que `bytes()` empresta. `MAP_PRIVATE` e a abertura só em leitura NÃO garantem isso: uma escrita
    /// externa altera os bytes sob uma referência compartilhada (comportamento indefinido) e um truncamento vira SIGBUS. Para um
    /// GGUF de modelo, a obrigação é do operador (arquivo de modelo somente leitura e fora de qualquer gravação).
    pub unsafe fn de_arquivo(f: &File, tamanho_esperado: u64) -> Result<Mmap, ErroCache> {
        let len = f.metadata().map_err(|e| ErroCache::Dispositivo(format!("metadados do descritor: {e}")))?.len();
        if len != tamanho_esperado {
            return Err(ErroCache::Fonte(format!("o arquivo mudou de tamanho depois de lido o índice ({tamanho_esperado} -> {len} bytes)")));
        }
        let len = len as usize;
        if len == 0 {
            return Err(ErroCache::Dispositivo("arquivo vazio".into()));
        }
        // SAFETY: mapeia `len` bytes de um descritor aberto, só leitura; o resultado é conferido contra MAP_FAILED. A imutabilidade
        // do arquivo é a obrigação do chamador (documentada acima).
        let p = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, f.as_raw_fd(), 0) };
        if p as isize == -1 {
            return Err(ErroCache::Dispositivo(format!("mmap falhou: {}", std::io::Error::last_os_error())));
        }
        Ok(Mmap { ptr: p as *const u8, len })
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn bytes(&self) -> &[u8] {
        // SAFETY: `ptr..ptr+len` é o mapeamento vivo, só leitura.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for Mmap {
    fn drop(&mut self) {
        // SAFETY: mapeado em `abrir` com este comprimento.
        unsafe { munmap(self.ptr as *mut c_void, self.len) };
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Fonte: o inventário real por (camada, tensor) mais o backing em mmap

#[derive(Clone, Debug)]
struct TensorExp {
    parte: usize,
    /// Offset absoluto no arquivo da parte (início do tensor).
    off_abs: u64,
    bytes_por_expert: u64,
}

#[derive(Clone, Debug)]
struct CamadaExp {
    t: [TensorExp; 3],
    hidden: usize,
    inter: usize,
}

/// Os experts do GGUF por (camada, tensor) e o mmap de cada parte do arquivo.
pub struct FonteExperts {
    maps: Vec<Mmap>,
    camadas: Vec<CamadaExp>,
    n_experts: usize,
}

impl FonteExperts {
    /// Lê o índice REAL de `c` para as camadas `0..n_camadas` (sem a camada MTP) e mapeia cada parte do arquivo.
    ///
    /// # Safety
    /// Herda a obrigação de [`Mmap::de_arquivo`]: os arquivos do conjunto não podem ser escritos nem truncados enquanto a `FonteExperts`
    /// (e qualquer `&[u8]` de `fatias`) viver. Os mapeamentos usam os descritores já abertos pelo `ConjuntoGguf`, não reabrem por caminho.
    pub unsafe fn de_conjunto(c: &ConjuntoGguf, n_camadas: usize) -> Result<FonteExperts, ErroCache> {
        let mut camadas = Vec::with_capacity(n_camadas);
        let mut n_experts: Option<usize> = None;
        for l in 0..n_camadas {
            let mut ts: Vec<TensorExp> = Vec::new();
            let mut dims_gate = (0usize, 0usize);
            for (k, nome) in NOMES.iter().enumerate() {
                let n = format!("blk.{l}.{nome}");
                let t = c.tensor(&n).ok_or_else(|| ErroCache::Fonte(format!("tensor ausente: {n}")))?;
                if t.tipo.0 != TIPO_Q8_0 {
                    return Err(ErroCache::Fonte(format!("{n}: tipo {} (esperado Q8_0)", t.tipo.0)));
                }
                if t.dims.len() != 3 {
                    return Err(ErroCache::Fonte(format!("{n}: {} dims (esperado 3)", t.dims.len())));
                }
                let ne = t.dims[2] as usize;
                if *n_experts.get_or_insert(ne) != ne {
                    return Err(ErroCache::Fonte(format!("{n}: {ne} experts, diferente de {n_experts:?}")));
                }
                let bytes = t.bytes().map_err(|e| ErroCache::Fonte(format!("{n}: {e}")))?;
                if ne == 0 || bytes % ne as u64 != 0 {
                    return Err(ErroCache::Fonte(format!("{n}: {bytes} bytes não divide em {ne} experts")));
                }
                let por = bytes / ne as u64;
                if por % 2 != 0 {
                    return Err(ErroCache::Fonte(format!("{n}: fatia de {por} bytes não é par (a escala f16 exige alinhamento de 2)")));
                }
                match k {
                    0 => dims_gate = (t.dims[0] as usize, t.dims[1] as usize),
                    1 if (t.dims[0] as usize, t.dims[1] as usize) != dims_gate => {
                        return Err(ErroCache::Fonte(format!("{n}: forma de up diferente da de gate")));
                    }
                    2 if (t.dims[0] as usize, t.dims[1] as usize) != (dims_gate.1, dims_gate.0) => {
                        return Err(ErroCache::Fonte(format!("{n}: forma de down não é a transposta de gate")));
                    }
                    _ => {}
                }
                let parte = c.partes.get(t.parte).ok_or_else(|| ErroCache::Fonte(format!("{n}: parte {} inexistente", t.parte)))?;
                ts.push(TensorExp { parte: t.parte, off_abs: parte.inicio_dados + t.offset, bytes_por_expert: por });
            }
            camadas.push(CamadaExp { t: [ts[0].clone(), ts[1].clone(), ts[2].clone()], hidden: dims_gate.0, inter: dims_gate.1 });
        }
        let n_experts = n_experts.ok_or_else(|| ErroCache::Fonte("0 camadas".into()))?;
        // SAFETY: a obrigação de imutabilidade é do chamador desta função `unsafe`.
        let maps = c.partes.iter().map(|g| unsafe { Mmap::de_arquivo(g.arquivo(), g.tamanho) }).collect::<Result<Vec<_>, _>>()?;
        let f = FonteExperts { maps, camadas, n_experts };
        for l in 0..n_camadas {
            for t in &f.camadas[l].t {
                let fim = t.off_abs + t.bytes_por_expert * n_experts as u64;
                if fim > f.maps[t.parte].len() as u64 {
                    return Err(ErroCache::Fonte(format!("camada {l}: tensor passa do fim do arquivo mapeado")));
                }
            }
        }
        Ok(f)
    }

    pub fn n_camadas(&self) -> usize {
        self.camadas.len()
    }
    pub fn n_experts(&self) -> usize {
        self.n_experts
    }
    /// Id de item: `camada * n_experts + expert` (a convenção do simulador).
    pub fn item(&self, camada: usize, expert: usize) -> u32 {
        (camada * self.n_experts + expert) as u32
    }
    /// Bytes de um expert inteiro da camada (gate + up + down).
    pub fn bytes_expert(&self, camada: usize) -> u64 {
        self.camadas[camada].t.iter().map(|t| t.bytes_por_expert).sum()
    }
    /// Soma dos bytes de todos os experts de todas as camadas: o orçamento mínimo da residência total (R3).
    pub fn total_expert_bytes(&self) -> u64 {
        (0..self.n_camadas()).map(|l| self.bytes_expert(l) * self.n_experts() as u64).sum()
    }
    /// Bytes de cada uma das três matrizes de um expert da camada, na ordem gate, up, down.
    pub fn bytes_matrizes(&self, camada: usize) -> [u64; 3] {
        let t = &self.camadas[camada].t;
        [t[0].bytes_por_expert, t[1].bytes_por_expert, t[2].bytes_por_expert]
    }
    /// Layout do slot de um expert da camada (para `gemv_q8_expert` com `e = 0`).
    pub fn layout(&self, camada: usize) -> LayoutExpert {
        LayoutExpert { hidden: self.camadas[camada].hidden, inter: self.camadas[camada].inter }
    }
    /// As três fatias (gate, up, down) do expert no mmap.
    pub fn fatias(&self, camada: usize, expert: usize) -> [&[u8]; 3] {
        let c = &self.camadas[camada];
        let f = |k: usize| {
            let t = &c.t[k];
            let ini = (t.off_abs + t.bytes_por_expert * expert as u64) as usize;
            &self.maps[t.parte].bytes()[ini..ini + t.bytes_por_expert as usize]
        };
        [f(0), f(1), f(2)]
    }
    /// Onde estão as três fatias no arquivo: `(parte, offset absoluto, bytes)` por matriz (para conferir por outro caminho de leitura).
    pub fn posicao_no_arquivo(&self, camada: usize, expert: usize) -> [(usize, u64, u64); 3] {
        let c = &self.camadas[camada];
        let g = |k: usize| (c.t[k].parte, c.t[k].off_abs + c.t[k].bytes_por_expert * expert as u64, c.t[k].bytes_por_expert);
        [g(0), g(1), g(2)]
    }
    /// Catálogo do simulador (tamanho e classe por item, classe = posição do tamanho entre os distintos, crescente).
    pub fn catalogo(&self) -> Result<Catalogo, String> {
        let tam: Vec<u64> = (0..self.n_camadas()).map(|l| self.bytes_expert(l)).collect();
        let mut dist = tam.clone();
        dist.sort_unstable();
        dist.dedup();
        let (mut t, mut c) = (Vec::new(), Vec::new());
        for &s in &tam {
            let k = dist.iter().position(|&d| d == s).ok_or("classe inexistente")?;
            for _ in 0..self.n_experts {
                t.push(s);
                c.push(k);
            }
        }
        Catalogo::novo(t, c)
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Dispositivo

/// A parte do cache que fala com a GPU: alocação, cópia com staging limitado e leitura de volta (para conferência).
pub trait Dispositivo {
    /// Aloca `bytes` no device e devolve o endereço (alinhado em pelo menos 256).
    fn alocar(&mut self, bytes: u64) -> Result<u64, ErroCache>;
    /// Bytes do staging pinned (limite de memória de host das cópias).
    fn staging_bytes(&self) -> u64;
    /// Copia as `partes` em sequência, a partir de `dst`, passando pelo staging. Pode devolver antes de a cópia terminar;
    /// [`Dispositivo::sincronizar`] espera.
    fn copiar_para_device(&mut self, dst: u64, partes: &[&[u8]]) -> Result<(), ErroCache>;
    fn sincronizar(&mut self) -> Result<(), ErroCache>;
    /// Lê `out.len()` bytes do device (síncrono; só para conferência e diagnóstico).
    fn ler_device(&mut self, addr: u64, out: &mut [u8]) -> Result<(), ErroCache>;
}

macro_rules! ck {
    ($e:expr) => {{
        let code = unsafe { $e };
        if code != cuda_core::sys::cudaError_enum_CUDA_SUCCESS {
            return Err(ErroCache::Dispositivo(format!("{} -> código CUDA {}", stringify!($e), code as u32)));
        }
    }};
}

const REGIOES: usize = 4;

/// Dispositivo CUDA real: `cuMemAlloc`, staging pinned (`cuMemHostAlloc`) em anel de [`REGIOES`] regiões com um evento por região.
/// O contexto da GPU tem de estar ativo na thread que usa o dispositivo (como em `Device::bind_to_thread`).
pub struct DispositivoCuda {
    stream: Arc<cuda_core::Stream>,
    staging: *mut u8,
    staging_total: usize,
    regiao: usize,
    eventos: Vec<cuda_core::sys::CUevent>,
    gravado: Vec<bool>,
    prox: usize,
    /// Unidade B: threads de cópia, criadas na primeira cópia com `LASTRO_CACHE=paralelo` (em `ref` nunca existem).
    pool: Option<crate::cache_copia::PoolCopia>,
    alocacoes: Vec<u64>,
    pub alocado_bytes: u64,
    pub bytes_copiados: u64,
    pub copias: u64,
}

// SAFETY: os ponteiros são alocações do driver de posse exclusiva deste valor.
unsafe impl Send for DispositivoCuda {}

impl DispositivoCuda {
    pub fn novo(stream: Arc<cuda_core::Stream>, staging_bytes: usize) -> Result<DispositivoCuda, ErroCache> {
        let regiao = (staging_bytes / REGIOES) & !255;
        if regiao == 0 {
            return Err(ErroCache::NaoCabe(format!("staging de {staging_bytes} bytes pequeno demais para {REGIOES} regiões")));
        }
        let total = regiao * REGIOES;
        let mut p: *mut c_void = std::ptr::null_mut();
        ck!(cuda_core::sys::cuMemHostAlloc(&mut p, total, cuda_core::sys::CU_MEMHOSTALLOC_PORTABLE));
        let mut d = DispositivoCuda {
            stream,
            staging: p as *mut u8,
            staging_total: total,
            regiao,
            eventos: Vec::new(),
            gravado: vec![false; REGIOES],
            prox: 0,
            pool: None,
            alocacoes: Vec::new(),
            alocado_bytes: 0,
            bytes_copiados: 0,
            copias: 0,
        };
        for _ in 0..REGIOES {
            let mut ev: cuda_core::sys::CUevent = std::ptr::null_mut();
            ck!(cuda_core::sys::cuEventCreate(&mut ev, 2)); // CU_EVENT_DISABLE_TIMING
            d.eventos.push(ev);
        }
        Ok(d)
    }
    /// Memória livre e total do device agora (bytes), para os testes de orçamento.
    pub fn memoria_livre_total() -> Result<(u64, u64), ErroCache> {
        let (mut l, mut t) = (0usize, 0usize);
        ck!(cuda_core::sys::cuMemGetInfo_v2(&mut l, &mut t));
        Ok((l as u64, t as u64))
    }
}

impl Dispositivo for DispositivoCuda {
    fn alocar(&mut self, bytes: u64) -> Result<u64, ErroCache> {
        let mut p: cuda_core::sys::CUdeviceptr = 0;
        ck!(cuda_core::sys::cuMemAlloc_v2(&mut p, bytes as usize));
        self.alocacoes.push(p as u64);
        self.alocado_bytes += bytes;
        Ok(p as u64)
    }
    fn staging_bytes(&self) -> u64 {
        self.staging_total as u64
    }
    fn copiar_para_device(&mut self, dst: u64, partes: &[&[u8]]) -> Result<(), ErroCache> {
        let mut dst = dst;
        // Unidade B: a chave vale por chamada (o harness alterna as duas vias no mesmo processo); inválida é erro, nunca `ref` em silêncio
        let chave = crate::cache_copia::chave().map_err(ErroCache::Dispositivo)?;
        if chave == crate::cache_copia::ChaveCache::Paralelo && self.pool.is_none() {
            let fios = crate::cache_copia::fios().map_err(ErroCache::Dispositivo)?;
            self.pool = Some(crate::cache_copia::PoolCopia::novo(fios).map_err(ErroCache::Dispositivo)?);
        }
        for parte in partes {
            let mut resto: &[u8] = parte;
            while !resto.is_empty() {
                let n = resto.len().min(self.regiao);
                let r = self.prox;
                self.prox = (self.prox + 1) % REGIOES;
                if self.gravado[r] {
                    let _perfil = crate::perfil_g6::cache(crate::perfil_g6::Op::CacheEspera);
                    ck!(cuda_core::sys::cuEventSynchronize(self.eventos[r]));
                }
                // SAFETY: a região `r` tem `regiao >= n` bytes pinned, e a cópia anterior que a usava já terminou (evento).
                let reg = unsafe { self.staging.add(r * self.regiao) };
                {
                    let _perfil = crate::perfil_g6::cache(crate::perfil_g6::Op::CacheMemcpy);
                    let dividido = match (chave, self.pool.as_ref()) {
                        // SAFETY: a região `r` tem `n` bytes pinned livres (evento acima) e não se sobrepõe ao mmap; a cópia termina antes do HtoD abaixo.
                        (crate::cache_copia::ChaveCache::Paralelo, Some(pool)) => unsafe { pool.copia(reg, &resto[..n]) },
                        _ => {
                            unsafe { std::ptr::copy_nonoverlapping(resto.as_ptr(), reg, n) };
                            false
                        }
                    };
                    crate::cache_copia::conta(chave, n, dividido);
                }
                {
                    let _perfil = crate::perfil_g6::cache(crate::perfil_g6::Op::CacheH2D);
                    ck!(cuda_core::sys::cuMemcpyHtoDAsync_v2(dst as cuda_core::sys::CUdeviceptr, reg as *const c_void, n, self.stream.cu_stream()));
                    ck!(cuda_core::sys::cuEventRecord(self.eventos[r], self.stream.cu_stream()));
                }
                self.gravado[r] = true;
                self.bytes_copiados += n as u64;
                self.copias += 1;
                dst += n as u64;
                resto = &resto[n..];
            }
        }
        Ok(())
    }
    fn sincronizar(&mut self) -> Result<(), ErroCache> {
        let _perfil = crate::perfil_g6::cache(crate::perfil_g6::Op::CacheSync);
        ck!(cuda_core::sys::cuStreamSynchronize(self.stream.cu_stream()));
        Ok(())
    }
    fn ler_device(&mut self, addr: u64, out: &mut [u8]) -> Result<(), ErroCache> {
        ck!(cuda_core::sys::cuStreamSynchronize(self.stream.cu_stream()));
        ck!(cuda_core::sys::cuMemcpyDtoH_v2(out.as_mut_ptr() as *mut c_void, addr as cuda_core::sys::CUdeviceptr, out.len()));
        Ok(())
    }
}

impl Drop for DispositivoCuda {
    fn drop(&mut self) {
        // SAFETY: tudo foi alocado por este valor; espera a stream antes de liberar o que as cópias ainda poderiam usar.
        unsafe {
            cuda_core::sys::cuStreamSynchronize(self.stream.cu_stream());
            for &e in &self.eventos {
                cuda_core::sys::cuEventDestroy_v2(e);
            }
            for &p in &self.alocacoes {
                cuda_core::sys::cuMemFree_v2(p as cuda_core::sys::CUdeviceptr);
            }
            if !self.staging.is_null() {
                cuda_core::sys::cuMemFreeHost(self.staging as *mut c_void);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// O cache

/// Política de despejo (ver a seção "Política" do módulo).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoliticaCache {
    /// Prefill: só admite com slot livre (senão bypass). Decode: LRU entre os itens fora de uso. Política escolhida a partir do G3a.
    SemDespejoNoPrefill,
    /// LRU nas duas fases (comparação com o simulador).
    Lru,
}

#[derive(Clone, Debug)]
pub struct ConfigCache {
    /// Orçamento do cache em bytes (soma dos pools; os slots são só consequência).
    pub orcamento_bytes: u64,
    /// Área de pouso do bypass na VRAM, em bytes (fora do orçamento; no mínimo um expert do maior tamanho).
    pub pouso_bytes: u64,
    pub politica: PoliticaCache,
    /// Guardar os eventos por acesso ([`CacheExperts::eventos`]) para comparar com o simulador.
    pub registrar_eventos: bool,
}

/// Onde um expert está agora.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Onde {
    Slot { pool: usize, slot: usize, geracao_slot: u64 },
    Pouso { slot: usize, geracao_slot: u64 },
}

/// Um expert pedido: onde ele está na VRAM e se foi acerto. Os metadados são PRIVADOS e só de leitura (getters): a entrada leva a
/// identidade do cache que a criou, e [`CacheExperts::valida`] de uma entrada de outro cache devolve `false` sem indexar nada. `Clone`
/// continua permitido (um clone válido continua válido).
#[derive(Clone, Debug)]
pub struct Entrada {
    dono: u64,
    camada: usize,
    expert: usize,
    item: u32,
    addr: u64,
    acerto: bool,
    onde: Onde,
}

impl Entrada {
    pub fn camada(&self) -> usize {
        self.camada
    }
    pub fn expert(&self) -> usize {
        self.expert
    }
    pub fn item(&self) -> u32 {
        self.item
    }
    /// Endereço de device do começo da fatia (gate, up e down contíguos nessa ordem).
    pub fn addr(&self) -> u64 {
        self.addr
    }
    pub fn acerto(&self) -> bool {
        self.acerto
    }
    pub fn onde(&self) -> Onde {
        self.onde
    }
}

/// Os experts de um pedido, em uso até [`CacheExperts::liberar`]. É um HANDLE: carrega a identidade da instância do cache e o id do
/// lote; os recursos que `liberar` retira (pinos e pousos) vêm do registro interno do cache, nunca desta estrutura. As entradas são
/// só de leitura. Descartar um `Lote` sem `liberar` deixa os pinos e o pouso presos (o cache não tem como saber que o lançamento
/// terminou), por isso `#[must_use]`.
#[must_use = "um Lote descartado sem `liberar` prende pinos e área de pouso"]
#[derive(Debug)]
pub struct Lote {
    dono: u64,
    id: u64,
    geracao: u64,
    camada: usize,
    entradas: Vec<Entrada>,
}

impl Lote {
    pub fn entradas(&self) -> &[Entrada] {
        &self.entradas
    }
    pub fn geracao(&self) -> u64 {
        self.geracao
    }
    pub fn camada(&self) -> usize {
        self.camada
    }
}

/// O que um lote aberto segura (registro autoritativo do cache).
struct Recursos {
    pinos: Vec<u32>,
    pousos: Vec<usize>,
}

static PROX_CACHE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

struct Pool {
    item_bytes: u64,
    slots: usize,
    base: u64,
    livres: Vec<usize>,
    ocupante: Vec<Option<u32>>,
    geracao: Vec<u64>,
}

/// Fotografia dos pools (só diagnóstico: o orçamento é em bytes, os slots são consequência).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiagPool {
    pub classe_bytes_por_item: u64,
    pub orcamento_do_pool_bytes: u64,
    pub slots: usize,
    pub ocupados: usize,
    pub bytes_alocados: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Diagnostico {
    pub pools: Vec<DiagPool>,
    pub pouso_slots: usize,
    pub pouso_ocupados: usize,
    pub lotes_abertos: usize,
    pub pinos: u64,
}

pub struct CacheExperts<D: Dispositivo> {
    fonte: Arc<FonteExperts>,
    cfg: ConfigCache,
    dev: D,
    pools: Vec<Pool>,
    /// pool de cada camada
    pool_da_camada: Vec<usize>,
    pouso_base: u64,
    pouso_item: u64,
    pouso_livres: Vec<usize>,
    /// identidade do pouso, como a dos pools: geração monotônica por slot e ocupante
    pouso_ger: Vec<u64>,
    pouso_ocup: Vec<Option<u32>>,
    id_cache: u64,
    pouso_n: usize,
    /// por item: (pool, slot) se residente
    onde: Vec<Option<(usize, usize)>>,
    last: Vec<u64>,
    pin: Vec<u32>,
    ger_uso: Vec<u64>,
    clock: u64,
    proximo_lote: u64,
    abertos: BTreeMap<u64, Recursos>,
    met: Metricas,
    eventos: Vec<Evento>,
    n_lotes_pedidos: usize,
    bytes_vram: u64,
}

impl<D: Dispositivo> CacheExperts<D> {
    /// Aloca os pools e a área de pouso. Falha limpa ([`ErroCache::NaoCabe`] ou do dispositivo) sem deixar nada vivo: o dispositivo é
    /// consumido e o dispositivo real libera o que alocou ao cair.
    pub fn novo(fonte: Arc<FonteExperts>, cfg: ConfigCache, mut dev: D) -> Result<CacheExperts<D>, ErroCache> {
        let nl = fonte.n_camadas();
        let ne = fonte.n_experts();
        let tam: Vec<u64> = (0..nl).map(|l| fonte.bytes_expert(l)).collect();
        let mut dist = tam.clone();
        dist.sort_unstable();
        dist.dedup();
        let max_item = *dist.last().ok_or_else(|| ErroCache::NaoCabe("0 camadas".into()))?;
        if cfg.orcamento_bytes < max_item {
            return Err(ErroCache::NaoCabe(format!("orçamento de {} bytes não comporta nem um expert do maior tamanho ({max_item} bytes)", cfg.orcamento_bytes)));
        }
        if cfg.pouso_bytes < max_item {
            return Err(ErroCache::NaoCabe(format!("área de pouso de {} bytes não comporta um expert ({max_item} bytes)", cfg.pouso_bytes)));
        }
        if dev.staging_bytes() < max_item {
            return Err(ErroCache::NaoCabe(format!("staging de {} bytes não comporta o maior expert ({max_item} bytes)", dev.staging_bytes())));
        }
        let pool_da_camada: Vec<usize> = tam.iter().map(|t| dist.iter().position(|d| d == t).unwrap_or(0)).collect();
        let total: u128 = tam.iter().map(|&t| t as u128 * ne as u128).sum::<u128>().max(1);
        let mut pools = Vec::new();
        let mut bytes_vram = 0u64;
        for (c, &sz) in dist.iter().enumerate() {
            let bytes_classe: u128 = tam.iter().filter(|&&t| t == sz).map(|&t| t as u128 * ne as u128).sum();
            let cap = (cfg.orcamento_bytes as u128 * bytes_classe / total) as u64;
            let slots = (cap / sz) as usize;
            let base = if slots > 0 {
                let b = slots as u64 * sz;
                bytes_vram += b;
                dev.alocar(b)?
            } else {
                0
            };
            let _ = c;
            pools.push(Pool { item_bytes: sz, slots, base, livres: (0..slots).rev().collect(), ocupante: vec![None; slots], geracao: vec![0; slots] });
        }
        if pools.iter().all(|p| p.slots == 0) {
            return Err(ErroCache::NaoCabe("nenhum pool recebeu um slot inteiro".into()));
        }
        let pouso_n = (cfg.pouso_bytes / max_item) as usize;
        let pouso_base = dev.alocar(pouso_n as u64 * max_item)?;
        bytes_vram += pouso_n as u64 * max_item;
        let itens = nl * ne;
        Ok(CacheExperts {
            fonte,
            cfg,
            dev,
            pools,
            pool_da_camada,
            pouso_base,
            pouso_item: max_item,
            pouso_livres: (0..pouso_n).rev().collect(),
            pouso_ger: vec![0; pouso_n],
            pouso_ocup: vec![None; pouso_n],
            id_cache: PROX_CACHE.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            pouso_n,
            onde: vec![None; itens],
            last: vec![0; itens],
            pin: vec![0; itens],
            ger_uso: vec![0; itens],
            clock: 0,
            proximo_lote: 0,
            abertos: BTreeMap::new(),
            met: Metricas::default(),
            eventos: Vec::new(),
            n_lotes_pedidos: 0,
            bytes_vram,
        })
    }

    pub fn fonte(&self) -> &Arc<FonteExperts> {
        &self.fonte
    }
    pub fn dispositivo(&mut self) -> &mut D {
        &mut self.dev
    }
    pub fn metricas(&self) -> &Metricas {
        &self.met
    }
    pub fn eventos(&self) -> &[Evento] {
        &self.eventos
    }
    /// Bytes de VRAM que o cache alocou (pools + pouso); nunca passa de `orcamento_bytes + pouso_bytes`.
    pub fn bytes_vram(&self) -> u64 {
        self.bytes_vram
    }
    pub fn residente(&self, camada: usize, expert: usize) -> bool {
        self.onde[self.fonte.item(camada, expert) as usize].is_some()
    }
    /// Todos os experts de todas as camadas estão num slot de pool (residência total, R3)?
    pub fn is_fully_resident(&self) -> bool {
        self.onde.iter().all(|o| o.is_some())
    }

    /// Identidade desta instância (a mesma que os lotes e as entradas carregam): o R3 a usa para conferir que a tabela de endereços é deste cache.
    pub fn instance_id(&self) -> u64 {
        self.id_cache
    }

    /// Tabela expert→endereço para os kernels (R3). Índice `camada * n_experts + expert`; valor = endereço no device do início do
    /// expert (gate, up e down seguem em sequência, nos tamanhos de [`FonteExperts::bytes_matrizes`]). `None` se algum expert não
    /// está residente. Depois de [`CacheExperts::preload_all`] a tabela não muda: sem falta não há despejo.
    pub fn address_table(&self) -> Option<Vec<u64>> {
        let nl = self.fonte.n_camadas();
        let ne = self.fonte.n_experts();
        let mut t = Vec::with_capacity(nl * ne);
        for l in 0..nl {
            for e in 0..ne {
                let (p, s) = self.onde[self.fonte.item(l, e) as usize]?;
                let pool = &self.pools[p];
                t.push(pool.base + s as u64 * pool.item_bytes);
            }
        }
        Some(t)
    }

    /// Residência total (R3): põe todos os experts de todas as camadas nos pools, uma camada por vez, e zera métricas, eventos e a
    /// numeração dos lotes. Recusa ANTES de copiar qualquer coisa se houver lote aberto (`Pedido`) ou se algum pool não tiver um slot
    /// por expert da sua classe (`NaoCabe`). Numa falha de cópia, a camada em curso volta atrás (regra de `pedir`) e as anteriores
    /// ficam residentes; chamar de novo completa o que falta.
    pub fn preload_all(&mut self) -> Result<(), ErroCache> {
        if !self.abertos.is_empty() {
            return Err(ErroCache::Pedido(format!("{} lote(s) aberto(s): a carga total exige o cache sem lote aberto", self.abertos.len())));
        }
        let nl = self.fonte.n_camadas();
        let ne = self.fonte.n_experts();
        for (p, pool) in self.pools.iter().enumerate() {
            let need = (0..nl).filter(|&l| self.pool_da_camada[l] == p).count() * ne;
            if pool.slots < need {
                return Err(ErroCache::NaoCabe(format!("o pool de {} bytes por expert tem {} slots e a residência total pede {need}", pool.item_bytes, pool.slots)));
            }
        }
        let all: Vec<usize> = (0..ne).collect();
        for l in 0..nl {
            let lote = self.pedir(l, &all, Fase::Decode, 0)?;
            self.liberar(lote).map_err(|(e, _)| e)?;
        }
        self.met = Metricas::default();
        self.eventos.clear();
        self.n_lotes_pedidos = 0;
        Ok(())
    }
    pub fn diagnostico(&self) -> Diagnostico {
        let nl = self.fonte.n_camadas();
        let ne = self.fonte.n_experts();
        let tot_classe = |p: usize| -> u128 { (0..nl).filter(|&l| self.pool_da_camada[l] == p).map(|l| self.fonte.bytes_expert(l) as u128 * ne as u128).sum() };
        let total: u128 = (0..self.pools.len()).map(tot_classe).sum::<u128>().max(1);
        Diagnostico {
            pools: self
                .pools
                .iter()
                .enumerate()
                .map(|(i, p)| DiagPool {
                    classe_bytes_por_item: p.item_bytes,
                    orcamento_do_pool_bytes: (self.cfg.orcamento_bytes as u128 * tot_classe(i) / total) as u64,
                    slots: p.slots,
                    ocupados: p.ocupante.iter().filter(|o| o.is_some()).count(),
                    bytes_alocados: p.slots as u64 * p.item_bytes,
                })
                .collect(),
            pouso_slots: self.pouso_n,
            pouso_ocupados: self.pouso_n - self.pouso_livres.len(),
            lotes_abertos: self.abertos.len(),
            pinos: self.pin.iter().map(|&p| p as u64).sum(),
        }
    }

    /// A entrada ainda aponta para o expert certo? Falsa para entrada de outro cache (conferida ANTES de indexar qualquer estrutura),
    /// depois que o slot foi reatribuído (geração) e se o endereço não é o calculado do slot deste cache.
    pub fn valida(&self, e: &Entrada) -> bool {
        if e.dono != self.id_cache {
            return false;
        }
        match e.onde {
            Onde::Slot { pool, slot, geracao_slot } => {
                pool < self.pools.len()
                    && slot < self.pools[pool].slots
                    && self.pools[pool].geracao[slot] == geracao_slot
                    && self.pools[pool].ocupante[slot] == Some(e.item)
                    && e.addr == self.pools[pool].base + slot as u64 * self.pools[pool].item_bytes
            }
            Onde::Pouso { slot, geracao_slot } => {
                slot < self.pouso_n
                    && self.pouso_ger[slot] == geracao_slot
                    && self.pouso_ocup[slot] == Some(e.item)
                    && e.addr == self.pouso_base + slot as u64 * self.pouso_item
            }
        }
    }

    /// Toma um slot de pouso para `item`: a geração sobe e o ocupante é registrado.
    fn tomar_pouso(&mut self, item: u32) -> Option<(usize, u64)> {
        let s = self.pouso_livres.pop()?;
        self.pouso_ger[s] += 1;
        self.pouso_ocup[s] = Some(item);
        Some((s, self.pouso_ger[s]))
    }

    /// Devolve o slot de pouso: a geração sobe de novo (entradas antigas passam a falhar em `valida`).
    fn devolver_pouso(&mut self, s: usize) {
        self.pouso_ocup[s] = None;
        self.pouso_ger[s] += 1;
        self.pouso_livres.push(s);
    }

    fn victima_lru(&self, pool: usize) -> Option<usize> {
        let p = &self.pools[pool];
        let mut melhor: Option<(u64, usize)> = None;
        for (s, o) in p.ocupante.iter().enumerate() {
            if let Some(it) = o {
                let i = *it as usize;
                if self.pin[i] == 0 && melhor.is_none_or(|(l, _)| self.last[i] < l) {
                    melhor = Some((self.last[i], s));
                }
            }
        }
        melhor.map(|(_, s)| s)
    }

    /// Pede `experts` (distintos) da `camada`. Os acertos vêm primeiro, depois as faltas na ordem do pedido (a ordem do simulador).
    /// Devolve o lote com os endereços; todos os experts ficam em uso até `liberar`. A cópia já terminou quando a função volta.
    ///
    /// Em ERRO (pouso cheio, falha de cópia): os pinos e o pouso deste pedido voltam, o que foi admitido é esquecido e nada fica
    /// em uso. O que o pedido JÁ despejou no decode, porém, não volta (a cópia nova pode ter escrito no slot da vítima): a vítima
    /// sai do cache sem contar em `despejos`, e o contador que numera os eventos e o relógio LRU dos acertos avançam. O estado
    /// depois do erro é consistente, não idêntico ao de antes.
    pub fn pedir(&mut self, camada: usize, experts: &[usize], fase: Fase, geracao: u64) -> Result<Lote, ErroCache> {
        if camada >= self.fonte.n_camadas() {
            return Err(ErroCache::Pedido(format!("camada {camada} fora de 0..{}", self.fonte.n_camadas())));
        }
        let mut vistos = BTreeSet::new();
        for &e in experts {
            if e >= self.fonte.n_experts() {
                return Err(ErroCache::Pedido(format!("expert {e} fora de 0..{}", self.fonte.n_experts())));
            }
            if !vistos.insert(e) {
                return Err(ErroCache::Pedido(format!("expert {e} repetido no lote")));
            }
        }
        let fonte = self.fonte.clone();
        let dono = self.id_cache;
        let lote_n = self.n_lotes_pedidos;
        self.n_lotes_pedidos += 1;
        let pool_i = self.pool_da_camada[camada];
        let sz = self.pools[pool_i].item_bytes;
        let mut entradas: Vec<Option<Entrada>> = vec![None; experts.len()];
        let mut mt = Metricas::default();
        let mut eventos: Vec<Option<Evento>> = vec![None; experts.len()];
        let mut admitidos: Vec<u32> = Vec::new();
        let mut pousos: Vec<usize> = Vec::new();
        let mut pinados: Vec<u32> = Vec::new();
        let resultado: Result<(), ErroCache> = (|| {
            // acertos primeiro
            for (k, &e) in experts.iter().enumerate() {
                let item = self.fonte.item(camada, e);
                let i = item as usize;
                if let Some((p, s)) = self.onde[i] {
                    self.clock += 1;
                    self.last[i] = self.clock;
                    self.ger_uso[i] = geracao;
                    self.pin[i] += 1;
                    pinados.push(item);
                    mt.acessos += 1;
                    mt.hits += 1;
                    let pool = &self.pools[p];
                    entradas[k] = Some(Entrada { dono, camada, expert: e, item, addr: pool.base + s as u64 * pool.item_bytes, acerto: true, onde: Onde::Slot { pool: p, slot: s, geracao_slot: pool.geracao[s] } });
                    if self.cfg.registrar_eventos {
                        eventos[k] = Some(Evento { lote: lote_n, item, hit: true, admitido: false, despejados: Vec::new() });
                    }
                }
            }
            for (k, &e) in experts.iter().enumerate() {
                if entradas[k].is_some() {
                    continue;
                }
                let item = self.fonte.item(camada, e);
                let i = item as usize;
                mt.acessos += 1;
                mt.misses += 1;
                mt.bytes_transferidos += sz;
                // decisão de admissão
                let mut despejado: Option<usize> = None;
                let mut slot: Option<usize> = None;
                let pool = &self.pools[pool_i];
                if pool.slots > 0 {
                    if let Some(&s) = pool.livres.last() {
                        slot = Some(s);
                    } else if !(self.cfg.politica == PoliticaCache::SemDespejoNoPrefill && fase == Fase::Prefill) {
                        if let Some(s) = self.victima_lru(pool_i) {
                            slot = Some(s);
                            despejado = Some(s);
                        }
                    }
                }
                let fatias = fonte.fatias(camada, e);
                match slot {
                    Some(s) => {
                        let mut desp_item = Vec::new();
                        if despejado.is_some() {
                            let v = self.pools[pool_i].ocupante[s].take().ok_or_else(|| ErroCache::Pedido("vítima sem ocupante".into()))?;
                            self.onde[v as usize] = None;
                            desp_item.push(v);
                            mt.despejos += 1;
                        } else {
                            self.pools[pool_i].livres.pop();
                        }
                        let pool = &mut self.pools[pool_i];
                        let addr = pool.base + s as u64 * pool.item_bytes;
                        pool.geracao[s] += 1;
                        pool.ocupante[s] = Some(item);
                        self.onde[i] = Some((pool_i, s));
                        admitidos.push(item);
                        let g = pool.geracao[s];
                        self.dev.copiar_para_device(addr, &fatias)?;
                        self.clock += 1;
                        self.last[i] = self.clock;
                        self.ger_uso[i] = geracao;
                        self.pin[i] += 1;
                        pinados.push(item);
                        entradas[k] = Some(Entrada { dono, camada, expert: e, item, addr, acerto: false, onde: Onde::Slot { pool: pool_i, slot: s, geracao_slot: g } });
                        if self.cfg.registrar_eventos {
                            eventos[k] = Some(Evento { lote: lote_n, item, hit: false, admitido: true, despejados: desp_item });
                        }
                    }
                    None => {
                        let (ps, gps) = self.tomar_pouso(item).ok_or(ErroCache::PousoCheio { precisa: pousos.len() + 1, cabe: self.pouso_n })?;
                        pousos.push(ps);
                        let addr = self.pouso_base + ps as u64 * self.pouso_item;
                        self.dev.copiar_para_device(addr, &fatias)?;
                        mt.bypass += 1;
                        // o item em bypass fica em uso (pino) só pelo contador do lote; não entra em `onde`
                        entradas[k] = Some(Entrada { dono, camada, expert: e, item, addr, acerto: false, onde: Onde::Pouso { slot: ps, geracao_slot: gps } });
                        if self.cfg.registrar_eventos {
                            eventos[k] = Some(Evento { lote: lote_n, item, hit: false, admitido: false, despejados: Vec::new() });
                        }
                    }
                }
            }
            self.dev.sincronizar()
        })();
        if let Err(e) = resultado {
            // volta atrás: tira os pinos, devolve o pouso e esquece o que foi admitido neste pedido (bytes de procedência incerta)
            for it in pinados {
                self.pin[it as usize] -= 1;
            }
            for it in admitidos {
                if let Some((p, s)) = self.onde[it as usize].take() {
                    self.pools[p].ocupante[s] = None;
                    self.pools[p].geracao[s] += 1;
                    self.pools[p].livres.push(s);
                }
            }
            for ps in pousos {
                self.devolver_pouso(ps);
            }
            return Err(e);
        }
        self.met.acessos += mt.acessos;
        self.met.hits += mt.hits;
        self.met.misses += mt.misses;
        self.met.bypass += mt.bypass;
        self.met.bytes_transferidos += mt.bytes_transferidos;
        self.met.despejos += mt.despejos;
        if self.cfg.registrar_eventos {
            self.eventos.extend(eventos.into_iter().flatten());
        }
        let id = self.proximo_lote;
        self.proximo_lote += 1;
        self.abertos.insert(id, Recursos { pinos: pinados, pousos });
        Ok(Lote { dono: self.id_cache, id, geracao, camada, entradas: entradas.into_iter().map(|e| e.expect("toda entrada decidida")).collect() })
    }

    /// Termina o uso do lote: os experts voltam a poder ser despejados e o pouso é devolvido (a geração do slot de pouso sobe, e as
    /// entradas antigas passam a falhar em `valida`).
    ///
    /// Contrato com os kernels: chamar só DEPOIS que os kernels e cópias que leem o lote terminaram, ou quando cópias e kernels estão
    /// na mesma stream que o `pedir` sincronizou (a ordem da stream protege). `liberar` é só contabilidade no host: se o G4 lançar o
    /// kernel em outra stream e liberar antes de ele terminar, o próximo `pedir` pode reescrever o slot sob o kernel. O mecanismo com
    /// evento por lote é assunto do G4.
    ///
    /// O dono do lote é conferido ANTES de qualquer mutação; um lote de outra instância (ou já liberado) volta `Pedido` e o estado
    /// fica intacto. Os pinos e pousos retirados vêm do registro interno, não do `Lote` recebido. Na RECUSA o lote é devolvido junto do
    /// erro (`Err((erro, lote))`), para o chamador levá-lo ao cache dono; só o sucesso o consome.
    pub fn liberar(&mut self, lote: Lote) -> Result<(), (ErroCache, Lote)> {
        if lote.dono != self.id_cache {
            return Err((ErroCache::Pedido(format!("lote {} pertence a outra instância de cache", lote.id)), lote));
        }
        if !self.abertos.contains_key(&lote.id) {
            return Err((ErroCache::Pedido(format!("lote {} não está aberto neste cache", lote.id)), lote));
        }
        let rec = self.abertos.remove(&lote.id).expect("conferido acima");
        for it in rec.pinos {
            self.pin[it as usize] -= 1;
        }
        for ps in rec.pousos {
            self.devolver_pouso(ps);
        }
        Ok(())
    }
}
