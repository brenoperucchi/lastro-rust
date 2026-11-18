//! Unidade B (cópia de experts do cache): a cópia mmap -> staging pinned de [`crate::cache_experts::DispositivoCuda`] feita por VÁRIAS threads, atrás da chave PRÓPRIA
//! `LASTRO_CACHE` = `paralelo` (PADRÃO desde a troca de 18/11/2026, com [`FIOS_PADRAO`] fios) ou `ref` (o comportamento anterior, intocado, disponível por variável); valor inválido é ERRO (nunca vira outra chave em silêncio).
//! Plano e critério: `qual-runs/B-CACHE-EXPERTS-20261117/`. A troca do padrão para `paralelo` (decisão do Breno, 18/11/2026, após a janela AB-JUNTAS) está em `qual-runs/TROCA-AB-PADRAO-20261118/`.
//!
//! # O que a chave `paralelo` muda (e o que não muda)
//! O G14 mostrou que o custo de G1 no prefill é, em cerca de 88%, o `memcpy` da CPU do mmap do GGUF para a região pinned do anel (`cache_memcpy`: cerca de 90 us
//! por pedaço de 1,1 MB, cerca de 12 GB/s, uma thread só). O staging JÁ é pinned (`cuMemHostAlloc`), então "memória pinned" não é a alavanca aqui. Em `paralelo`, cada
//! pedaço que passa de [`LIMIAR_PARALELO`] é dividido em faixas contíguas (por [`faixa`]) e as faixas são copiadas ao mesmo tempo pela thread que chama e por
//! [`PoolCopia`] (threads persistentes). O que NÃO muda: os pedaços (mesmo tamanho e mesma ordem), as regiões do anel e o evento de cada região, a espera do evento
//! antes de reescrever a região, os `cuMemcpyHtoDAsync` (mesmos destinos, tamanhos e ordem), os bytes copiados e o número de operações, a VRAM. A cópia termina
//! (todas as faixas) ANTES de o `cuMemcpyHtoDAsync` do pedaço ser enfileirado, então a GPU vê exatamente os mesmos bytes: é esperado bit a bit igual ao `ref`.
#![allow(unsafe_code)]
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle, Thread};
use std::time::Duration;

/// A chave de execução da cópia dos experts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChaveCache {
    /// O `memcpy` de uma thread só (comportamento anterior); por `LASTRO_CACHE=ref`.
    Ref,
    /// O `memcpy` dividido entre [`fios`] threads; por `LASTRO_CACHE=paralelo` ou sem a variável (padrão).
    Paralelo,
}

impl ChaveCache {
    pub fn nome(self) -> &'static str {
        match self {
            ChaveCache::Ref => "ref",
            ChaveCache::Paralelo => "paralelo",
        }
    }
}

/// Lê o texto da chave: `ref` ou `paralelo` (exatamente, minúsculas). Qualquer outro texto é erro.
pub fn le_chave(texto: &str) -> Result<ChaveCache, String> {
    match texto {
        "ref" => Ok(ChaveCache::Ref),
        "paralelo" => Ok(ChaveCache::Paralelo),
        outro => Err(format!("LASTRO_CACHE inválida '{outro}' (use ref ou paralelo)")),
    }
}

/// Chave a partir do valor (opcional) da variável: ausente = `paralelo` (o padrão); presente = [`le_chave`].
pub fn chave_do_texto(t: Option<&str>) -> Result<ChaveCache, String> {
    match t {
        None => Ok(ChaveCache::Paralelo),
        Some(t) => le_chave(t),
    }
}

/// Fios totais (a thread que chama mais os trabalhadores) por padrão e limites aceitos de `LASTRO_CACHE_FIOS`.
pub const FIOS_PADRAO: usize = 3;
pub const FIOS_MIN: usize = 2;
pub const FIOS_MAX: usize = 8;
/// Pedaço menor que isto (bytes) é copiado por uma thread só mesmo em `paralelo` (o custo de acordar as threads não compensa). Os pedaços de expert do Groot têm 1,1 MB.
pub const LIMIAR_PARALELO: usize = 256 * 1024;

/// Lê `LASTRO_CACHE_FIOS`: ausente = [`FIOS_PADRAO`]; presente = inteiro decimal sem sinal em `FIOS_MIN..=FIOS_MAX`, senão erro.
pub fn fios_do_texto(t: Option<&str>) -> Result<usize, String> {
    let Some(t) = t else { return Ok(FIOS_PADRAO) };
    if t.is_empty() || !t.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!("LASTRO_CACHE_FIOS inválida '{t}' (inteiro decimal de {FIOS_MIN} a {FIOS_MAX})"));
    }
    let n: usize = t.parse().map_err(|_| format!("LASTRO_CACHE_FIOS inválida '{t}'"))?;
    if !(FIOS_MIN..=FIOS_MAX).contains(&n) {
        return Err(format!("LASTRO_CACHE_FIOS fora de {FIOS_MIN}..={FIOS_MAX}: {n}"));
    }
    Ok(n)
}

// Estado atômico da chave: 0 = ainda não definido (lê o ambiente na primeira chamada), 1 = ref, 2 = paralelo.
const E_NAO_DEF: u8 = 0;
const E_REF: u8 = 1;
const E_PARALELO: u8 = 2;
static ESTADO: AtomicU8 = AtomicU8::new(E_NAO_DEF);
// Fios: 0 = ainda não definido.
static FIOS: AtomicUsize = AtomicUsize::new(0);

fn codigo(c: ChaveCache) -> u8 {
    match c {
        ChaveCache::Ref => E_REF,
        ChaveCache::Paralelo => E_PARALELO,
    }
}

fn decodifica(e: u8) -> Option<ChaveCache> {
    match e {
        E_REF => Some(ChaveCache::Ref),
        E_PARALELO => Some(ChaveCache::Paralelo),
        _ => None,
    }
}

/// Estado vigente da célula: se ainda não definido, publica `inicial()` em UM `compare_exchange` (quem perde a corrida usa o estado de quem ganhou).
fn resolve(cell: &AtomicU8, inicial: impl FnOnce() -> Result<ChaveCache, String>) -> Result<ChaveCache, String> {
    if let Some(c) = decodifica(cell.load(Ordering::SeqCst)) {
        return Ok(c);
    }
    let novo = codigo(inicial()?);
    let vigente = match cell.compare_exchange(E_NAO_DEF, novo, Ordering::SeqCst, Ordering::SeqCst) {
        Ok(_) => novo,
        Err(outro) => outro,
    };
    decodifica(vigente).ok_or_else(|| "LASTRO_CACHE: estado interno inválido".to_string())
}

/// Fixa a chave no processo (usado pelo harness da unidade B para alternar `ref` e `paralelo` na mesma execução; o motor só lê o ambiente).
pub fn define_chave(c: ChaveCache) {
    ESTADO.store(codigo(c), Ordering::SeqCst);
}

fn inicial_do_ambiente() -> Result<ChaveCache, String> {
    match std::env::var("LASTRO_CACHE") {
        Ok(t) => chave_do_texto(Some(&t)),
        Err(std::env::VarError::NotPresent) => chave_do_texto(None),
        Err(e) => Err(format!("LASTRO_CACHE ilegível: {e}")),
    }
}

/// A chave vigente: a fixada por [`define_chave`] ou, na primeira chamada sem fixação, `LASTRO_CACHE` (ausente = `paralelo`). Inválida = erro.
pub fn chave() -> Result<ChaveCache, String> {
    resolve(&ESTADO, inicial_do_ambiente)
}

/// A chave vigente é `paralelo`?
pub fn paralelo() -> Result<bool, String> {
    chave().map(|c| c == ChaveCache::Paralelo)
}

/// Fixa o número de fios do processo (harness e testes).
pub fn define_fios(n: usize) -> Result<(), String> {
    if !(FIOS_MIN..=FIOS_MAX).contains(&n) {
        return Err(format!("fios fora de {FIOS_MIN}..={FIOS_MAX}: {n}"));
    }
    FIOS.store(n, Ordering::SeqCst);
    Ok(())
}

/// Os fios vigentes: o fixado por [`define_fios`] ou, na primeira chamada, `LASTRO_CACHE_FIOS` (ausente = [`FIOS_PADRAO`]).
pub fn fios() -> Result<usize, String> {
    let v = FIOS.load(Ordering::SeqCst);
    if v != 0 {
        return Ok(v);
    }
    let n = match std::env::var("LASTRO_CACHE_FIOS") {
        Ok(t) => fios_do_texto(Some(&t))?,
        Err(std::env::VarError::NotPresent) => fios_do_texto(None)?,
        Err(e) => return Err(format!("LASTRO_CACHE_FIOS ilegível: {e}")),
    };
    Ok(match FIOS.compare_exchange(0, n, Ordering::SeqCst, Ordering::SeqCst) {
        Ok(_) => n,
        Err(outro) => outro,
    })
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Contadores de caminho (evidência de que cada caminho rodou: o resultado de `paralelo` é esperado bit a bit igual ao de `ref`, então o hash não prova nada)

static PEDACOS_REF: AtomicU64 = AtomicU64::new(0);
static PEDACOS_PARALELO: AtomicU64 = AtomicU64::new(0);
static BYTES_REF: AtomicU64 = AtomicU64::new(0);
static BYTES_PARALELO: AtomicU64 = AtomicU64::new(0);
static DIVIDIDOS: AtomicU64 = AtomicU64::new(0);

/// Contadores de pedaços copiados desde o início do processo, por chave. `divididos` = pedaços de `paralelo` que de fato foram repartidos entre os fios.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Contadores {
    pub pedacos_ref: u64,
    pub pedacos_paralelo: u64,
    pub bytes_ref: u64,
    pub bytes_paralelo: u64,
    pub divididos: u64,
}

pub fn conta(c: ChaveCache, bytes: usize, dividido: bool) {
    match c {
        ChaveCache::Ref => {
            PEDACOS_REF.fetch_add(1, Ordering::SeqCst);
            BYTES_REF.fetch_add(bytes as u64, Ordering::SeqCst);
        }
        ChaveCache::Paralelo => {
            PEDACOS_PARALELO.fetch_add(1, Ordering::SeqCst);
            BYTES_PARALELO.fetch_add(bytes as u64, Ordering::SeqCst);
            if dividido {
                DIVIDIDOS.fetch_add(1, Ordering::SeqCst);
            }
        }
    }
}

pub fn contadores() -> Contadores {
    Contadores {
        pedacos_ref: PEDACOS_REF.load(Ordering::SeqCst),
        pedacos_paralelo: PEDACOS_PARALELO.load(Ordering::SeqCst),
        bytes_ref: BYTES_REF.load(Ordering::SeqCst),
        bytes_paralelo: BYTES_PARALELO.load(Ordering::SeqCst),
        divididos: DIVIDIDOS.load(Ordering::SeqCst),
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// A divisão em faixas e o pool

/// A faixa `i` (de `fios`) de um pedaço de `n` bytes: `(início, fim)`. As faixas são contíguas, disjuntas, em ordem e cobrem `0..n` exatamente; cada início é múltiplo de
/// 64 bytes (linha de cache), e o fim da última é `n`. Faixas que sobram (pedaço pequeno) saem vazias (`início == fim`).
pub fn faixa(n: usize, fios: usize, i: usize) -> (usize, usize) {
    assert!(fios >= 1 && i < fios, "faixa fora dos fios");
    let por = n.div_ceil(fios).div_ceil(64) * 64;
    let ini = (i * por).min(n);
    let fim = (ini + por).min(n);
    (ini, fim)
}

/// Giros de espera ativa de um trabalhador antes de dormir (`park_timeout`).
const GIROS_ESPERA: u32 = 20_000;
const SONO: Duration = Duration::from_millis(1);

struct Comum {
    gen: AtomicU64,
    dst: AtomicUsize,
    src: AtomicUsize,
    len: AtomicUsize,
    pend: AtomicUsize,
    fim: AtomicBool,
}

/// Threads persistentes que copiam, junto com quem chama, as faixas de um pedaço. Uma cópia por vez (`&self` com a regra de que só uma thread chama `copia`: o
/// `DispositivoCuda` é de posse exclusiva de uma thread; a `Mutex` abaixo faz a regra valer mesmo se alguém errar).
pub struct PoolCopia {
    fios: usize,
    comum: Arc<Comum>,
    threads: Vec<Thread>,
    juntar: Vec<JoinHandle<()>>,
    trava: std::sync::Mutex<()>,
}

impl PoolCopia {
    /// Sobe `fios - 1` trabalhadores (a thread que chama é o primeiro fio). `fios` em `FIOS_MIN..=FIOS_MAX`.
    pub fn novo(fios: usize) -> Result<PoolCopia, String> {
        if !(FIOS_MIN..=FIOS_MAX).contains(&fios) {
            return Err(format!("fios fora de {FIOS_MIN}..={FIOS_MAX}: {fios}"));
        }
        let comum = Arc::new(Comum { gen: AtomicU64::new(0), dst: AtomicUsize::new(0), src: AtomicUsize::new(0), len: AtomicUsize::new(0), pend: AtomicUsize::new(0), fim: AtomicBool::new(false) });
        let mut threads = Vec::new();
        let mut juntar = Vec::new();
        for i in 1..fios {
            let c = comum.clone();
            let h = thread::Builder::new().name(format!("lastro-copia-{i}")).spawn(move || trabalhador(c, fios, i)).map_err(|e| {
                // desfaz o que já subiu
                comum.fim.store(true, Ordering::SeqCst);
                comum.gen.fetch_add(1, Ordering::SeqCst);
                for t in &threads {
                    Thread::unpark(t);
                }
                format!("não consegui subir a thread de cópia {i}: {e}")
            });
            match h {
                Ok(h) => {
                    threads.push(h.thread().clone());
                    juntar.push(h);
                }
                Err(e) => {
                    for h in juntar {
                        let _ = h.join();
                    }
                    return Err(e);
                }
            }
        }
        Ok(PoolCopia { fios, comum, threads, juntar, trava: std::sync::Mutex::new(()) })
    }

    pub fn fios(&self) -> usize {
        self.fios
    }

    /// Copia `src` para `dst` e só volta com TODAS as faixas copiadas. Pedaço menor que [`LIMIAR_PARALELO`] é copiado só por quem chama. Devolve se o pedaço foi dividido.
    ///
    /// # Safety
    /// `dst` aponta para `src.len()` bytes graváveis que não se sobrepõem a `src`, e ninguém lê nem escreve esses bytes até esta função voltar.
    pub unsafe fn copia(&self, dst: *mut u8, src: &[u8]) -> bool {
        let n = src.len();
        if n < LIMIAR_PARALELO || self.fios < 2 {
            // SAFETY: contrato acima.
            unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst, n) };
            return false;
        }
        let _g = self.trava.lock().unwrap_or_else(|e| e.into_inner());
        let c = &*self.comum;
        c.dst.store(dst as usize, Ordering::Relaxed);
        c.src.store(src.as_ptr() as usize, Ordering::Relaxed);
        c.len.store(n, Ordering::Relaxed);
        c.pend.store(self.fios - 1, Ordering::Relaxed);
        c.gen.fetch_add(1, Ordering::Release);
        for t in &self.threads {
            t.unpark();
        }
        let (ini, fim) = faixa(n, self.fios, 0);
        if fim > ini {
            // SAFETY: a faixa 0 está dentro de `0..n`, disjunta das dos trabalhadores.
            unsafe { std::ptr::copy_nonoverlapping(src.as_ptr().add(ini), dst.add(ini), fim - ini) };
        }
        while c.pend.load(Ordering::Acquire) != 0 {
            std::hint::spin_loop();
        }
        true
    }
}

fn trabalhador(c: Arc<Comum>, fios: usize, i: usize) {
    let mut visto = 0u64;
    loop {
        let mut giros = 0u32;
        loop {
            let g = c.gen.load(Ordering::Acquire);
            if g != visto {
                visto = g;
                break;
            }
            giros = giros.saturating_add(1);
            if giros < GIROS_ESPERA {
                std::hint::spin_loop();
            } else {
                thread::park_timeout(SONO);
            }
        }
        if c.fim.load(Ordering::Acquire) {
            return;
        }
        let (dst, src, len) = (c.dst.load(Ordering::Relaxed), c.src.load(Ordering::Relaxed), c.len.load(Ordering::Relaxed));
        let (ini, fim) = faixa(len, fios, i);
        if fim > ini {
            // SAFETY: o contrato de `PoolCopia::copia`: `dst` e `src` valem `len` bytes até `pend` chegar a 0, e esta faixa é só deste trabalhador.
            unsafe { std::ptr::copy_nonoverlapping((src + ini) as *const u8, (dst + ini) as *mut u8, fim - ini) };
        }
        c.pend.fetch_sub(1, Ordering::Release);
    }
}

impl Drop for PoolCopia {
    fn drop(&mut self) {
        self.comum.fim.store(true, Ordering::SeqCst);
        self.comum.gen.fetch_add(1, Ordering::SeqCst);
        for t in &self.threads {
            t.unpark();
        }
        for h in self.juntar.drain(..) {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chave_ausente_e_paralelo_o_padrao_ref_so_com_o_texto_exato_e_valor_invalido_e_erro() {
        assert_eq!(chave_do_texto(None).unwrap(), ChaveCache::Paralelo);
        assert_eq!(chave_do_texto(Some("ref")).unwrap(), ChaveCache::Ref);
        assert_eq!(chave_do_texto(Some("paralelo")).unwrap(), ChaveCache::Paralelo);
        for ruim in ["", "Paralelo", "PARALELO", "pinned", "paralelo ", " ref", "1", "true", "refparalelo", "off", "fixo"] {
            assert!(chave_do_texto(Some(ruim)).is_err(), "{ruim:?}");
        }
        assert_eq!(ChaveCache::Ref.nome(), "ref");
        assert_eq!(ChaveCache::Paralelo.nome(), "paralelo");
    }

    #[test]
    fn resolve_publica_uma_vez_e_o_ambiente_so_vale_na_primeira_leitura() {
        let cell = AtomicU8::new(E_NAO_DEF);
        assert_eq!(resolve(&cell, || Ok(ChaveCache::Paralelo)).unwrap(), ChaveCache::Paralelo);
        assert_eq!(resolve(&cell, || panic!("não devia ler o ambiente de novo")).unwrap(), ChaveCache::Paralelo);
        let vazia = AtomicU8::new(E_NAO_DEF);
        assert!(resolve(&vazia, || Err("ruim".into())).is_err());
        assert_eq!(vazia.load(Ordering::SeqCst), E_NAO_DEF, "erro não publica estado");
        assert_eq!(decodifica(7), None);
    }

    #[test]
    fn fios_ausente_e_o_padrao_e_so_inteiro_decimal_dentro_do_intervalo_vale() {
        assert_eq!(fios_do_texto(None).unwrap(), FIOS_PADRAO);
        // valores congelados no CRITERIO.md da unidade B (literais de propósito: mudar a constante tem de quebrar o teste)
        assert_eq!((FIOS_PADRAO, FIOS_MIN, FIOS_MAX, LIMIAR_PARALELO), (3, 2, 8, 256 * 1024));
        for n in FIOS_MIN..=FIOS_MAX {
            assert_eq!(fios_do_texto(Some(&n.to_string())).unwrap(), n);
        }
        for ruim in ["", "0", "1", "9", "100", "-3", "+3", "3.0", " 3", "3 ", "três", "0x3", "99999999999999999999999"] {
            assert!(fios_do_texto(Some(ruim)).is_err(), "{ruim:?}");
        }
        assert!(define_fios(1).is_err() && define_fios(9).is_err());
    }

    #[test]
    fn faixas_cobrem_o_pedaco_exatamente_sem_sobrepor_e_com_inicio_multiplo_de_64() {
        for fios in FIOS_MIN..=FIOS_MAX {
            for n in [0usize, 1, 63, 64, 65, 127, 128, 1000, 4096, LIMIAR_PARALELO - 1, LIMIAR_PARALELO, 1_114_112, 1_114_113, 3_342_336, 4 << 20] {
                let mut prox = 0usize;
                for i in 0..fios {
                    let (a, b) = faixa(n, fios, i);
                    assert!(a <= b && b <= n, "n={n} fios={fios} i={i}");
                    if a < b {
                        assert_eq!(a, prox, "faixa não contígua: n={n} fios={fios} i={i}");
                        assert_eq!(a % 64, 0, "início fora da linha de cache");
                        prox = b;
                    }
                }
                assert_eq!(prox, n, "faixas não cobrem n={n} fios={fios}");
            }
        }
    }

    #[test]
    #[should_panic]
    fn faixa_fora_dos_fios_e_erro() {
        let _ = faixa(100, 3, 3);
    }

    fn bytes_de(n: usize, semente: u64) -> Vec<u8> {
        let mut s = semente | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 24) as u8
            })
            .collect()
    }

    #[test]
    fn copia_paralela_e_bit_a_bit_igual_a_uma_thread_em_todos_os_tamanhos_e_fios_e_nao_escreve_fora() {
        for fios in FIOS_MIN..=FIOS_MAX {
            let pool = PoolCopia::new_para_teste(fios);
            for n in [0usize, 1, 63, 64, 65, LIMIAR_PARALELO - 1, LIMIAR_PARALELO, LIMIAR_PARALELO + 1, 1_114_112, 1_114_113, 3_342_336 + 7] {
                let src = bytes_de(n, n as u64 + 5);
                // guarda de 64 bytes antes e depois do destino
                let mut dst = vec![0xA5u8; n + 128];
                let dividiu = unsafe { pool.copia(dst.as_mut_ptr().add(64), &src) };
                assert_eq!(dividiu, n >= LIMIAR_PARALELO, "n={n} fios={fios}");
                assert_eq!(&dst[64..64 + n], &src[..], "n={n} fios={fios}");
                assert!(dst[..64].iter().all(|&b| b == 0xA5) && dst[64 + n..].iter().all(|&b| b == 0xA5), "escreveu fora do destino: n={n} fios={fios}");
            }
        }
    }

    impl PoolCopia {
        fn new_para_teste(fios: usize) -> PoolCopia {
            PoolCopia::novo(fios).expect("pool")
        }
    }

    #[test]
    fn muitas_copias_seguidas_no_mesmo_pool_nao_perdem_nem_misturam_geracoes() {
        let pool = PoolCopia::novo(4).unwrap();
        let mut dst = vec![0u8; 2 << 20];
        for k in 0..400usize {
            let n = LIMIAR_PARALELO + (k * 7919) % (1 << 20);
            let src = bytes_de(n, k as u64 * 31 + 1);
            dst.iter_mut().for_each(|b| *b = 0);
            unsafe { pool.copia(dst.as_mut_ptr(), &src) };
            assert_eq!(&dst[..n], &src[..], "geração {k}");
            assert!(dst[n..].iter().all(|&b| b == 0), "geração {k}: escreveu além do fim");
        }
    }

    #[test]
    fn pool_dorme_e_acorda_depois_de_ficar_ocioso_e_o_drop_junta_as_threads() {
        for _ in 0..20 {
            let pool = PoolCopia::novo(3).unwrap();
            let src = bytes_de(1 << 20, 9);
            let mut dst = vec![0u8; 1 << 20];
            unsafe { pool.copia(dst.as_mut_ptr(), &src) };
            assert_eq!(dst, src);
            // ocioso mais que os giros de espera: os trabalhadores já dormem em `park_timeout`
            std::thread::sleep(Duration::from_millis(15));
            dst.iter_mut().for_each(|b| *b = 0);
            unsafe { pool.copia(dst.as_mut_ptr(), &src) };
            assert_eq!(dst, src);
        } // o Drop de cada pool tem de voltar (um join preso travaria o teste)
    }

    #[test]
    fn pool_recusa_fios_fora_do_intervalo() {
        assert!(PoolCopia::novo(1).is_err());
        assert!(PoolCopia::novo(FIOS_MAX + 1).is_err());
    }

    #[test]
    fn contadores_so_somam_na_chave_certa_e_dividido_so_conta_em_paralelo() {
        let a = contadores();
        conta(ChaveCache::Ref, 10, true);
        let b = contadores();
        assert_eq!((b.pedacos_ref - a.pedacos_ref, b.bytes_ref - a.bytes_ref, b.pedacos_paralelo - a.pedacos_paralelo, b.divididos - a.divididos), (1, 10, 0, 0));
        conta(ChaveCache::Paralelo, 7, true);
        conta(ChaveCache::Paralelo, 5, false);
        let c = contadores();
        assert_eq!((c.pedacos_paralelo - b.pedacos_paralelo, c.bytes_paralelo - b.bytes_paralelo, c.divididos - b.divididos, c.pedacos_ref - b.pedacos_ref), (2, 12, 1, 0));
    }
}
