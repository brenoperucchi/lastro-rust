//! G3b: testes do cache real de experts quantizados (`moe_rt::cache_experts`).
//!
//! Testes de CPU (rodam sempre, sem tocar a GPU): GGUF sintético em arquivo temporário e um dispositivo FALSO (arena em RAM) que
//! implementa o mesmo trait `Dispositivo` do dispositivo CUDA. Cobrem: bytes copiados bit a bit contra o arquivo (por mmap e por
//! `read_at`, caminhos independentes), decisões idênticas às do simulador G3a (eventos, faltas, bytes, despejos), despejo, expert em
//! uso protegido, geração do slot, orçamento em bytes, pools por classe, pouso cheio com volta atrás, falha limpa se não couber.
//!
//! Testes de GPU (`gpu_*`, `#[ignore]`, só com `LASTRO_GPU_TESTES=1`, janela controlada): o mesmo cache com o dispositivo CUDA
//! sobre o Groot real; os critérios estão em `qual-runs/G3B-CACHE-REAL-20261114/CRITERIO.md` (congelado antes da execução) e as
//! tolerâncias do produto Q8_0 são as do G1g, copiadas sem alteração (`tests/q8_gpu_kernel.rs`).
use cuda_core::Device;
use cutile::prelude::*;
use moe_rt::cache_experts::*;
use moe_rt::cache_sim::{simular, Config, Fase, Lote as LoteSim, Particao, Politica};
use moe_rt::gguf::ConjuntoGguf;
use moe_rt::pool::Pool;
use moe_rt::q8_gpu::{bytes_linha, gemv_q8_expert, Mat};
use moe_rt::quant::{dequantiza_linha_q8_0, gemv_q8_0};
use std::collections::BTreeSet;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

fn lcg(s: &mut u64) -> u64 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *s >> 33
}

// ---------------------------------------------------------------------------------------------------------------------
// GGUF sintético

const E: usize = 8;
/// (hidden, inter) por camada: as camadas 0 e 1 têm 6.528 bytes por expert, a 2 tem 13.056 (duas classes).
const FORMAS: [(usize, usize); 3] = [(64, 32), (64, 32), (64, 64)];

struct TmpDir(PathBuf);
impl TmpDir {
    fn novo(nome: &str) -> TmpDir {
        let base = std::env::var_os("TMPDIR").map(PathBuf::from).unwrap_or_else(std::env::temp_dir);
        let p = base.join(format!("g3b-{nome}-{}", std::process::id()));
        std::fs::create_dir_all(&p).unwrap();
        TmpDir(p)
    }
}
impl Drop for TmpDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn s(v: &mut Vec<u8>, t: &str) {
    v.extend_from_slice(&(t.len() as u64).to_le_bytes());
    v.extend_from_slice(t.as_bytes());
}

/// GGUF v3 com os três tensores de experts (Q8_0, bytes pseudoaleatórios) de cada camada de `FORMAS`.
fn gguf_sintetico(dir: &Path) -> PathBuf {
    let mut tensores: Vec<(String, Vec<u64>, usize)> = Vec::new();
    for (l, &(h, i)) in FORMAS.iter().enumerate() {
        let gu = (i * (h / 32 * 34) * E) as usize;
        let dn = (h * (i / 32 * 34) * E) as usize;
        tensores.push((format!("blk.{l}.ffn_gate_exps.weight"), vec![h as u64, i as u64, E as u64], gu));
        tensores.push((format!("blk.{l}.ffn_up_exps.weight"), vec![h as u64, i as u64, E as u64], gu));
        tensores.push((format!("blk.{l}.ffn_down_exps.weight"), vec![i as u64, h as u64, E as u64], dn));
    }
    let mut cab = Vec::new();
    cab.extend_from_slice(b"GGUF");
    cab.extend_from_slice(&3u32.to_le_bytes());
    cab.extend_from_slice(&(tensores.len() as u64).to_le_bytes());
    cab.extend_from_slice(&0u64.to_le_bytes());
    let mut off = 0u64;
    for (n, d, b) in &tensores {
        s(&mut cab, n);
        cab.extend_from_slice(&(d.len() as u32).to_le_bytes());
        for x in d {
            cab.extend_from_slice(&x.to_le_bytes());
        }
        cab.extend_from_slice(&8u32.to_le_bytes());
        cab.extend_from_slice(&off.to_le_bytes());
        off += (*b as u64).div_ceil(32) * 32;
    }
    while cab.len() % 32 != 0 {
        cab.push(0);
    }
    let mut st = 0xC0FFEEu64;
    let mut dados = vec![0u8; off as usize];
    for b in dados.iter_mut() {
        *b = lcg(&mut st) as u8;
    }
    cab.extend_from_slice(&dados);
    let p = dir.join("sintetico.gguf");
    std::fs::write(&p, &cab).unwrap();
    p
}

fn abre(p: &Path, n_camadas: usize) -> Arc<FonteExperts> {
    let c = ConjuntoGguf::abrir(p).expect("abrir o GGUF");
    // SAFETY: arquivo de teste, só nosso, não é alterado enquanto a fonte vive.
    Arc::new(unsafe { FonteExperts::de_conjunto(&c, n_camadas) }.expect("fonte"))
}

/// As três fatias do expert lidas por `read_at` (caminho independente do mmap), concatenadas.
fn le_por_pread(c: &ConjuntoGguf, f: &FonteExperts, camada: usize, expert: usize) -> Vec<u8> {
    let mut out = Vec::new();
    for (parte, off, n) in f.posicao_no_arquivo(camada, expert) {
        let mut b = vec![0u8; n as usize];
        std::fs::File::open(&c.partes[parte].caminho).unwrap().read_exact_at(&mut b, off).unwrap();
        out.extend(b);
    }
    out
}

// ---------------------------------------------------------------------------------------------------------------------
// Dispositivo falso (arena em RAM)

const BASE: u64 = 0x1000_0000;

struct Falso {
    base: u64,
    arena: Vec<u8>,
    alocado: u64,
    limite: u64,
    staging: u64,
    copias: usize,
    falha_na_copia: Option<usize>,
}

impl Falso {
    fn novo(limite: u64, staging: u64) -> Falso {
        Falso { base: BASE, arena: Vec::new(), alocado: 0, limite, staging, copias: 0, falha_na_copia: None }
    }
    fn com_base(mut self, b: u64) -> Falso {
        self.base = b;
        self
    }
    fn fatia(&self, addr: u64, n: usize) -> &[u8] {
        let o = (addr - self.base) as usize;
        &self.arena[o..o + n]
    }
}

impl Dispositivo for Falso {
    fn alocar(&mut self, bytes: u64) -> Result<u64, ErroCache> {
        if self.alocado + bytes > self.limite {
            return Err(ErroCache::Dispositivo(format!("sem memória: {} + {bytes} > {}", self.alocado, self.limite)));
        }
        while self.arena.len() % 256 != 0 {
            self.arena.push(0);
        }
        let a = self.base + self.arena.len() as u64;
        self.arena.resize(self.arena.len() + bytes as usize, 0xEE);
        self.alocado += bytes;
        Ok(a)
    }
    fn staging_bytes(&self) -> u64 {
        self.staging
    }
    fn copiar_para_device(&mut self, dst: u64, partes: &[&[u8]]) -> Result<(), ErroCache> {
        self.copias += 1;
        if self.falha_na_copia == Some(self.copias) {
            return Err(ErroCache::Dispositivo("falha injetada".into()));
        }
        let mut o = (dst - self.base) as usize;
        for p in partes {
            self.arena[o..o + p.len()].copy_from_slice(p);
            o += p.len();
        }
        Ok(())
    }
    fn sincronizar(&mut self) -> Result<(), ErroCache> {
        Ok(())
    }
    fn ler_device(&mut self, addr: u64, out: &mut [u8]) -> Result<(), ErroCache> {
        out.copy_from_slice(self.fatia(addr, out.len()));
        Ok(())
    }
}

fn cfg(orc: u64, pouso: u64, pol: PoliticaCache) -> ConfigCache {
    ConfigCache { orcamento_bytes: orc, pouso_bytes: pouso, politica: pol, registrar_eventos: true }
}

const A: u64 = 6528;
const B: u64 = 13056;

fn cache(f: &Arc<FonteExperts>, orc: u64, pouso: u64, pol: PoliticaCache) -> CacheExperts<Falso> {
    CacheExperts::novo(f.clone(), cfg(orc, pouso, pol), Falso::novo(u64::MAX, 1 << 20)).expect("cache")
}

fn confere_entrada(c: &mut CacheExperts<Falso>, cj: &ConjuntoGguf, e: &Entrada) {
    let esperado = le_por_pread(cj, c.fonte(), e.camada(), e.expert());
    let mut got = vec![0u8; esperado.len()];
    c.dispositivo().ler_device(e.addr(), &mut got).unwrap();
    assert!(got == esperado, "bytes do device diferem do arquivo (camada {} expert {})", e.camada(), e.expert());
    let mmap: Vec<u8> = c.fonte().fatias(e.camada(), e.expert()).iter().flat_map(|x| x.iter().copied()).collect();
    assert!(mmap == esperado, "mmap difere do read_at");
}

// ---------------------------------------------------------------------------------------------------------------------
// Testes de CPU

#[test]
fn fonte_le_o_inventario_real_por_camada_e_tensor() {
    let d = TmpDir::novo("fonte");
    let p = gguf_sintetico(&d.0);
    let f = abre(&p, 3);
    assert_eq!((f.n_camadas(), f.n_experts()), (3, E));
    assert_eq!([f.bytes_expert(0), f.bytes_expert(1), f.bytes_expert(2)], [A, A, B]);
    assert_eq!(f.bytes_matrizes(0), [2176, 2176, 2176]);
    assert_eq!(f.bytes_matrizes(2), [4352, 4352, 4352]);
    let cat = f.catalogo().unwrap();
    assert_eq!((cat.n_classes(), cat.len(), cat.classe(0), cat.classe(E * 2)), (2, 3 * E, 0, 1));
    assert_eq!(f.layout(2).bytes_expert().unwrap() as u64, B);
    // camadas pedidas além das que existem: erro de fonte, não pânico
    let c = ConjuntoGguf::abrir(&p).unwrap();
    assert!(matches!(unsafe { FonteExperts::de_conjunto(&c, 4) }, Err(ErroCache::Fonte(_))));
}

#[test]
fn bytes_copiados_batem_com_o_arquivo_bit_a_bit_acerto_falta_e_bypass() {
    let d = TmpDir::novo("bytes");
    let p = gguf_sintetico(&d.0);
    let cj = ConjuntoGguf::abrir(&p).unwrap();
    let f = abre(&p, 3);
    // 2 slots da classe A e 1 da classe B; pouso de 3 experts do maior tamanho
    let mut c = cache(&f, 2 * B, 3 * B, PoliticaCache::Lru);
    let l1 = c.pedir(0, &[1, 2], Fase::Decode, 1).unwrap(); // 2 admitidos
    for e in l1.entradas() {
        assert!(!e.acerto());
        confere_entrada(&mut c, &cj, e);
    }
    let l2 = c.pedir(0, &[2, 3, 4], Fase::Decode, 2).unwrap(); // 2 em uso (um acerto) e os demais em bypass
    assert!(l2.entradas().iter().find(|e| e.expert() == 2).unwrap().acerto());
    assert_eq!(l2.entradas().iter().filter(|e| matches!(e.onde(), Onde::Pouso { .. })).count(), 2);
    for e in l2.entradas() {
        confere_entrada(&mut c, &cj, e);
    }
    // o expert 1 (em uso pelo l1) continua intacto
    for e in l1.entradas() {
        confere_entrada(&mut c, &cj, e);
    }
    c.liberar(l1).unwrap();
    c.liberar(l2).unwrap();
    let dg = c.diagnostico();
    assert_eq!((dg.lotes_abertos, dg.pinos, dg.pouso_ocupados), (0, 0, 0));
}

#[test]
fn decisoes_identicas_as_do_simulador_g3a() {
    let d = TmpDir::novo("sim");
    let p = gguf_sintetico(&d.0);
    let f = abre(&p, 3);
    let cat = f.catalogo().unwrap();
    for (pol, pol_sim) in [(PoliticaCache::SemDespejoNoPrefill, Politica::SemDespejoNoPrefill), (PoliticaCache::Lru, Politica::Lru)] {
        for orc in [2 * B, 6 * A, 10 * A] {
            let mut c = cache(&f, orc, 8 * B, pol);
            let mut st = 99u64;
            let mut lotes: Vec<LoteSim> = Vec::new();
            for b in 0..500u64 {
                let fase = if b < 120 { Fase::Prefill } else { Fase::Decode };
                let camada = (lcg(&mut st) % 3) as usize;
                let k = 1 + (lcg(&mut st) % 6) as usize;
                let mut ex = BTreeSet::new();
                while ex.len() < k {
                    ex.insert((lcg(&mut st) % E as u64) as usize);
                }
                let mut ex: Vec<usize> = ex.into_iter().collect();
                // embaralha a ordem do pedido (a ordem entra nas decisões e nos dois lados é a mesma)
                for i in (1..ex.len()).rev() {
                    ex.swap(i, (lcg(&mut st) % (i as u64 + 1)) as usize);
                }
                let l = c.pedir(camada, &ex, fase, b).unwrap();
                c.liberar(l).unwrap();
                lotes.push(LoteSim { fase, passo: if fase == Fase::Prefill { 0 } else { 1 }, geracao: b, camada, itens: ex.iter().map(|&e| f.item(camada, e)).collect(), tokens: 1 });
            }
            let r = simular(&cat, &lotes, 3, &Config { orcamento_bytes: orc, politica: pol_sim, particao: Particao::PorClasse, staging_bytes: 1 << 20, registrar_eventos: true }).unwrap();
            let m = c.metricas();
            assert_eq!(
                (m.acessos, m.hits, m.misses, m.bypass, m.bytes_transferidos, m.despejos),
                (r.total.acessos, r.total.hits, r.total.misses, r.total.bypass, r.total.bytes_transferidos, r.total.despejos),
                "{pol:?} orçamento {orc}"
            );
            assert_eq!(c.eventos(), &r.eventos[..], "{pol:?} orçamento {orc}: eventos diferentes dos do simulador");
            assert!(c.bytes_vram() <= orc + 8 * B);
        }
    }
}

#[test]
fn despejo_lru_reaproveita_o_slot_e_a_entrada_velha_falha() {
    let d = TmpDir::novo("desp");
    let p = gguf_sintetico(&d.0);
    let cj = ConjuntoGguf::abrir(&p).unwrap();
    let f = abre(&p, 3);
    let mut c = cache(&f, 2 * B, 3 * B, PoliticaCache::SemDespejoNoPrefill); // classe A: 2 slots
    assert_eq!(c.diagnostico().pools.iter().map(|p| p.slots).collect::<Vec<_>>(), vec![2, 1]);
    let l = c.pedir(0, &[0, 1], Fase::Decode, 1).unwrap();
    let velha = l.entradas()[0].clone(); // expert 0, o mais antigo
    c.liberar(l).unwrap();
    let l = c.pedir(0, &[2], Fase::Decode, 2).unwrap(); // despeja o expert 0 (LRU)
    assert_eq!(c.metricas().despejos, 1);
    assert!(!c.residente(0, 0) && c.residente(0, 1) && c.residente(0, 2));
    assert_eq!(l.entradas()[0].addr(), velha.addr(), "o slot do expert despejado é reaproveitado");
    assert!(!c.valida(&velha), "a entrada do expert despejado tem de falhar por geração");
    assert!(c.valida(&l.entradas()[0]));
    confere_entrada(&mut c, &cj, &l.entradas()[0]);
    c.liberar(l).unwrap();
}

#[test]
fn prefill_nao_despeja_nada_e_vira_bypass() {
    let d = TmpDir::novo("pre");
    let p = gguf_sintetico(&d.0);
    let f = abre(&p, 3);
    let mut c = cache(&f, 2 * B, 4 * B, PoliticaCache::SemDespejoNoPrefill);
    let l = c.pedir(0, &[0, 1], Fase::Prefill, 1).unwrap();
    c.liberar(l).unwrap();
    let l = c.pedir(0, &[2, 3], Fase::Prefill, 2).unwrap();
    let m = c.metricas().clone();
    assert_eq!((m.despejos, m.bypass), (0, 2), "no prefill cheio nada é despejado");
    assert!(c.residente(0, 0) && c.residente(0, 1) && !c.residente(0, 2));
    c.liberar(l).unwrap();
    // o mesmo pedido no decode despeja
    let l = c.pedir(0, &[2, 3], Fase::Decode, 3).unwrap();
    assert_eq!(c.metricas().despejos, 2);
    c.liberar(l).unwrap();
}

#[test]
fn expert_em_uso_nunca_e_despejado() {
    let d = TmpDir::novo("uso");
    let p = gguf_sintetico(&d.0);
    let cj = ConjuntoGguf::abrir(&p).unwrap();
    let f = abre(&p, 3);
    let mut c = cache(&f, 2 * B, 4 * B, PoliticaCache::Lru); // 2 slots da classe A
    let a = c.pedir(0, &[0, 1], Fase::Decode, 1).unwrap(); // em uso: o pool fica cheio de itens em uso
    let b = c.pedir(0, &[2, 3], Fase::Decode, 2).unwrap(); // não pode despejar nada: bypass dos dois
    assert_eq!((c.metricas().despejos, c.metricas().bypass), (0, 2));
    assert!(b.entradas().iter().all(|e| matches!(e.onde(), Onde::Pouso { .. })));
    for e in a.entradas().iter().chain(b.entradas()) {
        assert!(c.valida(e));
        confere_entrada(&mut c, &cj, e);
    }
    c.liberar(a).unwrap();
    // com o lote `a` solto, o mesmo pedido agora despeja
    let b2 = c.pedir(0, &[2, 3], Fase::Decode, 3).unwrap();
    assert_eq!(c.metricas().despejos, 2);
    c.liberar(b).unwrap();
    c.liberar(b2).unwrap();
    assert_eq!(c.diagnostico().pinos, 0);
}

#[test]
fn orcamento_em_bytes_e_pools_por_classe() {
    let d = TmpDir::novo("orc");
    let p = gguf_sintetico(&d.0);
    let f = abre(&p, 3);
    let c = CacheExperts::novo(f.clone(), cfg(100_000, 3 * B, PoliticaCache::Lru), Falso::novo(u64::MAX, 1 << 20)).unwrap();
    let dg = c.diagnostico();
    // classe A: 104.448 de 208.896 bytes de experts, metade do orçamento: 50.000 / 6.528 = 7 slots; classe B: 3 slots (39.168)
    assert_eq!(dg.pools.iter().map(|p| (p.classe_bytes_por_item, p.slots, p.orcamento_do_pool_bytes)).collect::<Vec<_>>(), vec![(A, 7, 50_000), (B, 3, 50_000)]);
    let usado: u64 = dg.pools.iter().map(|p| p.bytes_alocados).sum();
    assert!(usado <= 100_000, "pools passam do orçamento: {usado}");
    assert_eq!(c.bytes_vram(), usado + 3 * B, "bytes de VRAM = pools + pouso");
    assert!(c.bytes_vram() <= 100_000 + 3 * B);
}

#[test]
fn falha_limpa_se_nao_couber() {
    let d = TmpDir::novo("nc");
    let p = gguf_sintetico(&d.0);
    let f = abre(&p, 3);
    let novo = |orc, pouso, lim, st| CacheExperts::novo(f.clone(), cfg(orc, pouso, PoliticaCache::Lru), Falso::novo(lim, st)).map(|_| ());
    assert!(matches!(novo(B - 1, 2 * B, u64::MAX, 1 << 20), Err(ErroCache::NaoCabe(_))), "orçamento menor que um expert");
    assert!(matches!(novo(4 * B, B - 1, u64::MAX, 1 << 20), Err(ErroCache::NaoCabe(_))), "pouso menor que um expert");
    assert!(matches!(novo(4 * B, 2 * B, u64::MAX, B - 1), Err(ErroCache::NaoCabe(_))), "staging menor que um expert");
    assert!(matches!(novo(4 * B, 2 * B, 10, 1 << 20), Err(ErroCache::Dispositivo(_))), "o dispositivo recusa a alocação");
    assert!(novo(4 * B, 2 * B, u64::MAX, 1 << 20).is_ok());
}

#[test]
fn pouso_cheio_volta_atras_sem_deixar_pino_nem_slot() {
    let d = TmpDir::novo("pouso");
    let p = gguf_sintetico(&d.0);
    let f = abre(&p, 3);
    let mut c = cache(&f, 2 * B, B, PoliticaCache::Lru); // classe A: 2 slots, pouso de 1 expert
    let a = c.pedir(0, &[0, 1], Fase::Decode, 1).unwrap();
    let antes = c.diagnostico();
    // 3 faltas sem slot (tudo em uso) e o pouso só comporta 1
    let r = c.pedir(0, &[2, 3, 4], Fase::Decode, 2);
    assert!(matches!(r, Err(ErroCache::PousoCheio { cabe: 1, .. })), "{r:?}");
    assert_eq!(c.diagnostico(), antes, "o pedido que falhou não pode alterar pinos, slots nem pouso");
    c.liberar(a).unwrap();
    assert_eq!(c.diagnostico().pinos, 0);
    // e o cache continua utilizável
    let l = c.pedir(0, &[2], Fase::Decode, 3).unwrap();
    c.liberar(l).unwrap();
}

#[test]
fn falha_de_copia_no_meio_volta_atras() {
    let d = TmpDir::novo("copia");
    let p = gguf_sintetico(&d.0);
    let f = abre(&p, 3);
    let mut c = cache(&f, 4 * B, 2 * B, PoliticaCache::Lru);
    let l = c.pedir(0, &[0], Fase::Decode, 1).unwrap();
    c.liberar(l).unwrap();
    let antes = c.diagnostico();
    let n = c.dispositivo().copias;
    c.dispositivo().falha_na_copia = Some(n + 2); // a segunda cópia do próximo pedido falha
    let r = c.pedir(0, &[0, 1, 2], Fase::Decode, 2);
    assert!(matches!(r, Err(ErroCache::Dispositivo(_))), "{r:?}");
    assert_eq!(c.diagnostico(), antes);
    assert!(c.residente(0, 0) && !c.residente(0, 1) && !c.residente(0, 2), "o que foi admitido no pedido que falhou é esquecido");
    c.dispositivo().falha_na_copia = None;
    let l = c.pedir(0, &[0, 1, 2], Fase::Decode, 3).unwrap();
    c.liberar(l).unwrap();
}

#[test]
fn pedidos_invalidos_sao_recusados() {
    let d = TmpDir::novo("inv");
    let p = gguf_sintetico(&d.0);
    let f = abre(&p, 3);
    let mut c = cache(&f, 4 * B, 2 * B, PoliticaCache::Lru);
    assert!(matches!(c.pedir(3, &[0], Fase::Decode, 0), Err(ErroCache::Pedido(_))));
    assert!(matches!(c.pedir(0, &[E], Fase::Decode, 0), Err(ErroCache::Pedido(_))));
    assert!(matches!(c.pedir(0, &[1, 1], Fase::Decode, 0), Err(ErroCache::Pedido(_))));
    assert_eq!(c.diagnostico().pinos, 0);
    let l = c.pedir(0, &[1], Fase::Decode, 0).unwrap();
    let id_falso = c.pedir(0, &[2], Fase::Decode, 0).unwrap();
    c.liberar(l).unwrap();
    c.liberar(id_falso).unwrap();
}

// ---------------------------------------------------------------------------------------------------------------------
// Revisão 211: identidade do pouso, dono do lote, registro autoritativo, backing imutável, volta atrás com despejo

#[test]
fn pouso_tem_identidade_entrada_velha_de_bypass_falha() {
    let d = TmpDir::novo("pouso-id");
    let p = gguf_sintetico(&d.0);
    let cj = ConjuntoGguf::abrir(&p).unwrap();
    let f = abre(&p, 3);
    let mut c = cache(&f, 2 * B, B, PoliticaCache::Lru); // classe A: 2 slots; pouso de 1 expert
    let a = c.pedir(0, &[0, 1], Fase::Decode, 1).unwrap(); // pool inteiro em uso
    let ba = c.pedir(0, &[2], Fase::Decode, 2).unwrap(); // bypass A
    let velha = ba.entradas()[0].clone();
    assert!(matches!(velha.onde(), Onde::Pouso { .. }) && c.valida(&velha));
    c.liberar(ba).unwrap();
    assert!(!c.valida(&velha), "depois de liberar a entrada do pouso tem de falhar");
    let bb = c.pedir(0, &[3], Fase::Decode, 3).unwrap(); // bypass B, mesmo endereço
    let nova = bb.entradas()[0].clone();
    assert_eq!(nova.addr(), velha.addr(), "o mesmo slot de pouso foi reaproveitado");
    assert!(!c.valida(&velha), "a entrada velha continua inválida com outro expert no endereço");
    assert!(c.valida(&nova));
    confere_entrada(&mut c, &cj, &nova);
    c.liberar(bb).unwrap();
    c.liberar(a).unwrap();
}

#[test]
fn pouso_rollback_invalida_a_geracao() {
    let d = TmpDir::novo("pouso-rb");
    let p = gguf_sintetico(&d.0);
    let f = abre(&p, 3);
    let mut c = cache(&f, 2 * B, 2 * B, PoliticaCache::Lru);
    let a = c.pedir(0, &[0, 1], Fase::Decode, 1).unwrap();
    let n = c.dispositivo().copias;
    c.dispositivo().falha_na_copia = Some(n + 2); // 1a falta vai ao pouso, a 2a falha
    assert!(c.pedir(0, &[2, 3], Fase::Decode, 2).is_err());
    c.dispositivo().falha_na_copia = None;
    let ger_antes = c.diagnostico().pouso_ocupados;
    assert_eq!(ger_antes, 0, "o rollback devolveu o pouso");
    let b = c.pedir(0, &[4], Fase::Decode, 3).unwrap();
    let nova = b.entradas()[0].clone();
    assert!(c.valida(&nova));
    c.liberar(b).unwrap();
    assert!(!c.valida(&nova));
    c.liberar(a).unwrap();
}

#[test]
fn liberar_em_cache_errado_recusa_devolve_o_lote_e_o_dono_libera_depois() {
    let d = TmpDir::novo("dono");
    let p = gguf_sintetico(&d.0);
    let f = abre(&p, 3);
    let mut c1 = cache(&f, 2 * B, 2 * B, PoliticaCache::Lru);
    let mut c2 = cache(&f, 2 * B, 2 * B, PoliticaCache::Lru);
    // em cada cache: lote a (2 slots, pool cheio) e lote b (1 bypass); ids de lote iguais nos dois caches
    let a1 = c1.pedir(0, &[0, 1], Fase::Decode, 1).unwrap();
    let b1 = c1.pedir(0, &[2], Fase::Decode, 2).unwrap();
    let a2 = c2.pedir(0, &[0, 1], Fase::Decode, 1).unwrap();
    let b2 = c2.pedir(0, &[2], Fase::Decode, 2).unwrap();
    assert_eq!((c1.diagnostico().pinos, c1.diagnostico().pouso_ocupados, c1.diagnostico().lotes_abertos), (2, 1, 2));
    let (d1, d2) = (c1.diagnostico(), c2.diagnostico());
    // o cache errado recusa e DEVOLVE o mesmo lote, sem mudar nada
    let (e, a1) = c2.liberar(a1).unwrap_err();
    assert!(matches!(e, ErroCache::Pedido(_)), "{e:?}");
    let (e, b1) = c2.liberar(b1).unwrap_err(); // o lote com bypass também
    assert!(matches!(e, ErroCache::Pedido(_)), "{e:?}");
    assert_eq!(c2.diagnostico(), d2, "a recusa não pode mexer no cache errado");
    assert_eq!(c1.diagnostico(), d1, "nem no dono");
    // o dono libera os MESMOS lotes recuperados
    c1.liberar(a1).unwrap();
    c1.liberar(b1).unwrap();
    c2.liberar(a2).unwrap();
    c2.liberar(b2).unwrap();
    for c in [&c1, &c2] {
        let dg = c.diagnostico();
        assert_eq!((dg.lotes_abertos, dg.pinos, dg.pouso_ocupados), (0, 0, 0));
    }
}

#[test]
fn entrada_so_vale_no_cache_dono_mesmo_com_slot_geracao_e_item_iguais() {
    let d = TmpDir::novo("entrada-dono");
    let p = gguf_sintetico(&d.0);
    let f = abre(&p, 3);
    let novo = |base: u64| CacheExperts::novo(f.clone(), cfg(2 * B, 2 * B, PoliticaCache::Lru), Falso::novo(u64::MAX, 1 << 20).com_base(base)).unwrap();
    let (mut c1, mut c2) = (novo(0x1000_0000), novo(0x7000_0000));
    let (a1, b1) = (c1.pedir(0, &[0, 1], Fase::Decode, 1).unwrap(), c1.pedir(0, &[2], Fase::Decode, 2).unwrap());
    let (a2, b2) = (c2.pedir(0, &[0, 1], Fase::Decode, 1).unwrap(), c2.pedir(0, &[2], Fase::Decode, 2).unwrap());
    // mesmo item, pool, slot e geração nos dois (residente e pouso), endereços diferentes
    for (e1, e2) in a1.entradas().iter().chain(b1.entradas()).zip(a2.entradas().iter().chain(b2.entradas())) {
        assert_eq!((e1.item(), e1.onde()), (e2.item(), e2.onde()));
        assert_ne!(e1.addr(), e2.addr());
        assert!(c1.valida(e1) && c2.valida(e2));
        assert!(!c2.valida(e1) && !c1.valida(e2), "entrada estrangeira passou em valida (item {})", e1.item());
        let clone = e1.clone();
        assert!(c1.valida(&clone) && !c2.valida(&clone), "um clone válido continua válido só no dono");
    }
    c1.liberar(a1).unwrap();
    c1.liberar(b1).unwrap();
    c2.liberar(a2).unwrap();
    c2.liberar(b2).unwrap();
}

#[test]
fn dois_lotes_do_mesmo_item_deixam_um_pino_ao_liberar_um() {
    let d = TmpDir::novo("pinos");
    let p = gguf_sintetico(&d.0);
    let f = abre(&p, 3);
    let mut c = cache(&f, 2 * B, 2 * B, PoliticaCache::Lru);
    let l1 = c.pedir(0, &[0], Fase::Decode, 1).unwrap();
    let l2 = c.pedir(0, &[0], Fase::Decode, 2).unwrap(); // acerto: segundo pino no mesmo item
    assert_eq!(c.diagnostico().pinos, 2);
    // a cópia da entrada que um chamador faça (clone) não muda o que `liberar` retira: o registro é interno
    let mut copia: Vec<Entrada> = l1.entradas().to_vec();
    copia.push(copia[0].clone());
    copia.push(copia[0].clone());
    c.liberar(l1).unwrap();
    assert_eq!(c.diagnostico().pinos, 1, "liberar um dos dois lotes tem de deixar exatamente um pino");
    // o item continua protegido pelo lote 2: não pode ser despejado
    let l3 = c.pedir(0, &[1, 2, 3], Fase::Decode, 3).unwrap();
    assert!(c.residente(0, 0), "o item do lote 2 foi despejado");
    c.liberar(l3).unwrap();
    c.liberar(l2).unwrap();
    assert_eq!(c.diagnostico().pinos, 0);
}

#[test]
fn liberar_lote_de_pouso_so_devolve_o_pouso_do_proprio_lote() {
    let d = TmpDir::novo("pouso-dono");
    let p = gguf_sintetico(&d.0);
    let f = abre(&p, 3);
    let mut c = cache(&f, 2 * B, 2 * B, PoliticaCache::Lru);
    let a = c.pedir(0, &[0, 1], Fase::Decode, 1).unwrap();
    let b1 = c.pedir(0, &[2], Fase::Decode, 2).unwrap();
    let b2 = c.pedir(0, &[3], Fase::Decode, 3).unwrap();
    assert_eq!(c.diagnostico().pouso_ocupados, 2);
    c.liberar(b1).unwrap();
    assert_eq!(c.diagnostico().pouso_ocupados, 1);
    c.liberar(b2).unwrap();
    c.liberar(a).unwrap();
    assert_eq!(c.diagnostico().pouso_ocupados, 0);
}

#[test]
fn lote_descartado_sem_liberar_prende_pinos_e_isso_aparece_no_diagnostico() {
    let d = TmpDir::novo("vaza");
    let p = gguf_sintetico(&d.0);
    let f = abre(&p, 3);
    let mut c = cache(&f, 2 * B, 2 * B, PoliticaCache::Lru);
    drop(c.pedir(0, &[0, 1], Fase::Decode, 1).unwrap()); // contrato: descartar sem liberar prende os pinos
    let dg = c.diagnostico();
    assert_eq!((dg.lotes_abertos, dg.pinos), (1, 2));
    // e os experts presos nunca são despejados
    let l = c.pedir(0, &[2, 3], Fase::Decode, 2).unwrap();
    assert!(c.residente(0, 0) && c.residente(0, 1));
    c.liberar(l).unwrap();
}

#[test]
fn erro_depois_de_despejo_no_decode_deixa_estado_consistente_mas_nao_identico() {
    let d = TmpDir::novo("desp-erro");
    let p = gguf_sintetico(&d.0);
    let f = abre(&p, 3);
    let mut c = cache(&f, 2 * B, B, PoliticaCache::Lru); // 2 slots A, pouso de 1
    let l = c.pedir(0, &[0, 1], Fase::Decode, 1).unwrap();
    c.liberar(l).unwrap();
    let em_uso = c.pedir(0, &[1], Fase::Decode, 2).unwrap(); // expert 1 em uso, expert 0 fora de uso
    let desp0 = c.metricas().despejos;
    // 2: despeja o 0 e entra no slot livre; 3 e 4: sem slot (tudo em uso), 3 vai ao pouso, 4 estoura o pouso
    let r = c.pedir(0, &[2, 3, 4], Fase::Decode, 3);
    assert!(matches!(r, Err(ErroCache::PousoCheio { cabe: 1, .. })), "{r:?}");
    let dg = c.diagnostico();
    assert_eq!((dg.pinos, dg.pouso_ocupados, dg.lotes_abertos), (1, 0, 1), "pinos e pouso do pedido que falhou voltaram");
    assert!(!c.residente(0, 0), "a vítima já despejada não volta");
    assert!(!c.residente(0, 2), "o que foi admitido no pedido que falhou é esquecido");
    assert!(c.residente(0, 1));
    assert_eq!(c.metricas().despejos, desp0, "a vítima do pedido que falhou não conta em despejos");
    c.liberar(em_uso).unwrap();
    let l = c.pedir(0, &[0, 1, 2][..2], Fase::Decode, 4).unwrap();
    c.liberar(l).unwrap();
}

#[test]
fn mmap_usa_o_descritor_do_indice_e_nao_reabre_por_caminho() {
    let d = TmpDir::novo("origem");
    let p = gguf_sintetico(&d.0);
    let original = std::fs::read(&p).unwrap();
    let cj = ConjuntoGguf::abrir(&p).unwrap();
    // substitui o ARQUIVO no caminho por outro do mesmo tamanho e conteúdo diferente (rename troca o inode)
    let outro = d.0.join("outro.gguf");
    let mut conteudo = original.clone();
    let n = conteudo.len();
    for b in conteudo[n - 4096..].iter_mut() {
        *b ^= 0xFF;
    }
    std::fs::write(&outro, &conteudo).unwrap();
    std::fs::rename(&outro, &p).unwrap();
    assert_ne!(std::fs::read(&p).unwrap(), original);
    // SAFETY: arquivos de teste que não são alterados enquanto a fonte vive.
    let f = Arc::new(unsafe { FonteExperts::de_conjunto(&cj, 3) }.expect("fonte"));
    // a fonte tem de refletir o ARQUIVO original (o descritor do índice), não o que está agora no caminho
    let esperado = &original[original.len() - 4096..];
    let ultimo = f.posicao_no_arquivo(2, E - 1)[2];
    let fim = (ultimo.1 + ultimo.2) as usize;
    let f_bytes = f.fatias(2, E - 1)[2];
    assert_eq!(f_bytes, &original[fim - f_bytes.len()..fim], "o mmap veio do arquivo errado (reaberto por caminho)");
    assert!(original.len() >= 4096 && !esperado.is_empty());
}

#[test]
fn mmap_recusa_arquivo_que_mudou_de_tamanho_depois_do_indice() {
    let d = TmpDir::novo("tam");
    let p = gguf_sintetico(&d.0);
    let cj = ConjuntoGguf::abrir(&p).unwrap();
    // aumenta o arquivo pelo mesmo inode (o descritor do índice vê o novo tamanho)
    let mut f = std::fs::OpenOptions::new().append(true).open(&p).unwrap();
    std::io::Write::write_all(&mut f, &[0u8; 64]).unwrap();
    // SAFETY: arquivo de teste; a chamada deve ser recusada antes de mapear.
    let r = unsafe { FonteExperts::de_conjunto(&cj, 3) };
    assert!(matches!(r, Err(ErroCache::Fonte(_))), "tamanho diferente do índice tem de ser recusado");
}

#[test]
fn mmap_nao_duplica_o_modelo_em_ram() {
    // a fonte só guarda o mapeamento: o comprimento mapeado é o do arquivo e `bytes()` é o próprio mapeamento (sem Vec do modelo)
    let d = TmpDir::novo("semdup");
    let p = gguf_sintetico(&d.0);
    let f = abre(&p, 3);
    let tam = std::fs::metadata(&p).unwrap().len();
    let a = f.fatias(0, 0)[0].as_ptr() as usize;
    let b = f.fatias(0, 1)[0].as_ptr() as usize;
    assert_eq!(b - a, 2176, "fatias consecutivas ficam no mesmo mapeamento, uma depois da outra");
    assert!(tam > 0);
}

fn groot() -> Option<(PathBuf, ConjuntoGguf)> {
    let exige = std::env::var("LASTRO_EXIGE_MODELOS").as_deref() == Ok("1");
    let p = std::env::var_os("GROOT_GGUF").map(PathBuf::from).filter(|p| p.exists());
    assert!(p.is_some() || !exige, "LASTRO_EXIGE_MODELOS=1 e GROOT_GGUF ausente ou inexistente");
    match p {
        Some(p) => {
            let c = ConjuntoGguf::abrir(&p).expect("abrir o Groot");
            Some((p, c))
        }
        None => {
            eprintln!("IGNORADO (só a parte dos modelos): GROOT_GGUF ausente ou inexistente");
            None
        }
    }
}

/// O Groot real com o dispositivo falso: tamanhos reais (uma classe de 3.342.336 bytes), mmap real, decisões do simulador.
#[test]
fn groot_real_com_dispositivo_falso_igual_ao_simulador() {
    let Some((_, cj)) = groot() else { return };
    let params = moe_rt::gguf::ParamsQwen35Moe::de_conjunto(&cj).unwrap();
    let nl = params.camadas_sem_mtp() as usize;
    let f = // SAFETY: o GGUF do modelo é somente leitura e nenhum teste o altera.
    Arc::new(unsafe { FonteExperts::de_conjunto(&cj, nl) }.expect("fonte do Groot"));
    assert_eq!((nl, f.n_experts(), f.bytes_expert(0), f.bytes_expert(nl - 1)), (40, 128, 3_342_336, 3_342_336));
    let item = 3_342_336u64;
    let orc = 40 * item;
    let mut c = CacheExperts::novo(f.clone(), cfg(orc, 12 * item, PoliticaCache::SemDespejoNoPrefill), Falso::novo(u64::MAX, 16 << 20)).unwrap();
    assert_eq!(c.diagnostico().pools.len(), 1);
    assert_eq!(c.diagnostico().pools[0].slots, 40);
    let cat = f.catalogo().unwrap();
    let mut st = 5u64;
    let mut lotes = Vec::new();
    let mut guardadas = Vec::new();
    for b in 0..90u64 {
        let fase = if b < 40 { Fase::Prefill } else { Fase::Decode };
        let camada = (lcg(&mut st) % nl as u64) as usize;
        let k = if fase == Fase::Prefill { 6 } else { 8 };
        let mut ex = BTreeSet::new();
        while ex.len() < k {
            ex.insert((lcg(&mut st) % f.n_experts() as u64) as usize);
        }
        let ex: Vec<usize> = ex.into_iter().collect();
        let l = c.pedir(camada, &ex, fase, b).unwrap();
        if b % 15 == 0 {
            guardadas.extend(l.entradas().iter().take(2).cloned());
            for e in l.entradas().iter().take(2) {
                confere_entrada(&mut c, &cj, e);
            }
        }
        c.liberar(l).unwrap();
        lotes.push(LoteSim { fase, passo: (fase == Fase::Decode) as usize, geracao: b, camada, itens: ex.iter().map(|&e| f.item(camada, e)).collect(), tokens: 1 });
    }
    let r = simular(&cat, &lotes, nl, &Config { orcamento_bytes: orc, politica: Politica::SemDespejoNoPrefill, particao: Particao::PorClasse, staging_bytes: 16 << 20, registrar_eventos: true }).unwrap();
    assert_eq!(c.eventos(), &r.eventos[..]);
    assert_eq!(c.metricas().misses, r.total.misses);
    assert!(c.metricas().despejos > 0 && c.metricas().bypass > 0, "o traço de teste tem de exercitar despejo e bypass");
    println!("OK CPU/Groot: {} acessos, {} faltas, {} bypass, {} despejos, igual ao simulador", c.metricas().acessos, c.metricas().misses, c.metricas().bypass, c.metricas().despejos);
}

// ---------------------------------------------------------------------------------------------------------------------
// Testes de GPU (ignorados por padrão; só com LASTRO_GPU_TESTES=1). Tolerâncias do G1g copiadas sem alteração.

const U: f64 = 1.0 / 16_777_216.0;
const PISO_ABS_POR_COLUNA: f64 = 1e-30;
static GPU: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn gama(n: usize) -> f64 {
    let a = n as f64 * U;
    a / (1.0 - a)
}
fn prof_gpu(cols: usize) -> usize {
    cols / 32 + 5 + 2
}
fn prof_cpu(cols: usize) -> usize {
    cols / 64 + 8
}
fn tol_gpu(cols: usize, soma_abs: f64) -> f64 {
    gama(prof_gpu(cols)) * soma_abs + PISO_ABS_POR_COLUNA * cols as f64
}
fn tol_cpu(cols: usize, soma_abs: f64) -> f64 {
    gama(prof_cpu(cols)) * soma_abs + PISO_ABS_POR_COLUNA * cols as f64
}

fn vec_lcg(n: usize, seed: u64, amp: f32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((s >> 40) as f32 / 16777216.0) * 2.0 - 1.0) * amp
        })
        .collect()
}

fn exato_f64(w: &[u8], rows: usize, cols: usize, x: &[f32]) -> (Vec<f64>, Vec<f64>) {
    let por_linha = bytes_linha(cols).unwrap();
    let (mut ex, mut ab) = (Vec::new(), Vec::new());
    for r in 0..rows {
        let deq = dequantiza_linha_q8_0(&w[r * por_linha..(r + 1) * por_linha], cols).unwrap();
        let (mut e, mut a) = (0f64, 0f64);
        for (p, q) in deq.iter().zip(x) {
            let t = *p as f64 * *q as f64;
            e += t;
            a += t.abs();
        }
        ex.push(e);
        ab.push(a);
    }
    (ex, ab)
}

/// Mesma regra do G1g: GPU contra f64 exato e contra `gemv_q8_0` da CPU, com os limites rigorosos congelados.
fn compara(nome: &str, w: &[u8], rows: usize, cols: usize, x: &[f32], y: &[f32]) -> f64 {
    assert_eq!(y.len(), rows, "{nome}: tamanho de y");
    let (ex, ab) = exato_f64(w, rows, cols, x);
    let mut ycpu = vec![0f32; rows];
    gemv_q8_0(&Pool::new(4), w, rows, cols, x, &mut ycpu).unwrap();
    let mut pior = 0f64;
    for r in 0..rows {
        assert!(y[r].is_finite(), "{nome} linha {r}: y = {}", y[r]);
        let e_f64 = (y[r] as f64 - ex[r]).abs();
        let e_cpu = (y[r] as f64 - ycpu[r] as f64).abs();
        assert!(e_f64 <= tol_gpu(cols, ab[r]), "{nome} linha {r}: |y - f64| = {e_f64:e} > {:e}", tol_gpu(cols, ab[r]));
        let lim = tol_gpu(cols, ab[r]) + tol_cpu(cols, ab[r]);
        assert!(e_cpu <= lim, "{nome} linha {r}: |y - cpu| = {e_cpu:e} > {lim:e}");
        pior = pior.max(e_f64 / ab[r].max(1e-300));
    }
    pior
}

fn sessao() -> Option<Arc<cuda_core::Stream>> {
    if std::env::var("LASTRO_GPU_TESTES").as_deref() != Ok("1") {
        eprintln!("IGNORADO: LASTRO_GPU_TESTES=1 não definida (o teste de GPU não tocou o device)");
        return None;
    }
    match Device::new(0) {
        Ok(d) => {
            d.bind_to_thread().expect("bind_to_thread");
            Some(d.new_stream().expect("stream"))
        }
        Err(e) => {
            eprintln!("IGNORADO: sem GPU ({e:?})");
            None
        }
    }
}

fn sobe_f32(s: &Arc<cuda_core::Stream>, v: &[f32]) -> Tensor<f32> {
    api::copy_host_vec_to_device(&Arc::new(v.to_vec())).sync_on(s).unwrap()
}

const ITEM: u64 = 3_342_336;

fn fonte_groot(cj: &ConjuntoGguf) -> Arc<FonteExperts> {
    let params = moe_rt::gguf::ParamsQwen35Moe::de_conjunto(cj).unwrap();
    // SAFETY: o GGUF do modelo é somente leitura e nenhum teste o altera.
    Arc::new(unsafe { FonteExperts::de_conjunto(cj, params.camadas_sem_mtp() as usize) }.expect("fonte do Groot"))
}

fn cache_gpu(f: &Arc<FonteExperts>, s: &Arc<cuda_core::Stream>, slots: u64, pouso_slots: u64) -> CacheExperts<DispositivoCuda> {
    let dev = DispositivoCuda::novo(s.clone(), 16 << 20).expect("dispositivo");
    CacheExperts::novo(f.clone(), cfg(slots * ITEM, pouso_slots * ITEM, PoliticaCache::SemDespejoNoPrefill), dev).expect("cache na GPU")
}

/// Bit a bit: os bytes do slot lidos de volta da GPU contra o arquivo lido por `read_at`.
fn confere_gpu(c: &mut CacheExperts<DispositivoCuda>, cj: &ConjuntoGguf, e: &Entrada) {
    let esperado = le_por_pread(cj, c.fonte(), e.camada(), e.expert());
    let mut got = vec![0u8; esperado.len()];
    c.dispositivo().ler_device(e.addr(), &mut got).unwrap();
    assert!(got == esperado, "GPU: bytes do slot diferem do arquivo (camada {} expert {})", e.camada(), e.expert());
}

/// Produto Q8_0 das três matrizes do expert pelo kernel G1g sobre o endereço do slot, contra a CPU e o f64 (regra do G1g).
fn produto(s: &Arc<cuda_core::Stream>, c: &CacheExperts<DispositivoCuda>, cj: &ConjuntoGguf, e: &Entrada, semente: u64) -> f64 {
    let f = c.fonte();
    let lay = f.layout(e.camada());
    assert_eq!(lay.bytes_expert().unwrap() as u64, f.bytes_expert(e.camada()));
    let esperado = le_por_pread(cj, f, e.camada(), e.expert());
    let mut pior = 0f64;
    for m in [Mat::Gate, Mat::Up, Mat::Down] {
        let (off, rows, cols) = lay.matriz(0, m).unwrap();
        let w = &esperado[off..off + rows * bytes_linha(cols).unwrap()];
        let x = vec_lcg(cols, semente + off as u64, 3.0);
        let xd = sobe_f32(s, &x);
        let mut yd = api::zeros::<f32>(&[rows]).sync_on(s).unwrap();
        // SAFETY: o slot tem os bytes de um expert inteiro e vive (em uso) até o `liberar` do chamador; `sync_on` espera a stream.
        unsafe { gemv_q8_expert(s, e.addr(), lay, 0, m, &xd, &mut yd).expect("gemv_q8_expert") };
        let y = yd.to_host_vec().sync_on(s).unwrap();
        pior = pior.max(compara(&format!("gpu/cache/L{}E{}/{m:?}", e.camada(), e.expert()), w, rows, cols, &x, &y));
    }
    pior
}

#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1 (janela controlada)"]
fn gpu_cache_bytes_produto_despejo_e_simulador() {
    let Some(s) = sessao() else { return };
    let _trava = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let Some((_, cj)) = groot() else { return };
    let f = fonte_groot(&cj);
    let nl = f.n_camadas();
    assert_eq!((nl, f.n_experts(), f.bytes_expert(0)), (40, 128, ITEM));
    let mut c = cache_gpu(&f, &s, 48, 20);
    assert_eq!(c.diagnostico().pools.iter().map(|p| p.slots).collect::<Vec<_>>(), vec![48]);
    assert!(c.bytes_vram() <= 48 * ITEM + 20 * ITEM);
    let mut chamadas: Vec<(usize, Vec<usize>, Fase, u64)> = Vec::new();
    let mut pior_prod = 0f64;
    let mut n_prod = 0;
    // 1. prefill L0, 24 experts: todos admitidos
    let ex1: Vec<usize> = (0..24).collect();
    let l1 = c.pedir(0, &ex1, Fase::Prefill, 1).unwrap();
    chamadas.push((0, ex1, Fase::Prefill, 1));
    assert!(l1.entradas().iter().all(|e| !e.acerto() && matches!(e.onde(), Onde::Slot { .. })));
    // 2. prefill L1, 40 experts: 24 admitidos, 16 em bypass, nenhum despejo (o pool está cheio e o prefill não despeja)
    let ex2: Vec<usize> = (0..40).collect();
    let l2 = c.pedir(1, &ex2, Fase::Prefill, 2).unwrap();
    chamadas.push((1, ex2, Fase::Prefill, 2));
    let m = c.metricas().clone();
    assert_eq!((m.misses, m.hits, m.bypass, m.despejos), (24 + 40, 0, 16, 0));
    for e in l1.entradas().iter().chain(l2.entradas()) {
        confere_gpu(&mut c, &cj, e);
    }
    for e in [&l1.entradas()[0], &l1.entradas()[23], &l2.entradas()[0], &l2.entradas()[23], &l2.entradas()[24], &l2.entradas()[39]] {
        pior_prod = pior_prod.max(produto(&s, &c, &cj, e, 1000));
        n_prod += 1;
    }
    let antigas: Vec<Entrada> = l1.entradas().to_vec();
    c.liberar(l2).unwrap();
    c.liberar(l1).unwrap();
    // 3. decode L0 experts 0..8: 8 acertos (viram os mais recentes)
    let ex3: Vec<usize> = (0..8).collect();
    let l3 = c.pedir(0, &ex3, Fase::Decode, 3).unwrap();
    chamadas.push((0, ex3, Fase::Decode, 3));
    assert!(l3.entradas().iter().all(|e| e.acerto()));
    c.liberar(l3).unwrap();
    // 4. decode L2 experts 0..8: 8 faltas com o pool cheio, LRU despeja os 8 mais antigos fora de uso (L0 8..16)
    let ex4: Vec<usize> = (0..8).collect();
    let l4 = c.pedir(2, &ex4, Fase::Decode, 4).unwrap();
    chamadas.push((2, ex4, Fase::Decode, 4));
    assert_eq!(c.metricas().despejos, 8);
    for e in 8..16 {
        assert!(!c.residente(0, e), "L0E{e} deveria ter sido despejado");
    }
    for e in (0..8).chain(16..24) {
        assert!(c.residente(0, e), "L0E{e} deveria continuar residente");
    }
    for e in &antigas[8..16] {
        assert!(!c.valida(e), "entrada de expert despejado tem de falhar por geração");
    }
    for e in l4.entradas() {
        confere_gpu(&mut c, &cj, e);
    }
    for e in [&l4.entradas()[0], &l4.entradas()[7]] {
        pior_prod = pior_prod.max(produto(&s, &c, &cj, e, 2000));
        n_prod += 1;
    }
    c.liberar(l4).unwrap();
    // 5. igualdade com o simulador G3a sobre a mesma sequência de pedidos
    let cat = f.catalogo().unwrap();
    let lotes: Vec<LoteSim> = chamadas
        .iter()
        .map(|(cam, ex, fase, g)| LoteSim { fase: *fase, passo: (*fase == Fase::Decode) as usize, geracao: *g, camada: *cam, itens: ex.iter().map(|&e| f.item(*cam, e)).collect(), tokens: 1 })
        .collect();
    let r = simular(&cat, &lotes, nl, &Config { orcamento_bytes: 48 * ITEM, politica: Politica::SemDespejoNoPrefill, particao: Particao::PorClasse, staging_bytes: 16 << 20, registrar_eventos: true }).unwrap();
    assert_eq!(c.eventos(), &r.eventos[..], "decisões da GPU diferentes das do simulador");
    let dg = c.diagnostico();
    assert_eq!((dg.lotes_abertos, dg.pinos, dg.pouso_ocupados), (0, 0, 0));
    let dev = c.dispositivo();
    assert_eq!(dev.staging_bytes(), 16 << 20, "o staging pinned é limitado e constante");
    println!("staging pinned {} bytes; cópias {}; bytes copiados {}; bytes de VRAM alocados {}", dev.staging_bytes(), dev.copias, dev.bytes_copiados, dev.alocado_bytes);
    println!("OK GPU: bytes bit a bit, {n_prod} experts x 3 matrizes pelo kernel G1g (pior erro / soma|termos| {pior_prod:.2e}), despejo e geração, igual ao simulador");
}

#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1 (janela controlada)"]
fn gpu_cache_expert_em_uso_protegido() {
    let Some(s) = sessao() else { return };
    let _trava = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let Some((_, cj)) = groot() else { return };
    let f = fonte_groot(&cj);
    let mut c = cache_gpu(&f, &s, 12, 8);
    let ex_a: Vec<usize> = (0..12).collect();
    let a = c.pedir(0, &ex_a, Fase::Decode, 1).unwrap(); // pool inteiro em uso
    let b = c.pedir(1, &[0, 1, 2, 3], Fase::Decode, 2).unwrap(); // nada pode sair: 4 em bypass
    let m = c.metricas().clone();
    assert_eq!((m.despejos, m.bypass), (0, 4), "expert em uso despejado ou bypass inesperado");
    for e in a.entradas().iter().chain(b.entradas()) {
        assert!(c.valida(e));
        confere_gpu(&mut c, &cj, e);
    }
    let p1 = produto(&s, &c, &cj, &a.entradas()[0], 3000);
    let p2 = produto(&s, &c, &cj, &b.entradas()[0], 3100);
    c.liberar(a).unwrap();
    // com `a` solto, o mesmo pedido despeja 4 (os mais antigos de `a`) e os bytes novos estão certos
    let b2 = c.pedir(1, &[0, 1, 2, 3], Fase::Decode, 3).unwrap();
    assert_eq!(c.metricas().despejos, 4);
    for e in b2.entradas() {
        confere_gpu(&mut c, &cj, e);
    }
    c.liberar(b).unwrap();
    c.liberar(b2).unwrap();
    assert_eq!(c.diagnostico().pinos, 0);
    println!("OK GPU: expert em uso nunca despejado (pior erro do produto {:.2e})", p1.max(p2));
}

#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1 (janela controlada)"]
fn gpu_cache_orcamento_respeitado_e_falha_limpa() {
    let Some(s) = sessao() else { return };
    let _trava = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let Some((_, cj)) = groot() else { return };
    let f = fonte_groot(&cj);
    const FOLGA: u64 = 64 << 20;
    // orçamento respeitado: a VRAM que o device perdeu é a do cache (pools + pouso) mais pouco
    let (livre0, _) = DispositivoCuda::memoria_livre_total().unwrap();
    let c = cache_gpu(&f, &s, 100, 10);
    let (livre1, _) = DispositivoCuda::memoria_livre_total().unwrap();
    let perdeu = livre0 - livre1;
    println!("VRAM: cache de 100 slots + pouso de 10: bytes_vram {}, device perdeu {perdeu}", c.bytes_vram());
    assert_eq!(c.bytes_vram(), 110 * ITEM);
    assert!(perdeu >= c.bytes_vram() && perdeu <= c.bytes_vram() + FOLGA, "VRAM perdida {perdeu} fora de [{}, {}]", c.bytes_vram(), c.bytes_vram() + FOLGA);
    drop(c);
    let (livre2, _) = DispositivoCuda::memoria_livre_total().unwrap();
    assert!(livre2 + FOLGA >= livre0, "o cache não devolveu a VRAM ao cair: livre {livre2} contra {livre0}");
    // falha limpa: orçamento menor que um expert
    let dev = DispositivoCuda::novo(s.clone(), 16 << 20).unwrap();
    assert!(matches!(CacheExperts::novo(f.clone(), cfg(ITEM - 1, 4 * ITEM, PoliticaCache::Lru), dev), Err(ErroCache::NaoCabe(_))));
    // falha limpa: orçamento maior que a placa (14 GiB numa placa de 12 GiB): a alocação é recusada e nada fica alocado
    let dev = DispositivoCuda::novo(s.clone(), 16 << 20).unwrap();
    let r = CacheExperts::novo(f.clone(), ConfigCache { orcamento_bytes: 14 << 30, pouso_bytes: 4 * ITEM, politica: PoliticaCache::Lru, registrar_eventos: false }, dev);
    assert!(matches!(r, Err(ErroCache::Dispositivo(_))), "14 GiB deveria ser recusado pelo device");
    drop(r);
    let (livre3, _) = DispositivoCuda::memoria_livre_total().unwrap();
    assert!(livre3 + FOLGA >= livre0, "falha de alocação deixou VRAM presa: livre {livre3} contra {livre0}");
    println!("OK GPU: orçamento respeitado; falha limpa (orçamento menor que um expert e 14 GiB recusados, VRAM devolvida)");
}

/// Critério v2 (`qual-runs/G3B-CACHE-REAL-20261114/CRITERIO-v2.md`): a condição "produto sobre ACERTO" que a janela de 14/11 não mediu.
/// Escrito depois da revisão 211 e NÃO executado na GPU até haver aval para uma janela adicional.
#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1 (janela controlada, depende de aval)"]
fn gpu_cache_acerto_bytes_e_produto() {
    let Some(s) = sessao() else { return };
    let _trava = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let Some((_, cj)) = groot() else { return };
    let f = fonte_groot(&cj);
    let mut c = cache_gpu(&f, &s, 32, 8);
    let ex: Vec<usize> = (0..8).collect();
    let l1 = c.pedir(0, &ex, Fase::Decode, 1).unwrap();
    assert!(l1.entradas().iter().all(|e| !e.acerto()));
    let enderecos: Vec<u64> = l1.entradas().iter().map(|e| e.addr()).collect();
    c.liberar(l1).unwrap();
    let l2 = c.pedir(0, &ex, Fase::Decode, 2).unwrap();
    assert_eq!(c.metricas().hits, 8, "os 8 pedidos da segunda vez têm de ser acertos");
    let mut pior = 0f64;
    for (k, e) in l2.entradas().iter().enumerate() {
        assert!(e.acerto(), "entrada {k} não é acerto");
        assert_eq!(e.addr(), enderecos[k], "o acerto tem de apontar para o slot admitido antes");
        assert!(c.valida(e));
        confere_gpu(&mut c, &cj, e);
    }
    for k in [0usize, 3, 7] {
        pior = pior.max(produto(&s, &c, &cj, &l2.entradas()[k], 5000 + k as u64));
    }
    c.liberar(l2).unwrap();
    let dg = c.diagnostico();
    assert_eq!((dg.lotes_abertos, dg.pinos, dg.pouso_ocupados), (0, 0, 0));
    println!("OK GPU: 8 acertos com bytes bit a bit e 3 experts x 3 matrizes pelo kernel G1g (pior erro / soma|termos| {pior:.2e})");
}

// ---------------------------------------------------------------------------------------------------------------------
// R3: residência total e tabela expert→endereço

#[test]
fn r3_preload_all_makes_every_expert_resident_and_the_table_never_moves() {
    let d = TmpDir::novo("r3-total");
    let p = gguf_sintetico(&d.0);
    let cj = ConjuntoGguf::abrir(&p).unwrap();
    let f = abre(&p, 3);
    let total = f.total_expert_bytes();
    assert_eq!(total, 2 * E as u64 * A + E as u64 * B);
    let mut c = cache(&f, total, B, PoliticaCache::Lru);
    assert!(c.address_table().is_none(), "sem a carga não há tabela");
    assert!(!c.is_fully_resident());
    c.preload_all().unwrap();
    assert!(c.is_fully_resident());
    assert_eq!(c.dispositivo().copias, 3 * E, "uma cópia por expert");
    let m = c.metricas().clone();
    assert_eq!((m.acessos, m.misses, m.despejos, m.bypass), (0, 0, 0, 0), "a carga não entra nas métricas");
    assert!(c.eventos().is_empty());
    let t = c.address_table().unwrap();
    assert_eq!(t.len(), 3 * E);
    for l in 0..3 {
        for e in 0..E {
            let esperado = le_por_pread(&cj, &f, l, e);
            let mut got = vec![0u8; esperado.len()];
            c.dispositivo().ler_device(t[l * E + e], &mut got).unwrap();
            assert!(got == esperado, "camada {l} expert {e}: bytes do device diferem do arquivo");
        }
    }
    // depois da carga: só acertos, nenhuma cópia, os mesmos endereços (prefill e decode)
    let mut st = 7u64;
    for g in 1..200u64 {
        let l = (lcg(&mut st) % 3) as usize;
        let mut ex = BTreeSet::new();
        while ex.len() < 4 {
            ex.insert((lcg(&mut st) % E as u64) as usize);
        }
        let ex: Vec<usize> = ex.into_iter().collect();
        let fase = if g % 2 == 0 { Fase::Prefill } else { Fase::Decode };
        let lote = c.pedir(l, &ex, fase, g).unwrap();
        for en in lote.entradas() {
            assert!(en.acerto(), "camada {l} expert {}: falta depois da carga total", en.expert());
            assert_eq!(en.addr(), t[l * E + en.expert()], "o endereço do lote difere da tabela");
        }
        c.liberar(lote).unwrap();
    }
    assert_eq!(c.dispositivo().copias, 3 * E, "nenhuma cópia depois da carga");
    let m = c.metricas().clone();
    assert_eq!((m.hits, m.misses, m.despejos, m.bypass), (m.acessos, 0, 0, 0));
    assert_eq!(c.address_table().unwrap(), t, "a tabela não muda");
}

#[test]
fn r3_preload_all_refuses_before_copying_when_a_pool_is_short() {
    let d = TmpDir::novo("r3-curto");
    let p = gguf_sintetico(&d.0);
    let f = abre(&p, 3);
    // um byte a menos: a classe A fica com 15 slots para 16 experts
    let mut c = cache(&f, f.total_expert_bytes() - 1, B, PoliticaCache::Lru);
    assert!(matches!(c.preload_all(), Err(ErroCache::NaoCabe(_))));
    assert_eq!(c.dispositivo().copias, 0, "a recusa vem antes de qualquer cópia");
    assert!(!c.residente(0, 0) && !c.is_fully_resident() && c.address_table().is_none());
}

#[test]
fn r3_preload_all_refuses_an_open_batch_and_keeps_what_is_already_resident() {
    let d = TmpDir::novo("r3-aberto");
    let p = gguf_sintetico(&d.0);
    let f = abre(&p, 3);
    let mut c = cache(&f, f.total_expert_bytes(), B, PoliticaCache::Lru);
    let l = c.pedir(0, &[1], Fase::Decode, 1).unwrap();
    assert!(matches!(c.preload_all(), Err(ErroCache::Pedido(_))));
    assert_eq!(c.dispositivo().copias, 1, "a recusa não copia nada");
    c.liberar(l).unwrap();
    c.preload_all().unwrap(); // o expert 1 da camada 0 já residente vira acerto; os outros 23 são copiados
    assert!(c.is_fully_resident());
    assert_eq!(c.dispositivo().copias, 3 * E);
    let dg = c.diagnostico();
    assert_eq!((dg.lotes_abertos, dg.pinos, dg.pouso_ocupados), (0, 0, 0));
}

#[test]
fn r3_copy_failure_rolls_back_the_current_layer_and_a_second_call_completes() {
    let d = TmpDir::novo("r3-falha");
    let p = gguf_sintetico(&d.0);
    let f = abre(&p, 3);
    let dev = Falso { falha_na_copia: Some(E + 3), ..Falso::novo(u64::MAX, 1 << 20) };
    let mut c = CacheExperts::novo(f.clone(), cfg(f.total_expert_bytes(), B, PoliticaCache::Lru), dev).unwrap();
    assert!(matches!(c.preload_all(), Err(ErroCache::Dispositivo(_))));
    assert!((0..E).all(|e| c.residente(0, e)), "a camada 0 terminou antes da falha e fica");
    assert!((0..E).all(|e| !c.residente(1, e)), "a camada 1 volta atrás inteira");
    assert!(!c.is_fully_resident() && c.address_table().is_none());
    let dg = c.diagnostico();
    assert_eq!((dg.lotes_abertos, dg.pinos, dg.pouso_ocupados), (0, 0, 0));
    c.dispositivo().falha_na_copia = None;
    c.preload_all().unwrap();
    assert!(c.is_fully_resident());
    assert_eq!(c.address_table().unwrap().len(), 3 * E);
}
