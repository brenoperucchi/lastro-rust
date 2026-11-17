//! Unidade B: a cópia do cache de experts em `LASTRO_CACHE=paralelo` contra `ref`, no dispositivo CUDA real e em puro CPU.
//! Critério e janela: `qual-runs/B-CACHE-EXPERTS-20261117/`. Os testes `gpu_*` são `#[ignore]` e, mesmo com `--ignored`, só tocam a GPU com `LASTRO_GPU_TESTES=1`
//! (sem a variável imprimem `IGNORADO` e voltam sem abrir contexto CUDA). Os testes sem prefixo `gpu_` rodam em CPU sempre.
//!
//! O que se confere (sem tolerância: movimentação de dados é exata): os bytes que chegam ao device são os mesmos bit a bit nas duas chaves, o número de pedaços
//! (`copias`) e de bytes (`bytes_copiados`) do dispositivo é igual, o pedaço grande foi de fato dividido entre os fios e o pedaço pequeno não.
use cuda_core::Device;
use moe_rt::cache_copia::{self, ChaveCache, LIMIAR_PARALELO};
use moe_rt::cache_experts::{Dispositivo, DispositivoCuda};
use std::sync::Arc;

static GPU: std::sync::Mutex<()> = std::sync::Mutex::new(());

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

/// Os tamanhos do Groot: o expert tem três fatias de 1.114.112 bytes (3.342.336 no total), o staging do G4e é 16 MiB (regiões de 4 MiB).
const FATIA_GROOT: usize = 3_342_336 / 3;
const STAGING_G4E: usize = 16 << 20;

#[test]
fn a_fatia_do_groot_passa_do_limiar_e_cabe_numa_regiao_entao_cada_expert_e_tres_pedacos_divididos() {
    assert_eq!(FATIA_GROOT, 1_114_112);
    assert!(FATIA_GROOT >= LIMIAR_PARALELO, "a fatia do expert tem de ser dividida em `paralelo`");
    assert!(FATIA_GROOT <= STAGING_G4E / 4, "uma fatia cabe numa região do anel: 1 pedaço por fatia, 3 por expert (G14: 9.750 cópias para 3.250 faltas)");
    assert_eq!(9750, 3 * 3250);
}

fn copia_e_le(s: &Arc<cuda_core::Stream>, staging: usize, partes: &[Vec<u8>], chave: ChaveCache) -> (Vec<u8>, u64, u64, cache_copia::Contadores) {
    let total: usize = partes.iter().map(|p| p.len()).sum();
    let mut dev = DispositivoCuda::novo(s.clone(), staging).expect("dispositivo");
    let dst = dev.alocar(total as u64 + 256).expect("alocar");
    cache_copia::define_chave(chave);
    let antes = cache_copia::contadores();
    let refs: Vec<&[u8]> = partes.iter().map(|p| p.as_slice()).collect();
    dev.copiar_para_device(dst, &refs).expect("copiar");
    dev.sincronizar().expect("sincronizar");
    let mut volta = vec![0u8; total];
    dev.ler_device(dst, &mut volta).expect("ler");
    let d = cache_copia::contadores();
    let dif = cache_copia::Contadores {
        pedacos_ref: d.pedacos_ref - antes.pedacos_ref,
        pedacos_paralelo: d.pedacos_paralelo - antes.pedacos_paralelo,
        bytes_ref: d.bytes_ref - antes.bytes_ref,
        bytes_paralelo: d.bytes_paralelo - antes.bytes_paralelo,
        divididos: d.divididos - antes.divididos,
    };
    (volta, dev.bytes_copiados, dev.copias, dif)
}

#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1 (janela controlada da unidade B)"]
fn gpu_expert_de_tres_fatias_chega_igual_em_ref_e_paralelo_com_as_mesmas_contagens() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = sessao() else { return };
    let partes: Vec<Vec<u8>> = (0..3).map(|k| bytes_de(FATIA_GROOT, 100 + k)).collect();
    let esperado: Vec<u8> = partes.concat();
    let (v_ref, b_ref, c_ref, d_ref) = copia_e_le(&s, STAGING_G4E, &partes, ChaveCache::Ref);
    let (v_par, b_par, c_par, d_par) = copia_e_le(&s, STAGING_G4E, &partes, ChaveCache::Paralelo);
    assert_eq!(v_ref, esperado, "ref");
    assert_eq!(v_par, esperado, "paralelo");
    assert_eq!((b_ref, c_ref), (3 * FATIA_GROOT as u64, 3));
    assert_eq!((b_par, c_par), (b_ref, c_ref), "mesmos bytes e mesmo número de cópias");
    assert_eq!((d_ref.pedacos_ref, d_ref.pedacos_paralelo, d_ref.divididos), (3, 0, 0));
    assert_eq!((d_par.pedacos_ref, d_par.pedacos_paralelo, d_par.divididos), (0, 3, 3));
    assert_eq!(d_par.bytes_paralelo, 3 * FATIA_GROOT as u64);
}

#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1 (janela controlada da unidade B)"]
fn gpu_pedacos_de_regiao_pequena_e_resto_impar_chegam_iguais_e_o_pequeno_nao_e_dividido() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = sessao() else { return };
    // staging de 1 MiB: regiões de 256 KiB (= LIMIAR_PARALELO); as partes de 1.000.003 e 70.001 bytes viram 4 pedaços (3 de 256 KiB mais um resto ímpar) e 1 pedaço pequeno
    let partes = vec![bytes_de(1_000_003, 7), bytes_de(70_001, 8)];
    let esperado: Vec<u8> = partes.concat();
    let (v_ref, b_ref, c_ref, _) = copia_e_le(&s, 1 << 20, &partes, ChaveCache::Ref);
    let (v_par, b_par, c_par, d) = copia_e_le(&s, 1 << 20, &partes, ChaveCache::Paralelo);
    assert_eq!(v_ref, esperado);
    assert_eq!(v_par, esperado);
    assert_eq!((b_par, c_par), (b_ref, c_ref));
    assert_eq!(b_ref, 1_070_004);
    assert_eq!(d.pedacos_paralelo, c_ref);
    assert!(d.divididos >= 3 && d.divididos < d.pedacos_paralelo, "os pedaços abaixo do limiar não são divididos: {d:?}");
}

#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1 (janela controlada da unidade B)"]
fn gpu_alternar_as_chaves_varias_vezes_no_mesmo_dispositivo_mantem_os_bytes_e_as_contagens() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = sessao() else { return };
    let total = 3 * FATIA_GROOT;
    let mut dev = DispositivoCuda::novo(s.clone(), STAGING_G4E).expect("dispositivo");
    let dst = dev.alocar(total as u64 + 256).expect("alocar");
    for rodada in 0..6u64 {
        let partes: Vec<Vec<u8>> = (0..3).map(|k| bytes_de(FATIA_GROOT, 1000 * rodada + k)).collect();
        let chave = if rodada % 2 == 0 { ChaveCache::Ref } else { ChaveCache::Paralelo };
        cache_copia::define_chave(chave);
        let refs: Vec<&[u8]> = partes.iter().map(|p| p.as_slice()).collect();
        dev.copiar_para_device(dst, &refs).expect("copiar");
        dev.sincronizar().expect("sincronizar");
        let mut volta = vec![0u8; total];
        dev.ler_device(dst, &mut volta).expect("ler");
        assert_eq!(volta, partes.concat(), "rodada {rodada} ({})", chave.nome());
    }
    assert_eq!(dev.copias, 18);
    assert_eq!(dev.bytes_copiados, 6 * total as u64);
}
