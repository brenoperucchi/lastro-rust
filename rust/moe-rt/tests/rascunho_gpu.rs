//! Unidade A: as cópias diretas de `rascunho_fixo` (`baixa_direta`, `baixa_varias`, `sobe_em`, `enfileira_em`) contra o caminho que `ref` usa, na GPU.
//! Critério e janela: `qual-runs/A-LANCAMENTOS-20261117/`. Os testes `gpu_*` são `#[ignore]` e, mesmo com `--ignored`, só tocam a GPU com `LASTRO_GPU_TESTES=1`
//! (sem a variável imprimem `IGNORADO` e voltam sem abrir contexto CUDA). Os testes sem prefixo `gpu_` rodam em CPU sempre.
//!
//! O que se confere (todos sem tolerância: movimentação de dados é exata): os bytes que voltam são os mesmos bit a bit, `sobe_em` não troca o endereço do tensor
//! (nenhuma alocação), erros de tamanho são recusados antes de tocar a GPU, e o perfil conta uma `baixa` (e nenhuma `aloca`) por descida direta.
use cuda_core::Device;
use cutile::prelude::*;
use moe_rt::perfil_g6::{self as perfil, Modo};
use moe_rt::rascunho_fixo::{baixa_direta, baixa_varias, contagem_de_linhas, enfileira_em, sobe_em};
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

/// Padrões de bits que um `memcpy` tem de preservar (inclui NaN com carga útil, infinitos, subnormais e zero negativo).
fn padrao(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| match i % 6 {
            0 => f32::from_bits(0x7fc0_1234),
            1 => f32::INFINITY,
            2 => f32::from_bits(1),
            3 => -0.0,
            4 => f32::from_bits(0xdead_beef),
            _ => i as f32 * 0.37 - 5.0,
        })
        .collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn sobe(s: &Arc<cuda_core::Stream>, v: &[f32]) -> Tensor<f32> {
    api::copy_host_vec_to_device(&Arc::new(v.to_vec())).sync_on(s).unwrap()
}

#[test]
fn padrao_de_teste_tem_os_casos_dificeis() {
    let p = padrao(12);
    assert!(p[0].is_nan() && p[1].is_infinite() && p[2] != 0.0 && p[3].to_bits() == 0x8000_0000);
    assert_eq!(bits(&p), bits(&p.clone()));
}

#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1 (janela controlada)"]
fn gpu_baixa_direta_devolve_os_mesmos_bits_que_o_caminho_antigo() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = sessao() else { return };
    for n in [1usize, 7, 2048, 4097] {
        let v = padrao(n);
        let t = sobe(&s, &v);
        let antigo = sobe(&s, &v).to_host_vec().sync_on(&s).unwrap();
        let novo = baixa_direta(&s, &t, n).expect("baixa_direta");
        assert_eq!(bits(&novo), bits(&antigo), "n {n}");
        assert_eq!(bits(&novo), bits(&v), "n {n}");
        // prefixo
        let k = n / 2 + 1;
        assert_eq!(bits(&baixa_direta(&s, &t, k).unwrap()), bits(&v[..k]), "prefixo {k} de {n}");
    }
    let t = sobe(&s, &padrao(8));
    assert!(baixa_direta(&s, &t, 0).unwrap().is_empty(), "n = 0 não toca a GPU");
    assert!(baixa_direta(&s, &t, 9).is_err(), "mais que o tensor é erro");
}

#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1 (janela controlada)"]
fn gpu_baixa_varias_devolve_cada_tensor_em_uma_espera() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = sessao() else { return };
    let (a, b, c) = (padrao(2048), padrao(2048).iter().rev().cloned().collect::<Vec<_>>(), (0..2048).map(|i| i as f32).collect::<Vec<_>>());
    let (ta, tb, tc) = (sobe(&s, &a), sobe(&s, &b), sobe(&s, &c));
    let r = baixa_varias(&s, &[(&ta, 2048), (&tb, 2048), (&tc, 2048)]).expect("baixa_varias");
    assert_eq!(r.len(), 3);
    assert_eq!((bits(&r[0]), bits(&r[1]), bits(&r[2])), (bits(&a), bits(&b), bits(&c)));
    assert!(baixa_varias(&s, &[(&ta, 2049)]).is_err());
    assert!(baixa_varias(&s, &[(&ta, 0)]).is_err());
    // nenhuma cópia parcial: o erro de tamanho acontece ANTES de qualquer cópia
    assert!(baixa_varias(&s, &[(&ta, 8), (&tb, 4096)]).is_err());
}

#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1 (janela controlada)"]
fn gpu_sobe_em_escreve_no_lugar_sem_trocar_o_endereco_e_recusa_tamanho_errado() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = sessao() else { return };
    let mut t = api::zeros::<f32>(&[2048]).sync_on(&s).unwrap();
    let antes = t.device_pointer().cu_deviceptr();
    for rodada in 0..3 {
        let v: Vec<f32> = padrao(2048).iter().map(|x| f32::from_bits(x.to_bits() ^ rodada)).collect();
        sobe_em(&s, &mut t, &v).expect("sobe_em");
        assert_eq!(t.device_pointer().cu_deviceptr(), antes, "o tensor não pode mudar de endereço");
        assert_eq!(bits(&baixa_direta(&s, &t, 2048).unwrap()), bits(&v), "rodada {rodada}");
    }
    assert!(sobe_em(&s, &mut t, &padrao(2047)).is_err());
    assert!(sobe_em(&s, &mut t, &padrao(2049)).is_err());
    // tensor 2D (a atenção sobe qfull `[nh, 2h]`): a contagem é o produto das dimensões
    let mut t2 = api::zeros::<f32>(&[4, 8]).sync_on(&s).unwrap();
    let v2 = padrao(32);
    sobe_em(&s, &mut t2, &v2).expect("sobe_em 2D");
    assert_eq!(bits(&baixa_direta(&s, &t2, 32).unwrap()), bits(&v2));
    // i32 (o `lens` da atenção)
    let mut l = api::zeros::<i32>(&[1]).sync_on(&s).unwrap();
    sobe_em(&s, &mut l, &[4242i32]).expect("sobe_em i32");
    assert_eq!(baixa_direta(&s, &l, 1).unwrap(), vec![4242i32]);
}

#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1 (janela controlada)"]
fn gpu_enfileira_em_leva_a_tabela_de_192_bytes_depois_da_espera() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = sessao() else { return };
    let mut tab_d = api::zeros::<i64>(&[24]).sync_on(&s).unwrap();
    let antes = tab_d.device_pointer().cu_deviceptr();
    let mut tab_h = [0i64; 24];
    let layout = moe_rt::q8_gpu::LayoutExpert { hidden: 2048, inter: 512 };
    for camada in 0..4u64 {
        let fatias: Vec<u64> = (0..8).map(|i| 0x7000_0000_0000 + camada * 0x1000_0000 + i * 0x10_0000).collect();
        moe_rt::experts_grade::escreve_tabela(&mut tab_h, &fatias, layout).unwrap();
        // SAFETY: `tab_h` vive até depois da `synchronize` logo abaixo (a espera da stream) e `tab_d` tem 24 entradas.
        unsafe { enfileira_em(&s, &mut tab_d, &tab_h).expect("enfileira_em") };
        // SAFETY: só espera a stream.
        unsafe { s.synchronize().expect("synchronize") };
        assert_eq!(tab_d.device_pointer().cu_deviceptr(), antes);
        let lida = baixa_direta(&s, &tab_d, 24).unwrap();
        assert_eq!(lida, tab_h.to_vec(), "camada {camada}");
        assert_eq!(lida, moe_rt::experts_grade::tabela_enderecos(&fatias, layout).unwrap(), "camada {camada}: igual à tabela do caminho ref");
    }
    // tamanho errado recusado
    // SAFETY: a chamada recusa antes de enfileirar qualquer cópia.
    assert!(unsafe { enfileira_em(&s, &mut tab_d, &tab_h[..23]) }.is_err());
}

#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1 (janela controlada)"]
fn gpu_perfil_conta_uma_baixa_e_nenhuma_aloca_por_descida_direta() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = sessao() else { return };
    let t = sobe(&s, &padrao(2048));
    let mut u = api::zeros::<f32>(&[2048]).sync_on(&s).unwrap();
    perfil::define_modo(Modo::Parede);
    perfil::zera();
    let _ = baixa_direta(&s, &t, 2048).unwrap();
    let _ = baixa_varias(&s, &[(&t, 2048), (&t, 2048), (&t, 1024)]).unwrap();
    sobe_em(&s, &mut u, &padrao(2048)).unwrap();
    let (linhas, _) = perfil::tira();
    perfil::define_modo(Modo::Desligado);
    let c = contagem_de_linhas(&linhas);
    assert_eq!((c.aloca, c.baixa, c.sobe, c.kernel, c.sync), (0, 2, 1, 0, 0), "uma descida, uma descida de três, uma subida; nenhuma alocação");
}
