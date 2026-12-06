//! R3: `route_topk` na stream do motor e os pesos dos experts lidos do device. GPU-only, `#[ignore]`, só com `LASTRO_GPU_TESTES=1`.
//! 1. `gpu_r3_acc_dev_equals_acc_scalars`: os mesmos dados do `gpu_encadeia_fusao_cauda_bit_a_bit_n2048`: `acc_grade` (escalares) vs `acc_grade_dev` (w no device), e `tail_fused` vs `tail_fused_dev`.
//! 2. `gpu_r3_route_on_stream_equals_portable_route`: `RouteKernel::launch` vs `portable_route::route` bit a bit, e `bad == 0`.
//! 3. `gpu_r3_route_feeds_acc_on_the_same_stream`: o encadeamento sem espera no meio.
#![allow(unsafe_code)]
use cuda_core::Device;
use cutile::prelude::*;
use moe_rt::experts_grade::{acc_grade, tail_fused, acc_grade_dev, tail_fused_dev, Lanc, N_EXPERTS_GRADE};
use moe_rt::route_gpu::RouteKernel;
use std::sync::Arc;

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

const N: usize = 2048;

fn zeros(s: &Arc<cuda_core::Stream>, n: usize) -> Tensor<f32> {
    api::zeros::<f32>(&[n]).sync_on(s).unwrap_or_else(|e| panic!("zeros: {e:?}"))
}

fn up(s: &Arc<cuda_core::Stream>, v: &[f32]) -> Tensor<f32> {
    api::copy_host_vec_to_device(&Arc::new(v.to_vec())).sync_on(s).unwrap_or_else(|e| panic!("upload: {e:?}"))
}

fn down(s: &Arc<cuda_core::Stream>, t: &Tensor<f32>, n: usize) -> Vec<f32> {
    moe_rt::rascunho_fixo::baixa_direta(s, t, n).expect("download")
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1"]
fn gpu_r3_acc_dev_equals_acc_scalars() {
    let Some(s) = sessao() else { return };
    let mut seed: u64 = 0x9e3779b97f4a7c15;
    let mut next = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    };
    let dn_host: Vec<f32> = (0..N_EXPERTS_GRADE * N).map(|_| next()).collect();
    let shd_host: Vec<f32> = (0..N).map(|_| next()).collect();
    let w: [f32; N_EXPERTS_GRADE] = std::array::from_fn(|i| 0.05 + 0.11 * i as f32);
    let (dn, shd, porta, zero) = (up(&s, &dn_host), up(&s, &shd_host), up(&s, &[0.37f32]), zeros(&s, N));
    let w_dev = up(&s, &w);

    let (mut acc_s, mut shg_s, mut out_s) = (zeros(&s, N), zeros(&s, N), zeros(&s, N));
    let (mut acc_d, mut shg_d, mut out_d) = (zeros(&s, N), zeros(&s, N), zeros(&s, N));
    // SAFETY: cada tensor tem os tamanhos que os kernels precisam (N floats, 8 N para dn, um float para porta, 8 floats para w), N é potência de dois, cada launch é Sync.
    unsafe {
        acc_grade(&s, Lanc::Sync, &mut acc_s, &zero, &dn, &w, N).expect("acc_grade");
        tail_fused(&s, Lanc::Sync, &mut acc_s, &mut shg_s, &mut out_s, &zero, &dn, &shd, &porta, &w, N).expect("tail_fused");
        acc_grade_dev(&s, Lanc::Sync, &mut acc_d, &zero, &dn, &w_dev, N).expect("acc_grade_dev");
        tail_fused_dev(&s, Lanc::Sync, &mut acc_d, &mut shg_d, &mut out_d, &zero, &dn, &shd, &porta, &w_dev, N).expect("tail_fused_dev");
    }
    let a_s = down(&s, &acc_s, N);
    let g_s = down(&s, &shg_s, N);
    let o_s = down(&s, &out_s, N);
    let a_d = down(&s, &acc_d, N);
    let g_d = down(&s, &shg_d, N);
    let o_d = down(&s, &out_d, N);
    assert_eq!(bits(&a_s), bits(&a_d), "acc: dev differs from scalars");
    assert_eq!(bits(&g_s), bits(&g_d), "shg: dev differs from scalars");
    assert_eq!(bits(&o_s), bits(&o_d), "out: dev differs from scalars");
}

#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1"]
fn gpu_r3_route_on_stream_equals_portable_route() {
    let Some(s) = sessao() else { return };
    let rk = RouteKernel::load().expect("route_topk module");
    let vectors = moe_rt::portable_route::test_vectors();
    for (i, (logits, k)) in vectors.iter().enumerate() {
        let n = logits.len();
        let logits_dev = api::copy_host_vec_to_device(&Arc::new(logits.clone())).sync_on(&s).expect("upload logits");
        let mut probs = api::zeros::<f32>(&[n]).sync_on(&s).expect("zeros probs");
        let mut ids = api::zeros::<u32>(&[*k]).sync_on(&s).expect("zeros ids");
        let mut weights = api::zeros::<f32>(&[*k]).sync_on(&s).expect("zeros weights");
        let mut bad = api::zeros::<u32>(&[1]).sync_on(&s).expect("zeros bad");
        // SAFETY: tensores vivos até a espera da stream; tamanhos conferidos no launch.
        unsafe {
            rk.launch(&s, &logits_dev, *k, &mut probs, &mut ids, &mut weights, &mut bad).expect("launch");
        }
        let p_dev = moe_rt::rascunho_fixo::baixa_direta(&s, &probs, n).expect("download probs");
        let id_dev = moe_rt::rascunho_fixo::baixa_direta(&s, &ids, *k).expect("download ids");
        let w_dev = moe_rt::rascunho_fixo::baixa_direta(&s, &weights, *k).expect("download weights");
        let bad_dev = moe_rt::rascunho_fixo::baixa_direta(&s, &bad, 1).expect("download bad");
        let want = moe_rt::portable_route::route(logits, *k);
        assert_eq!(bits(&p_dev), bits(&want.probs), "vetor {i}: probs (n {n}, k {})", *k);
        assert_eq!(id_dev, want.ids, "vetor {i}: ids (n {n}, k {})", *k);
        assert_eq!(bits(&w_dev), bits(&want.weights), "vetor {i}: weights (n {n}, k {})", *k);
        assert_eq!(bad_dev[0], 0, "vetor {i}: bad != 0 (n {n}, k {})", *k);
    }
    println!("== r3 route: {} vetores conferidos bit a bit", vectors.len());
}

#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1"]
fn gpu_r3_route_feeds_acc_on_the_same_stream() {
    let Some(s) = sessao() else { return };
    let rk = RouteKernel::load().expect("route_topk module");
    // xorshift64* do portable_route, semente 0x2545F4914F6CDD1D, escala 4.0
    let mut x: u64 = 0x2545F4914F6CDD1D;
    let mut f32_range = || {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        let r = x.wrapping_mul(0x2545F4914F6CDD1D);
        x = r;
        ((r >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    };
    let dn_host: Vec<f32> = (0..N_EXPERTS_GRADE * N).map(|_| f32_range()).collect();
    let zero = zeros(&s, N);
    let dn = up(&s, &dn_host);
    for i in 0..200usize {
        let mut logits = vec![0f32; 128];
        for v in logits.iter_mut() { *v = f32_range() * 4.0; }
        let logits_dev = api::copy_host_vec_to_device(&Arc::new(logits.clone())).sync_on(&s).expect("upload logits");
        let k = 8usize;
        let mut probs = api::zeros::<f32>(&[128]).sync_on(&s).expect("zeros probs");
        let mut ids = api::zeros::<u32>(&[k]).sync_on(&s).expect("zeros ids");
        let mut weights = api::zeros::<f32>(&[k]).sync_on(&s).expect("zeros weights");
        let mut bad = api::zeros::<u32>(&[1]).sync_on(&s).expect("zeros bad");
        // SAFETY: tensores vivos até a espera da stream; tamanhos conferidos no launch; acc_grade_dev Async lê pesos da stream.
        unsafe {
            rk.launch(&s, &logits_dev, k, &mut probs, &mut ids, &mut weights, &mut bad).expect("launch");
            let mut acc_dev = zeros(&s, N);
            acc_grade_dev(&s, Lanc::Async, &mut acc_dev, &zero, &dn, &weights, N).expect("acc_grade_dev");
            s.synchronize().expect("sync");
            let a_dev = moe_rt::rascunho_fixo::baixa_direta(&s, &acc_dev, N).expect("download acc_dev");
            let r = moe_rt::portable_route::route(&logits, k);
            let w: [f32; N_EXPERTS_GRADE] = r.weights.try_into().unwrap();
            let mut acc_ref = zeros(&s, N);
            acc_grade(&s, Lanc::Sync, &mut acc_ref, &zero, &dn, &w, N).expect("acc_grade");
            let a_ref = moe_rt::rascunho_fixo::baixa_direta(&s, &acc_ref, N).expect("download acc_ref");
            assert_eq!(bits(&a_dev), bits(&a_ref), "vetor {i}: acc dev differs from reference");
        }
    }
    println!("== r3 feed: 200 vetores conferidos bit a bit");
}

#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1"]
fn gpu_r3_route_then_gather_equals_escreve_tabela() {
    use moe_rt::resident::{layer_table, GatherKernel};
    let Some(s) = sessao() else { return };
    const NE: usize = 128;
    let lay = moe_rt::moe_gpu::DimsMoe { n_embd: 2048, n_expert: NE, n_usados: 8, n_ff_exp: 512, n_ff_shexp: 512 }.layout();
    let b = lay.bytes_expert().unwrap() as u64;
    let addr: Vec<u64> = (0..2 * NE).map(|i| 0x7000_0000_0000u64 + ((i * 37) % (2 * NE)) as u64 * b).collect();
    let table_h = layer_table(&addr, 1, NE, lay).unwrap();
    let table = api::copy_host_vec_to_device(&Arc::new(table_h)).sync_on(&s).expect("table");
    let logits_h: Vec<f32> = (0..NE).map(|i| ((i * 73 % 101) as f32) * 0.01 - 0.5).collect();
    let logits = up(&s, &logits_h);
    let mut probs = zeros(&s, NE);
    let mut ids = api::zeros::<u32>(&[N_EXPERTS_GRADE]).sync_on(&s).expect("ids");
    let mut w = zeros(&s, N_EXPERTS_GRADE);
    let mut bad_r = api::zeros::<u32>(&[1]).sync_on(&s).expect("bad_r");
    let mut out = api::zeros::<i64>(&[3 * N_EXPERTS_GRADE]).sync_on(&s).expect("out");
    let mut bad_g = api::zeros::<u32>(&[1]).sync_on(&s).expect("bad_g");
    let rk = RouteKernel::load().expect("route");
    let gk = GatherKernel::load().expect("gather");
    // SAFETY: tamanhos conferidos pelos dois `launch`; todos os tensores vivem até as descidas abaixo, que esperam a stream; a mesma stream ordena route -> gather.
    unsafe {
        rk.launch(&s, &logits, N_EXPERTS_GRADE, &mut probs, &mut ids, &mut w, &mut bad_r).expect("route launch");
        gk.launch(&s, &table, &ids, NE, &mut out, &mut bad_g).expect("gather launch");
    }
    let ids_h = moe_rt::rascunho_fixo::baixa_direta(&s, &ids, N_EXPERTS_GRADE).expect("ids down");
    let out_h = moe_rt::rascunho_fixo::baixa_direta(&s, &out, 3 * N_EXPERTS_GRADE).expect("out down");
    let bad_h = moe_rt::rascunho_fixo::baixa_direta(&s, &bad_g, 1).expect("bad down");
    assert_eq!(bad_h, vec![0]);
    let want_ids: Vec<u32> = moe_rt::moe_gpu::decide(&logits_h, N_EXPERTS_GRADE).unwrap().ids().iter().map(|&i| i as u32).collect();
    assert_eq!(ids_h, want_ids, "route_topk difere de decide");
    let fatias: Vec<u64> = ids_h.iter().map(|&e| addr[NE + e as usize]).collect();
    let mut want = [0i64; 3 * N_EXPERTS_GRADE];
    moe_rt::experts_grade::escreve_tabela(&mut want, &fatias, lay).unwrap();
    assert_eq!(out_h, want.to_vec(), "gather_addrs difere de escreve_tabela");
}
