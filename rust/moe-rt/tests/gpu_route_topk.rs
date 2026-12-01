//! Teste de GPU do kernel PTX `route_topk` (Tarefa 03). Fica `#[ignore]`: não roda agora; a janela de GPU ainda não foi
//! autorizada. Usa a API do driver direto (`cuda_core::sys`), como `src/bin/a1-doorbell.rs`.
use cuda_core::sys;
use std::ffi::{c_void, CString};

macro_rules! ck {
    ($e:expr) => {{
        let code = unsafe { $e };
        assert_eq!(code, sys::cudaError_enum_CUDA_SUCCESS, "{} devolveu {}", stringify!($e), code);
    }};
}

/// Rodar com `--release --test gpu_route_topk -- --ignored --nocapture` na janela.
#[test]
#[ignore]
fn gpu_route_topk_matches_portable_route() {
    ck!(sys::cuInit(0));
    let mut dev = 0;
    ck!(sys::cuDeviceGet(&mut dev, 0));
    let mut ctx = std::ptr::null_mut();
    ck!(sys::cuDevicePrimaryCtxRetain(&mut ctx, dev));
    ck!(sys::cuCtxSetCurrent(ctx));

    let src = CString::new(moe_rt::route_ptx::PTX).unwrap();
    let mut module = std::ptr::null_mut();
    ck!(sys::cuModuleLoadData(&mut module, src.as_ptr() as *const c_void));
    let fname = CString::new("route_topk").unwrap();
    let mut func = std::ptr::null_mut();
    ck!(sys::cuModuleGetFunction(&mut func, module, fname.as_ptr()));

    let vectors = moe_rt::portable_route::test_vectors();
    // caso de não finito: NaN e +inf
    let non_finite = [
        (vec![1.0f32, f32::NAN, 2.0, 3.0], 2usize),
        (vec![1.0f32, f32::INFINITY, 2.0, 3.0], 2usize),
    ];

    let mut total = 0usize;
    for (logits, k) in vectors.iter() {
        let n = logits.len();
        let k = *k;
        let mut d_logits = 0;
        let mut d_probs = 0;
        let mut d_ids = 0;
        let mut d_weights = 0;
        let mut d_bad = 0;
        ck!(sys::cuMemAlloc_v2(&mut d_logits, (n * 4) as usize));
        ck!(sys::cuMemAlloc_v2(&mut d_probs, (n * 4) as usize));
        ck!(sys::cuMemAlloc_v2(&mut d_ids, (k * 4) as usize));
        ck!(sys::cuMemAlloc_v2(&mut d_weights, (k * 4) as usize));
        ck!(sys::cuMemAlloc_v2(&mut d_bad, 4));
        ck!(sys::cuMemcpyHtoD_v2(d_logits, logits.as_ptr() as *const c_void, (n * 4) as usize));
        // bad zero inicial
        let zero = [0u32; 1];
        ck!(sys::cuMemcpyHtoD_v2(d_bad, zero.as_ptr() as *const c_void, 4));

        let mut logits_ptr = d_logits as u64;
        let mut n_u32 = n as u32;
        let mut k_u32 = k as u32;
        let mut probs_ptr = d_probs as u64;
        let mut ids_ptr = d_ids as u64;
        let mut weights_ptr = d_weights as u64;
        let mut bad_ptr = d_bad as u64;
        let mut params = [
            &mut logits_ptr as *mut u64 as *mut c_void,
            &mut n_u32 as *mut u32 as *mut c_void,
            &mut k_u32 as *mut u32 as *mut c_void,
            &mut probs_ptr as *mut u64 as *mut c_void,
            &mut ids_ptr as *mut u64 as *mut c_void,
            &mut weights_ptr as *mut u64 as *mut c_void,
            &mut bad_ptr as *mut u64 as *mut c_void,
        ];
        ck!(sys::cuLaunchKernel(func, 1, 1, 1, 1, 1, 1, 0, std::ptr::null_mut(), params.as_mut_ptr(), std::ptr::null_mut()));
        ck!(sys::cuCtxSynchronize());

        let mut probs = vec![0f32; n];
        let mut ids = vec![0u32; k];
        let mut weights = vec![0f32; k];
        let mut bad = 0u32;
        ck!(sys::cuMemcpyDtoH_v2(probs.as_mut_ptr() as *mut c_void, d_probs, (n * 4) as usize));
        ck!(sys::cuMemcpyDtoH_v2(ids.as_mut_ptr() as *mut c_void, d_ids, (k * 4) as usize));
        ck!(sys::cuMemcpyDtoH_v2(weights.as_mut_ptr() as *mut c_void, d_weights, (k * 4) as usize));
        ck!(sys::cuMemcpyDtoH_v2(&mut bad as *mut u32 as *mut c_void, d_bad, 4));

        ck!(sys::cuMemFree_v2(d_logits));
        ck!(sys::cuMemFree_v2(d_probs));
        ck!(sys::cuMemFree_v2(d_ids));
        ck!(sys::cuMemFree_v2(d_weights));
        ck!(sys::cuMemFree_v2(d_bad));

        assert_eq!(bad, 0, "bad == 0 (vetor {total}, k={k})");
        let want = moe_rt::portable_route::route(logits, k);
        assert_eq!(probs.len(), want.probs.len());
        for i in 0..n {
            assert_eq!(probs[i].to_bits(), want.probs[i].to_bits(), "probs[{i}] (vetor {total}, k={k})");
        }
        assert_eq!(ids, want.ids, "ids (vetor {total}, k={k})");
        assert_eq!(weights.len(), want.weights.len());
        for j in 0..k {
            assert_eq!(weights[j].to_bits(), want.weights[j].to_bits(), "weights[{j}] (vetor {total}, k={k})");
        }
        total += 1;
    }

    for (logits, k) in non_finite.iter() {
        let n = logits.len();
        let k = *k;
        let mut d_logits = 0;
        let mut d_probs = 0;
        let mut d_ids = 0;
        let mut d_weights = 0;
        let mut d_bad = 0;
        ck!(sys::cuMemAlloc_v2(&mut d_logits, (n * 4) as usize));
        ck!(sys::cuMemAlloc_v2(&mut d_probs, (n * 4) as usize));
        ck!(sys::cuMemAlloc_v2(&mut d_ids, (k * 4) as usize));
        ck!(sys::cuMemAlloc_v2(&mut d_weights, (k * 4) as usize));
        ck!(sys::cuMemAlloc_v2(&mut d_bad, 4));
        ck!(sys::cuMemcpyHtoD_v2(d_logits, logits.as_ptr() as *const c_void, (n * 4) as usize));
        let zero = [0u32; 1];
        ck!(sys::cuMemcpyHtoD_v2(d_bad, zero.as_ptr() as *const c_void, 4));

        let mut logits_ptr = d_logits as u64;
        let mut n_u32 = n as u32;
        let mut k_u32 = k as u32;
        let mut probs_ptr = d_probs as u64;
        let mut ids_ptr = d_ids as u64;
        let mut weights_ptr = d_weights as u64;
        let mut bad_ptr = d_bad as u64;
        let mut params = [
            &mut logits_ptr as *mut u64 as *mut c_void,
            &mut n_u32 as *mut u32 as *mut c_void,
            &mut k_u32 as *mut u32 as *mut c_void,
            &mut probs_ptr as *mut u64 as *mut c_void,
            &mut ids_ptr as *mut u64 as *mut c_void,
            &mut weights_ptr as *mut u64 as *mut c_void,
            &mut bad_ptr as *mut u64 as *mut c_void,
        ];
        ck!(sys::cuLaunchKernel(func, 1, 1, 1, 1, 1, 1, 0, std::ptr::null_mut(), params.as_mut_ptr(), std::ptr::null_mut()));
        ck!(sys::cuCtxSynchronize());

        let mut bad = 0u32;
        ck!(sys::cuMemcpyDtoH_v2(&mut bad as *mut u32 as *mut c_void, d_bad, 4));
        ck!(sys::cuMemFree_v2(d_logits));
        ck!(sys::cuMemFree_v2(d_probs));
        ck!(sys::cuMemFree_v2(d_ids));
        ck!(sys::cuMemFree_v2(d_weights));
        ck!(sys::cuMemFree_v2(d_bad));

        assert_eq!(bad, 1, "bad == 1 para vetor não finito");
        total += 1;
    }

    println!("== gpu_route_topk: {total} vetores conferidos bit a bit");
}
