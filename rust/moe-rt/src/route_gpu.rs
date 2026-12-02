//! Carrega o PTX de `route_ptx` e lança o `route_topk` (1 bloco, 1 thread) na stream do motor, com tensores do cutile. Como o lançamento vai para
//! a MESMA stream dos kernels cutile, a ordem da stream garante que o roteador já escreveu os logits e que os experts só leem `weights` depois.
use crate::route_ptx::PTX;
use cuda_core::{sys, Stream};
use cutile::tensor::Tensor;
use std::ffi::{c_void, CString};
use std::sync::Arc;

macro_rules! ck {
    ($e:expr, $what:expr) => {{
        let r = unsafe { $e };
        if r != sys::cudaError_enum_CUDA_SUCCESS {
            return Err(format!("{}: {:?}", $what, r));
        }
    }};
}

/// Módulo carregado e a função `route_topk`. Carregue UMA vez por contexto (depois do `bind_to_thread` do device).
pub struct RouteKernel {
    module: sys::CUmodule,
    func: sys::CUfunction,
}

impl RouteKernel {
    pub fn load() -> Result<Self, String> {
        let src = CString::new(PTX).map_err(|e| e.to_string())?;
        let mut module = std::ptr::null_mut();
        ck!(sys::cuModuleLoadData(&mut module, src.as_ptr() as *const c_void), "cuModuleLoadData(route_ptx)");
        let name = CString::new("route_topk").unwrap();
        let mut func = std::ptr::null_mut();
        let r = unsafe { sys::cuModuleGetFunction(&mut func, module, name.as_ptr()) };
        if r != sys::cudaError_enum_CUDA_SUCCESS {
            unsafe { sys::cuModuleUnload(module) };
            return Err(format!("cuModuleGetFunction(route_topk): {r:?}"));
        }
        Ok(Self { module, func })
    }

    /// Enfileira o `route_topk` em `s`, sem esperar.
    ///
    /// # Safety
    /// Todos os tensores vivem e não são escritos por outra stream até a espera de `s`. Tamanhos conferidos aqui.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(&self, s: &Arc<Stream>, logits: &Tensor<f32>, k: usize, probs: &mut Tensor<f32>, ids: &mut Tensor<u32>, weights: &mut Tensor<f32>, bad: &mut Tensor<u32>) -> Result<(), String> {
        let n = len(logits);
        if n == 0 || k == 0 || k > n || len(probs) != n || len(ids) != k || len(weights) != k || len(bad) != 1 {
            return Err(format!("route_topk: n {n}, k {k}, probs {}, ids {}, weights {}, bad {}", len(probs), len(ids), len(weights), len(bad)));
        }
        let mut p_logits = logits.device_pointer().cu_deviceptr() as u64;
        let mut p_n = n as u32;
        let mut p_k = k as u32;
        let mut p_probs = probs.device_pointer().cu_deviceptr() as u64;
        let mut p_ids = ids.device_pointer().cu_deviceptr() as u64;
        let mut p_weights = weights.device_pointer().cu_deviceptr() as u64;
        let mut p_bad = bad.device_pointer().cu_deviceptr() as u64;
        let mut params = [
            &mut p_logits as *mut _ as *mut c_void,
            &mut p_n as *mut _ as *mut c_void,
            &mut p_k as *mut _ as *mut c_void,
            &mut p_probs as *mut _ as *mut c_void,
            &mut p_ids as *mut _ as *mut c_void,
            &mut p_weights as *mut _ as *mut c_void,
            &mut p_bad as *mut _ as *mut c_void,
        ];
        ck!(sys::cuLaunchKernel(self.func, 1, 1, 1, 1, 1, 1, 0, s.cu_stream(), params.as_mut_ptr(), std::ptr::null_mut()), "cuLaunchKernel(route_topk)");
        Ok(())
    }
}

impl Drop for RouteKernel {
    fn drop(&mut self) {
        unsafe { sys::cuModuleUnload(self.module) };
    }
}

// SAFETY: CUmodule e CUfunction são handles do contexto, válidos em qualquer thread com o contexto corrente; o motor os usa de uma thread por vez.
unsafe impl Send for RouteKernel {}

fn len<T: cutile::DType>(t: &Tensor<T>) -> usize {
    t.shape().iter().map(|&v| v as usize).product()
}
