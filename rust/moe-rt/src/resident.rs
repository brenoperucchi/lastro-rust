//! R3 (residência total): a tabela de endereços de uma camada e o kernel PTX `gather_addrs`, que transforma os 8 ids do `route_topk` (no device) na tabela
//! de 24 endereços de `experts_grade::escreve_tabela` (gate x 8, up x 8, down x 8, na ordem do top-k), sem passar pelo host.
use crate::experts_grade::N_EXPERTS_GRADE;
use crate::q8_gpu::{LayoutExpert, Mat};
use cuda_core::{sys, Stream};
use cutile::tensor::Tensor;
use std::ffi::{c_void, CString};
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;

/// Tabela da camada `layer` para o `gather_addrs`: `3 * n_experts` entradas, índice `m * n_experts + e` (m = 0 gate, 1 up, 2 down), valor = endereço do
/// expert `e` mais o deslocamento da matriz `m` (o mesmo de `escreve_tabela`). `addresses` é a saída de `CacheExperts::address_table` (índice
/// `camada * n_experts + expert`). Recusa endereço zero, ímpar ou cujo fim do expert passa de `i64::MAX` (as mesmas regras de `escreve_tabela`).
pub fn layer_table(addresses: &[u64], layer: usize, n_experts: usize, layout: LayoutExpert) -> Result<Vec<i64>, String> {
    if n_experts == 0 || addresses.len() % n_experts != 0 || layer >= addresses.len() / n_experts {
        return Err(format!("layer_table: {} endereços, camada {layer}, {n_experts} experts", addresses.len()));
    }
    let bytes = layout.bytes_expert().map_err(|e| e.to_string())? as u64;
    let mut t = Vec::with_capacity(3 * n_experts);
    for m in [Mat::Gate, Mat::Up, Mat::Down] {
        let off = layout.matriz(0, m).map_err(|e| e.to_string())?.0 as u64;
        for e in 0..n_experts {
            let a = addresses[layer * n_experts + e];
            if a == 0 || a % 2 != 0 || a.checked_add(bytes).map_or(true, |f| f > i64::MAX as u64) {
                return Err(format!("layer_table: endereço {a:#x} do expert {e} inválido (zero, ímpar ou transborda)"));
            }
            t.push((a + off) as i64);
        }
    }
    Ok(t)
}

/// O que o `gather_addrs` faz, no host, operação por operação (para os testes): `out[m * 8 + j] = table[m * n_experts + ids[j]]`; id fora de
/// `0..n_experts` usa o id 0 (endereço válido, nunca 0) e marca `bad`.
pub fn portable_gather(table: &[i64], ids: &[u32], n_experts: usize) -> ([i64; 3 * N_EXPERTS_GRADE], bool) {
    let mut out = [0i64; 3 * N_EXPERTS_GRADE];
    let mut bad = false;
    for t in 0..3 * N_EXPERTS_GRADE {
        let (m, j) = (t / N_EXPERTS_GRADE, t % N_EXPERTS_GRADE);
        let mut id = ids[j] as usize;
        if id >= n_experts {
            bad = true;
            id = 0;
        }
        out[t] = table[m * n_experts + id];
    }
    (out, bad)
}

/// PTX do `gather_addrs`: 1 bloco de 24 threads, uma por entrada da tabela de saída. Parâmetros: table `i64[3 n]`, ids `u32[8]`, n, out `i64[24]`, bad
/// (`u32`, zerado pelo host antes; uma thread com id fora do intervalo escreve 1).
pub const GATHER_PTX: &str = r#"
.version 8.0
.target sm_89
.address_size 64

.visible .entry gather_addrs(
    .param .u64 p_table, .param .u64 p_ids, .param .u32 p_n,
    .param .u64 p_out, .param .u64 p_bad)
{
    .reg .pred %p<4>;
    .reg .b32 %r<12>;
    .reg .b64 %rd<16>;

    ld.param.u64 %rd1, [p_table];
    ld.param.u64 %rd2, [p_ids];
    ld.param.u32 %r1, [p_n];
    ld.param.u64 %rd3, [p_out];
    ld.param.u64 %rd4, [p_bad];
    mov.u32 %r2, %tid.x;
    setp.ge.u32 %p1, %r2, 24;
    @%p1 bra L_END;
    shr.u32 %r3, %r2, 3;
    and.b32 %r4, %r2, 7;
    mul.wide.u32 %rd5, %r4, 4;
    add.s64 %rd6, %rd2, %rd5;
    ld.global.u32 %r5, [%rd6];
    setp.ge.u32 %p2, %r5, %r1;
    mov.u32 %r7, 1;
    @%p2 st.global.u32 [%rd4], %r7;
    @%p2 mov.u32 %r5, 0;
    mad.lo.u32 %r6, %r3, %r1, %r5;
    mul.wide.u32 %rd7, %r6, 8;
    add.s64 %rd8, %rd1, %rd7;
    ld.global.u64 %rd9, [%rd8];
    mul.wide.u32 %rd10, %r2, 8;
    add.s64 %rd11, %rd3, %rd10;
    st.global.u64 [%rd11], %rd9;
L_END:
    ret;
}
"#;

macro_rules! ck {
    ($e:expr, $what:expr) => {{
        let r = unsafe { $e };
        if r != sys::cudaError_enum_CUDA_SUCCESS {
            return Err(format!("{}: {:?}", $what, r));
        }
    }};
}

/// Módulo carregado e a função `gather_addrs`. Carregue UMA vez por contexto (depois do `bind_to_thread` do device).
pub struct GatherKernel {
    module: sys::CUmodule,
    func: sys::CUfunction,
}

impl GatherKernel {
    pub fn load() -> Result<Self, String> {
        let src = CString::new(GATHER_PTX).map_err(|e| e.to_string())?;
        let mut module = std::ptr::null_mut();
        ck!(sys::cuModuleLoadData(&mut module, src.as_ptr() as *const c_void), "cuModuleLoadData(gather_addrs)");
        let name = CString::new("gather_addrs").unwrap();
        let mut func = std::ptr::null_mut();
        let r = unsafe { sys::cuModuleGetFunction(&mut func, module, name.as_ptr()) };
        if r != sys::cudaError_enum_CUDA_SUCCESS {
            unsafe { sys::cuModuleUnload(module) };
            return Err(format!("cuModuleGetFunction(gather_addrs): {r:?}"));
        }
        Ok(Self { module, func })
    }

    /// Enfileira em `s`, sem esperar: zera `bad` (`cuMemsetD32Async`) e lança o `gather_addrs`.
    ///
    /// # Safety
    /// Todos os tensores vivem e não são escritos por outra stream até a espera de `s`. `table` tem de vir de [`layer_table`] (endereços de experts
    /// residentes que não mudam enquanto os kernels que leem `out` rodam). Tamanhos conferidos aqui.
    pub unsafe fn launch(&self, s: &Arc<Stream>, table: &Tensor<i64>, ids: &Tensor<u32>, n_experts: usize, out: &mut Tensor<i64>, bad: &mut Tensor<u32>) -> Result<(), String> {
        if n_experts == 0 || n_experts > u32::MAX as usize || len(table) != 3 * n_experts || len(ids) != N_EXPERTS_GRADE || len(out) != 3 * N_EXPERTS_GRADE || len(bad) != 1 {
            return Err(format!("gather_addrs: n {n_experts}, table {}, ids {}, out {}, bad {}", len(table), len(ids), len(out), len(bad)));
        }
        let mut p_table = table.device_pointer().cu_deviceptr() as u64;
        let mut p_ids = ids.device_pointer().cu_deviceptr() as u64;
        let mut p_n = n_experts as u32;
        let mut p_out = out.device_pointer().cu_deviceptr() as u64;
        let mut p_bad = bad.device_pointer().cu_deviceptr() as u64;
        ck!(sys::cuMemsetD32Async(p_bad, 0, 1, s.cu_stream()), "cuMemsetD32Async(bad)");
        let mut params = [
            &mut p_table as *mut _ as *mut c_void,
            &mut p_ids as *mut _ as *mut c_void,
            &mut p_n as *mut _ as *mut c_void,
            &mut p_out as *mut _ as *mut c_void,
            &mut p_bad as *mut _ as *mut c_void,
        ];
        ck!(sys::cuLaunchKernel(self.func, 1, 1, 1, 24, 1, 1, 0, s.cu_stream(), params.as_mut_ptr(), std::ptr::null_mut()), "cuLaunchKernel(gather_addrs)");
        Ok(())
    }
}

impl Drop for GatherKernel {
    fn drop(&mut self) {
        unsafe { sys::cuModuleUnload(self.module) };
    }
}

// SAFETY: CUmodule e CUfunction são handles do contexto, válidos em qualquer thread com o contexto corrente; o motor os usa de uma thread por vez.
unsafe impl Send for GatherKernel {}

fn len<T: cutile::DType>(t: &Tensor<T>) -> usize {
    t.shape().iter().map(|&v| v as usize).product()
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Chave LASTRO_R3 (ausente = off; inválida = erro, nunca vira outra chave em silêncio)

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResidentKey {
    Off,
    On,
}

/// `off` ou `on` (exatamente, minúsculas). Qualquer outro texto é erro.
pub fn parse_key(text: &str) -> Result<ResidentKey, String> {
    match text {
        "off" => Ok(ResidentKey::Off),
        "on" => Ok(ResidentKey::On),
        other => Err(format!("LASTRO_R3 inválida '{other}' (use off ou on)")),
    }
}

/// A chave de um texto opcional: ausente = `off`; presente = [`parse_key`].
pub fn key_from_text(text: Option<&str>) -> Result<ResidentKey, String> {
    match text {
        None => Ok(ResidentKey::Off),
        Some(t) => parse_key(t),
    }
}

static STATE: AtomicU8 = AtomicU8::new(0);
static CALLS: AtomicU64 = AtomicU64::new(0);

fn encode(k: ResidentKey) -> u8 {
    match k {
        ResidentKey::Off => 1,
        ResidentKey::On => 2,
    }
}

fn decode(v: u8) -> Option<ResidentKey> {
    match v {
        1 => Some(ResidentKey::Off),
        2 => Some(ResidentKey::On),
        _ => None,
    }
}

/// Fixa a chave no processo (só o harness; o motor lê o ambiente).
pub fn set_key(k: ResidentKey) {
    STATE.store(encode(k), Ordering::SeqCst);
}

fn initial_from_env() -> Result<ResidentKey, String> {
    match std::env::var("LASTRO_R3") {
        Ok(t) => key_from_text(Some(&t)),
        Err(std::env::VarError::NotPresent) => key_from_text(None),
        Err(e) => Err(format!("LASTRO_R3 ilegível: {e}")),
    }
}

/// A chave vigente: a de [`set_key`] ou, na primeira chamada sem ela, `LASTRO_R3` (ausente = `off`). Inválida = erro (nunca publicada).
pub fn key() -> Result<ResidentKey, String> {
    if let Some(k) = decode(STATE.load(Ordering::SeqCst)) {
        return Ok(k);
    }
    let k = initial_from_env()?;
    match STATE.compare_exchange(0, encode(k), Ordering::SeqCst, Ordering::SeqCst) {
        Ok(_) => Ok(k),
        Err(now) => decode(now).ok_or_else(|| "LASTRO_R3: estado interno inválido".to_string()),
    }
}

/// Conta um MoE de camada que passou pelo caminho R3 (para o harness conferir o caminho).
pub fn count_call() {
    CALLS.fetch_add(1, Ordering::SeqCst);
}

/// MoEs de camada que passaram pelo caminho R3 desde o início do processo.
pub fn calls() -> u64 {
    CALLS.load(Ordering::SeqCst)
}
