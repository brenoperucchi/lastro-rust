//! G17 chained attention behind the NEW key `LASTRO_ATTN_CHAIN` = `off` (DEFAULT) or `on`; any other text is an error.
//!
//! With `on` and `LASTRO_ENCADEIA=on` (`Lanc::Async`) the attention layer runs like the GDN one: the norm, the three projections q/k/v, the attention core, the
//! copy of `att_porta` and the projection `o` are all queued on the stream and the mixer ends in ONE descent (`baixa_varias` of `sa` plus the four finiteness
//! counters). Before, q, k, v and `att_porta` went down to the host (finiteness checked there) and up again, with every launch waiting the stream (24 waits per
//! attention layer; with `on`, 4, the same as a GDN layer). The kernels, their arguments and their order are the same, so the output has to be bit for bit
//! the one of `off`; the only new kernel ([`attn_chain_kernels::attn_nonfinite_count`]) only READS the vectors and writes a counter of its own.
//!
//! # Where the finiteness checks went
//! The four host checks (`q/k/v` three times and `att_porta`) became four counters in device memory: after each projection (and after the copy of
//! `att_porta`) a one-block kernel counts the non-finite values of the vector (`!(x < +inf && -inf < x)`, so NaN and both infinities count) and stores the
//! count in its own one-float tensor. The counters are read in the SAME descent that brings `sa` (no extra wait) and checked in the host order of `off`
//! (q, k, v, then `att_porta`) by [`check_counts`], with the label of `off` (`q/k/v`, `att_porta`). A non-finite value is still an error of the step; the
//! difference is WHEN: the attention core already ran with it, so the K/V row it wrote is zeroed again (`AtnGpu::discard_last_position`) before the error goes
//! up (the cache keeps only finite values: the mask of `atn_split` multiplies old rows by zero, and Inf times zero is NaN).
//!
//! Evidence of the path: [`calls`] counts the attention layers that took the chained mixer (zero with `off`; one per attention layer of every chained step
//! with `on`). Criterion: `qual-runs/G17-ATTN-CHAIN-20261129/CRITERIO.md`.
#![allow(unsafe_code)]
use crate::encadeia::{Lanc, Lanca};
use crate::perfil_g6::Op as OpPerfil;
use cuda_core::Stream;
use cutile::prelude::*;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;

#[cutile::module]
pub mod attn_chain_kernels {
    use cutile::core::*;

    /// Counts the non-finite values of `x` (`NK` tiles of `BK` floats, one block) and stores the count, as a float, in `out[0]`. A value is finite when
    /// `x < +inf` AND `-inf < x` (both comparisons are false for NaN). Reads `x` only.
    #[cutile::entry(unchecked_accesses = true)]
    unsafe fn attn_nonfinite_count<const BK: i32, const NK: i32>(out: &mut Tensor<f32, { [1] }>, x: &Tensor<f32, { [-1] }>) {
        let px = x.partition(const_shape![BK]);
        let pinf: Tile<f32, { [1, BK] }> = constant(f32::INFINITY, const_shape![1, BK]);
        let ninf: Tile<f32, { [1, BK] }> = constant(f32::NEG_INFINITY, const_shape![1, BK]);
        let zero: Tile<f32, { [1, BK] }> = constant(0.0f32, const_shape![1, BK]);
        let one: Tile<f32, { [1, BK] }> = constant(1.0f32, const_shape![1, BK]);
        let mut acc: Tile<f32, { [1, BK] }> = constant(0.0f32, const_shape![1, BK]);
        for j in 0i32..NK {
            let t: Tile<f32, { [BK] }> = px.load([j]);
            let t: Tile<f32, { [1, BK] }> = t.reshape(const_shape![1, BK]);
            let below: Tile<bool, { [1, BK] }> = lt_tile(t, pinf);
            let above: Tile<bool, { [1, BK] }> = lt_tile(ninf, t);
            let bad_high: Tile<f32, { [1, BK] }> = select(below, zero, one);
            let bad: Tile<f32, { [1, BK] }> = select(above, bad_high, one);
            acc = acc + bad;
        }
        let r: Tile<f32, { [1] }> = reduce_sum(acc, 1i32);
        out.store(r);
    }
}

/// The chained-attention key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttnChainKey {
    /// The attention as before (DEFAULT): norm and projections wait, q/k/v and `att_porta` go through the host.
    Off,
    /// The whole attention mixer queued, one descent per layer (needs `LASTRO_ENCADEIA=on`).
    On,
}

impl AttnChainKey {
    pub fn name(self) -> &'static str {
        match self {
            AttnChainKey::Off => "off",
            AttnChainKey::On => "on",
        }
    }
}

/// Reads the key text: `off` or `on`, exactly, lower case. Any other text is an error.
pub fn parse_key(text: &str) -> Result<AttnChainKey, String> {
    match text {
        "off" => Ok(AttnChainKey::Off),
        "on" => Ok(AttnChainKey::On),
        other => Err(format!("LASTRO_ATTN_CHAIN invalid '{other}' (use off or on)")),
    }
}

/// The key of an optional text: absent = `off` (the default); present = [`parse_key`].
pub fn key_from_text(text: Option<&str>) -> Result<AttnChainKey, String> {
    match text {
        None => Ok(AttnChainKey::Off),
        Some(t) => parse_key(t),
    }
}

// ONE atomic state: 0 = not set yet (the first call reads the environment), 1 = off, 2 = on.
static STATE: AtomicU8 = AtomicU8::new(0);
static CALLS: AtomicU64 = AtomicU64::new(0);

fn encode(k: AttnChainKey) -> u8 {
    match k {
        AttnChainKey::Off => 1,
        AttnChainKey::On => 2,
    }
}

fn decode(v: u8) -> Option<AttnChainKey> {
    match v {
        1 => Some(AttnChainKey::Off),
        2 => Some(AttnChainKey::On),
        _ => None,
    }
}

/// Sets the key (the harness sets it per request; the environment is then ignored).
pub fn set_key(k: AttnChainKey) {
    STATE.store(encode(k), Ordering::SeqCst);
}

fn initial_from_env() -> Result<AttnChainKey, String> {
    match std::env::var("LASTRO_ATTN_CHAIN") {
        Ok(t) => key_from_text(Some(&t)),
        Err(std::env::VarError::NotPresent) => key_from_text(None),
        Err(e) => Err(format!("LASTRO_ATTN_CHAIN unreadable: {e}")),
    }
}

/// The key in force: the one set by [`set_key`] or, on the first call without one, `LASTRO_ATTN_CHAIN` (absent = `off`). Invalid = error (never published).
pub fn key() -> Result<AttnChainKey, String> {
    if let Some(k) = decode(STATE.load(Ordering::SeqCst)) {
        return Ok(k);
    }
    let k = initial_from_env()?;
    // a concurrent `set_key` wins over the environment
    match STATE.compare_exchange(0, encode(k), Ordering::SeqCst, Ordering::SeqCst) {
        Ok(_) => Ok(k),
        Err(now) => decode(now).ok_or_else(|| "LASTRO_ATTN_CHAIN: invalid internal state".to_string()),
    }
}

/// The decision of ONE layer step, from the key already read: a GDN layer never takes the chained attention; `on` in an attention layer needs the chained
/// launch (`LASTRO_ENCADEIA=on`), otherwise it is an explicit error (never a silent fall back to `off`).
pub fn decide(key: AttnChainKey, attention: bool, lanc: Lanc) -> Result<bool, String> {
    match (key, attention) {
        (_, false) | (AttnChainKey::Off, true) => Ok(false),
        (AttnChainKey::On, true) => {
            if lanc != Lanc::Async {
                return Err("LASTRO_ATTN_CHAIN=on needs LASTRO_ENCADEIA=on (the chained attention queues every launch and waits once)".into());
            }
            Ok(true)
        }
    }
}

/// [`decide`] with the key read here: called ONCE per layer step (in `CamadaGpu::passo_interno`), and only for an attention layer.
pub fn decide_step(attention: bool, lanc: Lanc) -> Result<bool, String> {
    if !attention {
        return Ok(false);
    }
    decide(key()?, attention, lanc)
}

/// Counts one attention layer that took the chained mixer (after its descent and its finiteness checks passed).
pub fn count_call() {
    CALLS.fetch_add(1, Ordering::SeqCst);
}

/// The attention layers that took the chained mixer since the last [`reset_calls`].
pub fn calls() -> u64 {
    CALLS.load(Ordering::SeqCst)
}

/// Zeroes the counter (the harness, before each request).
pub fn reset_calls() {
    CALLS.store(0, Ordering::SeqCst);
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Finiteness counters

/// The four counters, in the order of the host checks of `off`, with their labels.
pub const COUNTER_LABELS: [&str; 4] = ["q/k/v", "q/k/v", "q/k/v", "att_porta"];

/// The first counter (in the order q, k, v, `att_porta`) that saw a non-finite value, as the error of the step; `Ok` when all four are zero. A counter that
/// is not a finite non-negative whole number (it is written by the kernel, so this is a broken device) is also an error.
pub fn check_counts(counts: &[f32]) -> Result<(), String> {
    if counts.len() != COUNTER_LABELS.len() {
        return Err(format!("attn_chain: {} finiteness counters, expected {}", counts.len(), COUNTER_LABELS.len()));
    }
    for (i, (&c, label)) in counts.iter().zip(COUNTER_LABELS).enumerate() {
        if c == 0.0 {
            continue;
        }
        if !(c.is_finite() && c >= 1.0 && c.fract() == 0.0) {
            return Err(format!("{label}: invalid finiteness counter {c} (slot {i})"));
        }
        return Err(format!("{label}: {c} non-finite values (counted on the device, slot {i})"));
    }
    Ok(())
}

/// The CPU mirror of the kernel: how many values are not finite, as the kernel counts them (`!(x < +inf && -inf < x)`).
pub fn nonfinite_count_ref(x: &[f32]) -> f32 {
    x.iter().filter(|&&v| !(v < f32::INFINITY && f32::NEG_INFINITY < v)).count() as f32
}

/// Tile of the counting kernel for a vector of `n` floats: `(BK, NK)` with `BK` the largest power of two up to 1024 that divides `n`, `NK = n / BK`, and a
/// float count that is exact (`n <= 2^24`). `None` for `n == 0`, for `n` above `2^24`, or for an odd `n` that would need tiles of one float.
pub fn count_block(n: usize) -> Option<(usize, usize)> {
    if n == 0 || n > (1 << 24) {
        return None;
    }
    let bk = (1usize << n.trailing_zeros().min(10)).min(1024);
    if bk < 2 {
        return None;
    }
    Some((bk, n / bk))
}

/// Queues (or, in `Sync`, runs) the counting kernel: `out[0]` = number of non-finite values of the 1-D tensor `x`.
///
/// # Safety
/// The contract of `encadeia::lanca`: in `Async`, `out` and `x` live and nothing else writes them until a wait of the SAME stream `s`.
pub unsafe fn count_nonfinite(s: &Arc<Stream>, lanc: Lanc, out: &mut Tensor<f32>, x: &Tensor<f32>) -> Result<(), String> {
    let dims = |t: &Tensor<f32>| t.shape().iter().map(|&v| v as usize).collect::<Vec<_>>();
    if dims(out) != [1] {
        return Err(format!("attn_chain: counter with shape {:?}, expected [1]", dims(out)));
    }
    let shape = dims(x);
    if shape.len() != 1 {
        return Err(format!("attn_chain: counted vector with shape {shape:?}, expected one dimension"));
    }
    let (bk, nk) = count_block(shape[0]).ok_or_else(|| format!("attn_chain: no tile for a vector of {} floats", shape[0]))?;
    // SAFETY: `unchecked_accesses`: `x` has exactly `bk * nk` floats (checked above) and the kernel loads tiles 0..nk of `bk`; `out` has one float; the
    // launch contract is the caller's (above).
    unsafe {
        attn_chain_kernels::attn_nonfinite_count(out.partition([1]), x)
            .generics(vec![bk.to_string(), nk.to_string()])
            .lanca(s, lanc, OpPerfil::Kernel)
            .map_err(|e| format!("attn_chain: {e:?}"))?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Test hook: a non-finite value planted on the device (the GPU test of the error path)

static INJECT: AtomicU8 = AtomicU8::new(0);
static NAN_HOST: [f32; 1] = [f32::NAN];
static INJECTED: AtomicU64 = AtomicU64::new(0);

/// TEST HOOK: the NEXT chained attention layer writes a NaN in element 0 of the vector of counter `slot` (0 q, 1 k, 2 v, 3 `att_porta`) right after it is
/// produced and before it is counted, so the real kernel, the descent and the discard of the cache row run. `None` cancels. Used only by `encadeia_gpu.rs`.
pub fn inject_nonfinite_once(slot: Option<usize>) {
    INJECT.store(slot.filter(|&i| i < COUNTER_LABELS.len()).map_or(0, |i| i as u8 + 1), Ordering::SeqCst);
}

/// How many injections were consumed (evidence for the GPU test).
pub fn injections() -> u64 {
    INJECTED.load(Ordering::SeqCst)
}

/// Takes the pending injection (at most one layer consumes it).
pub(crate) fn take_injection() -> Option<usize> {
    match INJECT.swap(0, Ordering::SeqCst) {
        0 => None,
        v => {
            INJECTED.fetch_add(1, Ordering::SeqCst);
            Some(v as usize - 1)
        }
    }
}

/// Queues the copy of one NaN into element 0 of `t` (the test hook).
///
/// # Safety
/// `t` lives until a wait of the stream `s`; the source is a `static`.
pub(crate) unsafe fn poison_first(s: &Arc<Stream>, t: &mut Tensor<f32>) -> Result<(), String> {
    if crate::rascunho_fixo::n_elementos(t) == 0 {
        return Err("attn_chain: empty tensor".into());
    }
    // SAFETY: `t` has at least one float; `NAN_HOST` is static (lives forever); contract above.
    unsafe { cuda_core::memcpy_htod_async::<f32>(t.device_pointer().cu_deviceptr(), NAN_HOST.as_ptr(), 1, s) }.map_err(|e| format!("attn_chain: {e:?}"))
}

/// Waits of the host per attention layer with `LASTRO_ENCADEIA=on`: `off` (the attention as in `encadeia::ESPERAS_ON_ATN`) and `on` (the descent of the mixer,
/// the descent of `xn2`, the router logits and the S3 `baixa_varias`: the same 4 of a GDN layer).
pub const WAITS_OFF_ATTN: u64 = crate::encadeia::ESPERAS_ON_ATN;
pub const WAITS_ON_ATTN: u64 = crate::encadeia::ESPERAS_ON_GDN;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_key_accepts_only_off_and_on_and_the_default_is_off() {
        assert_eq!(parse_key("off"), Ok(AttnChainKey::Off));
        assert_eq!(parse_key("on"), Ok(AttnChainKey::On));
        for bad in ["", "ON", "Off", "1", "true", " on", "on ", "chain", "ref"] {
            let e = parse_key(bad).unwrap_err();
            assert!(e.contains("LASTRO_ATTN_CHAIN invalid"), "{bad:?}: {e}");
        }
        assert_eq!(key_from_text(None), Ok(AttnChainKey::Off));
        assert_eq!(key_from_text(Some("on")), Ok(AttnChainKey::On));
        assert!(key_from_text(Some("maybe")).is_err());
        for k in [AttnChainKey::Off, AttnChainKey::On] {
            assert_eq!(parse_key(k.name()), Ok(k));
            assert_eq!(decode(encode(k)), Some(k));
        }
        assert_eq!(decode(0), None);
        assert_eq!(decode(3), None);
    }

    #[test]
    fn decide_takes_the_chain_only_in_an_attention_layer_with_on_and_on_without_the_chained_launch_is_an_error() {
        assert_eq!(decide(AttnChainKey::Off, true, Lanc::Async), Ok(false));
        assert_eq!(decide(AttnChainKey::Off, true, Lanc::Sync), Ok(false));
        assert_eq!(decide(AttnChainKey::On, false, Lanc::Async), Ok(false));
        assert_eq!(decide(AttnChainKey::On, false, Lanc::Sync), Ok(false));
        assert_eq!(decide(AttnChainKey::On, true, Lanc::Async), Ok(true));
        let e = decide(AttnChainKey::On, true, Lanc::Sync).unwrap_err();
        assert!(e.contains("LASTRO_ENCADEIA=on"), "{e}");
        // a GDN layer never reads the key (an invalid environment cannot break a GDN step)
        assert_eq!(decide_step(false, Lanc::Sync), Ok(false));
    }

    #[test]
    fn the_counter_counts_and_resets_and_set_key_is_followed() {
        reset_calls();
        assert_eq!(calls(), 0);
        count_call();
        count_call();
        assert_eq!(calls(), 2);
        reset_calls();
        assert_eq!(calls(), 0);
        set_key(AttnChainKey::On);
        assert_eq!(key(), Ok(AttnChainKey::On));
        set_key(AttnChainKey::Off);
        assert_eq!(key(), Ok(AttnChainKey::Off));
    }

    #[test]
    fn check_counts_reports_the_first_slot_in_the_host_order_with_the_label_of_off() {
        assert_eq!(check_counts(&[0.0; 4]), Ok(()));
        let e = check_counts(&[0.0, 3.0, 0.0, 7.0]).unwrap_err();
        assert!(e.starts_with("q/k/v:") && e.contains("slot 1") && e.contains("3 non-finite"), "{e}");
        let e = check_counts(&[2.0, 0.0, 0.0, 0.0]).unwrap_err();
        assert!(e.starts_with("q/k/v:") && e.contains("slot 0"), "{e}");
        let e = check_counts(&[0.0, 0.0, 1.0, 0.0]).unwrap_err();
        assert!(e.starts_with("q/k/v:") && e.contains("slot 2"), "{e}");
        let e = check_counts(&[0.0, 0.0, 0.0, 1.0]).unwrap_err();
        assert!(e.starts_with("att_porta:") && e.contains("slot 3"), "{e}");
        for broken in [f32::NAN, f32::INFINITY, -1.0, 0.5, 2.5] {
            let e = check_counts(&[0.0, 0.0, 0.0, broken]).unwrap_err();
            assert!(e.contains("invalid finiteness counter"), "{broken}: {e}");
        }
        assert!(check_counts(&[0.0; 3]).is_err());
        assert!(check_counts(&[0.0; 5]).is_err());
        // -0.0 is a zero count
        assert_eq!(check_counts(&[-0.0, 0.0, 0.0, 0.0]), Ok(()));
    }

    #[test]
    fn the_cpu_mirror_counts_nan_and_both_infinities_and_nothing_else() {
        assert_eq!(nonfinite_count_ref(&[]), 0.0);
        assert_eq!(nonfinite_count_ref(&[0.0, -0.0, 1.0, f32::MAX, f32::MIN, f32::MIN_POSITIVE, 1e-45]), 0.0);
        assert_eq!(nonfinite_count_ref(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0]), 3.0);
        assert_eq!(nonfinite_count_ref(&[f32::from_bits(0x7fc0_0001), f32::from_bits(0xffc0_0000)]), 2.0);
        // the mirror agrees with `is_finite` on every class
        for v in [0.0f32, 1.0, -1.0, f32::MAX, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::EPSILON] {
            assert_eq!(nonfinite_count_ref(&[v]) == 0.0, v.is_finite(), "{v}");
        }
    }

    #[test]
    fn count_block_covers_the_groot_vectors_exactly_and_refuses_what_it_cannot_count() {
        // Groot: q with the gate 8192, k and v 512, att_porta 4096
        assert_eq!(count_block(8192), Some((1024, 8)));
        assert_eq!(count_block(512), Some((512, 1)));
        assert_eq!(count_block(4096), Some((1024, 4)));
        assert_eq!(count_block(96), Some((32, 3)));
        assert_eq!(count_block(6), Some((2, 3)));
        for n in [0usize, 1, 3, 1023, (1 << 24) + 2] {
            assert_eq!(count_block(n), None, "{n}");
        }
        assert_eq!(count_block(1 << 24), Some((1024, 1 << 14)));
        for n in [2usize, 64, 1000, 1024, 3072, 8192, 1 << 20] {
            let (bk, nk) = count_block(n).unwrap();
            assert_eq!(bk * nk, n, "{n}");
            assert!(bk.is_power_of_two() && bk <= 1024, "{n}");
        }
    }

    #[test]
    fn the_injection_is_taken_once_and_out_of_range_slots_are_ignored() {
        let n0 = injections();
        inject_nonfinite_once(Some(2));
        assert_eq!(take_injection(), Some(2));
        assert_eq!(take_injection(), None);
        inject_nonfinite_once(Some(4));
        assert_eq!(take_injection(), None);
        inject_nonfinite_once(Some(0));
        inject_nonfinite_once(None);
        assert_eq!(take_injection(), None);
        inject_nonfinite_once(Some(3));
        assert_eq!(take_injection(), Some(3));
        assert!(injections() >= n0 + 2);
    }

    #[test]
    fn with_on_the_attention_layer_waits_as_much_as_a_gdn_layer() {
        assert_eq!((WAITS_OFF_ATTN, WAITS_ON_ATTN), (24, 4));
    }

    /// Production text of a source without line comments.
    fn code_of(src: &str) -> String {
        src.split("#[cfg(test)]\nmod tests").next().unwrap_or("").lines().filter(|l| !l.trim_start().starts_with("//")).collect::<Vec<_>>().join("\n")
    }

    fn pos(t: &str, x: &str) -> usize {
        t.find(x).unwrap_or_else(|| panic!("not found: {x:?}"))
    }

    /// The chained mixer, as text: every launch is `Async`, the pending marker comes before the first launch and after the host buffers of the queued
    /// uploads, ONE descent brings `sa` and the four counters, the counters are checked after it (with the cache row discarded on error) and the path is
    /// counted only after the checks pass; the `off` arm of `mixer_passo` is untouched (4 `Sync` projections, host checks, `atn.passo_l`).
    #[test]
    fn the_chained_mixer_queues_everything_waits_once_and_checks_the_counters_after_the_descent() {
        let c = code_of(include_str!("camada_gpu.rs"));
        let f = &c[pos(&c, "fn attn_chained(")..];
        let f = &f[..pos(f, "\n}\n")];
        assert_eq!(f.matches("Lanc::Sync").count(), 0, "no waiting launch");
        assert_eq!(f.matches("gemv_q8_sel_l(s, Lanc::Async,").count(), 4, "q, k, v and o");
        assert_eq!(f.matches("crate::attn_chain::count_nonfinite(s, Lanc::Async,").count(), 4, "four counters");
        assert_eq!(f.matches("baixa_varias(").count(), 1, "one descent");
        assert_eq!(f.matches("baixa(").count(), 0, "no other descent");
        assert_eq!(f.matches("sobe_em").count(), 0, "no waiting upload");
        assert_eq!(f.matches("synchronize").count(), 0);
        let order = [
            "let table = atn.rope_table_next();",
            "let lens = [",
            "Pendencia::nova(crate::encadeia::EsperaStream(s));",
            "pend.lancou();",
            "addr(wq), 2 * qd",
            "addr(wk), kvd",
            "addr(wv), kvd",
            "count_nonfinite(s, Lanc::Async, f_q, t_q)",
            "count_nonfinite(s, Lanc::Async, f_k, t_k)",
            "count_nonfinite(s, Lanc::Async, f_v, t_v)",
            "atn.step_chained(s, ra, t_q, t_k, t_v, &table, &lens)",
            "ra.copy_att_porta(s, t_ap)",
            "count_nonfinite(s, Lanc::Async, f_ap, t_ap)",
            "addr(wo), e, qd, t_ap, &mut scr.sa",
            "baixa_varias(s, &[(&scr.sa, e), (&*f_q, 1), (&*f_k, 1), (&*f_v, 1), (&*f_ap, 1)])",
            "pend.esperou();",
            "Ok((sa, [cq[0], ck[0], cv[0], cap[0]]))",
            "let (sa, counts) = match rest {",
            "atn.discard_last_position(s)",
            "crate::attn_chain::check_counts(&counts)",
            "crate::attn_chain::count_call();",
            "Ok(sa)",
        ];
        for w in order.windows(2) {
            assert!(pos(f, w[0]) < pos(f, w[1]), "{:?} must come before {:?}", w[0], w[1]);
        }
        // every error after the core was queued goes through the discard: the one of the rest (CUDA, descent, shape) and the one of the counters
        assert!(pos(f, "atn.step_chained(") < pos(f, "let rest = (|| ->"), "the rest starts after the core is queued");
        assert_eq!(f.matches("atn.discard_last_position(s)").count(), 2, "discard on the rest's error and on the counters' error");
        let after_core = &f[pos(f, "let rest = (|| ->")..pos(f, "let (sa, counts) = match rest {")];
        assert_eq!(after_core.matches("return ").count(), 1, "the only early return inside the rest is the shape one, caught by the match");
        // the off arm keeps the code of before
        let m = &c[pos(&c, "fn mixer_passo(")..];
        let m = &m[..pos(m, "\n    }\n")];
        assert!(pos(m, "if chain {") < pos(m, "return attn_chained(s, scr, atn, [&*q, &*k, &*v, &*o], a, e);"));
        assert!(pos(m, "return attn_chained(") < pos(m, "gemv_q8_sel_l(s, Lanc::Sync, addr(q)"), "the chained branch returns before the off code");
        assert_eq!(m.matches("confere_finito(\"q/k/v\"").count(), 3);
        assert_eq!(m.matches("confere_finito(\"att_porta\"").count(), 1);
        assert_eq!(c.matches("return attn_chained(").count(), 1);
        // the discard zeroes K and V of the row, goes back one position and marks the layer unusable before anything else
        let a = code_of(include_str!("atn_gpu.rs"));
        let d = &a[pos(&a, "pub(crate) fn discard_last_position(")..];
        let d = &d[..pos(d, "\n    }\n")];
        assert!(pos(d, "self.inutil = true;") < pos(d, "memcpy_htod_async"));
        assert_eq!(d.matches("memcpy_htod_async").count(), 2, "K and V");
        assert!(pos(d, "s.synchronize()") < pos(d, "self.pos = p;"), "the position goes back only after the zeros landed");
        // the chained step checks shapes, table, lens and the fixed scratch before queueing anything
        let st = &a[pos(&a, "pub(crate) unsafe fn step_chained(")..];
        let st = &st[..pos(st, "\n    }\n")];
        for x in ["if self.inutil {", "confere_posicao(self.pos, d.max_len)?;", "if dim(t) != [esp] {", "if table.len() != 2 * d.meio() {", "if lens != [(self.pos + 1) as i32] {", "if !fixo_ativo()? {"] {
            assert!(pos(st, x) < pos(st, "self.enqueue_chained("), "{x} before queueing");
        }
        // a queueing error zeroes the row the kernels may have written (the position goes forward, then the discard brings it back)
        assert!(pos(st, "self.enqueue_chained(") < pos(st, "self.pos += 1;"));
        assert!(pos(st, "self.pos += 1;") < pos(st, "self.discard_last_position(s)"));
        // a row that could not be zeroed keeps the layer unusable across `reset`
        assert!(pos(d, "self.dirty_row = Some(p);") > pos(d, "Err(e) =>"));
        let r = &a[pos(&a, "pub fn reset(&mut self) {")..];
        let r = &r[..pos(r, "\n    }\n")];
        assert!(r.contains("self.inutil = self.dirty_row.is_some();"), "reset must not re-enable a layer with a dirty row");
        // and the layer reset reports it as an error instead of Ok (review 318)
        let cr = &c[pos(&c, "pub fn reset(&mut self, s: &Arc<Stream>) -> Result<(), ErroCamadaGpu> {")..];
        let cr = &cr[..pos(cr, "\n    }\n")];
        assert!(pos(cr, "atn.reset();") < pos(cr, "if atn.has_dirty_row() {"), "the layer reset checks the dirty row after the attention reset");
    }

    /// The environment is read in ONE place and the key nowhere else than through `key()` (and the layer step reads it once, through `decide_step`).
    #[test]
    fn the_environment_variable_is_read_once_here_and_the_layer_decides_once_per_step() {
        let me = include_str!("attn_chain.rs");
        let code: String = me.lines().take_while(|l| !l.contains("#[cfg(test)]")).collect::<Vec<_>>().join("\n");
        assert_eq!(code.matches("std::env::var(\"LASTRO_ATTN_CHAIN\")").count(), 1);
        for (file, src) in [("camada_gpu.rs", include_str!("camada_gpu.rs")), ("atn_gpu.rs", include_str!("atn_gpu.rs")), ("encadeia.rs", include_str!("encadeia.rs")), ("modelo_gpu.rs", include_str!("modelo_gpu.rs")), ("moe_gpu.rs", include_str!("moe_gpu.rs"))] {
            let prod = code_of(src);
            assert!(!prod.contains("var(\"LASTRO_ATTN_CHAIN\")"), "{file} must not read the key from the environment");
            assert!(!prod.contains("attn_chain::key()"), "{file} must not read the key directly");
        }
        let camada = code_of(include_str!("camada_gpu.rs"));
        assert_eq!(camada.matches("crate::attn_chain::decide_step(").count(), 1, "one decision per layer step");
        let i = camada.find("fn passo_interno").unwrap();
        let j = camada.find("crate::attn_chain::decide_step(").unwrap();
        let k = camada.find("crate::encadeia::lanc_do_passo(").unwrap();
        assert!(i < k && k < j && camada[i..j].matches("\n    fn ").count() == 0, "the decision is inside passo_interno, after the chained launch is known");
    }
}
