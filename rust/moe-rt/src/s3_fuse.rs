//! G16 S3 fusion prototype (F2) behind the NEW key `LASTRO_S3_FUSE` = `off` (DEFAULT) or `on`; any other text is an error.
//!
//! With `on` and `LASTRO_ENCADEIA=on` (the chained S3 segment, `Lanc::Async` only) the three tail launches of a layer, `moe_acc_grade` (the weighted sum of the
//! 8 routed experts), `moe_porta` (the shared-expert gate) and `moe_soma` (`out = acc + shg`), become ONE launch (`moe_tail_fused`): 11 launches per layer
//! become 9. The three results (`acc_a`, `shg`, `out`) are still written (the descent reads all three), the 8 weights stay scalars and every expression is the
//! one of the separate kernels, in the same order. With `off` nothing changes. The fused path refuses to run with the per-kernel events on (the experiment
//! measures only ms per step, with no instrumentation).
//!
//! Evidence of the path: [`calls`] counts the layers that took the fused tail (the harness checks it per request: zero in `ref` and in `A`, one per layer
//! of every chained decode step in `B`). Criterion: `qual-runs/G16-S3-FUSAO-20261128/CRITERIO.md`.
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};

/// The fusion key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum S3FuseKey {
    /// No fusion (DEFAULT): the three tail kernels as before.
    Off,
    /// The fused tail in the chained S3 segment.
    On,
}

impl S3FuseKey {
    pub fn name(self) -> &'static str {
        match self {
            S3FuseKey::Off => "off",
            S3FuseKey::On => "on",
        }
    }
}

/// Reads the key text: `off` or `on`, exactly, lower case. Any other text is an error.
pub fn parse_key(text: &str) -> Result<S3FuseKey, String> {
    match text {
        "off" => Ok(S3FuseKey::Off),
        "on" => Ok(S3FuseKey::On),
        other => Err(format!("LASTRO_S3_FUSE invalid '{other}' (use off or on)")),
    }
}

/// The key of an optional text: absent = `off` (the default); present = [`parse_key`].
pub fn key_from_text(text: Option<&str>) -> Result<S3FuseKey, String> {
    match text {
        None => Ok(S3FuseKey::Off),
        Some(t) => parse_key(t),
    }
}

// ONE atomic state: 0 = not set yet (the first call reads the environment), 1 = off, 2 = on.
static STATE: AtomicU8 = AtomicU8::new(0);
static CALLS: AtomicU64 = AtomicU64::new(0);

fn encode(k: S3FuseKey) -> u8 {
    match k {
        S3FuseKey::Off => 1,
        S3FuseKey::On => 2,
    }
}

fn decode(v: u8) -> Option<S3FuseKey> {
    match v {
        1 => Some(S3FuseKey::Off),
        2 => Some(S3FuseKey::On),
        _ => None,
    }
}

/// Sets the key (the harness sets it per request; the environment is then ignored).
pub fn set_key(k: S3FuseKey) {
    STATE.store(encode(k), Ordering::SeqCst);
}

fn initial_from_env() -> Result<S3FuseKey, String> {
    match std::env::var("LASTRO_S3_FUSE") {
        Ok(t) => key_from_text(Some(&t)),
        Err(std::env::VarError::NotPresent) => key_from_text(None),
        Err(e) => Err(format!("LASTRO_S3_FUSE unreadable: {e}")),
    }
}

/// The key in force: the one set by [`set_key`] or, on the first call without one, `LASTRO_S3_FUSE` (absent = `off`). Invalid = error (never published).
pub fn key() -> Result<S3FuseKey, String> {
    if let Some(k) = decode(STATE.load(Ordering::SeqCst)) {
        return Ok(k);
    }
    let k = initial_from_env()?;
    // a concurrent `set_key` wins over the environment
    match STATE.compare_exchange(0, encode(k), Ordering::SeqCst, Ordering::SeqCst) {
        Ok(_) => Ok(k),
        Err(now) => decode(now).ok_or_else(|| "LASTRO_S3_FUSE: invalid internal state".to_string()),
    }
}

/// Is the fused tail in force? (`on`).
pub fn fused() -> Result<bool, String> {
    Ok(key()? == S3FuseKey::On)
}

/// The decision of ONE chained segment: the key is read here, once, at the start of the segment, and the three phases (experts, shared, tail) use this value, so a `set_key`
/// in the middle of a layer cannot mix the separate and the fused kernels. With the fusion on, the per-kernel events are refused here, before anything is queued.
pub fn decide_segment() -> Result<bool, String> {
    let fuse = fused()?;
    if fuse {
        refuse_with_events()?;
    }
    Ok(fuse)
}

/// Counts one layer that took the fused tail.
pub fn count_call() {
    CALLS.fetch_add(1, Ordering::SeqCst);
}

/// The layers that took the fused tail since the last [`reset_calls`].
pub fn calls() -> u64 {
    CALLS.load(Ordering::SeqCst)
}

/// Zeroes the counter (the harness, before each request).
pub fn reset_calls() {
    CALLS.store(0, Ordering::SeqCst);
}

/// The fused tail never runs together with the per-kernel events (they would time kernels that no longer exist): `Err` with the events key on.
pub fn refuse_with_events() -> Result<(), String> {
    match crate::event_profile::key()? {
        crate::event_profile::EventProfileKey::Off => Ok(()),
        other => Err(format!("LASTRO_S3_FUSE=on needs LASTRO_EVENT_PROFILE=off (it is {})", other.name())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_key_accepts_only_off_and_on_and_the_default_is_off() {
        assert_eq!(parse_key("off"), Ok(S3FuseKey::Off));
        assert_eq!(parse_key("on"), Ok(S3FuseKey::On));
        for bad in ["", "ON", "Off", "1", "true", " on", "on ", "fused", "queue"] {
            let e = parse_key(bad).unwrap_err();
            assert!(e.contains("LASTRO_S3_FUSE invalid"), "{bad:?}: {e}");
        }
        assert_eq!(key_from_text(None), Ok(S3FuseKey::Off));
        assert_eq!(key_from_text(Some("on")), Ok(S3FuseKey::On));
        assert!(key_from_text(Some("maybe")).is_err());
    }

    #[test]
    fn the_names_round_trip_through_the_parser() {
        for k in [S3FuseKey::Off, S3FuseKey::On] {
            assert_eq!(parse_key(k.name()), Ok(k));
            assert_eq!(decode(encode(k)), Some(k));
        }
        assert_eq!(decode(0), None);
        assert_eq!(decode(3), None);
    }

    #[test]
    fn the_counter_counts_and_resets() {
        reset_calls();
        assert_eq!(calls(), 0);
        count_call();
        count_call();
        assert_eq!(calls(), 2);
        reset_calls();
        assert_eq!(calls(), 0);
    }

    /// The environment is read in ONE place and the key is read nowhere else than through `key()`.
    #[test]
    fn the_environment_variable_is_read_once_in_this_module_and_nowhere_else_in_the_library() {
        let me = include_str!("s3_fuse.rs");
        let code: String = me.lines().take_while(|l| !l.contains("#[cfg(test)]")).collect::<Vec<_>>().join("\n");
        assert_eq!(code.matches("std::env::var(\"LASTRO_S3_FUSE\")").count(), 1);
        for (file, src) in [("moe_gpu.rs", include_str!("moe_gpu.rs")), ("experts_grade.rs", include_str!("experts_grade.rs")), ("encadeia.rs", include_str!("encadeia.rs")), ("modelo_gpu.rs", include_str!("modelo_gpu.rs"))] {
            let prod: String = src.lines().take_while(|l| !l.contains("#[cfg(test)]")).collect::<Vec<_>>().join("\n");
            assert!(!prod.contains("var(\"LASTRO_S3_FUSE\")"), "{file} must not read the fusion key from the environment");
        }
    }

    /// `fused()` follows the key set by `set_key` (the harness sets it per request); the test restores `off`.
    #[test]
    fn the_fused_decision_follows_the_key_that_was_set() {
        set_key(S3FuseKey::On);
        assert_eq!(key(), Ok(S3FuseKey::On));
        assert_eq!(fused(), Ok(true));
        set_key(S3FuseKey::Off);
        assert_eq!(key(), Ok(S3FuseKey::Off));
        assert_eq!(fused(), Ok(false));
    }

    /// Text of a function from `needle` to the first line that closes it (4 spaces of indentation, `}`), in the PRODUCTION part of a source.
    fn function_text<'a>(src: &'a str, needle: &str) -> &'a str {
        let from = src.find(needle).unwrap_or_else(|| panic!("{needle} not found"));
        let rest = &src[from..];
        let to = rest.find("\n    }\n").unwrap_or_else(|| panic!("{needle}: end not found"));
        &rest[..to]
    }

    /// The fused kernel is, in the source, the three separate kernels in order: the 8 products and sums of `moe_acc_grade` (same lines, same order), the gate expression of `moe_porta` (same text)
    /// and the final sum; the three results are stored in the order acc, shg, out. (The IR and the SASS of the same facts are checked by `g16f_fuse_cubin`; the bit-for-bit result, by the window.)
    #[test]
    fn the_fused_kernel_source_is_the_three_separate_kernels_in_the_same_order() {
        let grade = include_str!("experts_grade.rs");
        let fused = function_text(grade, "unsafe fn moe_tail_fused<const N: i32>(");
        let acc = function_text(grade, "unsafe fn moe_acc_grade<const N: i32>(");
        let accumulate = |t: &str| -> Vec<String> { t.lines().map(str::trim).filter(|l| l.starts_with("a = a + d")).map(str::to_string).collect() };
        let expected: Vec<String> = (0..8).map(|k| format!("a = a + d{k} * w{k}.broadcast(const_shape![N]);")).collect();
        assert_eq!(accumulate(acc), expected, "moe_acc_grade accumulation lines");
        assert_eq!(accumulate(fused), expected, "the fused kernel must accumulate with the lines of moe_acc_grade, in the same order");
        let gate = "ts * (one / (one + exp(negf(pb))))";
        assert!(function_text(include_str!("moe_gpu.rs"), "unsafe fn moe_porta<const N: i32>(").contains(&format!("out.store({gate});")), "moe_porta gate expression");
        assert!(fused.contains(&format!("let sg: Tile<f32, {{ [N] }}> = {gate};")), "the fused kernel must use the gate expression of moe_porta");
        let (a, g, o) = (fused.find("acc_out.store(a);"), fused.find("shg_out.store(sg);"), fused.find("out.store(a + sg);"));
        assert!(a.is_some() && g.is_some() && o.is_some() && a < g && g < o, "stores in the order acc_out, shg_out, out");
        assert!(function_text(include_str!("moe_gpu.rs"), "unsafe fn moe_soma<const N: i32>(").contains("out.store(ta + tb);"), "moe_soma is a + b");
        assert!(fused.find("a = a + d7").unwrap() < fused.find("acc_out.store(a);").unwrap(), "the weighted sum is complete before it is stored");
    }

    /// The fused branch is taken only with the chained launch AND the decision of the segment (read ONCE at its start, events refused there), and the counter counts after the launch.
    #[test]
    fn the_fused_branches_are_taken_only_with_the_chained_launch_and_the_key() {
        let moe: String = include_str!("moe_gpu.rs").lines().take_while(|l| !l.contains("#[cfg(test)]")).collect::<Vec<_>>().join("\n");
        assert_eq!(moe.matches("lanc == Lanc::Async && fuse").count(), 2, "experts and shared branches: chained launch AND the decision of the segment");
        assert_eq!(moe.matches("crate::s3_fuse::fused()").count(), 0, "the key is not read in moe_gpu.rs, only through decide_segment");
        assert_eq!(moe.matches("crate::s3_fuse::decide_segment()").count(), 2, "ONE decision per segment: segmento_experts and passo_resident (R3)");
        let resident = function_text(&moe, "fn passo_resident(");
        let (rd, rl, rc) = (resident.find("let fuse = crate::s3_fuse::decide_segment()"), resident.find("g::tail_fused_dev(s, Lanc::Async,"), resident.find("crate::s3_fuse::count_call();"));
        assert!(rd.is_some() && rl.is_some() && rc.is_some() && rd < rl && rl < rc, "R3: decide once at the start, launch the fused tail, then count");
        assert_eq!(resident.matches("crate::s3_fuse::decide_segment()").count(), 1, "R3: one decision in passo_resident");
        let segment = function_text(&moe, "fn segmento_experts(");
        let (d, e, h, t) = (segment.find("let fuse = crate::s3_fuse::decide_segment()"), segment.find("self.experts(s, scr, lote, rot, lay, Lanc::Async, fuse)?;"), segment.find("self.shared(s, scr, Lanc::Async, fuse)?;"), segment.find("self.tail_fused(s, scr, rot, n)?;"));
        assert!(d.is_some() && e.is_some() && h.is_some() && t.is_some() && d < e && e < h && h < t, "decide first, then the three phases with the same decision");
        assert!(segment.contains("if fuse {"), "the segment calls the fused tail only inside the decision branch");
        assert!(segment.contains("Lanc::Async"), "the segment launches chained");
        for (name, needle) in [("experts", "fn experts(&self"), ("experts_grade", "fn experts_grade(&self"), ("shared", "fn shared(&self")] {
            let body = function_text(&moe, needle);
            assert!(body.contains("fuse: bool"), "{name} takes the decision as a parameter");
            assert!(!body.contains("s3_fuse::"), "{name} does not read the key again");
        }
        assert_eq!(moe.matches("Lanc::Sync, false)").count(), 2, "the synchronous callers never fuse");
        let me = include_str!("s3_fuse.rs");
        let decide = &me[me.find("pub fn decide_segment()").unwrap()..];
        let decide = &decide[..decide.find("\n}\n").unwrap()];
        assert!(decide.contains("let fuse = fused()?;") && decide.contains("refuse_with_events()?;") && decide.find("fused()?").unwrap() < decide.find("refuse_with_events()?;").unwrap(), "decide_segment reads the key once and refuses the events");
        let tail = function_text(&moe, "fn tail_fused(&self");
        let (l, c) = (tail.find("experts_grade::tail_fused(s, Lanc::Async,"), tail.find("crate::s3_fuse::count_call();"));
        assert!(l.is_some() && c.is_some() && l < c, "launch, then count");
        assert_eq!(moe.matches("crate::s3_fuse::count_call();").count(), 2, "one count per fused tail launch: tail_fused and passo_resident (R3)");
        assert!(tail.contains("rot.pesos.len() != crate::experts_grade::N_EXPERTS_GRADE"), "exactly 8 weights");
        // the safety-stage GPU test (review 311): fused tail vs the 3 separate kernels, acc/shg/out bit by bit, N = 2048
        let gt = include_str!("../tests/encadeia_gpu.rs");
        let gt = &gt[gt.find("fn gpu_encadeia_fusao_cauda_bit_a_bit_n2048").expect("the fused-tail GPU test exists")..];
        let gt = &gt[..gt.find("\n}\n").unwrap()];
        for needle in ["const N: usize = 2048;", "acc_grade(&s, Lanc::Sync", "moe_kernels::moe_porta", "moe_kernels::moe_soma", "tail_fused(&s, Lanc::Sync", "bits(&a_s), bits(&a_f)", "bits(&g_s), bits(&g_f)", "bits(&o_s), bits(&o_f)"] {
            assert!(gt.contains(needle), "the GPU test keeps: {needle}");
        }
        assert_eq!(gt.matches("assert_eq!(bits(").count(), 3, "three bit-for-bit comparisons: acc, shg, out");
    }
}
