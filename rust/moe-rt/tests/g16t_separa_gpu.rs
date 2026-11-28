//! G16 per-kernel CUDA events in the decode S3, review 295 correction plus the review 298/299 causal evidence: the GPU test that separates the HOST WAIT from `G_puro` and checks that only the correct release is accepted.
//! Criterion and window: `qual-runs/G16-S3-SAMPLED-20261127/`. The `gpu_*` test is `#[ignore]` and, even with `--ignored`, only touches the GPU with `LASTRO_GPU_TESTES=1`
//! (without the variable it prints `IGNORADO` and returns without opening a CUDA context). The tests without the `gpu_` prefix always run on the CPU.
//!
//! Test-only harness (no model): each "layer" records `open_layer`, a first stage (`before`, a tiny `cuMemsetD32Async` as the kernel, `after`) and the `Sum` stage with a KNOWN host WAIT between its `before` and the launch
//! (busy wait of 0 or 50 us), then `descent_start` (the host releases the hold in the `queue` lane: mark, query with a deadline, host write), the stream wait and `close_layer`. What is checked:
//! 1. normal lane (`begin_step_test_only(false)`): the 50 us show up in `gpu` of the `Sum` stage (the old design put the host preparation in `gpu`) and the gap stays small;
//! 2. `queue` lane (`begin_step_test_only(true)`): `gpu` of `Sum` is the pure kernel time and does NOT change with the wait (`G_puro`); the wait lands in `L = span(normal) - G_puro`;
//! 3. the `queue` lane holds and releases EVERY layer with no failure (without `cuStreamWaitValue32` support the test fails: the window would be SEM PROVA);
//! (causal evidence, checked BEFORE the numbered checks of the code, which keep their own numbering): the correct release is accepted in every layer, while an EARLY release (the host opens the barrier before the final stage is submitted, after confirming the first event completed) is refused in every layer, both with the same lengthened descent.
use cuda_core::Device;
use moe_rt::event_profile::{self, Stage, Snapshot};
use std::sync::Arc;
use std::time::{Duration, Instant};

const LAYERS: u64 = 300;

fn session() -> Option<Arc<cuda_core::Stream>> {
    if std::env::var("LASTRO_GPU_TESTES").as_deref() != Ok("1") {
        eprintln!("IGNORADO: LASTRO_GPU_TESTES=1 not defined (the GPU test did not touch the device)");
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

/// Host busy wait (does not sleep: `sleep` has a granularity of tens of us).
fn busy_wait(us: u64) {
    if us == 0 {
        return;
    }
    let after = Instant::now() + Duration::from_micros(us);
    while Instant::now() < after {
        std::hint::spin_loop();
    }
}

fn memset(s: &Arc<cuda_core::Stream>, buf: cuda_core::sys::CUdeviceptr) {
    // SAFETY: `buf` has 4096 bytes (1024 words) allocated in `run`; the stream is the test one and the buffer lives until the final wait.
    let r = unsafe { cuda_core::sys::cuMemsetD32Async(buf, 0, 1024, s.cu_stream()) };
    assert_eq!(r, cuda_core::sys::cudaError_enum_CUDA_SUCCESS, "cuMemsetD32Async");
}

/// `early` opens the barrier from the HOST (early release) right after the first stage and BEFORE the final S3 stage is submitted, confirms with a deadline that the first event completed, and only then comes the marked release of `descent_start`; `long_us` is a known host wait AFTER `descent_start` and before the stream wait
/// (it lengthens the timed descent in both cases, so that only the causal evidence separates the correct release from the early one).
/// `LAYERS` layers in the requested lane, with the host wait (us) between `before` and the `Sum` launch (lands in `gpu`) and the wait between the previous stage `after` and the `Sum` `before` (lands in the GAP, between marks); returns the counters.
fn run(s: &Arc<cuda_core::Stream>, queue: bool, wait_us: u64, between_us: u64, early: bool, long_us: u64) -> Snapshot {
    let mut buf: cuda_core::sys::CUdeviceptr = 0;
    // SAFETY: `buf` is a valid output buffer; 4096 bytes.
    let r = unsafe { cuda_core::sys::cuMemAlloc_v2(&mut buf, 4096) };
    assert_eq!(r, cuda_core::sys::cudaError_enum_CUDA_SUCCESS, "cuMemAlloc");
    event_profile::reset();
    event_profile::begin_step_test_only(queue);
    for _ in 0..LAYERS {
        event_profile::open_layer();
        event_profile::before(s, Stage::ExpGateUp);
        memset(s, buf);
        event_profile::after(s, Stage::ExpGateUp);
        if early {
            // EARLY release: the host opens the barrier BEFORE the final S3 stage is submitted and confirms, with a deadline, that the first S3 event already completed on the GPU
            event_profile::open_early_test_only();
            if !event_profile::first_event_done_test_only(Duration::from_millis(200)) {
                panic!("PREPARATION FAILURE: the first S3 event did not complete within 200 ms after the barrier was opened early (before the final stage was submitted)");
            }
        }
        busy_wait(between_us);
        event_profile::before(s, Stage::Sum);
        busy_wait(wait_us);
        memset(s, buf);
        event_profile::after(s, Stage::Sum);
        event_profile::descent_start();
        busy_wait(long_us);
        // SAFETY: the test stream; waits for everything that was enqueued (including the hold, already released by `descent_start`).
        let r = unsafe { cuda_core::sys::cuStreamSynchronize(s.cu_stream()) };
        assert_eq!(r, cuda_core::sys::cudaError_enum_CUDA_SUCCESS, "cuStreamSynchronize");
        event_profile::descent_end();
        event_profile::close_layer();
    }
    event_profile::end_step(true);
    let f = event_profile::take();
    // SAFETY: nothing else uses `buf` (the stream was already waited on).
    unsafe { cuda_core::sys::cuMemFree_v2(buf) };
    f
}

fn mean(total: u64) -> f64 {
    total as f64 / LAYERS as f64
}

#[test]
#[ignore = "GPU: only with LASTRO_GPU_TESTES=1 (test-only harness, no model)"]
fn gpu_g16t_separates_host_wait_from_pure_gpu_and_queue_lane_has_no_deadlock() {
    let Some(s) = session() else { return };
    // warm-up (context JIT, pages, first events)
    let _ = run(&s, false, 0, 0, false, 0);
    let _ = run(&s, true, 0, 0, false, 0);
    let idx = Stage::Sum as usize;
    let n0 = run(&s, false, 0, 0, false, 0);
    let n50 = run(&s, false, 50, 0, false, 0);
    let f0 = run(&s, true, 0, 0, false, 0);
    let f50 = run(&s, true, 50, 0, false, 0);
    let ne50 = run(&s, false, 0, 50, false, 0);   // wait between the marks, normal lane
    let fe50 = run(&s, true, 0, 50, false, 0);    // the same wait, queue lane
    let long_descent = run(&s, true, 0, 0, false, 400);  // correct release with a deliberately lengthened descent (400 us do host depois de `descent_start`)
    let early = run(&s, true, 0, 0, true, 400);    // EARLY release (pelo host, sem marca) com a mesma descida longa
    for (name, f, queue) in [("normal 0", &n0, false), ("normal 50", &n50, false), ("queue 0", &f0, true), ("queue 50", &f50, true), ("normal between 50", &ne50, false), ("queue between 50", &fe50, true), ("queue long", &long_descent, true)] {
        assert_eq!((f.layers, f.lost, f.recorded, f.resolved), (LAYERS, 0, 4 * LAYERS, 4 * LAYERS), "{name}: events");
        let expected = if queue { LAYERS } else { 0 };
        assert_eq!((f.queue_held, f.queue_released, f.queue_failures), (expected, expected, 0), "{name}: the queue lane must hold and release EVERY layer, with no failure (no support = SEM PROVA)");
        assert_eq!((f.queue_order_ok, f.queue_order_violation, f.queue_order_missing), (expected, 0, 0), "{name}: in EVERY held layer the first S3 event must not precede the release mark");
    }
    // EARLY release with the long descent: the coherence check (descent >= span) passes and the causal evidence refuses EVERY layer; only the correct release is accepted
    eprintln!("descent/span us per layer: long {:.1}/{:.1} early {:.1}/{:.1}", mean(long_descent.descent_ns) / 1e3, mean(long_descent.span_ns) / 1e3, mean(early.descent_ns) / 1e3, mean(early.span_ns) / 1e3);
    assert!(early.descent_ns + 1000 * LAYERS >= early.span_ns && long_descent.descent_ns + 1000 * LAYERS >= long_descent.span_ns, "both descents must cover the span (the coherence check does not separate the cases)");
    assert_eq!((early.queue_held, early.queue_released, early.queue_failures, early.lost), (LAYERS, LAYERS, 0, 0), "the early release still held and released every layer");
    assert_eq!((early.queue_order_ok, early.queue_order_violation, early.queue_order_missing), (0, LAYERS, 0), "the early release (the GPU started before the mark) must be refused in every layer");
    let (g_n0, g_n50, g_f0, g_f50) = (mean(n0.gpu_ns[idx]), mean(n50.gpu_ns[idx]), mean(f0.gpu_ns[idx]), mean(f50.gpu_ns[idx]));
    eprintln!("gpu(Sum) us: normal0 {:.2} normal50 {:.2} queue0 {:.2} queue50 {:.2}", g_n0 / 1e3, g_n50 / 1e3, g_f0 / 1e3, g_f50 / 1e3);
    // 1. in the normal design the 50 us host wait lands in `gpu` of the Sum stage (the review 295 defect)
    assert!(g_n50 - g_n0 >= 40_000.0, "the 50 us host wait had to show up in gpu: {g_n0} -> {g_n50}");
    // 2. in the queue lane `G_puro` does not change with the wait (up to 10 us of noise) and the wait does NOT show up in gpu
    assert!((g_f50 - g_f0).abs() <= 10_000.0, "G_puro changed with the host wait: {g_f0} -> {g_f50}");
    assert!(g_f50 <= g_n50 - 35_000.0, "in the queue lane the host wait must not be in gpu: queue {g_f50} against normal {g_n50}");
    // 3. L = span(normal) - G_puro: the host wait shows up in L, and the total G_puro (sum of both stages) is the queue lane one
    let pure_gpu = mean(f0.sum_gpu_ns());
    let l0 = mean(n0.span_ns) - pure_gpu;
    let l50 = mean(n50.span_ns) - mean(f50.sum_gpu_ns());
    eprintln!("L us: wait0 {:.2} wait50 {:.2}", l0 / 1e3, l50 / 1e3);
    assert!(l50 - l0 >= 35_000.0, "the host wait had to show up in L: {l0} -> {l50}");
    // 4. the queue lane gap stays small in ABSOLUTE terms (at most 1000 ns per layer, the same floor as check 7: a sanity margin chosen by the project, 2 times the ~0.5 us resolution the API documents for the interval returned by cuEventElapsedTime, device clock only). The 5% of the span sanity rule belongs to the real data (the analyzer, real kernels);
    //    this harness uses ~1 us micro-kernels (span ~2.5 us per layer), where the physical gap between kernels (~0.37 us per layer) is above 5% and says nothing about the hold.
    assert!(f50.sum_gap_ns() <= 1000 * LAYERS, "queue lane gap above 1000 ns per layer: {} ns over {} layers (the 5% of the span sanity rule applies to the real data in the analyzer, not to the harness micro-kernels)", f50.sum_gap_ns(), LAYERS);
    // 6. the wait BETWEEN the marks (after the end of the previous stage, before the start of the next) shows up in the GAP of the normal lane and NOT in the kernel interval; in the queue lane the held stream already has the whole queue and the gap does not grow
    let (fo_n0, fo_ne50, fo_f0, fo_fe50) = (mean(n0.sum_gap_ns()), mean(ne50.sum_gap_ns()), mean(f0.sum_gap_ns()), mean(fe50.sum_gap_ns()));
    eprintln!("gap us: normal0 {:.2} normal-between50 {:.2} queue0 {:.2} queue-between50 {:.2}", fo_n0 / 1e3, fo_ne50 / 1e3, fo_f0 / 1e3, fo_fe50 / 1e3);
    assert!(fo_ne50 - fo_n0 >= 40_000.0, "the wait between marks had to show up in the normal lane gap: {fo_n0} -> {fo_ne50}");
    assert!((mean(ne50.gpu_ns[idx]) - g_n0).abs() <= 10_000.0, "the wait between marks must not be inside the kernel interval");
    assert!(fo_fe50 - fo_f0 <= 10_000.0, "in the queue lane the host wait between marks must not become gap: {fo_f0} -> {fo_fe50}");
    // 7. with the hold active the GPU only starts after `descent_start`: the descent timed on the host covers the span (minus a 1 us per layer tolerance)
    for (name, f) in [("queue 0", &f0), ("queue 50", &f50), ("queue between 50", &fe50)] {
        assert!(f.descent_ns + 1000 * LAYERS >= f.span_ns, "{name}: the descent ({} ns) had to cover the span ({} ns): the descent is incoherent with the span (coherence check only, not causal proof)", f.descent_ns, f.span_ns);
    }
    // 5. G_puro <= G_normal (the hold only delays the GPU start; the kernel does not get slower) with 10% of noise margin
    assert!(mean(f0.sum_gpu_ns()) <= 1.10 * mean(n0.sum_gpu_ns()), "G_puro above G_normal");
}

#[test]
fn the_gpu_harness_only_uses_the_module_test_api_and_the_wait_comes_between_before_and_launch() {
    let f = include_str!("g16t_separa_gpu.rs");
    // check 4 of the GPU test: absolute floor of 1000 ns per layer, no percentage of the span (the 5% rule stays in the analyzer for the real data)
    let gpu_test = f.split("fn the_gpu_harness_only_uses").next().unwrap();
    assert!(gpu_test.contains("assert!(f50.sum_gap_ns() <= 1000 * LAYERS, \"queue lane gap above 1000 ns per layer: "), "check 4 must be the absolute 1000 ns per layer floor");
    assert!(!gpu_test.contains("0.05 *") && !gpu_test.contains("span_ns as f64"), "check 4 must not use a percentage of the span");
    let c = f.split("fn run(").nth(1).unwrap().split("\nfn mean(").next().unwrap();
    let pos = |x: &str| c.find(x).unwrap_or_else(|| panic!("not found: {x:?}"));
    assert!(pos("begin_step_test_only(queue)") < pos("event_profile::open_layer()"));
    assert!(pos("event_profile::before(s, Stage::Sum);\n        busy_wait(wait_us);") < pos("event_profile::after(s, Stage::Sum);"));
    // the second wait falls BETWEEN the end of the previous stage and the start of the next one (gap), never inside the interval
    assert!(pos("event_profile::after(s, Stage::ExpGateUp);") < pos("busy_wait(between_us);\n        event_profile::before(s, Stage::Sum);") && pos("busy_wait(between_us);\n        event_profile::before(s, Stage::Sum);") < pos("busy_wait(wait_us);"));
    assert!(pos("event_profile::after(s, Stage::Sum);") < pos("event_profile::descent_start();") && pos("event_profile::descent_start();") < pos("cuStreamSynchronize"));
    // the early release (only with `early`) comes AFTER the first stage and BEFORE the final stage is submitted (`before(Sum)`), followed by the first-event query with a deadline and the specific preparation failure
    assert!(pos("event_profile::after(s, Stage::ExpGateUp);\n        if early {\n            // EARLY release") < pos("event_profile::open_early_test_only();"));
    assert!(pos("event_profile::open_early_test_only();") < pos("event_profile::first_event_done_test_only(Duration::from_millis(200))") && pos("event_profile::first_event_done_test_only(Duration::from_millis(200))") < pos("PREPARATION FAILURE"));
    assert!(c.contains("            if !event_profile::first_event_done_test_only(Duration::from_millis(200)) {\n                panic!(\"PREPARATION FAILURE"), "the first-event query decides the preparation failure, with no shortcut");
    assert!(pos("PREPARATION FAILURE") < pos("event_profile::before(s, Stage::Sum);"), "the early opening and its confirmation come before the final stage is submitted");
    // the same lengthened descent in both cases: the long wait sits after `descent_start` and before the stream wait, independent of `early`
    assert!(pos("event_profile::descent_start();\n        busy_wait(long_us);") < pos("cuStreamSynchronize"));
    assert!(!c.split("event_profile::descent_start();").nth(1).unwrap().contains("early"), "after descent_start nothing depends on `early`: the descent is the same in both cases");
}
