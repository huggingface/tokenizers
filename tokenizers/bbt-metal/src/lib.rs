//! BBT milestone 9 — Metal pretokenization, library side.
//!
//! Two faces:
//!   - the A/B harness binary (`bbt-metal` bin): persistent handles, repeated
//!     runs over one corpus, parity gates and throughput measurement;
//!   - the integration API ([`split_qwen4`]): the selectable GPU path behind
//!     the encode API — per-call handles (each pipeline worker thread gets its
//!     own), bit-identical spans to the CPU `bitcannon_qwen4` path, CPU path
//!     stays the default primary (spec §9; opt-in via `BBT_METAL=1`).
//!
//! Parity contract: the GPU span stream folds (fnv1a over `(count, start, end)`
//! triples — the bench's SpanChecksum) to the same value as the CPU path on any
//! valid UTF-8 corpus. See BBT-REDESIGN.md and BBT-M9-REPORT.md.

use std::os::raw::{c_char, c_int, c_void};

/// A token span — mirrors `bitcannon::Span` (`repr(C)`, two u32). Re-exported
/// from bitcannon here so the lib face does not depend on the harness.
pub use bitcannon::Span;

// ── FFI (macos/bridge.mm) ───────────────────────────────────────────────────

unsafe extern "C" {
    pub fn bbt_metal_new(msl: *const c_char, err: *mut *const c_char) -> *mut c_void;
    pub fn bbt_metal_free(m: *mut c_void);
    pub fn bbt_metal_device_name(m: *mut c_void) -> *const c_char;
    #[allow(clippy::too_many_arguments)]
    pub fn bbt_metal_setup(
        m: *mut c_void,
        text: *const u8,
        ntext: u32,
        tags: *const u8,
        lut: *const u32,
        seg_lo: *const u32,
        seg_hi: *const u32,
        nseg: u32,
        chunk_words: u32,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    pub fn bbt_metal_setup_reuse(
        m: *mut c_void,
        text: *const u8,
        ntext: u32,
        tags: *const u8,
        lut: *const u32,
        seg_lo: *const u32,
        seg_hi: *const u32,
        nseg: u32,
        chunk_words: u32,
    ) -> c_int;
    pub fn bbt_metal_run(m: *mut c_void) -> c_int;
    pub fn bbt_metal_split_only(m: *mut c_void) -> c_int;
    pub fn bbt_metal_emit_only(m: *mut c_void) -> c_int;
    pub fn bbt_metal_selftest(m: *mut c_void) -> c_int;
    pub fn bbt_metal_selftest_out(m: *mut c_void) -> *const u64;
    pub fn bbt_metal_starts(m: *mut c_void) -> *mut u64;
    pub fn bbt_metal_patch(m: *mut c_void) -> *mut u64;
    pub fn bbt_metal_spans(m: *mut c_void) -> *mut u8;
    pub fn bbt_metal_debug_carries(m: *mut c_void) -> c_int;
    pub fn bbt_metal_carries_out(m: *mut c_void) -> *const u64;
}

// ── LUT_QWEN4 (mirrored from bitcannon/src/models/family_gpt.rs; the sweep
// gate exercises every entry — a drift fails the checksum, loudly) ───────────

pub fn lut_qwen4() -> [u32; 64] {
    let mut t = [2u32; 64]; // other
    t[0x00] = 0;
    t[0x10] = 0;
    t[0x20] = 0;
    t[0x30] = 0; // Letter
    t[0x01] = 1;
    t[0x02] = 1;
    t[0x31] = 1; // \p{N}
    t[0x03] = 3; // Newline
    t[0x04] = 4; // Space
    t[0x05] = 5; // WsOther
    t[0x36] = 2;
    t[0x38] = 2;
    t[0x3A] = 2;
    t[0x09] = 6; // Apostrophe
    t[0x0F] = 7; // CODE_CONT
    // Qwen4: Mark (and Han marks) fold into the letter code.
    t[0x06] = 0;
    t[0x36] = 0;
    t
}

// ── GPU segmentation (the safe-split condition, bitcannon/src/multi.rs) ─────

#[inline]
fn is_ws_tag(tag: u8) -> bool {
    matches!(tag & 0x0F, 3 | 4 | 5)
}
#[inline]
fn is_ws_or_digit_tag(tag: u8) -> bool {
    matches!(tag & 0x0F, 1 | 2 | 3 | 4 | 5)
}

/// Safe split edges: block edges E >= 256 with no ws byte at E-1 and no
/// ws/digit byte at E-65, at least `min_gap_blocks` apart. Returns segment
/// (first-body-block, one-past-last-body-block) pairs. Segment 0's lo is forced
/// to 0 by the kernel; its entry here is 0.
pub fn gpu_segments(tags: &[u8], ntext: usize, min_gap_blocks: usize) -> (Vec<u32>, Vec<u32>) {
    let mut splits: Vec<usize> = vec![0];
    let mut last = 0usize;
    let gap = min_gap_blocks * 64;
    let mut e = 256usize;
    while e < ntext {
        if e - last >= gap && !is_ws_tag(tags[e - 1]) && !is_ws_or_digit_tag(tags[e - 65]) {
            splits.push(e);
            last = e;
        }
        e += 64;
    }
    let mut lo = Vec::with_capacity(splits.len());
    let mut hi = Vec::with_capacity(splits.len());
    for i in 0..splits.len() {
        let s0 = splits[i];
        let s1 = if i + 1 < splits.len() { splits[i + 1] } else { ntext };
        lo.push((s0 / 64) as u32);
        hi.push(s1.div_ceil(64) as u32);
    }
    (lo, hi)
}

/// Minimum blocks per segment (halo amortization) and emit chunk size — the
/// tuned defaults from the milestone-9 A/B (min-gap is noise-flat over
/// 16..256 on enwik9-200m; 64 keeps the halo overhead ~4%).
pub const MIN_GAP_BLOCKS: usize = 64;
pub const CHUNK_WORDS: u32 = 256;

// ── the integration path ────────────────────────────────────────────────────

/// The MSL source, compiled once per process by the bridge (global library
/// cache) — every handle shares it.
const MSL: &str = include_str!("../metal/qwen4.metal");

/// Create a Metal handle (device + pipelines; the library is cached in the
/// bridge process-wide). Returns `(handle, device_name)`; panics on failure.
pub fn create() -> (*mut c_void, String) {
    let mut msl_c: Vec<u8> = MSL.bytes().chain(std::iter::once(0)).collect();
    let mut err: *const c_char = std::ptr::null();
    let m = unsafe { bbt_metal_new(msl_c.as_mut_ptr().cast(), &mut err) };
    std::mem::forget(msl_c); // the bridge only reads it during creation
    if m.is_null() {
        let msg = if err.is_null() {
            "unknown".to_string()
        } else {
            unsafe { std::ffi::CStr::from_ptr(err) }.to_string_lossy().to_string()
        };
        panic!("bbt_metal_new failed: {msg}");
    }
    let dev = unsafe { std::ffi::CStr::from_ptr(bbt_metal_device_name(m)) }
        .to_string_lossy()
        .to_string();
    (m, dev)
}

/// Is the GPU path enabled? Opt-in: `BBT_METAL=1` AND a Metal device. Cached
/// per process. The CPU path stays the default primary (spec §9).
pub fn enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        if std::env::var("BBT_METAL").as_deref() != Ok("1") {
            return false;
        }
        // Device availability: a null handle means no device (or no library).
        let mut err: *const c_char = std::ptr::null();
        // Rust string literals are not NUL-terminated — hand the bridge a copy.
        let mut msl_c: Vec<u8> = MSL.bytes().chain(std::iter::once(0)).collect();
        let m = unsafe { bbt_metal_new(msl_c.as_mut_ptr().cast(), &mut err) };
        std::mem::forget(msl_c); // the bridge only reads it during creation
        if m.is_null() {
            return false;
        }
        unsafe { bbt_metal_free(m) };
        true
    })
}

/// Per-thread persistent session: the handle (device + pipelines) and its
/// buffers are created once per worker thread and reused across calls. The
/// encode pool's threads are stable (a rayon pool), so the first-touch page
/// cost of the large buffers is paid once per thread, not once per chunk —
/// measured: a fresh 366 MB spans buffer costs ~50 ms on first write at
/// 200 MB; a reused one costs ~3 ms.
struct Session {
    m: *mut c_void,
}

thread_local! {
    static SESSION: std::cell::RefCell<Option<Session>> = const { std::cell::RefCell::new(None) };
}

/// The qwen4 pretokenizer as Metal kernels — bit-identical spans to
/// [`bitcannon::bitcannon_qwen4`] on any valid UTF-8 input (the sweep gate in
/// the bin pins it over every 1/2/3/4-byte sequence + adversarial constructs).
///
/// `tags` is the CPU classify output (one atom tag per byte), as the pipeline's
/// scratch provides. `out` must hold at least `text.len() + 1` spans. Returns
/// the span count. Per-call handle: thread-safe for the parallel encode pool
/// (the bridge caches the compiled library process-wide).
pub fn split_qwen4(text: &[u8], tags: &[u8], out: &mut [Span]) -> usize {
    let n = text.len();
    if n == 0 {
        return 0;
    }
    let nblk = n.div_ceil(64);
    assert!(tags.len() >= n && out.len() >= n + 1);

    let (seg_lo, seg_hi) = gpu_segments(tags, n, MIN_GAP_BLOCKS);
    let nseg = seg_lo.len();
    let lut = lut_qwen4();

    SESSION.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.is_none() {
            let (m, _) = create();
            *slot = Some(Session { m });
        }
        let m = slot.as_ref().expect("session").m;
        let rc = unsafe {
            bbt_metal_setup_reuse(
                m,
                text.as_ptr(),
                n as u32,
                tags.as_ptr(),
                lut.as_ptr().cast(),
                seg_lo.as_ptr(),
                seg_hi.as_ptr(),
                nseg as u32,
                CHUNK_WORDS,
            )
        };
        if rc != 0 {
            panic!("bbt_metal_setup_reuse failed: {rc}");
        }
        run_and_read(m, text, n, nblk, out)
    })
}

/// Dispatch + readback on an established session handle. The session's buffers
/// persist across calls (thread-local), so the large buffers' first-touch page
/// cost is paid once per worker thread, not once per chunk.
fn run_and_read(m: *mut c_void, text: &[u8], n: usize, nblk: usize, out: &mut [Span]) -> usize {
    let time = std::env::var("BBT_METAL_TIME").is_ok();
    let t_all = std::time::Instant::now();
    let t_run0 = std::time::Instant::now();
    let rc = unsafe { bbt_metal_run(m) };
    let t_run = t_run0.elapsed();
    if rc != 0 {
        panic!("bbt_metal_run failed: status {rc}");
    }

    // Span count = popcount of the effective bitmap (starts | deferred patch).
    let starts = unsafe { std::slice::from_raw_parts(bbt_metal_starts(m), nblk) };
    let patch = unsafe { std::slice::from_raw_parts(bbt_metal_patch(m), nblk) };
    let t_copy0 = std::time::Instant::now();
    let count: usize = (0..nblk)
        .map(|w| {
            let mut m = starts[w];
            if w + 1 < nblk {
                m |= patch[w + 1];
            }
            m.count_ones() as usize
        })
        .sum();
    let src = unsafe { std::slice::from_raw_parts(bbt_metal_spans(m) as *const Span, count) };
    out[..count].copy_from_slice(src);
    let t_copy = t_copy0.elapsed();

    if time {
        eprintln!(
            "bbt-metal: n={n} run={:?} readback+copy={:?} total={:?}",
            t_run,
            t_copy,
            t_all.elapsed(),
        );
    }
    count
}

// ── selftest (shared by the harness bin) ────────────────────────────────────

/// Verify the kernel's SWAR helpers + the u128 emulation against known values.
pub fn selftest(m: *mut c_void) -> bool {
    let rc = unsafe { bbt_metal_selftest(m) };
    if rc != 0 {
        return false;
    }
    let out = unsafe { std::slice::from_raw_parts(bbt_metal_selftest_out(m), 10) };
    let expect = [
        40u64,
        0,
        23,
        32,
        1u64 << 63,
        0b1110,
        1u64 << 63,
        0,
        1u64 << 63,
        0,
    ];
    out.iter().zip(expect.iter()).all(|(&g, &e)| g == e)
}

pub fn device_name(m: *mut c_void) -> String {
    unsafe { std::ffi::CStr::from_ptr(bbt_metal_device_name(m)) }
        .to_string_lossy()
        .to_string()
}
