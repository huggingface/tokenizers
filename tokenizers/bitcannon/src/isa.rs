//! Function multiversioning: the same safe kernels, compiled for a wider ISA and picked at runtime.
//!
//! rustc compiles every function for the build's target, which for `x86_64-unknown-linux-gnu`
//! means SSE2. The portable kernels in [`crate::simd`] and [`crate::classify`] vectorize much
//! better with AVX2 (32-byte compares, `vpsllvq`, BMI2 `shlx`/`shrx`), so the public entry points
//! wrap their bodies in [`widest`]:
//!
//! - [`x86::v3`] carries `#[target_feature(enable = …x86-64-v3…)]`. It is generic over the closure
//!   it runs, so every call site gets its own copy, and LLVM inlines the closure — and every
//!   `#[inline]` callee below it — into that copy, which is then generated with AVX2. The other
//!   branch of [`widest`] inlines the same closure at the baseline. One source, two binaries.
//! - Target features do **not** propagate into a callee that is not inlined: a function the
//!   wrapper *calls* runs at the baseline. That is why the hot path under each entry point is
//!   `#[inline]`, and why the dispatch sits at the entry point, not per 64-byte block.
//! - Calling a `#[target_feature]` function from code compiled without those features is
//!   `unsafe` — executing AVX2 on a CPU without it is undefined behaviour — so [`widest`] holds the
//!   crate's one `unsafe` block, behind a cached CPUID check.
//!
//! Nothing to do on aarch64 (NEON is baseline) or wasm32 (no runtime detection). A build that
//! already targets x86-64-v3 (`-C target-cpu=x86-64-v3` or newer) compiles the dispatch away.
//!
//! `BITCANNON_ISA=baseline` (read once per process) forces the baseline copy, so one binary can
//! A/B both; a request above what the CPU supports is ignored.

/// Run `f`, compiled for the widest ISA level this CPU supports.
#[inline(always)]
pub(crate) fn widest<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    if x86::has_v3() {
        // SAFETY: `has_v3` confirmed, on this CPU, every feature `x86::v3` enables.
        #[allow(unsafe_code)]
        return unsafe { x86::v3(f) };
    }
    f()
}

/// Proof that this CPU runs AVX2: the only way to get one is [`v3`], after detection (or for free
/// when the build already targets AVX2). The explicit AVX2 kernels in [`crate::simd`] take it,
/// so they cannot be reached on a CPU that lacks the instructions.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
pub(crate) struct V3(());

/// A [`V3`] token if this CPU runs x86-64-v3 code and `BITCANNON_ISA` does not ask for the
/// baseline. One relaxed load once detected.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) fn v3() -> Option<V3> {
    #[cfg(target_feature = "avx2")]
    return Some(V3(()));
    #[cfg(not(target_feature = "avx2"))]
    x86::has_v3().then_some(V3(()))
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
pub(crate) mod x86 {
    use std::sync::atomic::{AtomicU8, Ordering};

    /// `f()`, generated for x86-64-v3. Safe to define, `unsafe` to call from baseline code: the
    /// caller must have checked [`has_v3`].
    #[target_feature(enable = "avx,avx2,bmi1,bmi2,fma,lzcnt,movbe,popcnt,f16c")]
    pub(crate) fn v3<R>(f: impl FnOnce() -> R) -> R {
        f()
    }

    /// Does this CPU have every x86-64-v3 feature [`v3`] enables, and does `BITCANNON_ISA` not
    /// ask for the baseline? Detected once, then one relaxed load.
    #[inline(always)]
    pub(crate) fn has_v3() -> bool {
        static CACHED: AtomicU8 = AtomicU8::new(0);
        match CACHED.load(Ordering::Relaxed) {
            0 => {
                let yes = detect();
                CACHED.store(1 + u8::from(yes), Ordering::Relaxed);
                yes
            }
            n => n == 2,
        }
    }

    #[cold]
    fn detect() -> bool {
        let cpu = std::is_x86_feature_detected!("avx")
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("bmi1")
            && std::is_x86_feature_detected!("bmi2")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("lzcnt")
            && std::is_x86_feature_detected!("movbe")
            && std::is_x86_feature_detected!("popcnt")
            && std::is_x86_feature_detected!("f16c");
        cpu && std::env::var("BITCANNON_ISA").map_or(true, |v| v != "baseline")
    }
}
