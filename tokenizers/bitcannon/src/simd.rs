//! Pure safe Rust 64-byte SIMD-friendly kernels (`eq64`, `any64`, `build64_tags_arr`).
//!
//! Auto-vectorizes cleanly across aarch64 NEON, x86_64 SSE2/AVX2/AVX-512, wasm32 SIMD128, and
//! riscv64 RVV using empirically verified LLVM idioms:
//! - Two 32-byte `u32` packing loops (`(lo as u64) | ((hi as u64) << 32)`) so LLVM emits native
//!   `pmovmskb`/`vpmovmskb`/`kmovd` (x86_64) or NEON `addp.16b` (aarch64) instead of scalar shifts.
//! - `#[inline(never)]` on 64-byte packers to prevent LLVM SROA from scalarizing `[u8; 64]`
//!   loads/extractions into byte-by-byte scalar chains (4×–5.4× instruction blowup).
//! - Non-short-circuiting bitwise reductions and `aarch64` `u64` SWAR 4-plane multiply-pack.

use crate::classify::{CONT, Tag};
use crate::{TagBlk, lead_run};

/// Zero-intrinsic `x86_64` runtime dispatch (`AVX-512BW` → `AVX2` → baseline `SSE2`).
///
/// Reuses the exact same pure-safe-Rust kernel body inside `#[target_feature]` wrappers so default
/// `SSE2` builds (e.g. Python wheels with `RUSTFLAGS=""`) automatically emit 256-bit YMM / 512-bit
/// ZMM instructions at runtime without hand-written intrinsics. On non-`x86_64` targets, expands
/// directly to the plain safe function with zero `unsafe` and zero dispatch overhead.
#[cfg(target_arch = "x86_64")]
macro_rules! x86_kernel {
    (
        $(#[$meta:meta])*
        $vis:vis fn $name:ident $(< $(const $c:ident : $cty:ty),* >)? (
            $($arg:ident : $ty:ty),* $(,)?
        ) $(-> $ret:ty)? $body:block
    ) => {
        #[inline]
        $vis fn $name $(< $(const $c : $cty),* >)? ($($arg : $ty),*) $(-> $ret)? {
            #[inline(always)]
            fn inner $(< $(const $c : $cty),* >)? ($($arg : $ty),*) $(-> $ret)? $body

            #[target_feature(enable = "avx512f,avx512bw")]
            fn avx512 $(< $(const $c : $cty),* >)? ($($arg : $ty),*) $(-> $ret)? {
                inner $(::< $($c),* >)? ($($arg),*)
            }
            #[target_feature(enable = "avx2")]
            fn avx2 $(< $(const $c : $cty),* >)? ($($arg : $ty),*) $(-> $ret)? {
                inner $(::< $($c),* >)? ($($arg),*)
            }
            #[inline(never)]
            fn sse2 $(< $(const $c : $cty),* >)? ($($arg : $ty),*) $(-> $ret)? {
                inner $(::< $($c),* >)? ($($arg),*)
            }

            // SAFETY: `is_x86_feature_detected!` verifies CPU support before calling the
            // matching `#[target_feature]` wrapper; `inner` itself contains zero `unsafe`.
            #[allow(unsafe_code)]
            if std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512f")
            {
                unsafe { avx512 $(::< $($c),* >)? ($($arg),*) }
            } else if std::arch::is_x86_feature_detected!("avx2") {
                unsafe { avx2 $(::< $($c),* >)? ($($arg),*) }
            } else {
                sse2 $(::< $($c),* >)? ($($arg),*)
            }
        }
    };
}

#[cfg(not(target_arch = "x86_64"))]
macro_rules! x86_kernel {
    (
        $(#[$meta:meta])*
        $vis:vis fn $name:ident $(< $(const $c:ident : $cty:ty),* >)? (
            $($arg:ident : $ty:ty),* $(,)?
        ) $(-> $ret:ty)? $body:block
    ) => {
        $(#[$meta])*
        $vis fn $name $(< $(const $c : $cty),* >)? ($($arg : $ty),*) $(-> $ret)? $body
    };
}

pub(crate) use x86_kernel;

/// Pack a 64-byte predicate into a `u64` bitmask.
// Why:
// - On `wasm32`, four 16-byte `u16` loops trigger native `4× i8x16.bitmask` (35–55 insns vs
//   465–485 scalar `extract_lane_u` insns for 32-byte halves).
// - On `x86_64` / `aarch64` / `riscv64`, two 32-byte `u32` loops (`lo | (hi << 32)`) trigger
//   native `vpmovmskb`/`kmovd` (x86_64) and NEON `addp.16b` (aarch64); a single 64-byte `u64`
//   loop falls back to scalar shifts.
// Callers must be `#[inline(never)]` so LLVM SROA does not scalarize `[u8; 64]` loads into
// byte-by-byte `umov`/`vpextrb` chains (4×–5.4× instruction blowup).
#[inline(always)]
fn pack64(chunk: &[u8; 64], pred: impl Fn(u8) -> bool) -> u64 {
    #[cfg(target_arch = "wasm32")]
    {
        #[inline(always)]
        #[allow(clippy::needless_range_loop)]
        fn quarter(g: &[u8; 16], pred: &impl Fn(u8) -> bool) -> u16 {
            let mut m = 0u16;
            for i in 0..16 {
                m |= u16::from(pred(g[i])) << i;
            }
            m
        }
        (quarter(chunk[0..16].try_into().unwrap(), &pred) as u64)
            | ((quarter(chunk[16..32].try_into().unwrap(), &pred) as u64) << 16)
            | ((quarter(chunk[32..48].try_into().unwrap(), &pred) as u64) << 32)
            | ((quarter(chunk[48..64].try_into().unwrap(), &pred) as u64) << 48)
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        #[inline(always)]
        #[allow(clippy::needless_range_loop)]
        fn half(g: &[u8; 32], pred: &impl Fn(u8) -> bool) -> u32 {
            let mut m = 0u32;
            for i in 0..32 {
                m |= u32::from(pred(g[i])) << i;
            }
            m
        }
        let lo = half(chunk[0..32].try_into().unwrap(), &pred) as u64;
        let hi = half(chunk[32..64].try_into().unwrap(), &pred) as u64;
        lo | (hi << 32)
    }
}

x86_kernel! {
    /// Compare 64 bytes against `b`, returning one bit per byte.
    // Why: `#[inline(never)]` prevents LLVM SROA scalarization — see `pack64`.
    #[inline(never)]
    pub(crate) fn eq64_arr(chunk: &[u8; 64], b: u8) -> u64 {
        pack64(chunk, |x| x == b)
    }
}

x86_kernel! {
    /// Range-compare 64 bytes (`b.wrapping_sub(lo) <= span`), returning one bit per byte.
    // Why: `#[inline(never)]` prevents LLVM SROA scalarization — see `pack64`.
    #[inline(never)]
    pub(crate) fn range64_arr(chunk: &[u8; 64], lo: u8, span: u8) -> u64 {
        pack64(chunk, |x| x.wrapping_sub(lo) <= span)
    }
}

x86_kernel! {
    /// ASCII letter predicate (`(b | 0x20).wrapping_sub(b'a') <= 25`), returning one bit per byte.
    // Why: `#[inline(never)]` prevents LLVM SROA scalarization — see `pack64`.
    #[inline(never)]
    pub(crate) fn ascii_letter64_arr(chunk: &[u8; 64]) -> u64 {
        pack64(chunk, |x| (x | 0x20).wrapping_sub(b'a') <= 25)
    }
}

x86_kernel! {
    /// Newline predicate (`b == b'\n' || b == b'\r'`), returning one bit per byte.
    // Why: `#[inline(never)]` (see `pack64`), plus bitwise `|` on `bool`s instead of `||` to avoid
    // short-circuit branches so LLVM emits straight-line SIMD compares.
    #[inline(never)]
    pub(crate) fn nl64_arr(chunk: &[u8; 64]) -> u64 {
        pack64(chunk, |x| (x == b'\n') | (x == b'\r'))
    }
}

x86_kernel! {
    /// Non-whitespace ASCII control predicate (`0x00..=0x08`, `0x0E..=0x1F`, `0x7F`).
    // Why: `#[inline(never)]` (see `pack64`), plus bitwise `&` on `bool`s instead of `&&` to keep
    // the predicate branchless for SIMD auto-vectorization.
    #[inline(never)]
    pub(crate) fn ascii_gap64_arr(chunk: &[u8; 64]) -> u64 {
        pack64(chunk, |b| {
            (b.wrapping_sub(0x20) >= 0x5F) & !(b.wrapping_sub(0x09) <= 4)
        })
    }
}

/// Compare 64 bytes of `text[base..base + 64]` against `b`, returning one bit per byte.
#[inline]
pub(crate) fn eq64(text: &[u8], base: usize, b: u8) -> u64 {
    let chunk: &[u8; 64] = text[base..base + 64].try_into().unwrap();
    eq64_arr(chunk, b)
}

x86_kernel! {
    /// Test whether any byte in a 64-byte array equals `b`.
    // Why: non-short-circuiting `bool` bitwise OR over all 64 lanes avoids early-exit branches and
    // lowers to `umaxv` (aarch64), `vpmovmskb`/`kortestq` (x86_64), and direct `vmv.x.s` (riscv64 RVV,
    // 8–12 insns vs 18 insns for a `u8` `vredor.vs` loop).
    #[inline(always)]
    pub(crate) fn any64_arr(chunk: &[u8; 64], b: u8) -> bool {
        let mut found = false;
        for &x in chunk {
            found |= x == b;
        }
        found
    }
}

/// Test whether any byte in `text[base..base + 64]` equals `b`.
#[inline]
pub(crate) fn any64(text: &[u8], base: usize, b: u8) -> bool {
    let chunk: &[u8; 64] = text[base..base + 64].try_into().unwrap();
    any64_arr(chunk, b)
}

/// Check if all bytes in a fixed-size chunk are ASCII (`< 0x80`).
// Why: non-short-circuiting `non_ascii |= b >= 0x80` lowers to `umaxv.16b` (aarch64) and
// `pmovmskb`/`vpmovmskb` (x86_64) instead of a branching scalar scan.
#[inline(always)]
pub(crate) fn is_all_ascii<const N: usize>(chunk: &[u8; N]) -> bool {
    let mut non_ascii = false;
    for &b in chunk {
        non_ascii |= b >= 0x80;
    }
    !non_ascii
}

x86_kernel! {
    /// Check if all 64 bytes are ASCII (`< 0x80`).
    #[inline(always)]
    pub(crate) fn is_all_ascii64(chunk: &[u8; 64]) -> bool {
        is_all_ascii(chunk)
    }
}

x86_kernel! {
    /// Extract one bit-plane `(cd[i] & bit) != 0` across 64 bytes into a `u64` bitmask.
    // Why: `#[inline(never)]` prevents LLVM SROA scalarization — see `pack64`.
    #[inline(never)]
    fn plane64(cd: &[u8; 64], bit: u8) -> u64 {
        pack64(cd, |x| (x & bit) != 0)
    }
}

/// Propagate UTF-8 lead tags across `CONT` bytes on one 16-byte chunk, carrying `prev_1`/`prev_2`.
// Why: 2-step parallel-prefix doubling (shift 1, then shift 2). Every UTF-8 codepoint has at most
// 3 continuation bytes (`CONT`), so propagating across distance 1 then 2 covers all <=3
// continuations in 2 straight-line SIMD steps (`ext`/`cmeq`/`bsl` on NEON, `palignr`/`pblendvb` on
// x86_64) instead of a serial byte-by-byte carry loop.
#[inline(always)]
fn fill_cont16(raw: &[u8; 16], prev_1: u8, prev_2: u8) -> [u8; 16] {
    let mut s1 = [0u8; 16];
    s1[0] = if raw[0] == CONT { prev_1 } else { raw[0] };
    for i in 1..16 {
        s1[i] = if raw[i] == CONT { raw[i - 1] } else { raw[i] };
    }
    let mut s2 = [0u8; 16];
    s2[0] = if s1[0] == CONT { prev_2 } else { s1[0] };
    s2[1] = if s1[1] == CONT { prev_1 } else { s1[1] };
    for i in 2..16 {
        s2[i] = if s1[i] == CONT { s1[i - 2] } else { s1[i] };
    }
    s2
}

/// Compute optional CJK auxiliary bitstream (`Hiragana/Katakana ∪ Han U+4E00..9FA5`) for a 64B block.
#[inline(always)]
fn build_aux64<const NEED_CJK: bool>(text: &[u8], base: usize, cont: u64, cur_aux: bool) -> u64 {
    if !NEED_CJK {
        return 0;
    }
    let text_chunk: &[u8; 64] = text[base..base + 64].try_into().unwrap();
    // Hiragana/Katakana U+3040..30FF (E3 [81-83] xx) and
    // Han U+4E00..9FA5 (E4 [B8-BF] xx / E5-E8 xx xx / E9 [80-BD] xx / E9 BE [80-A5]).
    let mut aux = 0u64;
    let mut any_e3e9 = false;
    for &x in text_chunk {
        any_e3e9 |= x.wrapping_sub(0xE3) <= 6;
    }
    if any_e3e9 {
        let mut ext = [0u8; 66];
        ext[..64].copy_from_slice(text_chunk);
        let ntext = text.len();
        let off = base + 64;
        if off < ntext {
            ext[64] = text[off];
            if off + 1 < ntext {
                ext[65] = text[off + 1];
            }
        }
        let mut cjk_flags = [0u8; 64];
        // Why: bitwise `&`/`|` on `bool`s prevents short-circuit branches so LLVM auto-vectorizes.
        for i in 0..64 {
            let c0 = ext[i];
            let c1 = ext[i + 1];
            let c2 = ext[i + 2];
            let e3 = (c0 == 0xE3) & (c1.wrapping_sub(0x81) <= 2);
            let e4 = (c0 == 0xE4) & (c1 >= 0xB8);
            let e5e8 = c0.wrapping_sub(0xE5) <= 3;
            let e9 = (c0 == 0xE9) & ((c1 < 0xBE) | ((c1 == 0xBE) & (c2 <= 0xA5)));
            cjk_flags[i] = u8::from(e3 | e4 | e5e8 | e9);
        }
        let mut leads = eq64_arr(&cjk_flags, 1);
        let lim = ntext.saturating_sub(base + 2);
        if lim < 64 {
            leads &= (1u64 << lim) - 1;
        }
        aux = leads | (leads << 1) | (leads << 2);
    }
    if cur_aux {
        aux |= lead_run(cont, !0);
    }
    aux
}

/// Extract the low 4 bit-planes (`p0..p3`) in a single GPR pass over 64 bytes on `aarch64`.
// Why: calling `plane64` 4 times on `aarch64` crosses the NEON->GPR domain 16 times (`umov.h`),
// costing ~20% on Apple M3. Packing 8 bytes at a time via `u64` SWAR multiply-pack
// (`0x0102_0408_1020_4080`) stays purely in GPRs. On `x86_64`, `plane64` emits native
// `pmovmskb`/`vpmovmskb`/`kmovd` which is already optimal.
#[cfg(target_arch = "aarch64")]
#[inline(never)]
fn planes4_lo(cd: &[u8; 64]) -> (u64, u64, u64, u64) {
    const MUL: u64 = 0x0102_0408_1020_4080;
    const M0: u64 = 0x0101_0101_0101_0101;
    let (mut p0, mut p1, mut p2, mut p3) = (0u64, 0u64, 0u64, 0u64);
    for g in 0..8 {
        let w = u64::from_le_bytes(cd[g * 8..g * 8 + 8].try_into().unwrap());
        let s = g * 8;
        p0 |= ((w & M0).wrapping_mul(MUL) >> 56) << s;
        p1 |= (((w >> 1) & M0).wrapping_mul(MUL) >> 56) << s;
        p2 |= (((w >> 2) & M0).wrapping_mul(MUL) >> 56) << s;
        p3 |= (((w >> 3) & M0).wrapping_mul(MUL) >> 56) << s;
    }
    (p0, p1, p2, p3)
}

#[inline(always)]
fn extract_planes(cd: &[u8; 64], mask: u8) -> (u64, u64, u64, u64, u64, u64, u64) {
    let (p0, p1, p2, p3) = {
        #[cfg(target_arch = "aarch64")]
        if mask & 0x0F == 0x0F {
            planes4_lo(cd)
        } else {
            (
                if mask & 0x01 != 0 {
                    plane64(cd, 0x01)
                } else {
                    0
                },
                if mask & 0x02 != 0 {
                    plane64(cd, 0x02)
                } else {
                    0
                },
                if mask & 0x04 != 0 {
                    plane64(cd, 0x04)
                } else {
                    0
                },
                if mask & 0x08 != 0 {
                    plane64(cd, 0x08)
                } else {
                    0
                },
            )
        }
        #[cfg(not(target_arch = "aarch64"))]
        (
            if mask & 0x01 != 0 {
                plane64(cd, 0x01)
            } else {
                0
            },
            if mask & 0x02 != 0 {
                plane64(cd, 0x02)
            } else {
                0
            },
            if mask & 0x04 != 0 {
                plane64(cd, 0x04)
            } else {
                0
            },
            if mask & 0x08 != 0 {
                plane64(cd, 0x08)
            } else {
                0
            },
        )
    };
    (
        p0,
        p1,
        p2,
        p3,
        if mask & 0x10 != 0 {
            plane64(cd, 0x10)
        } else {
            0
        },
        if mask & 0x20 != 0 {
            plane64(cd, 0x20)
        } else {
            0
        },
        if mask & 0x40 != 0 {
            plane64(cd, 0x40)
        } else {
            0
        },
    )
}

/// Extract requested bit-planes from a known all-ASCII 64-byte tag array (zero continuations,
/// zero `NEED_CJK` bytes, skips `any64_arr(CONT)` and `fill_cont16` completely).
#[inline]
pub(crate) fn build64_tags_ascii(tag_chunk: &[u8; 64], mask: u8) -> (TagBlk, Tag) {
    let (p0, p1, p2, p3, p4, p5, p6) = extract_planes(tag_chunk, mask);
    (
        TagBlk {
            cont: 0,
            p0,
            p1,
            p2,
            p3,
            p4,
            p5,
            p6,
            aux: 0,
        },
        Tag::from_raw(tag_chunk[63]),
    )
}

/// LUT-free 64-byte block builder over a 64-byte tag array (slice or stack buffer).
#[inline]
pub(crate) fn build64_tags_arr<const NEED_CJK: bool>(
    text: &[u8],
    base: usize,
    tag_chunk: &[u8; 64],
    mask: u8,
    cur_tag: Tag,
    cur_aux: bool,
) -> (TagBlk, Tag) {
    let (cont, p0, p1, p2, p3, p4, p5, p6, last_tag) = if !any64_arr(tag_chunk, CONT) {
        let (p0, p1, p2, p3, p4, p5, p6) = extract_planes(tag_chunk, mask);
        (0u64, p0, p1, p2, p3, p4, p5, p6, tag_chunk[63])
    } else {
        let mut cd = [0u8; 64];
        let mut prev_1 = cur_tag.to_u8();
        let mut prev_2 = prev_1;
        for k in 0..4 {
            let off = k * 16;
            let raw16: &[u8; 16] = tag_chunk[off..off + 16].try_into().unwrap();
            let filled = fill_cont16(raw16, prev_1, prev_2);
            prev_2 = filled[14];
            prev_1 = filled[15];
            cd[off..off + 16].copy_from_slice(&filled);
        }
        let (p0, p1, p2, p3, p4, p5, p6) = extract_planes(&cd, mask);
        (
            eq64_arr(tag_chunk, CONT),
            p0,
            p1,
            p2,
            p3,
            p4,
            p5,
            p6,
            prev_1,
        )
    };

    let aux = build_aux64::<NEED_CJK>(text, base, cont, cur_aux);
    (
        TagBlk {
            cont,
            p0,
            p1,
            p2,
            p3,
            p4,
            p5,
            p6,
            aux,
        },
        Tag::from_raw(last_tag),
    )
}
