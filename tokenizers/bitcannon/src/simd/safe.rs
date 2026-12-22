#![forbid(unsafe_code)]

//! Pure safe Rust 64-byte SIMD-friendly kernels (`eq64`, `any64`, `build64`).
//!
//! Byte-exact with `simd::neon`, `simd::x86`, `simd::rvv`, and `build_block_scalar`.
//! Uses empirically verified LLVM auto-vectorization idioms:
//! - Two 32-byte `u32` bitmask packing loops (`(lo as u64) | ((hi as u64) << 32)`) so LLVM emits
//!   native `pmovmskb` / `vpmovmskb` / `kmovd` / NEON `addp` folds instead of scalar 64-bit shifts.
//! - `#[inline(never)]` on `plane64`, `eq64_arr`, and `pack_mask32` to prevent LLVM SROA from
//!   scalarizing `[u8; 64]` bit-plane extractions into byte-by-byte `umov`/`vpextrb` chains
//!   (3.8×–5.4× instruction reduction across aarch64, SSE2, AVX2, AVX-512).
//! - Fast-path skipping `fill_cont16` + `cont` extraction when `any64_arr(&raw, 7)` is false
//!   (>95% of ASCII/Latin/code blocks).
//! - Non-short-circuiting bitwise `&`/`|` on `bool`s for CJK range predicates.

use crate::{AUX_NONE, AUX_SLASH, Blk, CONT, TagBlk, lead_run};

/// Compare 64 bytes against `b`, returning one bit per byte via two 32-byte `u32` helpers.
///
/// Splitting into a 32-byte `&[u8; 32]` helper prevents LLVM's `opt-level=3` FullLoopUnroll from
/// scalarizing `for i in 0..32` into 64 `ldrb+cmp+csel` ops, and `#[inline(never)]` prevents
/// caller-side SROA when called from `build64`, fused ASCII fast-paths, or `literal::Matches::next`.
#[inline(never)]
pub(crate) fn eq64_arr(chunk: &[u8; 64], b: u8) -> u64 {
    fn half(g: &[u8; 32], b: u8) -> u32 {
        let mut m = 0u32;
        for i in 0..32 {
            m |= u32::from(g[i] == b) << i;
        }
        m
    }
    let lo = half(chunk[0..32].try_into().unwrap(), b) as u64;
    let hi = half(chunk[32..64].try_into().unwrap(), b) as u64;
    lo | (hi << 32)
}

/// Range predicate `(chunk[i].wrapping_sub(lo) <= span)` packed into a `u64` bitmask.
/// Kept `#[inline(never)]` so fused ASCII block builders do not trigger LLVM SROA scalarization.
#[inline(never)]
pub(crate) fn range64_arr(chunk: &[u8; 64], lo: u8, span: u8) -> u64 {
    fn half(g: &[u8; 32], lo: u8, span: u8) -> u32 {
        let mut m = 0u32;
        for i in 0..32 {
            m |= u32::from(g[i].wrapping_sub(lo) <= span) << i;
        }
        m
    }
    let l = half(chunk[0..32].try_into().unwrap(), lo, span) as u64;
    let h = half(chunk[32..64].try_into().unwrap(), lo, span) as u64;
    l | (h << 32)
}

/// ASCII letter predicate `[A-Za-z]` packed into a `u64` bitmask. Kept `#[inline(never)]`.
#[inline(never)]
pub(crate) fn ascii_letter64_arr(chunk: &[u8; 64]) -> u64 {
    fn half(g: &[u8; 32]) -> u32 {
        let mut m = 0u32;
        for i in 0..32 {
            m |= u32::from((g[i] | 0x20).wrapping_sub(b'a') <= 25) << i;
        }
        m
    }
    let l = half(chunk[0..32].try_into().unwrap()) as u64;
    let h = half(chunk[32..64].try_into().unwrap()) as u64;
    l | (h << 32)
}

/// ASCII newline predicate `b'\n' | b'\r'` packed into a `u64` bitmask. Kept `#[inline(never)]`.
#[inline(never)]
pub(crate) fn nl64_arr(chunk: &[u8; 64]) -> u64 {
    fn half(g: &[u8; 32]) -> u32 {
        let mut m = 0u32;
        for i in 0..32 {
            m |= u32::from((g[i] == b'\n') | (g[i] == b'\r')) << i;
        }
        m
    }
    let l = half(chunk[0..32].try_into().unwrap()) as u64;
    let h = half(chunk[32..64].try_into().unwrap()) as u64;
    l | (h << 32)
}

/// Check if all 64 bytes are ASCII (`< 0x80`). Non-short-circuiting SIMD reduction.
#[inline(always)]
pub(crate) fn is_all_ascii64(chunk: &[u8; 64]) -> bool {
    let mut non_ascii = false;
    for &b in chunk {
        non_ascii |= b >= 0x80;
    }
    !non_ascii
}

/// Compare 64 bytes of `text[base..base + 64]` against `b`, returning one bit per byte.
#[inline]
pub fn eq64(text: &[u8], base: usize, b: u8) -> u64 {
    let chunk: &[u8; 64] = text[base..base + 64].try_into().unwrap();
    eq64_arr(chunk, b)
}

/// Test whether any byte in a 64-byte array equals `b` (non-short-circuiting SIMD reduction).
#[inline(always)]
fn any64_arr(chunk: &[u8; 64], b: u8) -> bool {
    let mut found = 0u8;
    for &x in chunk {
        found |= u8::from(x == b);
    }
    found != 0
}

/// Test whether any byte in `text[base..base + 64]` equals `b`.
///
/// Non-short-circuiting bitwise OR over all 64 lanes so LLVM lowers it to 4×16B NEON `cmeq`+`umaxv`,
/// 4×16B SSE2 `pcmpeqb`+`pmovmskb`, 2×32B AVX2 `vpcmpeqb`+`vpmovmskb`, or 1×64B AVX-512 `kortestq`.
#[inline]
pub fn any64(text: &[u8], base: usize, b: u8) -> bool {
    let chunk: &[u8; 64] = text[base..base + 64].try_into().unwrap();
    any64_arr(chunk, b)
}

/// Extract one bit-plane `(cd[i] & bit) != 0` across 64 bytes into a `u64` bitmask using two
/// 32-byte `&[u8; 32]` helpers.
///
/// Splitting into `half(&[u8; 32], u8) -> u32` + `#[inline(never)]` guarantees clean SIMD lowering
/// even at `cargo --release` (`opt-level=3`, `lto=fat`) instead of FullLoopUnroll scalarization.
#[inline(never)]
fn plane64(cd: &[u8; 64], bit: u8) -> u64 {
    fn half(g: &[u8; 32], bit: u8) -> u32 {
        let mut m = 0u32;
        for i in 0..32 {
            m |= u32::from((g[i] & bit) != 0) << i;
        }
        m
    }
    let lo = half(cd[0..32].try_into().unwrap(), bit) as u64;
    let hi = half(cd[32..64].try_into().unwrap(), bit) as u64;
    lo | (hi << 32)
}

/// 2-step parallel-prefix continuation fill on one 16-byte chunk, carrying `prev_1`/`prev_2`
/// (the previous chunk's final 2 bytes, or `[cur_code; 2]`). Auto-vectorizes to `vext`+`vbsl` on
/// NEON and `vpslldq`+`vpblendvb` on x86.
#[inline(always)]
fn fill_cont16_val<const SENTINEL: u8>(raw: &[u8; 16], prev_1: u8, prev_2: u8) -> [u8; 16] {
    let mut s1 = [0u8; 16];
    s1[0] = if raw[0] == SENTINEL { prev_1 } else { raw[0] };
    for i in 1..16 {
        s1[i] = if raw[i] == SENTINEL {
            raw[i - 1]
        } else {
            raw[i]
        };
    }
    let mut s2 = [0u8; 16];
    s2[0] = if s1[0] == SENTINEL { prev_2 } else { s1[0] };
    s2[1] = if s1[1] == SENTINEL { prev_1 } else { s1[1] };
    for i in 2..16 {
        s2[i] = if s1[i] == SENTINEL { s1[i - 2] } else { s1[i] };
    }
    s2
}

#[inline(always)]
fn fill_cont16(raw: &[u8; 16], prev_1: u8, prev_2: u8) -> [u8; 16] {
    fill_cont16_val::<7>(raw, prev_1, prev_2)
}

/// Compute optional `aux` bitstream for a 64-byte block (`AUX_SLASH` or `AUX_CJK`).
#[inline(always)]
fn build_aux64<const AUX: u8>(text: &[u8], base: usize, cont: u64, cur_aux: bool) -> u64 {
    if AUX == AUX_NONE {
        return 0;
    }
    let text_chunk: &[u8; 64] = text[base..base + 64].try_into().unwrap();
    if AUX == AUX_SLASH {
        return eq64_arr(text_chunk, b'/');
    }
    // AUX == AUX_CJK: Hiragana/Katakana U+3040..30FF (E3 [81-83] xx) and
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

/// LUT-free 64-byte block builder: reads bit-planes directly from `tags[base..base+64]` using the
/// lossless `0 | HAN | WORD | NUMERIC | lo4` tag encoding.
///
/// `MASK` selects which bit-planes to extract (bit `k` enables `plane64(src, 1 << k)`), so unused
/// planes constant-fold away completely. On pure-ASCII / no-continuation blocks (`!any64_arr(CONT)`),
/// `fill_cont16` and `cont` extraction are skipped completely and `plane64` reads directly from `tags`.
#[inline]
pub(crate) fn build64_tags<const AUX: u8>(
    text: &[u8],
    tags: &[u8],
    base: usize,
    mask: u8,
    cur_tag: u8,
    cur_aux: bool,
) -> (TagBlk, u8) {
    let tag_chunk: &[u8; 64] = tags[base..base + 64].try_into().unwrap();
    build64_tags_arr::<AUX>(text, base, tag_chunk, mask, cur_tag, cur_aux)
}

#[inline]
pub(crate) fn build64_tags_arr<const AUX: u8>(
    text: &[u8],
    base: usize,
    tag_chunk: &[u8; 64],
    mask: u8,
    cur_tag: u8,
    cur_aux: bool,
) -> (TagBlk, u8) {

    let (cont, p0, p1, p2, p3, p4, p5, p6, last_tag) = if !any64_arr(tag_chunk, CONT) {
        (
            0u64,
            if mask & 0x01 != 0 { plane64(tag_chunk, 0x01) } else { 0 },
            if mask & 0x02 != 0 { plane64(tag_chunk, 0x02) } else { 0 },
            if mask & 0x04 != 0 { plane64(tag_chunk, 0x04) } else { 0 },
            if mask & 0x08 != 0 { plane64(tag_chunk, 0x08) } else { 0 },
            if mask & 0x10 != 0 { plane64(tag_chunk, 0x10) } else { 0 },
            if mask & 0x20 != 0 { plane64(tag_chunk, 0x20) } else { 0 },
            if mask & 0x40 != 0 { plane64(tag_chunk, 0x40) } else { 0 },
            tag_chunk[63],
        )
    } else {
        let mut cd = [0u8; 64];
        let mut prev_1 = cur_tag;
        let mut prev_2 = cur_tag;
        for k in 0..4 {
            let off = k * 16;
            let raw16: &[u8; 16] = tag_chunk[off..off + 16].try_into().unwrap();
            let filled = fill_cont16_val::<CONT>(raw16, prev_1, prev_2);
            prev_2 = filled[14];
            prev_1 = filled[15];
            cd[off..off + 16].copy_from_slice(&filled);
        }
        (
            eq64_arr(tag_chunk, CONT),
            if mask & 0x01 != 0 { plane64(&cd, 0x01) } else { 0 },
            if mask & 0x02 != 0 { plane64(&cd, 0x02) } else { 0 },
            if mask & 0x04 != 0 { plane64(&cd, 0x04) } else { 0 },
            if mask & 0x08 != 0 { plane64(&cd, 0x08) } else { 0 },
            if mask & 0x10 != 0 { plane64(&cd, 0x10) } else { 0 },
            if mask & 0x20 != 0 { plane64(&cd, 0x20) } else { 0 },
            if mask & 0x40 != 0 { plane64(&cd, 0x40) } else { 0 },
            prev_1,
        )
    };

    let aux = build_aux64::<AUX>(text, base, cont, cur_aux);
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
        last_tag,
    )
}

/// Build one full 64-byte block: map tags through `lut`, parallel-prefix-fill continuation lanes
/// (skipped when no continuations are present), extract bit-planes `cont`/`p0`/`p1`/`p2` (and
/// `p3` when `P3`), and compute optional `aux`.
#[inline]
pub fn build64<const AUX: u8, const P3: bool>(
    text: &[u8],
    tags: &[u8],
    base: usize,
    lut: &[u8; 64],
    cur_code: u8,
    cur_aux: bool,
) -> (Blk, u8) {
    build64_p::<AUX, true, P3>(text, tags, base, lut, cur_code, cur_aux)
}

#[inline]
pub(crate) fn build64_p<const AUX: u8, const P2: bool, const P3: bool>(
    text: &[u8],
    tags: &[u8],
    base: usize,
    lut: &[u8; 64],
    cur_code: u8,
    cur_aux: bool,
) -> (Blk, u8) {
    let tag_chunk: &[u8; 64] = tags[base..base + 64].try_into().unwrap();

    // 1. LUT lookup: map tag -> dense code (`& 63` eliminates bounds checks; `from_fn` avoids
    //    redundant 64-byte zero-initialization).
    let raw: [u8; 64] = core::array::from_fn(|i| lut[(tag_chunk[i] & 63) as usize]);

    // 2. Continuation fill + bit-plane extraction.
    //    Fast-path when no continuation bytes exist in this block (95%+ of ASCII/code blocks):
    //    skips `cd` allocation/init, 4× `fill_cont16`, and `cont` bitmask extraction.
    let (cont, p0, p1, p2, p3, last_code) = if !any64_arr(&raw, 7) {
        (
            0u64,
            plane64(&raw, 1),
            plane64(&raw, 2),
            if P2 { plane64(&raw, 4) } else { 0 },
            if P3 { plane64(&raw, 8) } else { 0 },
            raw[63],
        )
    } else {
        let mut cd = [0u8; 64];
        let mut prev_1 = cur_code;
        let mut prev_2 = cur_code;
        for k in 0..4 {
            let off = k * 16;
            let raw16: &[u8; 16] = raw[off..off + 16].try_into().unwrap();
            let filled = fill_cont16(raw16, prev_1, prev_2);
            prev_2 = filled[14];
            prev_1 = filled[15];
            cd[off..off + 16].copy_from_slice(&filled);
        }
        (
            eq64_arr(&raw, 7),
            plane64(&cd, 1),
            plane64(&cd, 2),
            if P2 { plane64(&cd, 4) } else { 0 },
            if P3 { plane64(&cd, 8) } else { 0 },
            prev_1,
        )
    };

    let mut b = Blk {
        cont,
        p0,
        p1,
        p2,
        p3,
        aux: 0,
    };

    if AUX == AUX_NONE {
        return (b, last_code);
    }

    let text_chunk: &[u8; 64] = text[base..base + 64].try_into().unwrap();

    if AUX == AUX_SLASH {
        b.aux = eq64_arr(text_chunk, b'/');
        return (b, last_code);
    }

    // AUX == AUX_CJK: Hiragana/Katakana U+3040..30FF (E3 [81-83] xx) and
    // Han U+4E00..9FA5 (E4 [B8-BF] xx / E5-E8 xx xx / E9 [80-BD] xx / E9 BE [80-A5]).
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
        b.aux = leads | (leads << 1) | (leads << 2);
    }

    if cur_aux {
        b.aux |= lead_run(b.cont, !0);
    }
    (b, last_code)
}
