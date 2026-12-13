//! Explicit AVX2 block kernels, for the two operations no portable Rust becomes: the 64-way
//! byte → bit gather (`vpmovmskb`) and the tag → code table lookup (`vpshufb`). Everything else
//! — continuation fill, the aux streams' logic, the scalar tail — is shared with the portable
//! kernels in [`super`], which stay the fallback and the reference these are tested against.
//!
//! Still no `unsafe` *in* the kernels: since Rust 1.87 the `core::arch` intrinsics are safe to
//! call from a `#[target_feature]` function that enables them. Only the pointer-based loads and
//! stores are not, so [`load32`] builds each vector from four `u64`s, which LLVM folds back into
//! one `vmovdqu`. What stays `unsafe` is entering a `#[target_feature]` function from code
//! compiled without it: each wrapper below does that once, and takes an [`isa::V3`](V3) token,
//! which only exists once detection has seen AVX2 on this CPU.
use super::block;
use crate::isa::V3;
use crate::{Blk, Lut};
use core::arch::x86_64::*;

/// 32 bytes of a block, as one vector: four little-endian `u64`s, folded into a single load.
#[target_feature(enable = "avx2")]
#[inline]
fn load32<const N: usize>(c: &[u8; N], at: usize) -> __m256i {
    let q = |i: usize| i64::from_le_bytes(c[at + 8 * i..at + 8 * i + 8].try_into().unwrap());
    _mm256_setr_epi64x(q(0), q(1), q(2), q(3))
}

/// The high bit of each byte of two vectors, as one bitmap.
#[target_feature(enable = "avx2")]
#[inline]
fn movemask64(lo: __m256i, hi: __m256i) -> u64 {
    u64::from(_mm256_movemask_epi8(lo) as u32) | u64::from(_mm256_movemask_epi8(hi) as u32) << 32
}

#[target_feature(enable = "avx2")]
#[inline]
fn eq_mask(c: &[u8; 64], b: u8) -> u64 {
    let n = _mm256_set1_epi8(b as i8);
    movemask64(
        _mm256_cmpeq_epi8(load32(c, 0), n),
        _mm256_cmpeq_epi8(load32(c, 32), n),
    )
}

/// `x <= k`, unsigned (AVX2 has no unsigned byte compare).
#[target_feature(enable = "avx2")]
#[inline]
fn le(x: __m256i, k: u8) -> __m256i {
    _mm256_cmpeq_epi8(_mm256_min_epu8(x, _mm256_set1_epi8(k as i8)), x)
}

/// [`super::cjk_bits_portable`]: deepseek's CJK range test at each of the 64 leads of the window.
#[target_feature(enable = "avx2")]
#[inline]
fn cjk_bits(w: &[u8; 66]) -> u64 {
    let half = |at: usize| {
        let (b0, b1, b2) = (load32(w, at), load32(w, at + 1), load32(w, at + 2));
        let is = |x: __m256i, k: u8| _mm256_cmpeq_epi8(x, _mm256_set1_epi8(k as i8));
        let minus = |x: __m256i, k: u8| _mm256_sub_epi8(x, _mm256_set1_epi8(k as i8));
        let kana = _mm256_and_si256(is(b0, 0xE3), le(minus(b1, 0x81), 2));
        let e4 = _mm256_andnot_si256(le(b1, 0xB7), is(b0, 0xE4));
        let mid = le(minus(b0, 0xE5), 3);
        let e9 = _mm256_and_si256(
            is(b0, 0xE9),
            _mm256_or_si256(le(b1, 0xBD), _mm256_and_si256(is(b1, 0xBE), le(b2, 0xA5))),
        );
        _mm256_or_si256(_mm256_or_si256(kana, e4), _mm256_or_si256(mid, e9))
    };
    movemask64(half(0), half(32))
}

/// Bit-planes 0..=3 of `lut.code[tag & 63]` for every tag of the block: the portable kernel's
/// wide-LUT loop, done as four `vpshufb` and one shift + `vpmovmskb` per plane.
///
/// `vpshufb` reads only the low nibble of an index, and yields 0 when its bit 7 is set. With
/// quarter `j` of the table at `T_j`, index `x + 0x70 - 16j` is valid exactly when
/// `x < 16(j + 1)`, so XOR-ing the lookups of `T_j ^ T_{j+1}` (and of `T_3`) telescopes to
/// `T_k` for `x` in quarter `k`. That is 4 shuffles, 4 adds and 3 XORs, every one a single
/// µop on any vector port, where picking quarters with `vpblendvb` costs 2-3 µops a blend on
/// Intel.
#[target_feature(enable = "avx2")]
#[inline]
fn planes(t: &[u8; 64], code: &[u8; 64]) -> [u64; 4] {
    // each 16-entry quarter, broadcast to both 128-bit halves (`vpshufb` indexes within a half)
    let quarter = |k: usize| {
        let q = |i: usize| {
            i64::from_le_bytes(code[16 * k + 8 * i..16 * k + 8 * i + 8].try_into().unwrap())
        };
        _mm256_setr_epi64x(q(0), q(1), q(0), q(1))
    };
    let (q0, q1, q2, q3) = (quarter(0), quarter(1), quarter(2), quarter(3));
    let d = [
        _mm256_xor_si256(q0, q1),
        _mm256_xor_si256(q1, q2),
        _mm256_xor_si256(q2, q3),
        q3,
    ];
    let codes = |at: usize| {
        let x = _mm256_and_si256(load32(t, at), _mm256_set1_epi8(0x3F));
        let look = |j: usize| {
            let idx = _mm256_add_epi8(x, _mm256_set1_epi8((0x70 - 16 * j) as i8));
            _mm256_shuffle_epi8(d[j], idx)
        };
        _mm256_xor_si256(
            _mm256_xor_si256(look(0), look(1)),
            _mm256_xor_si256(look(2), look(3)),
        )
    };
    let (a, b) = (codes(0), codes(32));
    // Shifting 16-bit lanes left by `7 - k` puts bit `k` of the low byte at bit 7 and bit `k` of
    // the high byte at bit 15: exactly the two bits `vpmovmskb` reads.
    macro_rules! plane {
        ($s:literal) => {
            movemask64(_mm256_slli_epi16::<$s>(a), _mm256_slli_epi16::<$s>(b))
        };
    }
    [plane!(7), plane!(6), plane!(5), plane!(4)]
}

/// [`super::eq64_portable`], with AVX2.
#[inline(always)]
pub(crate) fn eq64(_: V3, text: &[u8], base: usize, b: u8) -> u64 {
    let c = block(text, base);
    // SAFETY: the `V3` token exists only once AVX2 was detected on this CPU.
    #[allow(unsafe_code)]
    unsafe {
        eq_mask(c, b)
    }
}

/// [`super::build64_portable`], with the plane extraction, the `/` stream and the CJK test in
/// AVX2.
#[inline(always)]
pub(crate) fn build64<const AUX: u8, const P3: bool>(
    v: V3,
    text: &[u8],
    tags: &[u8],
    base: usize,
    lut: &Lut,
    cur_code: u8,
    cur_aux: bool,
) -> (Blk, u8) {
    // SAFETY: the `V3` token exists only once AVX2 was detected on this CPU.
    #[allow(unsafe_code)]
    let r = unsafe { planes(block(tags, base), &lut.code) };
    super::finish::<AUX, P3>(
        text,
        base,
        r,
        cur_code,
        cur_aux,
        || eq64(v, text, base, b'/'),
        // SAFETY: as above.
        #[allow(unsafe_code)]
        |w| unsafe { cjk_bits(w) },
    )
}
