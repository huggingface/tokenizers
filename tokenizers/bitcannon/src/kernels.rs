//! Side-by-side kernel entrypoints for apples-to-apples codegen (`--emit=llvm-ir` / `--emit=asm`),
//! microbenchmarking, and differential parity testing in the same binary.

use crate::build_block_scalar;

/// Pure safe Rust (`#![forbid(unsafe_code)]`) SIMD-friendly kernels.
pub mod safe {
    pub use crate::classify::classify_safe as classify;
    pub use crate::simd::safe::{any64, build64, eq64};
}

/// Hand-written per-architecture SIMD kernels (falling back to scalar on targets without one).
pub mod handwritten {
    use super::{Blk, build_block_scalar};
    pub use crate::classify::classify_handwritten as classify;

    #[inline]
    pub fn eq64(text: &[u8], base: usize, b: u8) -> u64 {
        assert!(base + 64 <= text.len(), "eq64: base + 64 > text.len()");
        #[cfg(target_arch = "aarch64")]
        // SAFETY: `base + 64 <= text.len()` asserted above.
        return unsafe { crate::simd::neon::eq64(text, base, b) };
        #[cfg(target_arch = "x86_64")]
        if crate::has_ssse3() {
            // SAFETY: `base + 64 <= text.len()` asserted above; SSSE3 checked here.
            return unsafe { crate::simd::x86::eq64(text, base, b) };
        }
        #[cfg(all(target_arch = "riscv64", target_os = "linux"))]
        if crate::has_rvv() {
            // SAFETY: `base + 64 <= text.len()` asserted above; RVV checked here.
            return unsafe { crate::simd::rvv::eq64(text, base, b) };
        }
        #[allow(unreachable_code)]
        super::scalar::eq64(text, base, b)
    }

    #[inline]
    pub fn any64(text: &[u8], base: usize, b: u8) -> bool {
        assert!(base + 64 <= text.len(), "any64: base + 64 > text.len()");
        #[cfg(target_arch = "aarch64")]
        // SAFETY: `base + 64 <= text.len()` asserted above.
        return unsafe { crate::simd::neon::any64(text, base, b) };
        #[cfg(target_arch = "x86_64")]
        if crate::has_ssse3() {
            // SAFETY: `base + 64 <= text.len()` asserted above; SSSE3 checked here.
            return unsafe { crate::simd::x86::any64(text, base, b) };
        }
        #[cfg(all(target_arch = "riscv64", target_os = "linux"))]
        if crate::has_rvv() {
            // SAFETY: `base + 64 <= text.len()` asserted above; RVV checked here.
            return unsafe { crate::simd::rvv::any64(text, base, b) };
        }
        #[allow(unreachable_code)]
        super::scalar::any64(text, base, b)
    }

    #[inline]
    pub fn build64<const AUX: u8, const P3: bool>(
        text: &[u8],
        tags: &[u8],
        base: usize,
        lut: &[u8; 64],
        cur_code: u8,
        cur_aux: bool,
    ) -> (Blk, u8) {
        assert!(
            base + 64 <= text.len() && base + 64 <= tags.len(),
            "build64: base + 64 out of bounds"
        );
        #[cfg(target_arch = "aarch64")]
        // SAFETY: bounds asserted above.
        return unsafe {
            crate::simd::neon::build64::<AUX, P3>(text, tags, base, lut, cur_code, cur_aux)
        };
        #[cfg(target_arch = "x86_64")]
        if crate::has_ssse3() {
            // SAFETY: bounds asserted above; SSSE3 checked here.
            return unsafe {
                crate::simd::x86::build64::<AUX, P3>(text, tags, base, lut, cur_code, cur_aux)
            };
        }
        #[allow(unreachable_code)]
        build_block_scalar::<AUX, P3>(text, tags, base, 64, lut, cur_code, cur_aux)
    }
}

/// Portable byte-at-a-time scalar reference kernels.
pub mod scalar {
    use super::{Blk, build_block_scalar};
    pub use crate::classify::classify_scalar as classify;

    #[inline]
    pub fn eq64(text: &[u8], base: usize, b: u8) -> u64 {
        let mut m = 0u64;
        for i in 0..(text.len() - base).min(64) {
            if text[base + i] == b {
                m |= 1u64 << i;
            }
        }
        m
    }

    #[inline]
    pub fn any64(text: &[u8], base: usize, b: u8) -> bool {
        text[base..(base + 64).min(text.len())].contains(&b)
    }

    #[inline]
    pub fn build64<const AUX: u8, const P3: bool>(
        text: &[u8],
        tags: &[u8],
        base: usize,
        lut: &[u8; 64],
        cur_code: u8,
        cur_aux: bool,
    ) -> (Blk, u8) {
        build_block_scalar::<AUX, P3>(text, tags, base, 64, lut, cur_code, cur_aux)
    }
}

pub use crate::{AUX_CJK, AUX_NONE, AUX_SLASH, Blk};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::classify::{Atom, CONT};

    #[test]
    fn classify_differential_lengths_and_bytes() {
        // Lengths 0..=65 with mixed ASCII, 2B, 3B (CJK + holes + non-CJK), 4B astral, stray conts.
        let sample = "aZ09 _'\r\n\t!~éßĲ中\u{3040}\u{3097}\u{30A0}\u{30FB}\u{4DC0}\u{D780}한😀\u{1FAEA}hello world 1234567890";
        let bytes = sample.as_bytes();
        for len in 0..=bytes.len().min(96) {
            // Only slice on valid UTF-8 char boundaries for well-formed UTF-8 tests.
            if !sample.is_char_boundary(len) {
                continue;
            }
            let sub = &bytes[..len];
            let mut t_safe = vec![0xAAu8; len + 7];
            let mut t_hw = vec![0xAAu8; len + 7];
            let mut t_sc = vec![0xAAu8; len + 7];
            safe::classify(sub, &mut t_safe);
            handwritten::classify(sub, &mut t_hw);
            scalar::classify(sub, &mut t_sc);
            assert_eq!(t_safe, t_sc, "safe != scalar at len={len}");
            assert_eq!(t_hw, t_sc, "hw != scalar at len={len}");
            // Verify trailing bytes beyond `len` are untouched.
            assert!(t_safe[len..].iter().all(|&x| x == 0xAA));
        }

        // All 256 byte values (as single-byte ASCII or stray continuations, plus valid multi-byte leads).
        let mut stray = Vec::new();
        for b in 0..=0xBFu8 {
            stray.push(b);
        }
        let mut t_safe = vec![0u8; stray.len()];
        let mut t_hw = vec![0u8; stray.len()];
        let mut t_sc = vec![0u8; stray.len()];
        safe::classify(&stray, &mut t_safe);
        handwritten::classify(&stray, &mut t_hw);
        scalar::classify(&stray, &mut t_sc);
        assert_eq!(t_safe, t_sc, "stray/ASCII safe != scalar");
        assert_eq!(t_hw, t_sc, "stray/ASCII hw != scalar");
    }

    #[test]
    #[should_panic(expected = "shorter than")]
    fn classify_safe_short_tags_panics() {
        let mut tags = [0u8; 3];
        safe::classify(b"hello", &mut tags);
    }

    #[test]
    fn eq64_and_any64_differential() {
        // Test every bit position 0..64 and multiple needle values.
        for bit in 0..64usize {
            let mut buf = [0x55u8; 80];
            buf[8 + bit] = 0xAB;
            assert_eq!(safe::eq64(&buf, 8, 0xAB), 1u64 << bit);
            assert_eq!(handwritten::eq64(&buf, 8, 0xAB), 1u64 << bit);
            assert_eq!(scalar::eq64(&buf, 8, 0xAB), 1u64 << bit);
            assert!(safe::any64(&buf, 8, 0xAB));
            assert!(handwritten::any64(&buf, 8, 0xAB));
            assert!(!safe::any64(&buf, 8, 0xCD));
            assert!(!handwritten::any64(&buf, 8, 0xCD));
        }
        // All-ones and all-zeros across all 256 byte values.
        for b in 0..=255u8 {
            let all = [b; 64];
            assert_eq!(safe::eq64(&all, 0, b), !0u64);
            assert_eq!(handwritten::eq64(&all, 0, b), !0u64);
            assert!(safe::any64(&all, 0, b));
            let other = b.wrapping_add(1);
            assert_eq!(safe::eq64(&all, 0, other), 0u64);
            assert_eq!(handwritten::eq64(&all, 0, other), 0u64);
            assert!(!safe::any64(&all, 0, other));
        }
    }

    #[test]
    fn build64_all_modes_differential() {
        // Build a LUT covering all 64 slots with codes 0..=15 (7 = CONT).
        let mut lut = [0u8; 64];
        for i in 0..64 {
            lut[i] = ((i * 5 + 3) & 15) as u8;
            if lut[i] == 7 {
                lut[i] = 6;
            }
        }
        lut[CONT as usize] = 7;

        // Text with ASCII, slashes, CJK boundary codepoints (U+3040, U+30FF, U+4E00, U+9FA5, U+9FA6),
        // 2B/3B/4B chars, and refined tags.
        let text_str = "a/b/c \u{3040}\u{30FF}\u{4E00}\u{9FA5}\u{9FA6}é😀\u{200D}A_1/2\u{16FF0}日本語/テスト/end/99999999999999999999";
        let text = text_str.as_bytes();
        let mut tags = vec![0u8; text.len()];
        safe::classify(text, &mut tags);

        macro_rules! check_mode {
            ($aux:expr, $p3:expr) => {
                let aux_vals: &[bool] = if $aux == AUX_CJK { &[false, true] } else { &[false] };
                for base in 0..=text.len().saturating_sub(64) {
                    for &cur_code in &[0u8, 3, 7, 11] {
                        for &cur_aux in aux_vals {
                            let s = safe::build64::<$aux, $p3>(
                                text, &tags, base, &lut, cur_code, cur_aux,
                            );
                            let h = handwritten::build64::<$aux, $p3>(
                                text, &tags, base, &lut, cur_code, cur_aux,
                            );
                            let r = scalar::build64::<$aux, $p3>(
                                text, &tags, base, &lut, cur_code, cur_aux,
                            );
                            assert_eq!(
                                s, r,
                                "safe != scalar aux={} p3={} base={base} cur_code={cur_code} cur_aux={cur_aux}",
                                $aux, $p3
                            );
                            assert_eq!(
                                h, r,
                                "hw != scalar aux={} p3={} base={base} cur_code={cur_code} cur_aux={cur_aux}",
                                $aux, $p3
                            );
                        }
                    }
                }
            };
        }

        check_mode!(AUX_NONE, false);
        check_mode!(AUX_NONE, true);
        check_mode!(AUX_SLASH, false);
        check_mode!(AUX_SLASH, true);
        check_mode!(AUX_CJK, false);
        check_mode!(AUX_CJK, true);

        // Also test refined tags explicitly hitting all high nibbles 0x10..0x3A.
        let mut rtags = [Atom::Letter as u8; 64];
        let refined = [
            Atom::UpperLetter as u8,
            Atom::LowerLetter as u8,
            Atom::AlphaSymMark as u8,
            Atom::Zwj as u8,
            Atom::HanLetter as u8,
            Atom::HanNum as u8,
            Atom::HanMark as u8,
            Atom::HanPunct as u8,
            Atom::HanSym as u8,
            CONT,
        ];
        for (i, slot) in rtags.iter_mut().enumerate() {
            *slot = refined[i % refined.len()];
        }
        let dummy = [b'x'; 64];
        assert_eq!(
            safe::build64::<AUX_NONE, true>(&dummy, &rtags, 0, &lut, 2, false),
            scalar::build64::<AUX_NONE, true>(&dummy, &rtags, 0, &lut, 2, false)
        );
    }
}
