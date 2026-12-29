//! Pure safe Rust 64-byte SIMD-friendly kernels (`eq64`, `any64`, `build64_tags_arr`).
//!
//! Auto-vectorizes cleanly across aarch64 NEON, x86_64 SSE2/AVX2/AVX-512, wasm32 SIMD128, and
//! riscv64 RVV using empirically verified LLVM idioms:
//! - Two 32-byte `u32` packing loops (`(low_half as u64) | ((high_half as u64) << 32)`) so LLVM
//!   emits native `pmovmskb`/`vpmovmskb`/`kmovd` (x86_64) or NEON `addp.16b` (aarch64) instead of
//!   scalar shifts.
//! - `#[inline(never)]` on 64-byte packers to prevent LLVM SROA from scalarizing `[u8; 64]`
//!   loads/extractions into byte-by-byte scalar chains (4×–5.4× instruction blowup).
//! - Non-short-circuiting bitwise reductions and `aarch64` `u64` SWAR 4-plane multiply-pack.

use crate::classify::{CONT, Tag};
use crate::{TagPlanes, lead_run};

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
// - On `x86_64` / `aarch64` / `riscv64`, two 32-byte `u32` loops (`low_half | (high_half << 32)`)
//   trigger native `vpmovmskb`/`kmovd` (x86_64) and NEON `addp.16b` (aarch64); a single 64-byte
//   `u64` loop falls back to scalar shifts.
// Callers must be `#[inline(never)]` so LLVM SROA does not scalarize `[u8; 64]` loads into
// byte-by-byte `umov`/`vpextrb` chains (4×–5.4× instruction blowup).
#[inline(always)]
fn pack64(chunk: &[u8; 64], pred: impl Fn(u8) -> bool) -> u64 {
    #[cfg(target_arch = "wasm32")]
    {
        #[inline(always)]
        #[allow(clippy::needless_range_loop)]
        fn quarter(subchunk: &[u8; 16], pred: &impl Fn(u8) -> bool) -> u16 {
            let mut mask = 0u16;
            for lane in 0..16 {
                mask |= u16::from(pred(subchunk[lane])) << lane;
            }
            mask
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
        fn half(subchunk: &[u8; 32], pred: &impl Fn(u8) -> bool) -> u32 {
            let mut mask = 0u32;
            for lane in 0..32 {
                mask |= u32::from(pred(subchunk[lane])) << lane;
            }
            mask
        }
        let low_half = half(chunk[0..32].try_into().unwrap(), &pred) as u64;
        let high_half = half(chunk[32..64].try_into().unwrap(), &pred) as u64;
        low_half | (high_half << 32)
    }
}

x86_kernel! {
    /// Compare 64 bytes against `needle`, returning one bit per byte.
    // Why: `#[inline(never)]` prevents LLVM SROA scalarization — see `pack64`.
    #[inline(never)]
    pub(crate) fn eq64_arr(chunk: &[u8; 64], needle: u8) -> u64 {
        pack64(chunk, |byte| byte == needle)
    }
}

x86_kernel! {
    /// Range-compare 64 bytes (`byte.wrapping_sub(min_byte) <= range_len`), returning one bit per byte.
    // Why: `#[inline(never)]` prevents LLVM SROA scalarization — see `pack64`.
    #[inline(never)]
    pub(crate) fn range64_arr(chunk: &[u8; 64], min_byte: u8, range_len: u8) -> u64 {
        pack64(chunk, |byte| byte.wrapping_sub(min_byte) <= range_len)
    }
}

x86_kernel! {
    /// ASCII letter predicate (`(byte | 0x20).wrapping_sub(b'a') <= 25`), returning one bit per byte.
    // Why: `#[inline(never)]` prevents LLVM SROA scalarization — see `pack64`.
    #[inline(never)]
    pub(crate) fn ascii_letter64_arr(chunk: &[u8; 64]) -> u64 {
        pack64(chunk, |byte| (byte | 0x20).wrapping_sub(b'a') <= 25)
    }
}

x86_kernel! {
    /// Newline predicate (`byte == b'\n' || byte == b'\r'`), returning one bit per byte.
    // Why: `#[inline(never)]` (see `pack64`), plus bitwise `|` on `bool`s instead of `||` to avoid
    // short-circuit branches so LLVM emits straight-line SIMD compares.
    #[inline(never)]
    pub(crate) fn nl64_arr(chunk: &[u8; 64]) -> u64 {
        pack64(chunk, |byte| (byte == b'\n') | (byte == b'\r'))
    }
}

x86_kernel! {
    /// Non-whitespace ASCII control predicate (`0x00..=0x08`, `0x0E..=0x1F`, `0x7F`).
    // Why: `#[inline(never)]` (see `pack64`), plus bitwise `&` on `bool`s instead of `&&` to keep
    // the predicate branchless for SIMD auto-vectorization.
    #[inline(never)]
    pub(crate) fn ascii_gap64_arr(chunk: &[u8; 64]) -> u64 {
        pack64(chunk, |byte| {
            (byte.wrapping_sub(0x20) >= 0x5F) & !(byte.wrapping_sub(0x09) <= 4)
        })
    }
}

/// Compare 64 bytes of `text[block_start..block_start + 64]` against `needle`.
#[inline]
pub(crate) fn eq64(text: &[u8], block_start: usize, needle: u8) -> u64 {
    let chunk: &[u8; 64] = text[block_start..block_start + 64].try_into().unwrap();
    eq64_arr(chunk, needle)
}

x86_kernel! {
    /// Test whether any byte in a 64-byte array equals `needle`.
    // Why: non-short-circuiting `bool` bitwise OR over all 64 lanes avoids early-exit branches and
    // lowers to `umaxv` (aarch64), `vpmovmskb`/`kortestq` (x86_64), and direct `vmv.x.s` (riscv64 RVV,
    // 8–12 insns vs 18 insns for a `u8` `vredor.vs` loop).
    #[inline(always)]
    pub(crate) fn any64_arr(chunk: &[u8; 64], needle: u8) -> bool {
        let mut found = false;
        for &byte in chunk {
            found |= byte == needle;
        }
        found
    }
}

/// Test whether any byte in `text[block_start..block_start + 64]` equals `needle`.
#[inline]
pub(crate) fn any64(text: &[u8], block_start: usize, needle: u8) -> bool {
    let chunk: &[u8; 64] = text[block_start..block_start + 64].try_into().unwrap();
    any64_arr(chunk, needle)
}

/// Check if all bytes in a fixed-size chunk are ASCII (`< 0x80`).
// Why: non-short-circuiting `non_ascii |= byte >= 0x80` lowers to `umaxv.16b` (aarch64) and
// `pmovmskb`/`vpmovmskb` (x86_64) instead of a branching scalar scan.
#[inline(always)]
pub(crate) fn is_all_ascii<const N: usize>(chunk: &[u8; N]) -> bool {
    let mut non_ascii = false;
    for &byte in chunk {
        non_ascii |= byte >= 0x80;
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
    /// Extract one bit-plane `(tags[lane] & bit_mask) != 0` across 64 bytes into a `u64` bitmask.
    // Why: `#[inline(never)]` prevents LLVM SROA scalarization — see `pack64`.
    #[inline(never)]
    fn plane64(tags: &[u8; 64], bit_mask: u8) -> u64 {
        pack64(tags, |byte| (byte & bit_mask) != 0)
    }
}

/// Propagate UTF-8 lead tags across `CONT` bytes on one 16-byte chunk, carrying `prev_byte1`/`prev_byte2`.
// Why: 2-step parallel-prefix doubling (shift 1, then shift 2). Every UTF-8 codepoint has at most
// 3 continuation bytes (`CONT`), so propagating across distance 1 then 2 covers all <=3
// continuations in 2 straight-line SIMD steps (`ext`/`cmeq`/`bsl` on NEON, `palignr`/`pblendvb` on
// x86_64) instead of a serial byte-by-byte carry loop.
#[inline(always)]
fn fill_cont16(tags: &[u8; 16], prev_byte1: u8, prev_byte2: u8) -> [u8; 16] {
    let mut step1 = [0u8; 16];
    step1[0] = if tags[0] == CONT { prev_byte1 } else { tags[0] };
    for lane in 1..16 {
        step1[lane] = if tags[lane] == CONT {
            tags[lane - 1]
        } else {
            tags[lane]
        };
    }
    let mut step2 = [0u8; 16];
    step2[0] = if step1[0] == CONT {
        prev_byte2
    } else {
        step1[0]
    };
    step2[1] = if step1[1] == CONT {
        prev_byte1
    } else {
        step1[1]
    };
    for lane in 2..16 {
        step2[lane] = if step1[lane] == CONT {
            step1[lane - 2]
        } else {
            step1[lane]
        };
    }
    step2
}

/// Compute optional CJK auxiliary bitstream (`Hiragana/Katakana ∪ Han U+4E00..9FA5`) for a 64B block.
#[inline(always)]
fn build_cjk_mask64<const NEED_CJK: bool>(
    text: &[u8],
    block_start: usize,
    is_cont: u64,
    prev_cjk: bool,
) -> u64 {
    if !NEED_CJK {
        return 0;
    }
    let text_chunk: &[u8; 64] = text[block_start..block_start + 64].try_into().unwrap();
    // Hiragana/Katakana U+3040..30FF (E3 [81-83] xx) and
    // Han U+4E00..9FA5 (E4 [B8-BF] xx / E5-E8 xx xx / E9 [80-BD] xx / E9 BE [80-A5]).
    let mut cjk_mask = 0u64;
    let mut any_e3_to_e9 = false;
    for &byte in text_chunk {
        any_e3_to_e9 |= byte.wrapping_sub(0xE3) <= 6;
    }
    if any_e3_to_e9 {
        let mut extended = [0u8; 66];
        extended[..64].copy_from_slice(text_chunk);
        let text_len = text.len();
        let next_offset = block_start + 64;
        if next_offset < text_len {
            extended[64] = text[next_offset];
            if next_offset + 1 < text_len {
                extended[65] = text[next_offset + 1];
            }
        }
        let mut cjk_flags = [0u8; 64];
        // Why: bitwise `&`/`|` on `bool`s prevents short-circuit branches so LLVM auto-vectorizes.
        for lane in 0..64 {
            let byte0 = extended[lane];
            let byte1 = extended[lane + 1];
            let byte2 = extended[lane + 2];
            let is_e3_kana = (byte0 == 0xE3) & (byte1.wrapping_sub(0x81) <= 2);
            let is_e4_han = (byte0 == 0xE4) & (byte1 >= 0xB8);
            let is_e5_to_e8_han = byte0.wrapping_sub(0xE5) <= 3;
            let is_e9_han =
                (byte0 == 0xE9) & ((byte1 < 0xBE) | ((byte1 == 0xBE) & (byte2 <= 0xA5)));
            cjk_flags[lane] = u8::from(is_e3_kana | is_e4_han | is_e5_to_e8_han | is_e9_han);
        }
        let mut leads = eq64_arr(&cjk_flags, 1);
        let max_lead_len = text_len.saturating_sub(block_start + 2);
        if max_lead_len < 64 {
            leads &= (1u64 << max_lead_len) - 1;
        }
        cjk_mask = leads | (leads << 1) | (leads << 2);
    }
    if prev_cjk {
        cjk_mask |= lead_run(is_cont, !0);
    }
    cjk_mask
}

/// Extract the low 4 code bit-planes (`code_bit0..code_bit3`) in a single GPR pass on `aarch64`.
// Why: calling `plane64` 4 times on `aarch64` crosses the NEON->GPR domain 16 times (`umov.h`),
// costing ~20% on Apple M3. Packing 8 bytes at a time via `u64` SWAR multiply-pack
// (`0x0102_0408_1020_4080`) stays purely in GPRs. On `x86_64`, `plane64` emits native
// `pmovmskb`/`vpmovmskb`/`kmovd` which is already optimal.
#[cfg(target_arch = "aarch64")]
#[inline(never)]
fn planes4_lo(tags: &[u8; 64]) -> (u64, u64, u64, u64) {
    const PACK_MUL: u64 = 0x0102_0408_1020_4080;
    const LSB_MASK: u64 = 0x0101_0101_0101_0101;
    let (mut code_bit0, mut code_bit1, mut code_bit2, mut code_bit3) = (0u64, 0u64, 0u64, 0u64);
    for word_idx in 0..8 {
        let word = u64::from_le_bytes(tags[word_idx * 8..word_idx * 8 + 8].try_into().unwrap());
        let shift = word_idx * 8;
        code_bit0 |= ((word & LSB_MASK).wrapping_mul(PACK_MUL) >> 56) << shift;
        code_bit1 |= (((word >> 1) & LSB_MASK).wrapping_mul(PACK_MUL) >> 56) << shift;
        code_bit2 |= (((word >> 2) & LSB_MASK).wrapping_mul(PACK_MUL) >> 56) << shift;
        code_bit3 |= (((word >> 3) & LSB_MASK).wrapping_mul(PACK_MUL) >> 56) << shift;
    }
    (code_bit0, code_bit1, code_bit2, code_bit3)
}

#[inline(always)]
fn extract_planes(tags: &[u8; 64], plane_mask: u8) -> (u64, u64, u64, u64, u64, u64, u64) {
    let (code_bit0, code_bit1, code_bit2, code_bit3) = {
        #[cfg(target_arch = "aarch64")]
        if plane_mask & 0x0F == 0x0F {
            planes4_lo(tags)
        } else {
            (
                if plane_mask & 0x01 != 0 {
                    plane64(tags, 0x01)
                } else {
                    0
                },
                if plane_mask & 0x02 != 0 {
                    plane64(tags, 0x02)
                } else {
                    0
                },
                if plane_mask & 0x04 != 0 {
                    plane64(tags, 0x04)
                } else {
                    0
                },
                if plane_mask & 0x08 != 0 {
                    plane64(tags, 0x08)
                } else {
                    0
                },
            )
        }
        #[cfg(not(target_arch = "aarch64"))]
        (
            if plane_mask & 0x01 != 0 {
                plane64(tags, 0x01)
            } else {
                0
            },
            if plane_mask & 0x02 != 0 {
                plane64(tags, 0x02)
            } else {
                0
            },
            if plane_mask & 0x04 != 0 {
                plane64(tags, 0x04)
            } else {
                0
            },
            if plane_mask & 0x08 != 0 {
                plane64(tags, 0x08)
            } else {
                0
            },
        )
    };
    (
        code_bit0,
        code_bit1,
        code_bit2,
        code_bit3,
        if plane_mask & 0x10 != 0 {
            plane64(tags, 0x10)
        } else {
            0
        },
        if plane_mask & 0x20 != 0 {
            plane64(tags, 0x20)
        } else {
            0
        },
        if plane_mask & 0x40 != 0 {
            plane64(tags, 0x40)
        } else {
            0
        },
    )
}

/// Extract requested bit-planes from a known all-ASCII 64-byte tag array (zero continuations,
/// zero `NEED_CJK` bytes, skips `any64_arr(CONT)` and `fill_cont16` completely).
#[inline]
pub(crate) fn build64_tags_ascii(tag_chunk: &[u8; 64], plane_mask: u8) -> (TagPlanes, Tag) {
    let (code_bit0, code_bit1, code_bit2, code_bit3, is_numeric, is_word, is_han) =
        extract_planes(tag_chunk, plane_mask);
    (
        TagPlanes {
            is_cont: 0,
            code_bit0,
            code_bit1,
            code_bit2,
            code_bit3,
            is_numeric,
            is_word,
            is_han,
            cjk_mask: 0,
        },
        Tag::from_raw(tag_chunk[63]),
    )
}

/// LUT-free 64-byte block builder over a 64-byte tag array (slice or stack buffer).
#[inline]
pub(crate) fn build64_tags_arr<const NEED_CJK: bool>(
    text: &[u8],
    block_start: usize,
    tag_chunk: &[u8; 64],
    plane_mask: u8,
    prev_tag: Tag,
    prev_cjk: bool,
) -> (TagPlanes, Tag) {
    let (
        is_cont,
        code_bit0,
        code_bit1,
        code_bit2,
        code_bit3,
        is_numeric,
        is_word,
        is_han,
        last_tag,
    ) = if !any64_arr(tag_chunk, CONT) {
        let (code_bit0, code_bit1, code_bit2, code_bit3, is_numeric, is_word, is_han) =
            extract_planes(tag_chunk, plane_mask);
        (
            0u64,
            code_bit0,
            code_bit1,
            code_bit2,
            code_bit3,
            is_numeric,
            is_word,
            is_han,
            tag_chunk[63],
        )
    } else {
        let mut filled_tags = [0u8; 64];
        let mut prev_byte1 = prev_tag.to_u8();
        let mut prev_byte2 = prev_byte1;
        for chunk_idx in 0..4 {
            let offset = chunk_idx * 16;
            let raw16: &[u8; 16] = tag_chunk[offset..offset + 16].try_into().unwrap();
            let filled = fill_cont16(raw16, prev_byte1, prev_byte2);
            prev_byte2 = filled[14];
            prev_byte1 = filled[15];
            filled_tags[offset..offset + 16].copy_from_slice(&filled);
        }
        let (code_bit0, code_bit1, code_bit2, code_bit3, is_numeric, is_word, is_han) =
            extract_planes(&filled_tags, plane_mask);
        (
            eq64_arr(tag_chunk, CONT),
            code_bit0,
            code_bit1,
            code_bit2,
            code_bit3,
            is_numeric,
            is_word,
            is_han,
            prev_byte1,
        )
    };

    let cjk_mask = build_cjk_mask64::<NEED_CJK>(text, block_start, is_cont, prev_cjk);
    (
        TagPlanes {
            is_cont,
            code_bit0,
            code_bit1,
            code_bit2,
            code_bit3,
            is_numeric,
            is_word,
            is_han,
            cjk_mask,
        },
        Tag::from_raw(last_tag),
    )
}
