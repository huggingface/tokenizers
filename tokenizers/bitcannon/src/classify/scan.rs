//! Pure safe Rust Unicode atom scanner, structured for LLVM auto-vectorization.
//!
//! Byte-exact with `classify_scalar`. Uses non-short-circuiting bitwise `&`/`|` predicates and
//! branchless select idioms so LLVM auto-vectorizes the ASCII fast path, `< 0x80` gate, and
//! CJK/emoji range compares across aarch64 NEON, x86_64 SSE2/AVX2/AVX-512, wasm32 SIMD128, and
//! riscv64 RVV.

use super::atom_tables::ATOM_TABLES;
use super::{Atom, CONT, Tag, char_len};
use crate::simd::{is_all_ascii, x86_kernel};

const CJK_TAG: u8 = Atom::Letter as u8;
const HAN_TAG: u8 = Atom::HanLetter as u8;

/// Branchless lane-select: `if cond { then_val } else { else_val }`.
// Why: arithmetic mask (`0u8.wrapping_sub(u8::from(cond))`) prevents branchy scalar fallback and
// guarantees LLVM emits vector `bsl` (aarch64) / `pblendvb` / `vmovdqu8 {k}` (x86_64).
#[inline(always)]
fn select_u8(cond: bool, then_val: u8, else_val: u8) -> u8 {
    let mask = 0u8.wrapping_sub(u8::from(cond));
    (else_val & !mask) | (then_val & mask)
}

/// Branchless ASCII classifier for a single byte `b < 0x80` (raw `u8` for SIMD array loops).
// Why: uses only bitwise `&`/`|` on `bool`s (never `&&`/`||`) and `select_u8` so LLVM lowers the
// entire 16B/32B/64B ASCII loop to straight-line vector compares + blends with zero branches.
#[inline(always)]
fn classify_ascii_u8(b: u8) -> u8 {
    let mut t = Atom::Punct as u8; // 9 (default)
    t = select_u8((b <= 0x1F) | (b == 0x7F), Atom::Control as u8, t);
    t = select_u8(b.wrapping_sub(0x09) <= 4, Atom::WsOther as u8, t);
    t = select_u8((b == b'\n') | (b == b'\r'), Atom::Newline as u8, t);
    t = select_u8(b == b' ', Atom::Space as u8, t);
    t = select_u8(b == b'\'', Atom::Apostrophe as u8, t);
    t = select_u8(b == b'/', Atom::Slash as u8, t);
    t = select_u8(b.wrapping_sub(b'0') <= 9, Atom::NumWord as u8, t);
    // 'A'..='Z' has bit 5 = 0 -> 0x20 (UpperLetter); 'a'..='z' has bit 5 = 1 -> 0x21 (LowerLetter)
    let letter_tag = (Atom::UpperLetter as u8) | ((b & 0x20) >> 5);
    t = select_u8((b | 0x20).wrapping_sub(b'a') <= 25, letter_tag, t);
    t = select_u8(b == b'_', Atom::Connector as u8, t);
    t
}

/// Branchless ASCII classifier for a single byte `b < 0x80`.
///
/// Exact match with `ATOM_TABLES.ascii_lo` / `ascii_hi` (verified by unit tests over `0..128`).
#[inline(always)]
pub(crate) fn classify_ascii_byte(b: u8) -> Tag {
    Tag::from_raw(classify_ascii_u8(b))
}

/// Classify a known pure-ASCII `N`-byte array into `out` (branchless SIMD).
#[inline(always)]
fn classify_ascii_arr<const N: usize>(blk: &[u8; N], out: &mut [u8; N]) {
    for j in 0..N {
        out[j] = classify_ascii_u8(blk[j]);
    }
}

x86_kernel! {
    /// Classify a known pure-ASCII 64-byte block into `out` (branchless SIMD).
    #[inline(always)]
    pub(crate) fn classify_ascii64(blk: &[u8; 64], out: &mut [u8; 64]) {
        classify_ascii_arr(blk, out);
    }
}

/// Copy `N` raw tag bytes into a `#[repr(transparent)]` `[Tag; N]` slice (zero-cost in IR).
#[inline(always)]
fn write_tags<const N: usize>(dst: &mut [Tag; N], src: &[u8; N]) {
    for j in 0..N {
        dst[j] = Tag::from_raw(src[j]);
    }
}

/// Shared scalar UTF-8 tail loop for `text[start..end]`, emitting `(offset_from_start, Tag)`.
#[inline(always)]
fn classify_tail(text: &[u8], start: usize, end: usize, mut write: impl FnMut(usize, Tag)) {
    let mut i = start;
    while i < end {
        let b = text[i];
        if b & 0xC0 == 0x80 {
            write(i - start, Tag::CONT);
            i += 1;
            continue;
        }
        write(i - start, ATOM_TABLES.classify_char(text, i));
        let w = char_len(b);
        let mut j = 1;
        while j < w && i + j < end {
            write(i + j - start, Tag::CONT);
            j += 1;
        }
        i += j;
    }
}

x86_kernel! {
    /// Pure safe Rust whole-buffer classifier. Byte-exact with `classify_scalar`.
    pub(crate) fn classify(text: &[u8], tags: &mut [Tag]) {
        assert!(
            tags.len() >= text.len(),
            "bitcannon::classify: `tags` shorter than `text`"
        );

        let n = text.len();
        let tags = &mut tags[..n];
        let mut i = 0usize;

        // ── 64-byte fast path (both pure-ASCII and full-width 64B multibyte/CJK) ──
        while i + 64 <= n {
            let blk64: &[u8; 64] = text[i..i + 64].try_into().unwrap();
            let mut tmp64 = [0u8; 64];
            if is_all_ascii(blk64) {
                classify_ascii_arr(blk64, &mut tmp64);
                write_tags((&mut tags[i..i + 64]).try_into().unwrap(), &tmp64);
                i += 64;
                continue;
            }
            if i + 66 <= n {
                classify_chunk_into::<64>(text, i, &mut tmp64);
                write_tags((&mut tags[i..i + 64]).try_into().unwrap(), &tmp64);
                i += 64;
                continue;
            }
            // Final 64–65 byte mixed block: process three 16B chunks and let the tail loop handle the rest.
            for _ in 0..3 {
                let mut tmp16 = [0u8; 16];
                classify_chunk_into::<16>(text, i, &mut tmp16);
                write_tags((&mut tags[i..i + 16]).try_into().unwrap(), &tmp16);
                i += 16;
            }
        }

        // ── 32-byte ASCII fast path + 16-byte general multibyte chunk loop ──
        while i + 32 <= n {
            let blk32: &[u8; 32] = text[i..i + 32].try_into().unwrap();
            if is_all_ascii(blk32) {
                let mut tmp32 = [0u8; 32];
                classify_ascii_arr(blk32, &mut tmp32);
                write_tags((&mut tags[i..i + 32]).try_into().unwrap(), &tmp32);
                i += 32;
                continue;
            }

            // First 16-byte half: `i + 18 <= i + 32 <= n` always holds.
            let mut tmp16 = [0u8; 16];
            classify_chunk_into::<16>(text, i, &mut tmp16);
            write_tags((&mut tags[i..i + 16]).try_into().unwrap(), &tmp16);
            i += 16;
            // Second 16-byte half: needs `i + 18 <= n` for b1/b2 lookahead.
            if i + 18 <= n {
                classify_chunk_into::<16>(text, i, &mut tmp16);
                write_tags((&mut tags[i..i + 16]).try_into().unwrap(), &tmp16);
                i += 16;
            }
        }

        // One more 16-byte chunk if `18 <= n - i < 32`.
        if i + 18 <= n {
            let blk16: &[u8; 16] = text[i..i + 16].try_into().unwrap();
            let mut tmp16 = [0u8; 16];
            if is_all_ascii(blk16) {
                classify_ascii_arr(blk16, &mut tmp16);
            } else {
                classify_chunk_into::<16>(text, i, &mut tmp16);
            }
            write_tags((&mut tags[i..i + 16]).try_into().unwrap(), &tmp16);
            i += 16;
        }

        // ── scalar tail (< 18 bytes) ──
        classify_tail(text, i, n, |off, tag| tags[i + off] = tag);
    }
}

x86_kernel! {
    /// Classify `text[base..base+len]` (`len <= 64`) into a stack `[u8; 64]` buffer for fused
    /// block-at-a-time pre-tokenization. Byte-exact with `classify(text, tags)[base..base+len]`.
    #[inline]
    pub(crate) fn classify_block_into(text: &[u8], base: usize, len: usize, out: &mut [u8; 64]) {
        let n = text.len();
        if len == 64 && base + 66 <= n {
            classify_chunk_into::<64>(text, base, out);
            return;
        }
        let end = base + len;
        let mut i = base;
        let mut o = 0usize;
        while i + 18 <= n && o + 16 <= len {
            classify_chunk_into::<16>(text, i, (&mut out[o..o + 16]).try_into().unwrap());
            i += 16;
            o += 16;
        }
        classify_tail(text, i, end, |off, tag| out[o + off] = tag.to_u8());
    }
}

/// Classify `N` bytes (16 or 64) at `text[i..i+N]` when `i + N + 2 <= text.len()` (so `b1` and
/// `b2` are in-bounds). Uses 4 horizontal reductions per chunk (`any_ascii`, `any_cjk`, `any_f0`,
/// `any_unresolved`) and covers Han, Hangul, Kana, `E3 80` CJK punct/space, and 4B emoji/Ext-B
/// in straight-line SIMD before a single exact `ATOM_TABLES.classify_char` fallback.
#[inline(always)]
fn classify_chunk_into<const N: usize>(text: &[u8], i: usize, dst: &mut [u8; N]) {
    let b0: &[u8; N] = text[i..i + N].try_into().unwrap();
    let b1: &[u8; N] = text[i + 1..i + 1 + N].try_into().unwrap();
    let b2: &[u8; N] = text[i + 2..i + 2 + N].try_into().unwrap();

    let mut out = [0u8; N];
    let mut resolved = [0u8; N];

    // Base pass: ASCII tags only when at least one ASCII byte is present (skips wasted work on
    // dense CJK/emoji chunks).
    let mut any_ascii = false;
    for &b in b0 {
        any_ascii |= b < 0x80;
    }
    if any_ascii {
        classify_ascii_arr(b0, &mut out);
    }

    // ── CJK fast path (leads 0xE3..=0xED): Han, Hangul, Kana, and E3 80 CJK punct/space ──
    let mut any_cjk = false;
    for &b in b0 {
        any_cjk |= b.wrapping_sub(0xE3) <= (0xED - 0xE3);
    }
    if any_cjk {
        for j in 0..N {
            let c0 = b0[j];
            let c1 = b1[j];
            let c2 = b2[j];

            // Han: E4..=E9 minus E4 B7 xx (U+4DC0..U+4DFF Yijing Hexagram Symbols)
            let han =
                (c0.wrapping_sub(0xE4) <= (0xE9 - 0xE4)) & !((c0 == 0xE4) & (c1 == 0xB7));

            // Hangul Syllables: EB..=EC, or (EA && c1 >= B0), or (ED && c1 <= 9D)
            let hangul = (c0.wrapping_sub(0xEB) <= 1)
                | ((c0 == 0xEA) & (c1 >= 0xB0))
                | ((c0 == 0xED) & (c1 <= 0x9D));

            // Kana: E3 [81..=83] xx minus non-letter holes
            let is_e3 = c0 == 0xE3;
            let hole_3040 = (c1 == 0x81) & (c2 == 0x80);
            let hole_309x =
                (c1 == 0x82) & ((c2.wrapping_sub(0x97) <= (0x9C - 0x97)) | (c2 == 0xA0));
            let hole_30fb = (c1 == 0x83) & (c2 == 0xBB);
            let kana = is_e3 & (c1.wrapping_sub(0x81) <= 2) & !(hole_3040 | hole_309x | hole_30fb);

            // Why: `E3 80 xx` CJK punctuation (、。「」『』…) and U+3000 ideographic space occur
            // constantly in Chinese/Japanese prose; resolving them in SIMD avoids hitting the
            // scalar `ATOM_TABLES` fallback on almost every 64B CJK chunk.
            let is_e380 = is_e3 & (c1 == 0x80);
            let cjk_punct = is_e380
                & ((c2.wrapping_sub(0x81) <= 2)
                    | (c2.wrapping_sub(0x88) <= 9)
                    | (c2.wrapping_sub(0x94) <= 11));
            let cjk_space = is_e380 & (c2 == 0x80);

            let is_letter = han | hangul | kana;
            let letter_tag = select_u8(han, HAN_TAG, CJK_TAG);
            let mut t = select_u8(is_letter, letter_tag, out[j]);
            t = select_u8(cjk_punct, Atom::Punct as u8, t);
            t = select_u8(cjk_space, Atom::WsOther as u8, t);
            out[j] = t;
            resolved[j] |= u8::from(is_letter | cjk_punct | cjk_space);
        }
    }

    // ── 4-byte emoji & CJK Ext-B fast path (lead 0xF0) ──
    // Why: both ranges are fully decidable from the already-loaded `(b0, b1, b2)` vectors without
    // a fourth unaligned load.
    let mut any_f0 = false;
    for &b in b0 {
        any_f0 |= b == 0xF0;
    }
    if any_f0 {
        for j in 0..N {
            let is_f0 = b0[j] == 0xF0;
            let is_emoji = is_f0
                & (b1[j] == 0x9F)
                & ((b2[j].wrapping_sub(0x8C) <= (0x9A - 0x8C))
                    | (b2[j].wrapping_sub(0xA4) <= (0xA8 - 0xA4)));
            let is_ext_b = is_f0 & (b1[j].wrapping_sub(0xA0) <= (0xA9 - 0xA0));
            let is_fast4 = is_emoji | is_ext_b;
            let tag4 = select_u8(is_ext_b, HAN_TAG, Atom::SymOther as u8);
            out[j] = select_u8(is_fast4, tag4, out[j]);
            resolved[j] |= u8::from(is_fast4);
        }
    }

    // ── Continuations -> CONT; ASCII & continuations (< 0xC0) are already resolved ──
    for j in 0..N {
        let b = b0[j];
        let is_cont = (b & 0xC0) == 0x80;
        out[j] = select_u8(is_cont, CONT, out[j]);
        resolved[j] |= u8::from(b < 0xC0);
    }

    *dst = out;

    // Why: for `N == 64`, pack unresolved lanes into a `u64` bitmask via `eq64_arr` and iterate
    // only set bits (`trailing_zeros` / `m &= m - 1`). Avoids a 64-lane scalar branch loop when
    // only a few 2-byte or astral leads need exact `ATOM_TABLES` lookup.
    if N == 64 {
        let res64: &[u8; 64] = (&resolved[..]).try_into().unwrap();
        let mut m = crate::simd::eq64_arr(res64, 0);
        while m != 0 {
            let j = m.trailing_zeros() as usize;
            m &= m - 1;
            dst[j] = ATOM_TABLES.classify_char(text, i + j).to_u8();
        }
    } else {
        let mut any_unresolved = false;
        for &r in &resolved {
            any_unresolved |= r == 0;
        }
        if any_unresolved {
            for j in 0..N {
                if resolved[j] == 0 {
                    dst[j] = ATOM_TABLES.classify_char(text, i + j).to_u8();
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ascii_branchless_matches_tables() {
        for b in 0..128u8 {
            let expected = if b < 64 {
                ATOM_TABLES.ascii_lo[b as usize]
            } else {
                ATOM_TABLES.ascii_hi[(b - 64) as usize]
            };
            assert_eq!(
                classify_ascii_byte(b).to_u8(),
                expected,
                "ASCII mismatch at byte {b:#04x}"
            );
        }
    }
}
