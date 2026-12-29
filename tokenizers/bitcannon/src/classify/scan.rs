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

/// Branchless ASCII classifier for a single byte `byte < 0x80` (raw `u8` for SIMD array loops).
// Why: uses only bitwise `&`/`|` on `bool`s (never `&&`/`||`) and `select_u8` so LLVM lowers the
// entire 16B/32B/64B ASCII loop to straight-line vector compares + blends with zero branches.
#[inline(always)]
fn classify_ascii_u8(byte: u8) -> u8 {
    let mut tag = Atom::Punct as u8; // 9 (default)
    tag = select_u8((byte <= 0x1F) | (byte == 0x7F), Atom::Control as u8, tag);
    tag = select_u8(byte.wrapping_sub(0x09) <= 4, Atom::WsOther as u8, tag);
    tag = select_u8((byte == b'\n') | (byte == b'\r'), Atom::Newline as u8, tag);
    tag = select_u8(byte == b' ', Atom::Space as u8, tag);
    tag = select_u8(byte == b'\'', Atom::Apostrophe as u8, tag);
    tag = select_u8(byte == b'/', Atom::Slash as u8, tag);
    tag = select_u8(byte.wrapping_sub(b'0') <= 9, Atom::NumWord as u8, tag);
    // 'A'..='Z' has bit 5 = 0 -> 0x20 (UpperLetter); 'a'..='z' has bit 5 = 1 -> 0x21 (LowerLetter)
    let letter_tag = (Atom::UpperLetter as u8) | ((byte & 0x20) >> 5);
    tag = select_u8((byte | 0x20).wrapping_sub(b'a') <= 25, letter_tag, tag);
    tag = select_u8(byte == b'_', Atom::Connector as u8, tag);
    tag
}

/// Branchless ASCII classifier for a single byte `byte < 0x80`.
///
/// Exact match with `ATOM_TABLES.ascii_lo` / `ascii_hi` (verified by unit tests over `0..128`).
#[inline(always)]
pub(crate) fn classify_ascii_byte(byte: u8) -> Tag {
    Tag::from_raw(classify_ascii_u8(byte))
}

/// Classify a known pure-ASCII `N`-byte array into `out` (branchless SIMD).
#[inline(always)]
fn classify_ascii_arr<const N: usize>(chunk: &[u8; N], out: &mut [u8; N]) {
    for lane in 0..N {
        out[lane] = classify_ascii_u8(chunk[lane]);
    }
}

x86_kernel! {
    /// Classify a known pure-ASCII 64-byte block into `out` (branchless SIMD).
    #[inline(always)]
    pub(crate) fn classify_ascii64(chunk: &[u8; 64], out: &mut [u8; 64]) {
        classify_ascii_arr(chunk, out);
    }
}

/// Copy `N` raw tag bytes into a `#[repr(transparent)]` `[Tag; N]` slice (zero-cost in IR).
#[inline(always)]
fn write_tags<const N: usize>(dst: &mut [Tag; N], src: &[u8; N]) {
    for lane in 0..N {
        dst[lane] = Tag::from_raw(src[lane]);
    }
}

/// Shared scalar UTF-8 tail loop for `text[start..end]`, emitting `(offset_from_start, Tag)`.
#[inline(always)]
fn classify_tail(text: &[u8], start: usize, end: usize, mut write: impl FnMut(usize, Tag)) {
    let mut pos = start;
    while pos < end {
        let lead = text[pos];
        if lead & 0xC0 == 0x80 {
            write(pos - start, Tag::CONT);
            pos += 1;
            continue;
        }
        write(pos - start, ATOM_TABLES.classify_char(text, pos));
        let width = char_len(lead);
        let mut cont_idx = 1;
        while cont_idx < width && pos + cont_idx < end {
            write(pos + cont_idx - start, Tag::CONT);
            cont_idx += 1;
        }
        pos += cont_idx;
    }
}

x86_kernel! {
    /// Pure safe Rust whole-buffer classifier. Byte-exact with `classify_scalar`.
    pub(crate) fn classify(text: &[u8], tags: &mut [Tag]) {
        assert!(
            tags.len() >= text.len(),
            "bitcannon::classify: `tags` shorter than `text`"
        );

        let text_len = text.len();
        let tags = &mut tags[..text_len];
        let mut pos = 0usize;

        // ── 64-byte fast path (both pure-ASCII and full-width 64B multibyte/CJK) ──
        while pos + 64 <= text_len {
            let chunk64: &[u8; 64] = text[pos..pos + 64].try_into().unwrap();
            let mut tmp64 = [0u8; 64];
            if is_all_ascii(chunk64) {
                classify_ascii_arr(chunk64, &mut tmp64);
                write_tags((&mut tags[pos..pos + 64]).try_into().unwrap(), &tmp64);
                pos += 64;
                continue;
            }
            if pos + 66 <= text_len {
                classify_chunk_into::<64>(text, pos, &mut tmp64);
                write_tags((&mut tags[pos..pos + 64]).try_into().unwrap(), &tmp64);
                pos += 64;
                continue;
            }
            // Final 64–65 byte mixed block: process three 16B chunks and let the tail loop handle the rest.
            for _ in 0..3 {
                let mut tmp16 = [0u8; 16];
                classify_chunk_into::<16>(text, pos, &mut tmp16);
                write_tags((&mut tags[pos..pos + 16]).try_into().unwrap(), &tmp16);
                pos += 16;
            }
        }

        // ── 32-byte ASCII fast path + 16-byte general multibyte chunk loop ──
        while pos + 32 <= text_len {
            let chunk32: &[u8; 32] = text[pos..pos + 32].try_into().unwrap();
            if is_all_ascii(chunk32) {
                let mut tmp32 = [0u8; 32];
                classify_ascii_arr(chunk32, &mut tmp32);
                write_tags((&mut tags[pos..pos + 32]).try_into().unwrap(), &tmp32);
                pos += 32;
                continue;
            }

            // First 16-byte half: `pos + 18 <= pos + 32 <= text_len` always holds.
            let mut tmp16 = [0u8; 16];
            classify_chunk_into::<16>(text, pos, &mut tmp16);
            write_tags((&mut tags[pos..pos + 16]).try_into().unwrap(), &tmp16);
            pos += 16;
            // Second 16-byte half: needs `pos + 18 <= text_len` for bytes1/bytes2 lookahead.
            if pos + 18 <= text_len {
                classify_chunk_into::<16>(text, pos, &mut tmp16);
                write_tags((&mut tags[pos..pos + 16]).try_into().unwrap(), &tmp16);
                pos += 16;
            }
        }

        // One more 16-byte chunk if `18 <= text_len - pos < 32`.
        if pos + 18 <= text_len {
            let chunk16: &[u8; 16] = text[pos..pos + 16].try_into().unwrap();
            let mut tmp16 = [0u8; 16];
            if is_all_ascii(chunk16) {
                classify_ascii_arr(chunk16, &mut tmp16);
            } else {
                classify_chunk_into::<16>(text, pos, &mut tmp16);
            }
            write_tags((&mut tags[pos..pos + 16]).try_into().unwrap(), &tmp16);
            pos += 16;
        }

        // ── scalar tail (< 18 bytes) ──
        classify_tail(text, pos, text_len, |off, tag| tags[pos + off] = tag);
    }
}

x86_kernel! {
    /// Classify `text[block_start..block_start+block_len]` (`block_len <= 64`) into a stack
    /// `[u8; 64]` buffer for fused block-at-a-time pre-tokenization. Byte-exact with
    /// `classify(text, tags)[block_start..block_start+block_len]`.
    #[inline]
    pub(crate) fn classify_block_into(
        text: &[u8],
        block_start: usize,
        block_len: usize,
        out: &mut [u8; 64],
    ) {
        let text_len = text.len();
        if block_len == 64 && block_start + 66 <= text_len {
            classify_chunk_into::<64>(text, block_start, out);
            return;
        }
        let end = block_start + block_len;
        let mut pos = block_start;
        let mut out_pos = 0usize;
        while pos + 18 <= text_len && out_pos + 16 <= block_len {
            classify_chunk_into::<16>(text, pos, (&mut out[out_pos..out_pos + 16]).try_into().unwrap());
            pos += 16;
            out_pos += 16;
        }
        classify_tail(text, pos, end, |off, tag| out[out_pos + off] = tag.to_u8());
    }
}

/// Classify `N` bytes (16 or 64) at `text[pos..pos+N]` when `pos + N + 2 <= text.len()` (so
/// `bytes1` and `bytes2` are in-bounds). Uses 4 horizontal reductions per chunk (`any_ascii`,
/// `any_cjk`, `any_f0`, `any_unresolved`) and covers Han, Hangul, Kana, `E3 80` CJK punct/space,
/// and 4B emoji/Ext-B in straight-line SIMD before a single exact `ATOM_TABLES.classify_char`
/// fallback.
#[inline(always)]
fn classify_chunk_into<const N: usize>(text: &[u8], pos: usize, dst: &mut [u8; N]) {
    let bytes0: &[u8; N] = text[pos..pos + N].try_into().unwrap();
    let bytes1: &[u8; N] = text[pos + 1..pos + 1 + N].try_into().unwrap();
    let bytes2: &[u8; N] = text[pos + 2..pos + 2 + N].try_into().unwrap();

    let mut out = [0u8; N];
    let mut resolved = [0u8; N];

    // Base pass: ASCII tags only when at least one ASCII byte is present (skips wasted work on
    // dense CJK/emoji chunks).
    let mut any_ascii = false;
    for &byte in bytes0 {
        any_ascii |= byte < 0x80;
    }
    if any_ascii {
        classify_ascii_arr(bytes0, &mut out);
    }

    // ── CJK fast path (leads 0xE3..=0xED): Han, Hangul, Kana, and E3 80 CJK punct/space ──
    let mut any_cjk = false;
    for &byte in bytes0 {
        any_cjk |= byte.wrapping_sub(0xE3) <= (0xED - 0xE3);
    }
    if any_cjk {
        for lane in 0..N {
            let byte0 = bytes0[lane];
            let byte1 = bytes1[lane];
            let byte2 = bytes2[lane];

            // Han: E4..=E9 minus E4 B7 xx (U+4DC0..U+4DFF Yijing Hexagram Symbols)
            let is_han =
                (byte0.wrapping_sub(0xE4) <= (0xE9 - 0xE4)) & !((byte0 == 0xE4) & (byte1 == 0xB7));

            // Hangul Syllables: EB..=EC, or (EA && byte1 >= B0), or (ED && byte1 <= 9D)
            let is_hangul = (byte0.wrapping_sub(0xEB) <= 1)
                | ((byte0 == 0xEA) & (byte1 >= 0xB0))
                | ((byte0 == 0xED) & (byte1 <= 0x9D));

            // Kana: E3 [81..=83] xx minus non-letter holes
            let is_e3 = byte0 == 0xE3;
            let hole_3040 = (byte1 == 0x81) & (byte2 == 0x80);
            let hole_309x =
                (byte1 == 0x82) & ((byte2.wrapping_sub(0x97) <= (0x9C - 0x97)) | (byte2 == 0xA0));
            let hole_30fb = (byte1 == 0x83) & (byte2 == 0xBB);
            let is_kana =
                is_e3 & (byte1.wrapping_sub(0x81) <= 2) & !(hole_3040 | hole_309x | hole_30fb);

            // Why: `E3 80 xx` CJK punctuation (、。「」『』…) and U+3000 ideographic space occur
            // constantly in Chinese/Japanese prose; resolving them in SIMD avoids hitting the
            // scalar `ATOM_TABLES` fallback on almost every 64B CJK chunk.
            let is_e380 = is_e3 & (byte1 == 0x80);
            let is_cjk_punct = is_e380
                & ((byte2.wrapping_sub(0x81) <= 2)
                    | (byte2.wrapping_sub(0x88) <= 9)
                    | (byte2.wrapping_sub(0x94) <= 11));
            let is_cjk_space = is_e380 & (byte2 == 0x80);

            let is_letter = is_han | is_hangul | is_kana;
            let letter_tag = select_u8(is_han, HAN_TAG, CJK_TAG);
            let mut tag = select_u8(is_letter, letter_tag, out[lane]);
            tag = select_u8(is_cjk_punct, Atom::Punct as u8, tag);
            tag = select_u8(is_cjk_space, Atom::WsOther as u8, tag);
            out[lane] = tag;
            resolved[lane] |= u8::from(is_letter | is_cjk_punct | is_cjk_space);
        }
    }

    // ── 4-byte emoji & CJK Ext-B fast path (lead 0xF0) ──
    // Why: both ranges are fully decidable from the already-loaded `(bytes0, bytes1, bytes2)`
    // vectors without a fourth unaligned load.
    let mut any_f0 = false;
    for &byte in bytes0 {
        any_f0 |= byte == 0xF0;
    }
    if any_f0 {
        for lane in 0..N {
            let is_f0 = bytes0[lane] == 0xF0;
            let is_emoji = is_f0
                & (bytes1[lane] == 0x9F)
                & ((bytes2[lane].wrapping_sub(0x8C) <= (0x9A - 0x8C))
                    | (bytes2[lane].wrapping_sub(0xA4) <= (0xA8 - 0xA4)));
            let is_ext_b = is_f0 & (bytes1[lane].wrapping_sub(0xA0) <= (0xA9 - 0xA0));
            let is_fast4 = is_emoji | is_ext_b;
            let tag4 = select_u8(is_ext_b, HAN_TAG, Atom::SymOther as u8);
            out[lane] = select_u8(is_fast4, tag4, out[lane]);
            resolved[lane] |= u8::from(is_fast4);
        }
    }

    // ── Continuations -> CONT; ASCII & continuations (< 0xC0) are already resolved ──
    for lane in 0..N {
        let byte = bytes0[lane];
        let is_cont = (byte & 0xC0) == 0x80;
        out[lane] = select_u8(is_cont, CONT, out[lane]);
        resolved[lane] |= u8::from(byte < 0xC0);
    }

    *dst = out;

    // Why: for `N == 64`, pack unresolved lanes into a `u64` bitmask via `eq64_arr` and iterate
    // only set bits (`trailing_zeros` / `unresolved_mask &= unresolved_mask - 1`). Avoids a
    // 64-lane scalar branch loop when only a few 2-byte or astral leads need exact `ATOM_TABLES`
    // lookup.
    if N == 64 {
        let res64: &[u8; 64] = (&resolved[..]).try_into().unwrap();
        let mut unresolved_mask = crate::simd::eq64_arr(res64, 0);
        while unresolved_mask != 0 {
            let lane = unresolved_mask.trailing_zeros() as usize;
            unresolved_mask &= unresolved_mask - 1;
            dst[lane] = ATOM_TABLES.classify_char(text, pos + lane).to_u8();
        }
    } else {
        let mut any_unresolved = false;
        for &res in &resolved {
            any_unresolved |= res == 0;
        }
        if any_unresolved {
            for lane in 0..N {
                if resolved[lane] == 0 {
                    dst[lane] = ATOM_TABLES.classify_char(text, pos + lane).to_u8();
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
        for byte in 0..128u8 {
            let expected = if byte < 64 {
                ATOM_TABLES.ascii_lo[byte as usize]
            } else {
                ATOM_TABLES.ascii_hi[(byte - 64) as usize]
            };
            assert_eq!(
                classify_ascii_byte(byte).to_u8(),
                expected,
                "ASCII mismatch at byte {byte:#04x}"
            );
        }
    }
}
