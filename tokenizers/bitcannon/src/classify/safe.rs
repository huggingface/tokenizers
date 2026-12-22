#![forbid(unsafe_code)]

//! Pure safe Rust Unicode atom classifier, structured for LLVM auto-vectorization.
//!
//! Byte-exact with `classify_scalar` and the hand-written SIMD kernels (`neon`, `avx`, `wasm`).
//! Uses non-short-circuiting bitwise `&`/`|` predicates and branchless select idioms so LLVM
//! auto-vectorizes the ASCII fast path, `< 0x80` gate, and CJK range compares across aarch64 NEON,
//! x86_64 SSE2/AVX2/AVX-512, wasm32 simd128, and riscv64 RVV.

use super::atom_tables::ATOM_TABLES;
use super::{Atom, CONT, MB, char_len};

const CJK_TAG: u8 = Atom::Letter as u8;
const HAN_TAG: u8 = Atom::HanLetter as u8;

/// Branchless lane-select: `if cond { then_val } else { else_val }` via arithmetic mask so LLVM
/// reliably emits vector `bsl`/`pblendvb`/`vmovdqu8 {k}` even on aarch64.
#[inline(always)]
fn select_u8(cond: bool, then_val: u8, else_val: u8) -> u8 {
    let mask = 0u8.wrapping_sub(u8::from(cond));
    (else_val & !mask) | (then_val & mask)
}

/// Branchless ASCII classifier for a single byte `b < 0x80`.
///
/// Exact match with `ATOM_TABLES.ascii_lo` / `ascii_hi` (verified by unit tests over `0..128`).
/// Uses only bitwise `&`/`|` on `bool`s and `select_u8` so LLVM lowers the whole 16B/32B loop to
/// straight-line vector compares + blends with zero branches.
#[inline(always)]
pub(crate) fn classify_ascii_byte(b: u8) -> u8 {
    let mut t = Atom::Punct as u8; // 8 (default)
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

/// Check if all bytes in a fixed-size chunk are ASCII (`< 0x80`).
/// Uses `non_ascii |= b >= 0x80` which LLVM lowers to `umaxv.16b` (6 insns on aarch64) and
/// `pmovmskb`/`vpmovmskb` (5 insns on x86_64).
#[inline(always)]
fn is_all_ascii<const N: usize>(chunk: &[u8; N]) -> bool {
    let mut non_ascii = false;
    for &b in chunk {
        non_ascii |= b >= 0x80;
    }
    !non_ascii
}

/// Pure safe Rust whole-buffer classifier. Byte-exact with `classify_scalar`.
pub fn classify_safe(text: &[u8], tags: &mut [u8]) {
    assert!(
        tags.len() >= text.len(),
        "bitcannon::classify_safe: `tags` shorter than `text`"
    );

    let n = text.len();
    let tags = &mut tags[..n];
    let mut i = 0usize;

    // ── 64-byte pure-ASCII fast path ──
    // Amortizes constant splats across 4×16B NEON / 2×32B AVX2 / 1×64B AVX-512 registers
    // (~2.3× fewer insns/byte on aarch64 and single-ZMM pass on AVX-512 vs 32B chunks).
    while i + 64 <= n {
        let blk64: &[u8; 64] = text[i..i + 64].try_into().unwrap();
        if is_all_ascii(blk64) {
            let out64: &mut [u8; 64] = (&mut tags[i..i + 64]).try_into().unwrap();
            for j in 0..64 {
                out64[j] = classify_ascii_byte(blk64[j]);
            }
            i += 64;
            continue;
        }

        // Mixed 64-byte block: process up to four 16-byte chunks (each needs `i + 18 <= n`).
        classify_chunk16(text, tags, i);
        i += 16;
        classify_chunk16(text, tags, i);
        i += 16;
        classify_chunk16(text, tags, i);
        i += 16;
        if i + 18 <= n {
            classify_chunk16(text, tags, i);
            i += 16;
        }
    }

    // ── 32-byte ASCII fast path + 16-byte general multibyte chunk loop ──
    while i + 32 <= n {
        let blk32: &[u8; 32] = text[i..i + 32].try_into().unwrap();
        if is_all_ascii(blk32) {
            let out32: &mut [u8; 32] = (&mut tags[i..i + 32]).try_into().unwrap();
            for j in 0..32 {
                out32[j] = classify_ascii_byte(blk32[j]);
            }
            i += 32;
            continue;
        }

        // First 16-byte half: `i + 18 <= i + 32 <= n` always holds.
        classify_chunk16(text, tags, i);
        i += 16;
        // Second 16-byte half: needs `i + 18 <= n` for b1/b2 lookahead.
        if i + 18 <= n {
            classify_chunk16(text, tags, i);
            i += 16;
        }
    }

    // One more 16-byte chunk if `18 <= n - i < 32`.
    if i + 18 <= n {
        let blk16: &[u8; 16] = text[i..i + 16].try_into().unwrap();
        if is_all_ascii(blk16) {
            let out16: &mut [u8; 16] = (&mut tags[i..i + 16]).try_into().unwrap();
            for j in 0..16 {
                out16[j] = classify_ascii_byte(blk16[j]);
            }
        } else {
            classify_chunk16(text, tags, i);
        }
        i += 16;
    }

    // ── scalar tail (< 18 bytes) ──
    while i < n {
        let b = text[i];
        if b & 0xC0 == 0x80 {
            tags[i] = CONT;
            i += 1;
            continue;
        }
        tags[i] = ATOM_TABLES.classify_char(text, i);
        let w = char_len(b);
        let mut j = 1;
        while j < w && i + j < n {
            tags[i + j] = CONT;
            j += 1;
        }
        i += w;
    }
}

/// Classify `text[base..base+len]` (`len <= 64`) into a stack `[u8; 64]` buffer for fused
/// block-at-a-time pre-tokenization. Byte-exact with `classify_safe(text, tags)[base..base+len]`.
#[inline]
pub(crate) fn classify_block_into(text: &[u8], base: usize, len: usize, out: &mut [u8; 64]) {
    let n = text.len();
    let end = base + len;
    let mut i = base;
    let mut o = 0usize;
    while i + 18 <= n && o + 16 <= len {
        classify_chunk16_into(text, i, (&mut out[o..o + 16]).try_into().unwrap());
        i += 16;
        o += 16;
    }
    while i < end {
        let b = text[i];
        if b & 0xC0 == 0x80 {
            out[o] = CONT;
            i += 1;
            o += 1;
            continue;
        }
        out[o] = ATOM_TABLES.classify_char(text, i);
        let w = char_len(b);
        let mut j = 1;
        while j < w && i + j < end {
            out[o + j] = CONT;
            j += 1;
        }
        i += j;
        o += j;
    }
}

/// Classify 16 bytes at `text[i..i+16]` when `i + 18 <= text.len()` (so `b1` and `b2` are in-bounds).
#[inline(always)]
fn classify_chunk16(text: &[u8], tags: &mut [u8], i: usize) {
    classify_chunk16_into(text, i, (&mut tags[i..i + 16]).try_into().unwrap());
}

#[inline(always)]
fn classify_chunk16_into(text: &[u8], i: usize, dst: &mut [u8; 16]) {
    let b0: &[u8; 16] = text[i..i + 16].try_into().unwrap();

    if is_all_ascii(b0) {
        for j in 0..16 {
            dst[j] = classify_ascii_byte(b0[j]);
        }
        return;
    }

    let b1: &[u8; 16] = text[i + 1..i + 17].try_into().unwrap();
    let b2: &[u8; 16] = text[i + 2..i + 18].try_into().unwrap();

    // Base pass: ASCII tags only when at least one ASCII byte is present (skips wasted work on
    // dense CJK/emoji chunks).
    let mut out = [0u8; 16];
    let mut resolved = [false; 16];
    let mut any_ascii = false;
    for &b in b0 {
        any_ascii |= b < 0x80;
    }
    if any_ascii {
        for j in 0..16 {
            out[j] = classify_ascii_byte(b0[j]);
        }
    }

    // ── 2-byte leads (0xC2..=0xDF, i.e. b0 & 0xE0 == 0xC0) ──
    let mut any_lead2 = false;
    for j in 0..16 {
        any_lead2 |= (b0[j] & 0xE0) == 0xC0;
    }
    if any_lead2 {
        for j in 0..16 {
            if (b0[j] & 0xE0) == 0xC0 {
                let grp = ((b0[j] >> 2) & 7) as usize;
                let sub = (b0[j] & 3) as usize;
                let idx = (b1[j] & 0x3F) as usize;
                out[j] = ATOM_TABLES.group_tables[grp][sub][idx];
                resolved[j] = true;
            }
        }
    }

    // ── CJK fast path (leads 0xE3..=0xED): non-short-circuiting bitwise `&`/`|` for SIMD ──
    let mut any_cjk = false;
    for j in 0..16 {
        any_cjk |= b0[j].wrapping_sub(0xE3) <= (0xED - 0xE3);
    }
    if any_cjk {
        for j in 0..16 {
            let c0 = b0[j];
            let c1 = b1[j];
            let c2 = b2[j];

            // Han: E4..=E9 minus E4 B7 xx (U+4DC0..U+4DFF Yijing Hexagram Symbols)
            let han =
                (c0.wrapping_sub(0xE4) <= (0xE9 - 0xE4)) & !((c0 == 0xE4) & (c1 == 0xB7));

            // Hangul Syllables: EB..=EC, or (EA && c1 >= B0), or (ED && c1 <= 9D)
            let hangul = ((c0 == 0xEB) | (c0 == 0xEC))
                | ((c0 == 0xEA) & (c1 >= 0xB0))
                | ((c0 == 0xED) & (c1 <= 0x9D));

            // Kana: E3 [81..=83] xx minus non-letter holes
            let hole_3040 = (c1 == 0x81) & (c2 == 0x80);
            let hole_309x =
                (c1 == 0x82) & ((c2.wrapping_sub(0x97) <= (0x9C - 0x97)) | (c2 == 0xA0));
            let hole_30fb = (c1 == 0x83) & (c2 == 0xBB);
            let kana = (c0 == 0xE3)
                & (c1.wrapping_sub(0x81) <= 2)
                & !(hole_3040 | hole_309x | hole_30fb);

            let is_cjk = han | hangul | kana;
            let cjk_tag = select_u8(han, HAN_TAG, CJK_TAG);
            out[j] = select_u8(is_cjk, cjk_tag, out[j]);
            resolved[j] |= is_cjk;
        }
    }

    // ── 3-byte non-CJK (0xE0..=0xEF and not yet resolved) ──
    let mut any_lead3 = false;
    for j in 0..16 {
        any_lead3 |= (!resolved[j]) & (b0[j].wrapping_sub(0xE0) <= 0x0F);
    }
    if any_lead3 {
        for j in 0..16 {
            if (!resolved[j]) & (b0[j].wrapping_sub(0xE0) <= 0x0F) {
                let block = (b0[j] - 0xE0) as usize * 32 + ((b1[j] >> 1) & 0x1F) as usize;
                let entry = ATOM_TABLES.fast3_idx[block];
                let tag = if entry < 0x80 {
                    entry
                } else {
                    let (lo, hi) = &ATOM_TABLES.fast3_mixed[(entry & 0x7F) as usize];
                    let idx = (b2[j] & 0x3F) as usize;
                    if b1[j] & 1 == 0 { lo[idx] } else { hi[idx] }
                };
                out[j] = tag;
                resolved[j] |= tag != MB;
            }
        }
    }

    // ── 4-byte emoji & CJK Ext-B fast path (lead 0xF0): decidable from already-loaded (b0,b1,b2) ──
    // Eliminates `any_mb` + `decode()` + 11-step `ASTRAL` binary search on ~95% of 4-byte UTF-8:
    //   U+1F300..=U+1F6BF (F0 9F [8C..=9A] xx, 960 emoji)      -> 100% SymOther
    //   U+1F900..=U+1FA3F (F0 9F [A4..=A8] xx, 320 emoji)      -> 100% SymOther
    //   U+20000..=U+29FFF (F0 [A0..=A9] xx xx, 40,960 Ext-B)   -> 100% HanLetter
    let mut any_f0 = false;
    for &b in b0 {
        any_f0 |= b == 0xF0;
    }
    if any_f0 {
        for j in 0..16 {
            let is_f0 = b0[j] == 0xF0;
            let is_emoji = is_f0
                & (b1[j] == 0x9F)
                & ((b2[j].wrapping_sub(0x8C) <= (0x9A - 0x8C))
                    | (b2[j].wrapping_sub(0xA4) <= (0xA8 - 0xA4)));
            let is_ext_b = is_f0 & (b1[j].wrapping_sub(0xA0) <= (0xA9 - 0xA0));
            let is_fast4 = is_emoji | is_ext_b;
            let tag4 = select_u8(is_ext_b, HAN_TAG, Atom::SymOther as u8);
            out[j] = select_u8(is_fast4, tag4, out[j]);
            resolved[j] |= is_fast4;
        }
    }

    // ── Residual multibyte leads -> MB, continuation bytes -> CONT ──
    let mut any_mb = false;
    for j in 0..16 {
        let stray = (b0[j] >= 0xC0) & !resolved[j];
        out[j] = select_u8(stray, MB, out[j]);
        let is_cont = (b0[j] & 0xC0) == 0x80;
        out[j] = select_u8(is_cont, CONT, out[j]);
        any_mb |= out[j] == MB;
    }

    *dst = out;

    // Per-chunk MB fixup (4-byte astral, CJK holes).
    if any_mb {
        for j in 0..16 {
            if dst[j] == MB {
                dst[j] = ATOM_TABLES.classify_char(text, i + j);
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
                classify_ascii_byte(b),
                expected,
                "ASCII mismatch at byte {b:#04x}"
            );
        }
    }
}
