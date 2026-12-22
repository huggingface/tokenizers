//! The atom table and class streams shared by **GPT-2 / ByteLevel** and **cl100k_base**.
//!
//! Both grammars fold the 16 atoms into the same dense 3-bit code and decode the same seven class
//! streams — the tables and the decode were byte-identical in both files. Their *rules* genuinely
//! differ (cl100k has `\s*[\r\n]+` and a `[^\r\n\p{L}\p{N}]?` letter prefix; GPT-2 has neither, and
//! treats a newline as ordinary whitespace), so the grammars stay in their own modules.

use crate::classify::safe::classify_ascii_byte;
use crate::simd::safe::{ascii_letter64_arr, eq64_arr, is_all_ascii64, nl64_arr, range64_arr};
use crate::{AUX_NONE, build_block_tags, build_block_tags_fused, contr_len};

streams!(
    /// One block's class streams. `other` folds the apostrophe code back in; only `l` needs the
    /// `valid` mask, since past the block end every plane reads 0 (`lo = 0`).
    Cls {
        lead,
        cont,
        l,
        n,
        other,
        nl,
        sp,
        ws,
        apo
    }
);

/// Build one block's streams directly from bit-field tags (when `!FUSED`) or directly from `text`
/// (when `FUSED`, using the pure-ASCII 64B range→bitmask fast path and a stack `[u8; 64]` fallback
/// on non-ASCII/tail blocks). When `INCLUDE_MARK` is true (Qwen3.5/3.8), `\p{M}` joins `l`.
pub(crate) fn cls<const INCLUDE_MARK: bool, const FUSED: bool>(
    text: &[u8],
    tags: &[u8],
    base: usize,
    len: usize,
    cur_tag: u8,
) -> (Cls, u8) {
    if FUSED && len == 64 {
        let chunk: &[u8; 64] = text[base..base + 64].try_into().unwrap();
        if is_all_ascii64(chunk) {
            let l = ascii_letter64_arr(chunk);
            let n = range64_arr(chunk, b'0', 9);
            let sp = eq64_arr(chunk, b' ');
            let nl = nl64_arr(chunk);
            let ws = range64_arr(chunk, 0x09, 4) | sp;
            let apo = eq64_arr(chunk, b'\'');
            let c = Cls {
                lead: !0u64,
                cont: 0,
                l,
                n,
                other: !(l | n | ws),
                nl,
                sp,
                ws,
                apo,
            };
            return (c, classify_ascii_byte(chunk[63]));
        }
    }
    let valid = if len == 64 { !0u64 } else { (1u64 << len) - 1 };
    let (b, last_tag) = if FUSED {
        build_block_tags_fused::<{ AUX_NONE }>(text, base, len, 0x0F, cur_tag, false)
    } else {
        build_block_tags::<{ AUX_NONE }>(text, tags, base, len, 0x0F, cur_tag, false)
    };
    let (p0, p1, p2, p3) = (b.p0, b.p1, b.p2, b.p3);
    let lm = !p3 & !p2 & valid;
    let mark = lm & p1 & p0;
    let l = if INCLUDE_MARK { lm } else { lm & !mark };
    let oth_base = p3 & !p2;
    let other = if INCLUDE_MARK { oth_base } else { oth_base | mark };
    let w = !p3 & p2;
    let c = Cls {
        lead: valid & !b.cont,
        cont: b.cont,
        l,
        n: w & !p1 & !p0,
        other,
        nl: w & !p1 & p0,
        sp: w & p1 & !p0,
        ws: w & (p1 | p0),
        apo: oth_base & !p1 & !p0,
    };
    (c, last_tag)
}

/// The contraction **alternative** `(?i:)?'s|'t|'re|'ve|'m|'ll|'d` — its own token here, unlike
/// o200k where it is a suffix glued onto the letter before it.
///
/// An apostrophe that opens a token starts one, which rule 4 already gives us. Two things are left:
/// the literal is ONE token, so nothing inside it may start another (`'s` must not split into `'`
/// and `s`), and the token ends after the literal, so the next char opens one. Apostrophes are
/// 0.1–0.7% of bytes, so the literal is read scalar-side at the few marked positions rather than as
/// a stream per suffix letter.
///
/// Chaining (`'re've`, `y'all'd've`) needs no loop: the char after a contraction is another
/// apostrophe, whose predecessor is a letter, so it is already a run start in `st`.
///
/// Returns `(opens, inner)` for this block; `carry` takes whatever landed past the edge.
pub(crate) fn contractions(
    text: &[u8],
    st: u64,
    apo: u64,
    base: usize,
    ntext: usize,
    ci: bool,
    carry: &mut (u64, u64),
) -> (u64, u64) {
    let (mut opens, mut inner) = *carry;
    *carry = (0, 0);
    let mut a = st & apo;
    while a != 0 {
        let j = a.trailing_zeros() as usize;
        a &= a - 1;
        let p = base + j;
        let k = contr_len(text, p, ci);
        if k == 0 {
            continue;
        }
        let hi = j + k; // one past the literal
        // the interior `(p, p + k)` opens nothing
        if j + 1 < 64 {
            let up = if hi >= 64 { !0u64 } else { (1u64 << hi) - 1 };
            inner |= up & !((1u64 << (j + 1)) - 1);
        }
        if hi > 64 {
            carry.1 |= (1u64 << (hi - 64)) - 1;
        }
        // ...and the char after it starts the next token
        if p + k < ntext {
            if hi < 64 {
                opens |= 1u64 << hi;
            } else {
                carry.0 |= 1u64 << (hi - 64);
            }
        }
    }
    (opens, inner)
}
