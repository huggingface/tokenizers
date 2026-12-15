//! **GPT-2 / ByteLevel**:
//! `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
//!
//! Contractions are an ALTERNATIVE here (`don't` -> `don`, `'t`), and case-sensitive -- unlike
//! cl100k's `(?i:)`. They go to `emit_contr`'s scalar escape: a variable-length, case-optional
//! literal alternation that outranks every other arm is miserable in bit algebra and trivial there.
//!
//! The atom table and the class decode are shared with cl100k in [`super::family_gpt`].

use super::family_gpt::{cls, contractions};
use crate::{CODE_CONT, Out, Span, blocks, emit, to_lead};

/// GPT-2 / byte-level pre-tokenization into the `starts` bitmap only (returns `nblk`).
///
/// Pass `tags = &[]` on ASCII-dominant inputs to run the zero-`tags` one-pass SIMD builder
/// directly from `text`, or a pre-classified slice (`tags.len() >= text.len()`) on
/// non-ASCII-dominant inputs where one hoisted `classify` pass is faster.
#[must_use]
pub fn bitcannon_byte_level_starts(
    text: &[u8],
    tags: &[u8],
    starts: &mut [u64],
    _flag: &mut [u64],
) -> usize {
    let ntext = text.len();
    if ntext == 0 {
        return 0;
    }
    let nblk = ntext.div_ceil(64);
    assert!((tags.is_empty() || tags.len() >= ntext) && starts.len() >= nblk);
    let mut carry = (0u64, 0u64);
    blocks(
        ntext,
        &mut *starts,
        None,
        CODE_CONT,
        |base, len, seed| cls(text, tags, base, len, seed),
        |x, _| {
            let (cur, bk) = (&x.cur, &x.bk);
            let (steal, patch) = to_lead(cur.ws & x.lb & !x.eof & !x.fw.ws, cur.cont, x.pv.cont);
            let mut st = ((cur.l & !bk.l & !bk.sp)
                | (cur.n & !bk.n & !bk.sp)
                | (cur.other & !bk.other & !bk.sp)
                | (cur.ws & !bk.ws)
                | steal)
                & cur.lead;
            if x.bi == 0 {
                st |= 1;
            }
            let (opens, inner) = contractions(text, st, cur.apo, x.base, ntext, false, &mut carry);
            st = (st & !inner) | opens;
            Out { st, patch, flag: 0 }
        },
    );
    nblk
}

/// GPT-2 / byte-level pre-tokenization. `starts` and `flag` are scratch bitmaps
/// (len ≥ `text.len().div_ceil(64)`); byte-exact with `bitcannon::fsm_byte_level`.
#[must_use]
pub fn bitcannon_byte_level(
    text: &[u8],
    tags: &[u8],
    starts: &mut [u64],
    flag: &mut [u64],
    out: &mut [Span],
) -> usize {
    let ntext = text.len();
    if ntext == 0 {
        return 0;
    }
    assert!(out.len() >= ntext);
    let nblk = bitcannon_byte_level_starts(text, tags, starts, flag);
    emit(starts, &[], nblk, ntext, out)
}
