//! **GPT-2 / ByteLevel**:
//! `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
//!
//! Contractions are an ALTERNATIVE here (`don't` -> `don`, `'t`), and case-sensitive -- unlike
//! cl100k's `(?i:)`. They go to `emit_contr`'s scalar escape: a variable-length, case-optional
//! literal alternation that outranks every other arm is miserable in bit algebra and trivial there.
//!
//! The atom table and the class decode are shared with cl100k in [`super::family_gpt`].

use super::family_gpt::{contractions, planes};
use crate::{CONT, Out, Span, blocks, emit, shl1, shr1, to_lead};

/// GPT-2 / byte-level pre-tokenization. `starts` is a scratch bitmap (len ≥ `div_ceil(64)`).
/// Pass `tags = &[]` (or call [`bitcannon_byte_level_fused`]) to skip the separate `classify` pass.
#[must_use]
pub fn bitcannon_byte_level(
    text: &[u8],
    tags: &[u8],
    starts: &mut [u64],
    _flag: &mut [u64],
    out: &mut [Span],
) -> usize {
    if tags.is_empty() {
        byte_level_inner::<true>(text, tags, starts, out)
    } else {
        byte_level_inner::<false>(text, tags, starts, out)
    }
}

/// Fused GPT-2 / byte-level pre-tokenization with zero `tags` buffer.
#[must_use]
pub fn bitcannon_byte_level_fused(text: &[u8], starts: &mut [u64], out: &mut [Span]) -> usize {
    byte_level_inner::<true>(text, &[], starts, out)
}

fn byte_level_inner<const FUSED: bool>(
    text: &[u8],
    tags: &[u8],
    starts: &mut [u64],
    out: &mut [Span],
) -> usize {
    let ntext = text.len();
    if ntext == 0 {
        return 0;
    }
    let nblk = ntext.div_ceil(64);
    assert!((FUSED || tags.len() >= ntext) && starts.len() >= nblk && out.len() >= ntext);
    let mut carry = (0u64, 0u64);
    let (mut pv_l, mut pv_n, mut pv_other, mut pv_ws, mut pv_sp) =
        (false, false, false, false, false);
    blocks(
        ntext,
        &mut *starts,
        CONT,
        |base, len, seed| planes::<FUSED>(text, tags, base, len, seed),
        |x, _| {
            let (p0, p1, p2, p3, cont) = (x.cur.p0, x.cur.p1, x.cur.p2, x.cur.p3, x.cur.cont);
            let lm = !p3 & !p2 & x.valid;
            let mark = lm & p1 & p0;
            let l = lm & !mark;
            let other = p3 | mark;
            let w = !p3 & p2;
            let n = w & !p1 & !p0;
            let sp = w & p1 & !p0;
            let ws = w & (p1 | p0);
            let apo = p3 & !p2 & !p1 & !p0;

            let nx_ws = ((!x.nx.p3 & x.nx.p2 & (x.nx.p1 | x.nx.p0)) & 1) != 0;
            let bk_sp = shl1(sp, pv_sp);
            // `\s+(?!\S)` hands the run's LAST whitespace char to whatever follows: as a ` ?`
            // prefix if it is a space, else as a token of its own. Either way it opens a token —
            // unless the run ends the input, where plain `\s+` takes the lot. GPT-2 has no
            // `[\r\n]` rule, so unlike cl100k a newline is ordinary whitespace here and can be
            // the stolen char.
            let (steal, patch) =
                to_lead(ws & x.lb & !x.eof & !shr1(ws, nx_ws), cont, x.pv_cont);
            // every alternative but the contraction is ` ?X+` over a class run, so a token opens
            // at each run start — pushed back one char when a literal space sits in front of it.
            let mut st = ((l & !shl1(l, pv_l) & !bk_sp)
                | (n & !shl1(n, pv_n) & !bk_sp)
                | (other & !shl1(other, pv_other) & !bk_sp)
                | (ws & !shl1(ws, pv_ws))
                | steal)
                & x.lead;
            if x.bi == 0 {
                st |= 1;
            }
            // the contraction alternative: `'s` is its own token, so the char after it opens one
            let (opens, inner) = contractions(text, st, apo, x.base, ntext, false, &mut carry);
            st = (st & !inner) | opens;

            pv_l = l >> 63 != 0;
            pv_n = n >> 63 != 0;
            pv_other = other >> 63 != 0;
            pv_ws = ws >> 63 != 0;
            pv_sp = sp >> 63 != 0;
            Out { st, patch }
        },
    );
    emit(starts, &[], nblk, ntext, out)
}
