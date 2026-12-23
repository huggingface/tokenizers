//! **GPT-2 / ByteLevel**:
//! `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
//!
//! Contractions are an ALTERNATIVE here (`don't` -> `don`, `'t`), and case-sensitive -- unlike
//! cl100k's `(?i:)`. They are resolved at apostrophe positions via [`ContractionCarry`].
//!
//! The block builder and contraction state machine are shared with cl100k in [`super::family_gpt`].

use super::family_gpt::{ContractionCarry, build_block};
use crate::classify::Tag;
use crate::{Out, Span, bit63, blocks, emit_spans, shl1, shr1, to_lead};

#[derive(Clone, Copy, Default)]
struct PrevEdge {
    l: bool,
    n: bool,
    other: bool,
    ws: bool,
    sp: bool,
}

/// GPT-2 / byte-level pre-tokenization. `starts` is a scratch bitmap (len ≥ `div_ceil(64)`).
pub(crate) fn split(text: &[u8], starts: &mut [u64], out: &mut [Span]) -> usize {
    let ntext = text.len();
    if ntext == 0 {
        return 0;
    }
    let nblk = ntext.div_ceil(64);
    assert!(starts.len() >= nblk && out.len() >= ntext);
    let mut contr = ContractionCarry::default();
    let mut pv = PrevEdge::default();

    blocks(
        ntext,
        starts,
        Tag::CONT,
        |base, len, seed| build_block::<false, false>(text, base, len, seed),
        |x, _| {
            let (l, n, sp, ws, apo, cont) = (
                x.cur.l, x.cur.n, x.cur.sp, x.cur.ws, x.cur.apo, x.cur.cont,
            );
            let other = x.valid & !(l | n | ws);

            let nx_ws = (x.nx.ws & 1) != 0;
            let bk_sp = shl1(sp, pv.sp);
            let (steal, patch) =
                to_lead(ws & x.lb & !x.eof & !shr1(ws, nx_ws), cont, x.pv_cont);
            let mut st = ((l & !shl1(l, pv.l) & !bk_sp)
                | (n & !shl1(n, pv.n) & !bk_sp)
                | (other & !shl1(other, pv.other) & !bk_sp)
                | (ws & !shl1(ws, pv.ws))
                | steal)
                & x.lead;
            if x.bi == 0 {
                st |= 1;
            }
            st = contr.apply(text, st, apo, x.base, ntext, false);

            pv = PrevEdge {
                l: bit63(l),
                n: bit63(n),
                other: bit63(other),
                ws: bit63(ws),
                sp: bit63(sp),
            };
            Out { st, patch }
        },
    );
    emit_spans(starts, nblk, ntext, out)
}
