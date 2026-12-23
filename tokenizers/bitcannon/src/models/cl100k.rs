//! **cl100k_base** (tiktoken) / Llama-3 -- and byte-for-byte the regex **GLM-4.6** ships:
//! `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
//!
//! Rule 3 caps digit runs at 3 for cl100k / Llama-3 / GLM and 1 for Qwen.
//! A cap of 0 or >= 64 gives an unbounded `\p{N}+`.
//! Qwen3.5 and Qwen3.8 use `[\p{L}\p{M}]+` for letter runs and exclude marks from rule 4.
//!
//! GPT-2 shares the block builder and contraction state machine in [`super::family_gpt`].

use super::family_gpt::{ContractionCarry, build_block};
use crate::{
    CONT, DigitRun, Out, Span, TrailingNewline, blocks, emit_spans, fill_to_last, later_in_run,
    scanthru, shl1, shr1, to_lead,
};

#[derive(Clone, Copy, Default)]
struct PrevEdge {
    l: bool,
    n: bool,
    other: bool,
    ws: bool,
    nl: bool,
    sp: bool,
}

/// cl100k_base / Llama-3 / GLM-4.6 — rule 3 is `\p{N}{1,3}`.
pub(crate) fn split_cl100k(text: &[u8], starts: &mut [u64], out: &mut [Span]) -> usize {
    cl100k::<false>(text, starts, out, 3)
}

/// Qwen2 / Qwen3 — cl100k character-for-character except rule 3 is a bare `\p{N}`.
pub(crate) fn split_qwen(text: &[u8], starts: &mut [u64], out: &mut [Span]) -> usize {
    cl100k::<false>(text, starts, out, 1)
}

/// Qwen3.5 and Qwen3.8 use the Qwen digit rule and include marks in letter runs.
pub(crate) fn split_qwen35(text: &[u8], starts: &mut [u64], out: &mut [Span]) -> usize {
    cl100k::<true>(text, starts, out, 1)
}

fn cl100k<const INCLUDE_MARK: bool>(
    text: &[u8],
    starts: &mut [u64],
    out: &mut [Span],
    digit_cap: usize,
) -> usize {
    let ntext = text.len();
    if ntext == 0 {
        return 0;
    }
    let nblk = ntext.div_ceil(64);
    assert!(starts.len() >= nblk && out.len() >= ntext);
    let mut nl_run = false;
    let mut dig = DigitRun::default();
    let mut prev_osf = false; // previous block's last byte belonged to a token-opening "other" char
    let mut anl = TrailingNewline::default();
    let mut contr = ContractionCarry::default();
    let mut pv = PrevEdge::default();

    blocks(
        ntext,
        starts,
        CONT,
        |base, len, seed| build_block::<INCLUDE_MARK, true>(text, base, len, seed),
        |x, starts| {
            let (valid, len, lead) = (x.valid, x.len, x.lead);
            let (l, n, nl, sp, ws, apo, cont) = (
                x.cur.l, x.cur.n, x.cur.nl, x.cur.sp, x.cur.ws, x.cur.apo, x.cur.cont,
            );
            let other = valid & !(l | n | ws);

            let nx_n = (x.nx.n & 1) != 0;
            let nx_ws = (x.nx.ws & 1) != 0;

            let bk_other = shl1(other, pv.other);
            let bk_ws = shl1(ws, pv.ws);
            let bk_nl = shl1(nl, pv.nl);

            // ── run starts ─────────────────────────────────────────────────────────────────────
            let o_start = other & lead & !bk_other & !shl1(sp, pv.sp); // ` ?[^\s\p{L}\p{N}]+`
            let ws_start = ws & lead & !bk_ws;
            // `\s+(?!\S)`: the run's last char opens a token — but not a newline, which
            // `\s*[\r\n]+` has already swallowed.
            let (steal, steal_patch) =
                to_lead(ws & !nl & x.lb & !x.eof & !shr1(ws, nx_ws), cont, x.pv_cont);
            // `\s*[\r\n]+` runs through the run's LAST newline, so a token opens right after it
            // unless a further newline still follows inside the run (backward scan → reversal).
            let anl_cand = bk_nl & ws & lead;
            let after_nl = if anl_cand != 0 {
                anl_cand & !later_in_run(nl, ws)
            } else {
                0
            };

            // ── `[^\r\n\p{L}\p{N}]?\p{L}+`: any non-newline non-letter non-digit char that opens
            // a token is swallowed by a following letter run (`x!abc` → `x`, `!abc`), while one in
            // mid-run is not (`x!!abc` → `x`, `!!`, `abc`).
            let osf = fill_to_last(shl1(o_start, prev_osf) & cont, cont) | o_start;
            let l_start =
                l & lead & !shl1(l, pv.l) & !(bk_ws & !bk_nl) & !shl1(osf, prev_osf);

            // ── rule 3 `\p{N}{1,digit_cap}`
            let groups = dig.starts(digit_cap, n, lead, cont, pv.n);

            // ── the other-run's `[\r\n]*` tail swallows the newlines directly behind it.
            let nl_m = ((bk_other & nl & lead) as u128) | u128::from(nl_run);
            let nl_e = scanthru(nl_m, nl as u128);
            let nl_span = nl_e.wrapping_sub(nl_m);

            anl.retract(starts, pv.ws, ws, nl, valid);

            let mut st = groups | l_start | o_start | ws_start | after_nl | steal;
            st &= !(nl_span as u64);
            st |= nl_e as u64;

            // ── carries ────────────────────────────────────────────────────────────────────────
            nl_run = nl_e >> 64 != 0;
            dig.commit(digit_cap, groups, n, lead, valid, len, nx_n);
            anl.commit(x.base, after_nl, ws, valid, len, nl_e as u64, nx_ws, pv.ws);
            prev_osf = osf >> (len - 1) & 1 != 0;
            pv = PrevEdge {
                l: l >> 63 != 0,
                n: n >> 63 != 0,
                other: other >> 63 != 0,
                ws: ws >> 63 != 0,
                nl: nl >> 63 != 0,
                sp: sp >> 63 != 0,
            };

            st &= lead;
            if x.bi == 0 {
                st |= 1;
            }
            st = contr.apply(text, st, apo, x.base, ntext, true);
            Out {
                st,
                patch: steal_patch,
            }
        },
    );
    emit_spans(starts, nblk, ntext, out)
}
