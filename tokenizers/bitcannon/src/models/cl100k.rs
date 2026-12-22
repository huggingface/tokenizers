//! **cl100k_base** (tiktoken) / Llama-3 -- and byte-for-byte the regex **GLM-4.6** ships:
//! `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
//!
//! Rule 3 caps digit runs at 3 for cl100k / Llama-3 / GLM and 1 for Qwen.
//! A cap of 0 or >= 64 gives an unbounded `\p{N}+`.
//! Qwen3.5 and Qwen3.8 use `[\p{L}\p{M}]+` for letter runs and exclude marks from rule 4.
//!
//! GPT-2 shares the base atom table and class decoder in [`super::family_gpt`].

use super::family_gpt::{contractions, planes};
use crate::classify::safe::classify_ascii_byte;
use crate::simd::safe::{
    any64_arr, ascii_letter64_arr, eq64_arr, is_all_ascii64, nl64_arr, range64_arr,
};
use crate::{
    Anl, Block, CONT, Digits, Out, Span, blocks, emit, fill_to_last, later_in_run, scanthru, shl1,
    shr1, to_lead,
};

#[derive(Clone, Copy, Default)]
struct Cl100kBlk {
    cont: u64,
    l: u64,
    n: u64,
    nl: u64,
    sp: u64,
    ws: u64,
    apo: u64,
}

impl Block for Cl100kBlk {
    #[inline(always)]
    fn cont(&self) -> u64 {
        self.cont
    }
}

#[inline]
fn build_cl100k<const INCLUDE_MARK: bool, const FUSED: bool>(
    text: &[u8],
    tags: &[u8],
    base: usize,
    len: usize,
    cur_tag: u8,
) -> (Cl100kBlk, u8) {
    if FUSED && len == 64 {
        let chunk: &[u8; 64] = text[base..base + 64].try_into().unwrap();
        if is_all_ascii64(chunk) {
            let l = ascii_letter64_arr(chunk);
            let n = range64_arr(chunk, b'0', 9);
            let sp = eq64_arr(chunk, b' ');
            let ws_ctrl = range64_arr(chunk, 0x09, 4);
            let ws = sp | ws_ctrl;
            let nl = if ws_ctrl != 0 { nl64_arr(chunk) } else { 0 };
            let apo = if any64_arr(chunk, b'\'') {
                eq64_arr(chunk, b'\'')
            } else {
                0
            };
            return (
                Cl100kBlk {
                    cont: 0,
                    l,
                    n,
                    nl,
                    sp,
                    ws,
                    apo,
                },
                classify_ascii_byte(chunk[63]),
            );
        }
    }
    let valid = if len == 64 { !0u64 } else { (1u64 << len) - 1 };
    let (p, last_tag) = planes::<FUSED>(text, tags, base, len, cur_tag);
    let lm = !p.p3 & !p.p2 & valid;
    let mark = lm & p.p1 & p.p0;
    let w = !p.p3 & p.p2;
    (
        Cl100kBlk {
            cont: p.cont,
            l: if INCLUDE_MARK { lm } else { lm & !mark },
            n: w & !p.p1 & !p.p0,
            nl: w & !p.p1 & p.p0,
            sp: w & p.p1 & !p.p0,
            ws: w & (p.p1 | p.p0),
            apo: p.p3 & !p.p2 & !p.p1 & !p.p0,
        },
        last_tag,
    )
}

/// cl100k_base / Llama-3 / GLM-4.6 — rule 3 is `\p{N}{1,3}`.
/// Pass `tags = &[]` (or call [`bitcannon_cl100k_fused`]) to skip the separate `classify` pass.
#[must_use]
pub fn bitcannon_cl100k(
    text: &[u8],
    tags: &[u8],
    starts: &mut [u64],
    _flag: &mut [u64],
    out: &mut [Span],
) -> usize {
    if tags.is_empty() {
        cl100k::<false, true>(text, tags, starts, out, 3)
    } else {
        cl100k::<false, false>(text, tags, starts, out, 3)
    }
}

/// Fused cl100k_base / Llama-3 / GLM-4.6 pre-tokenization with zero `tags` buffer.
#[must_use]
pub fn bitcannon_cl100k_fused(text: &[u8], starts: &mut [u64], out: &mut [Span]) -> usize {
    cl100k::<false, true>(text, &[], starts, out, 3)
}

/// Qwen2 / Qwen3 — cl100k character-for-character except rule 3 is a bare `\p{N}`.
#[must_use]
pub fn bitcannon_qwen(
    text: &[u8],
    tags: &[u8],
    starts: &mut [u64],
    _flag: &mut [u64],
    out: &mut [Span],
) -> usize {
    if tags.is_empty() {
        cl100k::<false, true>(text, tags, starts, out, 1)
    } else {
        cl100k::<false, false>(text, tags, starts, out, 1)
    }
}

/// Fused Qwen2 / Qwen3 pre-tokenization with zero `tags` buffer.
#[must_use]
pub fn bitcannon_qwen_fused(text: &[u8], starts: &mut [u64], out: &mut [Span]) -> usize {
    cl100k::<false, true>(text, &[], starts, out, 1)
}

/// Qwen3.5 and Qwen3.8 use the Qwen digit rule and include marks in letter runs.
#[must_use]
pub fn bitcannon_qwen35(text: &[u8], tags: &[u8], starts: &mut [u64], out: &mut [Span]) -> usize {
    if tags.is_empty() {
        cl100k::<true, true>(text, tags, starts, out, 1)
    } else {
        cl100k::<true, false>(text, tags, starts, out, 1)
    }
}

/// Fused Qwen3.5 / Qwen3.8 pre-tokenization with zero `tags` buffer.
#[must_use]
pub fn bitcannon_qwen35_fused(text: &[u8], starts: &mut [u64], out: &mut [Span]) -> usize {
    cl100k::<true, true>(text, &[], starts, out, 1)
}

fn cl100k<const INCLUDE_MARK: bool, const FUSED: bool>(
    text: &[u8],
    tags: &[u8],
    starts: &mut [u64],
    out: &mut [Span],
    digit_cap: usize,
) -> usize {
    let ntext = text.len();
    if ntext == 0 {
        return 0;
    }
    let nblk = ntext.div_ceil(64);
    assert!((FUSED || tags.len() >= ntext) && starts.len() >= nblk && out.len() >= ntext);
    let mut nl_run = false;
    let mut dig = Digits::default();
    let mut prev_osf = false; // previous block's last byte belonged to a token-opening "other" char
    let mut anl = Anl::default();

    let mut carry = (0u64, 0u64);
    let (mut pv_l, mut pv_n, mut pv_other, mut pv_ws, mut pv_nl, mut pv_sp) =
        (false, false, false, false, false, false);
    blocks(
        ntext,
        &mut *starts,
        CONT,
        |base, len, seed| build_cl100k::<INCLUDE_MARK, FUSED>(text, tags, base, len, seed),
        |x, starts| {
            let (valid, len, lead) = (x.valid, x.len, x.lead);
            let (l, n, nl, sp, ws, apo, cont) = (
                x.cur.l, x.cur.n, x.cur.nl, x.cur.sp, x.cur.ws, x.cur.apo, x.cur.cont,
            );
            let other = valid & !(l | n | ws);

            let nx_n = (x.nx.n & 1) != 0;
            let nx_ws = (x.nx.ws & 1) != 0;

            let bk_other = shl1(other, pv_other);
            let bk_ws = shl1(ws, pv_ws);
            let bk_nl = shl1(nl, pv_nl);

            // ── run starts ─────────────────────────────────────────────────────────────────────
            let o_start = other & lead & !bk_other & !shl1(sp, pv_sp); // ` ?[^\s\p{L}\p{N}]+`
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

            // ── `[^\r\n\p{L}\p{N}]?\p{L}+`: the prefix is ANY non-newline non-letter non-digit
            // char, not just a space — so a punctuation char that opens a token is swallowed by a
            // following letter run (`x!abc` → `x`, `!abc`), while one in mid-run is not (`x!!abc`
            // → `x`, `!!`, `abc`), because the greedy other-run already owns it.
            let osf =
                fill_to_last(((o_start << 1) | u64::from(prev_osf)) & cont, cont) | o_start;
            let l_start =
                l & lead & !shl1(l, pv_l) & !(bk_ws & !bk_nl) & !((osf << 1) | u64::from(prev_osf));

            // ── rule 3 `\p{N}{1,digit_cap}`
            let groups = dig.starts(digit_cap, n, lead, cont, pv_n);

            // ── the other-run's `[\r\n]*` tail swallows the newlines directly behind it.
            let nl_m = ((bk_other & nl & lead) as u128) | u128::from(nl_run);
            let nl_e = scanthru(nl_m, nl as u128);
            let nl_span = nl_e.wrapping_sub(nl_m);

            anl.retract(starts, pv_ws, ws, nl, valid);

            let mut st = groups | l_start | o_start | ws_start | after_nl | steal;
            st &= !(nl_span as u64);
            st |= nl_e as u64;

            // ── carries ────────────────────────────────────────────────────────────────────────
            nl_run = nl_e >> 64 != 0;
            dig.commit(digit_cap, groups, n, lead, valid, len, nx_n);
            anl.commit(
                x.base,
                after_nl,
                ws,
                valid,
                len,
                nl_e as u64,
                nx_ws,
                pv_ws,
            );
            prev_osf = osf >> (len - 1) & 1 != 0;
            pv_l = l >> 63 != 0;
            pv_n = n >> 63 != 0;
            pv_other = other >> 63 != 0;
            pv_ws = ws >> 63 != 0;
            pv_nl = nl >> 63 != 0;
            pv_sp = sp >> 63 != 0;

            st &= lead;
            if x.bi == 0 {
                st |= 1;
            }
            // the contraction alternative: `'s` is its own token, so the char after it opens one
            if (st & apo) != 0 || carry.0 != 0 || carry.1 != 0 {
                let (opens, inner) = contractions(text, st, apo, x.base, ntext, true, &mut carry);
                st = (st & !inner) | opens;
            }
            Out {
                st,
                patch: steal_patch,
            }
        },
    );
    emit(starts, &[], nblk, ntext, out)
}
