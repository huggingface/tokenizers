//! **cl100k_base** (tiktoken) / Llama-3 -- and byte-for-byte the regex **GLM-4.6** ships:
//! `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
//!
//! Rule 3 caps digit runs at 3 for cl100k / Llama-3 / GLM and 1 for Qwen.
//! A cap of 0 or >= 64 gives an unbounded `\p{N}+`.
//! Qwen3.5 and Qwen3.8 use `[\p{L}\p{M}]+` for letter runs and exclude marks from rule 4.
//!
//! GPT-2 shares the block builder and contraction state machine in [`super::family_gpt`].

use super::family_gpt::{ContractionCarry, build_block};
use crate::classify::Tag;
use crate::{
    BlockOut, DigitRun, TrailingNewline, after_last_nl, bit63, blocks, fill_to_last, scanthru,
    shl1, shr1, to_lead,
};

#[derive(Clone, Copy, Default)]
struct PrevEdge {
    letter: bool,
    digit: bool,
    other: bool,
    whitespace: bool,
    newline: bool,
    space: bool,
}

/// cl100k_base / Llama-3 / GLM-4.6 — rule 3 is `\p{N}{1,3}`.
pub(crate) fn mark_cl100k(text: &[u8], starts: &mut [u64]) {
    cl100k::<false>(text, starts, 3);
}

/// Qwen2 / Qwen3 — cl100k character-for-character except rule 3 is a bare `\p{N}`.
pub(crate) fn mark_qwen(text: &[u8], starts: &mut [u64]) {
    cl100k::<false>(text, starts, 1);
}

/// Qwen3.5 and Qwen3.8 use the Qwen digit rule and include marks in letter runs.
pub(crate) fn mark_qwen35(text: &[u8], starts: &mut [u64]) {
    cl100k::<true>(text, starts, 1);
}

fn cl100k<const INCLUDE_MARK: bool>(text: &[u8], starts: &mut [u64], digit_cap: usize) {
    let text_len = text.len();
    let num_blocks = text_len.div_ceil(64);
    assert!(starts.len() >= num_blocks);
    let mut nl_tail_open = false;
    let mut digit_run = DigitRun::default();
    let mut prev_other_start_smeared = false;
    let mut trailing_nl = TrailingNewline::default();
    let mut contr = ContractionCarry::default();
    let mut prev_edge = PrevEdge::default();

    blocks(
        text_len,
        starts,
        Tag::CONT,
        |block_start, block_len, prev_tag| {
            build_block::<INCLUDE_MARK, true>(text, block_start, block_len, prev_tag)
        },
        |ctx, starts| {
            let (valid_mask, block_len, lead_mask) = (ctx.valid_mask, ctx.block_len, ctx.lead_mask);
            let (letter, digit, newline, space, whitespace, apostrophe, cont) = (
                ctx.current.letter,
                ctx.current.digit,
                ctx.current.newline,
                ctx.current.space,
                ctx.current.whitespace,
                ctx.current.apostrophe,
                ctx.current.cont,
            );
            let other = valid_mask & !(letter | digit | whitespace);

            let next_first_digit = (ctx.next.digit & 1) != 0;
            let next_first_ws = (ctx.next.whitespace & 1) != 0;

            let prev_other = shl1(other, prev_edge.other);
            let prev_ws = shl1(whitespace, prev_edge.whitespace);
            let prev_nl = shl1(newline, prev_edge.newline);

            // ── run starts ─────────────────────────────────────────────────────────────────────
            let other_start = other & lead_mask & !prev_other & !shl1(space, prev_edge.space);
            let whitespace_start = whitespace & lead_mask & !prev_ws;
            // `\s+(?!\S)`: the run's last char opens a token — but not a newline, which
            // `\s*[\r\n]+` has already swallowed.
            let (steal, steal_patch) = to_lead(
                whitespace
                    & !newline
                    & ctx.last_byte_mask
                    & !ctx.eof_mask
                    & !shr1(whitespace, next_first_ws),
                cont,
                ctx.prev_cont,
            );
            let after_nl = after_last_nl(prev_nl, newline, whitespace, lead_mask);

            // ── `[^\r\n\p{L}\p{N}]?\p{L}+`: any non-newline non-letter non-digit char that opens
            // a token is swallowed by a following letter run (`x!abc` → `x`, `!abc`), while one in
            // mid-run is not (`x!!abc` → `x`, `!!`, `abc`).
            let other_start_smeared =
                fill_to_last(shl1(other_start, prev_other_start_smeared) & cont, cont)
                    | other_start;
            let letter_start = letter
                & lead_mask
                & !shl1(letter, prev_edge.letter)
                & !(prev_ws & !prev_nl)
                & !shl1(other_start_smeared, prev_other_start_smeared);

            // ── rule 3 `\p{N}{1,digit_cap}`
            let digit_groups = digit_run.starts(digit_cap, digit, lead_mask, cont, prev_edge.digit);

            // ── the other-run's `[\r\n]*` tail swallows the newlines directly behind it.
            let nl_tail_start =
                ((prev_other & newline & lead_mask) as u128) | u128::from(nl_tail_open);
            let nl_tail_end = scanthru(nl_tail_start, newline as u128);
            let nl_tail_span = nl_tail_end.wrapping_sub(nl_tail_start);

            trailing_nl.retract(
                starts,
                prev_edge.whitespace,
                whitespace,
                newline,
                valid_mask,
            );

            let mut block_starts =
                digit_groups | letter_start | other_start | whitespace_start | after_nl | steal;
            block_starts &= !(nl_tail_span as u64);
            block_starts |= nl_tail_end as u64;

            // ── carries ────────────────────────────────────────────────────────────────────────
            nl_tail_open = nl_tail_end >> 64 != 0;
            digit_run.commit(
                digit_cap,
                digit_groups,
                digit,
                lead_mask,
                valid_mask,
                block_len,
                next_first_digit,
            );
            trailing_nl.commit(
                ctx.block_start,
                after_nl,
                whitespace,
                valid_mask,
                block_len,
                nl_tail_end as u64,
                next_first_ws,
                prev_edge.whitespace,
            );
            prev_other_start_smeared = bit63(other_start_smeared);
            prev_edge = PrevEdge {
                letter: bit63(letter),
                digit: bit63(digit),
                other: bit63(other),
                whitespace: bit63(whitespace),
                newline: bit63(newline),
                space: bit63(space),
            };

            block_starts &= lead_mask;
            if ctx.block_idx == 0 {
                block_starts |= 1;
            }
            block_starts = contr.apply(
                text,
                block_starts,
                apostrophe,
                ctx.block_start,
                text_len,
                true,
            );
            BlockOut {
                starts: block_starts,
                prev_block_patch: steal_patch,
            }
        },
    );
}
