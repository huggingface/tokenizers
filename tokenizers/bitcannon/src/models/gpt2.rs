//! **GPT-2 / ByteLevel**:
//! `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
//!
//! Contractions are an ALTERNATIVE here (`don't` -> `don`, `'t`), and case-sensitive -- unlike
//! cl100k's `(?i:)`. They are resolved at apostrophe positions via [`ContractionCarry`].
//!
//! The block builder and contraction state machine are shared with cl100k in [`super::family_gpt`].

use super::family_gpt::{ContractionCarry, build_block};
use crate::classify::Tag;
use crate::{BlockOut, bit63, blocks, shl1, shr1, to_lead};

#[derive(Clone, Copy, Default)]
struct PrevEdge {
    letter: bool,
    digit: bool,
    other: bool,
    whitespace: bool,
    space: bool,
}

/// GPT-2 / byte-level pre-tokenization. Populates `starts` (len ≥ `div_ceil(64)`).
pub(crate) fn mark_starts(text: &[u8], starts: &mut [u64]) {
    let text_len = text.len();
    let num_blocks = text_len.div_ceil(64);
    assert!(starts.len() >= num_blocks);
    let mut contr = ContractionCarry::default();
    let mut prev_edge = PrevEdge::default();

    blocks(
        text_len,
        starts,
        Tag::CONT,
        |block_start, block_len, prev_tag| {
            build_block::<false, false>(text, block_start, block_len, prev_tag)
        },
        |ctx, _| {
            let (letter, digit, space, whitespace, apostrophe, cont) = (
                ctx.current.letter,
                ctx.current.digit,
                ctx.current.space,
                ctx.current.whitespace,
                ctx.current.apostrophe,
                ctx.current.cont,
            );
            let other = ctx.valid_mask & !(letter | digit | whitespace);

            let next_first_ws = (ctx.next.whitespace & 1) != 0;
            let prev_space = shl1(space, prev_edge.space);
            let (steal, prev_block_patch) = to_lead(
                whitespace & ctx.last_byte_mask & !ctx.eof_mask & !shr1(whitespace, next_first_ws),
                cont,
                ctx.prev_cont,
            );
            let mut block_starts = ((letter & !shl1(letter, prev_edge.letter) & !prev_space)
                | (digit & !shl1(digit, prev_edge.digit) & !prev_space)
                | (other & !shl1(other, prev_edge.other) & !prev_space)
                | (whitespace & !shl1(whitespace, prev_edge.whitespace))
                | steal)
                & ctx.lead_mask;
            if ctx.block_idx == 0 {
                block_starts |= 1;
            }
            block_starts = contr.apply(
                text,
                block_starts,
                apostrophe,
                ctx.block_start,
                text_len,
                false,
            );

            prev_edge = PrevEdge {
                letter: bit63(letter),
                digit: bit63(digit),
                other: bit63(other),
                whitespace: bit63(whitespace),
                space: bit63(space),
            };
            BlockOut {
                starts: block_starts,
                prev_block_patch,
            }
        },
    );
}
