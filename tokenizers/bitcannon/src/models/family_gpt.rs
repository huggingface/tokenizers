//! Shared block builder and contraction state machine for **GPT-2 / ByteLevel** and **cl100k_base**.
//!
//! Both grammars decode the same core character classes (`letter`, `digit`, `space`, `whitespace`,
//! `apostrophe`, plus `newline` for cl100k). Their rules genuinely differ (cl100k has `\s*[\r\n]+`
//! and a `[^\r\n\p{L}\p{N}]?` letter prefix; GPT-2 has neither and treats newlines as ordinary
//! whitespace), so they stay in their own modules while sharing [`build_block`] and
//! [`ContractionCarry`].

use crate::classify::{Tag, classify_ascii_byte};
use crate::simd::{ascii_letter64_arr, eq64_arr, is_all_ascii64, nl64_arr, range64_arr};
use crate::{Block, build_block_tags, contr_len, plane};

/// Compact per-block class streams for GPT-2 / cl100k (`other = valid_mask & !(letter | digit | whitespace)`).
#[derive(Clone, Copy, Default)]
pub(crate) struct GptBlock {
    pub cont: u64,
    pub letter: u64,
    pub digit: u64,
    pub newline: u64,
    pub space: u64,
    pub whitespace: u64,
    pub apostrophe: u64,
}

impl Block for GptBlock {
    #[inline(always)]
    fn cont(&self) -> u64 {
        self.cont
    }
}

/// Extract one block's class streams directly from raw bytes on pure-ASCII 64B blocks, or from
/// orthogonal bit-field tags on non-ASCII / tail blocks.
///
/// When `INCLUDE_MARK` is true (Qwen3.5/3.8), `\p{M}` joins `letter` instead of `other`.
/// When `NEED_NL` is false (GPT-2), `newline` constant-folds to `0`.
#[inline]
pub(crate) fn build_block<const INCLUDE_MARK: bool, const NEED_NL: bool>(
    text: &[u8],
    block_start: usize,
    block_len: usize,
    prev_tag: Tag,
) -> (GptBlock, Tag) {
    if block_len == 64 {
        let chunk: &[u8; 64] = text[block_start..block_start + 64].try_into().unwrap();
        if is_all_ascii64(chunk) {
            let letter = ascii_letter64_arr(chunk);
            let digit = range64_arr(chunk, b'0', 9);
            let space = eq64_arr(chunk, b' ');
            let whitespace = space | range64_arr(chunk, 0x09, 4);
            // Why unconditional `nl64_arr` / `eq64_arr`: English prose has `\n` in ~43% and `'`
            // in ~78% of 64B blocks; gating on `if ws_ctrl != 0` or `if any64_arr` triggers
            // 50/50 branch mispredicts (-12% to -19% on Apple M3).
            let newline = if NEED_NL { nl64_arr(chunk) } else { 0 };
            let apostrophe = eq64_arr(chunk, b'\'');
            return (
                GptBlock {
                    cont: 0,
                    letter,
                    digit,
                    newline,
                    space,
                    whitespace,
                    apostrophe,
                },
                classify_ascii_byte(chunk[63]),
            );
        }
    }
    let valid_mask = if block_len == 64 {
        !0u64
    } else {
        (1u64 << block_len) - 1
    };
    let (planes, last_tag) =
        build_block_tags::<false>(text, block_start, block_len, plane::LO4, prev_tag, false);
    let letter_or_mark = !planes.code_bit3 & !planes.code_bit2 & valid_mask;
    let mark = letter_or_mark & planes.code_bit1 & planes.code_bit0;
    let num_or_ws = !planes.code_bit3 & planes.code_bit2;
    (
        GptBlock {
            cont: planes.is_cont,
            letter: if INCLUDE_MARK {
                letter_or_mark
            } else {
                letter_or_mark & !mark
            },
            digit: num_or_ws & !planes.code_bit1 & !planes.code_bit0,
            newline: if NEED_NL {
                num_or_ws & !planes.code_bit1 & planes.code_bit0
            } else {
                0
            },
            space: num_or_ws & planes.code_bit1 & !planes.code_bit0,
            whitespace: num_or_ws & (planes.code_bit1 | planes.code_bit0),
            apostrophe: planes.code_bit3
                & !planes.code_bit2
                & !planes.code_bit1
                & !planes.code_bit0,
        },
        last_tag,
    )
}

/// Cross-block carry for the contraction **alternative** `(?i:)?'s|'t|'re|'ve|'m|'ll|'d`.
///
/// When a 2- or 3-byte contraction straddles a 64-byte block boundary, its suppressed interior
/// positions (`inner`) and the forced token start just past it (`opens`) spill into the next block.
#[derive(Clone, Copy, Default)]
pub(crate) struct ContractionCarry {
    opens: u64,
    inner: u64,
}

impl ContractionCarry {
    /// Apply any carried contraction spillover and resolve contractions starting at
    /// `starts & apostrophe` in this block, returning the updated token-start bitmap.
    #[inline]
    pub(crate) fn apply(
        &mut self,
        text: &[u8],
        starts: u64,
        apostrophe: u64,
        block_start: usize,
        text_len: usize,
        case_insensitive: bool,
    ) -> u64 {
        let (mut opens, mut inner) = (self.opens, self.inner);
        *self = Self::default();
        let mut candidates = starts & apostrophe;
        while candidates != 0 {
            let bit_idx = candidates.trailing_zeros() as usize;
            candidates &= candidates - 1;
            let byte_pos = block_start + bit_idx;
            let match_len = contr_len(text, byte_pos, case_insensitive);
            if match_len == 0 {
                continue;
            }
            let match_end = bit_idx + match_len;
            // The interior `(byte_pos, byte_pos + match_len)` opens nothing.
            if bit_idx + 1 < 64 {
                let up = if match_end >= 64 {
                    !0u64
                } else {
                    (1u64 << match_end) - 1
                };
                inner |= up & !((1u64 << (bit_idx + 1)) - 1);
            }
            if match_end > 64 {
                self.inner |= (1u64 << (match_end - 64)) - 1;
            }
            // The char right after the contraction opens the next token.
            if byte_pos + match_len < text_len {
                if match_end < 64 {
                    opens |= 1u64 << match_end;
                } else {
                    self.opens |= 1u64 << (match_end - 64);
                }
            }
        }
        (starts & !inner) | opens
    }
}
