//! Mistral `tekken` (mistral-small-4 / mistral-4). o200k's grammar with two changes: letter tokens
//! take no contraction suffix, and the digit rule is a bare `\p{N}` — one token per digit.
//!
//! The grammar lives in [`super::family_o200k`]; this is o200k's regex at `CONTR = false, DIGITS = 1`.

use crate::Span;

/// Mistral tekken pre-tokenization.
pub(crate) fn split(text: &[u8], starts: &mut [u64], out: &mut [Span]) -> usize {
    super::family_o200k::run::<true, false, 1, false>(text, starts, out)
}
