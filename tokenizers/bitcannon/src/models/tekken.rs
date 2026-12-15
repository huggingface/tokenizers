//! Mistral `tekken` (mistral-small-4 / mistral-4). o200k's grammar with two changes: letter tokens
//! take no contraction suffix, and the digit rule is a bare `\p{N}` — one token per digit.
//!
//! The grammar lives in [`super::family_o200k`]; this is o200k's regex at `CONTR = false, DIGITS = 1`.

use crate::{AUX_SLASH, Span};

/// Mistral tekken pre-tokenization into `starts` bitmap only (returns `nblk`).
///
/// Pass `tags = &[]` on ASCII-dominant inputs for the zero-`tags` fused SIMD path, or a
/// pre-classified slice (`tags.len() >= text.len()`) on non-ASCII-dominant inputs.
#[must_use]
pub fn bitcannon_tekken_starts(
    text: &[u8],
    tags: &[u8],
    starts: &mut [u64],
    flag: &mut [u64],
    later: &mut [u64],
) -> usize {
    super::family_o200k::run_starts::<{ AUX_SLASH }, false, 1, false>(
        text, tags, starts, flag, later,
    )
}

/// Mistral tekken pre-tokenization.
#[must_use]
pub fn bitcannon_tekken(
    text: &[u8],
    tags: &[u8],
    starts: &mut [u64],
    flag: &mut [u64],
    later: &mut [u64],
    out: &mut [Span],
) -> usize {
    super::family_o200k::run::<{ AUX_SLASH }, false, 1, false>(text, tags, starts, flag, later, out)
}
