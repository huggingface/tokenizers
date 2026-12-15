//! kimi-k2 / k3 — `moonshotai/Kimi-K2-Instruct`'s `tokenization_kimi.py` `pat_str`. o200k plus a
//! leading `[\p{Han}]+` arm, Han subtracted from both letter classes, and a `[\r\n]*` rule-4 tail
//! (o200k has `[\r\n/]*`). Kimi ships `tiktoken.model` rather than a `tokenizer.json`, so this is
//! the pattern as a converted tokenizer would spell it.
//!
//! The grammar lives in [`super::family_o200k`]; this is o200k's regex with `HAN = true`, which
//! routes Script=Han (atom refinement 3) to its own LUT codes and drops `/` from the rule-4 tail.

use crate::{AUX_NONE, Span};

/// kimi-k2 pre-tokenization into `starts` bitmap only (returns `nblk`).
///
/// Pass `tags = &[]` on ASCII-dominant inputs for the zero-`tags` fused SIMD path, or a
/// pre-classified slice (`tags.len() >= text.len()`) on non-ASCII-dominant inputs.
#[must_use]
pub fn bitcannon_kimi_starts(
    text: &[u8],
    tags: &[u8],
    starts: &mut [u64],
    flag: &mut [u64],
    later: &mut [u64],
) -> usize {
    super::family_o200k::run_starts::<{ AUX_NONE }, true, 3, true>(text, tags, starts, flag, later)
}

/// kimi-k2 pre-tokenization.
#[must_use]
pub fn bitcannon_kimi(
    text: &[u8],
    tags: &[u8],
    starts: &mut [u64],
    flag: &mut [u64],
    later: &mut [u64],
    out: &mut [Span],
) -> usize {
    super::family_o200k::run::<{ AUX_NONE }, true, 3, true>(text, tags, starts, flag, later, out)
}
