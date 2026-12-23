//! The class-run family: `\w+|[^\w\s]+`, BERT's basic split, digit runs, punctuation isolation.
//! Not regex-shaped -- these cut where the atom class changes, so one shape
//! (`class_runs_into<DROP, ISOLATE, KEEP_A>`) covers all of them. Plus `CharDelimiterSplit`, the
//! only one that keys on a literal char rather than an atom class.

use crate::classify::{CONT, classify_ascii_byte, mask};
use crate::simd::safe::{ascii_letter64_arr, eq64_arr, is_all_ascii64, range64_arr};
use crate::{AUX_NONE, Scratch, Span, Splitter, TagBlk, build_block_tags, emit_spans_masked, shl1};

/// Class-run pre-tokenization modes, dispatching to monomorphized zero-overhead bitstream loops.
///
/// # Example
/// ```
/// use bitcannon::{ClassSplit, Scratch, Splitter};
///
/// let mut scratch = Scratch::new();
/// let text = "Hey, friend!";
/// let tokens: Vec<&str> = ClassSplit::Bert
///     .split(text.as_bytes(), &mut scratch)
///     .iter()
///     .map(|s| &text[s.range()])
///     .collect();
/// assert_eq!(tokens, ["Hey", ",", "friend", "!"]);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ClassSplit {
    /// Drop Unicode whitespace runs (`\S+`).
    WhitespaceSplit,
    /// Drop Unicode whitespace; split remaining runs into `\w+` and `[^\w\s]+`.
    Whitespace,
    /// BERT basic split: drop whitespace and isolate each punctuation char.
    Bert,
    /// Split on punctuation: isolate each punctuation char (`isolated: true`) or drop them (`false`).
    Punctuation {
        /// When `true`, emit each punctuation char as its own span; when `false`, drop punctuation.
        isolated: bool,
    },
    /// Split on numeric chars: isolate each digit (`individual: true`) or group digit runs (`false`).
    Digits {
        /// When `true`, emit each numeric char as its own span; when `false`, keep contiguous runs.
        individual: bool,
    },
}

impl Splitter for ClassSplit {
    #[inline]
    fn split_into(&self, text: &[u8], scratch: &mut Scratch, out: &mut [Span]) -> usize {
        if text.is_empty() {
            return 0;
        }
        let (starts, fake) = scratch.starts_and_fake(text.len());
        match self {
            Self::WhitespaceSplit => class_runs_into::<{ mask::WS }, 0, 0>(text, starts, fake, out),
            Self::Whitespace => {
                class_runs_into::<{ mask::WS }, 0, { mask::WORD }>(text, starts, fake, out)
            }
            Self::Bert => {
                class_runs_into::<{ mask::WS }, { mask::PUNCT }, 0>(text, starts, fake, out)
            }
            Self::Punctuation { isolated: true } => {
                class_runs_into::<0, { mask::PUNCT }, 0>(text, starts, fake, out)
            }
            Self::Punctuation { isolated: false } => {
                class_runs_into::<{ mask::PUNCT }, 0, 0>(text, starts, fake, out)
            }
            Self::Digits { individual: true } => {
                class_runs_into::<0, { mask::NUMERIC }, 0>(text, starts, fake, out)
            }
            Self::Digits { individual: false } => {
                class_runs_into::<0, 0, { mask::NUMERIC }>(text, starts, fake, out)
            }
        }
    }
}

const fn is_standard_mask(m: u16) -> bool {
    matches!(m, 0 | mask::WORD | mask::NUMERIC | mask::PUNCT | mask::WS)
}

/// Evaluate a standard `const` class mask directly from a pure-ASCII 64-byte chunk (1–3 packs,
/// zero `classify_ascii_byte`, zero `local_tags`, zero `plane64`).
#[inline(always)]
fn eval_mask_ascii<const M: u16>(chunk: &[u8; 64]) -> u64 {
    match M {
        0 => 0,
        mask::WS => eq64_arr(chunk, b' ') | range64_arr(chunk, 0x09, 4),
        mask::NUMERIC => range64_arr(chunk, b'0', 9),
        mask::WORD => {
            ascii_letter64_arr(chunk) | range64_arr(chunk, b'0', 9) | eq64_arr(chunk, b'_')
        }
        mask::PUNCT => {
            range64_arr(chunk, 0x21, 0x5D)
                & !(ascii_letter64_arr(chunk) | range64_arr(chunk, b'0', 9))
        }
        _ => unreachable!(),
    }
}

/// Which bit-planes of the bit-field tag are needed to evaluate a `u16` class mask.
const fn plane_mask(m: u16) -> u8 {
    match m {
        0 => 0,
        mask::WORD => 0x20,    // bit 5 (FLAG_WORD)
        mask::NUMERIC => 0x10, // bit 4 (FLAG_NUMERIC)
        mask::PUNCT => 0x0A,   // bits 1, 3 (p3 & !p1 — includes Slash 0x0C)
        mask::WS => 0x0F,      // bits 0..3 (!p3 & p2 & (p1 | p0))
        _ => 0x3F,             // arbitrary custom mask: all lo4 + WORD + NUMERIC
    }
}

/// Evaluate a `const` class mask directly from the extracted tag bit-planes (zero LUT).
#[inline(always)]
fn eval_mask<const M: u16>(b: &TagBlk, valid: u64) -> u64 {
    match M {
        0 => 0,
        mask::WORD => b.p5,
        mask::NUMERIC => b.p4,
        mask::PUNCT => b.p3 & !b.p1,
        mask::WS => !b.p3 & b.p2 & (b.p1 | b.p0),
        _ => {
            // General fallback for arbitrary user masks over the 15 coarse bits.
            let (p0, p1, p2, p3, p4, p5) = (b.p0, b.p1, b.p2, b.p3, b.p4, b.p5);
            let mut acc = 0u64;
            let lm = !p3 & !p2 & valid;
            if M & (1 << 0) != 0 { acc |= lm & !p1 & !p0; }
            if M & (1 << 1) != 0 { acc |= lm & !p1 & p0; }
            if M & (1 << 2) != 0 { acc |= lm & p1 & !p0; }
            if M & (1 << 3) != 0 { acc |= (lm & p1 & p0) | (p3 & !p2 & p1 & p5); }
            let num = !p3 & p2 & !p1 & !p0;
            if M & (1 << 4) != 0 { acc |= num & p5; }
            if M & (1 << 5) != 0 { acc |= !p3 & p2 & !p1 & p0; }
            if M & (1 << 6) != 0 { acc |= !p3 & p2 & p1 & !p0; }
            if M & (1 << 7) != 0 { acc |= !p3 & p2 & p1 & p0; }
            if M & (1 << 8) != 0 { acc |= p3 & !p2 & !p1 & !p0; }
            let punct = p3 & !p2 & !p1 & p0;
            if M & (1 << 9) != 0 { acc |= (punct & !p5) | (p3 & p2); }
            if M & (1 << 10) != 0 { acc |= p3 & !p2 & p1 & !p0 & !p5; }
            let ctrl = p3 & !p2 & p1 & p0;
            if M & (1 << 11) != 0 { acc |= ctrl & !p5 & !p4; }
            if M & (1 << 12) != 0 { acc |= (num & !p5) | (ctrl & p4); }
            if M & (1 << 13) != 0 { acc |= punct & p5; }
            acc
        }
    }
}

/// Monomorphized class-run splitter core: writes spans into `out` and returns the count.
fn class_runs_into<const DROP: u16, const ISOLATE: u16, const KEEP_A: u16>(
    text: &[u8],
    starts: &mut [u64],
    fake: &mut [u64],
    out: &mut [Span],
) -> usize {
    let ntext = text.len();
    if ntext == 0 {
        return 0;
    }
    let nblk = ntext.div_ceil(64);
    assert!(starts.len() >= nblk && fake.len() >= nblk && out.len() >= ntext);
    let direct_ascii =
        is_standard_mask(DROP) && is_standard_mask(ISOLATE) && is_standard_mask(KEEP_A);
    let mask = plane_mask(DROP) | plane_mask(ISOLATE) | plane_mask(KEEP_A);
    let mut seed = CONT;
    let (mut pv_keep_a, mut pv_other, mut pv_dropped) = (false, false, false);
    for bi in 0..nblk {
        let base = bi * 64;
        let len = (ntext - base).min(64);
        let valid = if len == 64 { !0u64 } else { (1u64 << len) - 1 };
        let ascii_chunk: Option<&[u8; 64]> = if direct_ascii && len == 64 {
            let chunk: &[u8; 64] = text[base..base + 64].try_into().unwrap();
            is_all_ascii64(chunk).then_some(chunk)
        } else {
            None
        };
        let (lead, dropped, isolate, keep_a) = if let Some(chunk) = ascii_chunk {
            seed = classify_ascii_byte(chunk[63]);
            let dropped = eval_mask_ascii::<DROP>(chunk);
            let isolate = eval_mask_ascii::<ISOLATE>(chunk) & !dropped;
            let keep_a = eval_mask_ascii::<KEEP_A>(chunk) & !(dropped | isolate);
            (!0u64, dropped, isolate, keep_a)
        } else {
            let (b, last_tag) =
                build_block_tags::<{ AUX_NONE }>(text, base, len, mask, seed, false);
            seed = last_tag;
            let dropped = eval_mask::<DROP>(&b, valid);
            let isolate = eval_mask::<ISOLATE>(&b, valid) & !dropped;
            let keep_a = eval_mask::<KEEP_A>(&b, valid) & !(dropped | isolate);
            (valid & !b.cont, dropped, isolate, keep_a)
        };
        let other = valid & !(dropped | isolate | keep_a);
        // a token opens at each run start — and at every ISOLATE char, since there one char is one
        // token. A dropped run opens one too, so whatever preceded it closes there; `fake` marks it
        // as not a token of its own.
        let mut st = ((keep_a & !shl1(keep_a, pv_keep_a))
            | (other & !shl1(other, pv_other))
            | (dropped & !shl1(dropped, pv_dropped))
            | isolate)
            & lead;
        if bi == 0 {
            st |= 1;
        }
        starts[bi] = st;
        fake[bi] = st & dropped;
        pv_keep_a = keep_a >> 63 != 0;
        pv_other = other >> 63 != 0;
        pv_dropped = dropped >> 63 != 0;
    }
    emit_spans_masked(starts, fake, nblk, ntext, out)
}

/// `Split(char, Removed)` — splits on a single literal `char` (`Removed`), scanning bytes directly
/// without atom classification or heap allocation. UTF-8 is self-synchronizing, so matches only
/// land on char boundaries.
///
/// # Example
/// ```
/// use bitcannon::{CharDelimiterSplit, Scratch, Splitter};
///
/// let mut scratch = Scratch::new();
/// let text = "a-b--c";
/// let tokens: Vec<&str> = CharDelimiterSplit('-')
///     .split_str(text, &mut scratch)
///     .iter()
///     .map(|s| s.as_str(text))
///     .collect();
/// assert_eq!(tokens, ["a", "b", "c"]);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CharDelimiterSplit(
    /// The delimiter character to split on and remove.
    pub char,
);

impl Splitter for CharDelimiterSplit {
    #[inline]
    fn split_into(&self, text: &[u8], _scratch: &mut Scratch, out: &mut [Span]) -> usize {
        let mut buf = [0u8; 4];
        let delim = self.0.encode_utf8(&mut buf).as_bytes();
        crate::literal::split_bytes(delim, text, out)
    }
}
