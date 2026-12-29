//! The class-run family: `\w+|[^\w\s]+`, BERT's basic split, digit runs, punctuation isolation.
//! Not regex-shaped -- these cut where the atom class changes, so one shape
//! (`mark_class_runs<DROP, ISOLATE, KEEP_A>`) covers all of them. Plus `CharDelimiterSplit`, the
//! only one that keys on a literal char rather than an atom class.

use crate::classify::{ClassMask, Tag, classify_ascii_byte};
use crate::simd::{ascii_letter64_arr, eq64_arr, is_all_ascii64, range64_arr};
use crate::{
    Scratch, Span, Spans, Splitter, TagPlanes, bit63, build_block_tags, emit_spans_masked,
    emit_spans_masked_vec, plane, shl1,
};

const MASK_NONE: u16 = ClassMask::NONE.bits();
const MASK_WS: u16 = ClassMask::WS.bits();
const MASK_WORD: u16 = ClassMask::WORD.bits();
const MASK_PUNCT: u16 = ClassMask::PUNCT.bits();
const MASK_NUMERIC: u16 = ClassMask::NUMERIC.bits();

/// Class-run pre-tokenization modes, dispatching to monomorphized zero-overhead bitstream loops.
///
/// # Example
/// ```
/// use bitcannon::{ClassSplit, Scratch, Splitter};
///
/// let mut scratch = Scratch::new();
/// let text = "Hey, friend!";
/// let tokens: Vec<&str> = ClassSplit::Bert
///     .split(text, &mut scratch)
///     .iter()
///     .map(|s| s.as_str(text))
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

impl ClassSplit {
    #[inline]
    fn mark_starts(self, bytes: &[u8], starts: &mut [u64], fake: &mut [u64]) {
        match self {
            Self::WhitespaceSplit => {
                mark_class_runs::<MASK_WS, MASK_NONE, MASK_NONE>(bytes, starts, fake)
            }
            Self::Whitespace => {
                mark_class_runs::<MASK_WS, MASK_NONE, MASK_WORD>(bytes, starts, fake)
            }
            Self::Bert => mark_class_runs::<MASK_WS, MASK_PUNCT, MASK_NONE>(bytes, starts, fake),
            Self::Punctuation { isolated: true } => {
                mark_class_runs::<MASK_NONE, MASK_PUNCT, MASK_NONE>(bytes, starts, fake)
            }
            Self::Punctuation { isolated: false } => {
                mark_class_runs::<MASK_PUNCT, MASK_NONE, MASK_NONE>(bytes, starts, fake)
            }
            Self::Digits { individual: true } => {
                mark_class_runs::<MASK_NONE, MASK_NUMERIC, MASK_NONE>(bytes, starts, fake)
            }
            Self::Digits { individual: false } => {
                mark_class_runs::<MASK_NONE, MASK_NONE, MASK_NUMERIC>(bytes, starts, fake)
            }
        }
    }
}

impl Splitter for ClassSplit {
    #[inline]
    fn split_into(&self, text: &str, scratch: &mut Scratch, out: &mut [Span]) -> usize {
        if text.is_empty() {
            return 0;
        }
        let bytes = text.as_bytes();
        let text_len = bytes.len();
        assert!(out.len() >= text_len);
        let (starts, fake) = scratch.starts_and_fake(text_len);
        self.mark_starts(bytes, starts, fake);
        emit_spans_masked(starts, fake, text_len.div_ceil(64), text_len, out)
    }

    #[inline]
    fn split_append(&self, text: &str, scratch: &mut Scratch, out: &mut Vec<Span>) {
        if text.is_empty() {
            return;
        }
        let bytes = text.as_bytes();
        let text_len = bytes.len();
        let (starts, fake) = scratch.starts_and_fake(text_len);
        self.mark_starts(bytes, starts, fake);
        emit_spans_masked_vec(starts, fake, text_len.div_ceil(64), text_len, out);
    }

    #[inline]
    fn spans<'s>(&self, text: &'s str, scratch: &'s mut Scratch) -> Spans<'s> {
        if text.is_empty() {
            return Spans::empty();
        }
        let bytes = text.as_bytes();
        let text_len = bytes.len();
        let (starts, fake) = scratch.starts_and_fake(text_len);
        self.mark_starts(bytes, starts, fake);
        Spans::from_masked(starts, fake, text_len)
    }
}

/// Evaluate a standard `const` class mask directly from a pure-ASCII 64-byte chunk (1–3 packs,
/// zero `classify_ascii_byte`, zero `local_tags`, zero `plane64`).
#[inline(always)]
fn eval_mask_ascii<const M: u16>(chunk: &[u8; 64]) -> u64 {
    match M {
        MASK_NONE => 0,
        MASK_WS => eq64_arr(chunk, b' ') | range64_arr(chunk, 0x09, 4),
        MASK_NUMERIC => range64_arr(chunk, b'0', 9),
        MASK_WORD => {
            ascii_letter64_arr(chunk) | range64_arr(chunk, b'0', 9) | eq64_arr(chunk, b'_')
        }
        MASK_PUNCT => {
            range64_arr(chunk, 0x21, 0x5D)
                & !(ascii_letter64_arr(chunk) | range64_arr(chunk, b'0', 9))
        }
        _ => unreachable!(),
    }
}

/// Which bit-planes of the bit-field tag are needed to evaluate a standard class mask.
const fn plane_mask(class_bits: u16) -> u8 {
    match class_bits {
        MASK_NONE => 0,
        MASK_WORD => plane::WORD,
        MASK_NUMERIC => plane::NUMERIC,
        MASK_PUNCT => plane::PUNCT,
        MASK_WS => plane::LO4,
        _ => unreachable!(),
    }
}

/// Evaluate a `const` class mask directly from the extracted tag bit-planes (zero LUT).
#[inline(always)]
fn eval_mask<const M: u16>(planes: &TagPlanes) -> u64 {
    match M {
        MASK_NONE => 0,
        MASK_WORD => planes.is_word,
        MASK_NUMERIC => planes.is_numeric,
        MASK_PUNCT => planes.code_bit3 & !planes.code_bit1,
        MASK_WS => !planes.code_bit3 & planes.code_bit2 & (planes.code_bit1 | planes.code_bit0),
        _ => unreachable!(),
    }
}

/// Monomorphized class-run bitmap builder: populates `starts` and `fake`.
fn mark_class_runs<const DROP: u16, const ISOLATE: u16, const KEEP_A: u16>(
    text: &[u8],
    starts: &mut [u64],
    fake: &mut [u64],
) {
    let text_len = text.len();
    let num_blocks = text_len.div_ceil(64);
    // Why pre-slice: lets LLVM prove `block_idx` is in-bounds for `starts` and `fake`.
    let starts = &mut starts[..num_blocks];
    let fake = &mut fake[..num_blocks];
    let needed_planes = plane_mask(DROP) | plane_mask(ISOLATE) | plane_mask(KEEP_A);
    let mut prev_tag = Tag::CONT;
    let (mut prev_keep_a, mut prev_other, mut prev_dropped) = (false, false, false);
    for block_idx in 0..num_blocks {
        let block_start = block_idx * 64;
        let block_len = (text_len - block_start).min(64);
        let valid_mask = if block_len == 64 {
            !0u64
        } else {
            (1u64 << block_len) - 1
        };
        let ascii_chunk: Option<&[u8; 64]> = if block_len == 64 {
            let chunk: &[u8; 64] = text[block_start..block_start + 64].try_into().unwrap();
            is_all_ascii64(chunk).then_some(chunk)
        } else {
            None
        };
        let (lead_mask, dropped, isolate, keep_a) = if let Some(chunk) = ascii_chunk {
            prev_tag = classify_ascii_byte(chunk[63]);
            let dropped = eval_mask_ascii::<DROP>(chunk);
            let isolate = eval_mask_ascii::<ISOLATE>(chunk) & !dropped;
            let keep_a = eval_mask_ascii::<KEEP_A>(chunk) & !(dropped | isolate);
            (!0u64, dropped, isolate, keep_a)
        } else {
            let (planes, last_tag) = build_block_tags::<false>(
                text,
                block_start,
                block_len,
                needed_planes,
                prev_tag,
                false,
            );
            prev_tag = last_tag;
            let dropped = eval_mask::<DROP>(&planes);
            let isolate = eval_mask::<ISOLATE>(&planes) & !dropped;
            let keep_a = eval_mask::<KEEP_A>(&planes) & !(dropped | isolate);
            (valid_mask & !planes.is_cont, dropped, isolate, keep_a)
        };
        let other = valid_mask & !(dropped | isolate | keep_a);
        // A token opens at each run start — and at every ISOLATE char, since there one char is one
        // token. A dropped run opens one too, so whatever preceded it closes there; `fake` marks it
        // as not a token of its own.
        let mut block_starts = ((keep_a & !shl1(keep_a, prev_keep_a))
            | (other & !shl1(other, prev_other))
            | (dropped & !shl1(dropped, prev_dropped))
            | isolate)
            & lead_mask;
        if block_idx == 0 {
            block_starts |= 1;
        }
        starts[block_idx] = block_starts;
        fake[block_idx] = block_starts & dropped;
        prev_keep_a = bit63(keep_a);
        prev_other = bit63(other);
        prev_dropped = bit63(dropped);
    }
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
///     .split(text, &mut scratch)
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
    fn split_into(&self, text: &str, _scratch: &mut Scratch, out: &mut [Span]) -> usize {
        let mut buf = [0u8; 4];
        let delim = self.0.encode_utf8(&mut buf).as_bytes();
        crate::literal::split_bytes(delim, text.as_bytes(), out)
    }

    #[inline]
    fn split_append(&self, text: &str, _scratch: &mut Scratch, out: &mut Vec<Span>) {
        let mut buf = [0u8; 4];
        let delim = self.0.encode_utf8(&mut buf).as_bytes();
        crate::literal::split_bytes_vec(delim, text.as_bytes(), out);
    }
}
