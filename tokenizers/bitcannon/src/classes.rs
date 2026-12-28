//! The class-run family: `\w+|[^\w\s]+`, BERT's basic split, digit runs, punctuation isolation.
//! Not regex-shaped -- these cut where the atom class changes, so one shape
//! (`class_runs_into<DROP, ISOLATE, KEEP_A>`) covers all of them. Plus `CharDelimiterSplit`, the
//! only one that keys on a literal char rather than an atom class.

use crate::classify::{ClassMask, Tag, classify_ascii_byte};
use crate::simd::{ascii_letter64_arr, eq64_arr, is_all_ascii64, range64_arr};
use crate::{
    Scratch, Span, Spans, Splitter, TagBlk, bit63, build_block_tags, emit_spans_masked,
    emit_spans_masked_vec, plane, shl1,
};

const M_NONE: u16 = ClassMask::NONE.bits();
const M_WS: u16 = ClassMask::WS.bits();
const M_WORD: u16 = ClassMask::WORD.bits();
const M_PUNCT: u16 = ClassMask::PUNCT.bits();
const M_NUMERIC: u16 = ClassMask::NUMERIC.bits();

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
            Self::WhitespaceSplit => mark_class_runs::<M_WS, M_NONE, M_NONE>(bytes, starts, fake),
            Self::Whitespace => mark_class_runs::<M_WS, M_NONE, M_WORD>(bytes, starts, fake),
            Self::Bert => mark_class_runs::<M_WS, M_PUNCT, M_NONE>(bytes, starts, fake),
            Self::Punctuation { isolated: true } => {
                mark_class_runs::<M_NONE, M_PUNCT, M_NONE>(bytes, starts, fake)
            }
            Self::Punctuation { isolated: false } => {
                mark_class_runs::<M_PUNCT, M_NONE, M_NONE>(bytes, starts, fake)
            }
            Self::Digits { individual: true } => {
                mark_class_runs::<M_NONE, M_NUMERIC, M_NONE>(bytes, starts, fake)
            }
            Self::Digits { individual: false } => {
                mark_class_runs::<M_NONE, M_NONE, M_NUMERIC>(bytes, starts, fake)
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
        let n = bytes.len();
        assert!(out.len() >= n);
        let (starts, fake) = scratch.starts_and_fake(n);
        self.mark_starts(bytes, starts, fake);
        emit_spans_masked(starts, fake, n.div_ceil(64), n, out)
    }

    #[inline]
    fn split_append(&self, text: &str, scratch: &mut Scratch, out: &mut Vec<Span>) {
        if text.is_empty() {
            return;
        }
        let bytes = text.as_bytes();
        let n = bytes.len();
        let (starts, fake) = scratch.starts_and_fake(n);
        self.mark_starts(bytes, starts, fake);
        emit_spans_masked_vec(starts, fake, n.div_ceil(64), n, out);
    }

    #[inline]
    fn spans<'s>(&self, text: &'s str, scratch: &'s mut Scratch) -> Spans<'s> {
        if text.is_empty() {
            return Spans::empty();
        }
        let bytes = text.as_bytes();
        let n = bytes.len();
        let (starts, fake) = scratch.starts_and_fake(n);
        self.mark_starts(bytes, starts, fake);
        Spans::from_masked(starts, fake, n)
    }
}

/// Evaluate a standard `const` class mask directly from a pure-ASCII 64-byte chunk (1–3 packs,
/// zero `classify_ascii_byte`, zero `local_tags`, zero `plane64`).
#[inline(always)]
fn eval_mask_ascii<const M: u16>(chunk: &[u8; 64]) -> u64 {
    match M {
        M_NONE => 0,
        M_WS => eq64_arr(chunk, b' ') | range64_arr(chunk, 0x09, 4),
        M_NUMERIC => range64_arr(chunk, b'0', 9),
        M_WORD => ascii_letter64_arr(chunk) | range64_arr(chunk, b'0', 9) | eq64_arr(chunk, b'_'),
        M_PUNCT => {
            range64_arr(chunk, 0x21, 0x5D)
                & !(ascii_letter64_arr(chunk) | range64_arr(chunk, b'0', 9))
        }
        _ => unreachable!(),
    }
}

/// Which bit-planes of the bit-field tag are needed to evaluate a standard class mask.
const fn plane_mask(m: u16) -> u8 {
    match m {
        M_NONE => 0,
        M_WORD => plane::WORD,
        M_NUMERIC => plane::NUMERIC,
        M_PUNCT => plane::PUNCT,
        M_WS => plane::LO4,
        _ => unreachable!(),
    }
}

/// Evaluate a `const` class mask directly from the extracted tag bit-planes (zero LUT).
#[inline(always)]
fn eval_mask<const M: u16>(b: &TagBlk) -> u64 {
    match M {
        M_NONE => 0,
        M_WORD => b.p5,
        M_NUMERIC => b.p4,
        M_PUNCT => b.p3 & !b.p1,
        M_WS => !b.p3 & b.p2 & (b.p1 | b.p0),
        _ => unreachable!(),
    }
}

/// Monomorphized class-run bitmap builder: populates `starts` and `fake`.
fn mark_class_runs<const DROP: u16, const ISOLATE: u16, const KEEP_A: u16>(
    text: &[u8],
    starts: &mut [u64],
    fake: &mut [u64],
) {
    let ntext = text.len();
    let nblk = ntext.div_ceil(64);
    assert!(starts.len() >= nblk && fake.len() >= nblk);
    let mask = plane_mask(DROP) | plane_mask(ISOLATE) | plane_mask(KEEP_A);
    let mut seed = Tag::CONT;
    let (mut pv_keep_a, mut pv_other, mut pv_dropped) = (false, false, false);
    for bi in 0..nblk {
        let base = bi * 64;
        let len = (ntext - base).min(64);
        let valid = if len == 64 { !0u64 } else { (1u64 << len) - 1 };
        let ascii_chunk: Option<&[u8; 64]> = if len == 64 {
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
            let (b, last_tag) = build_block_tags::<false>(text, base, len, mask, seed, false);
            seed = last_tag;
            let dropped = eval_mask::<DROP>(&b);
            let isolate = eval_mask::<ISOLATE>(&b) & !dropped;
            let keep_a = eval_mask::<KEEP_A>(&b) & !(dropped | isolate);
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
        pv_keep_a = bit63(keep_a);
        pv_other = bit63(other);
        pv_dropped = bit63(dropped);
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
