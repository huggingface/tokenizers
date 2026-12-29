#![deny(unsafe_code)]
#![warn(missing_docs)]

//! `bitcannon` — GPT-family pre-tokenization as a **bitstream program**, replacing the scalar FSMs.
//!
//! # Quickstart
//!
//! Every pre-tokenizer ([`Grammar`], [`ClassSplit`], [`CharDelimiterSplit`], [`Literal`])
//! implements [`Splitter`] and reuses a single workspace [`Scratch`] buffer across calls:
//!
//! ```
//! use bitcannon::{Grammar, Scratch, Splitter};
//!
//! let mut scratch = Scratch::new();
//! let text = "Hello, world! Don't stop.";
//! let tokens: Vec<&str> = Grammar::O200k
//!     .split(text, &mut scratch)
//!     .iter()
//!     .map(|span| span.as_str(text))
//!     .collect();
//! assert_eq!(tokens, ["Hello", ",", " world", "!", " Don't", " stop", "."]);
//! ```
//!
//! # Architecture
//!
//! Follows *Interleaved Bitstream Execution for Multi-Pattern Regex Matching on GPUs*
//! (MICRO'25, doi 10.1145/3725843.3756052). The paper's two ideas that carry over to a CPU:
//!
//!   1. **Bit-parallel regex.** Compile the grammar into character-class *bitstreams* (one bit per
//!      input byte) plus boolean ops and carry-propagating adds. 64 input bytes are decided per
//!      64-bit register op, branchlessly — the FSM's per-token unpredictable branch disappears.
//!   2. **Interleaved execution.** Fuse *all* instructions into ONE 64-byte block-wise loop, so
//!      intermediate streams live in registers and die there. The only thing that reaches memory
//!      is the final `starts` bitmap (`n/8` bytes).
//!
//! Pure-ASCII 64-byte blocks extract character-class bitmasks directly from raw UTF-8 bytes;
//! non-ASCII and tail blocks classify into a stack `[u8; 64]` using orthogonal 8-bit bit-field
//! tags (`0 | HAN | WORD | NUMERIC | lo4`, zero dynamic LUT) and extract bit-planes directly.
//!
//! Grammars (all 8 byte-exact with Oniguruma over block-phase sweeps — see `tests/parity.rs`):
//! [`Grammar::ByteLevel`] (GPT-2), [`Grammar::Cl100k`] (cl100k / Llama-3 / GLM-4.6),
//! [`Grammar::Qwen`], [`Grammar::Qwen35`], [`Grammar::O200k`] (GPT-4o / Llama-4 / gpt-oss /
//! MiniMax-M2), [`Grammar::Tekken`], [`Grammar::Kimi`], and [`Grammar::DeepSeek`].

mod bitops;
mod classes;
pub mod classify;
mod engine;
mod literal;
mod models;
pub mod regexes;
mod simd;
mod state;

pub use classes::{CharDelimiterSplit, ClassSplit};
pub use engine::Spans;
pub use literal::{EmptyPattern, Literal, Matches};

pub(crate) use bitops::{
    after_last_nl, bit63, fill_to_last, later_in_run, lead_run, scanthru, shl1, shr1, to_lead,
    trail_run,
};
pub(crate) use engine::{
    Block, BlockOut, TagPlanes, blocks, build_block_tags, emit_spans, emit_spans_masked,
    emit_spans_masked_vec, emit_spans_vec, plane,
};
pub(crate) use state::{DigitRun, TrailingNewline, contr_len};

/// Reusable scratch buffers for [`Splitter::split`] and [`Splitter::split_into`].
///
/// Holds the internal `starts` (`n/8` bytes), lazy `fake` (`n/8` bytes, only grown by
/// [`ClassSplit`]), and `spans` (only grown by [`Splitter::split`]). Reusing one `Scratch` across
/// calls avoids all per-call heap allocations in steady state.
///
/// # Example
/// ```
/// use bitcannon::{Grammar, Scratch, Splitter};
///
/// let mut scratch = Scratch::with_capacity(64);
/// let spans = Grammar::O200k.split("Hello, world!", &mut scratch);
/// assert_eq!(spans.len(), 4);
/// ```
#[derive(Default, Debug)]
pub struct Scratch {
    starts: Vec<u64>,
    fake: Vec<u64>,
    spans: Vec<Span>,
}

impl Scratch {
    /// Create an empty scratch buffer (grows lazily on first use).
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a scratch buffer pre-sized for inputs up to `bytes` bytes without reallocating.
    ///
    /// Note: `spans` is only populated by [`Splitter::split`] (not [`Splitter::spans`] or
    /// [`Splitter::split_append`]), so it stays empty until needed.
    #[inline]
    #[must_use]
    pub fn with_capacity(bytes: usize) -> Self {
        let words = bytes.div_ceil(64) + 1;
        Self {
            starts: Vec::with_capacity(words),
            fake: Vec::new(),
            spans: Vec::new(),
        }
    }

    /// Reset logical lengths to zero while retaining allocated capacity for reuse.
    #[inline]
    pub fn clear(&mut self) {
        self.starts.clear();
        self.fake.clear();
        self.spans.clear();
    }

    #[inline]
    pub(crate) fn starts(&mut self, text_len: usize) -> &mut [u64] {
        let words = text_len.div_ceil(64) + 1;
        if self.starts.len() < words {
            self.starts.resize(words, 0);
        }
        &mut self.starts[..words]
    }

    #[inline]
    pub(crate) fn starts_and_fake(&mut self, text_len: usize) -> (&mut [u64], &mut [u64]) {
        let words = text_len.div_ceil(64) + 1;
        if self.starts.len() < words {
            self.starts.resize(words, 0);
        }
        if self.fake.len() < words {
            self.fake.resize(words, 0);
        }
        (&mut self.starts[..words], &mut self.fake[..words])
    }
}

/// Uniform splitting interface implemented by every `bitcannon` pre-tokenizer:
/// [`Grammar`], [`ClassSplit`], [`CharDelimiterSplit`], and [`Literal`].
///
/// - [`Splitter::spans`]: lazy [`Spans`] iterator directly over [`Scratch`] (zero `Vec<Span>`
///   materialization for [`Grammar`] and [`ClassSplit`]).
/// - [`Splitter::split`]: zero-boilerplate splitting into reusable [`Scratch`] storage.
/// - [`Splitter::split_append`]: append spans directly into a caller-owned `Vec<Span>` (zero
///   intermediate DRAM copy, 100% safe).
/// - [`Splitter::split_into`]: write spans directly into a caller-supplied `&mut [Span]` slice.
pub trait Splitter {
    /// Split `text` into token spans written into `out` (`out.len() >= text.len()`), returning
    /// the number of spans written.
    #[must_use]
    fn split_into(&self, text: &str, scratch: &mut Scratch, out: &mut [Span]) -> usize;

    /// Split `text` and append the resulting [`Span`]s into `out`.
    #[inline]
    fn split_append(&self, text: &str, scratch: &mut Scratch, out: &mut Vec<Span>) {
        if text.is_empty() {
            return;
        }
        if scratch.spans.len() < text.len() {
            scratch.spans.resize(text.len(), Span::default());
        }
        let mut spans = core::mem::take(&mut scratch.spans);
        let written = self.split_into(text, scratch, &mut spans);
        out.extend_from_slice(&spans[..written]);
        scratch.spans = spans;
    }

    /// Split `text` into reusable [`Scratch`] storage and return the resulting slice of [`Span`]s
    /// (zero heap allocations in steady state).
    #[inline]
    #[must_use]
    fn split<'s>(&self, text: &str, scratch: &'s mut Scratch) -> &'s [Span] {
        scratch.spans.clear();
        if text.is_empty() {
            return &[];
        }
        let mut spans = core::mem::take(&mut scratch.spans);
        self.split_append(text, scratch, &mut spans);
        scratch.spans = spans;
        &scratch.spans
    }

    /// Split `text` and yield token [`Span`]s lazily from [`Scratch`] without materializing an
    /// intermediate `Vec<Span>` when backed by a bitstream ([`Grammar`], [`ClassSplit`]).
    #[inline]
    #[must_use]
    fn spans<'s>(&self, text: &'s str, scratch: &'s mut Scratch) -> Spans<'s> {
        Spans::from_slice(self.split(text, scratch))
    }
}

/// A built-in GPT-family pre-tokenization grammar, byte-exact with its Oniguruma regex.
///
/// # Example
/// ```
/// use bitcannon::{Grammar, Scratch, Splitter};
///
/// let mut scratch = Scratch::new();
/// let text = "Don't stop!";
/// let tokens: Vec<&str> = Grammar::ByteLevel
///     .split(text, &mut scratch)
///     .iter()
///     .map(|s| s.as_str(text))
///     .collect();
/// assert_eq!(tokens, ["Don", "'t", " stop", "!"]);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Grammar {
    /// GPT-2 / ByteLevel.
    ByteLevel,
    /// cl100k_base / Llama-3 / GLM-4.6 (`\p{N}{1,3}`).
    Cl100k,
    /// Qwen2 / Qwen3 (cl100k with single-digit `\p{N}`).
    Qwen,
    /// Qwen3.5 / Qwen3.8 (Qwen digit rule + `[\p{L}\p{M}]+` letters).
    Qwen35,
    /// o200k_base / GPT-4o / Llama-4 / gpt-oss / MiniMax-M2.
    O200k,
    /// Mistral tekken (o200k without contraction suffix, single-digit `\p{N}`).
    Tekken,
    /// Kimi-K2 / K3 (o200k + leading `[\p{Han}]+` arm, `[\r\n]*` rule-4 tail).
    Kimi,
    /// DeepSeek-V3 / V4 (3-stage `Sequence` collapsed into one pass).
    DeepSeek,
}

impl Grammar {
    #[inline]
    fn mark_starts(self, bytes: &[u8], starts: &mut [u64]) {
        match self {
            Self::ByteLevel => models::gpt2::mark_starts(bytes, starts),
            Self::Cl100k => models::cl100k::mark_cl100k(bytes, starts),
            Self::Qwen => models::cl100k::mark_qwen(bytes, starts),
            Self::Qwen35 => models::cl100k::mark_qwen35(bytes, starts),
            Self::O200k => models::family_o200k::mark_o200k(bytes, starts),
            Self::Tekken => models::family_o200k::mark_tekken(bytes, starts),
            Self::Kimi => models::family_o200k::mark_kimi(bytes, starts),
            Self::DeepSeek => models::deepseek::mark_starts(bytes, starts),
        }
    }
}

impl Splitter for Grammar {
    #[inline]
    fn split_into(&self, text: &str, scratch: &mut Scratch, out: &mut [Span]) -> usize {
        if text.is_empty() {
            return 0;
        }
        let bytes = text.as_bytes();
        let n = bytes.len();
        assert!(out.len() >= n);
        let starts = scratch.starts(n);
        self.mark_starts(bytes, starts);
        emit_spans(starts, n.div_ceil(64), n, out)
    }

    #[inline]
    fn split_append(&self, text: &str, scratch: &mut Scratch, out: &mut Vec<Span>) {
        if text.is_empty() {
            return;
        }
        let bytes = text.as_bytes();
        let n = bytes.len();
        let starts = scratch.starts(n);
        self.mark_starts(bytes, starts);
        emit_spans_vec(starts, n.div_ceil(64), n, out);
    }

    #[inline]
    fn spans<'s>(&self, text: &'s str, scratch: &'s mut Scratch) -> Spans<'s> {
        if text.is_empty() {
            return Spans::empty();
        }
        let bytes = text.as_bytes();
        let n = bytes.len();
        let starts = scratch.starts(n);
        self.mark_starts(bytes, starts);
        Spans::from_contiguous(starts, n)
    }
}

/// A token span: byte offsets `[start, end)` into the input. `#[repr(C)]` so the output buffer has a
/// stable `[start, end]` layout — the pipeline reuses it with zero conversion, and it can be
/// reinterpreted as bytes / handed across the crate boundary.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Hash, PartialOrd, Ord)]
pub struct Span {
    /// Inclusive start byte offset into the input.
    pub start: u32,
    /// Exclusive end byte offset into the input.
    pub end: u32,
}

impl Span {
    /// Construct a span covering byte offsets `[start, end)`.
    #[inline]
    #[must_use]
    pub const fn new(start: u32, end: u32) -> Self {
        Self { start, end }
    }

    /// Byte length of the span (`end - start`).
    #[inline]
    #[must_use]
    pub const fn len(self) -> usize {
        (self.end - self.start) as usize
    }

    /// `true` iff the span covers zero bytes (`start == end`).
    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.start == self.end
    }

    /// `[start, end)` as a `usize` range — for slicing the input text.
    #[inline]
    #[must_use]
    pub const fn range(self) -> core::ops::Range<usize> {
        self.start as usize..self.end as usize
    }

    /// Slice `text` using this span's byte offsets.
    #[inline]
    #[must_use]
    pub fn slice(self, text: &[u8]) -> &[u8] {
        &text[self.range()]
    }

    /// Slice `text` as a `&str` using this span's UTF-8 char-boundary offsets.
    #[inline]
    #[must_use]
    pub fn as_str(self, text: &str) -> &str {
        &text[self.range()]
    }
}

impl From<Span> for core::ops::Range<usize> {
    #[inline]
    fn from(span: Span) -> Self {
        span.range()
    }
}

impl From<(u32, u32)> for Span {
    #[inline]
    fn from((start, end): (u32, u32)) -> Self {
        Self { start, end }
    }
}

#[cfg(test)]
mod spans_tests {
    use super::*;

    const INPUTS: &[&str] = &[
        "",
        "a",
        " ",
        "   \t\r\n  ",
        "Hello, world! Don't stop 12345.",
        "東京の天気は晴れです。カタカナとひらがな、漢字（日本語・中文测试）が混ざっています！",
        // >128 bytes spanning multiple 64-byte blocks with contractions, CJK, digits, and trailing ws
        "We're building a fast, portable pre-tokenizer in 2026: 1234567890, café naïve résumé, \
         日本語1234テスト, path/to//file!\r\n\r\n   trailing spaces   ",
    ];

    fn assert_spans_match(splitter: &impl Splitter) {
        let mut s1 = Scratch::new();
        let mut s2 = Scratch::new();
        for &text in INPUTS {
            let expected = splitter.split(text, &mut s1);
            // 1. `next()` external iteration + FusedIterator check
            let mut iter = splitter.spans(text, &mut s2);
            let actual: Vec<Span> = iter.by_ref().collect();
            assert_eq!(actual, expected, "next() text={text:?}");
            assert_eq!(iter.next(), None);

            // 2. `for_each()` internal iteration
            let mut via_for_each = Vec::new();
            splitter
                .spans(text, &mut s2)
                .for_each(|span| via_for_each.push(span));
            assert_eq!(via_for_each, expected, "for_each() text={text:?}");

            // 3. `try_for_each()` internal iteration + partial next() + early Err short-circuit
            let mut iter = splitter.spans(text, &mut s2);
            let mut via_try = Vec::new();
            if let Some(first) = iter.next() {
                via_try.push(first);
            }
            let stop_after = expected.len() / 2;
            let res: Result<(), usize> = iter.try_for_each(|span| {
                if via_try.len() == stop_after {
                    return Err(via_try.len());
                }
                via_try.push(span);
                Ok(())
            });
            if via_try.len() < expected.len() {
                assert_eq!(res, Err(stop_after));
                // Resume after early Err: remaining spans must still match!
                let mut rest = Vec::new();
                iter.try_for_each::<()>(|span| {
                    rest.push(span);
                    Ok(())
                })
                .unwrap();
                // The span that triggered Err was consumed; the rest follow it.
                assert_eq!(via_try.len() + 1 + rest.len(), expected.len());
                assert_eq!(&via_try[..], &expected[..via_try.len()]);
                assert_eq!(&rest[..], &expected[via_try.len() + 1..]);
            } else {
                assert_eq!(res, Ok(()));
                assert_eq!(via_try, expected);
            }
        }
    }

    #[test]
    fn spans_iterator_matches_split_for_all_grammars() {
        for g in [
            Grammar::ByteLevel,
            Grammar::Cl100k,
            Grammar::Qwen,
            Grammar::Qwen35,
            Grammar::O200k,
            Grammar::Tekken,
            Grammar::Kimi,
            Grammar::DeepSeek,
        ] {
            assert_spans_match(&g);
        }
    }

    #[test]
    fn spans_iterator_matches_split_for_all_class_splits_and_literals() {
        for c in [
            ClassSplit::WhitespaceSplit,
            ClassSplit::Whitespace,
            ClassSplit::Bert,
            ClassSplit::Punctuation { isolated: true },
            ClassSplit::Punctuation { isolated: false },
            ClassSplit::Digits { individual: true },
            ClassSplit::Digits { individual: false },
        ] {
            assert_spans_match(&c);
        }
        assert_spans_match(&CharDelimiterSplit(' '));
        assert_spans_match(&Literal::new(" ").unwrap());
        assert_spans_match(&Literal::new("--").unwrap());
    }
}
