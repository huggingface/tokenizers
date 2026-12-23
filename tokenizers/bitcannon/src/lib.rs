#![forbid(unsafe_code)]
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
pub use literal::{EmptyPattern, Literal, Matches};

pub(crate) use bitops::{
    after_last_nl, bit63, fill_to_last, later_in_run, lead_run, scanthru, shl1, shr1, to_lead,
    trail_run,
};
pub(crate) use engine::{
    Block, Out, TagBlk, blocks, build_block_tags, emit_spans, emit_spans_masked,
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
    #[inline]
    #[must_use]
    pub fn with_capacity(bytes: usize) -> Self {
        let words = bytes.div_ceil(64) + 1;
        Self {
            starts: Vec::with_capacity(words),
            fake: Vec::new(),
            spans: Vec::with_capacity(bytes),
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
    pub(crate) fn starts(&mut self, ntext: usize) -> &mut [u64] {
        let words = ntext.div_ceil(64) + 1;
        if self.starts.len() < words {
            self.starts.resize(words, 0);
        }
        &mut self.starts[..words]
    }

    #[inline]
    pub(crate) fn starts_and_fake(&mut self, ntext: usize) -> (&mut [u64], &mut [u64]) {
        let words = ntext.div_ceil(64) + 1;
        if self.starts.len() < words {
            self.starts.resize(words, 0);
        }
        if self.fake.len() < words {
            self.fake.resize(words, 0);
        }
        (&mut self.starts[..words], &mut self.fake[..words])
    }

    #[inline]
    fn ensure_spans(&mut self, ntext: usize) {
        if self.spans.len() < ntext {
            self.spans.resize(ntext, Span::default());
        }
    }
}

/// Uniform splitting interface implemented by every `bitcannon` pre-tokenizer:
/// [`Grammar`], [`ClassSplit`], [`CharDelimiterSplit`], and [`Literal`].
///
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
        scratch.ensure_spans(text.len());
        let mut spans = core::mem::take(&mut scratch.spans);
        let k = self.split_into(text, scratch, &mut spans);
        out.extend_from_slice(&spans[..k]);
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
            Self::O200k => models::o200k::mark_starts(bytes, starts),
            Self::Tekken => models::tekken::mark_starts(bytes, starts),
            Self::Kimi => models::kimi::mark_starts(bytes, starts),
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
