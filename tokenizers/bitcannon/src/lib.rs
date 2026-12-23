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
//!     .split_str(text, &mut scratch)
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
//!   2. **Interleaved execution.** Do NOT run one loop per bitstream instruction over the whole
//!      input (that is the "sequential" baseline the paper beats: every intermediate stream is
//!      materialised and re-read). Instead fuse *all* instructions into ONE 64-byte block-wise
//!      loop, so intermediate streams live in registers for the ~100 ops they are needed and die
//!      there. The only thing that reaches memory is the final `starts` bitmap (`n/8` bytes).
//!
//! The paper's third contribution (dependency-aware thread-data mapping) is a GPU concern — it
//! resolves cross-block dependencies by recomputing them on other SMs. On one core the blocks are
//! visited in order, so those dependencies are carried in a handful of scalar registers and, for
//! the one genuinely backward-in-time rule (`TrailingNewline`), retracted in the already-written
//! bitmap.
//!
//! Pure-ASCII 64-byte blocks extract character-class bitmasks directly from raw UTF-8 bytes;
//! non-ASCII and tail blocks classify into a stack `[u8; 64]` using orthogonal 8-bit bit-field
//! tags (`0 | HAN | WORD | NUMERIC | lo4`, zero dynamic LUT) and extract bit-planes directly.
//!
//! Grammars (all 8 byte-exact with Oniguruma over block-phase sweeps — see `tests/parity.rs`):
//! [`Grammar::ByteLevel`] (GPT-2), [`Grammar::Cl100k`] (cl100k / Llama-3 / GLM-4.6),
//! [`Grammar::Qwen`], [`Grammar::Qwen35`], [`Grammar::O200k`] (GPT-4o / Llama-4 / gpt-oss /
//! MiniMax-M2), [`Grammar::Tekken`], [`Grammar::Kimi`], and [`Grammar::DeepSeek`].

/// A grammar's compact per-block bit-planes passed through [`blocks`].
///
/// Storing only compact bit-planes (5–8 `u64`s) instead of 15–16 derived class streams, and
/// keeping only `pv_cont` + scalar edge bits instead of a full previous-block struct, cuts live
/// register state across block builders by >75% (eliminating stack spills on aarch64 and x86_64).
pub(crate) trait Block: Copy + Default {
    fn cont(&self) -> u64;
}

/// Shift stream `cur` one position later, carrying in a 1-bit `prev` from bit 63 of the previous block.
#[inline(always)]
pub(crate) const fn shl1(cur: u64, prev: bool) -> u64 {
    (cur << 1) | (prev as u64)
}

/// Shift stream `cur` one position earlier, carrying in a 1-bit `next` from bit 0 of the next block.
#[inline(always)]
pub(crate) const fn shr1(cur: u64, next: bool) -> u64 {
    (cur >> 1) | ((next as u64) << 63)
}

/// Everything a rule needs about one block, prepared once by [`blocks`] instead of re-derived by
/// every grammar: the current and next compact planes, the previous block's continuation bits, and
/// the block geometry.
pub(crate) struct Ctx<C> {
    pub cur: C,
    /// the next block's compact planes (all-zero past the last)
    pub nx: C,
    /// previous block's continuation bits (only the top 3 bits are read by `to_lead`)
    pub pv_cont: u64,
    pub bi: usize,
    pub base: usize,
    pub len: usize,
    /// bits inside this block (`!0` for a full one)
    pub valid: u64,
    pub last_blk: bool,
    /// lead bytes inside this block (`valid & !cur.cont()`)
    pub lead: u64,
    /// this position is the LAST byte of its char (the input's final byte counts)
    pub lb: u64,
    /// the input's final byte as a bit, else 0
    pub eof: u64,
}

/// What a rule returns for its block: the token-start bitmap and a patch OR-ed into the *previous*
/// block (a char straddling the edge lands its lead in the word already written).
pub(crate) struct Out {
    pub st: u64,
    pub patch: u64,
}

/// Drive a grammar block by block with one block of lookahead.
///
/// This owns everything that is *not* grammar — block geometry, the fill-seed threading, the
/// current/next rotation, `lead`, `lb`, the eof bit, and the starts assembly. `rule` also gets
/// `starts` because `anl` retracts a start it committed in an earlier block.
#[inline]
pub(crate) fn blocks<C, S, B, R>(
    ntext: usize,
    starts: &mut [u64],
    seed0: S,
    mut build: B,
    mut rule: R,
) where
    C: Block,
    B: FnMut(usize, usize, S) -> (C, S),
    R: FnMut(&Ctx<C>, &mut [u64]) -> Out,
{
    let mut seed = seed0;
    let nblk = ntext.div_ceil(64);
    let blen = |bi: usize| (ntext - bi * 64).min(64);
    let mut pv_cont = 0u64;
    let (mut cur, s) = build(0, blen(0), seed);
    seed = s;

    for bi in 0..nblk {
        let base = bi * 64;
        let len = blen(bi);
        let last_blk = base + len == ntext;
        // built BEFORE this block is processed, which is what makes `nx` bit-0 lookahead exact
        let nx = if last_blk {
            C::default()
        } else {
            let (c, s) = build(base + 64, blen(bi + 1), seed);
            seed = s;
            c
        };
        let valid = if len == 64 { !0u64 } else { (1u64 << len) - 1 };
        let eof = if last_blk { 1u64 << (len - 1) } else { 0 };
        let lead = valid & !cur.cont();
        let nx_lead0 = !last_blk && (nx.cont() & 1 == 0);
        let lb = (shr1(lead, nx_lead0) & valid) | eof;
        let ctx = Ctx {
            cur,
            nx,
            pv_cont,
            bi,
            base,
            len,
            valid,
            last_blk,
            lead,
            lb,
            eof,
        };
        let o = rule(&ctx, starts);
        let mut st = o.st & lead;
        if bi == 0 {
            st |= 1; // position 0 always opens a token
        }
        starts[bi] = st;
        if bi > 0 {
            starts[bi - 1] |= o.patch;
        }
        pv_cont = cur.cont();
        cur = nx;
    }
}

pub mod classes;
pub mod classify;
pub mod literal;
mod models;
pub mod regexes;
mod simd;

pub use classes::{CharDelimiterSplit, ClassSplit};
pub use literal::{EmptyPattern, Literal};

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
/// let spans = Grammar::O200k.split_str("Hello, world!", &mut scratch);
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
            spans: Vec::with_capacity(bytes + 1),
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
        let needed = ntext + 1;
        if self.spans.len() < needed {
            self.spans.resize(needed, Span::default());
        }
    }
}

/// Uniform splitting interface implemented by every `bitcannon` pre-tokenizer:
/// [`Grammar`], [`ClassSplit`], [`CharDelimiterSplit`], and [`Literal`].
///
/// Call [`Splitter::split`] for zero-boilerplate splitting into reusable [`Scratch`] storage, or
/// [`Splitter::split_into`] to write directly into a caller-supplied `&mut [Span]` slice.
pub trait Splitter {
    /// Split `text` (well-formed UTF-8) into token spans written into `out`
    /// (`out.len() >= text.len()`), returning the number of spans written.
    #[must_use]
    fn split_into(&self, text: &[u8], scratch: &mut Scratch, out: &mut [Span]) -> usize;

    /// Split `text` (well-formed UTF-8) into reusable [`Scratch`] storage and return the resulting
    /// slice of [`Span`]s (zero heap allocations in steady state).
    #[inline]
    #[must_use]
    fn split<'s>(&self, text: &[u8], scratch: &'s mut Scratch) -> &'s [Span] {
        if text.is_empty() {
            return &[];
        }
        scratch.ensure_spans(text.len());
        let mut spans = core::mem::take(&mut scratch.spans);
        let k = self.split_into(text, scratch, &mut spans);
        scratch.spans = spans;
        &scratch.spans[..k]
    }

    /// Convenience wrapper over [`Splitter::split`] for `&str` inputs.
    #[inline]
    #[must_use]
    fn split_str<'s>(&self, text: &str, scratch: &'s mut Scratch) -> &'s [Span] {
        self.split(text.as_bytes(), scratch)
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
///     .split(text.as_bytes(), &mut scratch)
///     .iter()
///     .map(|s| &text[s.range()])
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

impl Splitter for Grammar {
    #[inline]
    fn split_into(&self, text: &[u8], scratch: &mut Scratch, out: &mut [Span]) -> usize {
        if text.is_empty() {
            return 0;
        }
        let starts = scratch.starts(text.len());
        match self {
            Self::ByteLevel => models::gpt2::split(text, starts, out),
            Self::Cl100k => models::cl100k::split_cl100k(text, starts, out),
            Self::Qwen => models::cl100k::split_qwen(text, starts, out),
            Self::Qwen35 => models::cl100k::split_qwen35(text, starts, out),
            Self::O200k => models::o200k::split(text, starts, out),
            Self::Tekken => models::tekken::split(text, starts, out),
            Self::Kimi => models::kimi::split(text, starts, out),
            Self::DeepSeek => models::deepseek::split(text, starts, out),
        }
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

impl PartialEq<(u32, u32)> for Span {
    fn eq(&self, other: &(u32, u32)) -> bool {
        self.start == other.0 && self.end == other.1
    }
}

pub(crate) const CONT: u8 = 15; // Atom::Cont

/// What a grammar wants in the text-derived `TagBlk::aux` stream. Tag-derived classes come directly
/// from bit-field tags; `AUX_CJK` is the only remaining raw-byte predicate.
pub(crate) const AUX_NONE: u8 = 0;
pub(crate) const AUX_CJK: u8 = 1; // deepseek Split-2: Han U+4E00..9FA5 ∪ kana U+3040..30FF

/// Bit-planes extracted directly from filled bit-field tags (zero dynamic LUT).
/// `p0..p3` = bits 0..3 (`lo4`), `p4` = `FLAG_NUMERIC`, `p5` = `FLAG_WORD`, `p6` = `FLAG_HAN`.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TagBlk {
    pub cont: u64,
    pub p0: u64,
    pub p1: u64,
    pub p2: u64,
    pub p3: u64,
    pub p4: u64,
    pub p5: u64,
    pub p6: u64,
    pub aux: u64,
}

/// Fused LUT-free block builder: classifies `text[base..base+len]` into a stack `[u8; 64]` on the
/// fly (zero heap `tags` buffer), skipping `any64`/`fill_cont16`/`AUX_CJK` on pure-ASCII 64B blocks.
#[inline]
pub(crate) fn build_block_tags<const AUX: u8>(
    text: &[u8],
    base: usize,
    len: usize,
    mask: u8,
    cur_tag: u8,
    cur_aux: bool,
) -> (TagBlk, u8) {
    let mut local_tags = [0u8; 64];
    if len == 64 {
        let chunk: &[u8; 64] = text[base..base + 64].try_into().unwrap();
        if crate::simd::safe::is_all_ascii64(chunk) {
            crate::classify::classify_ascii64(chunk, &mut local_tags);
            return crate::simd::safe::build64_tags_ascii(&local_tags, mask);
        }
        crate::classify::classify_block_into(text, base, 64, &mut local_tags);
        return crate::simd::safe::build64_tags_arr::<AUX>(
            text, base, &local_tags, mask, cur_tag, cur_aux,
        );
    }
    crate::classify::classify_block_into(text, base, len, &mut local_tags);
    build_block_tags_slice::<AUX>(text, &local_tags[..len], base, len, mask, cur_tag, cur_aux)
}

#[inline]
fn build_block_tags_slice<const AUX: u8>(
    text: &[u8],
    tag_slice: &[u8],
    base: usize,
    len: usize,
    mask: u8,
    cur_tag: u8,
    cur_aux: bool,
) -> (TagBlk, u8) {
    let mut b = TagBlk::default();
    let mut tag = cur_tag;
    let mut aux = cur_aux;
    for (i, &t) in tag_slice.iter().enumerate().take(len) {
        let p = base + i;
        let bit = 1u64 << i;
        if t == CONT {
            b.cont |= bit;
        } else {
            tag = t;
            aux = AUX != AUX_NONE && aux_at::<AUX>(text, p);
        }
        if mask & 0x01 != 0 {
            b.p0 |= bit * u64::from(tag & 0x01 != 0);
        }
        if mask & 0x02 != 0 {
            b.p1 |= bit * u64::from(tag & 0x02 != 0);
        }
        if mask & 0x04 != 0 {
            b.p2 |= bit * u64::from(tag & 0x04 != 0);
        }
        if mask & 0x08 != 0 {
            b.p3 |= bit * u64::from(tag & 0x08 != 0);
        }
        if mask & 0x10 != 0 {
            b.p4 |= bit * u64::from(tag & 0x10 != 0);
        }
        if mask & 0x20 != 0 {
            b.p5 |= bit * u64::from(tag & 0x20 != 0);
        }
        if mask & 0x40 != 0 {
            b.p6 |= bit * u64::from(tag & 0x40 != 0);
        }
        if AUX != AUX_NONE {
            b.aux |= bit * u64::from(aux);
        }
    }
    (b, tag)
}

/// deepseek Split-2's isolated range: Han U+4E00..9FA5 ∪ Hiragana/Katakana U+3040..30FF (all
/// 3-byte, leads E3..E9). Same predicate as `fsm_deepseek`'s `ds_is_cjk_at`.
#[inline]
pub(crate) fn is_cjk_at(text: &[u8], p: usize) -> bool {
    let b = text[p];
    if !(0xE3..=0xE9).contains(&b) || p + 2 >= text.len() {
        return false;
    }
    let cp = ((b as u32 & 0x0F) << 12)
        | ((text[p + 1] as u32 & 0x3F) << 6)
        | (text[p + 2] as u32 & 0x3F);
    (0x4E00..=0x9FA5).contains(&cp) || (0x3040..=0x30FF).contains(&cp)
}

/// The `AUX` predicate at a lead byte.
#[inline]
pub(crate) fn aux_at<const AUX: u8>(text: &[u8], p: usize) -> bool {
    match AUX {
        AUX_CJK => is_cjk_at(text, p),
        _ => false,
    }
}

// ── bitstream primitives ────────────────────────────────────────────────────────────────────────

/// `ScanThru`: move every marker in `m` forward past the run of `c` it sits in, landing on the
/// first position not in `c`.
///
/// Why `m.wrapping_add(c) & !c` in `u128`: binary addition propagates a carry bit across every
/// contiguous run of `1`s in `c` in a single hardware `add`, stopping at the first `0` bit; `& !c`
/// isolates those landing bits. Doing the add in `u128` places a run reaching bit 63 onto bit 64
/// instead of overflowing, so `e >> 64` is the exact block carry-out and `e - m` is still the
/// exact in-block span.
#[inline]
pub(crate) const fn scanthru(m: u128, c: u128) -> u128 {
    m.wrapping_add(c) & !c
}

/// Advance markers by ONE CHAR: shift one byte, then scan through the continuation bytes. Markers
/// that leave the block are dropped — their state is reconstructed from the scalar carry instead.
#[inline]
pub(crate) const fn adv(m: u64, cont: u64) -> u64 {
    scanthru((m as u128) << 1, cont as u128) as u64
}

/// Move each bit back to the lead byte of its char. Rules that look at the *next* char are stated
/// at a char's last byte; token starts must sit on leads. ≤3 steps (UTF-8 chars are ≤4 bytes).
/// Returns `(in-block, patch for the previous word)` — a char straddling the block boundary lands
/// its lead in the word we already wrote.
#[inline]
pub(crate) fn to_lead(x: u64, cont: u64, prev_cont: u64) -> (u64, u64) {
    if x & cont == 0 {
        return (x, 0);
    }
    let c = ((cont as u128) << 64) | prev_cont as u128;
    let mut y = (x as u128) << 64;
    for _ in 0..3 {
        let m = y & c;
        if m == 0 {
            break;
        }
        y = (y & !c) | (m >> 1);
    }
    ((y >> 64) as u64, y as u64)
}

/// The span from each marker of `m` forward to the END of the run of `c` it sits in, landing
/// EXCLUDED. `c` may be any combination of class streams — it is just a bitmask.
///
/// This is the closure operator, and the one the spec called `MatchStar`. Its doc used to have the
/// direction backwards ("fill from the run start through the LAST marker"), which is why callers
/// reached for it through `reverse_bits` pairs and hand-rolled their smears instead of calling it.
/// Reversed, "forward to the end of the run" reads as "is there a marker at or after me, still
/// inside this run?" — that is [`later_in_run`].
///
/// Parabix's `MatchStar` includes the position the run stops on. No rule here wants that: a rule
/// needs either the span without the landing (this) or the landing alone ([`scanthru`]). Should one
/// ever need both, it is `fill_to_last(m, c) | scanthru(m, c) as u64`.
#[inline]
pub(crate) fn fill_to_last(m: u64, c: u64) -> u64 {
    if m == 0 {
        return 0;
    }
    let (m128, c128) = (m as u128, c as u128);
    (scanthru(m128, c128).wrapping_sub(m128) | m128) as u64
}

/// **Backward.** For every position, is there a marker of `m` at or after it, inside the same run of
/// `c`? [`fill_to_last`] spans forward from a marker, so reversed it answers exactly this. All three
/// grammars spelled it out as a `reverse_bits` triple.
#[inline]
pub(crate) fn later_in_run(m: u64, c: u64) -> u64 {
    if m == 0 {
        return 0;
    }
    fill_to_last(m.reverse_bits(), c.reverse_bits()).reverse_bits()
}

/// Absolute position of the highest set bit of `x`, for a block starting at `base` (`x != 0`).
#[inline]
pub(crate) fn last_pos(base: usize, x: u64) -> usize {
    base + 63 - x.leading_zeros() as usize
}

/// `\p{N}{1,cap}` across a block edge: how many digits of the current group the run has consumed by
/// the time it leaves this block. `groups` are this block's group starts, `tn` its trailing digit
/// run. Identical in cl100k and the o200k family, so it lives here.
#[inline]
fn digits_since(groups: u64, tn: u64, n: u64, lead: u64, since: u32, cap: usize) -> u32 {
    let g = groups & tn;
    let counted = if g == 0 {
        since + (n & lead & tn).count_ones()
    } else {
        (n & lead & tn & !((1u64 << (63 - g.leading_zeros())) - 1)).count_ones()
    };
    if cap == 0 || cap >= 64 {
        counted
    } else {
        counted % cap as u32
    }
}

/// Cross-block state machine for `\p{N}{1,cap}` digit-group boundaries.
///
/// Tracks whether a digit run is open at the block edge and how many digits of the current
/// `cap`-sized group were already consumed (`Idle` makes `!open && consumed != 0` unrepresentable).
#[derive(Clone, Copy, Default)]
pub(crate) enum DigitRun {
    #[default]
    Idle,
    Open {
        consumed: u32,
    },
}

impl DigitRun {
    /// This block's group starts: a boundary every `cap` chars from the run start.
    pub(crate) fn starts(
        self,
        cap: usize,
        n: u64,
        lead: u64,
        cont: u64,
        prev_is_digit: bool,
    ) -> u64 {
        let (open, consumed) = match self {
            Self::Idle => (false, 0),
            Self::Open { consumed } => (true, consumed),
        };
        digit_groups(cap, n, lead, cont, prev_is_digit, open, consumed)
    }

    /// Carry the run into the next block. `next_is_digit` is that block's first byte.
    // Every one of these is a live bitstream register at the call site; bundling them into a
    // struct would only put an indirection between the driver and the carry it just computed.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn commit(
        &mut self,
        cap: usize,
        groups: u64,
        n: u64,
        lead: u64,
        valid: u64,
        len: usize,
        next_is_digit: bool,
    ) {
        if !next_is_digit || cap <= 1 || cap >= 64 {
            *self = Self::Idle;
            return;
        }
        let tn = trail_run(n, valid, len);
        if tn == 0 {
            *self = Self::Idle;
        } else {
            let prev_consumed = match *self {
                Self::Idle => 0,
                Self::Open { consumed } => consumed,
            };
            *self = Self::Open {
                consumed: digits_since(groups, tn, n, lead, prev_consumed, cap),
            };
        }
    }
}

/// Cross-block state machine for `\s*[\r\n]+` versus `\s+(?!\S)` — the one backward-in-time rule
/// these grammars have. `\s*[\r\n]+` runs through a whitespace run's LAST newline, so a token opens
/// right after it — but a newline arriving in a LATER block moves which newline is last, retracting
/// the pending start already written into `starts`.
#[derive(Clone, Copy, Default)]
pub(crate) enum TrailingNewline {
    #[default]
    None,
    PendingRetract {
        pos: usize,
    },
}

impl TrailingNewline {
    /// Top of a block: if a newline arrives inside the whitespace run that was open at the edge,
    /// retract the previously committed post-newline start.
    pub(crate) fn retract(
        &mut self,
        starts: &mut [u64],
        prev_ws: bool,
        ws: u64,
        nl: u64,
        valid: u64,
    ) {
        if let Self::PendingRetract { pos } = *self
            && prev_ws
            && ws & 1 != 0
            && nl & lead_run(ws, valid) != 0
        {
            starts[pos / 64] &= !(1u64 << (pos % 64));
            *self = Self::None;
        }
    }

    /// Bottom of a block: record the post-newline start a later newline could still retract.
    /// `absorbed` is what a punct run's `[\r\n]*` tail already claimed — absorption cuts the
    /// whitespace run, so a later newline cannot reach back past it.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn commit(
        &mut self,
        base: usize,
        after_nl: u64,
        ws: u64,
        valid: u64,
        len: usize,
        absorbed: u64,
        ws_next: bool,
        prev_ws: bool,
    ) {
        if !ws_next {
            *self = Self::None;
            return;
        }
        let tws = trail_run(ws, valid, len);
        if tws == 0 {
            *self = Self::None;
            return;
        }
        let a = after_nl & tws & !absorbed;
        if a != 0 {
            *self = Self::PendingRetract {
                pos: last_pos(base, a),
            };
        } else if !(tws & 1 != 0 && prev_ws) {
            *self = Self::None; // a fresh run with no newline yet — nothing left to retract
        }
    }
}

/// Run of `x` that starts at bit 0.
#[inline]
pub(crate) fn lead_run(x: u64, valid: u64) -> u64 {
    let z = !x & valid;
    if z == 0 {
        valid
    } else {
        (z & z.wrapping_neg()) - 1
    }
}

/// Run of `x` that ends at bit `len - 1` (0 if that bit is clear).
#[inline]
pub(crate) fn trail_run(x: u64, valid: u64, len: usize) -> u64 {
    if x & (1u64 << (len - 1)) == 0 {
        return 0;
    }
    let z = !x & valid;
    if z == 0 {
        valid
    } else {
        valid & !((1u64 << (64 - z.leading_zeros())) - 1)
    }
}

/// `\p{N}{1,cap}` — a group boundary every `cap` chars from the run start. The one non-local rule
/// in every tiktoken-family grammar, so it lives here rather than three times over.
///
/// `cap == 0` or `>= 64` means an unbounded `\p{N}+`: the run is one token and there is nothing to
/// do (and the shifts below would be UB). `dig_since` resumes a run that crossed the block edge —
/// re-masking with `n` at every hop matters, because the carry only says the byte *at* the edge was
/// a digit, not that the run survived it.
#[inline]
fn digit_groups(
    cap: usize,
    n: u64,
    lead: u64,
    cont: u64,
    prev_is_digit: bool,
    dig_run: bool,
    dig_since: u32,
) -> u64 {
    if n == 0 {
        return 0;
    }
    if cap == 1 {
        return n & lead;
    }
    let mut m = n & lead & !((n << 1) | u64::from(prev_is_digit));
    if cap == 0 || cap >= 64 {
        return m; // an unbounded `\p{N}+`: the run is one token
    }
    let capu = cap as u32;
    if dig_run && prev_is_digit {
        let mut s = lead & lead.wrapping_neg() & n; // first lead of the block
        for _ in 0..((capu - dig_since % capu) % capu) {
            s = adv(s, cont) & n & lead;
        }
        m |= s;
    }
    let mut groups = m;
    if n & cont == 0 {
        // Fast path: every digit here is single-byte, so "CAP chars on" is a plain shift against a
        // mask asking that the skipped positions were digits too — what the `adv` chain checks.
        let mut nk = n;
        let mut k = 1;
        while k < cap {
            nk &= n << k;
            k += 1;
        }
        while m != 0 {
            m = (m << cap) & nk;
            groups |= m;
        }
    } else {
        while m != 0 {
            let mut e = m;
            for _ in 0..cap {
                e = adv(e, cont) & n & lead;
            }
            if e == 0 {
                break;
            }
            groups |= e;
            m = e;
        }
    }
    groups
}

// ── emit ────────────────────────────────────────────────────────────────────────────────────────

/// Convert a `starts` bitmap into contiguous `[start, end)` token spans (used by all 8 regex
/// grammars, where every start opens a real token and bit 0 is always set).
///
/// Why `count_ones()` + `chunks_exact_mut(4)` + exact `match` tail: slicing `out[w..w + cnt]`
/// once per 64B block hoists the bounds check out of the per-token loop, 4-way unrolling exposes
/// `trailing_zeros` ILP (`m0..m3` clear sequentially while `tzcnt` executes in parallel), and the
/// exact 0..3 remainder switch eliminates data-dependent loop-exit branch mispredicts (+24–69%).
pub(crate) fn emit_spans(starts: &[u64], nblk: usize, n: usize, out: &mut [Span]) -> usize {
    let (mut w, mut open) = (0usize, 0u32);
    for (bi, &word) in starts.iter().enumerate().take(nblk) {
        let mut m = if bi == 0 { word & !1 } else { word };
        if m == 0 {
            continue;
        }
        let cnt = m.count_ones() as usize;
        let base = (bi * 64) as u32;
        let dst = &mut out[w..w + cnt];
        let (chunks, rem) = dst.as_chunks_mut::<4>();
        for c in chunks {
            let m0 = m;
            let m1 = m0 & (m0 - 1);
            let m2 = m1 & (m1 - 1);
            let m3 = m2 & (m2 - 1);
            m = m3 & (m3 - 1);
            let p0 = base + m0.trailing_zeros();
            let p1 = base + m1.trailing_zeros();
            let p2 = base + m2.trailing_zeros();
            let p3 = base + m3.trailing_zeros();
            c[0] = Span::new(open, p0);
            c[1] = Span::new(p0, p1);
            c[2] = Span::new(p1, p2);
            c[3] = Span::new(p2, p3);
            open = p3;
        }
        match rem {
            [r0] => {
                let p0 = base + m.trailing_zeros();
                *r0 = Span::new(open, p0);
                open = p0;
            }
            [r0, r1] => {
                let m1 = m & (m - 1);
                let p0 = base + m.trailing_zeros();
                let p1 = base + m1.trailing_zeros();
                *r0 = Span::new(open, p0);
                *r1 = Span::new(p0, p1);
                open = p1;
            }
            [r0, r1, r2] => {
                let m1 = m & (m - 1);
                let m2 = m1 & (m1 - 1);
                let p0 = base + m.trailing_zeros();
                let p1 = base + m1.trailing_zeros();
                let p2 = base + m2.trailing_zeros();
                *r0 = Span::new(open, p0);
                *r1 = Span::new(p0, p1);
                *r2 = Span::new(p1, p2);
                open = p2;
            }
            _ => {}
        }
        w += cnt;
    }
    out[w] = Span::new(open, n as u32);
    w + 1
}

/// Convert a `starts` bitmap into spans where bits also set in `fake` close the previous token
/// without opening a new one (how [`classes::class_runs_into`] drops whitespace/punctuation runs).
pub(crate) fn emit_spans_masked(
    starts: &[u64],
    fake: &[u64],
    nblk: usize,
    n: usize,
    out: &mut [Span],
) -> usize {
    let (mut w, mut open) = (0usize, u32::MAX);
    for (bi, &word) in starts.iter().enumerate().take(nblk) {
        let mut m = word;
        let fw = fake.get(bi).copied().unwrap_or(0);
        let base = (bi * 64) as u32;
        while m != 0 {
            let t = m.trailing_zeros();
            let pos = base + t;
            if open != u32::MAX {
                out[w] = Span::new(open, pos);
                w += 1;
            }
            open = if (fw >> t) & 1 != 0 { u32::MAX } else { pos };
            m &= m - 1;
        }
    }
    if open != u32::MAX {
        out[w] = Span::new(open, n as u32);
        w += 1;
    }
    w
}

/// Byte length of the contraction at `i` (2 or 3), or 0. `ci` picks cl100k/o200k's `(?i:)` form
/// over GPT-2's case-sensitive one.
#[inline]
pub(crate) fn contr_len(text: &[u8], i: usize, ci: bool) -> usize {
    // Unicode case folding also maps long s (U+017F) to s.
    if ci && text.get(i..i + 3) == Some(b"'\xC5\xBF".as_slice()) {
        return 3;
    }
    let n = text.len();
    if i + 1 >= n || text[i] != b'\'' || text[i + 1] >= 0x80 {
        return 0;
    }
    let c1 = if ci { text[i + 1] | 0x20 } else { text[i + 1] };
    match c1 {
        b's' | b't' | b'm' | b'd' => 2,
        b'r' | b'v' | b'l' if i + 2 < n && text[i + 2] < 0x80 => {
            let c2 = if ci { text[i + 2] | 0x20 } else { text[i + 2] };
            usize::from((matches!(c1, b'r' | b'v') && c2 == b'e') || (c1 == b'l' && c2 == b'l')) * 3
        }
        _ => 0,
    }
}

#[cfg(test)]
mod op_tests {
    use super::{fill_to_last, scanthru};

    /// Brute force: from every marker, walk forward while `c` holds, marking what we cross.
    fn star_ref(m: u64, c: u64) -> u64 {
        let mut out = 0u64;
        for p in 0..64 {
            if m >> p & 1 == 0 {
                continue;
            }
            out |= 1 << p;
            let mut q = p;
            while q < 63 && c >> (q + 1) & 1 != 0 {
                q += 1;
                out |= 1 << q;
            }
        }
        out
    }

    /// The smear shape the grammars use: step into the run, span to its end, add the marker back.
    #[test]
    fn fill_to_last_is_the_closure() {
        for &(m, c) in &[
            (0b0001u64, 0b1110u64),
            (0b0010, 0b1110),
            (0b0001, 0b0000),
            (1, !0u64 >> 1),
            (0x0000_0001_0000_0100, 0x0000_00FE_0000_FE00),
            (0xAAAA_AAAA_AAAA_AAAA, 0x5555_5555_5555_5555),
        ] {
            let stepped = (m << 1) & c;
            let got = fill_to_last(stepped, c) | m;
            assert_eq!(got, star_ref(m, c), "m={m:#018x} c={c:#018x}");
        }
    }

    /// The two operators against each other, so the distinction stays pinned.
    #[test]
    fn scanthru_lands_and_fill_to_last_spans() {
        let (m, c) = (0b0010u64, 0b1110u64);
        assert_eq!(
            scanthru(m as u128, c as u128) as u64,
            0b10000,
            "landing only"
        );
        assert_eq!(fill_to_last(m, c), 0b01110, "span, landing excluded");
    }
}
