//! The pre-tokenizer half of the pipeline: the [`PreTokenize`] trait, its scratch
//! buffers, the [`PreTokenizer`] enum, and the shared `split*` primitives
//! the concrete pre-tokenizers are built from.

use crate::pre_tokenizers::{
    bert::BertPreTokenizer,
    delimiter::CharDelimiterSplit,
    digits::Digits,
    fixed_length::FixedLength,
    punctuation::Punctuation,
    sequence::Sequence,
    split::Split as SplitPretok,
    whitespace::{Whitespace, WhitespaceSplit},
};
use crate::tokenizer::{Result, SplitDelimiterBehavior};
use bitcannon::Span;
use bitcannon::classify::classify;

/// Range-based pre-tokenization: yields spans into the input rather than owned
/// substrings, so the pipeline can pre-tokenize without allocating.
///
/// # Safety
///
/// [`PreTokenize::pre_tokenize`] produces [`Span`] objects that `PreTokenizer::pre_tokens` wraps in a [`PreTokens`].
/// For performance reasons, [`PreTokens::iter`] turns every span into a `&str` with [`str::get_unchecked`].
/// As a consequence, every implementation of this trait *MUST* ensure the following invariants for each [`Span`],
/// for every `text` of at most [`u32::MAX`] bytes:
///
/// * `span.end <= text.len()`: the span is inside the text
/// * `span.start <= span.end`: the span is not reversed
/// * `text.is_char_boundary(start)` and `text.is_char_boundary(end)`: the start and end offset must be UTF-8 char boundaries
/// * The offsets are relative to the `text`.
///
/// A [`Span`] holds `u32` offsets, which cannot address a longer `text`.
/// The caller refuses such a `text` before it trusts the spans.
pub unsafe trait PreTokenize {
    /// Split `text` into pre-tokens, appending to `out`. Ranges are into `text`.
    /// `scratch` holds the working buffers, see [`PreTokenizerScratch`].
    fn pre_tokenize(
        &self,
        text: &str,
        scratch: &mut PreTokenizerScratch,
        out: &mut Vec<Span>,
    ) -> Result<()>;
}

/// A chunk of text and the pre-token spans from [`PreTokenize`].
///
/// Every span satisfies the [`PreTokenize`] invariants for the chunk,
/// which allows unchecked slicing.
#[derive(Clone, Copy)]
pub struct PreTokens<'a> {
    chunk: &'a str,
    spans: &'a [Span],
}

impl<'a> PreTokens<'a> {
    /// # Safety
    ///
    /// Every span must satisfy the [`PreTokenize`] invariants for `chunk`:
    /// - the start and the end of the span are inside the chunk
    /// - the span is not reversed
    /// - the span starts and ends on char boundaries
    unsafe fn new_unchecked(chunk: &'a str, spans: &'a [Span]) -> Self {
        Self { chunk, spans }
    }

    pub fn chunk(&self) -> &'a str {
        self.chunk
    }

    pub fn spans(&self) -> &'a [Span] {
        self.spans
    }

    /// Every span with the text it covers.
    pub fn iter(&self) -> impl Iterator<Item = (Span, &'a str)> + use<'a> {
        let chunk = self.chunk;
        self.spans.iter().map(move |&span| {
            // SAFETY: `new_unchecked` requires every span to be a char-boundary range of `chunk`.
            (span, unsafe { chunk.get_unchecked(span.range()) })
        })
    }
}

/// The working buffers a [`PreTokenize`] impl needs to split a text into pre-tokens.
#[derive(Default)]
pub struct PreTokenizerScratch {
    /// One [`bitcannon`] atom tag per input byte, what [`bitcannon::classify::classify`] writes
    /// and the grammars read.
    tags: Vec<u8>,
    /// An intermediate buffer in which the FSM writes the Span before they get appended to the output
    spans: Vec<Span>,
    /// The `u64` bitmaps a bitstream grammar works in: the token starts, the flags its operators
    /// key on, and the scratch the multi-pass folds carry between blocks. One bit per input byte.
    starts: Vec<u64>,
    flags: Vec<u64>,
    later: Vec<u64>,
    /// The two buffers a [`Sequence`] reads and writes as each of its children subdivides
    /// the spans the child before it produced. Handed out by [`Self::take_pair`] rather than
    /// borrowed, so the sequence can pass the rest of the scratch to its children while it holds
    /// them.
    pub(super) pair: [Vec<Span>; 2],
}

impl PreTokenizerScratch {
    /// Run `fsm` over `bytes` and append the spans it cut to `out`, for an FSM that scans the bytes
    /// itself and so has no use for the atom tags. Skips the [`classify`]
    pub(crate) fn split_on_bytes(
        &mut self,
        bytes: &[u8],
        fsm: impl FnOnce(&[u8], &mut [Span]) -> usize,
        out: &mut Vec<Span>,
    ) {
        let n = bytes.len();
        let spans = &mut self.spans;
        if spans.len() < n + 1 {
            spans.resize(n + 1, Span::default());
        }
        let k = fsm(bytes, &mut spans[..n + 1]);
        out.extend_from_slice(&spans[..k]);
    }

    /// Tag every byte of `bytes` with its [`bitcannon`] atom class, run `split` over the tags, and
    /// append the spans to `out`. `split` works off bitstreams, so it also gets three `u64` bitmaps:
    /// token starts, the flags its operators key on, and the fold scratch.
    pub(crate) fn split_on_bits(
        &mut self,
        bytes: &[u8],
        split: impl FnOnce(&[u8], &[u8], &mut [u64], &mut [u64], &mut [u64], &mut [Span]) -> usize,
        out: &mut Vec<Span>,
    ) {
        let n = bytes.len();
        if n == 0 {
            return;
        }
        let Self {
            tags,
            starts,
            flags,
            later,
            ..
        } = self;
        if tags.len() < n {
            tags.resize(n, 0);
        }
        let words = n.div_ceil(64) + 1;
        if starts.len() < words {
            starts.resize(words, 0);
            flags.resize(words, 0);
            later.resize(2 * words, 0);
        }
        classify(bytes, &mut tags[..n]);
        let base = out.len();
        out.reserve(n + 1);
        // SAFETY: `reserve` covers the splitter's worst case of one
        // span per byte plus one, `Span` has no drop glue, and `set_len` counts only what was written.
        let k = unsafe {
            split(
                bytes,
                &tags[..n],
                &mut starts[..words],
                &mut flags[..words],
                &mut later[..2 * words],
                std::slice::from_raw_parts_mut(out.as_mut_ptr().add(base), n + 1),
            )
        };
        debug_assert!(k <= n + 1);
        // SAFETY: the splitter wrote `k <= n + 1` spans from `base`.
        unsafe { out.set_len(base + k) };
    }

    /// Run `bitcannon` directly from `bytes` (zero `tags` pass when `needs_tags == false`)
    /// without materializing `Vec<Span>`, returning `(&[u64], nblk)`.
    pub(crate) fn compute_bit_starts(
        &mut self,
        bytes: &[u8],
        needs_tags: bool,
        run: impl FnOnce(&[u8], &[u8], &mut [u64], &mut [u64], &mut [u64]) -> usize,
    ) -> (&[u64], usize) {
        let n = bytes.len();
        if n == 0 {
            return (&[], 0);
        }
        let Self {
            tags,
            starts,
            flags,
            later,
            ..
        } = self;
        let words = n.div_ceil(64) + 1;
        if starts.len() < words {
            starts.resize(words, 0);
            flags.resize(words, 0);
            later.resize(2 * words, 0);
        }
        // On `aarch64`, `build64_direct` fuses both ASCII and non-ASCII classification directly
        // into NEON registers, so `tags` is always `&[]` (zero `tags: Vec<u8>` allocation/pass).
        // On other targets, use `&[]` on ASCII-dominant chunks and pre-classify non-ASCII chunks
        // in one hoisted loop.
        #[cfg(target_arch = "aarch64")]
        let use_tags = needs_tags;
        #[cfg(not(target_arch = "aarch64"))]
        let use_tags = needs_tags || (bytes[0] >= 0x80 && bytes[n / 2] >= 0x80);

        let tag_slice: &[u8] = if use_tags {
            if tags.len() < n {
                tags.resize(n, 0);
            }
            classify(bytes, &mut tags[..n]);
            &tags[..n]
        } else {
            &[]
        };
        let nblk = run(
            bytes,
            tag_slice,
            &mut starts[..words],
            &mut flags[..words],
            &mut later[..2 * words],
        );
        (&starts[..nblk], nblk)
    }

    /// Take the sequence's two buffers, leaving empty ones behind.
    pub(crate) fn take_pair(&mut self) -> [Vec<Span>; 2] {
        std::mem::take(&mut self.pair)
    }

    /// Give back what [`Self::take_pair`] handed out, so the next sequence reuses the allocations.
    pub(crate) fn put_pair(&mut self, pair: [Vec<Span>; 2]) {
        self.pair = pair;
    }
}

/// The pre-tokenizers a [`Tokenizer`](super::Tokenizer) can run.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum PreTokenizer {
    Bert(BertPreTokenizer),
    Delimiter(CharDelimiterSplit),
    Digits(Digits),
    FixedLength(FixedLength),
    Punctuation(Punctuation),
    Sequence(Sequence),
    Split(SplitPretok),
    #[cfg(feature = "unicode-scripts")]
    UnicodeScripts(crate::pre_tokenizers::unicode_scripts::UnicodeScripts),
    Whitespace(Whitespace),
    WhitespaceSplit(WhitespaceSplit),
    None,
}

// SAFETY: every arm but `None` forwards to another `PreTokenize` impl, which upholds the contract itself.
// `None` emits the single span covering all of `text`, whose ends are `0` and `text.len()`.
impl PreTokenizer {
    /// Fast path for native `bitcannon` grammars (including `Sequence([Split, ByteLevel])` and
    /// `deepseek`'s 3-Split composition): returns `Some((starts_bitmap, nblk))` without
    /// materializing `Vec<Span>`. Returns `None` for any other pre-tokenizer.
    #[inline]
    pub(crate) fn bitcannon_starts<'a>(
        &self,
        text: &str,
        scratch: &'a mut PreTokenizerScratch,
    ) -> Option<(&'a [u64], usize)> {
        if text.is_empty() {
            return Some((&[], 0));
        }
        match self {
            Self::Split(s) => {
                let g = s.bitcannon_grammar()?;
                Some(scratch.compute_bit_starts(
                    text.as_bytes(),
                    false,
                    |t, tags, starts, flags, later| g.starts(t, tags, starts, flags, later),
                ))
            }
            Self::Sequence(seq) => {
                if seq.is_deepseek() {
                    return Some(scratch.compute_bit_starts(
                        text.as_bytes(),
                        false,
                        |t, tags, starts, _flags, _later| {
                            bitcannon::bitcannon_deepseek_starts(t, tags, starts)
                        },
                    ));
                }
                let mut work = seq
                    .pre_tokenizers()
                    .iter()
                    .filter(|c| !matches!(c, PreTokenizer::None));
                if let (Some(PreTokenizer::Split(s)), None) = (work.next(), work.next()) {
                    let g = s.bitcannon_grammar()?;
                    return Some(scratch.compute_bit_starts(
                        text.as_bytes(),
                        false,
                        |t, tags, starts, flags, later| g.starts(t, tags, starts, flags, later),
                    ));
                }
                None
            }
            _ => None,
        }
    }

    /// Splits `text` into pre-tokens.
    pub(crate) fn pre_tokens<'a>(
        &self,
        text: &'a str,
        scratch: &mut PreTokenizerScratch,
        spans: &'a mut Vec<Span>,
    ) -> Result<PreTokens<'a>> {
        // A [`Span`] holds `u32` offsets, which cannot address a longer text.
        if text.len() > u32::MAX as usize {
            return Err(format!(
                "sequence too long to pre-tokenize: {} bytes after normalization, the limit is {}",
                text.len(),
                u32::MAX
            )
            .into());
        }
        spans.clear();
        self.pre_tokenize(text, scratch, spans)?;

        #[cfg(debug_assertions)]
        for span in spans.iter() {
            let range = span.range();
            debug_assert!(
                range.start <= range.end
                    && text.is_char_boundary(range.start)
                    && text.is_char_boundary(range.end),
                "{self:?} broke the PreTokenize contract: emitted {span:?} for {text:?}",
            );
        }

        // SAFETY: `spans` was empty before the call and `text` fits in `u32` offsets, so
        // `PreTokenize` guarantees every span in it is a valid range of `text`.
        Ok(unsafe { PreTokens::new_unchecked(text, spans) })
    }
}

unsafe impl PreTokenize for PreTokenizer {
    fn pre_tokenize(
        &self,
        text: &str,
        scratch: &mut PreTokenizerScratch,
        out: &mut Vec<Span>,
    ) -> Result<()> {
        match self {
            Self::None => {
                out.push(Span {
                    start: 0,
                    end: text.len() as u32,
                });
                Ok(())
            }
            Self::Bert(pretok) => pretok.pre_tokenize(text, scratch, out),
            Self::Delimiter(pretok) => pretok.pre_tokenize(text, scratch, out),
            Self::Digits(pretok) => pretok.pre_tokenize(text, scratch, out),
            Self::FixedLength(pretok) => pretok.pre_tokenize(text, scratch, out),
            Self::Punctuation(pretok) => pretok.pre_tokenize(text, scratch, out),
            Self::Sequence(pretok) => pretok.pre_tokenize(text, scratch, out),
            Self::Split(pretok) => pretok.pre_tokenize(text, scratch, out),
            #[cfg(feature = "unicode-scripts")]
            Self::UnicodeScripts(pretok) => pretok.pre_tokenize(text, scratch, out),
            Self::Whitespace(pretok) => pretok.pre_tokenize(text, scratch, out),
            Self::WhitespaceSplit(pretok) => pretok.pre_tokenize(text, scratch, out),
        }
    }
}

/// What [`split`] does with each split it forms
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum SplitPolicy {
    /// Drop it, emit no split
    Remove,
    /// Emit it whole as one split
    Keep,
    /// Emit each character as its own split
    Isolate,
}

/// Splits `text` into same-class groups, emitting each as a [`Span`]
/// according to its [`SplitPolicy`].
///
/// `classify` maps each char to a small `Copy + Eq` class, the current
/// split ends whenever the class changes (or on every char of an `Isolate`
/// class), and `policy` decides what becomes of it. Ranges are byte offsets
/// into `text`.
#[inline(always)]
pub(crate) fn split<C: Copy + PartialEq>(
    text: &str,
    out: &mut Vec<Span>,
    classify: impl Fn(char) -> C,
    policy: impl Fn(C) -> SplitPolicy,
) {
    let mut start: u32 = 0;
    let mut prev: Option<C> = None;

    for (i, ch) in text.char_indices() {
        let c = classify(ch);
        if let Some(p) = prev
            && (p != c || policy(c) == SplitPolicy::Isolate)
        {
            if policy(p) != SplitPolicy::Remove {
                out.push(Span {
                    start,
                    end: i as u32,
                });
            }
            start = i as u32;
        }
        prev = Some(c);
    }

    if let Some(p) = prev
        && policy(p) != SplitPolicy::Remove
    {
        out.push(Span {
            start,
            end: text.len() as u32,
        });
    }
}

/// Splits `text` around a single delimiter predicate, honoring the full
/// [`SplitDelimiterBehavior`] contract. The pipeline-side equivalent of
/// `NormalizedString::split(pattern, behavior)` for a char predicate.
///
/// The three non-merging behaviors reduce to a [`SplitPolicy`] on the delimiter
/// class and reuse [`split`]. The two merge variants are their own single pass:
/// - `MergedWithPrevious` cuts the split *after* each delimiter, so a delimiter
///   joins the run before it (`"the-final"` -> `["the-", "final"]`).
/// - `MergedWithNext` cuts *before* each delimiter, so it joins the run after it
///   (`"the-final"` -> `["the", "-final"]`).
pub(crate) fn split_delimiter(
    text: &str,
    out: &mut Vec<Span>,
    is_delim: impl Fn(char) -> bool,
    behavior: SplitDelimiterBehavior,
) {
    use SplitDelimiterBehavior::*;

    let delim_policy = match behavior {
        Removed => SplitPolicy::Remove,
        Isolated => SplitPolicy::Isolate,
        Contiguous => SplitPolicy::Keep,
        MergedWithPrevious => {
            let mut start: u32 = 0;
            for (i, ch) in text.char_indices() {
                if is_delim(ch) {
                    let end = (i + ch.len_utf8()) as u32;
                    out.push(Span { start, end });
                    start = end;
                }
            }
            if (start as usize) < text.len() {
                out.push(Span {
                    start,
                    end: text.len() as u32,
                });
            }
            return;
        }
        MergedWithNext => {
            let mut start: u32 = 0;
            for (i, ch) in text.char_indices() {
                if is_delim(ch) {
                    let i = i as u32;
                    // skip the empty span before a leading run of delimiters
                    if i > start {
                        out.push(Span { start, end: i });
                    }
                    start = i;
                }
            }
            if (start as usize) < text.len() {
                out.push(Span {
                    start,
                    end: text.len() as u32,
                });
            }
            return;
        }
    };

    split(text, out, is_delim, |d| {
        if d { delim_policy } else { SplitPolicy::Keep }
    });
}

/// Applies a [`SplitDelimiterBehavior`] to a match segmentation and appends the
/// resulting pieces to `out`.
///
/// `matches` is the `(offsets, is_match)` sequence covering the whole input,
/// so regex matches interleaved with the gaps between them (exactly what
/// `Pattern::find_matches` produces). This is the pipeline-side equivalent of
/// the fold in `NormalizedString::split`; the arms mirror it exactly. Empty and
/// removed pieces are dropped.
pub(crate) fn split_matches(
    out: &mut Vec<Span>,
    matches: Vec<((usize, usize), bool)>,
    behavior: SplitDelimiterBehavior,
) {
    use SplitDelimiterBehavior::*;

    // (offsets, should_remove), mirroring `NormalizedString::split`.
    let splits: Vec<((usize, usize), bool)> = match behavior {
        Isolated => matches.into_iter().map(|(o, _)| (o, false)).collect(),
        Removed => matches, // should_remove == is_match
        Contiguous => {
            let mut previous_match = false;
            matches
                .into_iter()
                .fold(vec![], |mut acc, (offsets, is_match)| {
                    if is_match == previous_match {
                        if let Some(((_, end), _)) = acc.last_mut() {
                            *end = offsets.1;
                        } else {
                            acc.push((offsets, false));
                        }
                    } else {
                        acc.push((offsets, false));
                    }
                    previous_match = is_match;
                    acc
                })
        }
        MergedWithPrevious => {
            let mut previous_match = false;
            matches
                .into_iter()
                .fold(vec![], |mut acc, (offsets, is_match)| {
                    if is_match && !previous_match {
                        if let Some(((_, end), _)) = acc.last_mut() {
                            *end = offsets.1;
                        } else {
                            acc.push((offsets, false));
                        }
                    } else {
                        acc.push((offsets, false));
                    }
                    previous_match = is_match;
                    acc
                })
        }
        MergedWithNext => {
            let mut previous_match = false;
            let mut splits =
                matches
                    .into_iter()
                    .rev()
                    .fold(vec![], |mut acc, (offsets, is_match)| {
                        if is_match && !previous_match {
                            if let Some(((start, _), _)) = acc.last_mut() {
                                *start = offsets.0;
                            } else {
                                acc.push((offsets, false));
                            }
                        } else {
                            acc.push((offsets, false));
                        }
                        previous_match = is_match;
                        acc
                    });
            splits.reverse();
            splits
        }
    };

    for ((start, end), should_remove) in splits {
        if !should_remove && start != end {
            out.push(Span {
                start: start as u32,
                end: end as u32,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pre_tokenizers::split::SplitPattern;
    use bitcannon::regexes::GPT2 as GPT2_REGEX_STR;

    fn variant_name(pre_tokenizer: &PreTokenizer) -> &'static str {
        match pre_tokenizer {
            PreTokenizer::Bert(_) => "Bert",
            PreTokenizer::Delimiter(_) => "Delimiter",
            PreTokenizer::Digits(_) => "Digits",
            PreTokenizer::FixedLength(_) => "FixedLength",
            PreTokenizer::Punctuation(_) => "Punctuation",
            PreTokenizer::Sequence(_) => "Sequence",
            PreTokenizer::Split(_) => "Split",
            #[cfg(feature = "unicode-scripts")]
            PreTokenizer::UnicodeScripts(_) => "UnicodeScripts",
            PreTokenizer::Whitespace(_) => "Whitespace",
            PreTokenizer::WhitespaceSplit(_) => "WhitespaceSplit",
            PreTokenizer::None => "None",
        }
    }

    const HOSTILE: &[&str] = &[
        "",
        " ",
        "\r",
        "\r\n\n",
        "hello world",
        "café naïve",
        "a\u{0301}b\u{0301}\u{0301}c",
        "中文分词。ひらがな 한글",
        "😀👍🏽 👨‍👩‍👧‍👦 x",
        "\u{FEFF}leading bom",
        "مرحبا\u{200F} العربية",
        "नरेंद्र मोदी",
        "hello▁world▁▁",
        "a1b22c333d4444 42 ½²¼ Ⅷ",
        "!!!...?! a, b; c",
        "  \t  trailing   ",
        "Ⓘ\u{200D}x_y a-b'c",
    ];

    /// Every variant must produce spans that [`Tokenizer::encode_sequence`] can hand to `str::get_unchecked`
    #[test]
    fn every_pre_tokenizer_emits_sliceable_spans() {
        use crate::pre_tokenizers::digits::Digits;
        use crate::pre_tokenizers::fixed_length::FixedLength;
        use crate::pre_tokenizers::punctuation::Punctuation;
        use crate::tokenizer::SplitDelimiterBehavior::*;

        let literal_split = |pattern: &str, behavior| {
            SplitPretok::new(SplitPattern::String(pattern.to_owned()), behavior, false).unwrap()
        };
        // The gpt2 regex is recognized, so this routes to `fsm_byte_level` with no regex backend.
        let gpt2_split =
            SplitPretok::new(SplitPattern::Regex(GPT2_REGEX_STR.into()), Isolated, false).unwrap();

        // `mut` + a cfg'd push rather than a `#[cfg]` on a `vec!` element: attributes on
        // expression position are not stable.
        #[allow(unused_mut)]
        let mut cases = vec![
            PreTokenizer::Bert(BertPreTokenizer),
            PreTokenizer::Delimiter(CharDelimiterSplit::new(' ')),
            PreTokenizer::Delimiter(CharDelimiterSplit::new('▁')),
            PreTokenizer::Digits(Digits::new(true)),
            PreTokenizer::Digits(Digits::new(false)),
            PreTokenizer::FixedLength(FixedLength::new(3)),
            PreTokenizer::FixedLength(FixedLength::new(0)),
            PreTokenizer::Punctuation(Punctuation::new(Removed)),
            PreTokenizer::Punctuation(Punctuation::new(Isolated)),
            PreTokenizer::Punctuation(Punctuation::new(Contiguous)),
            PreTokenizer::Punctuation(Punctuation::new(MergedWithPrevious)),
            PreTokenizer::Punctuation(Punctuation::new(MergedWithNext)),
            PreTokenizer::Sequence(Sequence::new(vec![
                PreTokenizer::WhitespaceSplit(WhitespaceSplit),
                PreTokenizer::Punctuation(Punctuation::new(Isolated)),
            ])),
            PreTokenizer::Split(gpt2_split),
            PreTokenizer::Split(literal_split("▁", MergedWithPrevious)),
            PreTokenizer::Split(literal_split("▁", MergedWithNext)),
            PreTokenizer::Split(literal_split(" ", Removed)),
            PreTokenizer::Whitespace(Whitespace),
            PreTokenizer::WhitespaceSplit(WhitespaceSplit),
            PreTokenizer::None,
        ];
        #[cfg(feature = "unicode-scripts")]
        cases.push(PreTokenizer::UnicodeScripts(
            crate::pre_tokenizers::unicode_scripts::UnicodeScripts::new(),
        ));

        let mut covered: Vec<&str> = cases.iter().map(variant_name).collect();
        covered.sort_unstable();
        covered.dedup();
        #[allow(unused_mut)]
        let mut expected: Vec<&str> = vec![
            "Bert",
            "Delimiter",
            "Digits",
            "FixedLength",
            "None",
            "Punctuation",
            "Sequence",
            "Split",
            "Whitespace",
            "WhitespaceSplit",
        ];
        #[cfg(feature = "unicode-scripts")]
        expected.push("UnicodeScripts");
        expected.sort_unstable();
        assert_eq!(
            covered, expected,
            "every PreTokenizer variant needs a case above",
        );

        let mut scratch = PreTokenizerScratch::default();
        let mut spans = Vec::new();
        for pre_tokenizer in &cases {
            for text in HOSTILE {
                spans.clear();
                pre_tokenizer
                    .pre_tokenize(text, &mut scratch, &mut spans)
                    .unwrap();
                for span in &spans {
                    let range = span.range();
                    assert!(
                        range.start <= range.end,
                        "{} reversed {span:?} on {text:?}",
                        variant_name(pre_tokenizer),
                    );
                    assert!(
                        text.is_char_boundary(range.start) && text.is_char_boundary(range.end),
                        "{} cut {span:?} off a character boundary of {text:?}",
                        variant_name(pre_tokenizer),
                    );
                    // What the pipeline does with the span. Slicing checked here is the point: it
                    // panics on exactly the ranges `get_unchecked` would turn into undefined behavior.
                    assert!(text.get(range).is_some());
                }
            }
        }
    }
}
