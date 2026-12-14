//! Writes SentencePiece's `▁` into the text, where the spaces used to be.
//!
//! SentencePiece tokenizers have no token for a space.
//! A space is folded into the word that follows it and written `▁`.
//! That character marks where a word starts *and* separates words, so the code below calls it the delimiter.
//!
//! In a version 1.0 `tokenizer.json`, one `Metaspace` pre-tokenizer rewrites the text and cuts it into words.
//! tk-convert rebuilds it as this piece normalizer plus a [`Split`] on the delimiter.
//! As a piece normalizer, it writes the delimiter at the beginning of each piece of text between added tokens, never in front of an added token, usually after the added token
//!
//! [`Split`]: crate::pre_tokenizers::split::Split

use std::iter;

use bitcannon::classes::class_runs_into;
use bitcannon::classify::mask;

use crate::pipeline::{PreTokenizerScratch, Span};

/// Whether a `Metaspace` writes the delimiter at the start of a piece that has no leading space.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum PrependScheme {
    /// Prefix every piece with the delimiter
    Always,
    /// Only prefix the piece that starts at index 0 in the input sequence
    First,
    /// Do not prefix pieces
    Never,
}

/// Which characters a [`Metaspace`] treats as whitespace.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum WhitespaceMatch {
    /// Each ASCII space (`U+0020`) becomes one delimiter. Tabs and newlines stay as they are.
    OnlySpace,
    /// Each run of Unicode whitespace becomes one delimiter.
    // A 1.0 `WhitespaceSplit` in front of a `Metaspace` is the only shape that needs it, and that
    // `WhitespaceSplit` drops every run.
    AnyUnicode,
}

/// Writes the delimiter where words start (after a space)
#[derive(Debug, Clone, PartialEq)]
pub struct Metaspace {
    /// `▁` (U+2581) for every SentencePiece model we know of, but the config is free to use
    /// another character.
    delimiter: char,
    /// How to decide whether the piece gets a delimiter prefix.
    /// - [`PrependScheme::Always`]: all pieces get prefixed, `"Hey you"` becomes `"▁Hey▁you"`.
    /// - [`PrependScheme::Never`]: no piece gets prefixed `"Hey▁you"`.
    /// - [`PrependScheme::First`]: Only the piece at the very beginning of the sentence gets prefixed.
    ///
    /// A piece that already starts with whitespace or the delimiter gets no prefix.
    prepend: PrependScheme,
    /// Which characters are rewritten as the delimiter.
    /// - [`WhitespaceMatch::OnlySpace`]: `"Hey\tyou  all"` becomes `"▁Hey\tyou▁▁all"`.
    ///   example: `mistralai/Mistral-7B-v0.1`
    /// - [`WhitespaceMatch::AnyUnicode`]: `"Hey\tyou  all"` becomes `"▁Hey▁you▁all"`.
    ///   example: `google-t5/t5-base`
    whitespace_match: WhitespaceMatch,
}

impl Metaspace {
    pub fn new(delimiter: char, prepend: PrependScheme, whitespace_match: WhitespaceMatch) -> Self {
        Self {
            delimiter,
            prepend,
            whitespace_match,
        }
    }

    /// The delimiter this writes, `\u{2581}` for every SentencePiece model we know of.
    pub fn delimiter(&self) -> char {
        self.delimiter
    }

    /// Which pieces get the delimiter in front.
    pub fn prepend(&self) -> PrependScheme {
        self.prepend
    }

    /// Which characters are rewritten as the delimiter.
    pub fn whitespace_match(&self) -> WhitespaceMatch {
        self.whitespace_match
    }

    /// Appends the rewritten `piece` to `out`. `opens_sequence` says whether `piece` starts its
    /// sequence, which is what [`PrependScheme::First`] acts on.
    ///
    /// `scratch` and `words` are working buffers, whatever they hold is overwritten.
    pub(crate) fn normalize_into(
        &self,
        piece: &str,
        opens_sequence: bool,
        scratch: &mut PreTokenizerScratch,
        words: &mut Vec<Span>,
        out: &mut String,
    ) {
        let add_prefix = match self.prepend {
            PrependScheme::Always => true,
            PrependScheme::First => opens_sequence,
            PrependScheme::Never => false,
        };
        match self.whitespace_match {
            WhitespaceMatch::OnlySpace => {
                let prefixed = piece.starts_with([' ', self.delimiter]);
                if add_prefix && !piece.is_empty() && !prefixed {
                    out.push(self.delimiter);
                }
                for (index, part) in split_at_spaces(piece).enumerate() {
                    if index > 0 {
                        out.push(self.delimiter);
                    }
                    out.push_str(part);
                }
            }
            WhitespaceMatch::AnyUnicode => {
                words.clear();
                // bitcannon split
                scratch.split_on_bits(
                    piece.as_bytes(),
                    |text, tags, starts, fake, _, out| {
                        class_runs_into::<{ mask::WS }, 0, 0>(text, tags, starts, fake, out)
                    },
                    words,
                );
                for (index, word) in words.iter().enumerate() {
                    let word = &piece[word.range()];
                    let should_prefix = index > 0 || add_prefix;
                    if should_prefix && !word.starts_with(self.delimiter) {
                        out.push(self.delimiter);
                    }
                    out.push_str(word);
                }
            }
        }
    }
}

impl Metaspace {
    /// [`Self::normalize_into`], cut as a `Split` on the delimiter with `MergedWithNext` would cut
    /// the result: a piece starts at the start of `out` and at every delimiter. When `piece` has
    /// no delimiter of its own, the only delimiters in `out` are the ones written here, so the
    /// cuts are known as they are written and the search for them can be skipped.
    ///
    /// Returns `false`, with nothing written, when `piece` holds a delimiter or is too long for
    /// `u32` offsets; the caller then normalizes and splits the usual way. Otherwise `out` holds
    /// what [`Self::normalize_into`] writes, starting empty, and `spans` its pieces.
    pub(crate) fn normalize_into_split(
        &self,
        piece: &str,
        opens_sequence: bool,
        scratch: &mut PreTokenizerScratch,
        spans: &mut Vec<Span>,
        out: &mut String,
    ) -> bool {
        debug_assert!(out.is_empty(), "spans are offsets into `out`");
        let mut buf = [0; 4];
        let delimiter = self.delimiter.encode_utf8(&mut buf).as_bytes();
        // Every byte of `piece` becomes at most one delimiter, plus the one in front.
        let longest = piece
            .len()
            .saturating_add(1)
            .saturating_mul(delimiter.len());
        if longest > u32::MAX as usize
            || memchr::memmem::find(piece.as_bytes(), delimiter).is_some()
        {
            return false;
        }
        let add_prefix = match self.prepend {
            PrependScheme::Always => true,
            PrependScheme::First => opens_sequence,
            PrependScheme::Never => false,
        };
        spans.clear();
        match self.whitespace_match {
            WhitespaceMatch::OnlySpace => {
                // Each delimiter closes what came before it, if anything, and opens a piece.
                let mut open = 0;
                let mut cut = |out: &mut String| {
                    let at = out.len() as u32;
                    if at > open {
                        spans.push(Span::new(open, at));
                    }
                    open = at;
                    out.push(self.delimiter);
                };
                if add_prefix && !piece.is_empty() && !piece.starts_with(' ') {
                    cut(out);
                }
                for (index, part) in split_at_spaces(piece).enumerate() {
                    if index > 0 {
                        cut(out);
                    }
                    out.push_str(part);
                }
                let end = out.len() as u32;
                if end > open {
                    spans.push(Span::new(open, end));
                }
            }
            WhitespaceMatch::AnyUnicode => {
                // `spans` holds the words first. Each word is one piece, from the delimiter in
                // front of it, if it gets one, to the next word's, so each is overwritten in
                // place with its piece once written.
                scratch.split_on_bits(
                    piece.as_bytes(),
                    |text, tags, starts, fake, _, out| {
                        class_runs_into::<{ mask::WS }, 0, 0>(text, tags, starts, fake, out)
                    },
                    spans,
                );
                for (index, span) in spans.iter_mut().enumerate() {
                    let start = out.len() as u32;
                    if index > 0 || add_prefix {
                        out.push(self.delimiter);
                    }
                    out.push_str(&piece[span.range()]);
                    *span = Span::new(start, out.len() as u32);
                }
            }
        }
        true
    }
}

/// The parts of `piece` between its spaces, as `piece.split(' ')` gives them.
// std's `split` finds the spaces without SIMD, which is slower on text with few of them.
fn split_at_spaces(piece: &str) -> impl Iterator<Item = &str> {
    let ends = memchr::memchr_iter(b' ', piece.as_bytes()).chain(iter::once(piece.len()));
    let mut start = 0;
    ends.map(move |end| {
        let part = &piece[start..end];
        start = end + 1;
        part
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `normalize_into_split` against `normalize_into` followed by the `Split` it stands in for,
    /// on random pieces of every whitespace kind, in both whitespace modes and every prepend
    /// scheme. A piece that holds the delimiter is left to the usual path.
    #[test]
    fn normalize_into_split_cuts_as_the_split_does() {
        use crate::pipeline::PreTokenize;
        use crate::pre_tokenizers::split::{Split, SplitPattern};
        use crate::tokenizer::SplitDelimiterBehavior;
        use rand::{RngExt, SeedableRng};

        let split = Split::new(
            SplitPattern::String("▁".into()),
            SplitDelimiterBehavior::MergedWithNext,
            false,
        )
        .unwrap();
        assert!(split.splits_before_each('▁'));
        let alphabet = [
            " ", " ", "  ", "\t", "\n", "\u{3000}", "\u{a0}", "a", "bc", "é", "東", "’", "x y",
        ];
        let mut rng = rand::rngs::StdRng::seed_from_u64(37);
        let mut scratch = PreTokenizerScratch::default();
        let (mut words, mut spans, mut expected_spans) = (vec![], vec![], vec![]);
        let (mut out, mut expected) = (String::new(), String::new());
        for whitespace_match in [WhitespaceMatch::OnlySpace, WhitespaceMatch::AnyUnicode] {
            for prepend in [
                PrependScheme::Always,
                PrependScheme::First,
                PrependScheme::Never,
            ] {
                let metaspace = Metaspace::new('▁', prepend, whitespace_match);
                for round in 0..3000 {
                    let mut piece = String::new();
                    for _ in 0..rng.random_range(0..8) {
                        piece.push_str(alphabet[rng.random_range(0..alphabet.len())]);
                    }
                    let holds_delimiter = round % 10 == 0;
                    if holds_delimiter {
                        let at: Vec<usize> = piece
                            .char_indices()
                            .map(|(at, _)| at)
                            .chain([piece.len()])
                            .collect();
                        piece.insert(at[rng.random_range(0..at.len())], '▁');
                    }
                    let opens_sequence = rng.random_bool(0.5);

                    out.clear();
                    let fused = metaspace.normalize_into_split(
                        &piece,
                        opens_sequence,
                        &mut scratch,
                        &mut spans,
                        &mut out,
                    );
                    if holds_delimiter {
                        assert!(!fused && out.is_empty(), "{piece:?}");
                        continue;
                    }
                    assert!(fused, "{piece:?}");

                    expected.clear();
                    metaspace.normalize_into(
                        &piece,
                        opens_sequence,
                        &mut scratch,
                        &mut words,
                        &mut expected,
                    );
                    expected_spans.clear();
                    split
                        .pre_tokenize(&expected, &mut scratch, &mut expected_spans)
                        .unwrap();
                    assert_eq!(out, expected, "{piece:?} {whitespace_match:?} {prepend:?}");
                    assert_eq!(
                        spans, expected_spans,
                        "{piece:?} {whitespace_match:?} {prepend:?}"
                    );
                }
            }
        }
    }

    /// `AnyUnicode` finds whitespace with bitcannon's atom classes, which must cut on exactly the
    /// characters released 0.23 cut on: `char::is_whitespace`.
    #[test]
    fn any_unicode_cuts_on_every_unicode_whitespace() {
        let metaspace = Metaspace::new('▁', PrependScheme::Never, WhitespaceMatch::AnyUnicode);
        let mut scratch = PreTokenizerScratch::default();
        let mut words = Vec::new();
        let mut out = String::new();
        for ch in (0..=char::MAX as u32).filter_map(char::from_u32) {
            let piece = format!("a{ch}b");
            out.clear();
            metaspace.normalize_into(&piece, true, &mut scratch, &mut words, &mut out);
            let expected = if ch.is_whitespace() {
                "a▁b"
            } else {
                piece.as_str()
            };
            assert_eq!(out, expected, "{ch:?}");
        }
    }

    /// `(prepend, drop_whitespace, opens_sequence, input, output)`, every expectation read off
    /// released `tokenizers` 0.23.1. `drop_whitespace` is a `WhitespaceSplit` in front of the
    /// `Metaspace`, which the Hub only ships with `prepend: always`.
    #[rustfmt::skip]
    const CASES: &[(PrependScheme, bool, bool, &str, &str)] = &[
        (PrependScheme::Always, false, true,  "aa bb cc",      "▁aa▁bb▁cc"),
        (PrependScheme::Always, false, true,  " aa bb",        "▁aa▁bb"),
        (PrependScheme::Always, false, true,  "aa\tbb  cc",    "▁aa\tbb▁▁cc"),
        (PrependScheme::Always, false, false, "aa bb cc",      "▁aa▁bb▁cc"),
        (PrependScheme::Never,  false, true,  "aa bb cc",      "aa▁bb▁cc"),
        (PrependScheme::Never,  false, true,  " aa bb",        "▁aa▁bb"),
        (PrependScheme::First,  false, true,  "aa bb cc",      "▁aa▁bb▁cc"),
        (PrependScheme::First,  false, false, "aa bb cc",      "aa▁bb▁cc"),
        (PrependScheme::First,  false, true,  " aa bb",        "▁aa▁bb"),

        (PrependScheme::Always, true,  true,  "aa bb cc",      "▁aa▁bb▁cc"),
        (PrependScheme::Always, true,  true,  "aa\tbb  cc",    "▁aa▁bb▁cc"),
        // A word that opens with the delimiter gets no other, and a trailing one stays.
        (PrependScheme::Always, true,  true,  "hello ▁ world", "▁hello▁▁world"),
        (PrependScheme::Always, true,  true,  "hello▁",        "▁hello▁"),
    ];

    #[test]
    fn the_delimiter_lands_where_the_released_crate_puts_it() {
        for (prepend, drop_whitespace, opens_sequence, input, expected) in CASES {
            let whitespace_match = if *drop_whitespace {
                WhitespaceMatch::AnyUnicode
            } else {
                WhitespaceMatch::OnlySpace
            };
            let normalizer = Metaspace::new('▁', *prepend, whitespace_match);
            let mut out = String::new();
            normalizer.normalize_into(
                input,
                *opens_sequence,
                &mut PreTokenizerScratch::default(),
                &mut Vec::new(),
                &mut out,
            );
            assert_eq!(
                out, *expected,
                "{prepend:?} drop_whitespace={drop_whitespace} opens_sequence={opens_sequence} {input:?}"
            );
        }
    }
}
