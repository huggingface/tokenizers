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
                // ASCII pieces never need bitcannon's atom classes: the
                // whitespace runs are the same six bytes `char::is_whitespace`
                // reports on ASCII, so a byte scan finds the words directly
                // and skips the classify/bitstream setup in `split_on_bits`.
                if piece.is_ascii() {
                    let bytes = piece.as_bytes();
                    let mut index = 0;
                    let mut at = 0;
                    while at < bytes.len() {
                        while at < bytes.len() && is_ascii_whitespace(bytes[at]) {
                            at += 1;
                        }
                        let start = at;
                        while at < bytes.len() && !is_ascii_whitespace(bytes[at]) {
                            at += 1;
                        }
                        if start == at {
                            break;
                        }
                        let word = &piece[start..at];
                        let should_prefix = index > 0 || add_prefix;
                        if should_prefix && !word.starts_with(self.delimiter) {
                            out.push(self.delimiter);
                        }
                        out.push_str(word);
                        index += 1;
                    }
                } else {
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
}

/// Whitespace in ASCII, which is what `char::is_whitespace` reports for those bytes.
#[inline]
fn is_ascii_whitespace(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t' | b'\n' | b'\x0b' | b'\x0c' | b'\r')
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
        (PrependScheme::Always, true,  true,  "  aa bb  ",     "▁aa▁bb"),
        (PrependScheme::Always, true,  true,  "   ",           ""),
        (PrependScheme::Always, true,  true,  "",              ""),
        (PrependScheme::Never,  true,  true,  " aa",           "aa"),
        (PrependScheme::First,  true,  false, "aa bb",         "aa▁bb"),
        (PrependScheme::First,  true,  true,  "aa bb",         "▁aa▁bb"),
    ];

    /// The ASCII fast path must agree with the released semantics on every
    /// short ASCII input: `split_whitespace` words, prefixed as the bitcannon
    /// path prefixes them. `_` in the alphabet exercises the "word already
    /// starts with the delimiter" check when the delimiter itself is ASCII.
    #[test]
    fn ascii_fast_path_matches_split_whitespace_semantics() {
        let alphabet = ['a', ' ', '\t', '_'];
        let mut inputs = vec![String::new()];
        for len in 1..=6 {
            for code in 0..alphabet.len().pow(len) {
                let mut input = String::with_capacity(len as usize);
                let mut code = code;
                for _ in 0..len {
                    input.push(alphabet[code % alphabet.len()]);
                    code /= alphabet.len();
                }
                inputs.push(input);
            }
        }

        for delimiter in ['▁', '_'] {
            for prepend in [
                PrependScheme::Always,
                PrependScheme::Never,
                PrependScheme::First,
            ] {
                let metaspace = Metaspace::new(delimiter, prepend, WhitespaceMatch::AnyUnicode);
                let add_prefix = match prepend {
                    PrependScheme::Always => true,
                    PrependScheme::Never => false,
                    PrependScheme::First => false, // replaced per-call below
                };
                for opens_sequence in [true, false] {
                    let first_prefix = match prepend {
                        PrependScheme::First => opens_sequence,
                        _ => add_prefix,
                    };
                    for input in &inputs {
                        let mut out = String::new();
                        metaspace.normalize_into(
                            input,
                            opens_sequence,
                            &mut PreTokenizerScratch::default(),
                            &mut Vec::new(),
                            &mut out,
                        );

                        let mut expected = String::new();
                        for (index, word) in input.split_whitespace().enumerate() {
                            let should_prefix = index > 0 || first_prefix;
                            if should_prefix && !word.starts_with(delimiter) {
                                expected.push(delimiter);
                            }
                            expected.push_str(word);
                        }
                        assert_eq!(
                            out, expected,
                            "delimiter={delimiter:?} prepend={prepend:?} opens={opens_sequence} input={input:?}"
                        );
                    }
                }
            }
        }
    }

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
