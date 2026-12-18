use std::borrow::Cow;

use crate::{pipeline, tokenizer::Result};

use super::utils::lowercases_to_self;
use crate::utils::unicode::{MARKS_ONLY_IN_UNICODE_9, is_combining_mark};

use icu_normalizer::DecomposingNormalizerBorrowed;
use unicode_categories::UnicodeCategories;
use wide::u8x16;

/// Checks whether a character is whitespace
fn is_whitespace(c: char) -> bool {
    // These are technically control characters but we count them as whitespace
    match c {
        '\t' | '\n' | '\r' => true,
        _ => c.is_whitespace(),
    }
}

/// Checks whether a character is a control character
fn is_control(c: char) -> bool {
    // These are technically control characters but we count them as whitespace
    match c {
        '\t' | '\n' | '\r' => false,
        // The definition of `is_control` here is quite large and contains also
        // Cc, Cf, Cn or Co
        // cf. https://unicode.org/reports/tr44/ (Table 12)
        _ => c.is_other(),
    }
}

/// Whether BERT text cleaning removes `c` entirely
fn clean_text_removes(c: char) -> bool {
    c == '\0' || c == '\u{fffd}' || (may_be_other(c) && is_control(c))
}

/// A cheap superset of `is_other` (`Cc`, `Cf` or `Co`), which binary-searches two tables. The
/// non-ASCII `Cc` are `U+0080..=U+009F`, the `Co` are three ranges, and every `Cf` below `U+110BD`
/// lies in the ranges here. `may_be_other_covers_is_other` checks every code point.
fn may_be_other(c: char) -> bool {
    matches!(c,
        '\0'..='\u{1F}' | '\u{7F}'..='\u{AD}' | '\u{600}'..='\u{70F}' | '\u{180E}'
        | '\u{200B}'..='\u{206F}' | '\u{E000}'..='\u{F8FF}' | '\u{FEFF}'..='\u{FFFB}'
        | '\u{110BD}'..)
}

/// `Mn`, as `unicode_categories` has it: a binary search over 1567 chars, behind ICU's
/// trie lookup for combining marks (plus the two marks Unicode later reclassified), which is a
/// superset of it. `is_combining_mark_covers_mark_nonspacing` checks every code point.
fn is_mark_nonspacing(c: char) -> bool {
    (is_combining_mark(c) || MARKS_ONLY_IN_UNICODE_9.contains(&c)) && c.is_mark_nonspacing()
}

/// Whether lowercasing changes `c`. Only uppercase chars and the titlecase digraphs (`ǅ`, `ᾈ`, ...)
/// have a lowercase mapping, and `is_uppercase` is a quick bitset test where `to_lowercase` is a
/// binary search. `lowercase_changes_matches_to_lowercase` checks every code point.
fn lowercase_changes(c: char) -> bool {
    (c.is_uppercase() || matches!(c, '\u{1C5}'..='\u{1F2}' | '\u{1F88}'..='\u{1FFC}'))
        && !lowercases_to_self(c)
}

/// The whitespace folding BERT text cleaning applies to kept characters
fn clean_text_map(c: char) -> char {
    if is_whitespace(c) { ' ' } else { c }
}

/// The index of the first byte of `bytes` whose lane `pred` sets, or `bytes.len()`: 16 bytes per
/// step, each a few vector compares and one `pmovmskb`, and `trailing_zeros` for the index.
fn find_byte(bytes: &[u8], pred: impl Fn(u8x16) -> u8x16) -> usize {
    let mask = |block: [u8; 16]| pred(u8x16::new(block)).to_bitmask();
    let (blocks, tail) = bytes.as_chunks::<16>();
    for (k, &block) in blocks.iter().enumerate() {
        let m = mask(block);
        if m != 0 {
            return k * 16 + m.trailing_zeros() as usize;
        }
    }
    let tail_mask = match bytes.last_chunk::<16>() {
        // The last 16 bytes, overlapping the blocks already checked: keep the tail's lanes.
        Some(&last) => mask(last) >> (16 - tail.len()),
        None => {
            let mut last = [0; 16];
            last[..tail.len()].copy_from_slice(tail);
            mask(last) & ((1 << tail.len()) - 1)
        }
    };
    match tail_mask {
        0 => bytes.len(),
        m => blocks.len() * 16 + m.trailing_zeros() as usize,
    }
}

/// The lanes of `v` in `lo..lo + len`, unsigned and wrapping: one subtract, one compare.
fn in_range(v: u8x16, lo: u8, len: u8) -> u8x16 {
    (v - u8x16::splat(lo)).simd_lt(u8x16::splat(len))
}

/// All lanes set if `flag`, none otherwise
fn lanes(flag: bool) -> u8x16 {
    u8x16::splat(if flag { 0xFF } else { 0 })
}

/// Checks whether a character is chinese
/// This defines a "chinese character" as anything in the CJK Unicode block:
///   https://en.wikipedia.org/wiki/CJK_Unified_Ideographs_(Unicode_block)
///
/// Note that the CJK Unicode block is NOT all Japanese and Korean characters,
/// despite its name. The modern Korean Hangul alphabet is a different block,
/// as is Japanese Hiragana and Katakana. Those alphabets are used to write
/// space-separated words, so they are not treated specially and handled
/// like for all of the other languages.
fn is_chinese_char(c: char) -> bool {
    matches!(
        c as usize,
        0x4E00..=0x9FFF |
        0x3400..=0x4DBF |
        0x20000..=0x2A6DF |
        0x2A700..=0x2B73F |
        0x2B740..=0x2B81F |
        0x2B920..=0x2CEAF |
        0xF900..=0xFAFF |
        0x2F800..=0x2FA1F
    )
}

/// All four fields are required -- including `strip_accents`, which is an `Option<bool>` but has no
/// `#[serde(default)]`, so a config has to spell it, if only as `null`. That is not an oversight to
/// tidy: `null` and *absent* would mean the same thing to the type (`None`, meaning "follow
/// `lowercase`"), but they do not mean the same thing to serde, and `tk-serialize`'s slim reader
/// rejects the absent case with a message of its own.
///
/// `#[serde(tag = "type")]` on a struct of this name writes `"type":"BertNormalizer"`, which is what
/// every real config on disk says -- while `NormalizerWrapper`'s `EnumType` spells the variant
/// `Bert`. Both spellings load, and only because a bare `tag` attribute *ignores* the tag's value on
/// the way in. `bert_loads_under_both_tag_spellings` is the test that stops a tidy-up from giving
/// this a required tag and quietly breaking one of them.
#[derive(Copy, Clone, Debug)]
#[non_exhaustive]
pub struct BertNormalizer {
    /// Whether to do the bert basic cleaning:
    ///   1. Remove any control characters
    ///   2. Replace all sorts of whitespace by the classic one ` `
    pub clean_text: bool,
    /// Whether to put spaces around chinese characters so they get split
    pub handle_chinese_chars: bool,
    /// Whether to strip accents
    pub strip_accents: Option<bool>,
    /// Whether to lowercase the input
    pub lowercase: bool,
}

impl Default for BertNormalizer {
    fn default() -> Self {
        Self {
            clean_text: true,
            handle_chinese_chars: true,
            strip_accents: None,
            lowercase: true,
        }
    }
}

impl BertNormalizer {
    pub fn new(
        clean_text: bool,
        handle_chinese_chars: bool,
        strip_accents: Option<bool>,
        lowercase: bool,
    ) -> Self {
        Self {
            clean_text,
            handle_chinese_chars,
            strip_accents,
            lowercase,
        }
    }

    /// What BERT does to an ASCII byte it keeps: lowercasing sets bit 5 of `A-Z`, and clean-text
    /// maps the kept controls (`\t\n\r`) to a space. Bytes from `0x80` up come back unchanged.
    /// Branch-free, so a loop over it compiles to vector compares and blends.
    fn map_ascii(&self, b: u8) -> u8 {
        let b = b | (u8::from(self.lowercase & b.is_ascii_uppercase()) << 5);
        if self.clean_text & (b < 0x20) {
            b' '
        } else {
            b
        }
    }

    /// The length of the span at the start of `bytes` that [`Self::map_ascii`] normalizes: it
    /// ends at the first non-ASCII byte and, with clean-text on, at the first byte clean-text
    /// removes (a control other than `\t\n\r`, or `DEL`).
    fn ascii_span_len(&self, bytes: &[u8]) -> usize {
        if self.clean_text {
            // Printable ASCII, `\t\n` and `\r`.
            find_byte(bytes, |v| {
                !(in_range(v, 0x20, 0x7F - 0x20)
                    | in_range(v, b'\t', 2)
                    | v.simd_eq(u8x16::splat(b'\r')))
            })
        } else {
            find_byte(bytes, |v| !in_range(v, 0, 0x80))
        }
    }

    /// Where the non-ASCII run starting at `start` ends: at the next ASCII byte that is kept, so
    /// the run takes in any control byte clean-text removes. Every kept ASCII char is an NFD
    /// starter that decomposes to itself, so NFD of the whole input is NFD of each run in turn; a
    /// removed byte between two combining marks would split them before NFD could reorder them.
    fn non_ascii_run_end(&self, bytes: &[u8], start: usize) -> usize {
        let mut end = start;
        loop {
            end += find_byte(&bytes[end..], |v| in_range(v, 0, 0x80));
            if end == bytes.len()
                || !(self.clean_text && clean_text_removes(char::from(bytes[end])))
            {
                return end;
            }
            end += 1;
        }
    }

    /// Whether `run` (non-ASCII, cut as in [`Self::non_ascii_run_end`]) comes out unchanged
    fn run_is_noop(&self, run: &str, strip_accents: bool) -> bool {
        if strip_accents && !DecomposingNormalizerBorrowed::new_nfd().is_normalized(run) {
            return false;
        }
        let changes = |c: char| {
            (self.clean_text && (clean_text_removes(c) || clean_text_map(c) != c))
                || (self.handle_chinese_chars && is_chinese_char(c))
                || (strip_accents && is_mark_nonspacing(c))
                || (self.lowercase && lowercase_changes(c))
        };
        !run.chars().any(changes)
    }

    /// Appends the normalized `run` to `out`: the general, char-by-char pipeline
    fn push_run(&self, run: &str, strip_accents: bool, out: &mut String) {
        let cleaned = run
            .chars()
            .filter(|&c| !(self.clean_text && clean_text_removes(c)))
            .flat_map(|c| {
                let c = if self.clean_text {
                    clean_text_map(c)
                } else {
                    c
                };
                if self.handle_chinese_chars && is_chinese_char(c) {
                    [Some(' '), Some(c), Some(' ')]
                } else {
                    [Some(c), None, None]
                }
            })
            .flatten();

        let emit = |c: char| {
            if strip_accents && is_mark_nonspacing(c) {
                return;
            }
            if self.lowercase && lowercase_changes(c) {
                out.extend(c.to_lowercase());
            } else {
                out.push(c);
            }
        };
        if strip_accents {
            DecomposingNormalizerBorrowed::new_nfd()
                .normalize_iter(cleaned)
                .for_each(emit);
        } else {
            cleaned.for_each(emit);
        }
    }
}

impl pipeline::Normalize for BertNormalizer {
    /// One pass over `input`, in spans. ASCII has a fixed answer for every stage -- no NFD, no
    /// marks, no CJK, lowercasing is `A-Z` only, and clean-text maps `\t\n\r` to a space and
    /// removes the other controls -- so ASCII spans are copied and mapped in bulk, and only
    /// non-ASCII runs go through ICU and the Unicode tables. Spans that come out unchanged are not
    /// copied until something changes, and an input that never changes is returned borrowed.
    fn normalize<'a>(&self, input: &'a str) -> Result<Cow<'a, str>> {
        let strip_accents = self.strip_accents.unwrap_or(self.lowercase);
        let bytes = input.as_bytes();

        // `input[..done]` is accounted for: in `out`, or, while `out` is empty, unchanged.
        let mut out = String::new();
        let mut done = 0;
        // Copies the unchanged `input[done..to]` into `out`, allocating it on first use.
        let flush = |out: &mut String, done: usize, to: usize| {
            if out.capacity() == 0 {
                out.reserve(input.len());
            }
            out.push_str(&input[done..to]);
        };

        let mut i = 0;
        while i < bytes.len() {
            let span = self.ascii_span_len(&bytes[i..]);
            if span > 0 {
                let end = i + span;
                let span = &bytes[i..end];
                // In a span, the only bytes `map_ascii` changes are `A-Z` and `\t\n\r`.
                let (upper, controls) = (lanes(self.lowercase), lanes(self.clean_text));
                let first_change = i + find_byte(span, |v| {
                    (in_range(v, b'A', 26) & upper) | (in_range(v, 0, 0x20) & controls)
                });
                if first_change < end {
                    flush(&mut out, done, end);
                    let start = out.len() - (end - first_change);
                    // SAFETY: `map_ascii` only rewrites ASCII bytes, and only to ASCII bytes, so
                    // `out` stays UTF-8.
                    for b in unsafe { &mut out.as_mut_vec()[start..] } {
                        *b = self.map_ascii(*b);
                    }
                    done = end;
                }
                i = end;
            } else if bytes[i].is_ascii() {
                // A byte clean-text removes.
                flush(&mut out, done, i);
                i += 1;
                done = i;
            } else {
                let end = self.non_ascii_run_end(bytes, i);
                let run = &input[i..end];
                // Once `out` is allocated, writing an unchanged run costs less than checking it.
                if out.capacity() > 0 || !self.run_is_noop(run, strip_accents) {
                    flush(&mut out, done, i);
                    self.push_run(run, strip_accents, &mut out);
                    done = end;
                }
                i = end;
            }
        }

        if done == 0 {
            return Ok(Cow::Borrowed(input));
        }
        out.push_str(&input[done..]);
        Ok(Cow::Owned(out))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const INPUTS: &[&str] = &[
        "Héllo World",
        "中文字",
        "a中b文c",
        "  spaced  ",
        "abc",
        "",
        "\tTab\n\r",
        "MiXeD Café",
        "e\u{0301}",        // already-NFD combining acute
        "\u{fb01}ligature", // NFKC ligature (unchanged by NFD)
        "null\0here",
        "repl\u{fffd}char",
        "ctrl\u{0007}char",
        "ǅ",        // titlecase, lowercases to multi-mapping
        "İstanbul", // dotted capital I: lowercases to 2 chars
        "straße",
    ];

    /// The 24-config x 16-input sweep this used to run against the legacy `NormalizedString`
    /// normalizer, pinned as one FNV-1a digest over every `(config, output)` pair instead of 384
    /// literals. The value was captured from the legacy oracle's own output on the commit that
    /// removed it, so it still encodes exactly what the two implementations agreed on.
    ///
    /// If this fires, print the pairs in the loop below and diff them to find the cell that moved.
    /// Clean-text removes `\x07` before NFD runs, so NFD sees two adjacent spacing marks
    /// (`Mc`, which strip-accents keeps) and puts them in canonical order: ccc 216 before 226.
    /// A run split at the removed byte would keep them in input order.
    #[test]
    fn removed_control_does_not_split_nfd_reordering() {
        let n = BertNormalizer::default();
        let out = pipeline::Normalize::normalize(&n, "x\u{1D16D}\x07\u{1D165}y").unwrap();
        assert_eq!(out, "x\u{1D165}\u{1D16D}y");
    }

    #[test]
    fn unchanged_input_is_borrowed() {
        let n = BertNormalizer::default();
        for input in [
            "",
            "already normalized text, 123!",
            "caf\u{e9}",
            "\u{3b1}\u{3b2}\u{3b3} \u{dd9}",
        ] {
            let out = pipeline::Normalize::normalize(&n, input).unwrap();
            assert!(
                matches!(out, Cow::Borrowed(_)) == (out == input),
                "{input:?} -> {out:?}"
            );
        }
        let out = pipeline::Normalize::normalize(&n, "already normalized text, 123!").unwrap();
        assert!(matches!(out, Cow::Borrowed(_)));
    }

    #[test]
    fn may_be_other_covers_is_other() {
        for c in (0..=char::MAX as u32).filter_map(char::from_u32) {
            assert!(may_be_other(c) || !c.is_other(), "U+{:04X}", c as u32);
        }
    }

    #[test]
    fn is_combining_mark_covers_mark_nonspacing() {
        for c in (0..=char::MAX as u32).filter_map(char::from_u32) {
            assert_eq!(
                is_mark_nonspacing(c),
                c.is_mark_nonspacing(),
                "U+{:04X}",
                c as u32
            );
        }
    }

    #[test]
    fn lowercase_changes_matches_to_lowercase() {
        for c in (0..=char::MAX as u32).filter_map(char::from_u32) {
            assert_eq!(
                lowercase_changes(c),
                !lowercases_to_self(c),
                "U+{:04X}",
                c as u32
            );
        }
    }

    #[test]
    fn pipeline_bert_sweep_digest() {
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        let mut feed = |bytes: &[u8]| {
            for b in bytes {
                hash ^= u64::from(*b);
                hash = hash.wrapping_mul(0x100_0000_01b3);
            }
        };
        for &clean_text in &[true, false] {
            for &handle_chinese_chars in &[true, false] {
                for &strip_accents in &[None, Some(true), Some(false)] {
                    for &lowercase in &[true, false] {
                        let n = BertNormalizer::new(
                            clean_text,
                            handle_chinese_chars,
                            strip_accents,
                            lowercase,
                        );
                        for input in INPUTS {
                            let out = pipeline::Normalize::normalize(&n, input).unwrap();
                            feed(format!("{n:?}").as_bytes());
                            feed(&[0x01]);
                            feed(out.as_bytes());
                            feed(&[0x02]);
                        }
                    }
                }
            }
        }
        assert_eq!(
            hash, 0x9cde_0fd5_9e74_731d,
            "sweep digest moved: {hash:#018x}"
        );
    }
}
