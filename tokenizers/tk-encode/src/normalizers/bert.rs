use std::borrow::Cow;

use crate::{pipeline, tokenizer::Result};

use super::utils::lowercases_to_self;
use crate::utils::unicode::{MARKS_ONLY_IN_UNICODE_9, is_combining_mark};

use icu_normalizer::DecomposingNormalizerBorrowed;
use unicode_categories::UnicodeCategories;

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
        '\0'..='\u{1F}' | '\u{7F}'..='\u{AD}' | '\u{600}'..='\u{605}' | '\u{61C}' | '\u{6DD}' | '\u{70F}' | '\u{180E}'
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

/// The index of the first byte matching `pred`, or `bytes.len()`. Each 16-byte chunk is tested
/// whole, with no early exit, so that a branch-free `pred` compiles to vector compares.
fn first_byte_matching(bytes: &[u8], pred: impl Fn(u8) -> bool) -> usize {
    let (chunks, _) = bytes.as_chunks::<16>();
    let mut start = 0;
    for chunk in chunks {
        let chunk_matches = chunk.iter().fold(false, |found, &b| found | pred(b));
        if chunk_matches {
            break;
        }
        start += 16;
    }
    for (i, &b) in bytes[start..].iter().enumerate() {
        if pred(b) {
            return start + i;
        }
    }
    bytes.len()
}

/// The whitespace folding BERT text cleaning applies to kept characters
fn clean_text_map(c: char) -> char {
    if is_whitespace(c) { ' ' } else { c }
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

    fn strips_accents(&self) -> bool {
        self.strip_accents.unwrap_or(self.lowercase)
    }

    /// Whether normalizing changes `c` when it stands alone
    fn changes(&self, c: char) -> bool {
        if c.is_ascii() {
            return !self.is_unchanged_ascii(c as u8);
        }
        (self.clean_text && (clean_text_removes(c) || clean_text_map(c) != c))
            || (self.handle_chinese_chars && is_chinese_char(c))
            || (self.strips_accents() && is_mark_nonspacing(c))
            || (self.lowercase && lowercase_changes(c))
    }

    /// The length of the longest prefix of `s` that normalizing leaves as it is
    fn unchanged_prefix_len(&self, s: &str) -> usize {
        let ascii_len = first_byte_matching(s.as_bytes(), |b| !self.is_unchanged_ascii(b));
        let mut len = s.len();
        for (i, c) in s[ascii_len..].char_indices() {
            if self.changes(c) {
                len = ascii_len + i;
                break;
            }
        }
        if !self.strips_accents() || len == ascii_len {
            return len;
        }
        // Chars that are unchanged one by one can still be out of NFD order. ASCII chars are NFD
        // starters, so the check can begin after the leading ASCII.
        let nfd = DecomposingNormalizerBorrowed::new_nfd();
        ascii_len + nfd.split_normalized(&s[ascii_len..len]).0.len()
    }

    // The three byte tests below use `&` and `|`, not `&&` and `||`: without branches, the loops
    // over them compile to vector instructions.

    fn is_unchanged_ascii(&self, b: u8) -> bool {
        let lowercased = self.lowercase & b.is_ascii_uppercase();
        let cleaned = self.clean_text & b.is_ascii_control();
        b.is_ascii() & !lowercased & !cleaned
    }

    /// ASCII that [`Self::normalize_ascii_byte`] handles: all of it but the controls clean-text
    /// removes. These bytes are NFD starters, so the char-by-char runs between them can be
    /// normalized one at a time.
    fn is_bulk_ascii(&self, b: u8) -> bool {
        let kept_control = (b == b'\t') | (b == b'\n') | (b == b'\r');
        let removed_control = self.clean_text & b.is_ascii_control() & !kept_control;
        b.is_ascii() & !removed_control
    }

    fn normalize_ascii_byte(&self, b: u8) -> u8 {
        let lowercase_bit = u8::from(self.lowercase & b.is_ascii_uppercase()) << 5;
        let b = b | lowercase_bit;
        let whitespace = self.clean_text & (b < b' ');
        if whitespace { b' ' } else { b }
    }

    fn push_bulk_ascii(&self, ascii: &str, out: &mut String) {
        let start = out.len();
        out.push_str(ascii);
        // SAFETY: ASCII bytes are mapped to ASCII bytes, so `out` stays valid UTF-8.
        let pushed = unsafe { &mut out.as_mut_vec()[start..] };
        for b in pushed {
            *b = self.normalize_ascii_byte(*b);
        }
    }

    fn push_char_by_char(&self, run: &str, out: &mut String) {
        let cleaned = run.chars().filter_map(|c| self.clean(c));
        let padded = cleaned.flat_map(|c| self.pad_chinese(c)).flatten();
        let strip_accents = self.strips_accents();
        let push = |c: char| {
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
            let nfd = DecomposingNormalizerBorrowed::new_nfd();
            nfd.normalize_iter(padded).for_each(push);
        } else {
            padded.for_each(push);
        }
    }

    fn clean(&self, c: char) -> Option<char> {
        if !self.clean_text {
            Some(c)
        } else if clean_text_removes(c) {
            None
        } else {
            Some(clean_text_map(c))
        }
    }

    fn pad_chinese(&self, c: char) -> [Option<char>; 3] {
        if self.handle_chinese_chars && is_chinese_char(c) {
            [Some(' '), Some(c), Some(' ')]
        } else {
            [Some(c), None, None]
        }
    }
}

impl pipeline::Normalize for BertNormalizer {
    fn normalize<'a>(&self, input: &'a str) -> Result<Cow<'a, str>> {
        let unchanged_len = self.unchanged_prefix_len(input);
        if unchanged_len == input.len() {
            return Ok(Cow::Borrowed(input));
        }

        let bytes = input.as_bytes();
        let mut out = String::with_capacity(input.len());
        // Char-by-char runs must start at a bulk ASCII byte, so the copied prefix stops at one.
        let mut start = bytes[..unchanged_len]
            .iter()
            .rposition(|&b| self.is_bulk_ascii(b))
            .unwrap_or(0);
        out.push_str(&input[..start]);

        while start < input.len() {
            let rest = &bytes[start..];
            let ascii_len = first_byte_matching(rest, |b| !self.is_bulk_ascii(b));
            if ascii_len > 0 {
                self.push_bulk_ascii(&input[start..start + ascii_len], &mut out);
                start += ascii_len;
            } else {
                let run_len = first_byte_matching(rest, |b| self.is_bulk_ascii(b));
                self.push_char_by_char(&input[start..start + run_len], &mut out);
                start += run_len;
            }
        }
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
        // Greek and hiragana with no case, marks or decompositions to change
        for input in [
            "",
            "lowercase ascii, 123!",
            "\u{3b1}\u{3b2} \u{3072}\u{3089}",
        ] {
            let out = pipeline::Normalize::normalize(&n, input).unwrap();
            assert!(matches!(out, Cow::Borrowed(_)), "{input:?}");
        }
    }

    fn all_normalizers() -> Vec<BertNormalizer> {
        let mut normalizers = vec![];
        for bits in 0..16u8 {
            for strip in [None, Some(false), Some(true)] {
                normalizers.push(BertNormalizer::new(
                    bits & 1 != 0,
                    bits & 2 != 0,
                    strip,
                    bits & 4 != 0,
                ));
            }
        }
        normalizers
    }

    /// The ASCII shortcuts against the general char-by-char path, on every byte
    #[test]
    fn ascii_shortcuts_match_char_by_char() {
        for n in all_normalizers() {
            for b in 0..0x80u8 {
                let c = char::from(b).to_string();
                let mut expected = String::new();
                n.push_char_by_char(&c, &mut expected);
                assert_eq!(n.is_unchanged_ascii(b), expected == c, "{b:#x} {n:?}");
                if n.is_bulk_ascii(b) {
                    let mapped = char::from(n.normalize_ascii_byte(b)).to_string();
                    assert_eq!(mapped, expected, "{b:#x} {n:?}");
                }
            }
            assert!(!n.is_unchanged_ascii(0x80) && !n.is_bulk_ascii(0x80));
        }
    }

    /// `unchanged_prefix_len` against a plain char-by-char scan, on random strings with long
    /// ASCII stretches, controls, marks, decomposable chars and CJK
    #[test]
    fn unchanged_prefix_len_matches_char_scan() {
        fn char_scan(n: &BertNormalizer, s: &str) -> usize {
            let len = s
                .char_indices()
                .find(|&(_, c)| n.changes(c))
                .map_or(s.len(), |(i, _)| i);
            let s = &s[..len];
            if !n.strips_accents() || s.is_ascii() {
                return len;
            }
            DecomposingNormalizerBorrowed::new_nfd()
                .split_normalized(s)
                .0
                .len()
        }
        let pool: Vec<char> = "abcxyz019 .,!ABZ\t\n\r\x07\x7f\u{0}\u{e9}\u{301}\u{308}\u{327}\u{3b1}\u{3b2}\u{1D165}\u{1D16D}\u{4e2d}\u{fffd}\u{200b}\u{c5}\u{212b}\u{3072}"
            .chars()
            .collect();
        let mut x: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let normalizers = all_normalizers();
        for _ in 0..20_000 {
            let mut s = String::new();
            for _ in 0..=next() % 4 {
                for _ in 0..next() % 40 {
                    s.push(char::from(b'a' + (next() % 26) as u8));
                }
                for _ in 0..next() % 4 {
                    s.push(pool[(next() % pool.len() as u64) as usize]);
                }
            }
            for n in &normalizers {
                assert_eq!(n.unchanged_prefix_len(&s), char_scan(n, &s), "{s:?} {n:?}");
            }
        }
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
