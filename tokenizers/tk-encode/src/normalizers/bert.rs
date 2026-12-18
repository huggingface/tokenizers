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

/// The index of the first byte of `bytes` that satisfies `pred`, or `bytes.len()`. Whole 16-byte
/// chunks are tested first, each folded with no early exit, which compiles to vector compares
/// and a movemask when `pred` is branch-free.
fn find(bytes: &[u8], pred: impl Fn(u8) -> bool) -> usize {
    let hit = |chunk: &[u8; 16]| chunk.iter().fold(false, |acc, &b| acc | pred(b));
    let skip = bytes
        .as_chunks::<16>()
        .0
        .iter()
        .take_while(|c| !hit(c))
        .count()
        * 16;
    let rest = &bytes[skip..];
    skip + rest.iter().position(|&b| pred(b)).unwrap_or(rest.len())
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

    /// Whether normalizing changes `c`
    fn changes(&self, c: char, strip_accents: bool) -> bool {
        if c.is_ascii() {
            // Clean-text maps `\t\n\r` to a space and removes the other controls.
            return (self.lowercase && c.is_ascii_uppercase())
                || (self.clean_text && c.is_ascii_control());
        }
        (self.clean_text && (clean_text_removes(c) || clean_text_map(c) != c))
            || (self.handle_chinese_chars && is_chinese_char(c))
            || (strip_accents && is_mark_nonspacing(c))
            || (self.lowercase && lowercase_changes(c))
    }

    /// The length of the longest prefix of `s` that normalizing leaves as it is
    fn unchanged_len(&self, s: &str, strip_accents: bool) -> usize {
        // Leading ASCII that no stage changes is skipped 16 bytes at a time. It ends at a char
        // boundary, since every byte before it is ASCII.
        let ascii = find(s.as_bytes(), |b| !self.ascii_unchanged(b));
        let len = ascii
            + s[ascii..]
                .char_indices()
                .find(|&(_, c)| self.changes(c, strip_accents))
                .map_or(s.len() - ascii, |(i, _)| i);
        if !strip_accents || len == ascii {
            return len;
        }
        // ASCII is in NFD and every ASCII char is a starter (ccc 0), so NFD never looks across
        // the boundary at `ascii`: only the rest of the prefix needs checking.
        ascii
            + DecomposingNormalizerBorrowed::new_nfd()
                .split_normalized(&s[ascii..len])
                .0
                .len()
    }

    /// Whether `b` is ASCII that normalizing leaves as it is: what [`Self::changes`] says for
    /// ASCII, negated. Branch-free, so [`find`] vectorizes over it.
    fn ascii_unchanged(&self, b: u8) -> bool {
        let upper = b.wrapping_sub(b'A') < 26;
        let control = (b < 0x20) | (b == 0x7F);
        (b < 0x80) & !(self.lowercase & upper) & !(self.clean_text & control)
    }

    /// Whether [`Self::map_ascii`] normalizes `b`: ASCII, minus the controls clean-text removes
    /// (all but `\t\n\r`). Branch-free (`&`, `|`), so a fold over it vectorizes.
    fn is_plain(&self, b: u8) -> bool {
        let kept_control = (b == b'\t') | (b == b'\n') | (b == b'\r');
        (b < 0x80) & (!self.clean_text | (b >= b' ') & (b != 0x7F) | kept_control)
    }

    /// What BERT does to a plain byte: lowercasing sets bit `0x20` of `A-Z`, and clean-text maps
    /// `\t\n\r` to a space. Branch-free, so a loop over a slice of them vectorizes.
    fn map_ascii(&self, b: u8) -> u8 {
        let b = b | (u8::from(self.lowercase & b.is_ascii_uppercase()) << 5);
        if self.clean_text & (b < 0x20) {
            b' '
        } else {
            b
        }
    }

    /// Appends the normalized `run` to `out`, char by char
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
    fn normalize<'a>(&self, input: &'a str) -> Result<Cow<'a, str>> {
        let strip_accents = self.strip_accents.unwrap_or(self.lowercase);
        let unchanged = self.unchanged_len(input, strip_accents);
        if unchanged == input.len() {
            return Ok(Cow::Borrowed(input));
        }

        // ASCII has a fixed answer for every stage -- no NFD, no marks, no CJK, lowercasing is
        // `A-Z` only, clean-text maps `\t\n\r` to a space -- so stretches of plain bytes are
        // copied and mapped in bulk. The rest goes char by char through `push_run`, in runs that
        // end at a plain byte: an NFD starter that decomposes to itself, so NFD of each run in
        // turn is NFD of the whole input. A control clean-text removes stays inside its run, where
        // it cannot keep apart two marks NFD would reorder.
        let bytes = input.as_bytes();
        let mut out = String::with_capacity(input.len());
        // The unchanged prefix is copied as is, up to a plain byte, where a run can start.
        let mut i = bytes[..unchanged]
            .iter()
            .rposition(|&b| self.is_plain(b))
            .unwrap_or(0);
        out.push_str(&input[..i]);
        while i < bytes.len() {
            let n = find(&bytes[i..], |b| !self.is_plain(b));
            if n > 0 {
                let start = out.len();
                out.push_str(&input[i..i + n]);
                // SAFETY: `map_ascii` maps the ASCII bytes just pushed to ASCII bytes.
                for b in unsafe { &mut out.as_mut_vec()[start..] } {
                    *b = self.map_ascii(*b);
                }
                i += n;
            } else {
                let end = i + find(&bytes[i..], |b| self.is_plain(b));
                self.push_run(&input[i..end], strip_accents, &mut out);
                i = end;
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

    fn all_normalizers() -> Vec<(BertNormalizer, bool)> {
        let mut v = vec![];
        for bits in 0..16u8 {
            for strip in [None, Some(false), Some(true)] {
                let n = BertNormalizer::new(bits & 1 != 0, bits & 2 != 0, strip, bits & 4 != 0);
                let strip_accents = n.strip_accents.unwrap_or(n.lowercase);
                v.push((n, strip_accents));
            }
        }
        v
    }

    #[test]
    fn ascii_unchanged_matches_changes() {
        for (n, strip) in all_normalizers() {
            for b in 0..=0xFFu8 {
                let expect = b < 0x80 && !n.changes(char::from(b), strip);
                assert_eq!(n.ascii_unchanged(b), expect, "{b:#x}");
            }
        }
    }

    /// `unchanged_len` against the plain char-by-char scan it replaces, on random strings
    /// with long ASCII stretches, controls, marks, decomposable chars and CJK.
    #[test]
    fn unchanged_len_matches_char_scan() {
        fn reference(n: &BertNormalizer, s: &str, strip: bool) -> usize {
            let len = s
                .char_indices()
                .find(|&(_, c)| n.changes(c, strip))
                .map_or(s.len(), |(i, _)| i);
            let s = &s[..len];
            if !strip || s.is_ascii() {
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
            let parts = next() % 4;
            for _ in 0..=parts {
                // A run of lowercase ASCII, long enough to cross 16-byte chunks
                for _ in 0..next() % 40 {
                    s.push(char::from(b'a' + (next() % 26) as u8));
                }
                for _ in 0..next() % 4 {
                    s.push(pool[(next() % pool.len() as u64) as usize]);
                }
            }
            for (n, strip) in &normalizers {
                assert_eq!(
                    n.unchanged_len(&s, *strip),
                    reference(n, &s, *strip),
                    "{s:?} {n:?}"
                );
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
