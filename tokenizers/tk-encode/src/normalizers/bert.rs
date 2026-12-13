use std::borrow::Cow;

use crate::{pipeline, tokenizer::Result};

use super::utils::lowercases_to_self;

use unicode_categories::UnicodeCategories;
#[cfg(test)]
use unicode_normalization::UnicodeNormalization;
use unicode_normalization::char::{canonical_combining_class, decompose_canonical};
use unicode_normalization::{IsNormalized, is_nfd_quick};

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
#[inline]
fn clean_text_removes(c: char) -> bool {
    // The ASCII `Cc` characters are exactly `is_ascii_control`, so ASCII never reaches the
    // general-category table search in `is_control`.
    if c.is_ascii() {
        return c.is_ascii_control() && !matches!(c, '\t' | '\n' | '\r');
    }
    c == '\u{fffd}' || is_control(c)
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

    fn is_noop(&self, input: &str, strip_accents: bool) -> bool {
        let changes = |c: char| {
            // ASCII has no Chinese characters and no nonspacing marks, and lowercasing it is
            // `to_ascii_lowercase`: answer it without the Unicode table searches below.
            if c.is_ascii() {
                return (self.clean_text && (clean_text_removes(c) || clean_text_map(c) != c))
                    || (self.lowercase && c.is_ascii_uppercase());
            }
            (self.clean_text && (clean_text_removes(c) || clean_text_map(c) != c))
                || (self.handle_chinese_chars && is_chinese_char(c))
                || (strip_accents && c.is_mark_nonspacing())
                || (self.lowercase && !lowercases_to_self(c))
        };
        // The per-character scan goes first: it stops at the first change, which for most text
        // that is not a no-op comes early (a capital letter, a Chinese character), while the NFD
        // quick check always walks the whole input.
        !input.chars().any(changes)
            && (!strip_accents || matches!(is_nfd_quick(input.chars()), IsNormalized::Yes))
    }
}

impl BertNormalizer {
    /// [`Self::normalize_chars`], with NFD streamed by hand instead of through `.nfd()`'s
    /// iterator adaptor. It is the same algorithm `unicode_normalization`'s `Decompositions` runs,
    /// on the same tables: decompose each character, hold non-starters back, and at the next
    /// starter (or the end) stable-sort them by combining class and let them out. `pending` holds
    /// them; it belongs to the caller so that a whole input reuses one buffer.
    fn normalize_piece(
        &self,
        piece: &str,
        strip_accents: bool,
        pending: &mut Vec<(u8, char)>,
        out: &mut String,
    ) {
        let emit = |c: char, out: &mut String| {
            if strip_accents && c.is_mark_nonspacing() {
                return;
            }
            if self.lowercase {
                out.extend(c.to_lowercase());
            } else {
                out.push(c);
            }
        };
        let mut feed = |c: char, out: &mut String| {
            if !strip_accents {
                emit(c, out);
                return;
            }
            decompose_canonical(c, |d| {
                let class = canonical_combining_class(d);
                if class != 0 {
                    pending.push((class, d));
                    return;
                }
                if !pending.is_empty() {
                    pending.sort_by_key(|&(class, _)| class);
                    for &(_, mark) in pending.iter() {
                        emit(mark, out);
                    }
                    pending.clear();
                }
                emit(d, out);
            });
        };
        for c in piece.chars() {
            if self.clean_text && clean_text_removes(c) {
                continue;
            }
            let c = if self.clean_text {
                clean_text_map(c)
            } else {
                c
            };
            if self.handle_chinese_chars && is_chinese_char(c) {
                feed(' ', out);
                feed(c, out);
                feed(' ', out);
            } else {
                feed(c, out);
            }
        }
        pending.sort_by_key(|&(class, _)| class);
        for &(_, mark) in pending.iter() {
            emit(mark, out);
        }
        pending.clear();
    }

    /// The whole pipeline over `input`, a character at a time: clean, space out Chinese, then
    /// (per config) NFD, drop nonspacing marks, lowercase. Appends to `out`. What `normalize`
    /// computed before it was split up, kept as the oracle its tests compare against.
    #[cfg(test)]
    fn normalize_chars(&self, input: &str, strip_accents: bool, out: &mut String) {
        let cleaned = input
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

        // `.nfd()` changes the iterator's type, so the stage toggles can't be
        // plain `if`s mid-chain: each config combination gets its own
        // statically-typed chain.
        match (strip_accents, self.lowercase) {
            (true, true) => out.extend(
                cleaned
                    .nfd()
                    .filter(|c| !c.is_mark_nonspacing())
                    .flat_map(char::to_lowercase),
            ),
            (true, false) => out.extend(cleaned.nfd().filter(|c| !c.is_mark_nonspacing())),
            (false, true) => out.extend(cleaned.flat_map(char::to_lowercase)),
            (false, false) => out.extend(cleaned),
        }
    }
}

impl pipeline::Normalize for BertNormalizer {
    /// [`BertNormalizer::normalize_piece`] over the whole input, with ASCII taken out of it.
    ///
    /// Every stage is per character except NFD, which reorders each run of combining marks
    /// (non-starters) between two starters. An ASCII character that survives cleaning is a starter
    /// that every stage maps to one ASCII byte, so the input is cut at those characters: they are
    /// mapped directly, and only the text between them goes through the character pipeline. That
    /// is exact because no reordering crosses a starter. An ASCII control that cleaning *removes*
    /// does not cut: it is gone before NFD, so the marks on either side of it are one run there,
    /// and it stays inside the piece for the character pipeline to drop.
    fn normalize<'a>(&self, input: &'a str) -> Result<Cow<'a, str>> {
        let strip_accents = self.strip_accents.unwrap_or(self.lowercase);

        if self.is_noop(input, strip_accents) {
            return Ok(input.into());
        }

        let mut normalized = String::with_capacity(input.len());
        // SAFETY (of the `as_mut_vec` pushes below): only ASCII bytes are pushed, so `normalized`
        // stays UTF-8.
        let bytes = input.as_bytes();
        let mut piece_start: Option<usize> = None;
        let mut pending = Vec::new();
        for (i, &byte) in bytes.iter().enumerate() {
            if !byte.is_ascii() {
                piece_start.get_or_insert(i);
                continue;
            }
            let ch = byte as char;
            if self.clean_text && clean_text_removes(ch) {
                // Left where it is: inside a piece the character pipeline drops it, outside one
                // there is nothing to drop it from.
                continue;
            }
            if let Some(start) = piece_start.take() {
                self.normalize_piece(
                    &input[start..i],
                    strip_accents,
                    &mut pending,
                    &mut normalized,
                );
            }
            let mut out = if self.clean_text {
                clean_text_map(ch) as u8
            } else {
                byte
            };
            if self.lowercase {
                out = out.to_ascii_lowercase();
            }
            unsafe { normalized.as_mut_vec().push(out) };
        }
        if let Some(start) = piece_start {
            self.normalize_piece(
                &input[start..],
                strip_accents,
                &mut pending,
                &mut normalized,
            );
        }

        Ok(Cow::Owned(normalized))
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
    /// The ASCII fast path against the character pipeline run over the whole input, which is
    /// what `normalize` did before it, on random strings that put ASCII (kept and removed) between
    /// combining marks of different classes, spacing marks included.
    #[test]
    fn ascii_fast_path_matches_the_character_pipeline() {
        use rand::{RngExt, SeedableRng};
        let pool: Vec<char> = "aZ \t\n\r\u{0}\u{7}\u{b}\u{7f}\u{301}\u{316}\u{327}\u{1d165}\u{1d16d}\u{93f}éÉ中ǅİß\u{fffd}\u{a0}\u{3000}한ệỆ\u{f900}\u{344}\u{93c}\u{94d}й\u{1e9e}"
            .chars()
            .collect();
        let mut rng = rand::rngs::StdRng::seed_from_u64(11);
        for clean_text in [true, false] {
            for handle_chinese_chars in [true, false] {
                for strip_accents in [None, Some(true), Some(false)] {
                    for lowercase in [true, false] {
                        let n = BertNormalizer::new(
                            clean_text,
                            handle_chinese_chars,
                            strip_accents,
                            lowercase,
                        );
                        let strip = strip_accents.unwrap_or(lowercase);
                        for _ in 0..4_000 {
                            let len = rng.random_range(0..10);
                            let input: String = (0..len)
                                .map(|_| pool[rng.random_range(0..pool.len())])
                                .collect();
                            let mut expected = String::new();
                            n.normalize_chars(&input, strip, &mut expected);
                            assert_eq!(
                                pipeline::Normalize::normalize(&n, &input).unwrap(),
                                expected,
                                "{n:?} {input:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn ascii_shortcuts_agree_with_the_tables() {
        for byte in 0..128u8 {
            let c = byte as char;
            assert_eq!(clean_text_removes(c), c == '\0' || is_control(c), "{c:?}");
            assert_eq!(c.is_ascii_uppercase(), !lowercases_to_self(c), "{c:?}");
            assert!(!c.is_mark_nonspacing() && !is_chinese_char(c), "{c:?}");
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
