//! The per-char tests of BERT normalization

use crate::normalizers::utils::lowercases_to_self;
use crate::utils::unicode::{MARKS_ONLY_IN_UNICODE_9, is_combining_mark};
use unicode_categories::UnicodeCategories;

/// Checks whether a character is whitespace
pub(super) fn is_whitespace(c: char) -> bool {
    // These are technically control characters but we count them as whitespace
    match c {
        '\t' | '\n' | '\r' => true,
        _ => c.is_whitespace(),
    }
}

/// Checks whether a character is a control character
pub(super) fn is_control(c: char) -> bool {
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
pub(super) fn clean_text_removes(c: char) -> bool {
    c == '\0' || c == '\u{fffd}' || (may_be_other(c) && is_control(c))
}

/// A cheap superset of `is_other` (`Cc`, `Cf` or `Co`), which binary-searches two tables. The
/// non-ASCII `Cc` are `U+0080..=U+009F`, the `Co` are three ranges, and every `Cf` below `U+110BD`
/// lies in the ranges here. `may_be_other_covers_is_other` checks every code point.
pub(super) fn may_be_other(c: char) -> bool {
    matches!(c,
        '\0'..='\u{1F}' | '\u{7F}'..='\u{AD}' | '\u{600}'..='\u{605}' | '\u{61C}' | '\u{6DD}' | '\u{70F}' | '\u{180E}'
        | '\u{200B}'..='\u{206F}' | '\u{E000}'..='\u{F8FF}' | '\u{FEFF}'..='\u{FFFB}'
        | '\u{110BD}'..)
}

/// `Mn`, as `unicode_categories` has it: a binary search over 1567 chars, behind ICU's
/// trie lookup for combining marks (plus the two marks Unicode later reclassified), which is a
/// superset of it. `is_combining_mark_covers_mark_nonspacing` checks every code point.
pub(super) fn is_mark_nonspacing(c: char) -> bool {
    (is_combining_mark(c) || MARKS_ONLY_IN_UNICODE_9.contains(&c)) && c.is_mark_nonspacing()
}

/// Whether lowercasing changes `c`. Only uppercase chars and the titlecase digraphs (`ǅ`, `ᾈ`, ...)
/// have a lowercase mapping, and `is_uppercase` is a quick bitset test where `to_lowercase` is a
/// binary search. `lowercase_changes_matches_to_lowercase` checks every code point.
pub(super) fn lowercase_changes(c: char) -> bool {
    (c.is_uppercase() || matches!(c, '\u{1C5}'..='\u{1F2}' | '\u{1F88}'..='\u{1FFC}'))
        && !lowercases_to_self(c)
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
pub(super) fn is_chinese_char(c: char) -> bool {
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
