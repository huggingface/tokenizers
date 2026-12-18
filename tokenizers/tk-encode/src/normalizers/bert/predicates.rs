//! The per-char and per-byte tests of BERT normalization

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

/// Whether BERT text cleaning removes `c` entirely: `\0`, U+FFFD and the `is_control` chars.
/// Below U+110BD the arms list those chars exactly, which spares most chars `is_other`'s binary
/// search.
#[inline]
pub(super) fn clean_text_removes(c: char) -> bool {
    // A few wide ranges first, which the letters of most scripts fail at once: the exact arms
    // compile to a deeper compare tree, which every char of Hindi, Thai or Korean text walked.
    if !matches!(
        c,
        '\0'..='\u{AD}'
            | '\u{600}'..='\u{61C}'
            | '\u{6DD}'..='\u{70F}'
            | '\u{180E}'
            | '\u{200B}'..='\u{206F}'
            | '\u{E000}'..
    ) {
        return false;
    }
    match c {
        '\t' | '\n' | '\r' => false,
        '\0'..='\u{1F}'
        | '\u{7F}'..='\u{9F}'
        | '\u{AD}'
        | '\u{600}'..='\u{605}'
        | '\u{61C}'
        | '\u{6DD}'
        | '\u{70F}'
        | '\u{180E}'
        | '\u{200B}'..='\u{200F}'
        | '\u{202A}'..='\u{202E}'
        | '\u{2060}'..='\u{2064}'
        | '\u{2066}'..='\u{206F}'
        | '\u{E000}'..='\u{F8FF}'
        | '\u{FEFF}'
        | '\u{FFF9}'..='\u{FFFB}'
        | '\u{FFFD}' => true,
        '\u{110BD}'.. => is_control(c),
        _ => false,
    }
}

/// A superset of the lead bytes of the chars that clean-text removes or turns into a space
pub(super) fn may_start_cleaned(b: u8) -> bool {
    // ASCII, U+0080..=U+00BF, U+0600..=U+063F, U+06C0..=U+073F, U+1000..=U+3FFF and
    // U+E000.. (private use, BOM, specials and everything past the BMP)
    (b < 0x80)
        | (b == 0xC2)
        | (b == 0xD8)
        | (b == 0xDB)
        | (b == 0xDC)
        | (b.wrapping_sub(0xE1) <= 2)
        | (b >= 0xEE)
}

/// `Mn`, as `unicode_categories` has it: its binary search sits behind ICU's trie lookup for
/// combining marks, a superset.
pub(super) fn is_mark_nonspacing(c: char) -> bool {
    (is_combining_mark(c) || MARKS_ONLY_IN_UNICODE_9.contains(&c)) && c.is_mark_nonspacing()
}

/// Whether lowercasing changes `c`. Only uppercase chars and the titlecase digraphs have a
/// lowercase mapping, and `is_uppercase` is a quick bitset test where `to_lowercase` is a binary
/// search.
pub(super) fn lowercase_changes(c: char) -> bool {
    (c.is_uppercase() || matches!(c, '\u{1C5}'..='\u{1F2}' | '\u{1F88}'..='\u{1FFC}'))
        && !lowercases_to_self(c)
}

/// 2-byte code points that are NFD starters and that every config keeps as they are. Each range
/// lies within one 256-code-point page, so they are tested on bytes.
pub(super) const KEPT_2BYTE: [(u16, u16); 9] = [
    (0x00A1, 0x00AC), // Latin-1 punctuation ¡..¬
    (0x00AE, 0x00BF), // Latin-1 punctuation ®..¿
    (0x024F, 0x02FF), // IPA, spacing modifiers
    (0x03B1, 0x03C9), // Greek α..ω
    (0x0430, 0x0438), // Cyrillic а..и
    (0x043A, 0x044F), // Cyrillic к..я (й decomposes)
    (0x05D0, 0x05EA), // Hebrew letters
    (0x0627, 0x064A), // Arabic letters
    (0x0671, 0x06BF), // Arabic extended letters
];

const _: () = {
    let mut i = 0;
    while i < KEPT_2BYTE.len() {
        assert!(
            KEPT_2BYTE[i].0 >> 8 == KEPT_2BYTE[i].1 >> 8,
            "a range crosses a page"
        );
        i += 1;
    }
};

/// Whether code point `page << 8 | low` is in [`KEPT_2BYTE`]
fn is_kept_2byte_point(page: u8, low: u8) -> bool {
    KEPT_2BYTE.iter().fold(false, |any, &(lo, hi)| {
        let in_page = page == (lo >> 8) as u8;
        any | (in_page & (low.wrapping_sub(lo as u8) <= (hi - lo) as u8))
    })
}

/// Whether byte `b`, followed by `next`, belongs to a kept char. Any continuation byte passes: a
/// scan that stops at the first failing byte reaches one only after its lead passed.
pub(super) fn byte_kept(b: u8, next: u8, ascii_kept: &impl Fn(u8) -> bool) -> bool {
    ascii_kept(b) | in_kept_2byte(b, next)
}

pub(super) fn in_kept_2byte(b: u8, next: u8) -> bool {
    starts_kept_2byte(b, next) | is_cont(b)
}

/// A superset of [`starts_kept_2byte`] on one byte
pub(super) fn may_start_kept_2byte(b: u8) -> bool {
    KEPT_2BYTE.iter().fold(false, |any, &(lo, hi)| {
        let first_lead = 0xC0 | (lo >> 6) as u8;
        any | (b.wrapping_sub(first_lead) <= ((hi >> 6) - (lo >> 6)) as u8)
    })
}

pub(super) fn may_be_in_kept_2byte(b: u8) -> bool {
    is_cont(b) | may_start_kept_2byte(b)
}

/// Whether byte `b`, followed by `next`, is the lead byte of a char of [`KEPT_2BYTE`]
pub(super) fn starts_kept_2byte(b: u8, next: u8) -> bool {
    let is_lead2 = b & 0xE0 == 0xC0;
    // A 2-byte char `110ppp_ll 10_llllll` is code point `ppp_ll_llllll`.
    let page = (b >> 2) & 0x07;
    let low = (b << 6) | (next & 0x3F);
    is_lead2 & is_cont(next) & is_kept_2byte_point(page, low)
}

/// Whether `b` is the lead byte of a char of U+00C0..=U+017F
pub(super) fn starts_latin(b: u8) -> bool {
    b.wrapping_sub(0xC3) <= 0xC5 - 0xC3
}

fn is_cont(b: u8) -> bool {
    b & 0xC0 == 0x80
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
