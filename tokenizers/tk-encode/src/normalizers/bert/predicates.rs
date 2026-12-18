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
    may_be_mark(c) && c.is_mark_nonspacing()
}

/// A superset of [`is_mark_nonspacing`] and of the chars with a nonzero canonical combining class
pub(super) fn may_be_mark(c: char) -> bool {
    is_combining_mark(c) || MARKS_ONLY_IN_UNICODE_9.contains(&c)
}

/// Common `Mn` with no decomposition: combining diacritics, Hebrew points, Arabic harakat
pub(super) fn is_dropped_mark(c: char) -> bool {
    // One compare for the chars past them, such as CJK and Hangul.
    (c as u32) < 0x660
        && matches!(c, '\u{300}'..='\u{33F}' | '\u{591}'..='\u{5BD}' | '\u{5C1}'..='\u{5C2}' | '\u{64B}'..='\u{65F}')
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

/// 2-byte capitals that are NFD starters without a decomposition, and whose lowercase is the
/// code point `0x20` above: the lead byte gains `cont >> 5 & 1` and the continuation byte flips
/// bit 5. (`Й` and the Greek capitals with tonos decompose, and `U+0400..=U+040F` are `0x50` away.)
pub(super) const CAPS_2BYTE: [(u16, u16); 4] = [
    (0x0391, 0x03A1), // Greek Α..Ρ
    (0x03A3, 0x03A9), // Greek Σ..Ω (U+03A2 is unassigned)
    (0x0410, 0x0418), // Cyrillic А..И
    (0x041A, 0x042F), // Cyrillic К..Я (Й decomposes)
];

const _: () = {
    let mut i = 0;
    while i < CAPS_2BYTE.len() {
        let (lo, hi) = CAPS_2BYTE[i];
        assert!(lo >> 8 == hi >> 8, "a range crosses a page");
        // Adding 0x20 to the continuation byte's 6 bits flips bit 5 and carries its old value
        // into the lead byte, which `|` adds only when the lead byte is even.
        assert!(lo >> 6 == hi >> 6, "a range crosses a lead byte");
        assert!((lo >> 6) & 1 == 0, "a lead byte is odd");
        i += 1;
    }
};

fn in_ranges(ranges: &[(u16, u16)], page: u8, low: u8) -> bool {
    ranges.iter().fold(false, |any, &(lo, hi)| {
        let in_page = page == (lo >> 8) as u8;
        any | (in_page & (low.wrapping_sub(lo as u8) <= (hi - lo) as u8))
    })
}

/// Whether code point `page << 8 | low` is in [`KEPT_2BYTE`], or with `CAPS` in [`CAPS_2BYTE`]
fn is_kept_2byte_point<const CAPS: bool>(page: u8, low: u8) -> bool {
    if CAPS {
        in_bulk_2byte(page, low)
    } else {
        in_ranges(&KEPT_2BYTE, page, low)
    }
}

/// [`KEPT_2BYTE`] and [`CAPS_2BYTE`] as 8 ranges and 4 holes: their 13 ranges cost Arabic text
/// 4% more instructions in the bulk scan.
const BULK_2BYTE: [(u16, u16); 8] = [
    (0x00A1, 0x00BF), // Latin-1 punctuation
    (0x024F, 0x02FF), // IPA, spacing modifiers
    (0x0391, 0x03A9), // Greek Α..Ω
    (0x03B1, 0x03C9), // Greek α..ω
    (0x0410, 0x044F), // Cyrillic А..я
    (0x05D0, 0x05EA), // Hebrew letters
    (0x0627, 0x064A), // Arabic letters
    (0x0671, 0x06BF), // Arabic extended letters
];

/// The code points in [`BULK_2BYTE`]'s ranges that are not bulk text
const BULK_2BYTE_HOLES: [u16; 4] = [
    0x00AD, // soft hyphen, which clean-text removes
    0x03A2, // unassigned
    0x0419, // Й, which decomposes
    0x0439, // й, which decomposes
];

fn in_bulk_2byte(page: u8, low: u8) -> bool {
    let is_hole = BULK_2BYTE_HOLES.iter().fold(false, |any, &cp| {
        any | ((page == (cp >> 8) as u8) & (low == cp as u8))
    });
    in_ranges(&BULK_2BYTE, page, low) & !is_hole
}

/// Whether byte `b`, followed by `next`, belongs to a kept char. Any continuation byte passes: a
/// scan that stops at the first failing byte reaches one only after its lead passed.
pub(super) fn byte_kept<const CAPS: bool>(
    b: u8,
    next: u8,
    ascii_kept: &impl Fn(u8) -> bool,
) -> bool {
    ascii_kept(b) | in_kept_2byte::<CAPS>(b, next)
}

pub(super) fn in_kept_2byte<const CAPS: bool>(b: u8, next: u8) -> bool {
    starts_kept_2byte::<CAPS>(b, next) | is_cont(b)
}

/// A superset of [`starts_kept_2byte`] on one byte, with or without `CAPS`: the capitals' lead
/// bytes, `CE` and `D0`, are those of `α..ο` and `а..п`.
pub(super) fn may_start_kept_2byte(b: u8) -> bool {
    KEPT_2BYTE.iter().fold(false, |any, &(lo, hi)| {
        let first_lead = 0xC0 | (lo >> 6) as u8;
        any | (b.wrapping_sub(first_lead) <= ((hi >> 6) - (lo >> 6)) as u8)
    })
}

const _: () = {
    let mut i = 0;
    while i < CAPS_2BYTE.len() {
        let lead = 0xC0 | (CAPS_2BYTE[i].0 >> 6);
        let mut covered = false;
        let mut k = 0;
        while k < KEPT_2BYTE.len() {
            let (lo, hi) = KEPT_2BYTE[k];
            covered |= 0xC0 | (lo >> 6) <= lead && lead <= 0xC0 | (hi >> 6);
            k += 1;
        }
        assert!(covered, "a capital's lead byte is not a kept char's");
        i += 1;
    }
};

pub(super) fn may_be_in_kept_2byte(b: u8) -> bool {
    is_cont(b) | may_start_kept_2byte(b)
}

/// Whether byte `b`, followed by `next`, is the lead byte of a char of [`KEPT_2BYTE`], or with
/// `CAPS` of [`CAPS_2BYTE`]
pub(super) fn starts_kept_2byte<const CAPS: bool>(b: u8, next: u8) -> bool {
    // A 2-byte char `110ppp_ll 10_llllll` is code point `ppp_ll_llllll`.
    let page = (b >> 2) & 0x07;
    let low = (b << 6) | (next & 0x3F);
    let is_lead2 = b & 0xE0 == 0xC0;
    is_lead2 & is_cont(next) & is_kept_2byte_point::<CAPS>(page, low)
}

/// Whether `lead`, followed by `cont`, starts a capital in bulk text, whose only other chars with
/// lead byte `CE` or `D0` are `α..ο` and `а..п` (from `0xB1` and `0xB0`)
pub(super) fn is_cap_in_bulk(lead: u8, cont: u8) -> bool {
    ((lead == 0xCE) | (lead == 0xD0)) & (cont < 0xB0)
}

/// A superset of the capitals' lead bytes in one compare
pub(super) fn may_be_cap_lead(b: u8) -> bool {
    b.wrapping_sub(0xCE) <= 0xD0 - 0xCE
}

/// A superset of the lead bytes of the chars that start a run with a fast path:
///   - `00..=7F`: ASCII;
///   - `C2..=C5`: Latin-1 punctuation and Latin letters;
///   - `C9..=CB`, `CE..=D1`: IPA and spacing modifiers; Greek and Cyrillic;
///   - `D7..=DA`: Hebrew and Arabic letters;
///   - `E2..=E9`, `EF`: punctuation, kana, CJK ideographs, fullwidth forms.
///
/// The gaps matter: a first candidate that starts no run, such as a combining mark (`CC`, `CD`),
/// sends the chunk through every exact test. Merging them, to `C2..=D1`, costs decomposed
/// Vietnamese 13% more instructions.
const RUN_LEADS: [(u8, u8); 7] = [
    (0x00, 0x7F),
    (0xC2, 0xC5),
    (0xC9, 0xCB),
    (0xCE, 0xD1),
    (0xD7, 0xDA),
    (0xE2, 0xE9),
    (0xEF, 0xEF),
];

pub(super) fn may_start_run(b: u8) -> bool {
    // A count rather than an `|` of compares: given those, the SLP vectorizer reduces each
    // compare's 16 lanes on its own (42 instead of 23 instructions per chunk on aarch64).
    let count: u8 = RUN_LEADS
        .iter()
        .map(|&(lo, hi)| u8::from(b.wrapping_sub(lo) <= hi - lo))
        .sum();
    count != 0
}

/// Whether `b` is the lead byte of a char of U+00C0..=U+017F
pub(super) fn starts_latin(b: u8) -> bool {
    b.wrapping_sub(0xC3) <= 0xC5 - 0xC3
}

/// 3-byte code points that are NFD starters and that every config keeps as they are, but for
/// the ideographs ([`is_ideograph`]), which get padded, and the voiced kana ([`is_voiced_kana`]),
/// which lose their voicing mark.
pub(super) const CJK_3BYTE: [(u16, u16); 10] = [
    (0x2010, 0x2027), // General punctuation: dashes, quotes, bullets, ellipsis
    (0x2030, 0x205E), // General punctuation: per mille, primes, ...
    (0x3001, 0x3029), // CJK punctuation 、。「」 (U+3000 is a space)
    (0x3030, 0x303F), // CJK punctuation (U+302A..U+302F are marks)
    (0x3041, 0x3096), // Hiragana
    (0x309B, 0x30FF), // Kana marks, katakana (U+3099, U+309A are combining)
    (0x3400, 0x4DBF), // CJK Unified Ideographs Extension A
    (0x4E00, 0x9FFF), // CJK Unified Ideographs
    (0xFF01, 0xFF20), // Fullwidth punctuation, digits
    (0xFF3B, 0xFF9F), // Fullwidth punctuation, lowercase letters, halfwidth katakana
];

fn code_point_3byte([b0, b1, b2]: [u8; 3]) -> u16 {
    (u16::from(b0 & 0x0F) << 12) | (u16::from(b1 & 0x3F) << 6) | u16::from(b2 & 0x3F)
}

pub(super) fn starts_cjk_3byte(bytes: [u8; 3]) -> bool {
    let is_lead3 = bytes[0] & 0xF0 == 0xE0;
    let cp = code_point_3byte(bytes);
    let in_set = CJK_3BYTE.iter().fold(false, |any, &(lo, hi)| {
        any | (cp.wrapping_sub(lo) <= hi - lo)
    });
    is_lead3 & in_set
}

/// As in [`byte_kept`], any continuation byte passes.
pub(super) fn in_cjk_3byte(bytes: [u8; 3]) -> bool {
    starts_cjk_3byte(bytes) | is_cont(bytes[0])
}

/// A superset of [`starts_cjk_3byte`] on one byte, which Korean and Indic scripts fail
pub(super) fn may_start_cjk_3byte(b: u8) -> bool {
    (b.wrapping_sub(0xE2) <= 0xE9 - 0xE2) | (b == 0xEF)
}

/// Whether a char of [`CJK_3BYTE`] is in `U+3400..=U+4DBF` (`E3 90..` to `E4 B6..`) or
/// `U+4E00..=U+9FFF` (`E4 B8..` to `E9 ..`)
pub(super) fn is_ideograph([b0, b1, _]: [u8; 3]) -> bool {
    ((b0 == 0xE3) & (b1 >= 0x90)) | ((b0 == 0xE4) & (b1 != 0xB7)) | (b0.wrapping_sub(0xE5) <= 4)
}

/// The kana that NFD splits into a base kana and a voicing mark, `が` into `か` and `U+3099`
const VOICED_KANA: [u16; 58] = [
    0x304C, 0x304E, 0x3050, 0x3052, 0x3054, 0x3056, 0x3058, 0x305A, 0x305C, 0x305E, 0x3060, 0x3062,
    0x3065, 0x3067, 0x3069, 0x3070, 0x3071, 0x3073, 0x3074, 0x3076, 0x3077, 0x3079, 0x307A, 0x307C,
    0x307D, 0x3094, 0x309E, 0x30AC, 0x30AE, 0x30B0, 0x30B2, 0x30B4, 0x30B6, 0x30B8, 0x30BA, 0x30BC,
    0x30BE, 0x30C0, 0x30C2, 0x30C5, 0x30C7, 0x30C9, 0x30D0, 0x30D1, 0x30D3, 0x30D4, 0x30D6, 0x30D7,
    0x30D9, 0x30DA, 0x30DC, 0x30DD, 0x30F4, 0x30F7, 0x30F8, 0x30F9, 0x30FA, 0x30FE,
];

const VOICED_KANA_BITS: [u64; 4] = {
    let mut bits = [0; 4];
    let mut i = 0;
    while i < VOICED_KANA.len() {
        let low = VOICED_KANA[i] as u8;
        bits[(low >> 6) as usize] |= 1 << (low & 63);
        i += 1;
    }
    bits
};

pub(super) fn is_voiced_kana(bytes: [u8; 3]) -> bool {
    let cp = code_point_3byte(bytes);
    let low = cp as u8;
    (cp >> 8 == 0x30) && VOICED_KANA_BITS[usize::from(low >> 6)] >> (low & 63) & 1 != 0
}

pub(super) fn kana_base(c: char) -> char {
    use icu_normalizer::properties::{CanonicalDecompositionBorrowed, Decomposed};
    match CanonicalDecompositionBorrowed::new().decompose(c) {
        Decomposed::Expansion(base, _) => base,
        _ => c,
    }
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
