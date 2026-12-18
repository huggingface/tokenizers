use std::borrow::Cow;

use super::kept_scan::{KeptChars, KeptRanges, is_page_form, rewrite_runs};
use crate::pipeline;
use crate::tokenizer::Result;

/// Lowercases the input
#[derive(Copy, Clone, Debug)]
pub struct Lowercase;

/// Whether lowercasing `c` leaves it unchanged (a single, identical char)
pub(crate) fn lowercases_to_self(c: char) -> bool {
    let mut it = c.to_lowercase();
    matches!((it.next(), it.next()), (Some(first), None) if first == c)
}

/// Kept runs shorter than this are lowercased with the text around them (see [`rewrite_runs`]).
/// Most text has a capital every few words: longer runs leave most of it to the per-char loop.
const MIN_KEPT: usize = 16;

impl pipeline::Normalize for Lowercase {
    fn normalize<'a>(&self, input: &'a str) -> Result<Cow<'a, str>> {
        Ok(rewrite_runs::<LowercaseKept>(
            input,
            0,
            MIN_KEPT,
            |run| run.find(|c| !lowercases_to_self(c)).unwrap_or(run.len()),
            |run, out| out.extend(run.chars().flat_map(char::to_lowercase)),
        ))
    }
}

/// Code points that lowercase to themselves, in the blocks of the common scripts: Latin-1
/// punctuation and small letters, IPA, Greek and Cyrillic small letters, Armenian small letters
/// to Arabic, Indic to Georgian, punctuation, CJK, kana, Hangul.
/// `kept_ranges_are_kept` checks each one.
pub(super) struct LowercaseKept;

impl KeptChars for LowercaseKept {
    const RANGES: KeptRanges = &[
        (0x0080, 0x00BF), // Latin-1 punctuation
        (0x00DF, 0x00FF), // Latin-1 small letters
        (0x024F, 0x02FF), // IPA, spacing modifiers
        (0x0300, 0x036F), // combining marks
        (0x03AC, 0x03CE), // Greek small letters
        (0x0430, 0x045F), // Cyrillic small letters
        (0x0557, 0x05FF), // Armenian small letters, Hebrew
        (0x0600, 0x07FF), // Arabic, Syriac, Thaana, NKo
        (0x0800, 0x0FFF), // Indic, Thai, Tibetan
        (0x1000, 0x109F), // Myanmar
        (0x1100, 0x11FF), // Hangul jamo, as NFD and NFKD leave Hangul
        (0x2000, 0x20FF), // general punctuation, currency
        (0x3000, 0xA5FF), // CJK, kana, Yi
        (0xAC00, 0xD7FF), // Hangul
        (0xE000, 0xF8FF), // private use
        (0xFF00, 0xFF20), // fullwidth punctuation, digits
    ];

    fn keeps_ascii(b: u8) -> bool {
        !b.is_ascii_uppercase()
    }
}

const _: () = assert!(is_page_form(LowercaseKept::RANGES));

#[cfg(test)]
mod tests {
    use super::*;

    /// Expected values were captured from the legacy `NormalizedString` normalizer this test used
    /// to compare against, on the commit that removed it -- so they still pin exactly what the two
    /// implementations agreed on, without keeping the legacy code alive to ask.
    #[test]
    fn pipeline_lowercase() {
        let n = Lowercase;
        for (input, expected) in [
            ("HELLO", "hello"),
            ("Hello World", "hello world"),
            ("abc", "abc"),
            ("", ""),
            ("ÀÉ", "àé"),
            ("ΟΔΟΣ", "οδοσ"),
        ] {
            assert_eq!(
                &*pipeline::Normalize::normalize(&n, input).unwrap(),
                expected,
                "input={input:?}"
            );
        }
    }
}
