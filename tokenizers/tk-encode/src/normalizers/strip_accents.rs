use crate::pipeline;
use crate::tokenizer::Result;
use crate::utils::unicode::{
    MARKS_ONLY_IN_UNICODE_9, Unicode9IgnoredCombiningMarks, is_combining_mark,
};
use std::borrow::Cow;

use super::kept_scan::{KeptChars, KeptRanges, is_page_form, rewrite_runs};

/// Removes combining marks from the text
#[derive(Clone)]
pub struct StripAccents {
    // This is needed for backwards compatibility with Unicode 9
    newer_accents: Unicode9IgnoredCombiningMarks,
}

impl Default for StripAccents {
    fn default() -> Self {
        Self::new()
    }
}

impl StripAccents {
    pub fn new() -> Self {
        Self {
            newer_accents: Unicode9IgnoredCombiningMarks::new(),
        }
    }

    pub(super) fn is_combining_mark(&self, c: char) -> bool {
        if is_combining_mark(c) {
            // Keep backwards compatibility with Unicode 9:
            // Don't strip combining marks that were not combining in
            // Unicode 9 but are in Unicode 17
            !self.newer_accents.contains(c)
        } else {
            // Keep backwards compatibility with Unicode 9:
            // Do strip combining marks that were combining in
            // Unicode 9 but are not in Unicode 17
            MARKS_ONLY_IN_UNICODE_9.contains(&c)
        }
    }
}

impl std::fmt::Debug for StripAccents {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("StripAccents")
    }
}

/// Kept runs shorter than this are filtered with the text around them (see [`rewrite_runs`]).
/// Text that marks are stripped from has them every few chars, and shorter runs cost more in
/// mispredicted branches than they save: 16 takes Greek and French twice the cycles.
const MIN_KEPT: usize = 256;

/// Text shorter than this is filtered without the scan (see [`rewrite_runs`]): below it, the
/// scan took 15-65% longer than the filter alone on x86_64.
const MIN_SCANNED: usize = 32;

impl pipeline::Normalize for StripAccents {
    fn normalize<'a>(&self, input: &'a str) -> Result<Cow<'a, str>> {
        Ok(rewrite_runs::<NotMarks>(
            input,
            MIN_SCANNED,
            MIN_KEPT,
            |run| run.find(|c| self.is_combining_mark(c)).unwrap_or(run.len()),
            |run, out| out.extend(run.chars().filter(|&c| !self.is_combining_mark(c))),
        ))
    }
}

/// Code points that are not combining marks, in the blocks of the common scripts: Latin, Greek,
/// Cyrillic, Armenian, Hebrew and Arabic letters, punctuation, kana, CJK, Hangul.
/// `kept_ranges_are_kept` checks each one.
pub(super) struct NotMarks;

impl KeptChars for NotMarks {
    const RANGES: KeptRanges = &[
        (0x0080, 0x00FF), // Latin-1
        (0x0100, 0x02FF), // Latin Extended, IPA, spacing modifiers
        (0x0370, 0x03FF), // Greek
        (0x0400, 0x0482), // Cyrillic
        (0x0500, 0x0590), // Cyrillic supplement, Armenian
        (0x05C8, 0x05FF), // Hebrew letters
        (0x0600, 0x060F), // Arabic punctuation
        (0x061B, 0x064A), // Arabic letters
        (0x0671, 0x06D5), // Arabic extended letters
        (0x1100, 0x11FF), // Hangul jamo, as NFD leaves Hangul
        (0x1E00, 0x1FFF), // Latin Extended Additional, Greek Extended
        (0x2000, 0x20CF), // general punctuation, currency
        (0x3000, 0x3029), // CJK punctuation
        (0x3030, 0x3098), // hiragana
        (0x309B, 0x30FF), // katakana
        (0x3100, 0xA5FF), // CJK, Yi
        (0xAC00, 0xD7FF), // Hangul
    ];
}

const _: () = assert!(is_page_form(NotMarks::RANGES));

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_strip_accents() {
        let n = StripAccents::new();
        for (input, expected) in [
            // NFD output: the accent is its own char, U+0301.
            ("cafe\u{301}", "cafe"),
            ("a\u{30A}\u{327}", "a"),
            // Precomposed letters are not marks.
            ("café", "café"),
            // Unicode 9 backwards compatibility:
            // U+07FD NKO DANTAYALAN became a mark in Unicode 11.
            ("a\u{07FD}b", "a\u{07FD}b"),
            // U+1CF2 VEDIC SIGN ARDHAVISARGA stopped being a mark in Unicode 10.
            ("a\u{1CF2}b", "ab"),
        ] {
            assert_eq!(
                &*pipeline::Normalize::normalize(&n, input).unwrap(),
                expected,
                "input={input:?}"
            );
        }
    }

    #[test]
    fn strip_accents_borrows_text_without_marks() {
        let n = StripAccents::new();
        assert!(matches!(
            pipeline::Normalize::normalize(&n, "café").unwrap(),
            Cow::Borrowed(_)
        ));
    }
}
