use crate::pipeline;
use crate::tokenizer::Result;
use crate::utils::unicode::{
    MARKS_ONLY_IN_UNICODE_9, Unicode9IgnoredCombiningMarks, is_combining_mark,
};
use std::borrow::Cow;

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

    fn is_combining_mark(&self, c: char) -> bool {
        if is_combining_mark(c) {
            // Keep backwards compatibility with Unicode 9:
            // Don't strip combining marks that were not combining in
            // Unicode 9 but are in Unicode 18
            !self.newer_accents.contains(c)
        } else {
            // Keep backwards compatibility with Unicode 9:
            // Do strip combining marks that were combining in
            // Unicode 9 but are not in Unicode 18
            MARKS_ONLY_IN_UNICODE_9.contains(&c)
        }
    }
}

impl std::fmt::Debug for StripAccents {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("StripAccents")
    }
}

impl pipeline::Normalize for StripAccents {
    fn normalize<'a>(&self, input: &'a str) -> Result<Cow<'a, str>> {
        // No ASCII char is a mark in either Unicode version.
        if input.is_ascii() {
            return Ok(Cow::Borrowed(input));
        }
        let mut marks = input
            .char_indices()
            .filter(|&(_, c)| self.is_combining_mark(c));
        let Some((first, mark)) = marks.next() else {
            return Ok(Cow::Borrowed(input));
        };
        // Copy the text between marks in slices, resuming the scan where it stopped
        // instead of checking the prefix again.
        let mut stripped = String::with_capacity(input.len());
        stripped.push_str(&input[..first]);
        let mut kept_from = first + mark.len_utf8();
        for (i, mark) in marks {
            stripped.push_str(&input[kept_from..i]);
            kept_from = i + mark.len_utf8();
        }
        stripped.push_str(&input[kept_from..]);
        Ok(Cow::Owned(stripped))
    }
}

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
    fn strip_accents_mark_positions() {
        let n = StripAccents::new();
        for (input, expected) in [
            ("\u{301}abc", "abc"),
            ("abc\u{301}", "abc"),
            ("\u{301}\u{302}", ""),
            ("a\u{301}\u{302}b\u{303}c", "abc"),
            // Kept: a mark only since Unicode 11; stripped: a mark only in Unicode 9.
            ("x\u{07FD}\u{301}y\u{1CF2}z", "x\u{07FD}yz"),
            ("\u{e9}\u{4e2d}\u{301}", "\u{e9}\u{4e2d}"),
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
