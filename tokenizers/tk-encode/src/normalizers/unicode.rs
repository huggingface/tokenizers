use std::borrow::Cow;

use crate::pipeline;
use crate::tokenizer::Result;

use icu_normalizer::{ComposingNormalizerBorrowed, DecomposingNormalizerBorrowed};

// `normalize` borrows the input when it is already normalized, so the common case of
// text that needs no change allocates nothing.
//
// ASCII is fixed under all four forms. ICU's own quick check scans one byte at a time,
// while `str::is_ascii` checks 64 bytes per step, so testing for ASCII first makes
// mostly-ASCII text much faster and costs almost nothing otherwise: `is_ascii` stops
// at the first non-ASCII byte.

#[derive(Default, Copy, Clone, Debug)]
pub struct NFD;
impl pipeline::Normalize for NFD {
    fn normalize<'a>(&self, input: &'a str) -> Result<Cow<'a, str>> {
        if input.is_ascii() {
            return Ok(input.into());
        }
        Ok(DecomposingNormalizerBorrowed::new_nfd().normalize(input))
    }
}

#[derive(Default, Copy, Clone, Debug)]
pub struct NFKD;
impl pipeline::Normalize for NFKD {
    fn normalize<'a>(&self, input: &'a str) -> Result<Cow<'a, str>> {
        if input.is_ascii() {
            return Ok(input.into());
        }
        Ok(DecomposingNormalizerBorrowed::new_nfkd().normalize(input))
    }
}

#[derive(Default, Copy, Clone, Debug)]
pub struct NFC;
impl pipeline::Normalize for NFC {
    fn normalize<'a>(&self, input: &'a str) -> Result<Cow<'a, str>> {
        if input.is_ascii() {
            return Ok(input.into());
        }
        Ok(ComposingNormalizerBorrowed::new_nfc().normalize(input))
    }
}

#[derive(Default, Copy, Clone, Debug)]
pub struct NFKC;
impl pipeline::Normalize for NFKC {
    fn normalize<'a>(&self, input: &'a str) -> Result<Cow<'a, str>> {
        if input.is_ascii() {
            return Ok(input.into());
        }
        Ok(ComposingNormalizerBorrowed::new_nfkc().normalize(input))
    }
}

/// Control characters the NMT normalizer removes
fn nmt_removes(c: char) -> bool {
    matches!(
        c as u32,
        0x0001..=0x0008 |
        0x000B |
        0x000E..=0x001F |
        0x007F |
        0x008F |
        0x009F
    )
}

/// Code points the NMT normalizer considers whitespace, folded to ' '
fn nmt_to_space(c: char) -> char {
    match c as u32 {
        0x0009
        | 0x000A
        | 0x000C
        | 0x000D
        | 0x1680
        | 0x200B..=0x200F
        | 0x2028
        | 0x2029
        | 0x2581
        | 0xFEFF
        | 0xFFFD => ' ',
        _ => c,
    }
}

#[derive(Default, Copy, Clone, Debug)]
pub struct Nmt;

impl pipeline::Normalize for Nmt {
    fn normalize<'a>(&self, input: &'a str) -> Result<Cow<'a, str>> {
        if input
            .chars()
            .any(|c| nmt_removes(c) || nmt_to_space(c) != c)
        {
            let normalized: String = input
                .chars()
                .filter(|&c| !nmt_removes(c))
                .map(nmt_to_space)
                .collect();
            return Ok(Cow::Owned(normalized));
        }

        Ok(input.into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every ASCII byte is its own NFD/NFKD/NFC/NFKC, and the ASCII early return hands the
    /// input back without allocating. Text with a non-ASCII byte still goes through ICU.
    #[test]
    fn ascii_is_borrowed_unchanged() {
        use pipeline::Normalize;
        let all_ascii: String = (0u8..=0x7f).map(char::from).collect();
        let normalizers: [&dyn Normalize; 4] = [&NFD, &NFKD, &NFC, &NFKC];
        for n in normalizers {
            assert!(matches!(n.normalize(&all_ascii).unwrap(), Cow::Borrowed(s) if s == all_ascii));
            assert!(matches!(n.normalize("").unwrap(), Cow::Borrowed("")));
        }
        assert_eq!(
            NFD.normalize("ascii then \u{e9}").unwrap(),
            "ascii then e\u{301}"
        );
        assert_eq!(
            NFKC.normalize("ascii then \u{fb01}").unwrap(),
            "ascii then fi"
        );
    }

    /// Expectations come from Python's `unicodedata.normalize` -- an implementation independent
    /// of both this crate and the legacy normalizer this test used to compare against, so it
    /// pins NFD instead of just agreeing with another of our own code paths.
    #[test]
    fn pipeline_nfd() {
        for (input, expected) in [
            ("\u{e9}", "e\u{301}"),
            ("caf\u{e9}", "cafe\u{301}"),
            ("abc", "abc"),
            ("", ""),
            ("\u{c5}", "A\u{30a}"),
        ] {
            assert_eq!(
                &*pipeline::Normalize::normalize(&NFD, input).unwrap(),
                expected,
                "input={input:?}"
            );
        }
    }

    /// Expectations come from Python's `unicodedata.normalize` -- an implementation independent
    /// of both this crate and the legacy normalizer this test used to compare against, so it
    /// pins NFKD instead of just agreeing with another of our own code paths.
    #[test]
    fn pipeline_nfkd() {
        for (input, expected) in [
            ("\u{fb01}", "fi"),
            ("\u{b2}", "2"),
            ("caf\u{e9}", "cafe\u{301}"),
            ("abc", "abc"),
            ("", ""),
        ] {
            assert_eq!(
                &*pipeline::Normalize::normalize(&NFKD, input).unwrap(),
                expected,
                "input={input:?}"
            );
        }
    }

    /// Expectations come from Python's `unicodedata.normalize` -- an implementation independent
    /// of both this crate and the legacy normalizer this test used to compare against, so it
    /// pins NFC instead of just agreeing with another of our own code paths.
    #[test]
    fn pipeline_nfc() {
        for (input, expected) in [
            ("e\u{301}", "\u{e9}"),
            ("abc", "abc"),
            ("", ""),
            ("cafe\u{301}", "caf\u{e9}"),
        ] {
            assert_eq!(
                &*pipeline::Normalize::normalize(&NFC, input).unwrap(),
                expected,
                "input={input:?}"
            );
        }
    }

    /// Expectations come from Python's `unicodedata.normalize` -- an implementation independent
    /// of both this crate and the legacy normalizer this test used to compare against, so it
    /// pins NFKC instead of just agreeing with another of our own code paths.
    #[test]
    fn pipeline_nfkc() {
        for (input, expected) in [
            ("\u{fb01}", "fi"),
            ("\u{b2}", "2"),
            ("e\u{301}", "\u{e9}"),
            ("abc", "abc"),
            ("", ""),
        ] {
            assert_eq!(
                &*pipeline::Normalize::normalize(&NFKC, input).unwrap(),
                expected,
                "input={input:?}"
            );
        }
    }

    /// Expected values were captured from the legacy `NormalizedString` normalizer this test used
    /// to compare against, on the commit that removed it -- so they still pin exactly what the two
    /// implementations agreed on, without keeping the legacy code alive to ask.
    #[test]
    fn pipeline_nmt() {
        let n = Nmt;
        for (input, expected) in [
            ("a\tb", "a b"),
            ("x\u{200b}y", "x y"),
            ("abc", "abc"),
            ("", ""),
            ("\u{feff}hi", " hi"),
            ("c\u{7}d", "cd"),
        ] {
            assert_eq!(
                &*pipeline::Normalize::normalize(&n, input).unwrap(),
                expected,
                "input={input:?}"
            );
        }
    }
}
