use std::borrow::Cow;

use crate::pipeline;
use crate::tokenizer::Result;

use icu_normalizer::{ComposingNormalizerBorrowed, DecomposingNormalizerBorrowed};

/// Length of the longest all-ASCII prefix of `input`. `is_ascii` on 64-byte blocks
/// compiles to SIMD; only the block holding the first non-ASCII byte is scanned bytewise.
fn ascii_prefix_len(input: &str) -> usize {
    let bytes = input.as_bytes();
    let mut len = 0;
    for block in bytes.chunks(64) {
        if !block.is_ascii() {
            return len + block.iter().take_while(|b| b.is_ascii()).count();
        }
        len += block.len();
    }
    len
}

/// Normalizes `input` with ICU, skipping its ASCII prefix.
///
/// ASCII characters are starters that every form maps to themselves, so a prefix of them
/// is already normalized and canonical reordering never crosses it. Only the last one can
/// change, by composing with a combining mark after it (`e` + U+0301 -> `é` in NFC), so it
/// goes to ICU together with the rest. ICU's own quick check walks one byte at a time,
/// while [`ascii_prefix_len`] checks 64 bytes per step.
///
/// The input is borrowed back unchanged when it is already normalized, so text that needs
/// no change allocates nothing.
fn normalize_after_ascii<'a>(
    input: &'a str,
    split_normalized: impl FnOnce(&'a str) -> (&'a str, &'a str),
    normalize_to: impl FnOnce(&str, &mut String) -> core::fmt::Result,
) -> Cow<'a, str> {
    let ascii = ascii_prefix_len(input);
    if ascii == input.len() {
        return Cow::Borrowed(input);
    }
    let start = ascii.saturating_sub(1);
    let (head, tail) = split_normalized(&input[start..]);
    if tail.is_empty() {
        return Cow::Borrowed(input);
    }
    let mut normalized = String::with_capacity(input.len());
    normalized.push_str(&input[..start + head.len()]);
    // Writing to a `String` cannot fail.
    let _ = normalize_to(tail, &mut normalized);
    Cow::Owned(normalized)
}

#[derive(Default, Copy, Clone, Debug)]
pub struct NFD;
impl pipeline::Normalize for NFD {
    fn normalize<'a>(&self, input: &'a str) -> Result<Cow<'a, str>> {
        let n = DecomposingNormalizerBorrowed::new_nfd();
        Ok(normalize_after_ascii(
            input,
            |s| n.split_normalized(s),
            |s, out| n.normalize_to(s, out),
        ))
    }
}

#[derive(Default, Copy, Clone, Debug)]
pub struct NFKD;
impl pipeline::Normalize for NFKD {
    fn normalize<'a>(&self, input: &'a str) -> Result<Cow<'a, str>> {
        let n = DecomposingNormalizerBorrowed::new_nfkd();
        Ok(normalize_after_ascii(
            input,
            |s| n.split_normalized(s),
            |s, out| n.normalize_to(s, out),
        ))
    }
}

#[derive(Default, Copy, Clone, Debug)]
pub struct NFC;
impl pipeline::Normalize for NFC {
    fn normalize<'a>(&self, input: &'a str) -> Result<Cow<'a, str>> {
        let n = ComposingNormalizerBorrowed::new_nfc();
        Ok(normalize_after_ascii(
            input,
            |s| n.split_normalized(s),
            |s, out| n.normalize_to(s, out),
        ))
    }
}

#[derive(Default, Copy, Clone, Debug)]
pub struct NFKC;
impl pipeline::Normalize for NFKC {
    fn normalize<'a>(&self, input: &'a str) -> Result<Cow<'a, str>> {
        let n = ComposingNormalizerBorrowed::new_nfkc();
        Ok(normalize_after_ascii(
            input,
            |s| n.split_normalized(s),
            |s, out| n.normalize_to(s, out),
        ))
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

    /// Skipping the ASCII prefix must give exactly what ICU gives on the whole input,
    /// including where the last ASCII char composes with what follows it.
    #[test]
    fn ascii_prefix_skip_matches_icu() {
        use pipeline::Normalize;
        // ASCII letters, chars that compose or decompose, combining marks in different
        // classes (reordered under canonical ordering), compatibility chars and Hangul.
        let alphabet = [
            'a', 'e', 'A', 'z', ' ', '\n', '1', '\u{e9}', '\u{c5}', '\u{1e9b}', '\u{300}',
            '\u{301}', '\u{316}', '\u{323}', '\u{327}', '\u{340}', '\u{fb01}', '\u{2126}',
            '\u{1100}', '\u{1161}', '\u{ac00}', '\u{11a8}', '\u{3099}', '\u{304b}', '\u{928}',
            '\u{93c}',
        ];
        let nfd = DecomposingNormalizerBorrowed::new_nfd();
        let nfkd = DecomposingNormalizerBorrowed::new_nfkd();
        let nfc = ComposingNormalizerBorrowed::new_nfc();
        let nfkc = ComposingNormalizerBorrowed::new_nfkc();
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..20_000 {
            let ascii_len = (next() % 6) as usize;
            let rest_len = (next() % 6) as usize;
            let mut s: String = (0..ascii_len)
                .map(|_| alphabet[(next() % 7) as usize])
                .collect();
            s.extend((0..rest_len).map(|_| alphabet[(next() % alphabet.len() as u64) as usize]));
            assert_eq!(NFD.normalize(&s).unwrap(), nfd.normalize(&s), "NFD {s:?}");
            assert_eq!(
                NFKD.normalize(&s).unwrap(),
                nfkd.normalize(&s),
                "NFKD {s:?}"
            );
            assert_eq!(NFC.normalize(&s).unwrap(), nfc.normalize(&s), "NFC {s:?}");
            assert_eq!(
                NFKC.normalize(&s).unwrap(),
                nfkc.normalize(&s),
                "NFKC {s:?}"
            );
        }
        // The last ASCII char composes with the mark after it.
        assert_eq!(NFC.normalize("abce\u{301}").unwrap(), "abc\u{e9}");
        // A long ASCII prefix crossing 64-byte blocks, then a change.
        let long = "x".repeat(130) + "e\u{301}";
        assert_eq!(NFC.normalize(&long).unwrap(), "x".repeat(130) + "\u{e9}");
        // Non-ASCII but already normalized: still borrowed.
        let already = "x".repeat(70) + "\u{e9}";
        assert!(matches!(NFC.normalize(&already).unwrap(), Cow::Borrowed(_)));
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
