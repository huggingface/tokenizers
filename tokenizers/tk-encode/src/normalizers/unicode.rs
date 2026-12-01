use std::borrow::Cow;

use crate::pipeline;
use crate::tokenizer::Result;

use unicode_normalization::{
    IsNormalized, UnicodeNormalization, is_nfc_quick, is_nfd_quick, is_nfkc_quick, is_nfkd_quick,
};

#[derive(Default, Copy, Clone, Debug)]
pub struct NFD;
impl pipeline::Normalize for NFD {
    fn normalize<'a>(&self, input: &'a str, _offset: usize) -> Result<Cow<'a, str>> {
        if let IsNormalized::Yes = is_nfd_quick(input.chars()) {
            Ok(input.into())
        } else {
            Ok(Cow::Owned(input.nfd().collect()))
        }
    }
}

#[derive(Default, Copy, Clone, Debug)]
pub struct NFKD;
impl pipeline::Normalize for NFKD {
    fn normalize<'a>(&self, input: &'a str, _offset: usize) -> Result<Cow<'a, str>> {
        if let IsNormalized::Yes = is_nfkd_quick(input.chars()) {
            Ok(input.into())
        } else {
            Ok(Cow::Owned(input.nfkd().collect()))
        }
    }
}

#[derive(Default, Copy, Clone, Debug)]
pub struct NFC;
impl pipeline::Normalize for NFC {
    fn normalize<'a>(&self, input: &'a str, _offset: usize) -> Result<Cow<'a, str>> {
        if let IsNormalized::Yes = is_nfc_quick(input.chars()) {
            Ok(input.into())
        } else {
            Ok(Cow::Owned(input.nfc().collect()))
        }
    }
}

#[derive(Default, Copy, Clone, Debug)]
pub struct NFKC;
impl pipeline::Normalize for NFKC {
    fn normalize<'a>(&self, input: &'a str, _offset: usize) -> Result<Cow<'a, str>> {
        if let IsNormalized::Yes = is_nfkc_quick(input.chars()) {
            Ok(input.into())
        } else {
            Ok(Cow::Owned(input.nfkc().collect()))
        }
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
    fn normalize<'a>(&self, input: &'a str, _offset: usize) -> Result<Cow<'a, str>> {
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

/// U+FF5E FULLWIDTH TILDE, which SentencePiece's `nmt_nfkc` rule leaves alone.
const FULLWIDTH_TILDE: char = '\u{ff5e}';

/// SentencePiece's `nmt_nfkc` normalization: [`Nmt`], then [`NFKC`] on everything except U+FF5E
/// FULLWIDTH TILDE.
///
/// SentencePiece keeps U+FF5E because Japanese text uses it as a wave dash, where NFKC would turn
/// it into an ASCII `~`.
#[derive(Default, Copy, Clone, Debug)]
pub struct SentencePieceNormalizer;

impl pipeline::Normalize for SentencePieceNormalizer {
    fn normalize<'a>(&self, input: &'a str, offset: usize) -> Result<Cow<'a, str>> {
        let nmt = Nmt.normalize(input, offset)?;
        if !nmt.contains(FULLWIDTH_TILDE) {
            return Ok(match NFKC.normalize(&nmt, offset)? {
                Cow::Borrowed(_) => nmt,
                Cow::Owned(normalized) => Cow::Owned(normalized),
            });
        }
        // NFKC turns U+FF5E into `~`, which composes with nothing on either side. So NFKC of
        // the text is NFKC of each piece between the tildes.
        let pieces = nmt.split(FULLWIDTH_TILDE);
        if pieces
            .clone()
            .all(|piece| matches!(is_nfkc_quick(piece.chars()), IsNormalized::Yes))
        {
            return Ok(nmt);
        }
        let mut normalized = String::with_capacity(nmt.len());
        for (i, piece) in pieces.enumerate() {
            if i > 0 {
                normalized.push(FULLWIDTH_TILDE);
            }
            normalized.push_str(&NFKC.normalize(piece, offset)?);
        }
        Ok(Cow::Owned(normalized))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
                &*pipeline::Normalize::normalize(&NFD, input, 0).unwrap(),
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
                &*pipeline::Normalize::normalize(&NFKD, input, 0).unwrap(),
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
                &*pipeline::Normalize::normalize(&NFC, input, 0).unwrap(),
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
                &*pipeline::Normalize::normalize(&NFKC, input, 0).unwrap(),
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
                &*pipeline::Normalize::normalize(&n, input, 0).unwrap(),
                expected,
                "input={input:?}"
            );
        }
    }

    #[test]
    fn sentencepiece_keeps_the_fullwidth_tilde_and_applies_nmt_then_nfkc() {
        for (input, expected) in [
            ("10\u{ff5e}20", "10\u{ff5e}20"),
            ("\u{ff48}\u{ff49}\t\u{ff5e}", "hi \u{ff5e}"),
            ("e\u{301}\u{ff5e}e\u{301}", "\u{e9}\u{ff5e}\u{e9}"),
            ("c\u{7}d", "cd"),
            ("abc", "abc"),
        ] {
            assert_eq!(
                &*pipeline::Normalize::normalize(&SentencePieceNormalizer, input, 0).unwrap(),
                expected,
                "input={input:?}"
            );
        }
    }

    #[test]
    fn sentencepiece_borrows_text_it_does_not_change() {
        for input in ["10\u{ff5e}20", "\u{ff5e}", "abc", "\u{e9}\u{ff5e}\u{e9}"] {
            let normalized =
                pipeline::Normalize::normalize(&SentencePieceNormalizer, input, 0).unwrap();
            assert!(
                matches!(normalized, Cow::Borrowed(_)),
                "input={input:?} was copied"
            );
        }
    }

    /// Normalizing the text between the tildes one piece at a time must give what NFKC gives
    /// for the whole text. U+E000 has no decomposition, so it holds the tildes' places.
    #[test]
    fn sentencepiece_split_at_the_tilde_matches_whole_text_nfkc() {
        const ALPHABET: [char; 10] = [
            '\u{ff5e}', 'e', '\u{301}', '\u{323}', '\u{307}', '\u{ff76}', '\u{ff9e}', '\u{3099}',
            '\u{1100}', '\u{1161}',
        ];
        let mut texts = vec![String::new()];
        for _ in 0..4 {
            let longer: Vec<String> = texts
                .iter()
                .flat_map(|text| ALPHABET.map(|c| format!("{text}{c}")))
                .collect();
            texts.extend(longer);
        }
        for text in &texts {
            let expected: String = text
                .replace('\u{ff5e}', "\u{e000}")
                .nfkc()
                .collect::<String>()
                .replace('\u{e000}', "\u{ff5e}");
            assert_eq!(
                &*pipeline::Normalize::normalize(&SentencePieceNormalizer, text, 0).unwrap(),
                expected,
                "input={text:?}"
            );
        }
    }
}
