use std::borrow::Cow;

use crate::pipeline;
use crate::tokenizer::Result;
use unicode_segmentation::UnicodeSegmentation;

/// SentencePiece's `precompiled_charsmap`: a double-array trie from a UTF-8 key (a character, or
/// a whole grapheme) to an offset into a blob of NUL-terminated replacement strings.
///
/// Read here rather than through `spm_precompiled`, whose lookup collects *every* prefix match
/// into a fresh `Vec` and then uses only the first -- one allocation per character that has a
/// mapping, on every encode. [`Self::transform`] stops at the first leaf instead, which is the
/// match that was used, so the answer is the same and the walk allocates nothing. The layout and
/// the bit tricks below are SentencePiece's `darts_clone` double array, unchanged.
#[derive(Debug, Clone)]
struct CharsMap {
    /// The double-array units.
    trie: Box<[u32]>,
    /// The replacement strings, each ending in a NUL (or at the end of the blob).
    normalized: Box<str>,
}

impl CharsMap {
    /// `[trie size in bytes: u32 LE][trie units: u32 LE...][replacement strings]`.
    fn parse(charsmap: &[u8]) -> Result<Self> {
        let malformed = || -> crate::Error { "Cannot parse precompiled_charsmap".into() };
        let (size, rest) = charsmap.split_first_chunk::<4>().ok_or_else(malformed)?;
        let units = (u32::from_le_bytes(*size) / 4) as usize;
        let (trie, normalized) = rest.split_at_checked(units * 4).ok_or_else(malformed)?;
        let trie = trie
            .chunks_exact(4)
            .map(|unit| u32::from_le_bytes(unit.try_into().unwrap()))
            .collect();
        let normalized = std::str::from_utf8(normalized)
            .map_err(|_| -> crate::Error { "Cannot parse precompiled_charsmap".into() })?;
        Ok(Self {
            trie,
            normalized: normalized.into(),
        })
    }

    #[inline]
    fn unit(&self, pos: usize) -> Option<usize> {
        self.trie.get(pos).map(|&unit| unit as usize)
    }

    /// The value of the shortest entry that is a prefix of `key`. A NUL byte ends the key.
    #[inline]
    fn first_prefix_value(&self, key: &[u8]) -> Option<usize> {
        let has_leaf = |unit: usize| (unit >> 8) & 1 == 1;
        let label = |unit: usize| unit & ((1 << 31) | 0xFF);
        let offset = |unit: usize| (unit >> 10) << ((unit & (1 << 9)) >> 6);
        let value = |unit: usize| unit & ((1 << 31) - 1);

        let mut pos = offset(self.unit(0)?);
        for &byte in key {
            if byte == 0 {
                return None;
            }
            pos ^= byte as usize;
            let unit = self.unit(pos)?;
            if label(unit) != byte as usize {
                return None;
            }
            pos ^= offset(unit);
            if has_leaf(unit) {
                return Some(value(self.unit(pos)?));
            }
        }
        None
    }

    /// The replacement for `chunk`, if the map has one.
    #[inline]
    fn transform(&self, chunk: &str) -> Option<&str> {
        let start = self.first_prefix_value(chunk.as_bytes())?;
        let rest = self.normalized.as_bytes().get(start..)?;
        let len = memchr::memchr(0, rest).unwrap_or(rest.len());
        self.normalized.get(start..start + len)
    }
}

/// The `Precompiled` normalizer, together with the `precompiled_charsmap` bytes it was parsed from.
///
/// The bytes are kept because they are this normalizer's whole configuration: a writer needs them
/// to put it back out. Only a config that has a `Precompiled` pays for the copy.
///
/// [`charsmap`](Self::charsmap) is an `Option` so that a producer without the bytes to hand could
/// record `None`, and a writer would then report that rather than invent a blob. `from_charsmap` is
/// the only constructor, so today it is always `Some`.
#[derive(Debug, Clone)]
pub struct PrecompiledNormalizer {
    parsed: CharsMap,
    charsmap: Option<Box<[u8]>>,
}

impl PrecompiledNormalizer {
    /// Parse a charsmap and keep it, which is what a reader does.
    pub fn from_charsmap(charsmap: &[u8]) -> Result<Self> {
        Ok(Self {
            parsed: CharsMap::parse(charsmap)?,
            charsmap: Some(charsmap.into()),
        })
    }

    /// The bytes this was parsed from, when they are known.
    pub fn charsmap(&self) -> Option<&[u8]> {
        self.charsmap.as_deref()
    }
}

impl pipeline::Normalize for PrecompiledNormalizer {
    fn normalize<'a>(&self, input: &'a str) -> Result<Cow<'a, str>> {
        let map = &self.parsed;
        let mut transformed: Option<String> = None;
        for (g_idx, grapheme) in input.grapheme_indices(true) {
            if grapheme.len() < 6
                && let Some(replacement) = map.transform(grapheme)
            {
                let string = transformed.get_or_insert_with(|| {
                    let mut s = String::with_capacity(input.len());
                    s.push_str(&input[..g_idx]);
                    s
                });
                string.push_str(replacement);
                continue;
            }
            for (c_idx, character) in grapheme.char_indices() {
                if let Some(replacement) =
                    map.transform(&grapheme[c_idx..c_idx + character.len_utf8()])
                {
                    let string = transformed.get_or_insert_with(|| {
                        let mut s = String::with_capacity(input.len());
                        s.push_str(&input[..g_idx + c_idx]);
                        s
                    });
                    string.push_str(replacement);
                } else if let Some(transformed) = transformed.as_mut() {
                    transformed.push(character);
                }
            }
        }
        if let Some(string) = transformed {
            Ok(Cow::Owned(string))
        } else {
            Ok(Cow::Borrowed(input))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::Engine as _;

    /// The charsmap t5, albert and xlm-roberta ship, out of a fixture `make data` fetches.
    fn real_charsmap() -> Option<Vec<u8>> {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../data/albert-base-v1-tokenizer.json"
        );
        let json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(path).ok()?).ok()?;
        let normalizers = json["normalizer"]["normalizers"].as_array()?;
        let b64 = normalizers.iter().find(|n| n["type"] == "Precompiled")?["precompiled_charsmap"]
            .as_str()?;
        Some(
            base64::engine::general_purpose::STANDARD
                .decode(b64)
                .unwrap(),
        )
    }

    /// Every character, and every character followed by a combining mark or a second character
    /// the map knows, must transform exactly as `spm_precompiled` does.
    #[test]
    fn transform_matches_spm_precompiled() {
        let Some(charsmap) = real_charsmap() else {
            eprintln!("skipped: run `make data` for the albert fixture");
            return;
        };
        let ours = CharsMap::parse(&charsmap).unwrap();
        let theirs = spm_precompiled::Precompiled::from(&charsmap).unwrap();

        let chars: Vec<char> = (0..=0x10FFFFu32).filter_map(char::from_u32).collect();
        let mut buf = String::new();
        for &c in &chars {
            buf.clear();
            buf.push(c);
            assert_eq!(ours.transform(&buf), theirs.transform(&buf), "{c:?}");
        }
        let seconds: Vec<char> = chars
            .iter()
            .copied()
            .filter(|&c| {
                ('\u{300}'..='\u{36F}').contains(&c) || ours.transform(&c.to_string()).is_some()
            })
            .collect();
        for &first in chars
            .iter()
            .filter(|&&c| ours.transform(&c.to_string()).is_some() || c.is_ascii_alphabetic())
        {
            for &second in &seconds {
                buf.clear();
                buf.push(first);
                buf.push(second);
                assert_eq!(ours.transform(&buf), theirs.transform(&buf), "{buf:?}");
            }
        }
    }

    #[test]
    fn rejects_a_truncated_charsmap() {
        assert!(CharsMap::parse(&[]).is_err());
        assert!(CharsMap::parse(&[8, 0, 0, 0, 1, 2]).is_err());
    }
}
