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
    /// [`Self::transform`] of every single ASCII character, as a range of `normalized`, so the
    /// common case of running text is a table read instead of a trie walk.
    /// Boxed: inline, it would make every `Normalizer` variant 1.5 KB.
    ascii: Box<[Option<(u32, u32)>; 128]>,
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
        let mut map = Self {
            trie,
            normalized: normalized.into(),
            ascii: Box::new([None; 128]),
        };
        let base = map.normalized.as_ptr() as usize;
        let ascii: [Option<(u32, u32)>; 128] = std::array::from_fn(|byte| {
            let key = [byte as u8];
            let found = map.transform(std::str::from_utf8(&key).unwrap())?;
            let start = found.as_ptr() as usize - base;
            Some((start as u32, (start + found.len()) as u32))
        });
        *map.ascii = ascii;
        Ok(map)
    }

    /// [`Self::transform`] of the single ASCII character `byte`.
    #[inline(always)]
    fn transform_ascii(&self, byte: u8) -> Option<&str> {
        let (start, end) = self.ascii[byte as usize]?;
        // In bounds and on character boundaries: it was sliced out of `normalized` at parse.
        self.normalized.get(start as usize..end as usize)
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
    /// Each grapheme shorter than 6 bytes is looked up whole; failing that, each of its characters
    /// is looked up on its own. A replaced piece is swapped for its replacement, everything else is
    /// kept, and the input comes back borrowed when nothing was replaced.
    ///
    /// Segmenting into graphemes is the expensive part, and most of it can be skipped: between two
    /// ASCII characters there is always a grapheme boundary, except inside `\r\n` (UAX #29: every
    /// other rule that forbids a break needs a non-ASCII character on one side). So the input is cut
    /// at those guaranteed boundaries. A one-byte piece is a single ASCII grapheme, answered from a
    /// table; only the pieces with a non-ASCII character (or a `\r\n`) are segmented, and
    /// segmenting such a piece on its own gives what segmenting the whole input would, since both
    /// of its ends are boundaries and no rule looks back across an ASCII character.
    fn normalize<'a>(&self, input: &'a str) -> Result<Cow<'a, str>> {
        let map = &self.parsed;
        let bytes = input.as_bytes();
        let mut edits = Edits::new(input);

        let guaranteed_boundary = |i: usize| {
            let (before, after) = (bytes[i - 1], bytes[i]);
            before.is_ascii() && after.is_ascii() && !(before == b'\r' && after == b'\n')
        };
        let mut start = 0;
        for end in 1..=bytes.len() {
            if end < bytes.len() && !guaranteed_boundary(end) {
                continue;
            }
            if end - start == 1 {
                // A one-byte piece is one ASCII character: non-ASCII characters are longer.
                if let Some(replacement) = map.transform_ascii(bytes[start]) {
                    edits.replace(start, end, replacement);
                }
            } else {
                normalize_graphemes(map, &input[start..end], start, &mut edits);
            }
            start = end;
        }
        Ok(edits.finish())
    }
}

/// The grapheme-by-grapheme walk, over `piece`, which starts at `offset` in the input.
fn normalize_graphemes(map: &CharsMap, piece: &str, offset: usize, edits: &mut Edits) {
    for (g_idx, grapheme) in piece.grapheme_indices(true) {
        let at = offset + g_idx;
        if grapheme.len() < 6 {
            if let Some(replacement) = map.transform(grapheme) {
                edits.replace(at, at + grapheme.len(), replacement);
                continue;
            }
            // A one-character grapheme was just looked up as that character.
            if grapheme.chars().nth(1).is_none() {
                continue;
            }
        }
        for (c_idx, character) in grapheme.char_indices() {
            let len = character.len_utf8();
            if let Some(replacement) = map.transform(&grapheme[c_idx..c_idx + len]) {
                edits.replace(at + c_idx, at + c_idx + len, replacement);
            }
        }
    }
}

/// The output, built lazily: nothing is copied until the first replacement, and the unchanged
/// text between replacements is copied a run at a time.
struct Edits<'a> {
    input: &'a str,
    output: Option<String>,
    /// How much of `input` is accounted for in `output`.
    copied: usize,
}

impl<'a> Edits<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            input,
            output: None,
            copied: 0,
        }
    }

    /// `input[start..end]` becomes `replacement`. Calls come in input order.
    #[inline]
    fn replace(&mut self, start: usize, end: usize, replacement: &str) {
        let output = self
            .output
            .get_or_insert_with(|| String::with_capacity(self.input.len()));
        output.push_str(&self.input[self.copied..start]);
        output.push_str(replacement);
        self.copied = end;
    }

    fn finish(self) -> Cow<'a, str> {
        match self.output {
            None => Cow::Borrowed(self.input),
            Some(mut output) => {
                output.push_str(&self.input[self.copied..]);
                Cow::Owned(output)
            }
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

    /// The normalizer as it was written against `spm_precompiled`, kept as the oracle.
    fn reference_normalize(map: &spm_precompiled::Precompiled, input: &str) -> String {
        let mut transformed: Option<String> = None;
        for (g_idx, grapheme) in input.grapheme_indices(true) {
            if grapheme.len() < 6
                && let Some(replacement) = map.transform(grapheme)
            {
                let string = transformed.get_or_insert_with(|| input[..g_idx].to_string());
                string.push_str(replacement);
                continue;
            }
            for (c_idx, character) in grapheme.char_indices() {
                if let Some(replacement) =
                    map.transform(&grapheme[c_idx..c_idx + character.len_utf8()])
                {
                    let string =
                        transformed.get_or_insert_with(|| input[..g_idx + c_idx].to_string());
                    string.push_str(replacement);
                } else if let Some(transformed) = transformed.as_mut() {
                    transformed.push(character);
                }
            }
        }
        transformed.unwrap_or_else(|| input.to_string())
    }

    #[test]
    fn normalize_matches_the_grapheme_walk() {
        use crate::pipeline::Normalize;
        use rand::{RngExt, SeedableRng};

        let Some(charsmap) = real_charsmap() else {
            eprintln!("skipped: run `make data` for the albert fixture");
            return;
        };
        let ours = PrecompiledNormalizer::from_charsmap(&charsmap).unwrap();
        let theirs = spm_precompiled::Precompiled::from(&charsmap).unwrap();
        let check = |input: &str| {
            assert_eq!(
                ours.normalize(input).unwrap(),
                reference_normalize(&theirs, input),
                "{input:?}"
            );
        };

        for input in [
            "",
            "a",
            "Hello, world!",
            "\r\n",
            "a\r\nb\r\r\n\n",
            "\u{0600}1\u{0600}a",             // Prepend + ASCII is one grapheme
            "e\u{0301}a\u{0301}\u{0308}x",    // ASCII + combining marks
            "ﬁ ﬂ ＡＢＣ １２３ ｶﾀｶﾅ",         // compatibility forms the map rewrites
            "👨\u{200d}👩\u{200d}👧 a 🇫🇷🇩🇪x", // ZWJ sequence, regional indicators
            "한국어 텍스트",
            "x\u{0}y\u{1}\u{7f}",
            "\t \u{a0}\u{3000}\u{feff}z",
        ] {
            check(input);
        }

        // Random strings over a pool that mixes every class the fast path has to get right.
        let pool: Vec<char> = "ab Z1.,\r\n\t\u{0}\u{7f}\u{0301}\u{0308}\u{0600}\u{200d}\u{a0}\u{3000}é한ﬁＡ１ｶﾞ👩🇫🇷\u{0915}\u{094d}\u{0937}\u{093f}"
            .chars()
            .collect();
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        for _ in 0..20_000 {
            let len = rng.random_range(0..12);
            let input: String = (0..len)
                .map(|_| pool[rng.random_range(0..pool.len())])
                .collect();
            check(&input);
        }
    }

    #[test]
    fn rejects_a_truncated_charsmap() {
        assert!(CharsMap::parse(&[]).is_err());
        assert!(CharsMap::parse(&[8, 0, 0, 0, 1, 2]).is_err());
    }
}
