use std::borrow::Cow;
use std::sync::OnceLock;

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
    /// [`Self::transform`] of the non-ASCII BMP characters, worked out a page of [`PAGE`]
    /// characters at a time, the first time one of them is looked up: [`Self::transform_bmp`].
    bmp: Box<[OnceLock<Box<BmpPage>>]>,
}

/// Characters per page of [`CharsMap::bmp`].
const PAGE: usize = 64;

/// [`CharsMap::transform`] of each character of one page, as a range of `normalized`.
type BmpPage = [Option<(u32, u32)>; PAGE];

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
            bmp: (0..0x10000 / PAGE).map(|_| OnceLock::new()).collect(),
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

    /// [`Self::transform`] of the single non-ASCII BMP character `c`.
    #[inline]
    fn transform_bmp(&self, c: char) -> Option<&str> {
        let code = c as usize;
        debug_assert!((0x80..0x10000).contains(&code));
        let page = self.bmp[code / PAGE].get_or_init(|| {
            let base = self.normalized.as_ptr() as usize;
            let first = code / PAGE * PAGE;
            Box::new(std::array::from_fn(|i| {
                // Surrogates are not characters: their slots are never read.
                let c = char::from_u32((first + i) as u32)?;
                let found = self.transform(c.encode_utf8(&mut [0; 4]))?;
                let start = found.as_ptr() as usize - base;
                Some((start as u32, (start + found.len()) as u32))
            }))
        });
        let (start, end) = page[code % PAGE]?;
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

/// Whether `c` is one of the characters between any two of which UAX #29 always puts a grapheme
/// boundary, whatever comes before or after them.
///
/// Those are the characters of `Grapheme_Cluster_Break` *Other*. Every rule that forbids a break
/// needs another class on one side of it: `Extend`, `ZWJ` and `SpacingMark` after (GB9, GB9a),
/// `Prepend` before (GB9b), the Hangul jamo and syllables (GB6-GB8), a pair of regional
/// indicators (GB12, GB13), a `ZWJ` before an emoji (GB11), a virama before a consonant (GB9c,
/// whose virama is `Extend`). `unicode_segmentation` keeps the property to itself, so it is
/// read off the segmenter: `c` must break from `a` on both sides and from itself, keep a following
/// combining mark (which `Control`, `CR` and `LF` do not), and break after an emoji `ZWJ` (which
/// an emoji does not). That is *Other*, the `LV` and `LVT` syllables and no other class, and two
/// syllables or a syllable and an *Other* always break too: the rules that join a syllable need a
/// jamo, which breaks from itself.
///
/// Answered for the BMP, a character at a time the first time it is asked about (probing costs a
/// few thousand instructions, and a page of CJK ideographs is mostly characters a text never
/// uses), and remembered for the process in two bits a character: known, and the answer. The
/// answer depends on the character alone, so threads racing to fill a slot store the same bits.
fn always_breaks(c: char) -> bool {
    use std::sync::atomic::{AtomicU64, Ordering};
    const KNOWN: u64 = 0b01;
    const BREAKS: u64 = 0b10;
    static SLOTS: [AtomicU64; 0x10000 / 32] = [const { AtomicU64::new(0) }; 0x10000 / 32];
    let code = c as usize;
    let Some(slot) = SLOTS.get(code / 32) else {
        return false;
    };
    let shift = code % 32 * 2;
    let bits = slot.load(Ordering::Relaxed) >> shift;
    if bits & KNOWN != 0 {
        return bits & BREAKS != 0;
    }
    let breaks = probe_always_breaks(c);
    slot.fetch_or(
        (KNOWN | if breaks { BREAKS } else { 0 }) << shift,
        Ordering::Relaxed,
    );
    breaks
}

/// [`always_breaks`], read off the segmenter. One string holds the four probes: `a c a`, `c c`,
/// `c` and a combining mark, and an emoji `ZWJ` before `c`, each starting where the one before
/// ends, or at a boundary the rules give whatever `c` is (an emoji after a mark).
#[cold]
fn probe_always_breaks(c: char) -> bool {
    let mut buf = [0; 4];
    let c = &*c.encode_utf8(&mut buf);
    let mut probe = String::new();
    let mut starts = [0; 8];
    for (start, part) in
        starts
            .iter_mut()
            .zip(["a", c, "a", c, c, "\u{301}", "\u{1F600}\u{200D}", c])
    {
        *start = probe.len();
        probe.push_str(part);
    }
    // The graphemes *Other* gives: `a|c|a|c|c◌́|😀‍|c`.
    let expected = [
        starts[0], starts[1], starts[2], starts[3], starts[4], starts[6], starts[7],
    ];
    probe.grapheme_indices(true).map(|(at, _)| at).eq(expected)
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
    /// Whether the map leaves every printable ASCII character (`' '..='~'`) as it is, which
    /// lets [`Normalize::normalize`](pipeline::Normalize::normalize) step over runs of them a
    /// block at a time.
    printable_ascii_kept: bool,
}

/// How many printable ASCII bytes the normalize loop steps over at once. Sixteen bytes are one
/// vector compare.
const ASCII_BLOCK: usize = 16;

impl PrecompiledNormalizer {
    /// Parse a charsmap and keep it, which is what a reader does.
    pub fn from_charsmap(charsmap: &[u8]) -> Result<Self> {
        let parsed = CharsMap::parse(charsmap)?;
        let printable_ascii_kept = (b' '..=b'~').all(|byte| parsed.transform_ascii(byte).is_none());
        Ok(Self {
            parsed,
            charsmap: Some(charsmap.into()),
            printable_ascii_kept,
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
    /// Segmenting into graphemes is the expensive part, and most of it can be skipped. Between two
    /// ASCII characters there is always a grapheme boundary, except inside `\r\n` (UAX #29: every
    /// other rule that forbids a break needs a non-ASCII character on one side), and between two
    /// characters of [`always_breaks`] there is one too. So the input is cut at those guaranteed
    /// boundaries. A piece of one character is a grapheme of one character, answered from a
    /// table; only longer pieces are segmented, and segmenting such a piece on its own gives what
    /// segmenting the whole input would, since both of its ends are boundaries and no rule looks
    /// back across one.
    fn normalize<'a>(&self, input: &'a str) -> Result<Cow<'a, str>> {
        let map = &self.parsed;
        let bytes = input.as_bytes();
        let mut edits = Edits::new(input);

        // Printable ASCII and the space are `Grapheme_Cluster_Break` *Other*, like the characters
        // of `always_breaks`.
        let ascii_breaks = |byte: u8| (b' '..=b'~').contains(&byte);
        let char_breaks = |at: usize| {
            input[at..]
                .chars()
                .next()
                .is_some_and(|c| (c as u32) < 0x10000 && always_breaks(c))
        };
        // Whether the last non-ASCII character the loop has looked at is one of those: when a
        // non-ASCII byte comes right before `end`, it is the character that ends there.
        let mut last_breaks = !bytes.first().is_some_and(u8::is_ascii) && char_breaks(0);
        let mut start = 0;
        let mut end = 0;
        while end < bytes.len() {
            end += 1;
            if end < bytes.len() {
                let (before, after) = (bytes[end - 1], bytes[end]);
                let boundary = if after.is_ascii() {
                    if before.is_ascii() {
                        !(before == b'\r' && after == b'\n')
                    } else {
                        last_breaks && ascii_breaks(after)
                    }
                } else if input.is_char_boundary(end) {
                    let before_breaks = if before.is_ascii() {
                        ascii_breaks(before)
                    } else {
                        last_breaks
                    };
                    last_breaks = char_breaks(end);
                    before_breaks && last_breaks
                } else {
                    // Inside a character.
                    false
                };
                if !boundary {
                    continue;
                }
            }
            if end - start == 1 {
                // A one-byte piece is one ASCII character: non-ASCII characters are longer.
                if let Some(replacement) = map.transform_ascii(bytes[start]) {
                    edits.replace(start, end, replacement);
                }
                start = end;
                // ASCII tends to follow ASCII. A block of printable ASCII is that many one-byte
                // pieces: there is a boundary between any two of them (no `\r` among them), and
                // none is replaced. So the loop goes straight to the block's last byte, as if it had
                // emitted the pieces before it, and decides as usual whether a boundary follows
                // that byte. Only tried here, after an ASCII piece, so that text in other scripts
                // pays one compare per space rather than one per character.
                if self.printable_ascii_kept
                    && let Some(block) = bytes.get(start..start + ASCII_BLOCK)
                    && ascii_breaks(block[0])
                    && block
                        .iter()
                        .fold(true, |all, &byte| all & ascii_breaks(byte))
                {
                    start += ASCII_BLOCK - 1;
                    end = start;
                }
            } else {
                self.normalize_piece(&input[start..end], start, &mut edits);
                start = end;
            }
        }
        Ok(edits.finish())
    }
}

impl PrecompiledNormalizer {
    /// One piece between two guaranteed boundaries, longer than a byte, which starts at `offset`
    /// in the input. A piece of one character is one grapheme of one character, answered from
    /// the map's table.
    fn normalize_piece(&self, piece: &str, offset: usize, edits: &mut Edits) {
        let map = &self.parsed;
        let mut chars = piece.chars();
        if let (Some(c), None) = (chars.next(), chars.next())
            && (c as u32) < 0x10000
        {
            if let Some(replacement) = map.transform_bmp(c) {
                edits.replace(offset, offset + piece.len(), replacement);
            }
            return;
        }
        normalize_graphemes(map, piece, offset, edits);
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

    /// The characters `always_breaks` picks out must break from one another whatever comes before
    /// the first and after the second: every BMP character of them against representatives of the
    /// classes it can meet (Other, the Hangul syllables, emoji, an Indic consonant a virama can join),
    /// after each kind of character that can join what follows it, and a random sample of pairs.
    #[test]
    fn always_breaks_characters_break_from_one_another() {
        use rand::{RngExt, SeedableRng};

        let breaking: Vec<char> = (0x80..0x10000u32)
            .filter_map(char::from_u32)
            .filter(|&c| always_breaks(c))
            .collect();
        assert!(breaking.len() > 40_000, "{}", breaking.len());
        // (Not `©`, an emoji: an emoji `ZWJ` before it joins it.)
        for c in ['a', ' ', 'Ж', '中', '가', '각', 'क', 'ก', 'ア', 'ﾀ'] {
            assert!(c.is_ascii() || always_breaks(c), "{c:?}");
        }
        // Not *Other*: these join their neighbours, or are controls (and `©`, an emoji, is left out).
        for c in [
            '©', '\u{301}', '\u{200d}', '\u{93e}', '\u{600}', '\u{1100}', '\u{1161}', '\u{11a8}',
            '\u{85}', '\u{e33}', '\u{94d}',
        ] {
            assert!(!always_breaks(c), "{c:?}");
        }
        let befores = [
            "",
            "a",
            "\u{301}",
            "\u{200d}",
            "\u{1F600}\u{200d}",
            "क\u{94d}",
            "\u{1F1EB}",
            "\u{600}",
            "\u{1100}",
            "\u{1161}",
            "\r",
        ];
        let afters = ["", "a", "\u{301}", "\u{93e}", "\u{1161}", "\u{11a8}"];
        let partners = ['a', 'Ж', '中', '가', '각', '©', 'क', 'ก', '\u{a0}'];
        let mut input = String::new();
        let mut check = |first: char, second: char, before: &str, after: &str| {
            input.clear();
            input.push_str(before);
            input.push(first);
            let at = input.len();
            input.push(second);
            input.push_str(after);
            assert!(
                input.grapheme_indices(true).any(|(i, _)| i == at),
                "no break in {input:?} at {at}"
            );
        };
        for &c in &breaking {
            for &p in &partners {
                for before in befores {
                    check(c, p, before, "");
                    check(p, c, before, "");
                }
                for after in afters {
                    check(c, p, "", after);
                    check(p, c, "", after);
                }
            }
        }
        let mut rng = rand::rngs::StdRng::seed_from_u64(29);
        for _ in 0..300_000 {
            let first = breaking[rng.random_range(0..breaking.len())];
            let second = breaking[rng.random_range(0..breaking.len())];
            let before = befores[rng.random_range(0..befores.len())];
            let after = afters[rng.random_range(0..afters.len())];
            check(first, second, before, after);
        }
    }

    /// Every BMP character, alone and among neighbours that a grapheme can join it to or that the
    /// map rewrites, normalized with the guaranteed-boundary cuts and the per-character table
    /// against the uncut grapheme walk.
    #[test]
    fn normalize_matches_the_grapheme_walk_on_the_whole_bmp() {
        use crate::pipeline::Normalize;

        let Some(charsmap) = real_charsmap() else {
            eprintln!("skipped: run `make data` for the albert fixture");
            return;
        };
        let ours = PrecompiledNormalizer::from_charsmap(&charsmap).unwrap();
        let mut input = String::new();
        for c in (0x80..0x10000u32).filter_map(char::from_u32) {
            for (before, after) in [
                ("", ""),
                ("a", "b"),
                ("", "\u{301}"),
                ("Ａ", "ﬁ"),
                ("x\u{94d}", "\u{93e}"),
                ("\u{1F600}\u{200d}", "\r\n"),
                ("\u{1100}", "\u{1161}"),
            ] {
                input.clear();
                input.push_str(before);
                input.push(c);
                input.push(c);
                input.push_str(after);
                let mut edits = Edits::new(&input);
                normalize_graphemes(&ours.parsed, &input, 0, &mut edits);
                assert_eq!(ours.normalize(&input).unwrap(), edits.finish(), "{input:?}");
            }
        }
    }

    /// The printable-ASCII block skip, on random strings: runs of printable ASCII of every length
    /// around `\r\n`, controls, combining marks, joiners, Hangul jamo and characters the map
    /// rewrites, so blocks start and end at every kind of neighbour. Checked against the uncut
    /// grapheme walk.
    #[test]
    fn ascii_blocks_match_the_grapheme_walk() {
        use crate::pipeline::Normalize;
        use rand::{RngExt, SeedableRng};

        let Some(charsmap) = real_charsmap() else {
            eprintln!("skipped: run `make data` for the albert fixture");
            return;
        };
        let ours = PrecompiledNormalizer::from_charsmap(&charsmap).unwrap();
        // Otherwise this would test nothing new.
        assert!(ours.printable_ascii_kept);
        let others = [
            "\r",
            "\n",
            "\r\n",
            "\t",
            "\u{0}",
            "\u{7f}",
            "\u{301}",
            "\u{200d}",
            "\u{1F600}",
            "\u{1100}",
            "\u{1161}",
            "Ａ",
            "ﬁ",
            "é",
            "東",
            "\u{94d}",
            "\u{93e}",
            "\u{a0}",
        ];
        let mut rng = rand::rngs::StdRng::seed_from_u64(31);
        let mut input = String::new();
        for _ in 0..20_000 {
            input.clear();
            for _ in 0..rng.random_range(1..6) {
                for _ in 0..rng.random_range(0..40) {
                    input.push(rng.random_range(b' '..=b'~') as char);
                }
                input.push_str(others[rng.random_range(0..others.len())]);
            }
            for _ in 0..rng.random_range(0..40) {
                input.push(rng.random_range(b' '..=b'~') as char);
            }
            let mut edits = Edits::new(&input);
            normalize_graphemes(&ours.parsed, &input, 0, &mut edits);
            assert_eq!(ours.normalize(&input).unwrap(), edits.finish(), "{input:?}");
        }
    }

    #[test]
    fn rejects_a_truncated_charsmap() {
        assert!(CharsMap::parse(&[]).is_err());
        assert!(CharsMap::parse(&[8, 0, 0, 0, 1, 2]).is_err());
    }
}
