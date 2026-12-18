//! Latin-1 letters and Latin Extended-A, mapped through a table per config

use std::sync::LazyLock;

use super::{BertNormalizer, predicates};

impl BertNormalizer {
    pub(super) fn latin_map(&self) -> &'static LatinMap {
        &LATIN_MAPS[usize::from(self.strips_accents())][usize::from(self.lowercase)]
    }
}

/// The output of each char of U+00C0..=U+017F, at index `c - 0xC0`: one char, or two for `İ`
/// lowercased without stripping accents.
pub(super) type LatinMap = [(char, Option<char>); 0xC0];

/// A [`LatinMap`] per `[strip accents][lowercase]`; the other options do not change these chars.
/// The output for the char alone is its output within any text: they are NFD starters, and the
/// rest of their NFD is `Mn`, which strip-accents drops wherever canonical ordering moves it.
static LATIN_MAPS: LazyLock<[[LatinMap; 2]; 2]> = LazyLock::new(|| {
    let mut out = String::new();
    [false, true].map(|strip| {
        [false, true].map(|lowercase| {
            let n = BertNormalizer::new(false, false, Some(strip), lowercase);
            std::array::from_fn(|i| {
                let c = char::from_u32(0xC0 + i as u32).unwrap();
                out.clear();
                n.push_char_by_char(c.encode_utf8(&mut [0; 4]), &mut out);
                let mut chars = out.chars();
                let mapped = (chars.next().unwrap(), chars.next());
                assert!(chars.next().is_none(), "{c:?} maps to {out:?}");
                mapped
            })
        })
    })
});

/// Pushes the leading chars of `text` in U+00C0..=U+017F as `map` maps them, and returns their
/// length in bytes
pub(super) fn push_latin(text: &[u8], map: &LatinMap, out: &mut String) -> usize {
    let mut len = 0;
    while let [lead, cont, ..] = text[len..]
        && predicates::starts_latin(lead)
    {
        // The index is the code point less 0xC0, the first char lead byte 0xC3 starts.
        let (c, more) = map[usize::from(lead - 0xC3) << 6 | usize::from(cont & 0x3F)];
        out.push(c);
        if let Some(more) = more {
            out.push(more);
        }
        len += 2;
    }
    len
}
