//! The runs no other fast path takes: non-Latin, non-CJK scripts, marks and the rest

use std::sync::LazyLock;

use icu_normalizer::properties::{
    CanonicalCombiningClassMapBorrowed, CanonicalDecompositionBorrowed, Decomposed,
};

use super::{BertNormalizer, predicates};

impl BertNormalizer {
    /// [`Self::push_char_by_char`] with the steps fused per char, and no streaming NFD. NFD's
    /// canonical reordering is a stable sort of each run of non-starters, which commutes with
    /// dropping the `Mn`: the order only matters if a run holds a kept non-starter, and then
    /// `text` goes through the chain instead.
    pub(super) fn push_other(&self, text: &str, out: &mut String) {
        let start = out.len();
        let strip = self.strips_accents();
        let decompositions = CanonicalDecompositionBorrowed::new();
        let classes = CanonicalCombiningClassMapBorrowed::new();
        let table = &STRIPPED[usize::from(self.lowercase)];
        for c in text.chars() {
            // Dropped wherever NFD reorders them
            if strip && predicates::is_dropped_mark(c) {
                continue;
            }
            let Some(c) = self.clean(c) else { continue };
            let pad = self.handle_chinese_chars && predicates::is_chinese_char(c);
            if pad {
                out.push(' ');
            }
            // No table char is one clean-text changes, and none leaves a non-starter to reorder.
            if !strip {
                self.push_lowercased(c, out);
            } else if !pad && let Some(stripped) = stripped(table, c) {
                out.extend(stripped.into_iter().flatten());
            } else if !self.push_stripped(c, &decompositions, &classes, out) {
                out.truncate(start);
                self.push_char_by_char(text, out);
                return;
            }
            if pad {
                out.push(' ');
            }
        }
    }

    /// Pushes the full canonical decomposition of `c` without its Mn, lowercased; or returns
    /// `false` when it has a non-starter that is not Mn, which NFD may reorder with its neighbours.
    fn push_stripped(
        &self,
        c: char,
        decompositions: &CanonicalDecompositionBorrowed,
        classes: &CanonicalCombiningClassMapBorrowed,
        out: &mut String,
    ) -> bool {
        match decompositions.decompose(c) {
            // One lookup of the general category for the chars that are not marks, most of them.
            Decomposed::Default if !predicates::may_be_mark(c) => {
                self.push_lowercased(c, out);
                true
            }
            Decomposed::Default => {
                if predicates::is_mark_nonspacing(c) {
                    true
                } else if classes.get_u8(c) != 0 {
                    false
                } else {
                    self.push_lowercased(c, out);
                    true
                }
            }
            Decomposed::Singleton(d) => self.push_stripped(d, decompositions, classes, out),
            Decomposed::Expansion(a, b) => {
                self.push_stripped(a, decompositions, classes, out)
                    && self.push_stripped(b, decompositions, classes, out)
            }
        }
    }
}

/// The blocks [`STRIPPED`] covers: combining marks to Lao, Latin Extended Additional and Greek
/// Extended, kana, Hebrew presentation forms
const STRIPPED_BLOCKS: [(u32, u32); 4] = [
    (0x0300, 0x0EFF),
    (0x1E00, 0x1FFF),
    (0x3040, 0x30FF),
    (0xFB1D, 0xFB4F),
];

const STRIPPED_LEN: usize = {
    let (mut len, mut i) = (0, 0);
    while i < STRIPPED_BLOCKS.len() {
        len += (STRIPPED_BLOCKS[i].1 - STRIPPED_BLOCKS[i].0 + 1) as usize;
        i += 1;
    }
    len
};

/// A fixed length, so indexing within the blocks needs no bounds check
type StrippedTable = [Option<Option<char>>; STRIPPED_LEN];

/// Per `lowercase`, the output under strip-accents of each char of [`STRIPPED_BLOCKS`] whose
/// output does not depend on the text around it: `Some(None)` when it is dropped, `Some(Some(c))`
/// when it is one char. That is a char whose NFD is a starter or an `Mn`, then only `Mn`, with one
/// char of output at most, which neither clean-text nor CJK padding changes.
pub(super) static STRIPPED: LazyLock<[Box<StrippedTable>; 2]> =
    LazyLock::new(|| [false, true].map(stripped_table));

fn stripped_table(lowercase: bool) -> Box<StrippedTable> {
    let n = BertNormalizer::new(false, false, Some(true), lowercase);
    let cleaning = BertNormalizer::new(true, false, None, false);
    let decompositions = CanonicalDecompositionBorrowed::new();
    let classes = CanonicalCombiningClassMapBorrowed::new();
    let mut out = String::new();
    let mut entry = |c: char| {
        if cleaning.clean(c) != Some(c) || predicates::is_chinese_char(c) {
            return None;
        }
        out.clear();
        if !n.push_stripped(c, &decompositions, &classes, &mut out) {
            return None;
        }
        // The output, if any, is the first char of the NFD: one that leads with an `Mn` is
        // dropped whole.
        let mut lead = c;
        while let Decomposed::Singleton(d) | Decomposed::Expansion(d, _) =
            decompositions.decompose(lead)
        {
            lead = d;
        }
        let mut chars = out.chars();
        let first = chars.next();
        (predicates::is_mark_nonspacing(lead) == first.is_none() && chars.next().is_none())
            .then_some(first)
    };
    let mut table: Box<StrippedTable> = vec![None; STRIPPED_LEN].try_into().unwrap();
    let points = STRIPPED_BLOCKS.iter().flat_map(|&(lo, hi)| lo..=hi);
    for (slot, cp) in table.iter_mut().zip(points) {
        *slot = char::from_u32(cp).and_then(&mut entry);
    }
    table
}

/// The output of `c` under strip-accents, when it is fixed: from `table`, or for Hangul syllables,
/// their conjoining jamo.
pub(super) fn stripped(table: &StrippedTable, c: char) -> Option<[Option<char>; 3]> {
    let cp = c as u32;
    // Latin and CJK ideographs first: testing the blocks one by one costs Chinese text ~8%.
    if (cp < STRIPPED_BLOCKS[0].0) | (0x3100..0xAC00).contains(&cp) {
        return None;
    }
    if (0xAC00..=0xD7A3).contains(&cp) {
        let s = cp - 0xAC00;
        let jamo = |base: u32, i: u32| char::from_u32(base + i);
        let t = s % 28;
        let trailing = if t == 0 { None } else { jamo(0x11A7, t) };
        return Some([jamo(0x1100, s / 588), jamo(0x1161, s % 588 / 28), trailing]);
    }
    let mut offset = 0;
    for (lo, hi) in STRIPPED_BLOCKS {
        if (lo..=hi).contains(&cp) {
            return table[(offset + cp - lo) as usize].map(|out| [out, None, None]);
        }
        offset += hi - lo + 1;
    }
    None
}
