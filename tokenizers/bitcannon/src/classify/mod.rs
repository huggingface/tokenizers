//! SIMD Unicode classification: one pass mapping every codepoint to a tiny "atom" alphabet, which
//! is what every grammar in `models/` consumes. The per-arch kernels are siblings; `atom_tables.rs`
//! is generated (`cargo run -p bitmap_gen`) and `tables.rs` is the layout it bakes into.
mod atom_tables;
mod tables;

use atom_tables::ATOM_TABLES;

/// The per-codepoint "atom" categories or "tags" that are used by the finite state machine to emit
/// spit boundaries.
///
/// Proper tags are obtained by composing `(refine << 4) | coarse`: the **low nibble** is this `Atom` (the coarse class every FSM
/// shares) and the **high nibble** is an optional *refinement* that sub-splits one coarse class for a
/// pattern that needs finer granularity — e.g. o200k needs case, so `Letter` refines to `Atom::UpperLetter`
/// (`\p{Lu}∪\p{Lt}`) / `Atom::LowerLetter` (`\p{Ll}`) / plain `Letter` (caseless `\p{Lm}\p{Lo}`). The classifier stays
/// agnostic (it just emits the table byte); a coarse consumer collapses the refinement for free —
/// [`in_mask`] masks it off, and the SIMD class path `& 0x0F`s before its 16-entry LUT — so only the FSM
/// that opted in (o200k) ever sees the high nibble. Ceiling: ≤16 coarse, ≤15 refinements
/// per class; a >16-coarse scheme would swap the 16-entry LUT for a 256-entry `tbl256` remap.
#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum Atom {
    Letter = 0,          // \p{L}
    NumWord = 1,         // Nd ∪ Nl   (numeric AND \w)
    NumOther = 2,        // No        (numeric, not \w)
    Newline = 3,         // \r \n
    Space = 4,           // 0x20 only
    WsOther = 5,         // \s ∖ {\r\n, 0x20}
    Mark = 6,            // \p{M} ∪ {ZWJ,ZWNJ} ∪ (Other_Alphabetic ∖ L)
    Connector = 7,       // \p{Pc}
    Punct = 8,           // (\p{P} ∖ Pc) ∪ ASCII-symbols, minus 0x27
    Apostrophe = 9,      // 0x27 only
    SymOther = 10,       // non-ASCII \p{S}
    NumericOther = 11,   // is_numeric ∖ \p{N}
    Control = 12,        // control ∪ unassigned (split out of SymOther so \p{P}∪\p{S} excludes it)
    Sentinel = 13,       // this lead / block needs to go 1 level deeper
    MultiByte = 14,      // simd could not resolve this multibyte, use the lookup table
    Cont = 15,           // UTF-8 continuation byte — transparent to every FSM
    AlphaSymMark = 0x16, // 0x16 is low nibble (6) the Mark class, high nibble 1 the refined class
    Zwj = 0x26, // 0x26: coarse Mark (low nibble 6), high nibble 2 — ZWJ/ZWNJ (U+200C/200D). Lets the
    // deepseek/o200k FSMs test the tag instead of peeking `text` for `\p{Cf}` joiners.
    // If we need a new class it will usually fall under the 12 unicode ones. If not we can just define
    // new ones with low and high nibble that are not correlated. You should prioritize using the
    // low nibble 13, 14, 15 just because you would be taking a subclass otherwise.
    // Case refinement of `Letter` (low nibble 0), matching `bitmap_gen`: `\p{Lu}∪\p{Lt}` → 0x10,
    // `\p{Ll}` → 0x20, caseless `\p{Lm}\p{Lo}` → 0x00.
    UpperLetter = 0x10,
    LowerLetter = 0x20,
    /// Script=Han, refinement 3 of whichever coarse class it lands in. Han is orthogonal to the
    /// general category, including letters, numbers, symbols, marks and punctuation,
    /// so it needs one refinement per coarse class it touches. Nothing else uses high nibble 3, which is what lets kimi's
    /// `[\p{Han}]+` arm be `tag & 0xF0 == 0x30` instead of a per-byte range search.
    HanLetter = 0x30,
    HanNum = 0x31,
    HanMark = 0x36,
    HanPunct = 0x38,
    HanSym = 0x3A,
}

impl Atom {
    /// Since we only have 16 classes for now, this is a fairly cheap way to get a bitmask over the
    /// class.
    /// This atom's bit in a `u16` class mask.
    #[inline]
    pub(crate) const fn bit(self) -> u16 {
        1u16 << (self as u16)
    }
}

/// `true` iff the tag's **coarse** class (low nibble) is in `mask`. Masking `tag & 0x0F` makes every
/// coarse consumer refinement-agnostic (a refined `Letter` like `0x20` still tests as a `Letter`) — and is
/// mandatory, not just a view: a refined tag's raw value can exceed 15, and `1u16 << 0x20` would overflow.
#[inline]
pub const fn in_mask(tag: u8, mask: u16) -> bool {
    mask & (1u16 << (tag & 0x0F)) != 0
}

/// UTF-8 char length from the lead byte. Width is a pure function of the lead — no classification.
#[inline(always)]
pub const fn char_len(b: u8) -> usize {
    if b < 0x80 {
        1
    } else if b < 0xE0 {
        2
    } else if b < 0xF0 {
        3
    } else {
        4
    }
}

/// Class masks: a unions of atoms, they are used to combine atoms into what the usual regex
/// usually check.
pub mod mask {
    use super::Atom::*;
    /// `\w` used in Whitespace pretokenizer, a "Word" is: letter | Nd∪Nl | mark | connector.
    pub const WORD: u16 = Letter.bit() | NumWord.bit() | Mark.bit() | Connector.bit();
    /// `\s`: newline + 0x20 + other whitespace.
    pub const WS: u16 = Newline.bit() | Space.bit() | WsOther.bit();
    /// `is_numeric` (Digits pretokenizer).
    pub const NUMERIC: u16 = NumWord.bit() | NumOther.bit() | NumericOther.bit();
    /// `is_ascii_punctuation | is_punctuation` (Punctuation / Bert).
    pub const PUNCT: u16 = Connector.bit() | Punct.bit() | Apostrophe.bit();
}

pub const CONT: u8 = Atom::Cont as u8;

/// The atom of an ASCII byte (`b < 0x80`), as compares and selects instead of a table load, so a
/// 64-lane loop of it vectorizes on every target (the table needs a byte shuffle, which portable
/// IR cannot express). Pinned against `ATOM_TABLES` for all 128 bytes by
/// `tests::ascii_atom_matches_table`: regenerating the tables with a different ASCII scheme fails
/// that test instead of silently diverging.
///
/// Shaped for the vectorizer: every condition is a 1–3 op lane compare, and each one *refines*
/// the class the previous ones gave (whitespace ⊂ control, newline ⊂ whitespace, the rest ⊂
/// punctuation), so the class is an XOR of masked constants rather than a chain of selects.
#[inline(always)]
const fn ascii_atom(b: u8) -> u8 {
    use Atom::*;
    const fn on(c: bool, delta: u8) -> u8 {
        if c { delta } else { 0 }
    }
    let punct = Punct as u8;
    let control = Control as u8;
    let ws = WsOther as u8;
    let mut t = punct;
    t ^= on(b < 0x20 || b == 0x7F, punct ^ control);
    t ^= on(b.wrapping_sub(0x09) < 5, control ^ ws); // \t \n \v \f \r
    t ^= on(b == b'\n' || b == b'\r', ws ^ Newline as u8);
    t ^= on(b == b' ', punct ^ Space as u8);
    t ^= on(b == b'\'', punct ^ Apostrophe as u8);
    t ^= on(b == b'_', punct ^ Connector as u8);
    t ^= on(b.wrapping_sub(b'0') < 10, punct ^ NumWord as u8);
    // A-Z / a-z by case-folding; bit 5 (set for lowercase) picks 0x20 over 0x10.
    let letter = (b | 0x20).wrapping_sub(b'a') < 26;
    t ^= on(letter, punct ^ (UpperLetter as u8 + ((b & 0x20) >> 1)));
    t
}

/// Classify `text` into `tags` (`tags.len() >= text.len()`). One portable path for every target,
/// with no `unsafe` and no intrinsics, byte-exact with [`classify_scalar`] on valid UTF-8:
///
/// - per 64-byte chunk, one vectorized pass writes every lane's tag as if it were ASCII, with
///   continuation bytes (`10xxxxxx`) set to [`CONT`];
/// - an OR-reduction over the chunk tells whether any byte is non-ASCII. Only then are the lead
///   bytes found (a vectorized compare + bit-gather) and each one classified by the scalar
///   table reader, [`Tables::classify_char`](tables::Tables::classify_char), the same reader the
///   reference walk uses — so there is no second copy of the multi-byte logic to keep in sync.
///
/// The cost moves with the text: pure ASCII never leaves the vector pass, and a chunk of any other
/// script pays one table read per *character*, not per byte. (A second vectorized pass tagging
/// the uniform CJK ranges by byte-range compares, as the old kernels did, measured slower on
/// Chinese than the per-char reads it saves.)
#[inline]
pub fn classify(text: &[u8], tags: &mut [u8]) {
    crate::isa::widest(
        #[inline(always)]
        || classify_portable(text, tags),
    );
}

/// The body of [`classify`], instantiated once per ISA level by [`crate::isa::widest`].
#[inline(always)]
fn classify_portable(text: &[u8], tags: &mut [u8]) {
    assert!(
        tags.len() >= text.len(),
        "bitcannon::classify: `tags` shorter than `text`"
    );
    let n = text.len();
    let mut i = 0;
    while i + 64 <= n {
        let c: &[u8; 64] = text[i..i + 64].try_into().unwrap();
        let out: &mut [u8; 64] = (&mut tags[i..i + 64]).try_into().unwrap();
        for (o, &b) in out.iter_mut().zip(c) {
            *o = if b & 0xC0 == 0x80 {
                CONT
            } else {
                ascii_atom(b)
            };
        }
        if c.iter().fold(0u8, |a, &b| a | b) >= 0x80 {
            let mut leads = crate::simd::bits(|j| c[j] >= 0xC0);
            while leads != 0 {
                let j = leads.trailing_zeros() as usize;
                out[j] = ATOM_TABLES.classify_char(text, i + j);
                leads &= leads - 1;
            }
        }
        i += 64;
    }
    // The ragged tail: the reference walk. `i` may sit inside a char the last chunk opened; the
    // walk tags those continuation bytes `CONT`, exactly as the chunk loop would have.
    classify_scalar(&text[i..], &mut tags[i..n]);
}

/// The shared scalar walk loop. One forward pass; per char-start calls `ATOM_TABLES.classify_char`,
/// fills continuation bytes with `CONT`. The non-SIMD fallback and the byte-exact test oracle for the
/// SIMD kernels — not part of the supported public surface.
#[doc(hidden)]
pub fn classify_scalar(text: &[u8], tags: &mut [u8]) {
    let n = text.len();
    let mut i = 0;
    while i < n {
        let b = text[i];
        // 0xC0 is 0b1100 0000, the utf8 continuation header byte.
        if b & 0xC0 == 0x80 {
            tags[i] = CONT; // stray continuation byte
            i += 1;
            continue;
        }
        tags[i] = ATOM_TABLES.classify_char(text, i);
        let w = char_len(b);
        let mut j = 1;
        while j < w && i + j < n {
            tags[i + j] = CONT;
            j += 1;
        }
        i += w;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ascii_atom_matches_table() {
        for b in 0u8..0x80 {
            assert_eq!(
                ascii_atom(b),
                ATOM_TABLES.classify_char(&[b], 0),
                "byte {b:#04x}"
            );
        }
    }
}
