//! SIMD-friendly pure safe Rust Unicode classification: one pass mapping every codepoint to a
//! lossless bit-field [`Tag`] (backed by [`Atom`]) consumed by every grammar in `models/` and
//! `classes`. `atom_tables.rs` is generated (`cargo run -p bitmap_gen`) and `tables.rs` is its
//! layout.

mod atom_tables;
mod scan;
mod tables;

pub(crate) use scan::{classify_ascii_byte, classify_ascii64, classify_block_into};

use atom_tables::ATOM_TABLES;

/// Classify a single UTF-8 character starting at `text[i]` (used by fused lazy lookahead).
#[inline]
pub(crate) fn classify_char_at(text: &[u8], i: usize) -> Tag {
    ATOM_TABLES.classify_char(text, i)
}

/// Tag flag bit 4: `char::is_numeric()`.
pub(crate) const FLAG_NUMERIC: u8 = 0x10;
/// Tag flag bit 5: Unicode word character (`\w`).
pub(crate) const FLAG_WORD: u8 = 0x20;
/// Tag flag bit 6: `Script=Han`.
pub(crate) const FLAG_HAN: u8 = 0x40;
/// Raw byte value for UTF-8 continuation bytes (`Atom::Cont as u8`).
pub(crate) const CONT: u8 = Atom::Cont as u8;

/// The per-codepoint "atom" categories encoded inside a [`Tag`] and consumed by every grammar.
///
/// Lossless 8-bit bit-field encoding (`0 | HAN | WORD | NUMERIC | lo4`):
/// - Bit 6 (`0x40`): `Script=Han`
/// - Bit 5 (`0x20`): `\w`
/// - Bit 4 (`0x10`): `char::is_numeric()`
/// - Bits 0..3 (`lo4 ∈ 0..=12`, `Cont = 0x0F`):
///   `0=UpperLetter`, `1=LowerLetter`, `2=CaselessLetter`, `3=Mark`,
///   `4=Num(\p{N})`, `5=Newline`, `6=Space`, `7=WsOther`,
///   `8=Apostrophe`, `9=Punct(+Pc)`, `10=SymOther(+AlphaSymMark)`, `11=Control(+Zwj,+NumericOther)`,
///   `12=Slash ('/')`.
///
/// Every model extracts bit-planes directly from `tags` with ZERO dynamic LUT.
#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[non_exhaustive]
pub enum Atom {
    /// Uppercase or titlecase letter (`\p{Lu} ∪ \p{Lt}`).
    UpperLetter = 0x20,
    /// Lowercase letter (`\p{Ll}`).
    LowerLetter = 0x21,
    /// Caseless non-Han letter (`\p{Lm} ∪ \p{Lo}`).
    Letter = 0x22,
    /// `Script=Han` letter (`\p{Lm} ∪ \p{Lo}`).
    HanLetter = 0x62,
    /// Non-Han combining mark (`\p{M}`).
    Mark = 0x23,
    /// `Script=Han` combining mark (`\p{M}`).
    HanMark = 0x63,
    /// Non-word Unicode number (`\p{No}`, numeric but not `\w`).
    NumOther = 0x14,
    /// Word Unicode number (`\p{Nd} ∪ \p{Nl}`, numeric and `\w`).
    NumWord = 0x34,
    /// `Script=Han` letter-number (`\p{Nl}`).
    HanNum = 0x74,
    /// Line break (`\r` or `\n`).
    Newline = 0x05,
    /// ASCII space (`0x20`).
    Space = 0x06,
    /// Any other Unicode whitespace (`\s ∖ {\r, \n, 0x20}`).
    WsOther = 0x07,
    /// ASCII apostrophe (`0x27`).
    Apostrophe = 0x08,
    /// Punctuation and ASCII symbols (`(\p{P} ∖ Pc) ∪ ASCII-symbols`, excluding `'`, `/`).
    Punct = 0x09,
    /// Connector punctuation (`\p{Pc}`, both punctuation and `\w`).
    Connector = 0x29,
    /// `Script=Han` punctuation (`\p{P}`).
    HanPunct = 0x49,
    /// Non-ASCII symbol (`\p{S}`).
    SymOther = 0x0A,
    /// Alphabetic non-mark symbol (`Other_Alphabetic`, both `\p{S}` and `\w`).
    AlphaSymMark = 0x2A,
    /// `Script=Han` symbol (`\p{S}`).
    HanSym = 0x4A,
    /// Control, format, or unassigned codepoint.
    Control = 0x0B,
    /// `char::is_numeric()` codepoint outside `\p{N}`.
    NumericOther = 0x1B,
    /// Zero-width joiner / non-joiner (`U+200C`, `U+200D`: `\p{Cf}` and `\w`).
    Zwj = 0x2B,
    /// ASCII slash (`0x2F`), refined from `Punct` for o200k/tekken `[\r\n/]*` tails.
    Slash = 0x0C,
    /// UTF-8 continuation byte (`0x80..=0xBF`), transparent to every grammar.
    Cont = 0x0F,
}

/// Lossless 8-bit bit-field classification tag for one UTF-8 byte (zero-cost newtype over `u8`).
///
/// Lead bytes carry the [`Atom`] for their codepoint; UTF-8 continuation bytes carry [`Tag::CONT`].
#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Tag(u8);

impl Default for Tag {
    /// Defaults to [`Tag::CONT`], a valid [`Atom::Cont`] discriminant outside all character classes.
    #[inline]
    fn default() -> Self {
        Self::CONT
    }
}

impl Tag {
    /// Continuation byte tag (`Atom::Cont`).
    pub const CONT: Self = Self(Atom::Cont as u8);

    /// Construct a `Tag` from an [`Atom`] variant.
    #[inline]
    #[must_use]
    pub const fn from_atom(atom: Atom) -> Self {
        Self(atom as u8)
    }

    /// Construct a `Tag` from a raw bit-field byte produced by the internal tables/SIMD scanner.
    #[inline]
    pub(crate) const fn from_raw(raw: u8) -> Self {
        Self(raw)
    }

    /// Return the underlying bit-field byte (`0 | HAN | WORD | NUMERIC | lo4`).
    #[inline]
    #[must_use]
    pub const fn to_u8(self) -> u8 {
        self.0
    }

    /// Decode this tag into its [`Atom`] variant.
    #[inline]
    #[must_use]
    pub const fn atom(self) -> Atom {
        match self.0 {
            0x20 => Atom::UpperLetter,
            0x21 => Atom::LowerLetter,
            0x22 => Atom::Letter,
            0x62 => Atom::HanLetter,
            0x23 => Atom::Mark,
            0x63 => Atom::HanMark,
            0x14 => Atom::NumOther,
            0x34 => Atom::NumWord,
            0x74 => Atom::HanNum,
            0x05 => Atom::Newline,
            0x06 => Atom::Space,
            0x07 => Atom::WsOther,
            0x08 => Atom::Apostrophe,
            0x09 => Atom::Punct,
            0x29 => Atom::Connector,
            0x49 => Atom::HanPunct,
            0x0A => Atom::SymOther,
            0x2A => Atom::AlphaSymMark,
            0x4A => Atom::HanSym,
            0x0B => Atom::Control,
            0x1B => Atom::NumericOther,
            0x2B => Atom::Zwj,
            0x0C => Atom::Slash,
            0x0F => Atom::Cont,
            _ => Atom::Control,
        }
    }

    /// `true` iff this byte is a UTF-8 continuation byte ([`Tag::CONT`]).
    #[inline]
    #[must_use]
    pub const fn is_cont(self) -> bool {
        self.0 == Self::CONT.0
    }

    /// `true` iff this tag has the Unicode word flag (`\w`).
    #[inline]
    #[must_use]
    pub const fn is_word(self) -> bool {
        self.0 & FLAG_WORD != 0
    }

    /// `true` iff this tag has the numeric flag (`char::is_numeric()`).
    #[inline]
    #[must_use]
    pub const fn is_numeric(self) -> bool {
        self.0 & FLAG_NUMERIC != 0
    }

    /// `true` iff this tag has the `Script=Han` flag.
    #[inline]
    #[must_use]
    pub const fn is_han(self) -> bool {
        self.0 & FLAG_HAN != 0
    }

    /// `true` iff this tag belongs to the coarse character class `mask`.
    #[inline]
    #[must_use]
    pub const fn in_mask(self, mask: ClassMask) -> bool {
        mask.0 & (1u16 << coarse_bit(self.0)) != 0
    }

    /// Low 4-bit primary category (`0..=12`, or `15` for `CONT`).
    #[inline]
    pub(crate) const fn code_nibble(self) -> u8 {
        self.0 & 0x0F
    }
}

impl From<Atom> for Tag {
    #[inline]
    fn from(atom: Atom) -> Self {
        Self::from_atom(atom)
    }
}

impl From<Tag> for Atom {
    #[inline]
    fn from(tag: Tag) -> Self {
        tag.atom()
    }
}

/// Bitmask over coarse Unicode character classes used by [`Tag::in_mask`] and [`crate::ClassSplit`].
#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct ClassMask(u16);

impl ClassMask {
    /// Empty class mask (matches no tags).
    pub const NONE: Self = Self(0);
    /// `\w` used in Whitespace pretokenizer: letter | Nd∪Nl | mark | connector | AlphaSymMark | Zwj.
    pub const WORD: Self = Self((1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 13));
    /// `\s`: newline + ASCII space (`0x20`) + other Unicode whitespace.
    pub const WS: Self = Self((1 << 5) | (1 << 6) | (1 << 7));
    /// `char::is_numeric()` (Digits pretokenizer): `NumWord | NumOther | NumericOther`.
    pub const NUMERIC: Self = Self((1 << 4) | (1 << 12));
    /// `is_ascii_punctuation | is_punctuation` (Punctuation / Bert): `Apostrophe | Punct | Connector`.
    pub const PUNCT: Self = Self((1 << 8) | (1 << 9) | (1 << 13));

    /// Combine two class masks (`self | other`) in `const` contexts.
    #[inline]
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Underlying coarse-bit representation (for internal `const` generic dispatch in `classes.rs`).
    #[inline]
    pub(crate) const fn bits(self) -> u16 {
        self.0
    }
}

impl core::ops::BitOr for ClassMask {
    type Output = Self;

    #[inline]
    fn bitor(self, rhs: Self) -> Self {
        self.union(rhs)
    }
}

/// Map a raw bit-field tag to a unique coarse bit `0..16` for [`Tag::in_mask`] and [`ClassMask`].
/// Every combination of `(WORD, WS, NUMERIC, PUNCT, CONT)` lands on its own bit so
/// `in_mask(t, !m) == !in_mask(t, m)` holds identically.
#[inline]
const fn coarse_bit(tag: u8) -> u16 {
    let low_nibble = tag & 0x0F;
    match low_nibble {
        0..=3 => low_nibble as u16, // Letters & Mark (WORD only)
        4 => {
            if tag & FLAG_WORD != 0 {
                4 // NumWord / HanNum (WORD | NUMERIC)
            } else {
                12 // NumOther (NUMERIC only)
            }
        }
        5..=8 => low_nibble as u16, // Newline(5), Space(6), WsOther(7), Apostrophe(8)
        9 => {
            if tag & FLAG_WORD != 0 {
                13 // Connector (PUNCT | WORD)
            } else {
                9 // Punct / HanPunct (PUNCT only)
            }
        }
        10 => {
            if tag & FLAG_WORD != 0 {
                3 // AlphaSymMark (WORD only)
            } else {
                10 // SymOther / HanSym (none)
            }
        }
        11 => {
            if tag & FLAG_WORD != 0 {
                3 // Zwj (WORD only)
            } else if tag & FLAG_NUMERIC != 0 {
                12 // NumericOther (NUMERIC only)
            } else {
                11 // Control (none)
            }
        }
        12 => 9, // Slash (PUNCT only)
        _ => 15, // Cont
    }
}

/// UTF-8 char length from the lead byte. Width is a pure function of the lead — no classification.
#[inline(always)]
pub(crate) const fn char_len(lead_byte: u8) -> usize {
    if lead_byte < 0x80 {
        1
    } else if lead_byte < 0xE0 {
        2
    } else if lead_byte < 0xF0 {
        3
    } else {
        4
    }
}

/// Classify `text` into `tags` (`tags.len() >= text.len()`).
///
/// Pure safe Rust auto-vectorizable kernel, byte-exact with `classify_scalar`.
#[inline]
pub fn classify(text: &str, tags: &mut [Tag]) {
    scan::classify(text.as_bytes(), tags);
}

/// The shared scalar walk loop. One forward pass; per char-start calls `ATOM_TABLES.classify_char`,
/// fills continuation bytes with [`Tag::CONT`]. The non-SIMD fallback and the byte-exact test
/// oracle for the SIMD kernels — not part of the supported public surface.
#[doc(hidden)]
pub fn classify_scalar(text: &str, tags: &mut [Tag]) {
    let text = text.as_bytes();
    let text_len = text.len();
    let mut pos = 0;
    while pos < text_len {
        let lead = text[pos];
        // 0xC0 is 0b1100 0000, the utf8 continuation header byte.
        if lead & 0xC0 == 0x80 {
            tags[pos] = Tag::CONT; // stray continuation byte
            pos += 1;
            continue;
        }
        tags[pos] = ATOM_TABLES.classify_char(text, pos);
        let width = char_len(lead);
        let mut cont_idx = 1;
        while cont_idx < width && pos + cont_idx < text_len {
            tags[pos + cont_idx] = Tag::CONT;
            cont_idx += 1;
        }
        pos += width;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tag_default_is_valid_cont() {
        let t = Tag::default();
        assert_eq!(t, Tag::CONT);
        assert_eq!(Atom::from(t), Atom::Cont);
        assert_eq!(Tag::from_atom(t.atom()), t);
        assert!(t.is_cont());
        assert!(!t.is_word());
        assert!(!t.is_numeric());
        assert!(!t.is_han());
        for mask in [
            ClassMask::WORD,
            ClassMask::WS,
            ClassMask::NUMERIC,
            ClassMask::PUNCT,
        ] {
            assert!(!t.in_mask(mask), "Tag::default() matched {mask:?}");
        }
    }
}
