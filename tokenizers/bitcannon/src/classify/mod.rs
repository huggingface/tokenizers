//! SIMD-friendly pure safe Rust Unicode classification: one pass mapping every codepoint to a
//! lossless bit-field "atom" tag consumed by every grammar in `models/` and `classes`.
//! `atom_tables.rs` is generated (`cargo run -p bitmap_gen`) and `tables.rs` is its layout.
mod atom_tables;
mod scan;
mod tables;

pub(crate) use scan::{classify_ascii64, classify_ascii_byte, classify_block_into};

use atom_tables::ATOM_TABLES;

/// Classify a single UTF-8 character starting at `text[i]` (used by fused lazy lookahead).
#[inline]
pub(crate) fn classify_char_at(text: &[u8], i: usize) -> u8 {
    ATOM_TABLES.classify_char(text, i)
}

/// Tag flag bit 4: `char::is_numeric()`.
pub const FLAG_NUMERIC: u8 = 0x10;
/// Tag flag bit 5: Unicode word character (`\w`).
pub const FLAG_WORD: u8 = 0x20;
/// Tag flag bit 6: `Script=Han`.
pub const FLAG_HAN: u8 = 0x40;

/// The per-codepoint "atom" categories or "tags" consumed by every grammar in `models/` and `classes`.
///
/// Lossless 8-bit bit-field encoding (`0 | HAN | WORD | NUMERIC | lo4`):
/// - Bit 6 (`0x40`): `FLAG_HAN` — `Script=Han`
/// - Bit 5 (`0x20`): `FLAG_WORD` — `\w`
/// - Bit 4 (`0x10`): `FLAG_NUMERIC` — `char::is_numeric()`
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

/// Map a bit-field tag to a unique coarse bit `0..16` for [`in_mask`] and [`mask`].
/// Every combination of `(WORD, WS, NUMERIC, PUNCT, CONT)` lands on its own bit so
/// `in_mask(t, !m) == !in_mask(t, m)` holds identically.
#[inline]
const fn coarse_bit(tag: u8) -> u16 {
    let lo = tag & 0x0F;
    match lo {
        0..=3 => lo as u16, // Letters & Mark (WORD only)
        4 => {
            if tag & FLAG_WORD != 0 {
                4 // NumWord / HanNum (WORD | NUMERIC)
            } else {
                12 // NumOther (NUMERIC only)
            }
        }
        5..=8 => lo as u16, // Newline(5), Space(6), WsOther(7), Apostrophe(8)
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

/// `true` iff `tag` belongs to the coarse class `mask`.
#[inline]
pub const fn in_mask(tag: u8, mask: u16) -> bool {
    mask & (1u16 << coarse_bit(tag)) != 0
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

/// Class masks: unions of coarse bits used by [`crate::ClassSplit`] and [`in_mask`].
pub mod mask {
    /// `\w` used in Whitespace pretokenizer: letter | Nd∪Nl | mark | connector | AlphaSymMark | Zwj.
    pub const WORD: u16 = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 13);
    /// `\s`: newline + 0x20 + other whitespace.
    pub const WS: u16 = (1 << 5) | (1 << 6) | (1 << 7);
    /// `is_numeric` (Digits pretokenizer): NumWord | NumOther | NumericOther.
    pub const NUMERIC: u16 = (1 << 4) | (1 << 12);
    /// `is_ascii_punctuation | is_punctuation` (Punctuation / Bert): Apostrophe | Punct | Connector.
    pub const PUNCT: u16 = (1 << 8) | (1 << 9) | (1 << 13);
}

/// Tag value for UTF-8 continuation bytes (`Atom::Cont as u8`).
pub const CONT: u8 = Atom::Cont as u8;

/// Classify `text` into `tags` (`tags.len() >= text.len()`).
///
/// Pure safe Rust auto-vectorizable kernel, byte-exact with `classify_scalar`.
#[inline]
pub fn classify(text: &[u8], tags: &mut [u8]) {
    scan::classify(text, tags);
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
