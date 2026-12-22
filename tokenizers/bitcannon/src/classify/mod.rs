//! SIMD Unicode classification: one pass mapping every codepoint to a tiny "atom" alphabet, which
//! is what every grammar in `models/` consumes. The per-arch kernels are siblings; `atom_tables.rs`
//! is generated (`cargo run -p bitmap_gen`) and `tables.rs` is the layout it bakes into.
mod atom_tables;
#[cfg(target_arch = "x86_64")]
mod avx;
#[cfg(target_arch = "aarch64")]
mod neon;
pub(crate) mod safe;
mod tables;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm;

pub use safe::classify_safe;

use atom_tables::ATOM_TABLES;

/// Classify a single UTF-8 character starting at `text[i]` (used by fused lazy lookahead).
#[inline]
pub(crate) fn classify_char_at(text: &[u8], i: usize) -> u8 {
    ATOM_TABLES.classify_char(text, i)
}

/// Orthogonal flag bits in the lossless `0 | HAN | WORD | NUMERIC | lo4` tag encoding.
pub const FLAG_NUMERIC: u8 = 0x10;
pub const FLAG_WORD: u8 = 0x20;
pub const FLAG_HAN: u8 = 0x40;

/// The per-codepoint "atom" categories or "tags" consumed by every grammar in `models/` and `classes`.
///
/// Lossless 8-bit bit-field encoding (`0 | HAN | WORD | NUMERIC | lo4`):
/// - Bit 6 (`0x40`): `FLAG_HAN` — `Script=Han`
/// - Bit 5 (`0x20`): `FLAG_WORD` — `\w`
/// - Bit 4 (`0x10`): `FLAG_NUMERIC` — `char::is_numeric()`
/// - Bits 0..3 (`lo4 ∈ 0..=11`, `Cont = 0x0F`):
///   `0=UpperLetter`, `1=LowerLetter`, `2=CaselessLetter`, `3=Mark`,
///   `4=Num(\p{N})`, `5=Newline`, `6=Space`, `7=WsOther`,
///   `8=Apostrophe`, `9=Punct(+Pc)`, `10=SymOther(+AlphaSymMark)`, `11=Control(+Zwj,+NumericOther)`.
///
/// Every model extracts bit-planes directly from `tags` with ZERO dynamic LUT.
#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum Atom {
    // Letters (lo = 0..=2), all have FLAG_WORD
    UpperLetter = 0x20,  // \p{Lu} ∪ \p{Lt}
    LowerLetter = 0x21,  // \p{Ll}
    Letter = 0x22,       // caseless \p{Lm} ∪ \p{Lo}
    HanLetter = 0x62,    // Script=Han \p{Lm} ∪ \p{Lo}
    // Marks (lo = 3), all have FLAG_WORD
    Mark = 0x23,         // \p{M}
    HanMark = 0x63,      // Script=Han \p{M}
    // Numbers \p{N} (lo = 4), all have FLAG_NUMERIC
    NumOther = 0x14,     // \p{No} (numeric, not \w)
    NumWord = 0x34,      // \p{Nd} ∪ \p{Nl} (numeric AND \w)
    HanNum = 0x74,       // Script=Han \p{Nl}
    // Whitespace (lo = 5..=7)
    Newline = 0x05,      // \r \n
    Space = 0x06,        // 0x20 only
    WsOther = 0x07,      // \s ∖ {\r\n, 0x20}
    // Punctuation & Symbols (lo = 8..=10)
    Apostrophe = 0x08,   // 0x27 only
    Punct = 0x09,        // (\p{P} ∖ Pc) ∪ ASCII-symbols, minus 0x27
    Connector = 0x29,    // \p{Pc} (PUNCT AND \w)
    HanPunct = 0x49,     // Script=Han \p{P}
    SymOther = 0x0A,     // non-ASCII \p{S}
    AlphaSymMark = 0x2A, // Other_Alphabetic non-mark (\p{S} AND \w)
    HanSym = 0x4A,       // Script=Han \p{S}
    // Control / Gap (lo = 11)
    Control = 0x0B,      // control ∪ unassigned
    NumericOther = 0x1B, // is_numeric ∖ \p{N}
    Zwj = 0x2B,          // U+200C/U+200D (\p{Cf} AND \w)
    // Internal / Continuation
    MultiByte = 0x0E,    // transient sentinel during classify, never emitted
    Cont = 0x0F,         // UTF-8 continuation byte — transparent to every FSM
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

/// Class masks: unions of coarse bits used by [`crate::classes::class_runs_into`] and [`in_mask`].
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

pub const CONT: u8 = Atom::Cont as u8;
pub(crate) const MB: u8 = Atom::MultiByte as u8;

/// Classify `text` into `tags` (`tags.len() >= text.len()`).
///
/// Uses the pure safe Rust auto-vectorizable kernel by default, or the hand-written per-arch SIMD
/// kernel when `--features handwritten-simd` is enabled. Both paths are byte-exact with
/// `classify_scalar`.
#[inline]
pub fn classify(text: &[u8], tags: &mut [u8]) {
    #[cfg(feature = "handwritten-simd")]
    {
        classify_handwritten(text, tags);
    }
    #[cfg(not(feature = "handwritten-simd"))]
    {
        safe::classify_safe(text, tags);
    }
}

/// Hand-written per-arch SIMD classifier (NEON / AVX-512 VBMI / SSE4.1 / WASM SIMD128 / scalar).
/// Kept accessible alongside [`classify_safe`] for apples-to-apples IR/asm diffs, parity tests, and
/// microbenchmarks.
#[doc(hidden)]
#[inline]
pub fn classify_handwritten(text: &[u8], tags: &mut [u8]) {
    // Hard assert (not debug): the SIMD kernels do raw 16-byte stores into `tags` for full chunks, so a
    // short `tags` is out-of-bounds UB in release — reject it here. This is the sole entry point, so the
    // check guards every arch path below.
    assert!(
        tags.len() >= text.len(),
        "bitcannon::classify: `tags` shorter than `text`"
    );
    #[cfg(target_arch = "aarch64")]
    // SAFETY: `tags.len() >= text.len()` (asserted above); NEON vld1q/vst1q are alignment-free.
    unsafe {
        neon::classify_neon(text, tags)
    }
    #[cfg(target_arch = "x86_64")]
    avx::dispatch(text, tags);
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    // SAFETY: `tags.len() >= text.len()` (asserted above); wasm v128 load/store are alignment-free.
    unsafe {
        wasm::classify_wasm(text, tags)
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    classify_scalar(text, tags);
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
