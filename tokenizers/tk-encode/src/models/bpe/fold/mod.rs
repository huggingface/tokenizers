//! Which characters convert straight to one internal symbol (they "fold"), and the compact
//! table that answers it at encode time.
//!
//! For a character-level model, a character folds when the vocab has a one-character token for
//! it. For a byte-level model, a character reaches the merge loop as bytes, so folding it means
//! proving the merges are predetermined: see `byte_level`.
mod byte_level;

use ahash::AHashMap;
use byte_level::{AtomRule, ByteLevelFold, Fold};

use crate::models::bpe::tables::NO_SYMBOL;
use crate::models::bpe::{At, MergeMap, Vocab};

const LONG_ATOM_RUN: usize = 32;

#[inline(always)]
pub(super) fn bigram_bit(key: u64, bits: usize) -> usize {
    (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize & (bits - 1)
}

/// A bitmap of which codepoints fold, plus the symbols they fold to.
///
/// A codepoint fits in a u16, so there are 65536 of them and one bit each is 65536 bits = 1024
/// u64s = 8 KB. `rows` is that Vec of u64. Splitting a codepoint into a row and a column is just
/// dividing by 64 and taking the remainder, and 64 is a power of two, so it is a shift and a mask:
///
///   row = codepoint >> 6        col = codepoint & 0x3F
///
///   rows:  [    u64    |    u64    |    u64    | ... |    u64    ]   1024 rows, 8 KB
///            row 0       row 1       row 2             row 1023
///            cp 0..63     cp 64..127
///
///   one row is 64 codepoints, one bit each:
///
///   row 192:   bit 63 <-------------------------------------- bit 0
///              0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0
///                    ^                       ^
///                    col 60 folds            col 16 folds
///
/// A set bit means that codepoint folds to one symbol. `symbols` holds those symbols and nothing
/// else, packed in codepoint order: 13 KB instead of 256 KB for a flat `[u32; 65536]`. To find a
/// codepoint's slot in the `symbols` table, count the set bits before it: `row_start` has the count for all
/// earlier rows, and one popcount covers the bits before `col` in its own row.
pub struct SparseFold {
    /// One bit per codepoint: set iff it folds (either unconditionally or with an [`AtomRule`]).
    rows: Box<[u64]>,
    /// indexed by the row, indexes `symbols` and `rule_idx`.
    row_start: Box<[u32]>,
    /// The symbols of folding codepoints only, in codepoint order.
    symbols: Box<[u32]>,
    /// Parallel to `symbols`: `0` = unconditional fold; `>0` = index into `rules` checked by
    /// [`Self::atom_at`] (and skipped by unconditional [`Self::get_bytes`]).
    rule_idx: Box<[u16]>,
    /// One-byte characters, which are always exactly one symbol whether they fold or not. 512 B.
    ascii: [u32; 128],
    /// The same mapping for codepoints past 0xFFFF (`(internal_id, rule_idx)`).
    non_bmp: AHashMap<char, (u32, u16)>,
    /// Deduplicated boundary fragment guards; `rules[0]` is empty.
    rules: Vec<AtomRule>,
    /// 64 KB Bloom filter of adjacent complete char pairs inside any vocab token (byte-level only).
    bigrams: Box<[u64]>,
    /// Per-64-codepoint BMP block masks gating [`Self::pays_off`].
    good: [u64; 16],
    fair: [u64; 16],
    some: [u64; 16],
}

impl SparseFold {
    #[allow(clippy::too_many_arguments)]
    fn compact(
        codepoint_to_symbol: &[u32],
        codepoint_to_rule: &[u16],
        byte_symbols: &[u32; 256],
        non_bmp: AHashMap<char, (u32, u16)>,
        rules: Vec<AtomRule>,
        rule_head_counts: &[usize],
        bigrams: Box<[u64]>,
        has_atoms: bool,
    ) -> Self {
        let mut rows = vec![0u64; 1024];
        for (codepoint, &symbol) in codepoint_to_symbol.iter().enumerate() {
            if symbol != NO_SYMBOL {
                rows[codepoint >> 6] |= 1u64 << (codepoint & 0x3F);
            }
        }
        let mut row_start = vec![0u32; 1024];
        let mut seen = 0u32;
        for row in 0..1024 {
            row_start[row] = seen;
            seen += rows[row].count_ones();
        }
        let mut symbols = Vec::with_capacity(seen as usize);
        let mut rule_idx = Vec::with_capacity(seen as usize);
        for (cp, &symbol) in codepoint_to_symbol.iter().enumerate() {
            if symbol != NO_SYMBOL {
                symbols.push(symbol);
                rule_idx.push(codepoint_to_rule[cp]);
            }
        }
        let mut ascii = [0u32; 128];
        for (byte, symbol) in ascii.iter_mut().enumerate() {
            *symbol = if codepoint_to_symbol[byte] != NO_SYMBOL && codepoint_to_rule[byte] == 0 {
                codepoint_to_symbol[byte]
            } else {
                byte_symbols[byte]
            };
        }
        let mut good = [0u64; 16];
        let mut fair = [0u64; 16];
        let mut some = [0u64; 16];
        if has_atoms {
            for block in 0..1024usize {
                let (mut atoms, mut head_sum) = (0usize, 0usize);
                for cp in (block << 6)..((block + 1) << 6) {
                    if cp < 0x80 || codepoint_to_symbol[cp] == NO_SYMBOL {
                        continue;
                    }
                    atoms += 1;
                    let rix = codepoint_to_rule[cp] as usize;
                    if rules[rix].before[2] != 0 {
                        head_sum += rule_head_counts[rix];
                    }
                }
                if atoms > 0 {
                    some[block >> 6] |= 1u64 << (block & 63);
                }
                if atoms >= 8 && head_sum <= 8 * atoms {
                    good[block >> 6] |= 1u64 << (block & 63);
                }
                if atoms >= 8 && head_sum <= 32 * atoms {
                    fair[block >> 6] |= 1u64 << (block & 63);
                }
            }
        }
        Self {
            rows: rows.into_boxed_slice(),
            row_start: row_start.into_boxed_slice(),
            symbols: symbols.into_boxed_slice(),
            rule_idx: rule_idx.into_boxed_slice(),
            ascii,
            non_bmp,
            rules,
            bigrams,
            good,
            fair,
            some,
        }
    }

    fn footprint(&self) -> usize {
        self.rows.len() * 8
            + self.row_start.len() * 4
            + self.symbols.len() * 4
            + self.rule_idx.len() * 2
            + self.bigrams.len() * 8
            + 512
    }

    /// The `(symbol, rule_idx)` at `(row, col)`, or `(NO_SYMBOL, 0)` if absent.
    #[inline(always)]
    fn get_raw(&self, row: usize, col: u32) -> (u32, u16) {
        let bits = self.rows.at(row);
        if (bits >> col) & 1 == 0 {
            return (NO_SYMBOL, 0);
        }
        let before =
            self.row_start.at(row) as usize + (bits & ((1u64 << col) - 1)).count_ones() as usize;
        (self.symbols.at(before), self.rule_idx.at(before))
    }

    /// Unconditional symbol at `(row, col)`, or [`NO_SYMBOL`] if absent or context-guarded.
    #[inline(always)]
    fn get(&self, row: usize, col: u32) -> u32 {
        let (sym, rule) = self.get_raw(row, col);
        if rule == 0 { sym } else { NO_SYMBOL }
    }

    /// A one-byte character. Always one symbol, fold or not.
    #[inline(always)]
    pub fn get_ascii(&self, byte: u8) -> u32 {
        self.ascii.at((byte & 0x7F) as usize)
    }

    /// A character given as UTF-8 bytes. [`NO_SYMBOL`] means it does not fold and the caller emits its
    /// bytes instead. `lead` and `char_len` come from the caller, which already has them.
    ///
    /// We use a small trick: any continuation byte can be converted to a key to index the sparse
    /// fold. For:
    ///   3 bytes:  1110xxxx 10yyyyyy 10zzzzzz     row = xxxx yyyyyy     col = zzzzzz
    ///             (0F)1111   111111(3F)
    ///
    ///   2 bytes:  110yyyyy 10zzzzzz              row =      yyyyy      col = zzzzzz
    ///            (1F)11111   111111(3F)
    #[inline(always)]
    pub fn get_bytes(&self, bytes: &[u8], start: usize, lead: u8, char_len: usize) -> u32 {
        match char_len {
            3 => self.get(
                (((lead & 0x0F) as usize) << 6) | (bytes.at(start + 1) & 0x3F) as usize,
                (bytes.at(start + 2) & 0x3F) as u32,
            ),
            2 => self.get((lead & 0x1F) as usize, (bytes.at(start + 1) & 0x3F) as u32),
            // four bytes: past the Basic Multilingual Plane, so the bitmap does not cover it
            _ => {
                let codepoint = (((lead & 0x07) as u32) << 18)
                    | (((bytes.at(start + 1) & 0x3F) as u32) << 12)
                    | (((bytes.at(start + 2) & 0x3F) as u32) << 6)
                    | (bytes.at(start + 3) & 0x3F) as u32;
                self.get_code(codepoint)
            }
        }
    }

    /// A character, for models whose atoms are characters rather than bytes.
    #[inline(always)]
    pub fn get_char(&self, character: char) -> u32 {
        self.get_code(character as u32)
    }

    #[inline(always)]
    fn get_code(&self, codepoint: u32) -> u32 {
        if codepoint < 0x10000 {
            self.get(codepoint as usize >> 6, codepoint & 0x3F)
        } else {
            char::from_u32(codepoint)
                .and_then(|c| self.non_bmp.get(&c).copied())
                .filter(|&(_, rule)| rule == 0)
                .map(|(sym, _)| sym)
                .unwrap_or(NO_SYMBOL)
        }
    }

    /// Whether a non-ASCII pretoken is likely to benefit from context-guarded atom folding and
    /// char-bigram segmentation.
    #[inline(always)]
    pub(crate) fn pays_off(&self, bytes: &[u8]) -> bool {
        if self.bigrams.len() <= 1 {
            return false;
        }
        let Some(k) = bytes.iter().position(|&b| b >= 0x80) else {
            return false;
        };
        let b0 = bytes[k] as u32;
        let at = |j: usize| bytes.get(k + j).map_or(0, |&b| (b as u32) & 0x3F);
        let cp = match b0 {
            0xC0..=0xDF => ((b0 & 0x1F) << 6) | at(1),
            0xE3..=0xED => return true, // CJK / Kana / Hangul
            0xE0..=0xEF => ((b0 & 0x0F) << 12) | (at(1) << 6) | at(2),
            _ => return bytes.len() > LONG_ATOM_RUN,
        };
        let (w, bit) = ((cp >> 12) as usize, (cp >> 6) & 63);
        (self.good[w] >> bit) & 1 != 0
            || (bytes.len() > 16 && (self.fair[w] >> bit) & 1 != 0)
            || (bytes.len() > LONG_ATOM_RUN && (self.some[w] >> bit) & 1 != 0)
    }

    #[inline(always)]
    pub(crate) fn joinable(&self, a: u32, b: u32) -> bool {
        let bit = bigram_bit(((a as u64) << 21) | (b as u64), self.bigrams.len() * 64);
        // SAFETY: `bit < self.bigrams.len() * 64`.
        unsafe { (*self.bigrams.get_unchecked(bit >> 6) >> (bit & 63)) & 1 != 0 }
    }

    #[inline(always)]
    fn byte_bit(set: &[u64; 4], k: u8) -> bool {
        (set[(k >> 6) as usize] >> (k & 63)) & 1 != 0
    }

    #[inline(always)]
    fn head_at(r: &AtomRule, b: &[u8], i: usize) -> bool {
        let w = if i >= 8 {
            u64::from_le_bytes(b[i - 8..i].try_into().unwrap())
        } else {
            let mut x = [0u8; 8];
            x[8 - i..].copy_from_slice(&b[..i]);
            u64::from_le_bytes(x)
        };
        r.head_km
            .iter()
            .fold(false, |hit, &(k, m)| hit | ((w & m) == k))
            || r.long_heads
                .iter()
                .any(|h| h.len() <= i && b[i - h.len()..i] == h[..])
    }

    #[inline(always)]
    fn tail_at(r: &AtomRule, b: &[u8], j: usize) -> bool {
        let left = b.len() - j;
        let w = if left >= 8 {
            u64::from_le_bytes(b[j..j + 8].try_into().unwrap())
        } else {
            let mut x = [0u8; 8];
            x[..left].copy_from_slice(&b[j..]);
            u64::from_le_bytes(x)
        };
        r.tail_km
            .iter()
            .fold(false, |hit, &(k, m)| hit | ((w & m) == k))
            || r.long_tails
                .iter()
                .any(|t| t.len() <= left && b[j..j + t.len()] == t[..])
    }

    /// Context-guarded atom lookup for a multi-byte char at `b[i..i + len]` with codepoint `cp`.
    #[inline(always)]
    pub(crate) fn atom_at(&self, b: &[u8], i: usize, len: usize, cp: u32) -> Option<u32> {
        let (sym, rule_ix) = if cp < 0x10000 {
            let (s, r) = self.get_raw(cp as usize >> 6, cp & 0x3F);
            if s == NO_SYMBOL {
                return None;
            }
            (s, r)
        } else {
            let ch = char::from_u32(cp)?;
            *self.non_bmp.get(&ch)?
        };
        // SAFETY: `rule_ix` indexes `self.rules` (`rules[0]` is empty).
        let r = unsafe { self.rules.get_unchecked(rule_ix as usize) };
        let j = i + len;
        let before = i > 0 && Self::byte_bit(&r.before, b[i - 1]);
        let after = j < b.len() && Self::byte_bit(&r.after, b[j]);
        if (before && Self::head_at(r, b, i)) || (after && Self::tail_at(r, b, j)) {
            return None;
        }
        Some(sym)
    }
}

/// Builds the fold table, plus the `byte -> internal id` table the byte-level fallback path uses.
pub(super) fn build(
    vocab: &Vocab,
    merges: &MergeMap,
    internal_id_map: &[u32],
    unmap: &[u32],
    byte_level: bool,
) -> (SparseFold, [u32; 256]) {
    fn place(
        bmp: &mut [u32],
        bmp_rule: &mut [u16],
        non_bmp: &mut AHashMap<char, (u32, u16)>,
        ch: char,
        id: u32,
        rule: u16,
    ) {
        if (ch as u32) < 0x10000 {
            bmp[ch as usize] = id;
            bmp_rule[ch as usize] = rule;
        } else {
            non_bmp.insert(ch, (id, rule));
        }
    }

    let mut cp_to_internal_id = vec![NO_SYMBOL; 65536];
    let mut cp_to_rule = vec![0u16; 65536];
    let mut non_bmp: AHashMap<char, (u32, u16)> = AHashMap::new();
    let (mut folded, mut guarded, mut unsafe_chars) = (0usize, 0usize, 0usize);
    let mut byte_internal = [NO_SYMBOL; 256];
    let (rules, rule_head_counts, bigrams) = if byte_level {
        let mut folder = ByteLevelFold::new(vocab, merges, internal_id_map, unmap);
        byte_internal = folder.byte_internal();
        for (s, external) in vocab.iter() {
            match folder.fold_with_guards(s, *external, true) {
                Fold::Folds(ch, id) => {
                    place(
                        &mut cp_to_internal_id,
                        &mut cp_to_rule,
                        &mut non_bmp,
                        ch,
                        id,
                        0,
                    );
                    folded += 1;
                }
                Fold::Guarded(ch, id, rule_ix) => {
                    place(
                        &mut cp_to_internal_id,
                        &mut cp_to_rule,
                        &mut non_bmp,
                        ch,
                        id,
                        rule_ix,
                    );
                    guarded += 1;
                }
                Fold::Unsafe => unsafe_chars += 1,
                Fold::Skip => {}
            }
        }
        folder.into_guards()
    } else {
        const BIGRAM_BITS: usize = 1 << 19; // 64 KB
        let mut bigrams = vec![0u64; BIGRAM_BITS / 64].into_boxed_slice();
        for (s, external) in vocab.iter() {
            let mut it = s.chars();
            if let Some(first) = it.next() {
                if let Some(second) = it.next() {
                    let mut prev = first as u32;
                    for ch in std::iter::once(second).chain(it) {
                        let cur = ch as u32;
                        let bit = bigram_bit(((prev as u64) << 21) | (cur as u64), BIGRAM_BITS);
                        bigrams[bit >> 6] |= 1u64 << (bit & 63);
                        prev = cur;
                    }
                } else {
                    let id = internal_id_map
                        .get(*external as usize)
                        .copied()
                        .unwrap_or(NO_SYMBOL);
                    place(
                        &mut cp_to_internal_id,
                        &mut cp_to_rule,
                        &mut non_bmp,
                        first,
                        id,
                        0,
                    );
                    folded += 1;
                }
            }
        }
        (vec![AtomRule::default()], vec![0], bigrams)
    };
    info!(
        "fold table: {folded} unconditional + {guarded} context-guarded atoms, {unsafe_chars} boundary-unsafe"
    );

    let fold = SparseFold::compact(
        &cp_to_internal_id,
        &cp_to_rule,
        &byte_internal,
        non_bmp,
        rules,
        &rule_head_counts,
        bigrams,
        byte_level && (folded + guarded > 0),
    );
    info!(
        "fold table: {:.1} KB sparse (flat would be {:.1} KB)",
        fold.footprint() as f64 / 1024.0,
        65536.0 * 4.0 / 1024.0
    );
    (fold, byte_internal)
}
