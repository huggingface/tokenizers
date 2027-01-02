//! Compact double-array trie backing [`Unigram`](super::Unigram) prefix search.
//!
//! Each state is a single 32-bit `yada` unit (4 bytes), so a 32k-token SentencePiece vocabulary
//! fits in ~460 KiB of contiguous `u32`s and stays L2-resident instead of chasing tens of
//! thousands of heap-allocated `HashMap` nodes. Each leaf stores the vocabulary id directly,
//! eliminating intermediate byte-vector clones, UTF-8 `String` allocations, and hash lookups on
//! every prefix match.

use crate::Result;
use yada::builder::DoubleArrayBuilder;
use yada::unit::UNIT_SIZE;

/// `yada` reserves `0x00` as the leaf terminator, so NUL bytes in a vocabulary or input are
/// mapped to `0xFF`. Valid UTF-8 never contains `0xFF`, making the substitution lossless over
/// Rust strings.
const NUL_IN_TRIE: u8 = 0xFF;

/// `yada` leaf units store a 31-bit value alongside bit 31 (`IS_LEAF`).
const MAX_LEAF_VALUE: u32 = 0x7FFF_FFFF;

fn checked_leaf_id(id: usize) -> Result<u32> {
    let id = u32::try_from(id)?;
    if id > MAX_LEAF_VALUE {
        return Err("vocabulary id exceeds 31-bit double-array leaf limit".into());
    }
    Ok(id)
}

#[inline(always)]
fn trie_byte(byte: u8) -> u8 {
    if byte == 0 { NUL_IN_TRIE } else { byte }
}

#[inline(always)]
fn unit_offset(unit: u32) -> u32 {
    (unit >> 10) << ((unit & (1 << 9)) >> 6)
}

#[derive(Clone)]
pub(super) struct DoubleArrayTrie {
    /// Native-endian `yada` units (`4` bytes each). Empty when the vocabulary has no non-empty
    /// tokens.
    units: Box<[u32]>,
    /// Pre-decoded offset of the root unit (`units[0]`), or `0` when empty.
    root_offset: u32,
}

impl DoubleArrayTrie {
    /// Builds a double-array trie from the vocabulary, storing each token's vocabulary id at its
    /// leaf. Empty tokens are skipped (no non-empty prefix can match them); if a vocabulary
    /// repeats a token string, the latest occurrence wins, matching [`BucketVocabStore::build`].
    ///
    /// [`BucketVocabStore::build`]: crate::vocab::bucket_vocab_store::BucketVocabStore::build
    pub(super) fn build(vocab: &[(String, f64)]) -> Result<Self> {
        let mut has_nul = false;
        for (token, _) in vocab {
            if token.as_bytes().contains(&0) {
                has_nul = true;
                break;
            }
        }

        let da_bytes = if !has_nul {
            let mut entries: Vec<(&[u8], u32)> = vocab
                .iter()
                .enumerate()
                .filter(|(_, (token, _))| !token.is_empty())
                .map(|(id, (token, _))| Ok((token.as_bytes(), checked_leaf_id(id)?)))
                .collect::<Result<_>>()?;
            if entries.is_empty() {
                return Ok(Self {
                    units: Box::new([]),
                    root_offset: 0,
                });
            }
            // Stable sort preserves ascending id order among duplicate tokens; collapsing each
            // run to its last element keeps the highest id, matching `BucketVocabStore`.
            entries.sort_by_key(|(a, _)| *a);
            let mut deduped: Vec<(&[u8], u32)> = Vec::with_capacity(entries.len());
            for entry in entries {
                if let Some(last) = deduped.last_mut()
                    && last.0 == entry.0
                {
                    *last = entry;
                } else {
                    deduped.push(entry);
                }
            }
            DoubleArrayBuilder::build(&deduped)?
        } else {
            let mut entries: Vec<(Vec<u8>, u32)> = vocab
                .iter()
                .enumerate()
                .filter(|(_, (token, _))| !token.is_empty())
                .map(|(id, (token, _))| {
                    Ok((
                        token.as_bytes().iter().copied().map(trie_byte).collect(),
                        checked_leaf_id(id)?,
                    ))
                })
                .collect::<Result<_>>()?;
            if entries.is_empty() {
                return Ok(Self {
                    units: Box::new([]),
                    root_offset: 0,
                });
            }
            entries.sort_by(|(a, _), (b, _)| a.cmp(b));
            let mut deduped: Vec<(Vec<u8>, u32)> = Vec::with_capacity(entries.len());
            for entry in entries {
                if let Some(last) = deduped.last_mut()
                    && last.0 == entry.0
                {
                    *last = entry;
                } else {
                    deduped.push(entry);
                }
            }
            DoubleArrayBuilder::build(&deduped)?
        };

        if da_bytes.len() % UNIT_SIZE != 0 {
            return Err("double-array byte length is not a multiple of unit size".into());
        }
        let units: Box<[u32]> = da_bytes
            .as_chunks::<UNIT_SIZE>()
            .0
            .iter()
            .map(|&chunk| u32::from_le_bytes(chunk))
            .collect();
        let _ = u32::try_from(units.len())?;
        if units.len() % 256 != 0 {
            return Err("double-array unit count is not a multiple of 256".into());
        }
        if units.first().is_none_or(|&u| (u & (1 << 31)) != 0) {
            return Err("double-array root unit must be a non-leaf unit".into());
        }
        for (i, &u) in units.iter().enumerate() {
            if (u & (1 << 31)) == 0 && ((unit_offset(u) ^ (i as u32)) as usize) >= units.len() {
                return Err("double-array non-leaf unit offset out of bounds".into());
            }
        }
        let root_offset = unit_offset(units[0]);
        Ok(Self { units, root_offset })
    }

    /// Visits every non-empty vocabulary token that is a prefix of `bytes`, in strictly increasing
    /// byte-length order, passing `(vocab_id, match_len)` to `on_match`.
    ///
    /// Returns `true` when a prefix of length `first_char_len` matched (meaning the leading
    /// character exists as a single-character token in the vocabulary).
    ///
    /// # Contract
    /// `bytes` must come from a Rust `&str` (valid UTF-8, so it never contains `0xFF`, which is
    /// reserved as [`NUL_IN_TRIE`]).
    #[inline(always)]
    pub(super) fn common_prefix_search(
        &self,
        bytes: &[u8],
        first_char_len: usize,
        mut on_match: impl FnMut(u32, usize),
    ) -> bool {
        let units = &*self.units;
        if units.is_empty() || bytes.is_empty() {
            return false;
        }
        debug_assert!(!bytes.contains(&NUL_IN_TRIE));

        // SAFETY (bounds on `units` indexing below):
        // `DoubleArrayTrie::build` validates that `units.len() % 256 == 0`, `units.len() <= u32::MAX`,
        // `units[0]` is a non-leaf unit, and for every non-leaf unit `u` at index `i`,
        // `(unit_offset(u) ^ i as u32) < units.len()`. XORing any such in-bounds block base with
        // any byte `c: u8` flips only the low 8 bits and therefore remains within the same
        // 256-unit block (`< units.len()`). Likewise, `has_leaf()` is set only when the `0x00`
        // terminator was placed in that block, so `(unit_offset(unit) ^ unit_id) < units.len()`.
        let raw0 = unsafe { *bytes.get_unchecked(0) };
        let c0 = if raw0 == 0 { NUL_IN_TRIE } else { raw0 };
        let mut unit_id = (self.root_offset ^ (c0 as u32)) as usize;
        debug_assert!(unit_id < units.len());
        let mut unit = unsafe { *units.get_unchecked(unit_id) };
        // Bit 31 (`IS_LEAF`) is 1 on leaf units and 0 on non-leaf/empty units; checking
        // `(unit & 0x8000_00FF) != c as u32` rejects leaf units (bit 31 == 1), empty `Unit(0)`
        // slots and the root node (label 0, rejected because `c != 0` since NUL is remapped to
        // `0xFF`), and mismatched labels in one instruction.
        if (unit & 0x8000_00FF) != (c0 as u32) {
            return false;
        }

        let mut has_single_node = false;
        if (unit & (1 << 8)) != 0 {
            let leaf_id = (unit_offset(unit) ^ (unit_id as u32)) as usize;
            debug_assert!(leaf_id < units.len());
            let value = unsafe { *units.get_unchecked(leaf_id) } & 0x7FFF_FFFF;
            if first_char_len == 1 {
                has_single_node = true;
            }
            on_match(value, 1);
        }

        for (i, &raw) in bytes[1..].iter().enumerate() {
            // Remap NUL branchlessly so an input `\0` can never alias an empty `Unit(0)` slot.
            let c = if raw == 0 { NUL_IN_TRIE } else { raw };
            let next_id = (unit_offset(unit) ^ (unit_id as u32) ^ (c as u32)) as usize;
            debug_assert!(next_id < units.len());
            let next_unit = unsafe { *units.get_unchecked(next_id) };
            if (next_unit & 0x8000_00FF) != (c as u32) {
                break;
            }
            unit = next_unit;
            unit_id = next_id;
            if (unit & (1 << 8)) != 0 {
                let leaf_id = (unit_offset(unit) ^ (unit_id as u32)) as usize;
                debug_assert!(leaf_id < units.len());
                let value = unsafe { *units.get_unchecked(leaf_id) } & 0x7FFF_FFFF;
                let match_len = i + 2;
                if match_len == first_char_len {
                    has_single_node = true;
                }
                on_match(value, match_len);
            }
        }

        has_single_node
    }

    /// Exact-match lookup for a single token's bytes, returning its vocabulary id if present.
    ///
    /// # Contract
    /// `bytes` must come from a Rust `&str` (valid UTF-8, so it never contains `0xFF`, which is
    /// reserved as [`NUL_IN_TRIE`]).
    #[inline(always)]
    pub(super) fn exact_match(&self, bytes: &[u8]) -> Option<u32> {
        let units = &*self.units;
        if units.is_empty() || bytes.is_empty() {
            return None;
        }
        debug_assert!(!bytes.contains(&NUL_IN_TRIE));
        let raw0 = unsafe { *bytes.get_unchecked(0) };
        let c0 = if raw0 == 0 { NUL_IN_TRIE } else { raw0 };
        let mut unit_id = (self.root_offset ^ (c0 as u32)) as usize;
        debug_assert!(unit_id < units.len());
        let mut unit = unsafe { *units.get_unchecked(unit_id) };
        if (unit & 0x8000_00FF) != (c0 as u32) {
            return None;
        }

        for &raw in &bytes[1..] {
            let c = if raw == 0 { NUL_IN_TRIE } else { raw };
            let next_id = (unit_offset(unit) ^ (unit_id as u32) ^ (c as u32)) as usize;
            debug_assert!(next_id < units.len());
            let next_unit = unsafe { *units.get_unchecked(next_id) };
            if (next_unit & 0x8000_00FF) != (c as u32) {
                return None;
            }
            unit = next_unit;
            unit_id = next_id;
        }

        if (unit & (1 << 8)) == 0 {
            return None;
        }
        let leaf_id = (unit_offset(unit) ^ (unit_id as u32)) as usize;
        debug_assert!(leaf_id < units.len());
        Some(unsafe { *units.get_unchecked(leaf_id) } & 0x7FFF_FFFF)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leaf_id_enforces_31_bit_bound() {
        assert_eq!(checked_leaf_id(0).unwrap(), 0);
        assert_eq!(checked_leaf_id(0x7FFF_FFFF).unwrap(), 0x7FFF_FFFF);
        assert!(checked_leaf_id(0x8000_0000).is_err());
        assert!(checked_leaf_id(usize::MAX).is_err());
    }
}
