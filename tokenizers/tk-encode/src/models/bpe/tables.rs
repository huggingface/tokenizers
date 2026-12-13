//! The lookup tables the merge engines run on, built once at load time from the vocab and merges.
//!
//! # Internal ids
//!
//! The vocab's own ids ("external") are remapped to internal ids: first the alphabet (tokens that
//! no merge produces) in vocab order, then every merge product in rank order. Frequent merges get
//! small ids, so they land in the dense grid and stay hot in cache. Past the grid, the products
//! are grouped by script and kept in rank order inside a group (see `group_by_script`), so the
//! symbols of one document sit close together in the tables indexed by symbol. `unmap` takes
//! an internal id back to the external one; the model applies it once, when a word is done
//! merging.
//!
//! # The packed merge value
//!
//! Every lookup answers the same question, does this pair merge and into what, with one `u64`:
//!
//! ```text
//! bit 63                              32   31     30   29                           0
//!    ┌──────────────────────────────────┬──────┬────┬──────────────────────────────┐
//!    │            rank : u32            │unused│SAFE│      product id : 30 bits    │
//!    │      (merge priority, 0 = best)  │      │    │   (internal id of the token  │
//!    │                                  │      │    │      this pair merges into)  │
//!    └──────────────────────────────────┴──────┴────┴──────────────────────────────┘
//! ```
//!
//! `u64::MAX` means the pair does not merge. Rank sits in the high half so comparing two whole
//! values is a rank comparison without any shifting. The `min_rank_left`/`min_rank_right` arrays
//! computed below are not part of the value: they are build-time only, consumed by the fold
//! guard (see `fold::byte_level`) and by the SAFE bit.
//!
//! # Where a pair is looked up
//!
//! [`BpeTables::get_value`] tries two places: the dense grid (`top_index`/`top_values`) when both
//! ids are < 512, which holds the most frequent merges thanks to the rank ordering, and the
//! perfect-hash [`MphfMap`] for every other pair, behind a per-symbol test ([`PairSig`]) that
//! answers most pairs that do not merge without reaching it. Text is converted to its first symbols before
//! any of this, through [`SparseFold`] and `byte_internal` (see the `convert` module).
use ahash::{AHashMap, HashSet};
use std::cmp;

use crate::models::bpe::fold::{self, SparseFold};
use crate::models::bpe::pair_map::MphfMap;
use crate::models::bpe::{At, MergeMap, Vocab};
use crate::utils::byte_level::char_to_byte;

/// The rank half of a packed merge value, for reusing a rank as the high half of a queue key.
/// It keeps the rank alone: everything below bit 32 is dropped, flags and product id together, and
/// an unmergeable pair (`u64::MAX`) still masks to a rank of `u32::MAX`, the worst possible.
pub(super) const RANK_MASK: u64 = 0xFFFF_FFFF_0000_0000;

/// The product-id half, which is the low 30 bits: bits 30 and 31 are the flag field, so every read
/// of a product id masks rather than truncating to `u32`. 2^30 ids is ~1.07 B, far past any vocab.
pub(super) const ID_MASK: u64 = (1 << 30) - 1;

/// Sentinel value marking the absence of symbol
pub(super) const NO_SYMBOL: u32 = u32::MAX;

/// Bit 30: batching every occurrence of this pair in one multipass sweep is exact. It is only so
/// when the product cannot reach a merge cheaper than the one being applied,
/// `rank < min(min_rank_left[product], min_rank_right[product])` -- otherwise that cheaper merge is
/// due before the pair's remaining occurrences, and the sweep has to stop at the first one.
/// gpt2 and deepseek have no unsafe merges at all; llama-2 and llama-3 have ~22%.
pub(super) const SAFE_MASK: u64 = 1 << 30;

pub(crate) struct BpeTables {
    pub unmap: Box<[u32]>,   // unmap[internal_id] -> external_id
    pub pair_table: MphfMap, // MPHF! because memory efficiency + bitwise makes check not costly
    /// The 512x512 grid of hottest pairs, kept directly indexed so a lookup is one load, but with
    /// a u16 index per cell instead of the value inline: only 3.5-5.7% of cells hold a merge, so
    /// 2 MiB of u64s becomes 512 KB of indices plus 8 B per live entry. A miss is still one load, a
    /// hit is two.
    pub top_index: Box<[u16]>,
    pub top_values: Box<[u64]>,
    /// Per-symbol summary of the pairs held in `pair_table`, consulted before it: see [`PairSig`].
    pub pair_sig: Box<[PairSig]>,
    pub fold: SparseFold, // codepoint in vocab to internal id, sparse: see SparseFold
    pub byte_internal: [u32; 256], // byte -> internal id, for characters that do not fold
    /// False when every merge is safe, which lets multipass skip the per-pass SAFE test entirely.
    pub any_unsafe: bool,
}

/// Which partners a symbol has among the pairs of `pair_table`, as two 32-bit sets: bit
/// `partner & 31` of `as_left` is set when the symbol is the left member of a pair with that
/// partner, and likewise `as_right` for the pairs it is the right member of.
///
/// A pair `(a, b)` can only be in `pair_table` when `a.as_left` has `b`'s bit and `b.as_right`
/// has `a`'s. Most looked-up pairs do not merge (half of them on english, three quarters on
/// chinese or japanese), and for most of those one of the two bits is clear, which answers
/// "no merge" without hashing the pair and without touching the perfect-hash table. That table is
/// megabytes and a pair that is not in it still lands on an arbitrary slot of it, so its misses
/// are the least cacheable loads of the merge loop. These records are indexed by symbol instead,
/// and a document only uses a small set of symbols, so they stay in cache.
///
/// A set bit proves nothing: the pair is then looked up for real.
#[derive(Clone, Copy, Default)]
#[repr(C, align(8))]
pub(crate) struct PairSig {
    as_left: u32,
    as_right: u32,
}

/// Which group of [`group_by_script`] a token belongs to: the lead byte of its first character,
/// past a word-boundary marker (a space, `Ġ` or `▁`), or 0 when that character is ASCII.
///
/// A UTF-8 lead byte is a coarse script id that needs no Unicode table: `D0`-`D3` are Cyrillic,
/// `E3` kana, `E4`-`E9` Han, `EA`-`ED` Hangul. A byte-level token may start in the middle of a
/// character; its first byte is then a continuation byte, which is as good a group as any.
fn script_group(token: &str, byte_level: bool) -> u8 {
    let first_byte = |character: char| {
        if byte_level {
            char_to_byte(character).unwrap_or(0)
        } else {
            character.encode_utf8(&mut [0; 4]).as_bytes()[0]
        }
    };
    let mut characters = token.chars();
    let Some(first) = characters.next() else {
        return 0;
    };
    let is_marker = first == '▁' || first_byte(first) == b' ';
    let content = match characters.next() {
        Some(second) if is_marker => second,
        _ => first,
    };
    match first_byte(content) {
        byte if byte < 0x80 => 0,
        byte => byte,
    }
}

/// Reorders `products` (packed `rank << 32 | external id`, sorted by rank) so that the tokens of
/// one script are contiguous, still by rank inside a script.
///
/// Internal ids are handed out in this order, and they index the per-symbol tables (`pair_sig`,
/// `unmap`). A document is mostly written in one script, so the symbols it touches come from one
/// or two groups. In rank order alone they are diluted among the tokens of every other script,
/// roughly one symbol per cache line; grouped, the frequent symbols of a script share their lines.
/// ASCII-led tokens form the first group and so keep the order they had.
///
/// A stable counting sort over the 256 groups: no comparison sort to instantiate, and rank order
/// inside a group comes for free.
fn group_by_script(products: &mut [u64], vocab: &Vocab, byte_level: bool) {
    let id_space = vocab.values().max().map_or(0, |id| *id as usize + 1);
    let mut group_of = vec![0u8; id_space];
    for (token, id) in vocab.iter() {
        group_of[*id as usize] = script_group(token, byte_level);
    }
    let group = |packed: u64| group_of.get(packed as u32 as usize).copied().unwrap_or(0) as usize;
    let mut next_position = [0usize; 257];
    for &packed in products.iter() {
        next_position[group(packed) + 1] += 1;
    }
    for group in 0..256 {
        next_position[group + 1] += next_position[group];
    }
    let rank_order = products.to_vec();
    for packed in rank_order {
        let position = &mut next_position[group(packed)];
        products[*position] = packed;
        *position += 1;
    }
}

impl BpeTables {
    /// Returns the tables plus the dense `external id -> internal id` map built along the way.
    /// Callers that do not need the map just drop it; it is ~4 bytes per vocab entry.
    pub(crate) fn build(vocab: &Vocab, merges: MergeMap, byte_level: bool) -> (Self, Vec<u32>) {
        // 1. We build the internal id map. This sorts the merges by their ranks so frequent pairs
        //    get a smaller rank.
        let rev_merge = merges
            .iter()
            .map(|(_, (_, id))| *id)
            .collect::<HashSet<u32>>();

        // vocab tokens that are not obtained by any merge. Held as u64 rather than u32 purely so
        // that this sort is the same `[u64]` instantiation as every other load-time sort: each
        // distinct key type costs its own ~2 KB copy of driftsort/ipnsort in the binary.
        let mut alphabet: Vec<u64> = vocab
            .values()
            .copied()
            .filter(|id| !rev_merge.contains(id))
            .map(|id| id as u64)
            .collect();
        alphabet.sort_unstable();
        let base: usize = alphabet.len();

        // Products (unique merges result obtainable from potentially many pairs) get one internal id for the LOWEST rank.
        // llama-3: 280_147 merges -> 127_744 distinct products). The internal ID only account for
        // them, not the duplicates. We compute the lowest rank of the different merge that give
        // the same product.
        let mut lowest_rank: AHashMap<u32, u32> = AHashMap::new();
        for (rank, merge_id) in merges.values() {
            let slot = lowest_rank.entry(*merge_id).or_insert(*rank);
            *slot = cmp::min(*slot, *rank);
        }
        // (rank, product) packed rank-high into one u64. Ascending u64 order is exactly the
        // lexicographic order the `(u32, u32)` tuple sorted by, and it reuses the `[u64]` sort
        // above instead of monomorphising a second one for the tuple.
        let mut products: Vec<u64> = lowest_rank
            .iter()
            .map(|(p, r)| ((*r as u64) << 32) | *p as u64)
            .collect();
        products.sort_unstable();
        // Past the 512 ids the dense grid indexes, keep the tokens of one script together.
        let grid_products = 512usize.saturating_sub(base).min(products.len());
        group_by_script(&mut products[grid_products..], vocab, byte_level);

        // this one is destroyed afterwards, does not matter if its big.
        let mut internal_id_map =
            vec![NO_SYMBOL; *vocab.values().max().unwrap_or(&0u32) as usize + 1];
        let mut unmap = vec![u32::MAX; base + products.len()];
        // fill the first 0->base with the alphabet sorted by rank.
        for (internal, external) in alphabet.iter().enumerate() {
            let external = *external as u32;
            unmap[internal] = external;
            internal_id_map[external as usize] = internal as u32;
        }
        // now fill the rest of the tables with products sorted by rank.
        for (pos, packed) in products.iter().enumerate() {
            let internal = (base + pos) as u32;
            let product = *packed as u32;
            unmap[internal as usize] = product;
            internal_id_map[product as usize] = internal;
        }
        let (fold, byte_internal) =
            fold::build(vocab, &merges, &internal_id_map, &unmap, byte_level);

        // For the SAFE flag: the cheapest rank at which a token appears as the left member of some
        // merge, and as the right member. A merge is safe to batch when its product cannot reach a
        // cheaper merge than the one being applied, on either side.
        let mut min_rank_left = vec![u32::MAX; unmap.len()];
        let mut min_rank_right = vec![u32::MAX; unmap.len()];
        for ((a, b), (rank, _)) in merges.iter() {
            if let Some(&ia) = internal_id_map.get(*a as usize)
                && (ia as usize) < min_rank_left.len()
            {
                min_rank_left[ia as usize] = min_rank_left[ia as usize].min(*rank);
            }
            if let Some(&ib) = internal_id_map.get(*b as usize)
                && (ib as usize) < min_rank_right.len()
            {
                min_rank_right[ib as usize] = min_rank_right[ib as usize].min(*rank);
            }
        }

        let mut top_merges = vec![u64::MAX; 512 * 512];
        let mut values = Vec::new();
        let mut keys = Vec::new();
        let mut pair_sig = vec![PairSig::default(); unmap.len()];
        let mut dropped = 0usize;
        let mut unsafe_merges = 0usize;
        for ((a, b), (rank, product)) in merges.iter() {
            let ia = internal_id_map
                .get(*a as usize)
                .copied()
                .unwrap_or(NO_SYMBOL);
            let ib = internal_id_map
                .get(*b as usize)
                .copied()
                .unwrap_or(NO_SYMBOL);
            if ia == NO_SYMBOL || ib == NO_SYMBOL {
                dropped += 1; // merge over a token that is not in the vocab: malformed file
                continue;
            }
            let internal = internal_id_map[*product as usize] as u64;
            assert!(
                internal <= ID_MASK,
                "product id {internal} overflows the 30-bit id field"
            );
            let safe =
                *rank < min_rank_left[internal as usize].min(min_rank_right[internal as usize]);
            unsafe_merges += usize::from(!safe);
            let value = (*rank as u64) << 32 | if safe { SAFE_MASK } else { 0 } | internal;
            // if a and b < 512 -> Dense grid
            if (ia | ib) < 512 {
                top_merges[(ia << 9 | ib) as usize] = value;
            } else {
                pair_sig[ia as usize].as_left |= 1 << (ib & 31);
                pair_sig[ib as usize].as_right |= 1 << (ia & 31);
                keys.push((ia, ib));
                values.push(value);
            }
        }
        let unmap = unmap.into_boxed_slice();
        // compact: cells keep a u16 index into the live values
        let live = 512 * 512 - top_merges.iter().filter(|c| **c == u64::MAX).count();
        assert!(
            live < u16::MAX as usize,
            "{live} live grid entries exceed a u16 index; widen top_index to u32"
        );
        let mut top_index = vec![u16::MAX; 512 * 512];
        let mut top_values = Vec::with_capacity(live);
        for (slot, &value) in top_merges.iter().enumerate() {
            if value != u64::MAX {
                top_index[slot] = top_values.len() as u16;
                top_values.push(value);
            }
        }
        drop(top_merges);
        let top_index = top_index.into_boxed_slice();
        let top_values = top_values.into_boxed_slice();
        let pair_table = MphfMap::build(keys, values);
        info!(
            "bpe tables: {base} alphabet + {} products (unique merges), {} merge in the dense grid, {dropped} merges dropped, {unsafe_merges} merges unsafe to batch",
            products.len(),
            top_values.len()
        );
        (
            Self {
                unmap,
                pair_table,
                top_index,
                top_values,
                pair_sig: pair_sig.into_boxed_slice(),
                fold,
                byte_internal,
                any_unsafe: unsafe_merges > 0,
            },
            internal_id_map,
        )
    }
    /// Every merge these tables hold, as `(rank, left internal id, right internal id)`, in rank
    /// order.
    ///
    /// The inverse of the loop in [`Self::build`], and it is exact rather than a reconstruction:
    /// the dense grid encodes the pair in the slot index (`ia << 9 | ib`) and the perfect-hash map
    /// stores each key beside its value, so both halves of the split can be walked. Ranks are the
    /// positions the merge list was read in, so sorting by rank returns that list.
    ///
    /// Merges the build dropped -- a pair naming a token outside the vocabulary -- stay dropped,
    /// and a pair repeated in the source collapsed to one entry on the way in. Neither can change
    /// what the rebuilt tables do.
    pub(crate) fn merge_list(&self) -> Vec<(u32, u32, u32)> {
        let mut out = Vec::with_capacity(self.top_values.len() + self.pair_table.iter().count());
        for (slot, &index) in self.top_index.iter().enumerate() {
            if index != u16::MAX {
                let value = self.top_values[index as usize];
                out.push((
                    (value >> 32) as u32,
                    (slot >> 9) as u32,
                    (slot & 511) as u32,
                ));
            }
        }
        for (key, value) in self.pair_table.iter() {
            out.push(((value >> 32) as u32, (key >> 32) as u32, key as u32));
        }
        out.sort_unstable();
        out
    }

    /// `internal id -> external vocabulary id`.
    pub(crate) fn external(&self, internal: u32) -> Option<u32> {
        self.unmap.get(internal as usize).copied()
    }

    #[inline(always)]
    pub fn get_value(&self, a: &u32, b: &u32) -> u64 {
        if (a | b) < 512 {
            let slot = self.top_index.at((a << 9 | b) as usize);
            if slot == u16::MAX {
                u64::MAX
            } else {
                self.top_values.at(slot as usize)
            }
        } else {
            let as_left = self.pair_sig.at(*a as usize).as_left;
            let as_right = self.pair_sig.at(*b as usize).as_right;
            if (as_left >> (b & 31)) & (as_right >> (a & 31)) & 1 == 0 {
                return u64::MAX;
            }
            self.pair_table.get(((*a as u64) << 32) | *b as u64)
        }
    }
}

#[cfg(test)]
mod test {
    use crate::models::bpe::{
        MergeMap, Vocab,
        tables::{BpeTables, ID_MASK, SAFE_MASK, group_by_script, script_group},
    };

    #[test]
    fn test_build() {
        let vocab = Vocab::from_iter(vec![
            ("a".to_string(), 0),
            ("b".to_string(), 1),
            ("ab".to_string(), 2),
            ("aba".to_string(), 3),
        ]);
        let mut merges = MergeMap::new();
        merges.insert((0, 1), (0, 2));
        merges.insert((3, 0), (1, 3));
        let (tables, _) = BpeTables::build(&vocab, merges, true);
        // there are only 4 elements because ab and aba are part of the vocab
        // so the alphabet is a,b and the ranks are ab and aba.
        // Both operands are < 512, so the merge lives in the dense grid, not the MPHF.
        // grid and pair table share the value layout, so both halves have to be right
        // (a, b) -> ab: rank 0, internal 2, and SAFE because `ab` is in no merge of its own, so
        // batching every occurrence of (a, b) in one sweep cannot skip a cheaper merge
        assert_eq!(tables.get_value(&0, &1), SAFE_MASK | 2);
        // (aba, a) -> aba: rank 1, internal 3, NOT safe: `aba` is the left member of that same
        // rank-1 merge, so the product can immediately form a pair no dearer than the one applied
        assert_eq!(tables.get_value(&3, &0), 1u64 << 32 | 3);
        assert!(tables.any_unsafe);
        assert_eq!(tables.get_value(&0, &2), u64::MAX); // (a, c) is not a merge
        assert_eq!(tables.pair_table.get(1u64), u64::MAX); // and nowhere else
        assert_eq!(&*tables.unmap, &[0, 1, 2, 3]);
    }

    #[test]
    fn products_are_grouped_by_script_in_rank_order() {
        // byte-level spelling: `Ġ` is the space, and a Cyrillic letter is two byte-characters
        assert_eq!(script_group("Ġthe", true), 0);
        assert_eq!(script_group("Ġ", true), 0);
        assert_eq!(script_group("ÐŁ", true), 0xD0); // "П" as its two bytes
        assert_eq!(script_group("ĠÐŁ", true), 0xD0);
        // plain UTF-8 spelling, with the Metaspace marker
        assert_eq!(script_group("▁中文", false), 0xE4);
        assert_eq!(script_group("▁", false), 0xE2);
        assert_eq!(script_group("", false), 0);

        let vocab = Vocab::from_iter(
            ["a", "中", "b", "文", "П", "c"]
                .iter()
                .enumerate()
                .map(|(id, token)| (token.to_string(), id as u32)),
        );
        // rank == id here, so the input is in rank order
        let mut products: Vec<u64> = (0..6u64).map(|id| id << 32 | id).collect();
        group_by_script(&mut products, &vocab, false);
        let order: Vec<u32> = products.iter().map(|packed| *packed as u32).collect();
        // ASCII first, then П (D0), then the two Han characters (E4, E6), each by rank
        assert_eq!(order, [0, 2, 5, 4, 1, 3]);
    }

    /// Every pair outside the dense grid goes through the `PairSig` test first. It may only ever
    /// answer "no merge" for a pair that has none.
    #[test]
    fn pair_sig_never_rejects_a_merge() {
        // 600 one-character tokens, so that the alphabet alone overflows the 512-wide grid, and
        // merges whose operands sit on both sides of that limit.
        let alphabet = 600u32;
        let token = |id: u32| char::from_u32(0x4E00 + id).unwrap().to_string();
        let mut vocab = Vocab::from_iter((0..alphabet).map(|id| (token(id), id)));
        let mut merges = MergeMap::new();
        let mut next = alphabet;
        for a in (0..alphabet).step_by(7) {
            for b in [a / 2, 511 + a % 80, (a * 13 + 5) % alphabet] {
                if merges.contains_key(&(a, b)) {
                    continue;
                }
                vocab.insert(format!("{}{}", token(a), token(b)), next);
                merges.insert((a, b), (merges.len() as u32, next));
                next += 1;
            }
        }
        let (tables, internal) = BpeTables::build(&vocab, merges.clone(), false);
        let mut outside_grid = 0;
        for a in 0..next {
            for b in 0..next {
                let (ia, ib) = (internal[a as usize], internal[b as usize]);
                outside_grid += usize::from((ia | ib) >= 512);
                let value = tables.get_value(&ia, &ib);
                match merges.get(&(a, b)) {
                    Some(&(rank, product)) => {
                        assert_eq!((value >> 32) as u32, rank, "({a}, {b}) lost its merge");
                        assert_eq!((value & ID_MASK) as u32, internal[product as usize]);
                    }
                    None => assert_eq!(value, u64::MAX, "({a}, {b}) does not merge"),
                }
            }
        }
        assert!(
            outside_grid > 0,
            "the test must reach the perfect-hash table"
        );
    }
}
