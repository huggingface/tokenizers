//! Merge lookup for pairs outside the dense grid: a perfect-hash map from a packed
//! `(left, right)` pair of internal ids to the pair's packed merge value. The `tables` module
//! documents the value layout.
use crate::utils::perfect_hash::{Mphf, splitmix64};
use ptr_hash::PtrHashParams;
use std::cmp;

#[derive(Clone)]
#[repr(C, align(16))]
struct Slot {
    key: u64, // holds (a << 32 | b), u64::MAX when the slot is empty
    val: u64, // the pair's packed merge value
}

pub struct MphfMap {
    mphf: Mphf,
    filter: Box<[u64]>,
    entries: Box<[Slot]>,
}

// A blocked Bloom filter. Both bits share a word so a negative probe needs one load.
#[inline]
fn filter_position(hash: u64, words: usize) -> (usize, u64) {
    let index = (hash >> 12) as usize & (words - 1);
    let bits = (1u64 << (hash & 63)) | (1u64 << ((hash >> 6) & 63));
    (index, bits)
}

impl MphfMap {
    pub fn build(keys: Vec<(u32, u32)>, values: Vec<u64>) -> Self {
        assert!(
            keys.len() == values.len(),
            "Keys and values must be of same lengths"
        );
        // SplitMix64 is bijective, so distinct packed pairs remain distinct MPHF inputs.
        let h_keys: Vec<u64> = keys
            .iter()
            .map(|(a, b)| splitmix64((*a as u64) << 32 | *b as u64))
            .collect();

        // Build the non-minimal FastPtrHash with the fast parameters.
        let params = PtrHashParams::default_fast();
        let mphf = Mphf::new(&h_keys, params);
        // At least one slot: a small vocab can have every merge inside the dense grid, and an
        // empty slab would make `get` index out of bounds. u64::MAX is never a real key (that
        // needs both operands to be u32::MAX), so the lone slot always misses.
        let n_slots = cmp::max(mphf.max_index(), 1);
        // Store the original key at each slot to reject keys outside the build set.
        let mut entries = vec![
            Slot {
                key: u64::MAX,
                val: u64::MAX
            };
            n_slots
        ];
        // At least eight bits per pair. Keep one empty word for an empty table.
        let words = keys.len().div_ceil(8).max(1).next_power_of_two();
        let mut filter = vec![0u64; words];
        for (pos, (a, b)) in keys.iter().enumerate() {
            let hash = h_keys[pos];
            let (index, bits) = filter_position(hash, words);
            filter[index] |= bits;
            let slot = mphf.index(&hash);
            let val = values[pos];
            entries[slot] = Slot {
                key: (*a as u64) << 32 | *b as u64,
                val,
            };
        }

        let new = Self {
            mphf,
            filter: filter.into_boxed_slice(),
            entries: entries.into_boxed_slice(),
        };

        for (k, v) in keys.iter().zip(values) {
            // we check that we keys and values were properly sorted
            assert_eq!(
                new.get((k.0 as u64) << 32 | k.1 as u64),
                v,
                "The values stored for one of the keys is wrong. This probably means a wrong index in values"
            );
        }
        new
    }
    /// Every live entry, as `(packed key, packed value)`.
    ///
    /// Slot order, which is arbitrary -- a caller that wants the merge list back sorts by the rank
    /// in the value's high half. Enumerable at all because each slot stores its own key for the
    /// query-time check, so the perfect hash never has to be inverted.
    pub(super) fn iter(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        // `u64::MAX` needs both operands to be `u32::MAX`, so it is never a real key -- the same
        // fact `build` relies on to leave unused slots empty.
        self.entries
            .iter()
            .filter(|e| e.key != u64::MAX)
            .map(|e| (e.key, e.val))
    }

    #[inline]
    // from the key pair, returns the rank, the flags and the new id.
    pub fn get(&self, key: u64) -> u64 {
        let hash = splitmix64(key);
        let (index, bits) = filter_position(hash, self.filter.len());
        if self.filter[index] & bits != bits {
            return u64::MAX;
        }
        // A positive filter result still needs the exact key check below.
        let slot = self.mphf.index(&hash);
        let e = &self.entries[slot];
        if e.key == key { e.val } else { u64::MAX }
    }
}

#[cfg(test)]
mod test {
    use crate::models::bpe::{MergeMap, pair_map::MphfMap};

    #[test]
    fn empty_filter_and_false_positives_miss() {
        let empty = MphfMap::build(vec![], vec![]);
        assert_eq!(empty.get(1), u64::MAX);

        let mut table = MphfMap::build(vec![(1, 2), (1, 3)], vec![7, 8]);
        table.filter.fill(u64::MAX);
        assert_eq!(table.get(1u64 << 32 | 2), 7);
        assert_eq!(table.get(1u64 << 32 | 4), u64::MAX);
    }

    #[test]
    fn test_mphf() {
        let mut merges = MergeMap::new();
        merges.insert((1, 2), (1, 5));
        merges.insert((1, 5), (4, 1));

        let (keys, values): (Vec<(u32, u32)>, Vec<u64>) = merges
            .iter()
            .map(|((a, b), (rank, id))| ((*a, *b), (*rank as u64) << 32 | (*id as u64)))
            .unzip();
        let pair_table = MphfMap::build(keys, values);
        let value = 1u64 << 32 | 5_u64;
        assert_eq!(pair_table.get(1u64 << 32 | 2u64), value);
        assert_eq!(pair_table.get(1u64 << 32 | 3u64), u64::MAX);
        assert_eq!(pair_table.get(2u64 << 32 | 1u64), u64::MAX);
    }

    #[test]
    fn builds_with_dense_runs_in_both_halves() {
        let fixed = 1 << 20;
        let keys: Vec<_> = (0..2048)
            .flat_map(|id| [(fixed, id), (id, fixed)])
            .collect();
        let values: Vec<_> = (0..keys.len() as u64).collect();
        let pair_table = MphfMap::build(keys.clone(), values.clone());

        assert_eq!(pair_table.iter().count(), keys.len());
        for ((left, right), value) in keys.into_iter().zip(values) {
            assert_eq!(
                pair_table.get(u64::from(left) << 32 | u64::from(right)),
                value
            );
        }
        assert_eq!(pair_table.get(u64::from(fixed) << 32 | 2048), u64::MAX);
    }
}
