//! The residue-indexed retention tier (BBT milestone 7, spec §4.3/§5.1).
//!
//! A compact pretoken→ids cache that sits behind the same [`ProbeEmit`] interface as the
//! Swiss-table [`WordCache`](crate::utils::word_cache::WordCache), so the BPE model does not
//! branch on cache level. Built as the milestone-7 A/B candidate for the word-cache default:
//! the Swiss slot is 32 B (a 24 B payload plus `align(32)` line-containment padding), while
//! this tier packs **16 B entries, four ways per 64 B group** — one cache line per probe —
//! holding 1M entries in 16 MB instead of 33 MB.
//!
//! # Shape
//!
//! - **Coarse residue → probe**: the group index is the word's hash reduced mod the group
//!   count (`hash & (groups - 1)`). The spec names prime moduli (2^31−1, 2^31−3, …); a real
//!   modular reduction is a division per pretoken, and `key_and_hash` already produces a
//!   bijective `mix` (short words) / ahash (long words) — masking it keeps the component
//!   carry-free and the probe branch-free, at the same uniformity. Deviation documented.
//! - **Fine residue → confirmation**: the stored 64-bit key is the word's own lookup key —
//!   the word's bytes + length for ≤7-byte words (exact, injective), a 56-bit hash slice +
//!   length byte for longer words (the same verification the Swiss cache already gives them).
//!   Four keys are compared per group before any ids leave the tier; collisions resolve here,
//!   in the key domain, before any payload is read.
//! - **Empty**: `key == 0` is the empty marker. Every real key has its top byte ≥ 1 (the
//!   length for short words, 8..=255 for long ones), so the sentinel is collision-free —
//!   no tag row needed, which is what keeps the entry at 16 B.
//! - **Payload**: a hit emits at most two ids inline, stored contiguously (`id0`, `id1`).
//!   A one-id encoding stores `u32::MAX` in `id1` — ids are < 2^30 system-wide (the merge
//!   value format's `ID_MASK` asserts the same bound at table build), so the sentinel can
//!   never be a real id, and the pair stays a borrowable slice on both probe paths. Encodings
//!   of three or more ids are **not cached** by this tier (measured: 59.6% of fills on enwik9 —
//!   the A/B prices that coverage gap against the footprint and probe-shape wins).
//! - **Eviction**: a miss inserts into the group's first empty way; a full group evicts way
//!   `(hash >> 32) & 3`, scattering replacements instead of biasing way 0.
//!
//! # What this tier is not
//!
//! It has no spill buffer and no window: retention is four ways deep, against the Swiss
//! table's sixteen-slot window, and the long-tail encodings it refuses to cache keep missing.
//! The milestone-7 A/B (`BBT-M7-REPORT.md`) measures whether the 16 MB footprint and the
//! single-line probe beat the 33 MB Swiss table at equal entry count. The L0 lesson applies:
//! a cache tier on the hot loop is trusted only after an end-to-end A/B, never on hit-rate
//! numbers alone.

use crate::utils::word_cache::{InsertPlacement, Lookup, ProbeEmit};

/// Ways per group. A group is `WAYS * 16 B = 64 B` — exactly one cache line, so a probe is
/// one line read and four key compares.
const WAYS: usize = 4;

/// The `id1` of a one-id encoding. Valid ids are < 2^30 everywhere in this pipeline, so the
/// sentinel can never be mistaken for one.
const ID_SENTINEL: u32 = u32::MAX;

/// A 16-byte cache entry: the word's key, then its one- or two-id encoding.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Default)]
struct ResidueEntry {
    /// The word's lookup key. `0` is the empty marker — every real key carries a nonzero top
    /// byte (length for short words, 8..=255 for long ones), so the sentinel never collides.
    key: u64,
    /// The encoding's first id.
    id0: u32,
    /// The encoding's second id, or [`ID_SENTINEL`] when the encoding is one id. `id0` and
    /// `id1` are adjacent, so a hit's ids are a contiguous slice of the entry.
    id1: u32,
}

/// The residue-indexed retention tier: a drop-in replacement for [`WordCache`](crate::utils::word_cache::WordCache)
/// behind the same probe/emit/insert interface.
///
/// [`WordCache`]: crate::utils::word_cache::WordCache
pub struct ResidueCache {
    entries: Box<[ResidueEntry]>,
    group_mask: usize,
}

impl<'a> ResidueCache {
    /// `num_slots` entries, rounded down to a whole number of [`WAYS`]-sized groups (at least
    /// one group). A power-of-two group count keeps the placement a mask.
    pub fn new(num_slots: usize) -> Self {
        let groups = (num_slots / WAYS).max(1).next_power_of_two();
        Self {
            entries: vec![ResidueEntry::default(); groups * WAYS].into_boxed_slice(),
            group_mask: groups - 1,
        }
    }

    #[inline]
    fn group_of(&self, hash: u64) -> usize {
        (hash as usize) & self.group_mask
    }

    /// Looks a word up and, on a hit, writes its ids through `destination`.
    ///
    /// # Safety
    ///
    /// Identical contract to [`WordCache::probe_emit_keyed`](crate::utils::word_cache::WordCache::probe_emit_keyed):
    /// `destination` must be valid for writes of [`MAX_INLINE_IDS`](crate::utils::word_cache::MAX_INLINE_IDS)
    /// `u32`s — the hit path fills both id lanes unconditionally, so the room has to be there
    /// even when only one id counts.
    #[inline]
    pub unsafe fn probe_emit_keyed(
        &'a self,
        key: u64,
        hash: u64,
        destination: *mut u32,
    ) -> ProbeEmit<'a> {
        let base = self.group_of(hash) * WAYS;
        // SAFETY: `group_of` masks with `group_mask`, so `base + way` is inside the table.
        let group = unsafe { self.entries.as_ptr().add(base) };
        for way in 0..WAYS {
            // SAFETY: the group holds exactly `WAYS` entries.
            let entry = unsafe { *group.add(way) };
            if entry.key == key {
                let len = usize::from(entry.id1 != ID_SENTINEL) + 1;
                // SAFETY: the caller guarantees room for MAX_INLINE_IDS >= 2 lanes; lane 1 is
                // dead when len == 1 (it carries the sentinel) and the caller counts only `len`.
                unsafe {
                    destination.write(entry.id0);
                    destination.add(1).write(entry.id1);
                }
                return ProbeEmit::Wrote(len);
            }
        }
        ProbeEmit::Miss(self.miss_placement(key, hash))
    }

    /// The single-word path's probe. A hit hands out the entry's contiguous id pair, so this
    /// path keeps the cache's full value.
    #[inline]
    pub fn lookup_keyed(&'a self, key: u64, hash: u64) -> Lookup<'a> {
        let base = self.group_of(hash) * WAYS;
        for way in 0..WAYS {
            let entry = &self.entries[base + way];
            if entry.key == key {
                let len = usize::from(entry.id1 != ID_SENTINEL) + 1;
                // SAFETY: `entry` borrows the table for `'a` (an immutable borrow rules out the
                // `&mut self` that `insert` needs, so the entry cannot move or be overwritten
                // for as long as the slice lives), and `id0`/`id1` are adjacent in a `repr(C)`
                // struct, so the pair is one contiguous slice of `len` u32s.
                let ids = unsafe { std::slice::from_raw_parts(&entry.id0 as *const u32, len) };
                return Lookup::Hit(ids);
            }
        }
        Lookup::Miss(self.miss_placement(key, hash))
    }

    /// [`Self::lookup_keyed`] from the word's bytes, for callers that hold a word and not a key.
    #[inline]
    pub fn lookup(&self, word: &[u8]) -> Lookup<'_> {
        let (key, hash) = crate::vocab::bucket_vocab_store::key_and_hash(word);
        self.lookup_keyed(key, hash)
    }

    /// Where a miss inserts: the group's first empty way, else a hash-scattered victim.
    #[inline]
    fn miss_placement(&self, key: u64, hash: u64) -> InsertPlacement {
        let base = self.group_of(hash) * WAYS;
        let mut victim = base + ((hash >> 32) as usize & (WAYS - 1));
        for way in 0..WAYS {
            // SAFETY: `base + way` is inside the table, as above.
            if unsafe { *self.entries.as_ptr().add(base + way) }.key == 0 {
                victim = base + way;
                break;
            }
        }
        InsertPlacement::residue(victim, key)
    }

    /// Caches a word's ids. Encodings longer than two ids are refused: this tier has no spill
    /// buffer, and the refused population's share is one of the A/B's two priced variables.
    pub fn insert(&mut self, placement: InsertPlacement, ids: impl ExactSizeIterator<Item = u32>) {
        let len = ids.len();
        #[cfg(feature = "bbt-stats")]
        {
            use crate::models::bpe::stats::idx;
            let slot = if len <= 2 {
                idx::CACHE_INS_LE2
            } else {
                idx::CACHE_INS_GT3
            };
            crate::models::bpe::stats::COUNTS[slot].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        if len > 2 {
            return;
        }
        let mut it = ids;
        let id0 = it.next().unwrap_or(0);
        let id1 = if len == 2 { it.next().unwrap_or(0) } else { ID_SENTINEL };
        debug_assert!(id0 < ID_SENTINEL && id1 < ID_SENTINEL, "ids must fit under the sentinel");
        // SAFETY: the placement's index came from `miss_placement`, which only produces
        // in-table indices; `insert` is the only writer and runs between a probe and its
        // placement on the same thread.
        let at = placement.index();
        assert!(at < self.entries.len());
        self.entries[at] = ResidueEntry {
            key: placement.key(),
            id0,
            id1,
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vocab::bucket_vocab_store::key_and_hash;

    fn probe(cache: &ResidueCache, word: &[u8]) -> Option<(usize, Vec<u32>)> {
        let (key, hash) = key_and_hash(word);
        let mut out = [0u32; 3];
        // SAFETY: the test hands over a three-lane buffer, the tier's documented contract.
        match unsafe { cache.probe_emit_keyed(key, hash, out.as_mut_ptr()) } {
            ProbeEmit::Wrote(n) => Some((n, out[..n].to_vec())),
            _ => None,
        }
    }

    fn store(cache: &mut ResidueCache, word: &[u8], ids: &[u32]) {
        let (key, hash) = key_and_hash(word);
        if let Lookup::Miss(at) = cache.lookup_keyed(key, hash) {
            cache.insert(at, ids.iter().copied());
        }
    }

    #[test]
    fn one_and_two_id_words_round_trip() {
        let mut cache = ResidueCache::new(1024);
        store(&mut cache, b"alpha", &[7]);
        store(&mut cache, b"beta", &[9, 11]);
        assert_eq!(probe(&cache, b"alpha"), Some((1, vec![7])));
        assert_eq!(probe(&cache, b"beta"), Some((2, vec![9, 11])));
        assert_eq!(probe(&cache, b"gamma"), None);
    }

    #[test]
    fn three_id_words_are_refused() {
        let mut cache = ResidueCache::new(1024);
        store(&mut cache, b"long", &[1, 2, 3]);
        assert_eq!(probe(&cache, b"long"), None);
    }

    #[test]
    fn distinct_words_in_one_group_stay_distinct() {
        // One group (a 4-entry table), four distinct words — every key compare happens
        // inside a single 64 B line, and no way may answer for another's word.
        let mut cache = ResidueCache::new(4);
        let words: Vec<Vec<u8>> = (0..4u32)
            .map(|i| format!("w{i}xxxxxxxx").into_bytes())
            .collect();
        for (i, w) in words.iter().enumerate() {
            store(&mut cache, w, &[i as u32, i as u32 + 100]);
        }
        for (i, w) in words.iter().enumerate() {
            assert_eq!(
                probe(&cache, w),
                Some((2, vec![i as u32, i as u32 + 100])),
                "{w:?} lost its slot"
            );
        }
        // A word that was never stored must not answer with any of theirs.
        assert_eq!(probe(&cache, b"v4xxxxxxxx"), None);
    }

    /// The one hard promise, churned: the tier may forget a word, it must never answer with
    /// another word's ids.
    #[test]
    fn a_hit_never_returns_another_words_ids() {
        let mut cache = ResidueCache::new(256);
        let mut expected: Vec<(Vec<u8>, Vec<u32>)> = Vec::new();
        for i in 0..2000usize {
            let word = format!("k{i}").into_bytes();
            // No two words share an id, so a wrong hit cannot pass by luck.
            let ids = vec![i as u32 * 4, i as u32 * 4 + 1];
            store(&mut cache, &word, &ids);
            expected.push((word, ids));
        }
        let mut live = 0;
        for (word, ids) in &expected {
            if let Some(hit) = probe(&cache, word) {
                assert_eq!(hit, (ids.len(), ids.clone()), "{word:?}");
                live += 1;
            }
        }
        assert!(live > 0, "everything was evicted, the test proves nothing");
    }

    #[test]
    fn a_full_group_evicts_and_the_tier_keeps_working() {
        let mut cache = ResidueCache::new(4); // one group, four ways
        for i in 0..4u32 {
            store(&mut cache, &format!("a{i}").into_bytes(), &[i]);
        }
        store(&mut cache, b"b5", &[55]);
        assert_eq!(probe(&cache, b"b5"), Some((1, vec![55])));
        // The table still serves exact keys after churn.
        for i in 0..4u32 {
            let w = format!("a{i}").into_bytes();
            let hit = probe(&cache, &w);
            assert!(hit.is_none() || hit == Some((1, vec![i])), "{w:?}: {hit:?}");
        }
    }
}