//! L0 pretoken cache (BBT milestone 6, spec §4.3/§5.1): a small **direct-mapped** table of the
//! hottest single-token pretokens, L1-resident, in front of the BPE model's vocab probe.
//!
//! The hierarchy it sits in (measured in milestone 5, `BBT-MERGE-PROFILE.md`): 85% of pretokens
//! are vocabulary entries answered by one fold probe, 10.6% are answered by the 64K-slot word
//! cache, and 4.4% reach a merge engine. The fold probe is a random access into the 248K-entry
//! vocab store; the L0 serves the *hottest* single-token pretokens — the ones that hit that probe
//! over and over — from a table small enough to stay in L1, at the cost of two loads and a
//! compare instead of a vocab-store probe.
//!
//! # Verification contract
//!
//! An entry is `(key, id)`, and a hit requires full 64-bit `key` equality — the same key the
//! vocab store itself verifies with. For words of ≤7 bytes the key **is** the word (packed bytes
//! plus the length in the top byte), so a hit is exact by construction. For longer words the key
//! carries a 56-bit hash plus the length tag — the same verification strength [`BucketVocabStore`]
//! accepts on every fold hit (`huggingface/tokenizers#2722` chose 64-bit keys over 32-bit for
//! exactly this reason); a 56-bit collision would return the wrong id, at the same vanishing
//! probability the reference pipeline already carries.
//!
//! # Entries
//!
//! Single token ids only, inserted from fold hits: the hot population of running text is
//! single-token ("the", " a", " in", …), and an L0 hit is by construction exactly a fold hit at
//! lower cost — the inserted id came from the fold probe's own answer. Multi-token hot words stay
//! in the word cache (they were never fold hits to begin with), so the L0 does not reshuffle the
//! word cache's population. Direct-mapped means last-write-wins per slot: a hot word re-inserts
//! on every occurrence, so it evicts whatever else lands on its slot and wins the slot back on
//! its next occurrence — the classic direct-mapped behavior, and the reason the table needs no
//! eviction bookkeeping at all.
//!
//! An empty slot has `key == 0`, which no pretoken key can be (a non-empty word puts its length,
//! ≥1, in the top byte).

/// A direct-mapped pretoken → single-token-id cache. See the module docs for the verification
/// contract and the entry policy.
pub struct L0Cache {
    keys: Box<[u64]>,
    ids: Box<[u32]>,
    mask: u64,
}

impl L0Cache {
    /// Slot count for the pipeline scratch: 4K entries × 12 B = 48 KB, inside L1 on the target
    /// cores with room to spare. The spec's range is 4K–16K; 16K × 12 B = 192 KB spills to L2,
    /// which is still one load short of the vocab store's, but L1 is the point.
    pub const DEFAULT_SLOTS: usize = 4096;

    pub fn new(slots: usize) -> Self {
        let n = slots.next_power_of_two().max(64);
        Self {
            keys: vec![0u64; n].into_boxed_slice(),
            ids: vec![0u32; n].into_boxed_slice(),
            mask: (n - 1) as u64,
        }
    }

    /// The slot a `(key, hash)` pair lands on — the same placement the word cache uses (low bits
    /// of the hash), so the two tables do not correlate their collisions.
    #[inline(always)]
    fn slot(&self, hash: u64) -> usize {
        (hash & self.mask) as usize
    }

    /// Look up a pretoken. A hit returns the id it fold-encodes to; the caller can emit it
    /// without touching the vocab store.
    #[inline(always)]
    pub fn probe(&self, key: u64, hash: u64) -> Option<u32> {
        let slot = self.slot(hash);
        if self.keys[slot] == key {
            Some(self.ids[slot])
        } else {
            None
        }
    }

    /// Record a fold hit. Last-write-wins: the slot takes the new entry unconditionally.
    #[inline(always)]
    pub fn insert(&mut self, key: u64, hash: u64, id: u32) {
        let slot = self.slot(hash);
        self.keys[slot] = key;
        self.ids[slot] = id;
    }

    pub fn slots(&self) -> usize {
        self.keys.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_then_insert_then_probe() {
        let mut l0 = L0Cache::new(64);
        assert_eq!(l0.probe(0x0100_0000_0000_0000, 7), None); // an empty slot never matches
        l0.insert(0x0100_0000_0000_0000, 7, 42);
        assert_eq!(l0.probe(0x0100_0000_0000_0000, 7), Some(42));
        // A different key in the same slot evicts; the old key no longer matches.
        l0.insert(0x0200_0000_0000_0000, 7, 43);
        assert_eq!(l0.probe(0x0100_0000_0000_0000, 7), None);
        assert_eq!(l0.probe(0x0200_0000_0000_0000, 7), Some(43));
        // A different hash lands elsewhere: the first key is still live there.
        assert_eq!(l0.probe(0x0100_0000_0000_0000, 7 + 64), None);
    }

    /// The hit path's cost: two L1 loads and a compare, no vocab store, no merge. Measured as
    /// ns/probe over a hot key set; on the M4 P-cores (~4.4 GHz) the 4–6 cycle target is
    /// ~0.9–1.4 ns. Run on demand: `cargo test -p tk-encode --release -- --ignored l0_hit_path`.
    #[test]
    #[ignore]
    fn l0_hit_path_cost() {
        use std::time::Instant;
        // A realistic hot set: 4K keys, probed in a Zipf-ish order over 10M probes.
        let mut l0 = L0Cache::new(L0Cache::DEFAULT_SLOTS);
        for i in 0..L0Cache::DEFAULT_SLOTS as u64 {
            let key = (i << 56) | (i.wrapping_mul(0x9E37_79B9_7F4A_7C15) & 0x00FF_FFFF_FFFF_FFFF);
            l0.insert(key, key.wrapping_mul(0xC2B2_AE3D_27D4_EB4F), i as u32);
        }
        let n = 10_000_000u64;
        let mut acc = 0u64;
        let t0 = Instant::now();
        for i in 0..n {
            // Hot-biased: the first 64 keys take 80% of the probes, like running text.
            let k = if i % 5 == 0 { (i / 5) % 64 } else { i % L0Cache::DEFAULT_SLOTS as u64 };
            let key = (k << 56) | (k.wrapping_mul(0x9E37_79B9_7F4A_7C15) & 0x00FF_FFFF_FFFF_FFFF);
            let hash = key.wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
            if l0.probe(key, hash).is_some() {
                acc += 1;
            }
        }
        let d = t0.elapsed();
        let ns = d.as_nanos() as f64 / n as f64;
        println!("l0 probe: {ns:.3} ns/probe (~{:.1} cycles @ 4.4 GHz), hits={acc}", ns * 4.4);
        assert!(acc > 0);
    }
}