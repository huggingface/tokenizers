//! Multipass merging, for short words (pretokens)
//!
//! For short words, running BPE naively can be faster than using a more complex data structure.
//!
//! # The algorithm
//!
//! BPE applies merges in strict rank order: the lowest-ranked legal pair in the word merges
//! first, and the pairs a merge creates join the competition. This engine keeps the word's
//! adjacent-pair merge values in a scratch array beside the symbols — `pair_values[k]` is the
//! packed value of the pair `(symbols[k], symbols[k + 1])` — and repeats:
//!
//! 1. Scan the values array for the lowest-ranked pair (leftmost wins ties). An `u64::MAX`
//!    value means the pair does not merge, so nothing to find ends the word.
//! 2. Apply that one merge: the product takes the left symbol's slot and the tail shifts one
//!    left (an inline shift, no allocation and no libc memcpy dispatch).
//! 3. Only the pairs touching the merge site changed, so only those two are re-looked-up in the
//!    tables; the rest of the values array slides one slot left.
//!
//! The values array is filled for free by the conversion pass: `convert_multipass` already looks
//! up every initial adjacent pair exactly once to rank them, and it now keeps all of them instead
//! of only the minimum. From there each merge costs two table lookups plus an O(len) scan of an
//! array that never leaves L1 — where the previous pass-based engine re-swept the whole word and
//! re-looked-up every pair on every pass (measured on enwik9: 5.5 passes and 43 table lookups
//! per merged word, against ~20 here; see `BBT-MERGE-PROFILE.md`).
//!
//! # Why one merge at a time is exact
//!
//! The old engine could batch: when a pair's `SAFE` bit says its product cannot take part in a
//! cheaper merge than the one being applied, one pass merged every occurrence of the target.
//! Batching was an optimization whose result the SAFE construction guarantees equals applying
//! merges one at a time in global-minimum order — and one-at-a-time *is* the semantics the
//! hot/cold queue engine implements. So dropping the batching changes no result: the token
//! stream is bit-identical, and the `SAFE` bit itself stays in the table format, computed as
//! before. [`engines_agree`] below pins the two engines against each other on generated words.
//!
//! # The packed merge value
//!
//! Each value is the `u64` `BpeTables::get_value` returns: rank in the high 32 bits, the SAFE bit
//! at bit 30, the product's internal id in the low 30 bits. `u64::MAX` means the pair does not
//! merge. Rank sits in the high half so comparing whole values compares ranks, and the scan over
//! the values array needs no decode.
use crate::models::bpe::tables::{BpeTables, ID_MASK};
#[cfg(feature = "bbt-stats")]
use std::sync::atomic::Ordering;

/// What [`BpeTables::get_value`] returns for a pair that does not merge.
const NOT_LEGAL: u64 = u64::MAX;

/// Iteratively merges a word in place until it has no legal merge left.
///
/// `symbols` holds the word as internal ids; `pair_values` holds the merge value of every
/// adjacent pair, as filled by `convert_multipass` (one entry per pair, in word order). Both end
/// up holding the merged word.
pub(super) fn merge_multipass(tables: &BpeTables, symbols: &mut Vec<u32>, pair_values: &mut [u64]) {
    let mut len = symbols.len();
    if len < 2 {
        return;
    }
    loop {
        #[cfg(feature = "bbt-stats")]
        crate::models::bpe::stats::COUNTS[crate::models::bpe::stats::idx::MULTIPASS_PASSES]
            .fetch_add(1, Ordering::Relaxed);

        // The lowest-ranked pair, leftmost on ties: a strict `<` over the array keeps the first
        // minimum it meets. `usize::MAX` means nothing in the word merges. `take` instead of a
        // slice keeps the bounds check out of the loop; `len - 1` never passes the array's end,
        // since every merge shrinks both together.
        let mut best = usize::MAX;
        let mut best_value = NOT_LEGAL;
        for (index, &value) in pair_values.iter().take(len - 1).enumerate() {
            if value < best_value {
                best_value = value;
                best = index;
            }
        }
        if best == usize::MAX {
            break;
        }

        let product = (best_value & ID_MASK) as u32;
        // Look up the two pairs the merge creates *before* anything moves: they read
        // `symbols[best - 1]` and `symbols[best + 2]`, both still in place.
        let left = (best > 0).then(|| tables.get_value(&symbols[best - 1], &product));
        let right = (best + 2 < len).then(|| tables.get_value(&product, &symbols[best + 2]));

        // Rewrite the word: the product takes the left symbol's slot, the tail shifts one left.
        // An explicit loop, not `copy_within`: the shift is a few dozen bytes at most, and the
        // libc memcpy dispatch costs more than the copy it saves (profiled: `memmove` was 6% of
        // encode time on enwik9 when these shifts went through it). Ascending order is safe:
        // every read of `symbols[best + 2 + k]` precedes the write that overwrites it.
        symbols[best] = product;
        for k in (best + 2)..len {
            symbols[k - 1] = symbols[k];
        }
        len -= 1;

        // Rewrite the values: everything right of the merge slides one slot left (the pairs it
        // describes are unchanged, just re-indexed), then the two refreshed pairs land at their
        // new slots. `len` is already the new symbol count, so `pair_values[..len - 1]` is the
        // new pair range; the right pair exists exactly when `best + 1 < len` after the shift.
        for k in (best + 1)..len {
            pair_values[k - 1] = pair_values[k];
        }
        if best > 0
            && let Some(value) = left
        {
            pair_values[best - 1] = value;
        }
        if best + 1 < len
            && let Some(value) = right
        {
            pair_values[best] = value;
        }
    }
    symbols.truncate(len);
}

/// Pins the two merge engines against each other: on every word tried, the multipass engine and
/// the hot/cold queue engine must produce the same internal ids. The gate in `BPE::merge_word`
/// splits words by length, so which engine a word reaches is a property of the word — and a
/// change to one engine may not change what it emits relative to the other.
#[cfg(test)]
mod engines_agree {
    use super::merge_multipass;
    use crate::models::bpe::merge_hot_cold_queue::{QueueScratch, merge_with_queue};
    use crate::models::bpe::{BPE, BpeConfig, MergeMap, Vocab};

    /// A byte-level toy model with a merge ladder that creates overlaps, ties, and chains:
    /// a-b-c-d-e plus ab, bc, abc, bcd, abcd, abcde.
    fn toy_model() -> BPE {
        let vocab: Vocab = [
            ("a", 0),
            ("b", 1),
            ("c", 2),
            ("d", 3),
            ("e", 4),
            ("ab", 5),
            ("bc", 6),
            ("abc", 7),
            ("bcd", 8),
            ("abcd", 9),
            ("abcde", 10),
        ]
        .iter()
        .map(|&(s, i)| (s.to_string(), i))
        .collect();
        // Rank order matters: each merge's product must exist in the vocab.
        let merges: Vec<(String, String)> = vec![
            ("a".into(), "b".into()),
            ("b".into(), "c".into()),
            ("bc".into(), "d".into()),
            ("ab".into(), "c".into()),
            ("abc".into(), "d".into()),
            ("abcd".into(), "e".into()),
        ];
        BPE::from_config(BpeConfig {
            vocab,
            merges,
            byte_level: true,
            ..BpeConfig::default()
        })
        .unwrap()
    }

    /// Merge `word` with both engines and assert the internal-id streams are identical.
    fn check(model: &BPE, word: &str) {
        let mut multipass = Vec::new();
        let mut values = Vec::new();
        model.convert_multipass(word, &mut multipass, &mut values);
        merge_multipass(&model.tables, &mut multipass, &mut values);

        let mut queued = Vec::new();
        let mut scratch = QueueScratch::default();
        model.convert_queue(word, &mut queued, &mut scratch);
        merge_with_queue(&model.tables, &mut queued, &mut scratch);

        assert_eq!(
            multipass, queued,
            "engines disagree on {word:?}: multipass {multipass:?} vs queue {queued:?}"
        );
    }

    /// A seeded LCG: deterministic across machines, so the pinning never flakes.
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 11
        }
    }

    #[test]
    fn engines_agree_on_generated_words() {
        let model = toy_model();
        // The alphabet deliberately includes `f`, which is in no vocab entry: unknown bytes take
        // the drop/unk path through the conversion, which both engines share.
        let alphabet = [b'a', b'b', b'c', b'd', b'e', b'f'];
        let mut rng = Lcg(20261215);

        // Exhaustive over every word up to 5 bytes (93,312 words: all merge chains, ties, and
        // dead ends of the toy model), then random words up to 40 bytes for the long-word
        // behavior the queue engine owns.
        for len in 1..=5usize {
            let mut word = Vec::with_capacity(len);
            let total = alphabet.len().pow(len as u32);
            for code in 0..total {
                let mut rest = code as u64;
                word.clear();
                for _ in 0..len {
                    word.push(alphabet[(rest % alphabet.len() as u64) as usize]);
                    rest /= alphabet.len() as u64;
                }
                check(&model, std::str::from_utf8(&word).unwrap());
            }
        }
        for _ in 0..20_000 {
            let len = 1 + (rng.next() % 40) as usize;
            let word: Vec<u8> = (0..len)
                .map(|_| alphabet[(rng.next() % alphabet.len() as u64) as usize])
                .collect();
            check(&model, std::str::from_utf8(&word).unwrap());
        }
    }

    #[test]
    fn engines_agree_on_ladder_words() {
        let model = toy_model();
        for word in [
            "abcde", "abcd", "abc", "ab", "bcde", "bc", "cde", "cd", "de", "d", "e", "ababc",
            "abcabc", "abab", "bcbcd", "abcdabcd", "eeee", "abcdef", "fabcdef",
        ] {
            check(&model, word);
        }
    }
}
