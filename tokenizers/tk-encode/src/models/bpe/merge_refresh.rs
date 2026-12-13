//! Neighbour-refresh merging, for medium words: too long for multipass's re-sweeps, too short to
//! pay for the hot/cold queue's heap.
//!
//! The word is two parallel arrays: `symbols`, and `values[i]`, the packed merge value of the pair
//! `(symbols[i], symbols[i + 1])`. Each step finds the leftmost lowest value with one linear scan,
//! writes the product over the pair's left symbol, closes the gap left by the right symbol in both
//! arrays, and looks up the only two pairs that changed: the product with its left and right
//! neighbours.
//!
//! The queue engine spends a merge on a pop, a stale check and up to two heap pushes, each a
//! data-dependent branch; here the scan is a fixed-trip loop whose minimum is kept with
//! conditional moves, and the gap is closed with one short copy. Exact BPE order is kept because
//! values compare rank first, ranks are unique per pair, and the strict `<` keeps the leftmost of
//! equal values -- the same occurrence the queue's `rank << 32 | index` key picks.
use crate::models::bpe::tables::{BpeTables, ID_MASK};

const NO_MERGE: u64 = u64::MAX;

/// Merges `symbols` in place, `values` holding the packed value of each adjacent pair
/// (`values.len() + 1 == symbols.len()`, or both empty).
pub(super) fn merge_refresh(tables: &BpeTables, symbols: &mut Vec<u32>, values: &mut Vec<u64>) {
    let mut n = values.len();
    debug_assert!(symbols.len() == n + 1 || (n == 0 && symbols.len() <= 1));
    while n > 0 {
        // Resliced so the scan and the moves below carry no bounds checks against `len`.
        let vals = &mut values[..n];
        let mut best = vals[0];
        let mut at = 0usize;
        for (i, &v) in vals.iter().enumerate().skip(1) {
            // `select_unpredictable` keeps this a cmov: which pair is lowest is data, not pattern.
            let lower = v < best;
            best = std::hint::select_unpredictable(lower, v, best);
            at = std::hint::select_unpredictable(lower, i, at);
        }
        if best == NO_MERGE {
            break;
        }
        let product = (best & ID_MASK) as u32;
        let syms = &mut symbols[..n + 1];
        syms[at] = product;
        // Close the gap: the right symbol of the pair, and the pair's own value, go away.
        syms.copy_within(at + 2.., at + 1);
        vals.copy_within(at + 1.., at);
        n -= 1;
        if at > 0 {
            vals[at - 1] = tables.get_value_f::<true>(&syms[at - 1], &product);
        }
        if at < n {
            vals[at] = tables.get_value_f::<true>(&product, &syms[at + 1]);
        }
    }
    symbols.truncate(n + 1);
    values.truncate(n);
}
