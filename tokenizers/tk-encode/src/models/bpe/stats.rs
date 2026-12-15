//! Merge-path counters for profiling (BBT milestone 5).
//!
//! Compiled **only** with the `bbt-stats` feature: without it every hook in the model and the
//! merge engines compiles away and the hot path is byte-identical to the default build. With it,
//! a handful of relaxed atomic counters record where pretokens go — fold hit, word-cache hit,
//! merge miss — and how much work the merge engines do. `bbt-bench --stats` prints them.
//!
//! The counters are process-wide, shared across the encode thread pool. They measure rates and
//! shares, never correctness; the parity contract does not depend on them.

use std::sync::atomic::{AtomicU64, Ordering};

/// Counter slots, named. Kept as one array so `reset` and `dump` walk a single list.
pub const NAMES: [&str; 15] = [
    "pretokens",         // non-empty pretokens presented to the model
    "pretoken_bytes",    // bytes of those pretokens
    "fold_hits",         // pretokens resolved by the single vocab probe, no merge
    "cache_hits",        // pretokens answered by the word cache (inline or spilled)
    "cache_misses",      // pretokens the word cache did not know
    "merge_multipass",   // words sent to the multipass engine
    "merge_queue",       // words sent to the hot/cold queue engine
    "merge_input_bytes", // bytes of words that reached a merge engine
    "multipass_passes",  // merge applications across all multipass words (one per merge)
    "pair_lookups",      // BpeTables::get_value calls
    "grid_lookups",      // of those, answered by the 512x512 dense grid
    "mphf_lookups",      // of those, answered by the perfect-hash map
    "cache_ins_le2",     // cache inserts whose encoding is 1-2 ids (inline-fit)
    "cache_ins_eq3",     // cache inserts whose encoding is exactly 3 ids
    "cache_ins_gt3",     // cache inserts whose encoding spills (> 3 ids)
];

pub static COUNTS: [AtomicU64; 15] = [const { AtomicU64::new(0) }; 15];

/// Index constants, so hooks read as named slots rather than magic numbers.
pub mod idx {
    pub const PRETOKENS: usize = 0;
    pub const PRETOKEN_BYTES: usize = 1;
    pub const FOLD_HITS: usize = 2;
    pub const CACHE_HITS: usize = 3;
    pub const CACHE_MISSES: usize = 4;
    pub const MERGE_MULTIPASS: usize = 5;
    pub const MERGE_QUEUE: usize = 6;
    pub const MERGE_INPUT_BYTES: usize = 7;
    pub const MULTIPASS_PASSES: usize = 8;
    pub const PAIR_LOOKUPS: usize = 9;
    pub const GRID_LOOKUPS: usize = 10;
    pub const MPHF_LOOKUPS: usize = 11;
    pub const CACHE_INS_LE2: usize = 12;
    pub const CACHE_INS_EQ3: usize = 13;
    pub const CACHE_INS_GT3: usize = 14;
}

/// Reads every counter and zeroes it, so a caller can bracket a region and print the delta.
pub fn take() -> [u64; 15] {
    let mut out = [0u64; 15];
    for (slot, counter) in out.iter_mut().zip(COUNTS.iter()) {
        *slot = counter.swap(0, Ordering::Relaxed);
    }
    out
}

/// Prints the counter deltas as one `key=value` line to stderr.
pub fn report(counts: &[u64; 15]) {
    report_labelled(counts, "bbt-stats");
}

/// [`report`] with a chosen label, so a harness can print several delta lines
/// (warm-up vs timed runs) without them reading as one run.
pub fn report_labelled(counts: &[u64; 15], label: &str) {
    let mut line = String::from(label);
    for (name, &value) in NAMES.iter().zip(counts.iter()) {
        line.push_str(&format!(" {name}={value}"));
    }
    eprintln!("{line}");
}
