/// The default number of words a model's word cache holds.
///
/// BBT milestone 7 measured the miss path of the 248K-vocab BPE encode: of the 4.4%
/// pretokens that miss the 64K-slot cache on enwik9, ~54% are repeats the 64K table
/// evicted before their next occurrence, not unseen words (a 2M-slot table drops the
/// per-run merge count from 2.0M to ~138, and end-to-end +51% at 1t in the persistent-
/// cache regime, +12-15% on a single cold pass). 1M slots is the spec's L1 sizing
/// (~33 MB per scratch): it reaches the cold-pass miss floor (~905K first occurrences
/// per 200 MB) and keeps the warm regime within 3% of a 2M table. `BBT_WORD_CACHE_SLOTS`
/// overrides it for sweeps.
pub static DEFAULT_CACHE_CAPACITY: usize = 1_048_576;
