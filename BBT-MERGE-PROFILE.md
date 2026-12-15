# BBT milestone 5 — profiling the 248K-vocab BPE merge path

Status: findings (milestone 5 of the BBT track). Measured 2026-12-15 on the
Apple M4 Max (64 GB), branch `0xClandestine/bbt-tokenizer`.

Machine and corpus as in `BBT-DESIGN.md` §2: enwik9, first 200 MB
(`~/.cache/bbt-corpus/`, outside the repo), Qwen4 tokenizer (248,044 vocab /
247,587 merges), release build, 1 thread, warm caches.

## Method

1. **Sampling profile**: `xctrace record --template 'Time Profiler'` (1 kHz,
   10 s) over a single-threaded `bbt-bench` run on the 200 MB subset, built
   with debug info (codegen unchanged). Aggregated leaf (self) time and
   in-stack (total) time per demangled symbol.
2. **Counters**: a new `bbt-stats` cargo feature on `tk-encode`
   (`models::bpe::stats`) hooks relaxed atomics into the fold probe, the word
   cache probe, the engine gate, the multipass pass loop, and
   `BpeTables::get_value`. With the feature off every hook compiles away; the
   two builds produce identical token streams (verified: same checksum on the
   subset). `bbt-bench --features stats` prints per-run deltas.

A cautionary note earned the hard way: `#[cfg(feature = ...)]` placed on the
`loop` *statement* of `merge_multipass` deletes the whole loop when the
feature is off — a stats-disabled build silently stopped merging entirely
(81.7M unmerged ids instead of 54.9M). Counters must never be able to change
codegen; the fix keeps every hook a standalone statement.

## Where the time goes (self time, encode-only samples)

The encode path is ~93% of samples; the bench's own checksum fold is the rest
(excluded below by renormalizing).

| share | where | what it is |
|---|---|---|
| ~16% | `BPE::tokenize_spans` (self) | span loop, cursor/capacity management, `unmap` extend, cache-insert bookkeeping |
| ~9% | `key_and_hash` + `BucketVocabStore::get_keyed_foldable` | the always-on fold probe: hash + one vocab probe per pretoken |
| ~8% | `MergeState::write` + `MergeState::step` + `merge_once` | the multipass sweep itself |
| ~5% | `WordCache::probe_emit_keyed` | word-cache probe (Swiss tag window + slot) |
| ~5% | `MphfMap::get` | perfect-hash pair lookup (pairs outside the dense grid) |
| ~3% | `BpeTables::get_value` | grid index + value load, branch to MPHF |
| ~12% | bitcannon pretokenizer (`cl100k`/`qwen4` + classify + emit) | milestone 6 territory |
| ~2% | `convert_bytes` + `push_symbol` | byte→symbol conversion + first pair ranking |

In-stack, everything under the BPE model (`tokenize_spans` + `merge_word` and
their callees) is ~58% of encode time; the pretokenizer ~12%; the rest is
pipeline glue and the harness. **The merge path is where the remaining gap
lives, as expected — and inside it, the multipass engine is everything.**

## What the counters say (per 200 MB run, warm)

| counter | value | reading |
|---|---|---|
| pretokens | 45.69M | mean 4.38 bytes |
| fold hits | 38.85M = **85.0%** | one vocab probe, no merge |
| word-cache hits | 4.84M = **10.6%** | probe, no merge |
| cache misses | 2.00M = **4.4%** | every one reaches a merge engine |
| multipass words | 1.978M | the gate sends ~all miss words here |
| queue words | 23K = **0.002%** | hot/cold queue is irrelevant on English text |
| merge input bytes | 16.7 MB | mean miss word 8.4 bytes |
| multipass passes | 10.89M | **5.50 passes per merged word** |
| pair lookups | 85.1M | **43 per miss word, 5.1 per input byte** |
| — dense grid | 60.2M = 70.7% | `top_index` + `top_values`, L2-resident |
| — MPHF | 24.9M = 29.3% | `MphfMap::get`, the expensive lookup |

Two stable facts fall out:

1. **The cache hierarchy is already doing its job.** 95.6% of pretokens never
   touch a merge engine. The 2M misses are the long tail: miss counts are
   identical run to run, i.e. the 64K-slot cache already retains every word
   that repeats within a run — the misses are distinct words.
2. **The miss path amplifies lookups ~5x.** A miss word averages 8.4 bytes
   and 5.5 multipass passes; each pass re-sweeps the whole word and re-looks-up
   every adjacent pair. 43 table lookups per miss word, where the information
   content is ~8 initial pair values + ~2 new pairs per merge (~20 total).
   Every lookup outside the grid is an MPHF probe; even grid hits are two
   dependent loads. At ~14 ns average per lookup this is the single biggest
   cost block in the pipeline.

## Why not the other candidate optimizations

- **Vectorized merge loop**: the sweep is a sequential dependence — each step's
  branch depends on a table load whose address depends on the previous symbol.
  There is no SIMD width to win here.
- **Residue-domain acceleration of pair ranking**: only 29% of lookups reach
  the MPHF, and a residue filter adds probes of its own. The problem is the
  *number* of lookups (5.1/byte), not the cost of any one kind.
- **L0 direct-mapped cache of most-frequent pretokens**: the misses are
  long-tail, near-unique words (fact 1 above). A "most frequent" table cannot
  catch words the existing 64K cache already fails to retain; it would only
  re-shuffle the 85% fold-hit population. (The multi-level cache of spec §4.3
  still has a role for *cold-start* and cross-run reuse, but it is not where
  this profile's time goes.)

## The optimization to land (next commit)

Kill the rescan amplification in `merge_multipass`, keeping the engine's
exactness contract:

- Conversion (`convert_multipass`) already looks up every initial adjacent
  pair exactly once and keeps only the minimum. Instead, **retain all L−1
  pair values** in a scratch array alongside the symbols.
- Then merge in strict global-minimum order, one pair at a time: after
  applying the minimum pair at position *i*, only the ≤2 pairs adjacent to
  the merge site change; re-look those up (2 loads) and shift the values
  array. The next minimum is found by an O(L) scan of the in-register/L1
  values array — no table access, no full re-sweep.
- Lookup count per miss word drops from ~43 to ~(L−1) + 2·merges ≈ 20, and
  the random-access fraction of the work roughly halves.
- Exactness: strict global-min order *is* the semantics the hot/cold queue
  engine implements (and the two engines are pinned against each other by
  tests); the SAFE-bit batching in the old sweep was an optimization whose
  exactness the SAFE construction guarantees equals one-at-a-time order, so
  dropping batching changes no result. Bit-identity is re-proven by the
  existing test suite plus the full-corpus checksum.

Expected payoff bounded by the profile: the multipass engine is ~24% of
encode time (sweep + its lookups + conversion); halving its lookups and
removing the per-pass re-sweep should recover a large fraction of that on the
single-core path, which is what scales to 16 threads.

## Baseline numbers carried into this milestone

200 MB subset, 1 thread, warm, stats off: **0.19 GB/s** (checksum
`fnv1a=0cc938f4a8210ca1 count=54874653`). The stats-instrumented build runs
~10% slower (atomics on the hot path) and is for counting only, never timing.