# BBT milestone 5 — profiling the 248K-vocab BPE merge path

Status: findings + landed optimization (milestone 5 of the BBT track). Measured
2026-12-15 on the Apple M4 Max (64 GB), branch `0xClandestine/bbt-tokenizer`.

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
## Landed: the multipass rewrite (commit `perf: multipass BPE merge keeps pair values`)

`merge_multipass` now takes the pair-value array `convert_multipass` fills
and applies one globally-lowest-ranked pair per step: two table lookups per
merge (the pairs touching the merge site) plus an O(len) scan of the
values array, with inline shift loops instead of `copy_within` (the libc
memcpy dispatch on ~30-byte shifts profiled at 6% of encode time).
The SAFE-bit batching is gone; one-at-a-time global-min order is exactly
the hot/cold queue engine's semantics, so no result changes.

Counters after (same 200 MB run, stats build):

| counter | before | after |
|---|---|---|
| pair lookups | 85.1M | **31.6M** (-63%) |
| — dense grid | 60.2M | 19.7M |
| — MPHF | 24.9M | 11.9M |
| merge applications | — | 13.0M (6.6 per merged word) |
| checksum | `0cc938f4…` | identical |

The re-profile after the rewrite shows the cost moved, not vanished:
the sweep's self time dropped (23.9% -> 13.1%), but the MPHF chain
(`MphfMap::get` + `ptr_hash` + `ahash`) is now ~11% and the values/symbols
shifts ~3%. The lookup *count* is no longer the amplifier; per-lookup
latency (the ~4 MB MPHF slab is L3-resident) is what is left on the miss
path. That bounds further merge-engine work: the next lever on this path is
the miss *count* (the multi-level cache of spec §4.3), not the engine.

### Parity evidence

- New `engines_agree` tests pin multipass against the hot/cold queue engine:
  exhaustive over every word up to 5 bytes on a 6-symbol alphabet (93,312
  words), 20,000 seeded-random words up to 40 bytes, plus ladder words.
- Full tk-encode suite (229 tests) and tk-convert/tk-serialize/bitcannon
  suites pass (one pre-existing failure, `round_trip_preserves_ids_on_every_real_config`,
  is a missing `data/` fixture directory, fails identically on the clean tree).
- 200 MB subset checksum identical before/after (`fnv1a=0cc938f4a8210ca1
  count=54874653`).
- Full enwik9 checksum reproduces bit-for-bit at 1 thread and 16 threads:
  `fnv1a=1bb27409bc8babeb xor=00000000000207ca sum=2710312064928
  count=297685529`.
- GPT-2 fixture on enwik9 identical before/after: `fnv1a=b4f8a1666edc73a8
  count=312043861`.

### Measured throughput

All timings below are interleaved A/B (before/after alternating launch by
launch, median over repeats) on the M4 Max. The machine carried residual
system load during the session (two unrelated jobs plus a Spotlight pass),
which shows up as run-to-run spread — the A/B deltas, not the absolutes,
are the signal; absolute 16t numbers sit below the quiet-machine milestone-4
figures for the same reason.

| config | before | after | delta |
|---|---|---|---|
| 200 MB subset, 1t (n=24) | 0.210 GB/s med | 0.220 GB/s med | **+4.8%** |
| enwik9 full, 1t (n=18) | 0.220 GB/s med | 0.240 GB/s med | **+9.1%** |
| enwik9 full, 16t (n=12) | 1.185 GB/s med | 1.210 GB/s med | **+2.1%** (mean +5.2%) |

Checksums on every timed run, all bit-identical to the reference:
full corpus `fnv1a=1bb27409bc8babeb count=297685529` at 1t and 16t, subset
`fnv1a=0cc938f4a8210ca1 count=54874653`, GPT-2 `fnv1a=b4f8a1666edc73a8
count=312043861`.

The gain is modest because the profile bounded it: the rewrite removed the
lookup *amplification* (85M -> 31.6M lookups/run) but the remaining miss-path
cost is per-lookup latency (L3-resident MPHF slab) and the miss *count*
(2M/run, near-unique long-tail words). Both point past the merge engine:
wider dense grid or the multi-level cache (spec §4.3) are the next levers,
and neither is a merge-engine change.
