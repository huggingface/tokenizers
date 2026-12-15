# BBT milestone 7 — the miss path, quantified; the residue tier, measured; the cache default, landed

Status: milestone 7 of the BBT track, measured 2026-12-15 on the Apple M4 Max
(64 GB, 546 GB/s peak DRAM, 12 P-cores + 4 E-cores), branch `0xClandestine/bbt-tokenizer`,
local commits only. Machine carried light background load (~0.7–0.9) for most of the
session; as in milestones 5–6, the A/B deltas are the signal, the absolutes sit below
quiet-machine figures.

Corpora and tokenizer as in `BBT-DESIGN.md` §2: enwik9 (1 GB) + the 200 MB subset
(`~/.cache/bbt-corpus/`), Qwen4 (248,044 vocab / 247,587 merges), GPT-2 fixture.

**Headline**: the milestone-5 claim that the merge misses are "near-unique long-tail
words" is refuted. ~54% of them are repeats the 64K-slot word cache evicted before
their next occurrence. Landing the retention tier at the spec's L1 sizing (1M slots)
is the largest single win of the track so far: **+49.4% end-to-end at 1t** (warm
regime), **+14.8% on a single cold pass**, +2.2% at 16t — with every checksum
bit-identical. The residue-indexed L1 tier the brief asked for was built to spec
shape and measured: it loses in every regime (−30% vs the landed table at 1t warm,
−3.9% vs the M6 baseline at 16t) and was reverted. The miss-count lever is now
closed: what remains on the merge path is first-occurrence work, which no cache can
avoid.

## 1. Quantifying the miss path (the brief's step 1)

### 1.1 What the misses actually are

The milestone-5 report recorded the cache hierarchy (fold 85.0% / word-cache 10.6% /
merge misses 4.4% on enwik9-200m) and inferred "the misses are distinct words" from
the miss count being identical run to run. That inference does not hold: the cache
trajectory is deterministic, so an evicted-repeat population reproduces the same count
just as an unseen-word population does. The brief's cache-size sweep settles it —
`BBT_WORD_CACHE_SLOTS` (new override, commit `ae663845`) sizes the per-scratch table
without a config round trip:

| slots | regime | cache misses / run | pair lookups / run | MPHF lookups | 200MB 1t GB/s |
|---|---|---|---|---|---|
| 65,536 (M6 default) | warm | 2.002M | 31.6M | 11.9M | 0.240 |
| 65,536 | cold (warm-up pass) | 2.001M | 31.6M | 11.9M | 0.236 |
| 1,048,576 | warm | 66K | 1.07M | 0.42M | 0.359 |
| 1,048,576 | cold | 911K | 15.0M | 5.9M | 0.271 |
| 2,097,152 | warm | **138** | 2.2K | 0.9K | 0.371 |
| 2,097,152 | cold | 905K | 14.9M | 5.9M | 0.264 |
| 4,194,304 | warm | **0** | 0 | 0 | — (stats build) |

("cold" = the bench's warm-up pass: a single encode over a fresh cache — the
single-pass regime; "warm" = the timed repeats, where the pooled scratch carries the
cache across passes. At 64K slots the churn is ~100x over-committed and every pass
behaves cold; at 1M+ the warm state survives.)

The decomposition falls out of the cold-pass numbers:

- **D ≈ 905–911K distinct cache-eligible words per 200 MB** (the 1M-slot cold miss
  count is the first-occurrence floor: 911K; it does not fall further at 2M slots).
  At 1 GB, D ≈ 2.79M — distinct words grow sub-linearly with corpus size.
- **R ≈ 5.93M repeat occurrences per 200 MB** (6.84M cache-eligible pretokens − D).
- Of the 64K baseline's 2.002M misses per run: **~911K (46%) are first occurrences
  — unavoidable for any cache** (a word must be seen before it can be cached) — and
  **~1.09M (54%) are repeats evicted before their next occurrence — recoverable**.
  The 64K table retains ~82% of repeats; 1M slots retain ~99%+; 2M slots, ~100%.

The misses are not "near-unique long-tail words whose cost is per-lookup latency"
(milestone 5's reading). They are half first-occurrence floor, half a retention-window
failure — and the window is a table-size knob.

### 1.2 What the miss path costs in time

Fresh Time Profiler run (1 kHz, 21.96 s, full enwik9, 1t, 64K default, `profiling`
profile — release codegen + debug info), leaf/in-stack aggregation over 21,960 samples;
encode is 90.2% of the trace:

| component | share of encode time | reading |
|---|---|---|
| BPE model (`tokenize_spans` in-stack) | 79% | |
| — **miss path** (`merge_word` in-stack: conversion + engines + all pair lookups) | **~38%** | ~48% of the model's time |
| — fold probe + key/hash | ~17.5% | paid by every pretoken |
| — word-cache probe + hit emit | ~7.3% | paid by the 15% non-fold |
| — span-loop glue | ~19% | cursor/capacity/unmap bookkeeping |
| pretokenizer (bitcannon qwen4 + classify) | ~18% | |
| harness checksum fold | ~4% | outside encode |

Cross-check: deleting ~97% of the miss work (2M slots, warm) shrinks runtime to 64.7%
of baseline — consistent with a ~35–38%-of-runtime miss path. The miss path is far
from a small share: the brief's pivot condition (step 1) does not fire, and the
retention finding above is the lever it points at.

### 1.3 Fill composition (what a tier must store)

New stats-only counters (`cache_ins_le2/eq3/gt3`, commit `132a79bf`), cold pass,
200MB: of the 911K cache inserts, **40.4% encode to 1–2 ids, 36.2% to exactly 3,
23.4% to 4+** (the spill population). Any compact cache tier must price this gap;
section 3 does.

## 2. What landed — the retention tier at the spec's L1 sizing

`perf: word cache default 64K -> 1M slots` (commit `c96d608c`): `DEFAULT_CACHE_CAPACITY`
65,536 → 1,048,576. The spec §4.3 L1 tier is "sized 100K–1M entries"; the measurement
says the existing Swiss-table structure at that sizing *is* the tier — its 16-slot
window, inline-3 ids, and spill buffer already implement the hit/miss/insert contract,
and the only thing missing was the slot count. Memory: ~33 MB per scratch (16 MB tags
+ slots), per-thread; 16 threads ≈ 0.5 GB.

Measured (interleaved A/B, median of launches, checksum verified on every run):

| config | 1t 200MB warm | 1t cold | 16t 1GB warm |
|---|---|---|---|
| 64K (M6 baseline) | 0.240 GB/s | 0.236 | 2.185 GB/s |
| **1M (landed)** | **0.359 (+49.4%)** | **0.271 (+14.8%)** | **2.233 (+2.2%)** |
| 2M | 0.371 (+54.6%) | 0.264 | 2.203 (+1.1%) |

2M is +2.8% over 1M at 1t for double the memory; 1M is the spec sizing and keeps
97% of the 2M win, so 1M is the default. `BBT_WORD_CACHE_SLOTS` stays for sweeps.

The 16t gain is small because at 16 threads the pipeline stops being miss-latency-bound
and starts contending on the shared structures every pretoken touches: 212.7M fold
probes per 1GB run against the shared `BucketVocabStore` (MPHF slab + buckets), across
16 cores. Deleting the miss path frees some of that traffic but the fold-probe stream
remains — the 16t wall is now the fold probe, not the merge path (section 5).

Supporting increments, each committed: the warm-up pass now prints its own counter line
(`bbt-stats-warmup`, commit `ca64830d` — the cold-pass numbers above come from it);
the cache-size env override (`ae663845`); the fill-composition counters (`132a79bf`,
`9ec2da1f`).

## 3. The residue-indexed L1 tier — built to spec shape, measured, reverted

### 3.1 Design (commit `62e9a06c`, reverted by `a4ff9af9`)

Spec §4.3/§5.1 shape: pretoken → short residue vector → coarse residues probe, fine
residues confirm; collisions resolve in the residue domain before any byte compare;
100K–1M entries; bandwidth-aware layout. Implementation, behind the `bbt-residue`
feature as a drop-in `WordCache` (the model code does not branch on cache level):

- **Coarse residue → probe**: group index = hash reduced mod the group count
  (`hash & (groups−1)`). Deviation from the spec's prime moduli (2^31−1, 2^31−3, …):
  a real modular reduction is a division per pretoken, and `key_and_hash` already
  produces a bijective `mix` (≤7-byte words) / ahash (longer) — masking it keeps the
  component carry-free at zero added hash cost, at the same uniformity.
- **Fine residue → confirmation**: the stored 64-bit key is the word's own lookup key
  — exact bytes+length for ≤7-byte words, the same 56-bit-hash-slice + length-byte the
  Swiss cache already gives longer words (no verification weakening). Four keys are
  compared per group before any ids leave the tier.
- **Layout**: 16 B entries (`key u64 | id0 u32 | id1 u32`, one-id encodings marked by
  the `u32::MAX` sentinel — ids are < 2^30 system-wide), four ways per 64 B group =
  **exactly one cache line per probe**; 1M entries in **16 MB** vs the Swiss table's
  33 MB. Empty = `key == 0`, collision-free (every real key's top byte ≥ 1). Eviction:
  first empty way, else hash-scattered victim.
- **Coverage**: one- and two-id encodings only — 40.4% of fills (section 1.3). The
  59.6% that encode to 3+ ids are refused: the tier has no spill buffer. This was the
  design's priced risk — footprint and probe shape bought with coverage.

### 3.2 Result — loses in every regime (interleaved A/B, median, checksums all OK)

| config | 1t 200MB warm | 1t cold | 16t 1GB warm | 16t cold |
|---|---|---|---|---|
| 64K (M6 baseline) | 0.240 | 0.236 | 2.185 | 1.812 |
| 1M Swiss (landed) | 0.359 | 0.271 | 2.233 | 1.783 |
| **residue 16MB** | **0.251 (−30% vs landed)** | **0.231 (−2.1% vs M6)** | **2.099 (−3.9% vs M6)** | **1.702** |

Mechanism, from the residue build's counters (200MB, 1t):

- warm misses **1.756M**/run vs the Swiss-1M's 66K (26x worse) and Swiss-64K's 2.003M;
- **1.739M refused inserts per run** — every 3+-id word re-misses on every occurrence,
  forever;
- cold misses **2.106M — worse than the 64K Swiss table's 2.001M**, despite 16x the
  entries: four-way retention with hash-scattered eviction loses to the Swiss
  sixteen-slot window even at a coverage handicap, and the refused population dwarfs
  what the extra associativity buys.

### 3.3 Why it loses — the pattern the milestone confirms

The Swiss slot is 24 B of payload plus 8 B of `align(32)` padding; the residue tier's
16 B entry is the honest payload size — and the A/B says the padding was buying the
right thing. On this workload **retention quality and coverage dominate footprint and
probe shape**: the tier's one-line probe and half-size footprint cannot pay for giving
up 59.6% of the cached population and eight slots of associativity. This is the L0
lesson (milestone 6: a 4-cycle-hit cache lost −8% end-to-end to codegen and
opportunity cost) restated at a different tier: *a cache tier on the hot loop is
trusted only after an end-to-end A/B, and the metric that matters is misses deleted,
not hit latency.* The miss-count lever spec §4.3 named is now closed: the existing
table at 1M slots reaches the first-occurrence floor; no compact restructure of it
beats that end-to-end. Reverted; the code lives in commit `62e9a06c` for reference.

## 4. Parity and checksums (final tree, post-revert)

| check | value | status |
|---|---|---|
| full enwik9, 1t | `fnv1a=1bb27409bc8babeb xor=00000000000207ca sum=2710312064928 count=297685529` | **bit-identical** |
| full enwik9, 16t | same | **bit-identical** |
| 200MB subset | `fnv1a=0cc938f4a8210ca1 count=54874653` | bit-identical |
| GPT-2 fixture, enwik9 | `fnv1a=b4f8a1666edc73a8 count=312043861` | bit-identical to M5/M6 |
| bitcannon parity suite | 12/12 + classes + unit suites | green |
| tk-encode suite | 229 passed (default features) | green |

Every timed run in every A/B above printed `checksum OK` against its warm-up. The
cache tier cannot change output by construction (a hit emits the ids the merge engine
would have produced — pinned by the engines-agree tests and the corpus checksums),
and the residue build ran the same gates bit-identically before its revert.

## 5. Bandwidth reality check (the brief's step 5)

`powermetrics` requires superuser on this machine (no passwordless sudo), and the
scriptable Instruments templates carry no DRAM-bandwidth counters, so the bandwidth
picture is derived from measured traffic rather than hardware counters:

- **Achieved**: full pipeline 16t ≈ **2.23 GB/s** (A/B median; single-run spread
  2.06–2.36 under load) = **0.41% of the 546 GB/s peak**. 1t ≈ 0.36 GB/s (200MB warm)
  = 0.066%. Estimated total DRAM traffic (1 GB input + ~1.2 GB output ids + probe
  streams) puts effective bandwidth near ~5 GB/s ≈ **~1% of peak** at 16t.
- **The kernel is nowhere near bandwidth-bound — it is latency/compute-bound**, which
  the profile says concretely: at 1t the miss path was 38% of runtime (now ~1% warm),
  the fold probe ~17.5%, pretokenization ~18%; at 16t the shared fold-probe stream
  (212.7M probes/GB against the vocab store) is the first saturating resource, which
  is why the retention win shrinks to +2.2% there.
- **P-core pinning**: not cheaply available on this platform — macOS exposes no CPU
  affinity API (the design doc's `bbt-pin` libc-affinity idea does not port); E-core
  participation is scheduler-managed. The 16t scaling (1t → 16t ≈ 6.2x on 1 GB) is
  what the scheduler gives; the M3-era E-core regression is not reproducible in the
  current tree.

## 6. Honest gap vs the ≥40%-of-peak target

Target: ≥220 GB/s sustained. Current: **2.23 GB/s @16t = 0.41% of peak — a ~100x
gap** (milestone 6: ~140x; the retention landing closed roughly a third of it).
Where the remaining gap lives, in the order the evidence points:

1. **The fold probe and vocab layout** (new this milestone's profile): 85% of pretokens
   pay one random probe into the shared `BucketVocabStore` (MPHF slab + buckets), and
   at 16t that stream is the first wall. A denser/contiguous vocab layout (the spec
   §5.4 bandwidth-aware direction applied to the vocab, not the cache) is the next
   lever the profile names — it attacks the one probe every pretoken pays.
2. **Pretokenization** (~18% of 1t encode, and the milestone-6 levers still stand):
   NEON emit (bulk position extraction to break the tzcnt-chain floor; emit = 39% of
   split cycles), then rule register-pressure reduction (~45 live u64s; rule algebra =
   40% of split cycles). With the miss path now ~1% warm, pretokenization is the
   largest remaining single block at 1t.
3. **The first-occurrence floor itself**: ~905K distinct words per 200MB (~2.79M per
   GB) must merge once each no matter what is cached — ~34M pair lookups per GB run
   at the cold floor. Only a merge-engine change (spec §5.3's deferred approximate
   merge, or a wider dense grid) touches it; the profile bounds its value at the
   cold-pass delta (~15% of runtime at 200MB).
4. **Span-loop glue** (~19%): cursor/capacity/unmap bookkeeping — incremental work,
   not a structural lever.

### Pivot assessment (the brief's step 4) — NEON emit is not implementable on this toolchain

The residue tier's loss sends the brief to the milestone-6 pretokenizer levers, in
expected-value order: NEON emit ("bulk position extraction to break the tzcnt-chain
floor; emit = 39% of split cycles"), then rule register-pressure reduction. The first
was assessed before attempting it, and the assessment is a hard block, not a budget
call:

- Bulk position extraction ("given a 64-bit mask, emit the set-bit indices in bulk")
  needs a compaction or bit-permute primitive. **ARM64 NEON has neither** (no PEXT,
  no `compact`, no masked/scatter stores) — the per-bit `tzcnt` walk is the only shape
  NEON can express, and the M6 measurements already bound that shape: peel + pointer
  cursor bought ~1–2%, and the remaining ~3.2 cycles/token is the serial chain
  (`blsr` pair → `rbit`+`clz`), which no unroll shortens (the chain is data-dependent,
  not branch-bound).
- The ISA that does have the primitives — SVE's `compact`/`cntb`, SME — is **gated off
  for userspace by Apple's toolchain on this machine**, verified three ways: the
  assembler rejects SVE instructions with and without `-target-feature +sve/+sme`
  ("instruction requires: sve or sme", flag ignored by the Apple driver); rustc 1.100
  exposes no `std::arch::aarch64::sve` even under `-C target-feature=+sve`; and the
  sysctl surface carries `FEAT_SME: 1` / `sme_max_svl_b: 64` in hardware but no SVE
  vector keys. The milestone-6 report's "NEON emit" lever assumed a primitive this
  platform does not expose.
- Rule register-pressure reduction (~45 live u64s of pv/cur/nx/bk/fw; rule algebra =
  40% of split cycles) remains open — it is a deep refactor of the rule engine with
  real parity risk, and with the miss path now ~1% warm the expected payoff (~2–4%
  end-to-end from a 10–20% split-cycle win) is below the fold-probe/vocab-layout
  lever in the list above. It is the next milestone's work, not a dangling thread.

So the pivot was taken as far as the evidence allows: the first named lever is blocked
by the ISA/toolchain (documented above with the checks), the second is scoped and
re-ordered against the new profile, and nothing was left half-built — the tree is the
landed-cache state with every gate green.

## 7. Commits (this milestone)

```
ae663845 feat: BBT_WORD_CACHE_SLOTS override for cache-size experiments
ca64830d feat: bbt-bench prints the warm-up pass merge-path counters
c96d608c perf: word cache default 64K -> 1M slots — misses are half evicted repeats
62e9a06c feat: residue-indexed retention tier behind bbt-residue (milestone 7 A/B candidate)
132a79bf feat: cache-fill composition counters (ins by encoding length)
a4ff9af9 Revert "feat: residue-indexed retention tier ..." — loses every regime
9ec2da1f feat: count cache inserts by encoding length in WordCache::insert
```