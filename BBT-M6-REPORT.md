# BBT milestone 6 — multi-cursor pretokenization + L0 cache: results

Status: milestone 6 of the BBT track, measured 2026-12-15 on the Apple M4 Max
(64 GB, 546 GB/s peak DRAM), branch `0xClandestine/bbt-tokenizer`, local commits
only. Machine carried background load (~1.1–1.4 load average, a local model
server) for most of the session — as in milestone 5, the A/B deltas are the
signal, the absolutes sit below quiet-machine figures.

Corpora and tokenizer as in `BBT-DESIGN.md` §2: enwik9 (1 GB) + the 200 MB
subset (`~/.cache/bbt-corpus/`), Qwen4 (248,044 vocab / 247,587 merges),
GPT-2 fixture.

## What landed

### 1. Speculative lookahead build — `perf: speculative lookahead build breaks the seed chain`

The fill seed reaches only the continuation lanes at a block head (a char
straddling the edge), so the lookahead block is now built with a guessed seed —
no dependence on the previous block's seed — and rebuilt only when
`tags[nb] == CONT`, the exact straddle test (it covers deepseek's CJK aux seed
too). This breaks the build→seed→build serial chain that kept build, rule and
emit from overlapping across iterations.

enwik9-200m, 1t, quiet machine: **split 1.67–1.69 → 1.82–1.86 GB/s (+8–9%)**;
the build+driver component alone went 39.6 → 21.4 ms.

### 2. Check-free emit — `perf: check-free emit`

The first set bit is peeled (it opens the first token, closes nothing), so every
remaining token is just `(prev, pos)` — no open-token test — and spans go
through a pointer cursor (the slice form's per-token bounds check is dead weight
against the callers' `out.len() >= ntext + 1` contract). ~+1–2%; the emit walk
is tzcnt-chain-bound (~2 cycles/token floor), which bounds what this shape can win.

### 3. Segmented multi-cursor mechanism — `feat: segmented multi-cursor split` + `perf: interleaved multi-cursor driver`

The brief's item 1, built and parity-tested in full:

- **Safe split points** (`multi::safe_splits`): a block edge `E` is safe when
  `tags[E-1]` is not whitespace (the `anl` carry commits `None` — no cross-segment
  retraction) and `tags[E-65]` is not whitespace/digit (the halo block's seeded
  `nl_run`/`dig`/`anl` carries are history-independent). The carry-exactness
  argument is in `multi.rs`'s module docs; the one genuinely unbounded dependency
  (a digit run longer than a block resets its group phase) is exactly what the
  condition excludes.
- **Segmented execution** (`blocks_range`): per segment, a `pv`-seed block built
  from a reconstructed fill seed, a halo block ruled for carries only (its starts
  word discarded), and exact body blocks. Straddling tokens ride the previous
  segment's open-token chain — exact by induction, no repair pass needed.
- **Interleaved execution** (`blocks_multi`): W cursors round-robin at block
  granularity, one carry set per cursor (`Cl100kCarries`), monomorphized,
  race-free by the safe-split design.
- **Parity**: 162 adversarial + fuzz cases × 8 cursor counts × both execution
  modes, plus the full 200 MB enwik9 span checksum at cursors 2/4/8 — all
  bit-identical to the single-cursor path.

## Negative results (measured, committed as findings)

### Interleaved cursors are slower — the ILP hypothesis is refuted

A/B on enwik9-200m 1t (interleaved launches, median of 5–10, load ~1.1–1.3):

| mode | median | vs single |
|---|---|---|
| single cursor | 128.1 ms (1.56 GB/s) | — |
| sequential, 4 cursors | 139.5 ms | +9% |
| interleaved, 2 cursors | 143.8 ms | +12% |
| interleaved, 4 cursors | 144.7 ms | +13% |
| interleaved, 8 cursors | 152.8 ms | +19% |

Monotonically worse in W. The per-block cost is throughput-bound work — the
breakdown below shows emit (tzcnt walk), rule algebra and the NEON build each
occupying their measured cycles additively — not dependency latency an
independent cursor could fill. The interleave adds ~30 u64 state round-trips per
cursor block and splits the streaming locality the hardware prefetcher rides.
The design doc's caution ("only add cursors where the profile says so") applies:
the profile says single cursor. The mechanism stays as an opt-in path
(`--cursors N --interleaved`); the default is untouched.

### The L0 cache meets its targets and still loses end-to-end — reverted

Built to the brief's spec (4K-slot direct-mapped table, L1-resident, inserted
from fold hits, full 64-bit key verification — exact for words ≤7 bytes, 56-bit
hash + length for longer, the strength `BucketVocabStore` already accepts):

- **enwik9 hit rate: 72.4%** (33.1M of 45.7M pretokens; `l0_hits + fold_hits`
  = 85.0% = the old fold-hit rate exactly — the L0 absorbed the hot population).
- **Hit path: 0.901 ns ≈ 4.0 cycles @ 4.4 GHz** — inside the 4–6 cycle target.
- **End-to-end: −8%** (0.220 vs 0.240 GB/s, 1t, median of 10 interleaved A/B
  launches). Variants tried: 16B packed entries (one load): −7.8%; 2K slots:
  −8.7%. The fold probe (~9 cycles) was already cheap enough that the L0's
  savings on 72% of pretokens do not cover the probe-on-miss + insert + hot-loop
  codegen pressure on the other 28%.

This independently confirms the milestone 5 profile's prediction: a
"most-frequent" table "would only re-shuffle the 85% fold-hit population".
Reverted (`Revert "feat: L0 pretoken cache"`); the measurements stand as the
finding. The lever the profile actually named — reducing the 4.4% *miss* count
via the residue-index L1 tier (spec §4.3/§5.1) — is untouched by this result.

## Where the pretokenizer's cycles go now

Breakdown on enwik9-200m (ignored test `multi::tests::breakdown`, warm, 5 reps):

| component | ms | cycles/64B block @4.4 GHz | share |
|---|---|---|---|
| classify | 12.6 | ~18 | — (separate pass) |
| build + driver | 21.3 | ~30 | 21% |
| rule algebra | ~41 | ~58 | 40% |
| emit (bitmap→spans) | 39.9 | ~56 | 39% |
| **split total** | **102.2** | **~144 (0.44 B/cycle)** | |

The phases are additive — no cross-iteration overlap — and emit + rule are now
the two biggest blocks. Remaining pretokenizer levers, in expected-value order:
a NEON emit (bulk position extraction to break the tzcnt chain floor), rule
register-pressure reduction (the ~45 live u64s of pv/cur/nx/bk/fw), and
neither is a cursor problem.

## Throughput and parity (final tree)

| config | value | note |
|---|---|---|
| split, 1t | 1.86 GB/s quiet / 1.56–1.57 loaded | 0.42 B/cycle quiet |
| classify, 1t | 15.9 GB/s | |
| pretok stage, 16t | 2.42 GB/s | 3 line-aligned chunks; harness allocates a spans buffer per chunk — an upper-bound-flavored number, checksum-verified |
| full pipeline, 1t | 0.25 GB/s | enwik9 full |
| full pipeline, 16t | 1.59 GB/s | enwik9 full; milestone 5 measured 1.19–1.21 on a quieter machine |
| full enwik9 checksum | `fnv1a=1bb27409bc8babeb count=297685529` | **bit-identical**, 1t and 16t |
| 200 MB subset | `fnv1a=0cc938f4a8210ca1 count=54874653` | bit-identical |
| GPT-2 full enwik9 | `fnv1a=b4f8a1666edc73a8 count=312043861` | bit-identical to milestone 5 |
| bitcannon parity suite | 12/12 + segmented suites green | onig oracle, sweep + fuzz |

Cache hierarchy on enwik9 (milestone 5 counters, unchanged by this milestone):
fold hits 85.0%, word-cache hits 10.6%, merge misses 4.4% (near-unique long-tail
words — the misses are distinct words, identical run to run).

## Honest gap vs the ≥40%-of-peak target

Target: ≥220 GB/s sustained (40% of 546 GB/s). Current full pipeline:
**1.59 GB/s @16t = 0.29% of peak — a ~140× gap.** Where it lives:

- **~88% of encode time is the BPE merge path** (milestone 5 profile): vocab
  probes + merge engines over a 248K vocabulary. The cache hierarchy already
  retains every repeating word (95.6% of pretokens never merge); the 4.4% misses
  are near-unique long-tail words whose encoding cost is per-lookup latency
  (L3-resident MPHF slab) after milestone 5 removed the lookup amplification.
  Closing this needs the spec §4.3/§5.1 residue-index L1 tier (the miss-count
  lever) — a multi-milestone project — or a vocabulary-layout change. The L0
  result above shows hot-loop cache tiers carry real codegen risk on this path;
  the residue tier must be measured the same way before it is trusted.
- **Pretokenization is ~1.9 GB/s (0.35% of peak)** and is no longer the binding
  constraint: the multi-cursor experiment shows the sequential chain is not what
  limits it (adding cursors hurts), and the remaining per-block cost is
  throughput-bound scalar/NEON work (emit, rule, build) above.
- **Threading**: 1t → 16t scales ~6.4× on the full pipeline (0.25 → 1.59); the
  merge path's random-access profile (vocab slab, MPHF) is what saturates first,
  not pretokenization.

## Commits (this milestone)

```
9c80e254 feat: milestone 6a scaffolding — safe-split scan + split breakdown harness
7e29bc37 perf: speculative lookahead build breaks the seed chain
42758d74 perf: check-free emit — peel the first start bit, pointer-cursor stores
768373a5 feat: segmented multi-cursor split with safe split points (qwen4)
cde1770f perf: interleaved multi-cursor driver — measured negative result
bf3d5018 feat: L0 pretoken cache (superseded by the revert below)
596b66a1 Revert "feat: L0 pretoken cache" — measured -8% end-to-end
```