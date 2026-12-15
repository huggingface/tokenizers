# BBT milestone 8 — the fold-probe/vocab layout lever, measured negative; the register-pressure bound, refuted

Status: milestone 8 of the BBT track, measured 2026-12-15 on the Apple M4 Max
(64 GB, 546 GB/s peak DRAM, 12 P-cores + 4 E-cores — the core mix confirmed from
the trace TOC), branch `0xClandestine/bbt-tokenizer`, local commits only. Machine
carried light background load (load avg 0.9–2.3) for most of the session, as in
milestones 5–7; A/B deltas are the signal, absolutes sit below quiet-machine figures.

Corpora and tokenizer as in `BBT-DESIGN.md` §2: enwik9 (1 GB) + the 200 MB subset
(`~/.cache/bbt-corpus/`), Qwen4 (248,044 vocab / 247,587 merges), GPT-2 fixture.

**Headline**: both of this milestone's levers were executed to measurement, and
the milestone-7 attribution they were sent to attack does not survive contact with
the profile. (1) The fold probe is **not** the 16t wall: its share of encode is
flat between 1t and 16t (~17–19% in both), the 3.82 MiB vocab slab is an L2-class
access even when 16 cores probe it simultaneously, and the thread-scaling plateau
sits at 8–12 threads — a shared-system effect, not a saturating probe stream. The
spec §5.4 bandwidth-aware vocab layout (a flat open-addressing slab replacing the
MPHF pilot chain) was built to parity, A/B'd in both regimes, and **lost**:
−17..−22% at 1t, −11..−12% at 16t — the MPHF's single-load design is already at
the locality point, and the flat layout's 2× footprint plus probe chains cost more
than the removed arithmetic. (2) Rule register-pressure reduction (lazy carries —
the rule computes its six carry planes at use sites, and the driver's 18-shift
`bk`/`fw` precompute is dead-stored for this grammar) is split-stage **neutral**
across four interleaved launches each way: the 10–20% split-cycle win milestone 7
bounded for this lever is **refuted**. The change lands as dead work deleted at
zero cost. Every checksum bit-identical throughout.

Throughput on the final tree: **0.36 GB/s @1t** (200 MB warm, 7/7 runs),
**2.28 GB/s @16t** (1 GB warm, median of 9; spread 1.72–2.43 under load) —
0.42% of peak at 16t, a **~97× gap** to the ≥220 GB/s target. M7 closed a third
of the gap with retention; milestone 8's two levers moved nothing, and the honest
reading is that the remaining gap is architectural (per-pretoken scalar work),
not layout-, cache-, or register-shaped.

## 1. Profiling the fold-probe/vocab path first (the brief's step 1)

### 1.1 What the vocab store actually is (footprint, commit `995132a5`)

New `BucketVocabStore::footprint()` accessor, printed by `bbt-bench` per run.
Qwen4 on the M7 tree:

| structure | bytes | touched by the fold probe? |
|---|---|---|
| `entries` slab (250,553 slots × 16 B) | **3.82 MiB** | **yes — the single random-access target** |
| MPHF pilots (`Vec<u32>`, λ=3.0 → ~82.7K buckets) | ~0.33 MiB | yes — one L1/L2-hot 4 B load |
| `bytes` slab / `spans` / `id_to_slot` | 1.76 / 1.91 / 0.95 MiB | no (decode path) |
| total | 8.44 MiB | |

The probe per pretoken: `key_and_hash` (masked load + `mix`), MPHF `index()`
(bucket reduction → pilot load → pilot hash → slot reduction — three dependent
multiplies and one small load), one 16 B `entries` load, key compare. 45 live
u64s of `pv/cur/nx/bk/fw` sit in the pretokenizer's rule path (the same profile
region, §3); the vocab store itself is one slab plus a small pilot array.

### 1.2 Per-probe cost at 1t vs 16t — the share is flat

Fresh Time Profiler run (1 kHz, 17.77 s, full enwik9, **16t**, warm-up + 20
timed passes, `profiling` profile; 104,082 in-process samples, leaf and in-stack
aggregation over demangled frames):

| component (in-stack) | 16t share | M7 1t anchor |
|---|---|---|
| encode pipeline (driver) | 90.1% | 90.2% |
| `tokenize_spans` (span loop) | 69.6% | — |
| merge path (`merge_word` in-stack) | 14.5% | ~1% warm (1M cache) |
| **fold probe family** (`get_keyed_foldable` 10.7% + `key_and_hash` 8.9%, overlapping with the MPHF internals 7.8%) | **~19%** | **~17.5%** |
| word-cache probe (`probe_emit_keyed`) | 10.9% | ~7.3% |
| pretokenizer (rule/emit + classify) | ~20% | ~18% |

Leaf (self) time, top of the encode path: `tokenize_spans` 20.9%,
`probe_emit_keyed` 8.9%, `get_keyed_foldable` 6.6%, `merge_multipass` 6.0%,
`key_and_hash` 5.0%, pretokenizer `emit_plain` 4.3%, MPHF `slot_in_part_hp` 3.1%,
pair-map `MphfMap::get` 2.7%. The fold-probe family (incl. MPHF internals and
`key_and_hash_readable`) sums to **~18.9% self at 16t** — against M5's ~9% self
and M7's ~17.5% in-stack at 1t. The probe did not blow up at 16t; its *share* is
the same. Per-probe arithmetic anchors agree: M6 measured the fold probe at ~9
cycles at 1t, and the counter stream below prices it the same way at both thread
counts (228.5M probes per 1 GB pass, one per pretoken, 85.0% hitting).

Counter cross-check (`bbt-stats` build, 200 MB, 1t): **45,693,259 pretokens per
pass (228.5M per 1 GB — a fresh count of the probe stream itself; M7 cited
212.7M), fold_hits 38,848,343 = 85.02%**; warm passes at 1M slots: cache_misses
~66–71K, pair lookups ~1.1M, merges ~68K. The probe stream the brief called the
wall is real and per-pretoken — but a flat share across thread counts means
whatever scales badly at 16t, it is not this stream's cost per probe.

### 1.3 Locality: the slab is an L2-class access, even shared by 16 cores

Pointer-chase sweep (random 64 B-line access, serial dependency chain — the exact
shape of one probe's memory side; scratch tool, not committed), 1 thread vs 16
threads chasing the *same* slab (the shared read-only pattern the fold probe
uses):

| slab | 1t ns/access | 16t ns/access (per thread) |
|---|---|---|
| 2 MiB | 7.25 | 8.06 |
| **4 MiB (the 3.82 MiB slab)** | **8.69** | **9.00** |
| 8 MiB | 10.0–10.6 | 13.7–15.1 |
| 16 MiB | 14.4–14.8 | 21.3–25.0 |
| 64 MiB | 45–47 | 50.9 |
| 256 MiB (DRAM) | 93–101 | 53.4 |

Two readings. First, the 3.82 MiB slab sits in the per-core L2 sweet spot: a
probe's memory side is ~9 ns ≈ 40 cycles at 1t and stays there when 16 cores
probe it simultaneously (+0.3 ns shared-slab contention — read-only sharing
costs almost nothing; the real workload is cheaper still because the hot word
subset keeps its entries L1/L2-local). Second, **footprint is the sensitive
axis**: 4→8 MiB costs +15% at 1t and +50% at 16t. That is the number §2's lever
had to beat, and it set the bar the flat layout failed.

### 1.4 The scaling curve, and where the 16t "wall" actually is

Thread scaling on enwik9 (median of the three fastest of five runs per point):

| threads | 1 | 2 | 4 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|
| GB/s | 0.30 | 0.54 | 0.92 | 1.60 | 1.78 | 2.36 |
| speedup | 1× | 1.8× | 3.1× | 5.3× | 5.9× | 7.9× |

The curve plateaus at 8→12 threads (+11% for 50% more cores) and jumps at 16 —
a shape no single shared structure produces (the slab chase above is flat to
16t; M7's cache-sizing A/B was ~flat at 16t too). With 12 P + 4 E cores and
dynamic task pickup, the E-cores' ~2–3× slower chunks set the wall via task
granularity, and the aggregate private footprint (16 × 33 MB word-cache tables +
output streams) is what the 8–12t plateau smells like. The honest statement:
**there is no single saturating resource at 16t — the pipeline is op-bound scalar
work, and 16t throughput is set by the core mix and aggregate footprint.** The
milestone-7 hypothesis ("the fold-probe stream is the first saturating resource
at 16t") is refuted by §1.2–§1.4 together: flat share, cheap memory side, and a
scaling shape the stream cannot produce.

## 2. The flat open-addressing vocab layout — built to parity, measured, reverted

### 2.1 Design (commit `211845bf`, reverted by `0a887c3c`)

The spec §5.4 bandwidth-aware direction applied to the vocab: replace the MPHF
(`mphf.index()` pilot chain + slab) with a **flat power-of-two open-addressing
slab** — the "denser/contiguous layout, fewer cache-line touches per probe"
shape the brief names. Behind the `bbt-flat-vocab` feature (off by default),
drop-in for `BucketVocabStore`:

- **Layout**: `entries` becomes a power-of-two slab at load factor ≤ 0.5
  (qwen4: 2^19 = 524,288 slots, 8.00 MiB vs the MPHF's 3.82), `Entry` unchanged
  (`key u64 | id u32`, 16 B, one load), `BBT_FLAT_VOCAB_SLOTS` env override for
  sweeps (the `BBT_WORD_CACHE_SLOTS` pattern).
- **Probe**: `slot = hash & mask`, linear probe until the stored 64-bit key
  matches or a vacant slot ends the walk — one mask, ~1.45 loads on average at
  load factor 0.47, **no pilot load, no three-multiply reduction chain, no
  remap check**. Verification is the same full-key compare, so parity is
  bit-identical by construction (and was confirmed: every gate in §4 green on
  the flat build before its revert).
- **Build**: same collision/duplicate semantics (latest occurrence wins; the
  probe lands duplicates on their first slot).

### 2.2 Result — loses in both regimes (interleaved A/B, median of launches, checksums OK on every run)

| config | 1t 200MB warm | 16t 1GB warm |
|---|---|---|
| MPHF (M7 tree) | **0.36** (6/6 launches) | **2.28–2.34** (4 launches) |
| flat (6 launches / 4 launches) | 0.28–0.31 (**−17..−22%**) | 2.04–2.08 (**−11..−12%**) |

### 2.3 Why it loses — the MPHF already *is* the bandwidth-aware layout

The mechanism falls out of §1.3's footprint axis and the probe algebra:

- **Footprint**: the flat slab doubles the probe's random-access target
  (3.82 → 8.00 MiB). The chase sweep prices exactly that crossing: +15% at 1t,
  +50% at 16t per access. The extra 4.2 MiB pushes probes past the L2 sweet
  spot the MPHF slab sits in — and at 16t the shared crossing is worse.
- **Probe count**: linear probing averages ~1.45 loads at load factor 0.47
  against the MPHF's exactly-one. (The alternative sizing — 2^18 slots, the
  MPHF's footprint — means load factor 0.95 and ~10-deep chains; the math rules
  it out without a run.)
- **What the flat layout actually removed**: three dependent multiplies, one
  L1-hot pilot load, and the remap branch — worth ~1–1.5 ns. It could not cover
  +1.5–2.5 ns of extra memory cost per probe.

So the lesson the milestone confirms, restated at the vocab tier: **the MPHF's
value is not space, it is the single-load probe** — a perfect hash buys exactly
one random access per query, and no open-addressing layout at a sane load factor
matches it. This is the third measurement of the same pattern (M6's L0
most-frequent tier −8%, M7's residue tier −30% at 1t, M8's flat layout −17..−22%):
*on this hot path, restructuring a probe to save arithmetic loses to keeping the
one-load shape; footprint and load count dominate.* Reverted; the code lives in
`211845bf` for reference. The vocab-layout lever the profile named is now closed:
the MPHF + 16 B slab at 3.82 MiB is the locality point for this stream, and the
fold probe's remaining ~19% is `key_and_hash` + one load + compare — irreducible
without changing what a probe is.

## 3. Rule register pressure — lazy carries landed, the 10–20% bound refuted

### 3.1 The pressure, and the restructuring (commit `5e3f05f5`)

The pretokenizer's rule path carries 45 live u64s (`pv/cur/nx/bk/fw` = 5 × the
9-plane `Cls`), far past the register file; the driver precomputes `bk`/`fw`
(18 shift-pairs per block) and the outlined rule reloads ~15–19 planes through
a pointer every block (frame: 816 B, verified in the disassembly). M7 bounded a
split-cycle win from reducing this at 10–20%.

The restructuring, scoped to the cl100k family (the benchmarked grammar; other
grammars' rules read the precomputed fields and are untouched):

- `cl100k_step` computes the **six** carry planes it actually reads
  (`bk.other/sp/ws/nl/l`, `fw.ws`) at their use sites, one shift-pair each off
  `pv/cur/nx` — identical `back`/`fwd` semantics, short live ranges, dying in
  registers — instead of reading the precomputed struct.
- `#[inline(always)]` into the driver (measured neutral on its own — see §3.2),
  which lets LLVM **dead-store the `bk`/`fw` precompute for this grammar**: the
  18 shift-pairs and their stores leave the loop entirely (verified in the
  disassembly: the qwen4 driver's shift clusters are gone; the rule closure is
  376 insns with `cl100k_step` inlined, `contractions` still outlined as the
  rare path).

### 3.2 Result — split-neutral; the bound is refuted

Split stage (200 MB, 1t, `--stage pretok`, the rule-cycle metric), interleaved:

| tree | split GB/s (runs) | median |
|---|---|---|
| M7 tree (baseline) | 1.57 / 1.54 / 1.56 | 1.56 |
| + `#[inline(always)]` alone (experiment) | 1.57 / 1.52 / 1.56 | 1.56 |
| + lazy carries | 1.56 / 1.54 / 1.56 / 1.56 | 1.56 |

Identical medians across four runs each — the ~36 instructions per block the
change deletes (18 driver shifts + their stores) were **filling ILP slots, not
on the critical path**; the OoO engine absorbs the 45-u64 pressure and the L1
frame traffic hides under the rule's dependency chains. End-to-end confirms:
1t 0.36/0.36 across four interleaved launches, 16t within noise (baseline
2.13/2.29/2.37 vs lazy 2.30/2.34/2.28). The milestone-7 10–20% split-cycle
bound for register-pressure reduction is **refuted by measurement**; what lands
is dead work deleted at zero cost, with the rule reading only what it uses.

Two experiments bracket the whole lever: inlining the rule alone (kills the
call/round-trip) moved nothing, and deleting the precompute alone (kills 36
insns) moved nothing — the rule's ~58 cycles/block (M6) are op-count and
dependency-bound, not spill-bound. A further register-pressure step (carrying
`pv` as edge bits instead of 9 full planes) would attack the same non-bottleneck
and is not worth its parity risk; noted, not taken.

## 4. Parity and checksums (final tree, post-revert + lazy carries)

| check | value | status |
|---|---|---|
| full enwik9, 1t | `fnv1a=1bb27409bc8babeb xor=00000000000207ca sum=2710312064928 count=297685529` | **bit-identical** |
| full enwik9, 16t | same | **bit-identical** |
| 200MB subset | `fnv1a=0cc938f4a8210ca1 count=54874653` | bit-identical |
| GPT-2 fixture, enwik9 | `fnv1a=b4f8a1666edc73a8 count=312043861` | bit-identical to M5/M6/M7 |
| bitcannon suite | 12/12 parity + 9 + 2 unit suites | green |
| tk-encode suite | 229 passed (default features) | green |

The flat build ran every corpus gate bit-identically before its revert (§2.1);
the lazy-carry build ran the full gate above; every timed A/B run printed
`checksum OK` against its warm-up.

## 5. Bandwidth reality check (the brief's step 4)

As in M7, `powermetrics` needs superuser here and the scriptable Instruments
templates carry no DRAM counters, so the picture is derived from measured
traffic, not hardware counters:

- **Achieved**: full pipeline **2.28 GB/s @16t** (median of 9; spread 1.72–2.43
  under load) = **0.42% of the 546 GB/s peak**. 1t ≈ 0.36 GB/s (200 MB warm) =
  0.066%. Estimated total DRAM traffic (1 GB input + ~1.2 GB output ids + probe
  streams) keeps effective bandwidth near ~1% of peak — **the kernel is nowhere
  near bandwidth-bound; it is op-bound**, which §1–§3 now say concretely: fold
  probe ~9 cycles and L2-class, rule op/dependency-bound, emit tzcnt-chain-bound,
  scaling set by the core mix.
- **Did the 16t wall move?** The vocab-layout lever did not land (§2), so there
  is no post-landing re-check to run; and §1.4's scaling curve plus §1.2's flat
  shares say the wall was never where M7 placed it — there is no single
  saturating resource at 16t, only op-bound scalar work × a 12P+4E mix.
- **P-core pinning**: still unavailable (macOS exposes no CPU affinity API; the
  E-core share of the wall is scheduler-managed).

## 6. Honest gap vs the ≥40%-of-peak target — updated

Target: ≥220 GB/s sustained (40% of 546). Current: **2.28 GB/s @16t = 0.42% of
peak — a ~97× gap** (M7: ~100×; milestone 8's levers moved nothing, and that is
the finding). With the lever ledger now closed on both named candidates, the gap
decomposition is:

1. **Architecture, not micro-shape.** 1 GB of enwik9 is 16.8M 64 B blocks; the
   pretokenizer alone runs ~144 cycles/block (M6: build+driver 30 + rule 58 +
   emit 56) — ~2.4G cycles per GB, ~46 ms on 12 P-cores before a single merge
   or output byte. The ≥220 GB/s target is 4.5 ms per GB: the reference
   pipeline's per-pretoken scalar shape is ~10× above the target's budget before
   the merge path and output materialization are counted. Closing the gap is the
   spec's bulk-SIMD kernel (the BBT implementation itself), not further tuning
   of the reference path — this milestone measured the last two layout/register
   hypotheses of that tuning and both came back negative or neutral.
2. **The lever ledger, all measured**: cache retention/sizing ✓ landed (+49% 1t,
   +2.2% 16t — M7); L0 most-frequent tier ✗ −8% (M6); residue-indexed tier ✗
   loses every regime (M7); flat vocab layout ✗ −17..−22% 1t / −11..−12% 16t
   (M8); rule register pressure ✗ neutral, bound refuted (M8); NEON emit
   ISA/toolchain-blocked (M7, verified three ways); multi-cursor/interleaved ✗
   (M6); P-core pinning unavailable (macOS).
3. **The first-occurrence floor** (~2.79M distinct words/GB, ~34M pair lookups
   at the cold floor) remains untouched by any cache or layout lever — only a
   merge-engine change (spec §5.3's deferred approximate merge) reaches it, and
   the warm regime where the bench lives has already reduced it to ~1%.
4. **16t scaling** (~6–8× on 12P+4E, plateau at 8–12t) is a core-mix and
   aggregate-footprint effect (§1.4), not a fixable single resource.

## 7. Commits (this milestone)

```
995132a5 feat: vocab store footprint accessor, printed by bbt-bench
211845bf feat: flat open-addressing vocab layout behind bbt-flat-vocab (milestone 8 A/B candidate)
0a887c3c Revert "feat: flat open-addressing vocab layout ..." — loses both regimes
5e3f05f5 perf: cl100k rule computes its six carry planes at use sites (lazy carries)
```