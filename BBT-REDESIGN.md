# BBT redesign — the architectural space, surveyed against the profile; target architecture

Status: milestone 9 design (design doc + prototype direction). Branch
`0xClandestine/bbt-tokenizer`, local commits only. Grounded in the measured
profiles of `BBT-MERGE-PROFILE.md` (M5), `BBT-M6-REPORT.md`, `BBT-M7-REPORT.md`,
`BBT-M8-REPORT.md` — not in hope. The M8 verdict stands: the lever ledger is
closed on layout/cache/register levers; the remaining gap is architectural —
per-pretoken scalar work is ~10× above the bandwidth-bound budget before the
merge path and output materialization are even counted (M8 §6.1).

**Headline verdict, stated bluntly up front**: the best single piece in this
space — the Metal pretokenization path — honestly closes **~1.2×** of the 97×
gap (Amdahl-bounded: pretokenization is 18–20% of encode). All four candidates
combined land **≤ ~1.3×** end-to-end. **The ≥40%-of-peak (≥220 GB/s) target
stays unreachable after the best piece lands, by ~75–80×, and no combination of
candidates in this space comes within 40× of it.** The target is restated in §5.
The prototype below is still worth building: it is the only candidate with real
headroom, it is the spec §6 secondary path, and it is the necessary first piece
of any honest route to the target — but it is a 1.2× piece, not a 97× piece,
and the eventual PR must say so.

---

## 1. The profile the redesign must answer to (all measured, none assumed)

Current state (M8): **2.28 GB/s @16t** on enwik9 (0.42% of the 546 GB/s peak,
~97× gap to ≥220 GB/s); 0.36 GB/s @1t on the 200 MB warm subset. The kernel is
op-bound, not bandwidth-bound: effective DRAM traffic ~1% of peak.

Where encode time goes (M8 §1.2, 16t in-stack shares; M7 §1.2, 1t):

| block | 16t share | 1t share | character |
|---|---|---|---|
| span-loop glue + fold probe + word-cache probe + merge (`tokenize_spans` in-stack) | ~70% | ~79% | per-pretoken scalar probes into the 3.82 MiB vocab slab (L2-class, ~9 cycles/probe, M8 §1.3) + the ~1% warm miss path |
| pretokenization (rule/emit + classify) | ~20% | ~18% | ~144 cycles per 64 B block, 0.44 B/cycle (M6 breakdown: classify ~18, build+driver ~30, rule ~58, emit ~56) |

The pretokenizer alone: **1.56–1.86 GB/s** (split stage, M6/M8), classify
**15.9 GB/s** @1t (M6). Per GB: 16.8M blocks × ~144 cycles ≈ 2.4G cycles ≈
46 ms on 12 P-cores — vs the target's 4.5 ms/GB budget. The split stage is a
**sequential per-core chain** (M6: adding cursors on CPU lost — the phases are
additive throughput work, not latency to hide), and the merge path is a
**random-probe scalar walk** that no current cache lever touches (M8 §2: the
MPHF single-load probe is the locality point; restructuring it loses).

The two structural facts that frame every candidate below:

1. **Pretokenization is parallelizable in principle** — the only cross-block
   state is a handful of carries (M6's safe-split machinery proves exactly
   which block edges are history-independent), and the GPU route to exploiting
   that exists (spec §6's secondary path). But it is only 18–20% of encode, so
   Amdahl caps its end-to-end value at ~1.25× no matter how fast the kernel.
2. **The merge/fold-probe path is ~70% of encode and is serial-by-shape** —
   one dependent random probe per pretoken, then a per-word sequential merge.
   Nothing in this milestone's candidate space changes its shape; that is why
   candidates (b) and (c), which only shrink its constant factors, are bounded
   at a few percent warm.

## 2. Candidate survey — mechanism, evidence, honest impact

### (a) Metal compute path for pretokenization — spec §6's secondary path

**Mechanism.** Port the qwen4 pretokenizer (classify → build → rule algebra →
emit) as Metal compute kernels on the M4 Max GPU (40 cores, unified memory).
The CPU path's structure ports as follows:

- **Build** (tags → 9 bit-planes per 64 B block, `LUT_QWEN4`): per-block,
  locally determined — a block's planes depend only on its own bytes plus the
  fill seed, and the seed is reconstructible by walking back ≤3 continuation
  bytes (`multi::reconstruct_seed`). Embarrassingly parallel.
- **Rule algebra + carries** (`cl100k_step`: the five cross-block carries —
  `nl_run`, digit phase, `prev_osf`, `anl`, contraction carry): sequential per
  block, but M6's **safe-split condition** cuts the text into segments whose
  carry state at the boundary is exactly reconstructible (module docs of
  `bitcannon/src/multi.rs`, parity-tested against single-cursor on 162
  adversarial + fuzz cases and the full corpus). One GPU thread per segment:
  halo block ruled with seeded carries (its starts word discarded), then body
  blocks in order with exact carries. Thousands of independent segments run
  concurrently — the CPU's one-sequential-chain-per-core wall becomes a
  thousands-of-cursors wall, which is the one thing a GPU is actually good at.
- **Emit** (starts bitmap → spans): the CPU's tzcnt-chain walk is ISA-blocked
  on NEON (M7: no compaction/permute). **The GPU blocker is different, and
  this is the key point the brief asks about**: the GPU does not need the
  primitive NEON lacks, because it decomposes the problem differently. The
  CPU emit problem is a *serial* bit-extraction chain inside one core; on a
  GPU it becomes a *parallel enumeration* problem — chunk the bitmap, enumerate
  each chunk's set bits independently, hand the open-token carry across chunks
  via a count/last-position prefix pass. And the primitives the port does need
  exist natively in MSL — verified by compiling against this machine's Metal
  toolchain (metal 32023.928): `popcount`, `ctz`, `clz`, `reverse_bits` all
  present (the last one makes `later_in_run` a direct port; the NEON path had
  to hand-roll bit reversal). What MSL lacks (`findLSB`, `bit_mask`,
  compaction/permute) is not needed by this decomposition.
- **Handoff**: spans land in a unified-memory buffer the CPU merge stage reads
  in place — zero-copy by construction (Apple unified memory; no PCIe
  traffic exists to eliminate, but also nothing to duplicate). The `Span`
  layout (`repr(C)`, two u32) is unchanged, so the merge stage cannot tell the
  difference.
- **Kernel granularity vs spec §4.1's 64–256 KB blocks**: the kernels process
  64 B blocks internally (the bitstream program's unit), but *dispatch*
  granularity is corpus-chunk scale (MBs): a Metal dispatch costs ~5–20 µs,
  so even a 64 KB dispatch would amortize to <1%, and at MB scale it is
  noise. The spec's block size is an input-staging concern; on unified memory
  it dissolves — the corpus buffer is resident once, every kernel reads it in
  place.

**What the GPU can do that NEON cannot** (the brief's question, answered):
(i) run thousands of independent segment cursors concurrently — the CPU's
multi-cursor attempt failed because one core's OoO engine already absorbs the
chain's latency (M6: interleaving lost 12–19%); a GPU has no such engine and
instead wins by brute-force concurrency across 40 cores × many resident
threads; (ii) `popcount`/`ctz`/`clz`/`reverse_bits` exist (verified), so emit
and the digit/scan algebras port without the ISA workarounds NEON lacks;
(iii) the rule algebra's ~144 u64 ops/block run on a machine with vastly
aggregate ALU throughput even if per-thread it is slower than a 4.4 GHz P-core.

**What the GPU cannot do**: (i) run the merge path — the fold probe is a
dependent random load into the 3.82 MiB vocab slab (~9 ns, M8 §1.3); GPU
random-access latency is worse than the CPU's L2-class probe, and the merge
sweep is a serial dependence per word (M5: "no SIMD width to win here"). The
fold probe + merge stays on the CPU — which is exactly why (a) is Amdahl-
capped; (ii) per-thread scalar performance: a GPU thread is not a P-core (no
OoO, lower clock, weaker 64-bit integer throughput — **unverified on this
machine; the prototype measures it**, and if Apple's u64 ALU runs at reduced
rate the kernel scales down proportionally); (iii) the serial carry chain
itself — the safe-split segmentation is what makes the GPU shape work, and it
is bounded by M6's condition (a segment is only independent where no ws/digit
run straddles its edges).

**Honest impact estimate.** Pretokenization is 18–20% of encode (M7 §1.2, M8
§1.2). If the GPU split stage reaches **≥20 GB/s** (≥10× the CPU's 1.56–1.86),
the pretokenization share of encode falls to ~2% → end-to-end **~1.18–1.25×**.
At 16t the pretoken stage (2.42 GB/s, M6) is already at the full pipeline's
rate (2.28) — the merge path binds there — so the 16t gain is the same Amdahl
slice, ~1.15–1.3×. This is the ceiling; it does not grow with kernel speed
past ~50 GB/s. **Of the 97× gap, candidate (a) honestly closes ~0.2×.**
Risk register: u64 ALU rate unverified (could halve the estimate); segment
count vs halo overhead tunable (M6's MIN_SEGMENT=512 B is the CPU's choice;
the GPU wants longer segments — 4–16 KB — to amortize the halo build+rule,
~3 blocks of overhead per segment); parity risk is real but bounded — the
safe-split algebra is already parity-proven on CPU, and the GPU port is
span-checksum-gated per the fnv1a contract.

### (b) Spec §5.3 approximate/speculative merge — draft in a cheap domain, verify on disagreement

**Mechanism.** For first-occurrence words, draft the merge in a cheaper domain
(e.g. rank-ordered pair lists without the MPHF verification chain), verify the
draft against the exact table on disagreement, fall back to the exact engine
when verification fails.

**The bound, confirmed on the current tree.** M7 §6.3 bounded this lever at the
cold-pass delta: ~15% of runtime at 200 MB with the 64K cache. The current tree
runs the 1M-slot cache (M7 §2 landed): the warm regime — where the bench lives
and where the 97× figure is quoted — has already reduced first-occurrence merge
work to **~1% of runtime** (M8 §6.3: "the warm regime ... has already reduced
it to ~1%"). First-occurrence work is the largest *warm merge block*, but the
warm merge block is itself ~1%: zeroing it entirely buys ≤1.01×. Cold single
pass: ~905K distinct words/200 MB must merge once; a draft+verify scheme saves
at most a fraction of the miss path's per-lookup latency, and verification
re-pays much of it (the expensive part *is* the table lookup). Honest ceiling:
**~5–8% cold, ~0–1% warm**. Verdict: **the M7 bound is confirmed, not refuted**
— the lever is real only in the cold regime the benchmark does not measure,
and it cannot be the redesign's primary direction. It stays a spec §5.3
deferred item.

### (c) Wider dense grid (M7's alternative for the floor)

**Mechanism.** Grow the dense pair grid (more top-ranked pairs in the
L2-resident array) so fewer pair lookups fall through to the MPHF.

**Evidence-bounded.** M5: 70.7% of pair lookups already hit the dense grid,
29.3% reach the MPHF. Widening the grid ~4× moves grid coverage to maybe
85–92% (the pair-rank distribution is heavy-tailed — the next tiers are thin),
cutting MPHF probes by ~⅓–½ of the 29.3%. But the grid's footprint grows
(M8 §1.3 prices exactly this crossing: 4→8 MiB costs +15% @1t, +50% @16t per
access), and the miss path it attacks is **~1% of runtime warm**. Honest
ceiling: **−15–25% on the miss path's lookup cost → ~5–9% cold pass, ~0%
warm**. Verdict: second-order, warm-neutral; not a redesign direction. It is a
cold-pass tuning knob, and the footprint lesson says size it by measurement,
not by hope.

### (d) CPU SIMD byte-parallel restructure of rule algebra/emit

**Mechanism.** Restructure the rule algebra from u64 bit-parallel planes to
NEON byte-parallel lanes, attacking the ~45-live-u64 register pressure by
changing the data shape instead of the carry shape.

**Evidence against, three ways.** (1) M8 §3 refuted the premise: the rule's
~58 cycles/block are op-count and dependency-bound, not spill-bound — lazy
carries (the register-pressure fix) measured split-neutral across four
interleaved launches, and bracket experiments showed neither the 36-instruction
precompute nor the call round-trip matters. (2) The bit-parallel algebra does
not map cleanly to byte lanes: the 9-plane shift structure (bk/fw carries
across 64-bit boundaries) becomes byte-granular cross-register state that NEON
expresses only through `ext`/`tbl` gymnastics — more ops, not fewer, for an
algebra whose win condition is *fewer* ops. (3) The register-pressure bound is
already spent: even a perfect rule rewrite leaves emit (39% of split cycles)
tzcnt-chain-bound, and the NEON ISA block on bulk position extraction stands
(M7, verified three ways). Honest ceiling: **1.5–2.5× on the rule block at
best → ~3–5% end-to-end**, with high parity risk. Verdict: **dominated by
(a)** — the same algebra, the same spans, run on the machine that actually has
the throughput for it. Not taken.

## 3. Target architecture and the quantified path

**Target: the spec §6 secondary path made real — GPU pretokenization as a
selectable path, CPU merge as the default primary (spec §9: no GPU-only
primary).** It is the only candidate with headroom (>1.1×), it is the necessary
first piece of any GPU route, and its parity contract (span checksum) is
already defined by the track.

Quantified path, piece by piece, against the 97× gap:

| piece | end-to-end ceiling | gap closed | status |
|---|---|---|---|
| (a) Metal pretokenization, ~20–60 GB/s kernel | **1.18–1.25×** | ~0.2× of 97× | **prototype this milestone** |
| (d) CPU byte-parallel rule restructure | 1.03–1.05× | ~0.03× | dominated by (a), not taken |
| (c) wider dense grid | 1.00× warm / 1.05–1.09× cold | ~0× warm | cold-pass knob only |
| (b) approximate merge (§5.3) | 1.00–1.01× warm / 1.05–1.08× cold | ~0× warm | bound confirmed (M7) |
| **all four, stacked optimistically** | **≤ ~1.3×** | **≤ ~0.3× of 97×** | |

After the best piece lands: **2.28 → ~2.7–3.0 GB/s @16t, still ~0.55% of
peak, still a ~75–80× gap.** The arithmetic is the finding: the ≥40% target
is unreachable in this space, and it is not close.

**What the ≥40% target would actually require** (stated so the PR can restate
the target honestly): the *whole* pipeline must become bandwidth-bound
streaming, which means changing the merge path's shape, not just moving
pretokenization to the GPU:

1. pretokenization: GPU, bandwidth-bound — candidate (a), this milestone's piece;
2. vocab probe: the 85%-of-pretokens fold probe becomes a *sequential* stream —
   pretoken keys sorted (or counted) so the probe stream is one pass over a
   sorted key array instead of 228.5M random probes/GB;
3. merge: data-parallel BPE over the corpus (rank-ordered pair lists applied
   corpus-wide), which changes the algorithm's execution order — bit-identity
   with the reference pipeline's per-word exactness must be re-proven from
   scratch, not inherited;
4. output: streaming materialization.

That is a ground-up pipeline redesign (a new track, honestly scoped as
multi-milestone with a real chance of not landing bit-identity), not a tuning
exercise — and steps 2–3 are worth more than everything in §2 combined, which
is itself the indictment of the current architecture: **~70% of encode is a
shape that cannot stream.**

## 4. Prototype plan (step 2 of the milestone)

Port the qwen4 path (digit_cap=1, `LUT_QWEN4`) as Metal kernels producing
**bit-identical spans**:

- CPU side keeps: `classify` (NEON, 15.9 GB/s — not the bottleneck the GPU is
  sent to attack; a first GPU classify port can follow) and the safe-split
  scan (a cheap tags pass).
- Kernel 1 (one thread per segment): halo + body block loop — build (scalar
  port of `build_block_scalar`, the parity ground truth), `cl100k_step` with
  the five carries (u128 `scanthru`/`to_lead` emulated as u64 pairs — MSL has
  no u128), `contractions` (scalar text reads at apostrophe positions),
  safe-split writes (body words only; the halo's patch is provably zero — the
  safe-split condition kills the steal marker at the edge — and the `anl`
  carry enters `None`, so no cross-segment write exists; the CPU segmented
  path relies on the same guarantees).
- Kernel 2/3 (emit): chunked bitmap enumeration — count + last-position pass,
  prefix pass, span-write pass with the open-token carry across chunks.
  `emit_plain` semantics exactly (span count = popcount of the starts bitmap).
- Parity contract: the GPU span stream folds (fnv1a over `(count, start, end)`
  triples, the bench's `SpanChecksum` contract) to the **same value as the CPU
  path** on enwik9-200m + a byte-value sweep corpus (every LUT entry exercised)
  + adversarial straddle cases. Any mismatch is a failed prototype, reported
  as such — the negative-result discipline applies.
- A/B: GPU split stage (kernels-only and end-to-end-with-classify) vs the CPU
  split stage on enwik9-200m, median of interleaved launches.
- Benchmark hygiene (step 4 of the brief): the machine carried load ~1.3–1.8
  for this session and the worker model may load the local GPU engine on
  demand; every timed run checks for contention (process list, load avg), uses
  the smallest sufficient buffer (200 MB subset), and the report carries the
  caveat. A number published without a quiet-GPU check is not published.

## 5. Target restatement (for the eventual PR)

The spec's ≥40%-of-peak success criterion is **not achievable by the reference
pipeline's architecture** — the measurement says so with a 75–80× residual
after the best candidate lands. Honest restatement options, in order:

1. **Stage-scoped target**: pretokenization/split stage ≥10× CPU (the GPU
   path's actual claim); full pipeline measured and reported against the
   bandwidth roofline, with the gap decomposed as §3 does.
2. **Architecture-replacement target**: keep ≥40%-of-peak as the *north star*
   but scope it to the sort-based streaming pipeline of §3 (steps 2–3), as its
   own track with its own bit-identity proof obligation.

What must NOT happen: landing a 1.2× piece and quoting it against a 40%-of-peak
target as if the gap were closed. The PR says what landed, what it bought, and
what the residual architecture cost is.