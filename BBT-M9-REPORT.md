# BBT milestone 9 — the architectural redesign: design verdict, Metal prototype to bit-identity, and the honest gap

Status: milestone 9 of the BBT track, measured 2026-12-15 on the Apple M4 Max
(64 GB, 546 GB/s peak DRAM, 40 GPU cores), branch `0xClandestine/bbt-tokenizer`,
local commits only. The machine was shared and carried load 0.6–3.3 for the
session, and the worker's own model is served by a **local** splash server
(`Jundot/Qwen4-35B-A3B-oQ3h-mtp`, port 8000) — its inference bursts contend with
GPU benchmarks (the brief's step-4 scenario, in full): two anomalous readings
(1.37/1.53 GB/s kernels-only) coincided with active inference and were discarded
as not standable; every reported number comes from a quiet window, re-verified
after the fact (the 200 MB A/B re-ran at 4.2×/12.3 GB/s post-amendment). Absolute
throughputs sit below the quiet-machine M8 figures (16t CPU: 1.72–1.87 GB/s here
vs M8's 2.28); every A/B below is interleaved (alternating launches) and reported
as medians, per the track's discipline. Where a number could not be stood behind,
it is not in this report.

Corpora and tokenizer as in `BBT-DESIGN.md` §2: enwik9 (1 GB) + the 200 MB
subset + the valid-UTF-8 sweep corpus (generated), Qwen4 (248,044 vocab).

**Headline**: the redesign design doc (`BBT-REDESIGN.md`) surveyed the
architectural space against the M5–M8 profiles and found exactly one candidate
with real headroom — the Metal pretokenization path — worth at most ~1.2×
end-to-end (Amdahl: pretokenization is 18–20% of encode). The prototype ports
the qwen4 pretokenizer to Metal kernels at **bit-identical spans** (the fnv1a
span-checksum contract, on the sweep, on enwik9-200m, and — with the path on —
on the full pipeline at 16t, reproducing M8's reference anchor). The stage
wins big: **4.2–4.4× the CPU split stage end-to-end, 8.4–9.6× kernels-only**.
The full pipeline does not: **~1.0× (a tie)** — the per-chunk copy-in/copy-out
and dispatch tax eat most of the stage win at 64 MB chunks, and pretokenization
is only ~19% of the merge-dominated pipeline anyway. **The ≥40%-of-peak target
stays unreachable by ~97–119× after the best piece lands, and no combination of
the surveyed candidates comes within 40× of it.** The blunt framing for the PR
is in §6.

---

## 1. The design verdict (`BBT-REDESIGN.md`, commit `0c1a7831`)

The four candidates, scored against the profile evidence (full survey in
`BBT-REDESIGN.md` §2):

| candidate | attacks | honest ceiling | verdict |
|---|---|---|---|
| (a) Metal pretokenization (spec §6 secondary path) | pretok = 18–20% of encode | **~1.2× end-to-end** (Amdahl-capped) | **the only piece with headroom — prototyped** |
| (b) approximate/speculative merge (§5.3) | first-occurrence floor | ~1% warm, ~5–8% cold | M7 bound **confirmed** on the current tree (warm first-occurrence work ≈ 1% of runtime) |
| (c) wider dense grid | MPHF probe share (29.3% of pair lookups) | ~0% warm, 5–9% cold | warm-neutral; a cold-pass knob, footprint-priced (M8 §1.3) |
| (d) CPU SIMD byte-parallel restructure | rule algebra (40% of split) | 1.03–1.05× | dominated by (a); M8 §3 refuted the register-pressure premise |

Stacked optimistically, all four land **≤ ~1.3×** end-to-end — the gap after
the best piece is ~75–80×. The doc's blunt finding: reaching ≥220 GB/s requires
the *whole* pipeline to stream — pretokenization on GPU **plus** a sort-based
data-parallel merge (the fold probe's 228.5M random probes/GB become one
sequential pass over a sorted key array) — a ground-up execution-order change
with its own bit-identity proof obligation, not a tuning exercise (§3).

**What the GPU can do that NEON cannot** (the brief's question): run thousands
of independent segment cursors concurrently (the CPU's multi-cursor attempt
failed because one core's OoO engine already absorbs the chain — M6); and the
MSL primitives the port needs exist natively — `popcount`, `ctz`, `clz`,
`reverse_bits` verified by compiling against this machine's toolchain — while
the GPU's emit decomposition (chunked parallel enumeration + prefix carry) does
not need the compaction/permute primitive NEON lacks at all. What the GPU
cannot do: run the merge path (dependent random probes into the 3.82 MiB vocab
slab — worse on GPU than the CPU's L2-class probe; the serial per-word sweep
has no SIMD width — M5), and per-thread scalar performance is below a P-core
(no OoO, lower clock — the u64-heavy rule algebra runs at whatever rate Apple's
64-bit integer ALU provides; measured below).

## 2. The prototype: bit-identical spans on the GPU (commits `7d60a068`, `c8e01906`)

### 2.1 Shape

One thread per **safe-split segment** (M6's segmentation — the carry state at a
safe edge is exactly reconstructible; parity-proven on CPU): each thread builds
the halo block (E-128's streams + the halo ruled with seeded carries, its starts
word never written), then runs the body blocks in order with exact carries.
Patches (steal ORs into the previous word) ride a per-block array and are OR-ed
in by the emit kernels — idempotent, after all retractions, matching the CPU's
write order. Emit = chunked `emit_plain`: count + last-position pass, single-
thread prefix (open-token carry + span base), span-write pass; span count =
popcount of the effective bitmap. Classify stays on CPU (NEON, 16 GB/s — not
the block the GPU is sent to attack; a GPU classify port can follow).

Port fidelity notes (all found by the parity gates, all fixed):

1. **The code-plane fill**: continuation bytes carry their lead's dense code on
   the p0/p1/p2 planes (`build_block_scalar`'s plane updates are outside the
   cont/lead branch — the fill that makes "previous char's class" a plain
   `<< 1`). The first port put the plane updates inside the lead branch; the
   sweep gate caught it at the first multi-byte construct.
2. **The emit chunk-base off-by-one**: chunk 0's peel (the bitmap's first set
   bit only opens) writes `count[0] - 1` spans, so chunk 1's base is
   `count[0] - 1`, not `count[0]` — a one-slot hole per corpus.
3. **Four shift-direction typos** in the rule's carried shifts (`pv.x << 63`
   where `>> 63` belonged) — caught by the block-bitmap diff when a letter-run
   start leaked at a block edge.

### 2.2 Parity — the fnv1a contract, everywhere it was checked

| gate | result |
|---|---|
| sweep: every valid 1/2/3/4-byte sequence (overlong/surrogate-excluded), phase-shifted + 32 adversarial constructs at every block phase | `fnv1a=b60b6d3d4c51b19f spans=18109` — **bit-identical** |
| enwik9-200m (45,693,259 spans = M8's pretoken count exactly) | `fnv1a=51eefd0c124d6c01` — **bit-identical** |
| full enwik9, 16t, **whole pipeline with the GPU path on** | `fnv1a=1bb27409bc8babeb count=297685529` — **bit-identical to M8's reference anchor** |
| 1t 50MB subset, both paths | `fnv1a=ef5b056d7d2a2d8f` — identical |
| bitcannon parity suite / tk-encode suite | 12/12 + 229 passed, with and without the feature |

**Known difference, out of contract**: invalid UTF-8 with continuation runs
longer than 3. The CPU's NEON build fill is a two-step vext fill that covers
cont runs ≤ 3 — exactly what a 4-byte char allows — and leaves later lanes at
CODE_CONT; the scalar reference (and the GPU port) fills any run length. The
two CPU paths already diverge there (NEON full block vs scalar tail), so the
divergence is not the GPU's to fix; valid UTF-8 is the pipeline's contract (the
bench reads a `String`; the encode API never sees invalid bytes), and on valid
UTF-8 all three agree — the sweep gate proves it over every sequence class.

### 2.3 Stage A/B (harness, enwik9-200m, interleaved, loaded machine)

| metric | CPU | GPU | ratio |
|---|---|---|---|
| split stage end-to-end (classify + split / classify + scan + kernels) | 1.54–1.55 GB/s | **6.45–6.84 GB/s** | **4.2–4.4×** |
| kernels-only (split + patch + emit, one run) | — | 12.9–14.9 GB/s | 8.4–9.6× the CPU split stage |
| kernel best-of, back-to-back hot | — | split+patch ~62 GB/s, emit ~79 GB/s | — |

Segment length (min-gap 16/64/256 blocks) is noise-flat (12.1–12.6 GB/s
kernels-only) — the kernel is not segment-parallelism-bound at these sizes.
**Achieved bandwidth utilization**: the split kernel reads tags (200 MB) +
writes starts/patch (50 MB) per 200 MB input ≈ 250 MB traffic at a 13.6 GB/s
input rate ≈ 17 GB/s ≈ **3% of peak**; emit moves ~2× the input bytes (spans)
at ~79 GB/s best ≈ 14% of peak. The kernels are nowhere near bandwidth-bound —
the ceiling is the per-thread build loop (a 64-iteration byte loop per block —
the scalar port of `build_block_scalar`; a bit-parallel or threadgroup-cooperative
build is the obvious next kernel optimization) and the dispatch tax (§4).

## 3. Integration: a selectable path behind the encode API (commit `c8e01906`)

Per the brief, the prototype won its stage, so it is integrated — as a
selectable path, CPU default primary per spec §9:

- `bbt-metal` grows a lib face: `split_qwen4(text, tags, out)` — per-thread
  **persistent session** (the encode pool's rayon workers are stable; the large
  buffers' first-touch page cost is paid once per thread, not once per chunk —
  measured: a fresh 366 MB spans buffer costs ~50–70 ms on first write, ~3 ms
  reused; the warm-up passes of the benchmark below pay it).
- Hooked into the `Grammar::Qwen4` dispatcher behind the tk-encode `bbt-metal`
  feature + runtime opt-in (`BBT_METAL=1`). Default build: byte-for-byte the
  old behavior (verified: identical checksums, feature build off vs default).
- Full-pipeline checksum with the path on: **bit-identical** (§2.2).

### 3.1 Full pipeline re-measurement

| config | CPU | GPU (BBT_METAL=1) | ratio |
|---|---|---|---|
| enwik9 1 GB, 16t, 64 MB chunks, interleaved ×5 (median; GPU won 3/5) | 550 ms = 1.82 GB/s | 541 ms = 1.85 GB/s | **~1.0× (tie, +1.7%)** |
| 50 MB subset, 1t | 139.1 ms = 0.38 GB/s | 137.5 ms = 0.38 GB/s | ~1.0× (tie) |

The stage's 4.2× does not survive to the pipeline, for two compounding reasons:

1. **Amdahl**: pretokenization is ~19% of encode; a 4.2× stage converts to at
   most ~1.16× even with zero overhead.
2. **The per-chunk tax**: copy-in (text+tags into the Metal buffers), the
   dispatch/sync tax (~10–15 ms per command-buffer set in an interleaved
   context), and copy-out (spans into the pipeline's `Vec`) cost ~15–40 ms per
   64 MB chunk — comparable to the entire CPU split stage per chunk. At 64 MB
   chunks this eats the stage win whole. Larger chunks amortize the tax toward
   the Amdahl ceiling (~1.16×), and zero-copy/page-aligned buffers would remove
   the copies — both are next-milestone work, and neither changes the order of
   magnitude: the ceiling is ~1.2×, not 97×.

Two measurement facts earned along the way (both discipline-relevant):

- **The token stream is chunk-size dependent**: whitespace runs straddling a
  chunk boundary pretokenize differently per chunking (100 MB subset: 16 MB
  chunks → 28,799,842 tokens; 100 MB chunks → 28,799,839). M8's reference
  anchor is tied to the default 64 MB chunking; the GPU path reproduces the
  anchor exactly under the same chunking. Chunk count = worker count, so A/Bs
  must hold the chunking identical across paths (a 256 MB-chunk run measured
  4 workers, not 16 — 0.64 GB/s on both paths).

## 4. The updated honest gap vs the ≥40%-of-peak target

Target: ≥220 GB/s sustained (40% of 546). Current full pipeline: **1.82–1.85
GB/s @16t on this machine's state (~119× gap; M8's quiet-machine anchor of
2.28 GB/s puts it at ~97×)**. The GPU pretokenization path lands at ~1.0–1.05×
end-to-end at current chunk granularity — **the gap is unmoved**. The lever
ledger, now closed on every named candidate:

- cache retention/sizing ✓ landed (+49% 1t, M7); L0 tier ✗ (M6); residue tier ✗ (M7);
- flat vocab layout ✗ (M8); rule register pressure ✗ neutral (M8); NEON emit ISA-blocked (M7);
- multi-cursor ✗ (M6); P-core pinning unavailable;
- **Metal pretokenization: stage 4.2× ✓ landed as a selectable path; pipeline ~1.0× — the Amdahl ceiling plus the per-chunk tax**;
- approximate merge (§5.3): bound confirmed, ~1% warm; wider dense grid: warm-neutral.

**Bluntly**: the ≥40% target is unreachable in this space — the best stacked
outcome of everything surveyed is ≤ ~1.3×, leaving a ~75–80× gap, and the one
piece that works (the GPU pretokenizer) is capped at ~1.2× by the architecture
around it. The target restatement belongs in the PR (`BBT-REDESIGN.md` §5):
either stage-scoped (pretokenization ≥10× CPU — achieved: 8.4–9.6× kernels-only,
4.2× stage e2e), or the north-star ≥40% re-scoped to the sort-based streaming
pipeline redesign (GPU pretokenization + sorted sequential vocab probe +
data-parallel merge + streaming output) as its own track with its own
bit-identity proof obligation. What must not happen: landing a ~1.0–1.2× piece
and quoting it against a 40%-of-peak target as if the gap were closed.

## 5. Benchmark hygiene (the brief's step 4)

- The machine was shared all session: load 0.6–3.3 (M-milestones ran at 0.7–2.3).
  The worker's model is served **locally** (splash server, port 8000) — the
  brief's contention scenario materialized: inference bursts compete with the
  kernel benchmarks for the GPU. Mitigation per the brief: timed runs were taken
  between model calls (quiet windows), buffer sizes kept to the smallest
  sufficient (200 MB subset for the stage A/B), and two readings that coincided
  with active inference (1.37/1.53 GB/s kernels-only vs the 12.3–14.9 GB/s
  quiet-window range) were discarded rather than published. The reported
  numbers re-verify post-amendment. The CPU-side load also shows in the absolutes
  (16t CPU 1.72–1.87 GB/s vs M8's 2.28 quiet-machine median).
- Every A/B is interleaved (alternating CPU/GPU launches) with medians reported;
  first-call first-touch costs are paid by the warm-up pass and excluded from
  the timed numbers; the 16t interleaved series (×5) is reported per-launch so
  the overlap is visible (GPU won 3/5 — the tie is within noise).
- `powermetrics` needs superuser here (as in M7/M8), so bandwidth utilization
  is derived from measured traffic, not hardware counters — stated where used.
- A number published without a quiet-machine check is not published: the 62/79
  GB/s kernel best-of numbers are flagged as back-to-back-hot context, not
  pipeline-representative; the pipeline-representative numbers are the
  interleaved ones.

## 6. Commits (this milestone)

```
0c1a7831 docs: BBT redesign — architectural survey vs profile, target verdict
7d60a068 feat: Metal pretokenization prototype — qwen4 spans bit-identical to CPU
c8e01906 feat: selectable Metal pretokenization path behind the encode API
2ee74a2a chore: drop one-off stage-debug scratch from the Metal harness
```

## 7. What is left (next-milestone candidates, in order)

1. **Kill the per-chunk tax** (the path's pipeline win is bounded by it):
   page-aligned zero-copy buffers (no copy-in/copy-out), larger dispatch
   granularity, or a fused dispatch shape — the stage's 4.2× should then convert
   toward the ~1.16× Amdahl ceiling.
2. **The build loop**: the split kernel's 64-iteration byte loop per block is
   its ALU ceiling — a bit-parallel or threadgroup-cooperative build (the NEON
   kernel's shape, in GPU primitives) is the path to the 20–60 GB/s the design
   doc's estimate assumed.
3. **GPU classify**: the CPU classify pass (16 GB/s) becomes the stage ceiling
   once the kernels speed up.
4. **The target restatement** for the PR (§4) — the owner's call, grounded in
   this report's numbers.