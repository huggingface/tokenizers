# BBT — Bandwidth-Bound Tokenizer: design

Status: design (milestone 1 of the BBT track). Everything here is local-branch work;
nothing is pushed or submitted upstream yet.

**Primary target vocabulary: the Qwen4 tokenizer** (ByteLevel BPE, 248,044-token vocab,
247,587 merges, GPT-2-style regex pretokenizer with a bare `\p{N}` digit rule).
Secondary fixtures: GPT-2. Target machine: Apple M4 Max (64 GB unified memory,
546 GB/s peak DRAM bandwidth); spec targets also name M5 Max / M5 Ultra.

Success criterion (spec §1, §10): sustained ≥40% of peak DRAM bandwidth on a large
sequential text stream while emitting **bit-identical token IDs** to the reference
pipeline for the same `tokenizer.json`. Before chasing that number we measure the
reference baseline (`bbt-bench`, milestone 3) — the design below is written against
what the current source actually does, which is already heavily optimized.

---

## 1. Where things live in this repo (survey, milestone 1)

The crate was restructured for 1.0-rc: the old monolithic `tokenizers/src` is now a
thin re-export shell over focused crates.

```
tokenizers/
  bitcannon/          SIMD pre-tokenization engine ("bitstream program" regexes)
    src/classify/     NEON / AVX / WASM byte classification → one Atom tag per byte
    src/simd/         NEON / x86 / RVV primitives
    src/models/       gpt2, cl100k, o200k, tekken, kimi, deepseek grammars
  tk-encode/          inference: the pipeline and every model engine
    src/tokenizer/pipeline/   Tokenizer, Model enum, parallel batch encode
    src/pre_tokenizers/       Split (regex), ByteLevel, Whitespace, Sequence, …
    src/models/bpe/           BPE: tables, word cache, merge_multipass, merge_hot_cold_queue
    src/utils/word_cache.rs   open-addressed pretoken→ids cache (gigatoken-style)
    src/utils/unrolled_regex.rs  recognizes the cl100k *family* (Qwen2/3/4 digit rule)
  tk-serialize/       the reader: tokenizer.json → Tokenizer (no serde) + criterion benches
  tk-convert/         legacy 1.0 → canonical 2.0 config upgrade
  tk-train/, tk-encode CLI, tk-convert CLI
bindings/python/      pyo3 bindings (encode path mirrors the Rust API)
```

Pipeline contract (`tk-encode/src/tokenizer/pipeline/mod.rs`):
`Normalizer → PreTokenizer → Model → PostProcessor → Decoder`.
Key traits: `Normalize`, `unsafe trait PreTokenize` (span-based, no allocation; spans
guarantee UTF-8 char boundaries so `PreTokens::iter` can `get_unchecked`), and
`Tokenize` (models; `tokenize_spans` hands a whole chunk's spans in one call).
`Model` is an enum (`BPE`, `Unigram`, `WordLevel`, `WordPiece`) dispatched in
`Tokenizer::encode`. Parallelism: `encode_batch` splits a batch into chunks across a
thread pool (`pipeline/parallel.rs`), each chunk fused end-to-end with its own scratch.

### What already exists that the BBT spec asks for

| Spec element | Current source |
|---|---|
| §4.2 / §5.2 data-parallel FST pretokenizer | `bitcannon` — bit-parallel bitstream regex, 64 bytes per u64 op, one fused block loop; NEON+AVX classify; parity-tested byte-exact vs the regex oracle (`bitcannon/tests/parity.rs`) |
| §4.3 L0 pretoken cache | `tk-encode/src/utils/word_cache.rs` — Swiss-table-style tag+slot cache of pretoken→ids inside the BPE model, ids inline, spill buffer for long encodings |
| §4.4 BPE merge engines | `models/bpe/merge_multipass.rs` (short words) + `merge_hot_cold_queue.rs` (long words), gated by first content byte (`build_byte_to_gate`) |
| §4.5 contiguous u32 output | `Token` is layout-identical to `u32` (asserted in `models/bpe/model.rs`); cache probes store ids straight into the output `Vec<Token>` |
| Qwen4 pretokenizer | native since milestone 4: `Grammar::Qwen4` → `bitcannon_qwen4` (§2) |

So BBT is **not** a from-scratch tokenizer: it is a bandwidth-engineering program on
top of engines that already exist. The work is (a) measure where the current pipeline
is compute/cache-bound rather than DRAM-bound, (b) close the gaps the spec names,
(c) keep bit-identity provable at every step.

## 2. Qwen4 specifics

`tokenizer.json` (v1.0 format, converted by `tk-convert` at load):

- model: `BPE`, byte-level, 248,044 vocab / 247,587 merges, 33 added tokens
- pretokenizer: `Sequence[ Split(regex, Isolated), ByteLevel ]` where the regex is
  cl100k-family with a bare `\p{N}` digit rule — **but not the Qwen2/3 pattern the
  recognizer knows**. Qwen4 rule 2 is `[\p{L}\p{M}]+` (letters ∪ combining marks),
  vs Qwen2/3's `\p{L}+`, and rule 4 excludes `\p{M}` from "other". The structural
  recognizer (`tk-encode/src/utils/unrolled_regex.rs`) returns `None` for it, so today
  the reference path falls back to the system-regex backend (`fancy-regex`).
  **First BBT grammar target: a `qwen4` variant of the cl100k family** — the GPT-family
  class LUT already has a `Mark` atom (6) sitting in "other"; Qwen4 needs a letter-run
  stream of `l | mark` and "other" excluding marks. Parity-tested against the regex
  oracle like every other grammar (`bitcannon/tests/parity.rs`).
- no normalizer (empty), ByteLevel post-processor and decoder

Drop-in compatibility therefore means: **same `tokenizer.json`, same component
pipeline, identical `(id, offsets)` stream** — verified against the reference
`Tokenizer::encode` on real corpora, not re-derived.

### Baseline (milestone 3, measured 2026-12-15)

Machine: **Apple M4 Max, 64 GB** (546 GB/s peak DRAM). Corpus: enwik9, 1,000,000,000
bytes (public-domain Wikipedia text, `~/.cache/bbt-corpus/`, outside the repo).
Tokenizer: Qwen4 (`qwen4-tokenizer.json`, v1.0 → canonicalized at load), `no_specials`.
Harness: `tokenizers/bbt-bench`.

| config | text GB/s | Mtok/s | note |
|---|---|---|---|
| 1 thread | 0.045 | 12.3 | 200 MB subset |
| 4 threads, 8 MiB chunks | **0.12** | 32.4 | best observed |
| 8 threads | 0.09 | 25.2 | regression |
| 16 threads | 0.07–0.10 | 19–27 | regression; E-core contention suspected |
| 16 threads, 1 GB full corpus, 64 MiB chunks | 0.06 | 17.9 | 15 chunks |

Full-corpus reference checksum (the bit-identity target for every BBT stage):
`fnv1a=1bb27409bc8babeb xor=00000000000207ca sum=2710312064928 count=297685529`.

Reading: the reference pipeline is compute-bound at ~0.02% of peak bandwidth —
2–3 orders of magnitude below the ≥40%-of-peak target. The regex-backend
pretokenizer and the per-pretoken merge path dominate; neither streams. Threading
scales sub-linearly and *regresses* past 4 threads, so the pool/E-core story is part
of the problem, not the solution. This is the baseline every milestone must beat
while holding the checksum.

### After the Qwen4 grammar (milestone 4, measured 2026-12-15)

`bitcannon_qwen4` — the cl100k rule algebra with `LUT_QWEN4` (Mark joins the letter
code, deepseek-style) — plus `Grammar::Qwen4` recognition. Parity-tested byte-exact
vs the onig oracle (phase sweep + 4,000 fuzz texts carrying `\u{0301}`/`\u{200D}`),
and the `bbt-bench` build now compiles **without** `fancy-regex`: Qwen4 can only run
through the native path. The full-enwik9 checksum is **identical** to the
regex-backend baseline above — bit-identity proven end-to-end.

| config | regex backend | native qwen4 | scaling (native) |
|---|---|---|---|
| 1 thread | 0.045 GB/s | **0.23 GB/s** | 5.1x |
| 16 threads, 1 GB | 0.06 GB/s | **2.10–2.16 GB/s** | near-linear to 16t |

35x on the full corpus from one grammar change. Still ~1% of the ≥40%-of-peak
target: the remaining budget is the BPE merge path (248K vocab probes), not
pretokenization. GPT-2 fixture sanity-checked on the refactored shared code
(0.75 GB/s @ 16t, checksum stable).

## 3. Architecture: spec stages mapped onto the crate

### Stage 1 — input streaming (spec §4.1)
Reference: the corpus is read once and chunked (line-aligned) for `encode_batch`;
each chunk streams through the fused pipeline. BBT work:
- 64–256 KB aligned block loads with software prefetch / non-temporal hints where
  the pipeline re-reads (pretokenize pass + model pass over the same bytes);
- single-pass UTF-8 validation fused into the block loader (optional);
- pin large buffers, no copies: the corpus stays `&[u8]`-backed; spans index it.

### Stage 2 — pretokenization (spec §4.2, §5.2)
`bitcannon` already is the "vectorized Mealy machine with bit-parallel classes".
BBT work:
- multi-cursor ILP: run 4–8 independent block cursors per core with safe split
  points (a split is safe where no rule straddles it — the bitstream carries make
  this checkable per block edge; the existing `back`/`fwd` carry machinery defines
  exactly the dependency window);
- measure mispredicts/IPC first (Instruments); the current single-cursor loop may
  already be bandwidth-bound at 64 B/op — only add cursors where the profile says so.

### Stage 3 — multi-level pretoken cache (spec §4.3, §5.1)
The existing `word_cache` is the L0. BBT extension:
- **L1**: hierarchical residue index over pretoken bytes (mod 2^31−1, 2^31−3 …):
  carry-free component-wise residues, collisions resolved in the residue domain
  before any byte compare; sized 100K–1M entries, L2/L3-resident;
- **L2** (optional, later): compressed cold storage in large sequential blocks —
  only worth it if cold-cache runs show the miss path dominates;
- hit → emit precomputed ids (already how L0 works: ids inline in the slot);
  miss → merge path, then insert.
All levels sit behind the same `ProbeEmit` interface the BPE model already uses, so
the model code does not branch on cache level.

### Stage 4 — BPE merge, misses only (spec §4.4, §5.3)
Keep `merge_multipass` / `merge_hot_cold_queue` as the exact engines. Speculative
approximate merge (§5.3) is explicitly *deferred*: it can only land if exactness is
cheaply verifiable, and the existing engines are already gated by word length/first
byte. No change unless profiling shows merge dominates the miss path.

### Stage 5 — output materialization (spec §4.5)
Already contiguous u32. BBT work: non-temporal stores for the id buffer when the
batch is larger than L2; delta encoding only if bandwidth counters show output
writeback is a real fraction of traffic (it is ~4 bytes per ~4 bytes of input at
1 token/byte — not negligible, measure before acting).

### Cross-cutting: threading and cores (spec §6)
- P-core affinity pinning for the encode pool (new, `#[cfg]`-gated, opt-in flag);
- scale curve 1→N cores until the memory wall (bench reports per-thread-count GB/s);
- unified memory: no host↔device copies anywhere; Metal path is out of scope for v1
  (non-goal §9: GPU-only primary path).

## 4. Unsafe Rust inventory and gating

| Where | What | Gate |
|---|---|---|
| `bitcannon` classify/simd | NEON/AVX intrinsics, u64 bit algebra | already in repo, parity-tested |
| `PreTokenize` spans | `get_unchecked` on pretoken slices | existing `unsafe trait` contract (char-boundary invariants, documented) |
| word cache probe | `*mut u32` store into output Vec (layout assertion) | existing, asserted at compile time |
| **new**: residue cache | pointer arithmetic in residue tables, possible unsafe hash probes | new code: safe Rust first; unsafe only where profiled, each with a `// SAFETY:` + a parity test |
| **new**: core pinning | `libc` thread affinity | feature-gated (`bbt-pin`), off by default, no-op where unsupported |

Rule for the whole track: every unsafe addition ships with (a) a safety comment,
(b) a bit-identity test vs the reference path, (c) a fallback flag to disable it.

## 5. Validation (spec §8)

- **Bit-identity**: `bbt-bench --checksum` prints a stable fold of the token id
  stream (and count). Reference = stock pipeline on the same machine. Any BBT stage
  must reproduce the reference checksum on enwik9 + Qwen4 and GPT-2 fixtures.
- **Corpus**: enwik9 (1 GB public-domain Wikipedia text, kept *outside* the repo at
  `~/.cache/bbt-corpus/`, never committed); GPT-2 fixture for a second grammar.
- **Measurement**: wall-clock GB/s from the bench; achieved DRAM bandwidth and cache
  miss rates cross-checked with `powermetrics` / Instruments; report warm and cold
  (first-touch) numbers separately; scaling curve over thread counts.
- Unit parity tests live next to each new engine (pattern already set by
  `bitcannon/tests/parity.rs` and `models/bpe/tests.rs`).

## 6. Roadmap (each milestone = commit; correctness before speed)

1. **Survey** — this doc. *(done)*
2. **Design doc** — committed. *(done)*
3. **Baseline harness** — `tokenizers/bbt-bench` binary: loads a tokenizer.json +
   corpus, reports text GB/s, tokens/s, ids checksum, per-thread scaling. Baseline
   numbers for Qwen4 + enwik9 recorded in §2. *(done)*
4. **Qwen4 grammar** — `bitcannon_qwen4`: cl100k family with `[\p{L}\p{M}]+` letter
   runs, parity-tested vs the regex oracle; recognizer extended. Puts the primary
   target's pretokenizer on the SIMD path. *(done — 35x, checksum bit-identical)*
5. **Profile the merge path** — where the remaining 0.23 GB/s single-core goes
   (vocab probes, word cache, merge engines); Instruments/powermetrics counters.
   *(done — `BBT-MERGE-PROFILE.md`: fold 85% / cache 10.6% / misses 4.4%; multipass
   amplifies pair lookups 5x; rewrite landed: 85M → 31.6M lookups/run, +5–9% 1t,
   checksums bit-identical)*
6. **Pretoken-span extraction with safe split points** — multi-cursor bitcannon,
   parity-tested. *(done — `BBT-M6-REPORT.md`: safe-split mechanism + interleaved
   driver landed and parity-tested; interleaving measured slower (ILP hypothesis
   refuted), speculative build +8-9% kept; single cursor stays the default)*
7. **Multi-level pretoken cache** — L1 residue index behind the existing probe
   interface, bit-identity tests. *(resolved — `BBT-M7-REPORT.md`: the L0 "most-frequent"
   tier was built to spec and reverted (milestone 6); the misses turned out to be ~54%
   evicted repeats, not distinct words, and the spec's 100K–1M-entry sizing landed as the
   existing Swiss table at 1M slots (+49% 1t warm); the residue-indexed compact tier was
   built and measured to lose every regime, and was reverted — retention quality and
   coverage dominate footprint and probe shape on this path)*
8. **SIMD/NEON tuning + prefetch/NT hints + P-core pinning** — profiled, gated.
9. **Integration + exact-match suite** vs reference on both fixtures, warm/cold.
10. **Bandwidth measurement + tuning** toward the ≥40%-of-peak target; roofline
   evidence that the kernel is memory-bound.

Non-goals for v1 (spec §9): SentencePiece/Unigram BBT path, vocabulary training,
GPU primary path.