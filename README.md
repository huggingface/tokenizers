<p align="center">
    <br>
    <img src="https://huggingface.co/landing/assets/tokenizers/tokenizers-logo.png" width="600"/>
    <br>
<p>
<p align="center">
    <a href="https://github.com/huggingface/tokenizers/actions"><img alt="Build" src="https://github.com/huggingface/tokenizers/workflows/Rust/badge.svg"></a>
    <a href="https://crates.io/crates/tokenizers"><img alt="Crates.io" src="https://img.shields.io/crates/v/tokenizers.svg"></a>
    <a href="https://docs.rs/tokenizers/"><img alt="Docs" src="https://docs.rs/tokenizers/badge.svg"></a>
    <a href="#footprint"><img alt="Size" src="https://img.shields.io/badge/gzipped-148%20KB-brightgreen"></a>
    <a href="https://github.com/huggingface/tokenizers/blob/main/LICENSE"><img alt="License" src="https://img.shields.io/github/license/huggingface/tokenizers.svg?color=blue&cachedrop"></a>
</p>

The SOTA tokenization library on all languages, all models, all hardwares. 

Our goal with `tokenizers` is to develop and maintain the industry's standard tokenization engine, making it the defacto place for everyone to contribute to the whole ecosystem.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://huggingface.co/spaces/sbrandeis/tokenizers-v1-compat/resolve/main/banner-dark.png">
  <img alt="tokenizers v1.0.0 progress" src="https://huggingface.co/spaces/sbrandeis/tokenizers-v1-compat/resolve/main/banner-light.png">
</picture>

### Release candidate: v1.0.0.rc.x

As we are switching from 0.23 to v1.0.0, the current library does not ship all features. See the [roadmap](https://huggingface.co/docs/tokenizers/roadmap) for what is missing, what is planned, and what to do in the meantime.
We will publish a blog about what breaking changes we introduced. We strived to keep them as small as possible.


# Installation

```bash
pip install --pre tokenizers
```

For Rust, add the crate to your `Cargo.toml`:

```toml
[dependencies]
tokenizers = "1.0.0-rc.5"
```

Downloading from the Hub (`http`) is an opt-in feature. Training is not in this crate yet: use
the `tk-train` crate directly. The crate's
[Using the rust crate](tokenizers/README.md#using-the-rust-crate) section lists every feature and how to
build a smaller binary.

# Usage

```python
>>> from tokenizers import Tokenizer
>>> tokenizer = Tokenizer.from_pretrained("meta-llama/Llama-3.1-8B")   # or .from_file(path)
>>> compiled = tokenizer.compile()
>>> compiled.encode("Hello, y'all! How are you 😁 ?")
Encoding(ids=[128000, 9906, 11, 379, 65948, 0, 2650, 527, 499, 27623, 223, 949], type_ids=[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], attention_mask=[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1])
>>> compiled.encode(("What is this?", "A pair.")).type_ids
[0, 0, 0, 0, 0, 1, 1, 1, 1]
>>> compiled.tokenize("Hello")
['<|begin_of_text|>', 'Hello']
>>> compiled.decode([15339, 1917])
'hello world'
>>> compiled.decode_tokens(compiled.encode("Hello"))
['<|begin_of_text|>', 'Hello']
```

`Tokenizer` holds the `tokenizer.json` config and can be edited (e.g. `tokenizer.truncation = ...`);
`compile()` builds the `CompiledTokenizer` that encodes and decodes.

# Performance

<img alt="tokenizers v1 vs 0.23: up to 50× encode throughput, 13× lower p99 latency, 72% of linear scaling on 8 cores, 1.9× less heap, 5.1× smaller minimal binary" src="UPLOAD_URL_PERF_IMAGE" />

<details>
<summary>All numbers and how they were measured</summary>

`tokenizers` v1 (`1.0.0-rc.6`) against `tokenizers 0.23.1`, measured with
[tokbench](https://github.com/huggingface/tokbench). Throughput is single-threaded unless the row
says otherwise; speedups are geometric means of per-pair ratios, rounded down.

| | v1 vs 0.23 |
|---|--:|
| Encode throughput, best model and corpus (DeepSeek V4 on agentic SWE traces) | 50× |
| Encode throughput, geometric mean of 110 model and corpus pairs | 11× |
| p99 encode latency, 512-byte English, median of 8 models | 13× lower (11.9 µs vs 155.4 µs) |
| Encode throughput on 8 threads | 14× (v1 reaches 72% of linear scaling) |
| Decode throughput | 3.1× |
| Heap memory while encoding | 1.9× lower |
| Minimal binary, gzipped | 148.3 kB, 5.1× smaller than before the crate split ([details](#crate-size)) |

Encode throughput speedup by script:

| Hindi | Bengali | Arabic | Amharic | Korean | Chinese | Japanese |
|--:|--:|--:|--:|--:|--:|--:|
| 14.0× | 13.2× | 9.3× | 9.2× | 8.9× | 6.3× | 5.9× |

Encode throughput speedup by model family:

| BPE (GPT-2, Llama 3, DeepSeek V4) | WordPiece (BERT) | Unigram (T5) |
|--:|--:|--:|
| 21.5× | 5.9× | 2.9× |

Encode throughput speedup by CPU:

| AMD EPYC 7R13 | Intel Xeon 8375C | Intel Xeon 8488C | Apple M3 Ultra |
|--:|--:|--:|--:|
| 13.9× | 13.5× | 13.5× | 11.2× |

- **Throughput**: Apple M3 Ultra, 22 natural-text corpora × 5 models (GPT-2, Llama 3, DeepSeek V4,
  BERT, T5), synthetic added-token corpora excluded. The CPU table repeats the run on Hugging Face
  Jobs (`cpu-performance`, `cpu-basic`, `sprx8`).
- **Latency**: p99 of 1,000 English documents of 512 bytes per model, median over 8 BPE models
  (GPT-2, Llama 3, DeepSeek V4, Qwen2, gpt-oss, GLM-5.2, MiniMax, Nemotron 3), on an Intel Xeon
  8488C.
- **Scaling**: 1 to 8 threads pinned to 8 physical cores of the same Xeon 8488C, the same 8 models
  on English and Chinese; median efficiency at 8 threads.
- **Size**: stripped x86-64 Linux executables compressed with `gzip -9`.

</details>

# Bindings

| | status |
|---|---|
| [Rust](tokenizers) | ✅ reference implementation |
| [Python](bindings/python) | ✅ |
| [Node.js](bindings/node) | ✅ |
| [WebAssembly](bindings/wasm) | ✅ `tokenizers-wasm` on npm |
| C / C++ / Java / Go/ etc | 🚧 planned |
| [Ruby](https://github.com/ankane/tokenizers-ruby) | community, external repo |

<a name="footprint"></a>

# Crate details

## Crate size

| Build | Gzipped size |
|---|--:|
| `tokenizers` before the crate split | 758.3 kB |
| `tk-encode`, BPE only, stable `minsize` profile | 296.9 kB |
| `tk-encode`, BPE only, slimest (nightly, rebuilt std, `panic_immediate_abort`) | **148.3 kB** (5.1× smaller) |

Each `tk-encode` feature adds, on top of BPE only:

| Feature | | slimest | `minsize` |
|---|---|--:|--:|
| `unigram` | Unigram model | +13.1 kB | +16.6 kB |
| `wordpiece` | WordPiece model | +9.6 kB | +11.2 kB |
| `wordlevel` | WordLevel model | +3.1 kB | +3.5 kB |
| `normalizers` | Unicode normalization | +91.8 kB | +96.1 kB |
| `unicode-scripts` | script splitting | +11.9 kB | +12.1 kB |
| `parallelism` | parallel batches | +26.1 kB | +28.6 kB |

Each optional crate adds, on top of `tk-encode` (`minsize`):

| Crate | | `minsize` |
|---|---|--:|
| `tk-serialize` | read `tokenizer.json` | +43.8 kB |
| `tk-convert` | upgrade legacy JSON | +38.3 kB |
| `tk-train` | train vocabularies | +37.6 kB |

Stripped executables compressed with `gzip -9`, built for x86_64-unknown-linux-gnu at [`v1.0.0-rc.6`](https://github.com/huggingface/tokenizers/releases/tag/v1.0.0-rc.6).

## Sub-crates

<details>
<summary><b><code>tk-encode</code></b> — the inference engine</summary>

The models (BPE, Unigram, WordPiece, WordLevel) and the full pipeline: `Normalizer`,
`PreTokenizer`, `Model`, `PostProcessor`, `Decoder`.

**Why separate:** you don't need all features to serve a model in production settings. Splitting it from training
means a serving binary never links a trainer, a corpus reader, legacy converters, etc.
</details>

<details>
<summary><b><code>bitcannon</code></b> — bitstream pre-tokenization</summary>

Unicode tag classification plus pre-tokenization as a **bitstream program**. Follows *Interleaved Bitstream Execution for Multi-Pattern Regex Matching on GPUs*
(MICRO'25, [10.1145/3725843.3756052](https://doi.org/10.1145/3725843.3756052)) but we added our own algorithm to make sure we don't need a parabix engine. 
Characters are first classified into "tags", which use a sparse table generated when compiling `bitcannon`. This means there are 0 depencencies to the heavy unicode tables.

Ships byte-exact grammars for gpt2 / ByteLevel, cl100k, o200k, tekken, deepseek and kimi-k2.
The classes or tags each have a high and low nibble (encoded on a u8), and carry refinement when needed. Using u8 tags allows us to leverage less bitsream, meaning have a simpler / faster pre tokenization.

**Why separate:** we just thought it might be useful to some people someday. As far as we know, this implementation is the fastest for every single pretokenizer regex on CPU.
</details>

<details>
<summary><b><code>tk-serialize</code></b> — the reader</summary>

`from_json_file` turns a canonical `tokenizer.json` into a `Tokenizer`.

**Why separate:** this just makes it optional for some usecases!
</details>

<details>
<summary><b><code>tk-convert</code></b> — the upgrade pass</summary>

`canonicalize_file` rewrites legacy a `tokenizer.json` written by any older version of this library into
the canonical form the reader accepts. A pure JSON→JSON rewrite; it depends on nothing but
`std::path` and `serde_json`.

**Why separate:** every config ever published stays readable without the runtime carrying a decade
of compatibility branches. But, the legacy code amounted to quite a lot of the final crate size. Disabling it allows on device builds to be smaller.
</details>

<details>
<summary><b><code>tk-train</code></b> — the training half</summary>

The `Trainer` trait, every concrete `*Trainer`, `TrainerWrapper` and the `Trainable` extension.

The `tokenizers` crate does not re-export it. Its API will still change, so the crate stays 0.x
until it settles. It trains only the models whose feature is on (`bpe`, `unigram`, `wordpiece`,
`wordlevel`). Add `esaxx_fast` for the C++ suffix array behind Unigram training.

**Why separate:** training is a batch job on a workstation; inference is a hot loop in a server.
They have opposite constraints, so they get opposite dependency budgets.
</details>

<details>
<summary><b><code>bitmap_gen</code></b> — dev-only table generator</summary>

`cargo run -p bitmap_gen` regenerates `bitcannon`'s committed classify tables from `unicode-properties`, emitting one `Atom` tag per codepoint.

**Why separate — this is what buys the zero Unicode dependency.** `unicode-properties` is a
dependency of *this* crate and of nothing else: the tables it produces are checked into
`bitcannon/src/classify/atom_tables.rs` as ordinary source, so the Unicode data is resolved once, at
development time, by a crate that is never linked into anything that ships and is never published.
No build script either — `bitcannon` compiles with no code generation step, and a release binary
contains the tags without containing a Unicode crate to derive them. The release workflow re-runs
the generator and fails if the committed table differs, so "baked" cannot silently mean "stale".
</details>

<details>
<summary><b><code>tokenizers</code></b> — umbrella</summary>

A thin re-export so existing `tokenizers::…` paths keep working. Depend on this one unless you know
you want less.
</details>

## Hardware

**No SIMD is required.** Every kernel has a portable path that is always compiled and is the
byte-exact test oracle for its vectorised siblings, so correctness never depends on a kernel being
present — only throughput does.

<details>
<summary>Which ops are hardware-adapted</summary>

| op | aarch64 | x86_64 | wasm32 | portable fallback |
|---|---|---|---|---|
| Unicode atom classify | NEON (baseline) | AVX-512 VBMI → SSE4.1/SSSE3, runtime-detected | SIMD128 | `classify_scalar` |
| bitstream block build | NEON | SSE/AVX | — | `build_block_scalar` |
| literal & added-token scan | NEON | x86_64 | — | scalar |
| vocab bucket nibble match | NEON | — | — | scalar |

aarch64 selects at compile time (NEON is baseline). x86_64 dispatches at runtime via
`is_x86_feature_detected!`, so one binary covers every x86_64 CPU since 2008. wasm32 needs the
`simd128` target feature; without it, the scalar walk.
</details>

# Acknowledgements

This work stands on the shoulders of a lot of open source projects. Thanks to all of them for their great work.

[gigatoken](https://github.com/marcelroed/gigatoken),
[tiktoken](https://crates.io/crates/tiktoken-rs), [kitoken](https://crates.io/crates/kitoken),
[tokie](https://crates.io/crates/tokie), [fastokens](https://crates.io/crates/fastokens),
[wordchipper](https://crates.io/crates/wordchipper) and
[ai-tokenizer](https://www.npmjs.com/package/ai-tokenizer) each pushed on what a fast tokenizer can
be; we read that work, and several of the ideas above reached us because another project showed
they were worth trying.

Docs: [guide](https://huggingface.co/docs/tokenizers/index) ·
[quicktour](https://huggingface.co/docs/tokenizers/quicktour) ·
[docs.rs](https://docs.rs/tokenizers/)
