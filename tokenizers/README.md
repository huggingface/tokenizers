<p align="center">
    <br>
    <img src="https://huggingface.co/landing/assets/tokenizers/tokenizers-logo.png" width="600"/>
    <br>
<p>
<p align="center">
    <img alt="Build" src="https://github.com/huggingface/tokenizers/workflows/Rust/badge.svg">
    <a href="https://github.com/huggingface/tokenizers/blob/master/LICENSE">
        <img alt="GitHub" src="https://img.shields.io/github/license/huggingface/tokenizers.svg?color=blue">
    </a>
    <a href="https://docs.rs/tokenizers/">
        <img alt="Doc" src="https://docs.rs/tokenizers/badge.svg">
    </a>
</p>
<br>


The 🤗 Tokenizers library.

The implementation is split across crates (each built on internal engines — `tk_encode` on the
`bitcannon` SIMD pre-tokenizer, and the shared `bitmap_gen` tables):

- [`tk_encode`] — inference: the model engines and the full pipeline components
  ([`Normalizer`], [`PreTokenizer`], [`Model`], [`PostProcessor`], [`Decoder`]).
- `tk_serialize` — the reader: `from_json_file` turns a canonical `tokenizer.json` into a
  [`Tokenizer`], with no serde anywhere.
- `tk_convert` — the upgrade pass (behind the default `convert` feature): `canonicalize_file`
  rewrites a `tokenizer.json` written by an older version into the canonical form that reader
  accepts.

[`Normalizer`]: pipeline::Normalizer
[`PreTokenizer`]: pipeline::PreTokenizer
[`Model`]: pipeline::Model
[`PostProcessor`]: pipeline::PostProcessor
[`Decoder`]: decoders::Decoder

This `tokenizers` crate re-exports them under `tokenizers::…` and adds single-step loaders:
[`from_file`], [`from_str`], [`from_bytes`], and (with `http`) `from_pretrained`. By default
they accept both legacy `1.0` and canonical `2.0` files; disable `convert` for a smaller,
serde-free build that only reads `2.0`.

### Using the rust crate

Add it to your `Cargo.toml`:

```toml
[dependencies]
tokenizers = "1.0.0-rc.5"
```

The default features cover inference: every model, normalizer and pre-tokenizer,
multi-threaded batch encoding, automatic `1.0 → 2.0` config upgrades, and writing a tokenizer
back out as JSON.

Downloading from the Hugging Face Hub is opt-in:

```toml
tokenizers = { version = "1.0.0-rc.5", features = ["http"] }
```

Training is not in this crate yet, because its API will still change. To train a model,
depend on the `tk-train` crate (versioned 0.x) directly.

For a smaller build, turn the defaults off and keep only what your `tokenizer.json` needs.
A config that names a component you compiled out fails at load.

```toml
tokenizers = { version = "1.0.0-rc.5", default-features = false, features = ["bpe"] }
```

| Feature | Default | What it turns on |
|---|---|---|
| `bpe` | yes | The BPE model. |
| `unigram` | yes | The Unigram model. |
| `wordpiece` | yes | The WordPiece model. |
| `wordlevel` | yes | The WordLevel model. |
| `normalizers` | yes | The normalizers that need Unicode tables: `NFC`, `NFD`, `NFKC`, `NFKD`, `Nmt`, `BertNormalizer`, `Precompiled` and `StripAccents`. The others are always built. |
| `unicode-scripts` | yes | The `UnicodeScripts` pre-tokenizer. |
| `parallelism` | yes | Batch encoding across threads, with rayon. |
| `serialize` | yes | Writing a tokenizer back out as `tokenizer.json` (`to_json`). Reading is always built. |
| `convert` | yes | Loads older `1.0` `tokenizer.json` files by upgrading them in memory (pulls in `tk-convert` and `serde_json`). Turn off for a smaller, serde-free build that only reads `2.0` files. |
| `http` | no | Loads `tokenizer.json` directly from the Hugging Face Hub (`from_pretrained`). |
| `regex` | no | A regex engine (`fancy-regex`) for `Split` and `Replace` regex patterns that the built-in pre-tokenizer does not cover. Without it, those configs fail at load. Plain-string patterns work either way. |

### What rc0 does not have

The mutable authoring surface — `Tokenizer::new`, the component setters, `add_tokens`, and
`save` — is **not** in this release. [`Tokenizer`] is read-only once loaded: it encodes and
decodes what a `tokenizer.json` describes (and can be serialized back out with `to_json`). See
`REQUIRED_FOR_V1.md` at the repository root for the full list and why each one is deferred.

### Tokenization example

```rust
use tokenizers::{DecodeOptions, EncodeOptions};

let tokenizer = tokenizers::from_file("./tokenizer.json")?;
let encodings = tokenizer.encode("Hello, world!", &EncodeOptions::default()).wait()?;
let text = tokenizer.decode(encodings[0].ids(), &DecodeOptions::default())?;
```
