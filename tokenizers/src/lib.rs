#![cfg_attr(docsrs, feature(doc_cfg))]
#![doc(html_favicon_url = "https://huggingface.co/favicon.ico")]
#![doc(html_logo_url = "https://huggingface.co/landing/assets/huggingface_logo.svg")]

//! The 🤗 Tokenizers library.
//!
//! The implementation is split across crates (each built on internal engines — `tk_encode` on the
//! `bitcannon` SIMD pre-tokenizer, and the shared `bitmap_gen` tables):
//!
//! - [`tk_encode`] — inference: the model engines and the full pipeline components
//!   ([`Normalizer`], [`PreTokenizer`], [`Model`], [`PostProcessor`], [`Decoder`]).
//! - `tk_serialize` — the reader: `from_json_file` turns a canonical `tokenizer.json` into a
//!   [`Tokenizer`], with no serde anywhere.
//! - `tk_convert` — the upgrade pass (behind the default `convert` feature): `canonicalize_file`
//!   rewrites a `tokenizer.json` written by an older version into the canonical form that reader
//!   accepts.
//!
//! [`Normalizer`]: pipeline::Normalizer
//! [`PreTokenizer`]: pipeline::PreTokenizer
//! [`Model`]: pipeline::Model
//! [`PostProcessor`]: pipeline::PostProcessor
//! [`Decoder`]: decoders::Decoder
//!
//! This `tokenizers` crate re-exports them under `tokenizers::…` and adds single-step loaders:
//! [`from_file`], [`from_str`], [`from_bytes`], and (with `http`) `from_pretrained`. By default
//! they accept both legacy `1.0` and canonical `2.0` files; disable `convert` for a smaller,
//! serde-free build that only reads `2.0`.
//!
//! ## Using the rust crate
//!
//! Add it to your `Cargo.toml`:
//!
//! ```toml
//! [dependencies]
//! tokenizers = "1.0.0-rc.5"
//! ```
//!
//! The default features cover inference: every model, normalizer and pre-tokenizer,
//! multi-threaded batch encoding, automatic `1.0 → 2.0` config upgrades, and writing a tokenizer
//! back out as JSON.
//!
//! Downloading from the Hugging Face Hub is opt-in:
//!
//! ```toml
//! tokenizers = { version = "1.0.0-rc.5", features = ["http"] }
//! ```
//!
//! Training is not in this crate yet, because its API will still change. To train a model,
//! depend on the `tk-train` crate (versioned 0.x) directly.
//!
//! For a smaller build, turn the defaults off and keep only what your `tokenizer.json` needs.
//! A config that names a component you compiled out fails at load.
//!
//! ```toml
//! tokenizers = { version = "1.0.0-rc.5", default-features = false, features = ["bpe"] }
//! ```
//!
//! | Feature | Default | What it turns on |
//! |---|---|---|
//! | `bpe` | yes | The BPE model. |
//! | `unigram` | yes | The Unigram model. |
//! | `wordpiece` | yes | The WordPiece model. |
//! | `wordlevel` | yes | The WordLevel model. |
//! | `normalizers` | yes | The normalizers that need Unicode tables: `NFC`, `NFD`, `NFKC`, `NFKD`, `Nmt`, `BertNormalizer`, `Precompiled` and `StripAccents`. The others are always built. |
//! | `unicode-scripts` | yes | The `UnicodeScripts` pre-tokenizer. |
//! | `parallelism` | yes | Batch encoding across threads, with rayon. |
//! | `serialize` | yes | Writing a tokenizer back out as `tokenizer.json` (`to_json`). Reading is always built. |
//! | `convert` | yes | Loads older `1.0` `tokenizer.json` files by upgrading them in memory (pulls in `tk-convert` and `serde_json`). Turn off for a smaller, serde-free build that only reads `2.0` files. |
//! | `http` | no | Loads `tokenizer.json` directly from the Hugging Face Hub (`from_pretrained`). |
//! | `regex` | no | A regex engine (`fancy-regex`) for `Split` and `Replace` regex patterns that the built-in pre-tokenizer does not cover. Without it, those configs fail at load. Plain-string patterns work either way. |
//!
//! ## Roadmap
//!
//! [`Tokenizer`] is read-only once loaded, and some `0.x` features such as offsets and training
//! are missing. See the [roadmap](https://huggingface.co/docs/tokenizers/roadmap) for the full list, what is planned, and what to do in the meantime.
//!
//! ## Tokenization example
//!
//! ```no_run
//! use tokenizers::{DecodeOptions, EncodeOptions};
//!
//! let tokenizer = tokenizers::from_file("./tokenizer.json")?;
//! let encodings = tokenizer.encode("Hello, world!", &EncodeOptions::default()).wait()?;
//! let text = tokenizer.decode(encodings[0].ids(), &DecodeOptions::default())?;
//! # Ok::<(), tokenizers::Error>(())
//! ```

use std::path::Path;

#[cfg(feature = "http")]
mod from_pretrained;

// ---------------------------------------------------------------------------
// Inference — re-exported from `tk-encode`.
// ---------------------------------------------------------------------------
// Public for the Python bindings, which validate `Regex` patterns with `SysRegex`.
#[doc(hidden)]
pub use tk_encode::utils;
pub use tk_encode::{
    decoders, models, normalizers, piece_normalizers, pipeline, pre_tokenizers, vocab,
};

// Mirror the tk-encode top-level re-exports.
#[cfg(feature = "parallelism")]
pub use tk_encode::parallelism;
pub use tk_encode::pipeline::{
    DecodeOptions, DecodeStream, EncodeOptions, Encoding, Input, Inputs, Override, Token, Tokenizer,
};
pub use tk_encode::{
    Error, PaddingDirection, PaddingParams, PaddingStrategy, RegexPattern, RegexSyntax, Result,
    SplitDelimiterBehavior, TruncationDirection, TruncationParams, TruncationStrategy,
    pad_encodings,
};

// ---------------------------------------------------------------------------
// The reader and the writer — re-exported from `tk-serialize`.
// ---------------------------------------------------------------------------
// Public for the Python bindings, which encode `precompiled_charsmap` with it.
#[cfg(feature = "normalizers")]
#[doc(hidden)]
pub use tk_serialize::BASE64;
#[cfg(feature = "serialize")]
pub use tk_serialize::to_json;
// Public for the Python bindings, which generate their component classes from these.
#[doc(hidden)]
pub use tk_serialize::{
    decoder_schemas, normalizer_schemas, piece_normalizer_schemas, pre_tokenizer_schemas, schemas,
};
pub use tk_serialize::{from_json, from_json_file};
// Public for the Python bindings, which keep padding and truncation as JSON in their spec.
#[doc(hidden)]
pub use tk_serialize::{padding_from_json, truncation_from_json};
// Public for the Python bindings: their spec and their reprs.
#[cfg(feature = "serialize")]
#[doc(hidden)]
pub use tk_serialize::{padding_to_json, str_to_json, truncation_to_json};

// ---------------------------------------------------------------------------
// The legacy-config upgrade pass — all that is left of the config layer.
// ---------------------------------------------------------------------------
// Public for the Python bindings, which upgrade a `tokenizer.json` before building their spec.
#[cfg(feature = "convert")]
#[doc(hidden)]
pub use tk_convert::canonicalize_value;
#[cfg(feature = "convert")]
#[cfg_attr(docsrs, doc(cfg(feature = "convert")))]
pub use tk_convert::{ConvertError, canonicalize_file, canonicalize_str};

// ---------------------------------------------------------------------------
// Single-step loaders (auto-canonicalizing legacy 1.0 -> 2.0 when `convert` is on).
// ---------------------------------------------------------------------------

/// Load a [`Tokenizer`] from a `tokenizer.json` file.
///
/// Upgrades legacy `1.0` configs automatically when the `convert` feature is enabled (default);
/// otherwise reads canonical `2.0` files directly via [`from_json_file`].
pub fn from_file(path: impl AsRef<Path>) -> Result<Tokenizer> {
    #[cfg(feature = "convert")]
    {
        let canonical = canonicalize_file(path)?;
        from_json(&canonical)
    }
    #[cfg(not(feature = "convert"))]
    {
        from_json_file(path)
    }
}

/// Load a [`Tokenizer`] from a `tokenizer.json` string.
///
/// Upgrades legacy `1.0` configs automatically when the `convert` feature is enabled (default);
/// otherwise reads canonical `2.0` JSON directly via [`from_json`].
pub fn from_str(json: &str) -> Result<Tokenizer> {
    #[cfg(feature = "convert")]
    {
        let canonical = canonicalize_str(json)?;
        from_json(&canonical)
    }
    #[cfg(not(feature = "convert"))]
    {
        from_json(json)
    }
}

/// Load a [`Tokenizer`] from the UTF-8 bytes of a `tokenizer.json` file.
///
/// Upgrades legacy `1.0` configs automatically when the `convert` feature is enabled (default);
/// otherwise only canonical `2.0` configs are accepted.
pub fn from_bytes(bytes: impl AsRef<[u8]>) -> Result<Tokenizer> {
    let json = std::str::from_utf8(bytes.as_ref())?;
    from_str(json)
}

#[cfg(feature = "http")]
#[cfg_attr(docsrs, doc(cfg(feature = "http")))]
pub use from_pretrained::{FromPretrainedParameters, from_pretrained};

#[cfg(test)]
mod tests {
    use super::*;

    const LEGACY_V1_JSON: &str = r#"{
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": null,
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": false,
            "ignore_merges": false,
            "vocab": {"h": 0, "e": 1, "l": 2, "o": 3, "he": 4, "hel": 5, "hell": 6, "hello": 7},
            "merges": ["h e", "he l", "hel l", "hell o"]
        }
    }"#;

    const CANONICAL_V2_JSON: &str = r#"{
        "version": "2.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": null,
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": false,
            "byte_level": false,
            "ignore_merges": false,
            "vocab": {"h": 0, "e": 1, "l": 2, "o": 3, "he": 4, "hel": 5, "hell": 6, "hello": 7},
            "merges": [["h", "e"], ["he", "l"], ["hel", "l"], ["hell", "o"]]
        }
    }"#;

    struct TempFile(std::path::PathBuf);
    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn encode_ids(tok: &Tokenizer, text: &str) -> Vec<u32> {
        let encodings = tok.encode(text, &EncodeOptions::default()).wait().unwrap();
        encodings[0].ids().to_vec()
    }

    #[test]
    fn from_str_and_from_bytes_load_canonical_v2() {
        let tok = from_str(CANONICAL_V2_JSON).unwrap();
        let tok_bytes = from_bytes(CANONICAL_V2_JSON.as_bytes()).unwrap();

        for tok in [&tok, &tok_bytes] {
            assert_eq!(encode_ids(tok, "hhello"), [0, 7]);
        }
    }

    #[cfg(feature = "convert")]
    #[test]
    fn loaders_auto_canonicalize_legacy_v1() {
        // Slim reader remains strictly 2.0-only.
        assert!(from_json(LEGACY_V1_JSON).is_err());

        let path = TempFile(std::env::temp_dir().join(format!(
            "tokenizers-umbrella-v1-{}.json",
            std::process::id()
        )));
        std::fs::write(&path.0, LEGACY_V1_JSON).unwrap();
        assert!(from_json_file(&path.0).is_err());

        let tok_str = from_str(LEGACY_V1_JSON).unwrap();
        let tok_bytes = from_bytes(LEGACY_V1_JSON.as_bytes()).unwrap();
        let tok_file = from_file(&path.0).unwrap();
        for tok in [&tok_str, &tok_bytes, &tok_file] {
            assert_eq!(encode_ids(tok, "hhello"), [0, 7]);
        }
    }

    #[cfg(not(feature = "convert"))]
    #[test]
    fn without_convert_feature_legacy_v1_is_rejected() {
        assert!(from_str(LEGACY_V1_JSON).is_err());
        assert!(from_bytes(LEGACY_V1_JSON.as_bytes()).is_err());

        let path = TempFile(std::env::temp_dir().join(format!(
            "tokenizers-umbrella-v1-reject-{}.json",
            std::process::id()
        )));
        std::fs::write(&path.0, LEGACY_V1_JSON).unwrap();
        assert!(from_file(&path.0).is_err());
    }

    #[test]
    fn pad_encodings_matches_batch_padding() {
        let tok = from_str(CANONICAL_V2_JSON).unwrap();
        let padding = PaddingParams::batch_longest().with_pad_id(99);
        let texts = ["hhello", "hello"];

        // Padding applied by `encode` to a whole batch.
        let options = EncodeOptions::default().with_padding(padding.clone());
        let batch = tok.encode(texts.as_slice(), &options).wait().unwrap();

        // Padding applied afterwards to encodings that were made one at a time.
        let mut collected: Vec<Encoding> = texts
            .iter()
            .flat_map(|text| {
                tok.encode(*text, &EncodeOptions::default().without_padding())
                    .wait()
                    .unwrap()
            })
            .collect();
        assert!(collected.iter().all(|e| e.attention_mask().is_none()));
        pad_encodings(&mut collected, &padding).unwrap();

        assert_eq!(collected, batch);
        assert_eq!(collected[0].ids(), [0, 7]);
        assert_eq!(collected[1].ids(), [7, 99]);
        assert_eq!(collected[1].attention_mask().unwrap(), [1, 0]);
    }

    #[cfg(feature = "serialize")]
    #[test]
    fn round_trip_with_to_json() {
        let tok = from_str(CANONICAL_V2_JSON).unwrap();
        let written = to_json(&tok).unwrap();
        // Output is canonical 2.0, so the slim reader accepts it directly.
        let reloaded = from_json(&written).unwrap();
        assert_eq!(encode_ids(&reloaded, "hello"), [7]);
    }
}
