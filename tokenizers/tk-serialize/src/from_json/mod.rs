//! Build a [`Tokenizer`] from a `tokenizer.json`.
//!
//! Reads the canonical `2.0` format and nothing else. A legacy file is tk-convert's input, not
//! this reader's: it produces a `2.0` file, and only then does this run.
//!
//! A vocabulary named by path (`files`) is refused: tk-convert has nothing to rewrite it into.
mod added_tokens;
mod decoders;
mod model;
mod normalizers;
mod padding;
mod post_processors;
mod pre_tokenizers;
mod truncation;

#[cfg(test)]
mod tests;

use self::added_tokens::read_added_tokens;
use self::decoders::read_decoder;
use self::model::read_bpe;
#[cfg(feature = "unigram")]
use self::model::read_unigram;
#[cfg(feature = "wordlevel")]
use self::model::read_wordlevel;
#[cfg(feature = "wordpiece")]
use self::model::read_wordpiece;
use self::normalizers::{read_normalizers, read_piece_normalizer};
use self::padding::read_padding;
use self::post_processors::read_post_processor;
use self::pre_tokenizers::read_pre_tokenizer;
use self::truncation::read_truncation;
use crate::json::Json;
use std::collections::BTreeMap;
use tk_encode::Result;
use tk_encode::models::bpe::BPE;
#[cfg(feature = "wordpiece")]
use tk_encode::models::wordpiece::WordPiece;
use tk_encode::pipeline::{Model, Normalizer, NormalizerChain, PreTokenizer, Tokenizer};
use tk_encode::vocab::AddedVocabulary as BucketAddedVocabulary;

/// Caps applied while reading a `tokenizer.json`.
///
/// A config from the Hub is untrusted input, and a small file can ask for enormous tables:
/// a sparse vocabulary id, a merge list longer than the model, a huge base64 charsmap. Each
/// field is checked before the allocation it bounds. The defaults are far above any real
/// tokenizer; a server loading user files can lower them.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct LoadLimits {
    /// Number of entries a model vocabulary may hold.
    pub max_vocab_entries: usize,
    /// Highest token id anywhere in the vocabulary, added tokens or post-processor templates.
    pub max_token_id: u32,
    /// Number of BPE merges.
    pub max_merges: usize,
    /// Number of entries in `added_tokens`.
    pub max_added_tokens: usize,
    /// Longest single token or merge side, in bytes.
    pub max_token_bytes: usize,
    /// Decoded size of `precompiled_charsmap`, in bytes.
    pub max_charsmap_bytes: usize,
}

impl Default for LoadLimits {
    fn default() -> Self {
        Self {
            max_vocab_entries: 10_000_000,
            max_token_id: 16_000_000,
            max_merges: 10_000_000,
            max_added_tokens: 1_000_000,
            max_token_bytes: 1 << 20,
            max_charsmap_bytes: 64 << 20,
        }
    }
}

fn limit_error(
    field: &str,
    found: impl std::fmt::Display,
    limit: impl std::fmt::Display,
) -> tk_encode::Error {
    format!("tokenizer.json exceeds the `{field}` limit: {found} > {limit}").into()
}

pub(super) fn check_count(field: &str, found: usize, limit: usize) -> Result<()> {
    if found > limit {
        return Err(limit_error(field, found, limit));
    }
    Ok(())
}

pub(super) fn check_token_id(limits: &LoadLimits, id: usize) -> Result<()> {
    if id > limits.max_token_id as usize {
        return Err(limit_error("max_token_id", id, limits.max_token_id));
    }
    Ok(())
}

pub(super) fn check_token_bytes(limits: &LoadLimits, token: &str) -> Result<()> {
    if token.len() > limits.max_token_bytes {
        return Err(limit_error(
            "max_token_bytes",
            token.len(),
            limits.max_token_bytes,
        ));
    }
    Ok(())
}

fn unsupported(what: &str) -> tk_encode::Error {
    format!(
        "the slim JSON reader does not support {what}. Convert the config offline \
         (tk-convert), or build with the `config` feature for the full reader. You are probably attempting to read a legacy tokenizer.json file saved before v1."
    )
    .into()
}

/// A component this build *could* read if a feature were on. Distinct from [`unsupported`], because
/// the fix is a `--features` flag rather than an offline conversion.
// One arm per gated component calls this; it exists as soon as any of them is compiled out.
#[cfg(any(not(feature = "normalizers"), not(feature = "unicode-scripts")))]
fn needs_feature(what: &str, feature: &str) -> tk_encode::Error {
    format!("reading {what} needs the `{feature}` feature, which is off in this build").into()
}

// Free functions rather than inherent methods: `Tokenizer` is defined in `tk-encode`, and
// reading a `tokenizer.json` is this crate's whole job.
/// Read a `tokenizer.json` from a string.
pub fn from_json(text: &str) -> Result<Tokenizer> {
    from_json_with_limits(text, &LoadLimits::default())
}

/// Read a `tokenizer.json` from a string, refusing anything over `limits` before building
/// the table it bounds.
pub fn from_json_with_limits(text: &str, limits: &LoadLimits) -> Result<Tokenizer> {
    let doc = Json::parse(text)?;
    from_json_value(&doc, limits)
}

/// Read a `tokenizer.json` from a file.
pub fn from_json_file(path: impl AsRef<std::path::Path>) -> Result<Tokenizer> {
    let text = std::fs::read_to_string(path)?;
    from_json(&text)
}

/// Read a lone `post_processor` -- the value of that one key -- rather than a whole
/// `tokenizer.json`. `null` and the empty string are the default frame, the same as a config that
/// leaves the key out.
///
/// The bindings hold a post-processor on its own, so they need this half of the reader; going
/// through it is what keeps one parser for the canonical spelling.
pub fn post_processor_from_json(text: &str) -> Result<tk_encode::pipeline::PostProcessor> {
    let text = text.trim();
    if text.is_empty() || text == "null" {
        return Ok(tk_encode::pipeline::PostProcessor::default());
    }
    let doc = Json::parse(text)?;
    read_post_processor(Some(&doc), &LoadLimits::default())
}

/// Read a lone `padding`, the value of that one key. `null` means no padding.
pub fn padding_from_json(text: &str) -> Result<Option<tk_encode::PaddingParams>> {
    let doc = Json::parse(text)?;
    read_padding(Some(&doc).filter(|doc| !doc.is_null()))
}

/// Read a lone `truncation`, the value of that one key. `null` means no truncation.
pub fn truncation_from_json(text: &str) -> Result<Option<tk_encode::TruncationParams>> {
    let doc = Json::parse(text)?;
    read_truncation(Some(&doc).filter(|doc| !doc.is_null()))
}

fn from_json_value(doc: &Json<'_>, limits: &LoadLimits) -> Result<Tokenizer> {
    // `2.0` is the canonical format this crate reads and writes. A `1.0` file is a legacy file:
    // tk-convert turns one into a `2.0` file, and this reader never sees it.
    match doc.field("version").and_then(Json::as_str) {
        Some("2.0") => {}
        Some(v) => {
            return Err(format!("tokenizer version '{v}' is not `2.0`; convert it first").into());
        }
        None => return Err(unsupported("a config with no `version`")),
    }

    let normalizers = read_normalizers(doc.field("normalizer"), limits)?;
    let pre_tokenizer = read_pre_tokenizer(doc.field("pre_tokenizer"))?;

    let model_cfg = doc
        .field("model")
        .ok_or_else(|| -> tk_encode::Error { "config has no `model`".into() })?;
    let kind = model_kind(model_cfg)?;
    if model_cfg.get("files").is_some() {
        return Err(unsupported("a model whose vocab is a file path (`files`)"));
    }

    match kind {
        "BPE" => {
            let (vocab, merges, options) = read_bpe(model_cfg, limits)?;
            build(
                doc,
                normalizers,
                pre_tokenizer,
                vocab,
                |v| v.len(),
                |v, t| v.get(t).copied(),
                |vocab| {
                    let mut config = options;
                    config.vocab = vocab;
                    config.merges = merges;
                    Ok(Model::BPE(BPE::from_config(config)?))
                },
                limits,
            )
        }
        #[cfg(feature = "wordpiece")]
        "WordPiece" => build(
            doc,
            normalizers,
            pre_tokenizer,
            read_wordpiece(model_cfg, limits)?,
            |wp| wp.vocab.len(),
            |wp, t| wp.vocab.get(t).copied(),
            |wp| Ok(Model::WordPiece(WordPiece::from_config(wp)?)),
            limits,
        ),
        #[cfg(feature = "unigram")]
        "Unigram" => build(
            doc,
            normalizers,
            pre_tokenizer,
            read_unigram(model_cfg, limits)?,
            tk_encode::models::unigram::Unigram::get_vocab_size,
            tk_encode::models::unigram::Unigram::token_to_id,
            |u| Ok(Model::Unigram(u)),
            limits,
        ),
        #[cfg(feature = "wordlevel")]
        "WordLevel" => build(
            doc,
            normalizers,
            pre_tokenizer,
            read_wordlevel(model_cfg, limits)?,
            tk_encode::models::wordlevel::WordLevel::get_vocab_size,
            tk_encode::models::wordlevel::WordLevel::token_to_id,
            |wl| Ok(Model::WordLevel(wl)),
            limits,
        ),
        // Covers both an unrecognised `"type"` and a known one whose per-model feature is off,
        // because from here the two are indistinguishable: the arm simply is not compiled.
        other => Err(format!(
            "the slim JSON reader cannot read the `{other}` model: either it is not a model \
             type this crate knows, or its feature (`unigram`, `wordpiece`, `wordlevel`) is \
             off in this build"
        )
        .into()),
    }
}

fn build<M>(
    doc: &Json<'_>,
    normalizers: Vec<Normalizer>,
    pre_tokenizer: PreTokenizer,
    concrete: M,
    vocab_size: impl FnOnce(&M) -> usize,
    token_to_id: impl Fn(&M, &str) -> Option<u32>,
    lower: impl FnOnce(M) -> Result<Model>,
    limits: &LoadLimits,
) -> Result<Tokenizer> {
    let added = read_added_tokens(doc.field("added_tokens"), limits)?;

    let mut added_vocabulary = BucketAddedVocabulary::new();
    let chain = NormalizerChain(&normalizers);
    added_vocabulary.add_tokens(
        added,
        vocab_size(&concrete),
        |t| token_to_id(&concrete, t),
        Some(&chain),
    )?;
    let model = lower(concrete)?;

    Ok(Tokenizer::from_parts(
        added_vocabulary,
        normalizers,
        read_piece_normalizer(doc.field("piece_normalizer"))?,
        pre_tokenizer,
        model,
        read_post_processor(doc.field("post_processor"), limits)?,
        read_decoder(doc.field("decoder"))?,
        read_role_to_token(doc.field("role_to_token"))?,
        read_padding(doc.field("padding"))?,
        read_truncation(doc.field("truncation"))?,
    ))
}

/// `{"eos_token": "</s>", ...}`. Absent or `null` means the config declares no roles.
fn read_role_to_token(cfg: Option<&Json<'_>>) -> Result<BTreeMap<String, String>> {
    let Some(cfg) = cfg else {
        return Ok(BTreeMap::new());
    };
    let entries = cfg
        .entries()
        .ok_or_else(|| unsupported("a `role_to_token` that is not an object"))?;
    entries
        .map(|(role, token)| {
            let token = token
                .as_str()
                .ok_or_else(|| unsupported("a `role_to_token` value that is not a string"))?;
            Ok((role.to_string(), token.to_string()))
        })
        .collect()
}

/// Which model a config declares. Canonical files tag it; inferring the kind from which keys are
/// present is what tk-convert does to a legacy file before this reader sees it.
fn model_kind(cfg: &Json<'_>) -> Result<&'static str> {
    Ok(match cfg.type_tag() {
        Some("BPE") => "BPE",
        Some("Unigram") => "Unigram",
        Some("WordPiece") => "WordPiece",
        Some("WordLevel") => "WordLevel",
        Some(_) => "unknown",
        None => return Err(unsupported("a `model` with no `type`")),
    })
}
