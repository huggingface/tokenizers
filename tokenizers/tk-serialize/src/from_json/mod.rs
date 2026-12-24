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
    let doc = Json::parse(text)?;
    from_json_value(&doc)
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
    read_post_processor(Some(&doc))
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

fn from_json_value(doc: &Json<'_>) -> Result<Tokenizer> {
    // `2.0` is the canonical format this crate reads and writes. A `1.0` file is a legacy file:
    // tk-convert turns one into a `2.0` file, and this reader never sees it.
    match doc.field("version").and_then(Json::as_str) {
        Some("2.0") => {}
        Some(v) => {
            return Err(format!("tokenizer version '{v}' is not `2.0`; convert it first").into());
        }
        None => return Err(unsupported("a config with no `version`")),
    }

    let normalizers = read_normalizers(doc.field("normalizer"))?;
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
            let (vocab, merges, options) = read_bpe(model_cfg)?;
            build(
                doc,
                normalizers,
                pre_tokenizer,
                vocab,
                |v| next_model_id(v.values().copied()),
                |v, t| v.get(t).copied(),
                |vocab| {
                    let mut config = options;
                    config.vocab = vocab;
                    config.merges = merges;
                    Ok(Model::BPE(BPE::from_config(config)?))
                },
            )
        }
        #[cfg(feature = "wordpiece")]
        "WordPiece" => build(
            doc,
            normalizers,
            pre_tokenizer,
            read_wordpiece(model_cfg)?,
            |wp| next_model_id(wp.vocab.values().copied()),
            |wp, t| wp.vocab.get(t).copied(),
            |wp| Ok(Model::WordPiece(WordPiece::from_config(wp)?)),
        ),
        #[cfg(feature = "unigram")]
        "Unigram" => build(
            doc,
            normalizers,
            pre_tokenizer,
            read_unigram(model_cfg)?,
            |u| Ok(u.get_vocab_size()),
            tk_encode::models::unigram::Unigram::token_to_id,
            |u| Ok(Model::Unigram(u)),
        ),
        #[cfg(feature = "wordlevel")]
        "WordLevel" => build(
            doc,
            normalizers,
            pre_tokenizer,
            read_wordlevel(model_cfg)?,
            |wl| next_model_id(wl.vocab().map(|(_, id)| id)),
            tk_encode::models::wordlevel::WordLevel::token_to_id,
            |wl| Ok(Model::WordLevel(wl)),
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

fn next_model_id(ids: impl Iterator<Item = u32>) -> Result<usize> {
    let next_id = ids.max().map_or(0, |id| u64::from(id) + 1);
    usize::try_from(next_id).map_err(|_| "model token IDs exhaust the available ID space".into())
}

fn build<M>(
    doc: &Json<'_>,
    normalizers: Vec<Normalizer>,
    pre_tokenizer: PreTokenizer,
    concrete: M,
    next_model_id: impl FnOnce(&M) -> Result<usize>,
    token_to_id: impl Fn(&M, &str) -> Option<u32>,
    lower: impl FnOnce(M) -> Result<Model>,
) -> Result<Tokenizer> {
    let added = read_added_tokens(doc.field("added_tokens"))?;
    // Sparse model IDs need not end at vocab.len() - 1. Only new tokens need an ID;
    // registering an existing model token remains valid even at the ID limit.
    let first_added_id = if added
        .iter()
        .any(|t| !t.content.is_empty() && token_to_id(&concrete, &t.content).is_none())
    {
        next_model_id(&concrete)?
    } else {
        0
    };

    let mut added_vocabulary = BucketAddedVocabulary::new();
    let chain = NormalizerChain(&normalizers);
    added_vocabulary.add_tokens(
        added,
        first_added_id,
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
        read_post_processor(doc.field("post_processor"))?,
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
