use super::{LoadLimits, check_count, check_token_bytes, check_token_id, unsupported};
use crate::json::Json;
use tk_encode::Result;
use tk_encode::models::bpe::{BpeConfig, Merges, Vocab};
#[cfg(feature = "wordpiece")]
use tk_encode::models::wordpiece::WordPieceConfig;

pub(super) fn read_bpe(cfg: &Json<'_>, limits: &LoadLimits) -> Result<(Vocab, Merges, BpeConfig)> {
    // Stated on the model, not inferred from a `ByteLevel` pre-tokenizer: it describes how the
    // vocabulary is encoded, which is the model's business.
    let byte_level = cfg.need("BPE model", "byte_level", Json::as_bool)?;
    let vocab = read_vocab_object(cfg, limits)?;

    let merges_arr = cfg.need("BPE model", "merges", Json::as_array)?;
    check_count("max_merges", merges_arr.len(), limits.max_merges)?;
    let mut merges: Merges = Vec::with_capacity(merges_arr.len());
    for entry in merges_arr {
        let pair = entry
            .as_array()
            .ok_or_else(|| unsupported("a `merges` entry that is not a [left, right] pair"))?;
        match (
            pair.len(),
            pair.first().and_then(Json::as_str),
            pair.get(1).and_then(Json::as_str),
        ) {
            (2, Some(a), Some(b)) => {
                check_token_bytes(limits, a)?;
                check_token_bytes(limits, b)?;
                merges.push((a.to_string(), b.to_string()));
            }
            _ => return Err("a merge pair is not a pair of strings".into()),
        }
    }

    // Each option is left at its default unless the config names it, which is what the builder's
    let mut options = BpeConfig::default();
    options.dropout = cfg
        .field("dropout")
        .and_then(Json::as_f64)
        .map(|v| v as f32);
    options.unk_token = cfg
        .field("unk_token")
        .and_then(Json::as_str)
        .map(str::to_string);
    options.continuing_subword_prefix = cfg
        .field("continuing_subword_prefix")
        .and_then(Json::as_str)
        .map(str::to_string);
    options.end_of_word_suffix = cfg
        .field("end_of_word_suffix")
        .and_then(Json::as_str)
        .map(str::to_string);
    options.fuse_unk = cfg
        .field("fuse_unk")
        .and_then(Json::as_bool)
        .unwrap_or_default();
    options.byte_fallback = cfg
        .field("byte_fallback")
        .and_then(Json::as_bool)
        .unwrap_or_default();
    options.ignore_merges = cfg
        .field("ignore_merges")
        .and_then(Json::as_bool)
        .unwrap_or_default();
    options.byte_level = byte_level;
    Ok((vocab, merges, options))
}

fn read_vocab_object(cfg: &Json<'_>, limits: &LoadLimits) -> Result<Vocab> {
    let entries = cfg
        .field("vocab")
        .and_then(Json::entries)
        .ok_or_else(|| -> tk_encode::Error { "model has no `vocab` object".into() })?;
    check_count("max_vocab_entries", entries.len(), limits.max_vocab_entries)?;
    let mut vocab = Vocab::with_capacity(entries.len());
    for (token, id) in entries {
        let id = id.as_u32().ok_or_else(|| -> tk_encode::Error {
            format!("vocab entry {token:?} has a bad id").into()
        })?;
        check_token_id(limits, id as usize)?;
        check_token_bytes(limits, token)?;
        vocab.insert(token.to_string(), id);
    }
    Ok(vocab)
}

#[cfg(feature = "wordpiece")]
pub(super) fn read_wordpiece(cfg: &Json<'_>, limits: &LoadLimits) -> Result<WordPieceConfig> {
    let mut config = WordPieceConfig::default();
    config.vocab = read_vocab_object(cfg, limits)?;
    let max_chars = cfg
        .get("max_input_chars_per_word")
        .ok_or_else(|| -> tk_encode::Error {
            "WordPiece model has no `max_input_chars_per_word` (spell it `null` for no limit)"
                .into()
        })?;
    config.max_input_chars_per_word = if max_chars.is_null() {
        None
    } else {
        Some(max_chars.as_usize().ok_or_else(|| -> tk_encode::Error {
            "WordPiece model has a bad `max_input_chars_per_word`".into()
        })?)
    };
    config.unk_token = cfg
        .need("WordPiece model", "unk_token", Json::as_str)?
        .to_string();
    config.continuing_subword_prefix = cfg
        .need("WordPiece model", "continuing_subword_prefix", Json::as_str)?
        .to_string();
    Ok(config)
}

/// Unigram's vocab is an array of `[token, score]` pairs, and the scores decide the lattice, so a
/// score that is not a number is an error rather than a `0.0`.
///
/// The scores are read the way `serde_json` reads them, not the way `f64::from_str` does.
/// [`crate::vendored`] accumulates the digits into a `u64` and divides by a power of ten, which
/// lands one ULP off the correctly-rounded value for 8334 of t5's 32100 scores. Every score in that
/// file is exactly an `f32` widened to `f64`, so `from_str` would land *on* it and this lands next
/// to it -- deliberately, because the ids that ship today came from `serde_json`'s arithmetic.
#[cfg(feature = "unigram")]
pub(super) fn read_unigram(
    cfg: &Json<'_>,
    limits: &LoadLimits,
) -> Result<tk_encode::models::unigram::Unigram> {
    let entries = cfg.need("Unigram model", "vocab", Json::as_array)?;
    check_count("max_vocab_entries", entries.len(), limits.max_vocab_entries)?;
    let mut vocab = Vec::with_capacity(entries.len());
    for (id, entry) in entries.iter().enumerate() {
        check_token_id(limits, id)?;
        let pair =
            entry
                .as_array()
                .filter(|p| p.len() == 2)
                .ok_or_else(|| -> tk_encode::Error {
                    "a Unigram vocab entry is not a [token, score] pair".into()
                })?;
        let token = pair[0].as_str().ok_or_else(|| -> tk_encode::Error {
            "a Unigram vocab token is not a string".into()
        })?;
        check_token_bytes(limits, token)?;
        let score = pair[1].as_f64().ok_or_else(|| -> tk_encode::Error {
            "a Unigram vocab score is not a number".into()
        })?;
        vocab.push((token.to_string(), score));
    }
    // `field`, so an explicit `"unk_id": null` reads as "no unk", which is what it means.
    let unk_id = match cfg.field("unk_id") {
        Some(v) => Some(v.as_u32().ok_or_else(|| -> tk_encode::Error {
            "Unigram `unk_id` is not a usable index".into()
        })?),
        None => None,
    };
    let byte_fallback = cfg
        .field("byte_fallback")
        .and_then(Json::as_bool)
        .unwrap_or(false);
    tk_encode::models::unigram::Unigram::from(vocab, unk_id, byte_fallback)
}

#[cfg(feature = "wordlevel")]
pub(super) fn read_wordlevel(
    cfg: &Json<'_>,
    limits: &LoadLimits,
) -> Result<tk_encode::models::wordlevel::WordLevel> {
    let vocab = read_vocab_object(cfg, limits)?;
    let unk_token = cfg.need("WordLevel model", "unk_token", Json::as_str)?;
    tk_encode::models::wordlevel::WordLevel::builder()
        .vocab(vocab)
        .unk_token(unk_token.to_string())
        .build()
}
