//! The `normalizer` object, flattened into the pipeline's `Vec<Normalizer>`, and the
//! `piece_normalizer` object.

#[cfg(not(feature = "normalizers"))]
use super::needs_feature;
use super::pre_tokenizers::read_regex;
use super::{LoadLimits, unsupported};
use crate::json::Json;
#[cfg(feature = "normalizers")]
use base64::Engine as _;
use tk_encode::Result;
use tk_encode::normalizers::ByteLevel as ByteLevelNormalizer;
use tk_encode::normalizers::Lowercase;
use tk_encode::normalizers::Prepend;
use tk_encode::normalizers::Strip;
use tk_encode::normalizers::{Replace, ReplacePattern};
use tk_encode::piece_normalizers::PrefixSpace;
use tk_encode::piece_normalizers::{Metaspace, PrependScheme, WhitespaceMatch};
use tk_encode::pipeline::{Normalizer, PieceNormalizer};

#[cfg(feature = "normalizers")]
use tk_encode::normalizers::{
    BertNormalizer, NFC, NFD, NFKC, NFKD, Nmt, PrecompiledNormalizer, StripAccents,
};

pub(super) fn read_normalizers(
    cfg: Option<&Json<'_>>,
    limits: &LoadLimits,
) -> Result<Vec<Normalizer>> {
    let mut out = Vec::new();
    if let Some(cfg) = cfg {
        push_normalizer(cfg, limits, &mut out)?;
    }
    Ok(out)
}

pub(super) fn read_piece_normalizer(cfg: Option<&Json<'_>>) -> Result<Option<PieceNormalizer>> {
    let Some(cfg) = cfg else {
        return Ok(None);
    };
    let kind = cfg
        .type_tag()
        .ok_or_else(|| unsupported("a piece normalizer with no `type`"))?;
    let owner = format!("the `{kind}` piece normalizer");
    let piece_normalizer = match kind {
        "Metaspace" => PieceNormalizer::Metaspace(Metaspace::new(
            super::pre_tokenizers::read_char(cfg, "replacement")?,
            read_prepend_scheme(cfg, &owner, "prepend")?,
            read_whitespace_match(cfg, &owner)?,
        )),
        "PrefixSpace" => PieceNormalizer::PrefixSpace(PrefixSpace::default()),
        other => return Err(unsupported(&format!("the `{other}` piece normalizer"))),
    };
    Ok(Some(piece_normalizer))
}

pub(super) fn read_prepend_scheme(cfg: &Json<'_>, owner: &str, key: &str) -> Result<PrependScheme> {
    match cfg.need(owner, key, Json::as_str)? {
        "always" => Ok(PrependScheme::Always),
        "first" => Ok(PrependScheme::First),
        "never" => Ok(PrependScheme::Never),
        other => Err(format!("unknown metaspace {key} {other:?}").into()),
    }
}

fn read_whitespace_match(cfg: &Json<'_>, owner: &str) -> Result<WhitespaceMatch> {
    match cfg.need(owner, "whitespace_match", Json::as_str)? {
        "only_space" => Ok(WhitespaceMatch::OnlySpace),
        "any_unicode" => Ok(WhitespaceMatch::AnyUnicode),
        other => Err(format!("unknown metaspace whitespace_match {other:?}").into()),
    }
}

fn push_normalizer(cfg: &Json<'_>, limits: &LoadLimits, out: &mut Vec<Normalizer>) -> Result<()> {
    let kind = cfg
        .type_tag()
        .ok_or_else(|| unsupported("a normalizer with no `type`"))?;
    let owner = format!("the `{kind}` normalizer");
    match kind {
        "Sequence" => {
            for member in cfg
                .field("normalizers")
                .and_then(Json::as_array)
                .unwrap_or(&[])
            {
                push_normalizer(member, limits, out)?;
            }
        }
        "Replace" => out.push(Normalizer::Replace(read_replace(cfg)?)),
        "Prepend" => {
            let prepend = cfg
                .field("prepend")
                .and_then(Json::as_str)
                .ok_or_else(|| -> tk_encode::Error { "Prepend has no `prepend` field".into() })?;
            out.push(Normalizer::Prepend(Prepend::new(prepend.to_string())));
        }
        "Strip" => out.push(Normalizer::Strip(Strip::new(
            cfg.need(&owner, "strip_left", Json::as_bool)?,
            cfg.need(&owner, "strip_right", Json::as_bool)?,
        ))),
        "Lowercase" => out.push(Normalizer::Lowercase(Lowercase)),
        "ByteLevel" => out.push(Normalizer::ByteLevel(ByteLevelNormalizer)),
        #[cfg(feature = "normalizers")]
        "BertNormalizer" => {
            let strip_accents = cfg
                .get("strip_accents")
                .ok_or_else(|| -> tk_encode::Error {
                    "BertNormalizer has no `strip_accents` (spell it `null` for the default)".into()
                })?
                .as_bool();
            out.push(Normalizer::Bert(BertNormalizer::new(
                cfg.need(&owner, "clean_text", Json::as_bool)?,
                cfg.need(&owner, "handle_chinese_chars", Json::as_bool)?,
                strip_accents,
                cfg.need(&owner, "lowercase", Json::as_bool)?,
            )));
        }
        #[cfg(feature = "normalizers")]
        "StripAccents" => out.push(Normalizer::StripAccents(StripAccents::new())),
        #[cfg(feature = "normalizers")]
        "NFC" => out.push(Normalizer::NFC(NFC)),
        #[cfg(feature = "normalizers")]
        "NFD" => out.push(Normalizer::NFD(NFD)),
        #[cfg(feature = "normalizers")]
        "NFKC" => out.push(Normalizer::NFKC(NFKC)),
        #[cfg(feature = "normalizers")]
        "NFKD" => out.push(Normalizer::NFKD(NFKD)),
        #[cfg(feature = "normalizers")]
        "Nmt" => out.push(Normalizer::Nmt(Nmt)),
        #[cfg(feature = "normalizers")]
        "Precompiled" => {
            let charsmap = cfg
                .field("precompiled_charsmap")
                .and_then(Json::as_str)
                .ok_or_else(|| -> tk_encode::Error {
                    "Precompiled has no `precompiled_charsmap`".into()
                })?;
            // Bound the decoded size before allocating the buffer: the base64 text is
            // untrusted and a three-byte estimate per four input bytes is an upper bound.
            let estimate = charsmap.len().saturating_mul(3) / 4 + 3;
            let cap = estimate.min(limits.max_charsmap_bytes);
            let mut bytes = vec![0u8; cap];
            let written = match crate::BASE64.decode_slice(charsmap, &mut bytes) {
                Ok(n) => n,
                Err(base64::DecodeSliceError::OutputSliceTooSmall) => {
                    return Err(format!(
                        "tokenizer.json exceeds the `max_charsmap_bytes` limit: decoded charsmap is larger than {}",
                        limits.max_charsmap_bytes
                    )
                    .into());
                }
                Err(base64::DecodeSliceError::DecodeError(e)) => {
                    return Err(format!("`precompiled_charsmap` is not valid base64: {e}").into());
                }
            };
            bytes.truncate(written);
            // The bytes go in beside the parsed value: they are the whole of this normalizer's
            // configuration, and `spm_precompiled` publishes them only through serde.
            out.push(Normalizer::Precompiled(
                PrecompiledNormalizer::from_charsmap(&bytes)?,
            ));
        }
        #[cfg(not(feature = "normalizers"))]
        "BertNormalizer" | "StripAccents" | "NFC" | "NFD" | "NFKC" | "NFKD" | "Nmt"
        | "Precompiled" => {
            return Err(needs_feature(
                &format!("the `{kind}` normalizer"),
                "normalizers",
            ));
        }
        other => return Err(unsupported(&format!("the `{other}` normalizer"))),
    }
    Ok(())
}

/// Shared by the `Replace` normalizer and the `Replace` decoder — the same type in both roles.
pub(super) fn read_replace_fields<'a>(cfg: &'a Json<'a>) -> Result<(ReplacePattern, &'a str)> {
    let pattern = cfg
        .field("pattern")
        .ok_or_else(|| -> tk_encode::Error { "Replace has no `pattern`".into() })?;
    let content = cfg
        .field("content")
        .and_then(Json::as_str)
        .ok_or_else(|| -> tk_encode::Error { "Replace has no `content`".into() })?;
    let pattern = if let Some(s) = pattern.field("String").and_then(Json::as_str) {
        ReplacePattern::String(s.to_string())
    } else if let Some(regex) = pattern.field("Regex") {
        ReplacePattern::Regex(read_regex(regex)?)
    } else {
        return Err("Replace `pattern` is neither `String` nor `Regex`".into());
    };
    Ok((pattern, content))
}

fn read_replace(cfg: &Json<'_>) -> Result<Replace> {
    let (pattern, content) = read_replace_fields(cfg)?;
    Replace::new(pattern, content)
}
