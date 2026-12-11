//! The `pre_tokenizer` object, plus the field readers a `Metaspace` and a `Split` share.

#[cfg(not(feature = "unicode-scripts"))]
use super::needs_feature;
use super::unsupported;
use crate::json::Json;
use tk_encode::pipeline::PreTokenizer;
use tk_encode::pre_tokenizers::BertPreTokenizer;
use tk_encode::pre_tokenizers::CharDelimiterSplit;
use tk_encode::pre_tokenizers::Digits;
use tk_encode::pre_tokenizers::FixedLength;
use tk_encode::pre_tokenizers::Punctuation;
use tk_encode::pre_tokenizers::Sequence;
#[cfg(feature = "unicode-scripts")]
use tk_encode::pre_tokenizers::UnicodeScripts;
use tk_encode::pre_tokenizers::{Split as SplitPretok, SplitPattern};
use tk_encode::pre_tokenizers::{Whitespace, WhitespaceSplit};
use tk_encode::{RegexPattern, RegexSyntax};
use tk_encode::{Result, SplitDelimiterBehavior};

pub(super) fn read_pre_tokenizer(cfg: Option<&Json<'_>>) -> Result<PreTokenizer> {
    let Some(cfg) = cfg else {
        return Ok(PreTokenizer::None);
    };
    let kind = cfg
        .type_tag()
        .ok_or_else(|| unsupported("a pre-tokenizer with no `type`"))?;
    if read_byte_level_digits(cfg)? {
        return Err("pre_tokenizer.byte_level_digits belongs on a Split inside a Sequence".into());
    }

    if kind == "Sequence" {
        let members = cfg
            .field("pretokenizers")
            .and_then(Json::as_array)
            .unwrap_or(&[]);
        if members.iter().any(|m| m.type_tag() == Some("Sequence")) {
            return Err("Nesting Sequence pre tokenizers is not supported".into());
        }
        let mut built = Vec::with_capacity(members.len());
        let mut indices = Vec::new();
        for (index, member) in members.iter().enumerate() {
            if read_byte_level_digits(member)? {
                indices.push(index);
            }
            built.push(read_one_pre_tokenizer(member)?);
        }
        let sequence = Sequence::new(built).with_byte_level_digits(indices)?;
        return Ok(PreTokenizer::Sequence(sequence));
    }

    read_one_pre_tokenizer(cfg)
}

fn read_byte_level_digits(cfg: &Json<'_>) -> Result<bool> {
    match cfg.get("byte_level_digits") {
        Some(value) => value
            .as_bool()
            .ok_or_else(|| "pre_tokenizer.byte_level_digits must be a boolean".into()),
        None => Ok(false),
    }
}

fn read_one_pre_tokenizer(cfg: &Json<'_>) -> Result<PreTokenizer> {
    let kind = cfg
        .type_tag()
        .ok_or_else(|| unsupported("a pre-tokenizer with no `type`"))?;
    let b = |name: &str, default: bool| cfg.field(name).and_then(Json::as_bool).unwrap_or(default);

    Ok(match kind {
        "Metaspace" => return Err(unsupported("a `Metaspace` pre-tokenizer")),
        "ByteLevel" => return Err(unsupported("a `ByteLevel` pre-tokenizer")),
        "Split" => PreTokenizer::Split(read_split(cfg)?),
        "Whitespace" => PreTokenizer::Whitespace(Whitespace),
        "WhitespaceSplit" => PreTokenizer::WhitespaceSplit(WhitespaceSplit),
        "BertPreTokenizer" => PreTokenizer::Bert(BertPreTokenizer),
        #[cfg(feature = "unicode-scripts")]
        "UnicodeScripts" => PreTokenizer::UnicodeScripts(UnicodeScripts::new()),
        #[cfg(not(feature = "unicode-scripts"))]
        "UnicodeScripts" => {
            return Err(needs_feature(
                "the `UnicodeScripts` pre-tokenizer",
                "unicode-scripts",
            ));
        }
        "Digits" => PreTokenizer::Digits(Digits::new(b("individual_digits", false))),
        "Punctuation" => PreTokenizer::Punctuation(Punctuation::new(read_behavior(
            cfg,
            SplitDelimiterBehavior::Isolated,
        )?)),
        "CharDelimiterSplit" => {
            let d = cfg
                .field("delimiter")
                .and_then(Json::as_str)
                .and_then(|s| s.chars().next())
                .ok_or_else(|| -> tk_encode::Error {
                    "CharDelimiterSplit has no `delimiter`".into()
                })?;
            PreTokenizer::Delimiter(CharDelimiterSplit::new(d))
        }
        "FixedLength" => {
            let n = cfg.need("FixedLength", "length", Json::as_usize)?;
            PreTokenizer::FixedLength(FixedLength::new(n))
        }

        other => return Err(unsupported(&format!("the `{other}` pre-tokenizer"))),
    })
}

pub(super) fn read_char(cfg: &Json<'_>, key: &str) -> Result<char> {
    let s = cfg
        .field(key)
        .and_then(Json::as_str)
        .ok_or_else(|| -> tk_encode::Error { format!("missing `{key}`").into() })?;
    let mut chars = s.chars();
    match (chars.next(), chars.next()) {
        (Some(c), None) => Ok(c),
        _ => Err(format!("`{key}` must be exactly one character, got {s:?}").into()),
    }
}

fn read_split(cfg: &Json<'_>) -> Result<SplitPretok> {
    let pattern = cfg
        .field("pattern")
        .ok_or_else(|| -> tk_encode::Error { "Split has no `pattern`".into() })?;
    let behavior = read_behavior(cfg, SplitDelimiterBehavior::Isolated)?;
    let invert = cfg.field("invert").and_then(Json::as_bool).unwrap_or(false);
    let pattern = if let Some(s) = pattern.field("String").and_then(Json::as_str) {
        SplitPattern::String(s.to_string())
    } else if let Some(regex) = pattern.field("Regex") {
        SplitPattern::Regex(read_regex(regex)?)
    } else {
        return Err("Split `pattern` is neither `String` nor `Regex`".into());
    };
    #[cfg(feature = "fancy-regex")]
    let split = SplitPretok::new(pattern, behavior, invert)?;
    #[cfg(not(feature = "fancy-regex"))]
    let split = SplitPretok::native(pattern, behavior, invert)?;
    split.canonicalized_for_pipeline()
}

/// `regex` is the `{"pattern": "...", "syntax": "..."}` of a `{"Regex": ...}` pattern.
pub(super) fn read_regex(regex: &Json<'_>) -> Result<RegexPattern> {
    let pattern = regex.field("pattern").and_then(Json::as_str);
    let syntax = match regex.field("syntax").and_then(Json::as_str) {
        Some("fancy_regex") => Some(RegexSyntax::FancyRegex),
        Some("oniguruma") => Some(RegexSyntax::Oniguruma),
        _ => None,
    };
    let (Some(pattern), Some(syntax)) = (pattern, syntax) else {
        return Err(format!(
            "a `Regex` pattern must be an object with a `pattern` string and a `syntax` that is \
             \"oniguruma\" or \"fancy_regex\", got {regex:?}"
        )
        .into());
    };
    Ok(RegexPattern::new(pattern.to_string(), syntax))
}

fn read_behavior(
    cfg: &Json<'_>,
    default: SplitDelimiterBehavior,
) -> Result<SplitDelimiterBehavior> {
    let Some(name) = cfg.field("behavior").and_then(Json::as_str) else {
        return Ok(default);
    };
    // Spelled out to match the serialized names exactly; `Display for SplitDelimiterBehavior` is
    // pinned against serde by `display_matches_serde`, and this is the inverse of it.
    Ok(match name {
        "Removed" => SplitDelimiterBehavior::Removed,
        "Isolated" => SplitDelimiterBehavior::Isolated,
        "MergedWithPrevious" => SplitDelimiterBehavior::MergedWithPrevious,
        "MergedWithNext" => SplitDelimiterBehavior::MergedWithNext,
        "Contiguous" => SplitDelimiterBehavior::Contiguous,
        other => return Err(format!("unknown split behavior {other:?}").into()),
    })
}
