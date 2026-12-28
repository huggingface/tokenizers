//! The JSON→JSON pass that turns an old `tokenizer.json` into a canonical one, so that
//! `tk-serialize` needs no backwards-compatibility branch of its own. It edits a
//! `serde_json::Value`; it builds no component and names no wrapper enum.

use std::borrow::Cow;
use std::collections::HashSet;
use std::fmt::{self, Write as _};
use std::path::{Path, PathBuf};
use std::slice;

use serde_core::de::{
    self, Deserialize, DeserializeSeed, Deserializer, IgnoredAny, MapAccess, SeqAccess, Visitor,
};
use serde_json::{Map, Number, Value};

use crate::regex;

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ConvertError {
    #[error("the config is not JSON: {0}")]
    Json(#[from] serde_json::Error),

    #[error("cannot read {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("a tokenizer.json must be a JSON object, found {found}")]
    NotAnObject { found: &'static str },

    #[error("the config has no `model`")]
    MissingModel,

    #[error("`model` must be a JSON object, found {found}")]
    ModelNotObject { found: &'static str },

    #[error("`{key}` must be a JSON object or null, found {found}")]
    ComponentNotObject {
        key: &'static str,
        found: &'static str,
    },

    #[error("unknown tokenizer.json version {version}")]
    UnknownVersion { version: String },

    #[error("unknown keys in the tokenizer.json: {}", in_backticks(.keys))]
    UnknownKeys { keys: Vec<String> },

    #[error("legacy merge {merge:?} does not split into exactly two tokens on a space")]
    BadMerge { merge: String },

    #[error("a merge is neither a `[\"a\", \"b\"]` pair nor an `\"a b\"` string")]
    BadMergeShape,

    #[error("`merges` must be an array, found {found}")]
    MergesNotArray { found: &'static str },

    /// Spelled exactly as the two read paths spell it; a caller may be matching on the text.
    #[error("add_prefix_space does not match declared prepend_scheme")]
    PrefixSpaceMismatch,

    #[error("unknown metaspace prepend_scheme {scheme:?}")]
    UnknownPrependScheme { scheme: String },

    #[error(
        "a `Sequence` post-processor with more than one member that adds tokens is not supported"
    )]
    PostProcessorSequenceAmbiguous,

    #[error("a `Sequence` post-processor with no members is not supported")]
    PostProcessorSequenceEmpty,

    #[error("a `{kind}`'s `{key}` is not a [token, id] pair")]
    PostProcessorBadSpecial { kind: String, key: String },

    #[error("a `Metaspace` has no `replacement`")]
    MetaspaceNoReplacement,

    #[error("a `Metaspace` `replacement` must be exactly one character, got {got:?}")]
    MetaspaceBadReplacement { got: String },

    #[error("a `Sequence[WhitespaceSplit, Metaspace]` with `split: false` is not supported")]
    MetaspaceDropWhitespaceNoSplit,

    #[error(
        "a `Sequence[WhitespaceSplit, Metaspace]` with `prepend_scheme: {scheme}` is not supported"
    )]
    MetaspaceDropWhitespaceScheme { scheme: String },

    #[error(
        "tokenizers v1 cannot load this tokenizer: its pre-tokenizer sequence has a `ByteLevel` with `add_prefix_space: true` combined with other pre-tokenizers"
    )]
    ByteLevelAddPrefixSpace,

    #[error(
        "tokenizers v1 cannot load this tokenizer: its pre-tokenizer sequence has a `{member}` after a `ByteLevel`"
    )]
    ByteLevelNotLast { member: String },

    #[error("a `ByteLevel` pre-tokenizer needs a BPE model, found {model}")]
    ByteLevelOnNonBpeModel { model: String },

    #[error("a template piece is neither a `Sequence` nor a `SpecialToken`")]
    BadTemplatePiece,

    #[error("the template names the special token {name:?}, which its `special_tokens` does not")]
    UnknownTemplateSpecial { name: String },

    #[error("`added_tokens` must be an array, found {found}")]
    AddedTokensNotArray { found: &'static str },

    #[error("an added token must be an object, found {found}")]
    AddedTokenNotObject { found: &'static str },
}

fn in_backticks(keys: &[String]) -> String {
    let keys: Vec<String> = keys.iter().map(|key| format!("`{key}`")).collect();
    keys.join(", ")
}

/// Canonicalise a `tokenizer.json` held as a string. Pretty-printed, because a human usually reads
/// the result next.
///
/// A model's `vocab` and `merges` are most of a large file, and the pass reads neither beyond
/// rewriting `"a b"` merges into `["a", "b"]` pairs. So they are written out as they are parsed,
/// without becoming a `Value`, and streamed vocab objects keep their input key order. The
/// result is the same config [`canonicalize_value`] makes, and a file it refuses is refused with
/// the same error.
pub fn canonicalize_str(json: &str) -> Result<String, ConvertError> {
    if let Some(canonical) = try_stream(json) {
        return Ok(canonical);
    }
    let mut value: Value = serde_json::from_str(json)?;
    canonicalize_value(&mut value)?;
    Ok(serde_json::to_string_pretty(&value)?)
}

/// [`canonicalize_str`] with the model's `vocab` and `merges` written out while they are parsed,
/// or `None` for what that cannot take; [`canonicalize_str`] then parses the whole `Value`, which
/// also reports every error.
///
/// In the tree [`canonicalize_value`] sees, each stands as an empty object or array of the same
/// shape, and every step answers the same for those as for the real ones: [`fill_model_type`]
/// only asks whether they exist and whether the vocab is an array, and [`canonicalize_merges`]
/// is done while the merges are written out. The one step that reads the vocab's tokens,
/// [`vocab_joins_across_numeric_bytes`], gets the real vocab (see [`needs_vocab`]).
fn try_stream(json: &str) -> Option<String> {
    let mut parts = Parts::default();
    let mut de = serde_json::Deserializer::from_str(json);
    let mut value = Read::Root(&mut parts).deserialize(&mut de).ok()?;
    de.end().ok()?;

    // With model first, only the vocab needs to be read again. Its streamed
    // object values are u32, so their decimal representations round-trip.
    if parts.vocab.starts_with('{') && needs_vocab(value.get("pre_tokenizer")) {
        let vocab = value.get_mut("model")?.get_mut("vocab")?;
        *vocab = serde_json::from_str(&parts.vocab).ok()?;
        parts.vocab = String::new();
    }
    canonicalize_value(&mut value).ok()?;
    let mut out = String::with_capacity(parts.vocab.len() + parts.merges.len() + 4096);
    write_object(&mut out, value.as_object()?, &parts, false)?;
    Some(out)
}

/// Whether [`vocab_joins_across_numeric_bytes`] can run: only for a `Digits` after the first
/// `ByteLevel` of a `Sequence`, which [`lower_byte_level_pre_tokenizer`] moves before the byte map.
/// The `Metaspace` lowering that runs first keeps their order.
fn needs_vocab(pretok: Option<&Value>) -> bool {
    let Some(p) = pretok.filter(|p| component_type(p) == Some("Sequence")) else {
        return false;
    };
    let Some(items) = p.get("pretokenizers").and_then(Value::as_array) else {
        return false;
    };
    items
        .iter()
        .skip_while(|m| component_type(m) != Some("ByteLevel"))
        .any(|m| component_type(m) == Some("Digits"))
}

/// `serde_json::to_string_pretty` of the root, or of the model when `in_model`, with the model's
/// `vocab` and `merges` taken from `parts` where they were written out. Every other value is
/// printed by serde_json and indented to its depth, which is safe because no printed JSON string
/// holds a newline.
fn write_object(
    out: &mut String,
    fields: &Map<String, Value>,
    parts: &Parts,
    in_model: bool,
) -> Option<()> {
    let indent = if in_model { "    " } else { "  " };
    out.push('{');
    for (i, (key, value)) in fields.iter().enumerate() {
        out.push_str(if i == 0 { "\n" } else { ",\n" });
        out.push_str(indent);
        push_json_str(out, key);
        out.push_str(": ");
        let fragment = match (in_model, key.as_str()) {
            (false, "model") => {
                write_object(out, value.as_object()?, parts, true)?;
                continue;
            }
            (true, "vocab") => parts.vocab.as_str(),
            (true, "merges") => parts.merges.as_str(),
            _ => "",
        };
        if fragment.is_empty() {
            let pretty = serde_json::to_string_pretty(value).ok()?;
            for line in pretty.split_inclusive('\n') {
                out.push_str(line);
                if line.ends_with('\n') {
                    out.push_str(indent);
                }
            }
        } else {
            // Fall back if a future conversion changes a placeholder.
            match value {
                Value::Object(m) if m.is_empty() && fragment.starts_with('{') => {}
                Value::Array(a) if a.is_empty() && fragment.starts_with('[') => {}
                _ => return None,
            }
            out.push_str(fragment);
        }
    }
    out.push_str(if in_model { "\n  }" } else { "\n}" });
    Some(())
}

/// `s` as a JSON string. serde_json escapes only `"`, `\` and control characters, which almost
/// no token holds, so the rest are written between quotes without a trip through serde_json.
fn push_json_str(out: &mut String, s: &str) {
    if s.bytes().any(|b| b < 0x20 || b == b'"' || b == b'\\') {
        out.push_str(&Value::from(s).to_string());
    } else {
        out.push('"');
        out.push_str(s);
        out.push('"');
    }
}

/// The model's `vocab` and `merges` as written out, empty where they were parsed into the tree.
#[derive(Default)]
struct Parts {
    vocab: String,
    merges: String,
}

/// Where the parse is. The root and the model are read into `Value`s, except the model's `vocab`
/// and `merges`, which are written into [`Parts`] in `to_string_pretty`'s layout. A shape this
/// does not take is an error, and [`canonicalize_str`] falls back to the whole `Value`.
enum Read<'a> {
    Root(&'a mut Parts),
    Model {
        parts: &'a mut Parts,
        keep_vocab: bool,
    },
    Vocab(&'a mut String),
    Merges(&'a mut String),
    Pair(&'a mut String),
}

impl<'de> DeserializeSeed<'de> for Read<'_> {
    type Value = Value;

    fn deserialize<D: Deserializer<'de>>(self, de: D) -> Result<Value, D::Error> {
        de.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for Read<'_> {
    type Value = Value;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a supported tokenizer field")
    }

    fn visit_map<A: MapAccess<'de>>(mut self, mut map: A) -> Result<Value, A::Error> {
        if let Read::Vocab(out) = self {
            // A full parse keeps a repeated token's last id; the reader would see each one.
            let mut seen = HashSet::new();
            out.push('{');
            while let Some((Str(token), id)) = map.next_entry::<Str, u32>()? {
                if !seen.is_empty() {
                    out.push(',');
                }
                out.push_str("\n      ");
                push_json_str(out, &token);
                write!(out, ": {id}").map_err(de::Error::custom)?;
                if !seen.insert(token) {
                    return Err(de::Error::custom("duplicate token"));
                }
            }
            out.push_str(if seen.is_empty() { "}" } else { "\n    }" });
            return Ok(Value::Object(Map::new()));
        }
        if !matches!(self, Read::Root(_) | Read::Model { .. }) {
            return Err(de::Error::custom("unexpected object"));
        }
        let mut fields = Map::new();
        while let Some(key) = map.next_key::<String>()? {
            // Do not keep a stale side buffer when the last key wins.
            if fields.contains_key(&key) {
                return Err(de::Error::custom("duplicate field"));
            }
            let value = match (&mut self, key.as_str()) {
                (Read::Root(parts), "model") => map.next_value_seed(Read::Model {
                    parts,
                    keep_vocab: needs_vocab(fields.get("pre_tokenizer")),
                })?,
                (Read::Model { parts, keep_vocab }, "vocab") if !*keep_vocab => {
                    map.next_value_seed(Read::Vocab(&mut parts.vocab))?
                }
                (Read::Model { parts, .. }, "merges") => {
                    map.next_value_seed(Read::Merges(&mut parts.merges))?
                }
                _ => map.next_value()?,
            };
            fields.insert(key, value);
        }
        Ok(Value::Object(fields))
    }

    fn visit_unit<E: de::Error>(self) -> Result<Value, E> {
        match self {
            Read::Merges(_) => Ok(Value::Null),
            _ => Err(E::custom("unexpected null")),
        }
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Value, A::Error> {
        match self {
            Read::Vocab(out) => {
                out.push('[');
                while let Some((Str(token), score)) = seq.next_element::<(Str, Number)>()? {
                    start_pair(out, &token);
                    write!(out, "{score}\n      ]").map_err(de::Error::custom)?;
                }
                finish_array(out);
            }
            Read::Merges(out) => {
                out.push('[');
                while seq.next_element_seed(Read::Pair(out))?.is_some() {}
                finish_array(out);
            }
            Read::Pair(out) => {
                let (Some(Str(a)), Some(Str(b))) = (seq.next_element()?, seq.next_element()?)
                else {
                    return Err(de::Error::custom("expected two strings"));
                };
                if seq.next_element::<IgnoredAny>()?.is_some() {
                    return Err(de::Error::custom("extra item in pair"));
                }
                write_merge(out, &a, &b);
                return Ok(Value::Null);
            }
            _ => return Err(de::Error::custom("unexpected array")),
        }
        Ok(Value::Array(Vec::new()))
    }

    fn visit_str<E: de::Error>(self, line: &str) -> Result<Value, E> {
        let Read::Pair(out) = self else {
            return Err(E::custom("unexpected string"));
        };
        if let Some((a, b)) = merge_line(line).map_err(E::custom)? {
            write_merge(out, a, b);
        }
        Ok(Value::Null)
    }
}

/// Opens a `[first, …]` pair in an array that is the value of a model field.
fn start_pair(out: &mut String, first: &str) {
    if out.len() > 1 {
        out.push(',');
    }
    out.push_str("\n      [\n        ");
    push_json_str(out, first);
    out.push_str(",\n        ");
}

/// Writes the merge `[a, b]`.
fn write_merge(out: &mut String, a: &str, b: &str) {
    start_pair(out, a);
    push_json_str(out, b);
    out.push_str("\n      ]");
}

/// Closes an array opened with `[`.
fn finish_array(out: &mut String) {
    out.push_str(if out.len() == 1 { "]" } else { "\n    ]" });
}

/// A JSON string, borrowed from the input where it holds no escape.
struct Str<'de>(Cow<'de, str>);

impl<'de> Deserialize<'de> for Str<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Text;
        impl<'de> Visitor<'de> for Text {
            type Value = Str<'de>;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a string")
            }
            fn visit_borrowed_str<E: de::Error>(self, s: &'de str) -> Result<Str<'de>, E> {
                Ok(Str(Cow::Borrowed(s)))
            }
            fn visit_str<E: de::Error>(self, s: &str) -> Result<Str<'de>, E> {
                Ok(Str(Cow::Owned(s.to_owned())))
            }
        }
        deserializer.deserialize_str(Text)
    }
}

/// Canonicalise a `tokenizer.json` read from a file.
pub fn canonicalize_file(path: impl AsRef<Path>) -> Result<String, ConvertError> {
    let path = path.as_ref();
    let text = std::fs::read_to_string(path).map_err(|source| ConvertError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    canonicalize_str(&text)
}

/// Idempotent: every step recognises the canonical shape and returns, or rewrites the legacy one
/// into it. Safe to run unconditionally in front of a reader.
pub fn canonicalize_value(value: &mut Value) -> Result<(), ConvertError> {
    let found = kind_of(value);
    let root = value
        .as_object_mut()
        .ok_or(ConvertError::NotAnObject { found })?;

    if check_top_level(root)? == "1.0" {
        for key in COMPONENT_KEYS {
            if let Some(node) = root.get_mut(key) {
                convert_regex(node);
            }
        }
    }
    root.insert("version".to_string(), Value::String(VERSION.to_string()));

    {
        let model = root.get_mut("model").ok_or(ConvertError::MissingModel)?;
        let found = kind_of(model);
        let model = model
            .as_object_mut()
            .ok_or(ConvertError::ModelNotObject { found })?;
        fill_model_type(model);
        canonicalize_merges(model)?;
    }

    // Both read the `pre_tokenizer` slot and write elsewhere -- `piece_normalizer`, the model --
    // so they run before the per-component fill below sees either.
    lower_metaspace_pre_tokenizer(root)?;
    lower_byte_level_pre_tokenizer(root)?;
    lower_template_processing(root)?;

    fill_model_defaults(root)?;

    // `Metaspace` survives as a *decoder*, so all four components are still walked.
    for key in COMPONENT_KEYS {
        if let Some(node) = root.get_mut(key) {
            canonicalize_component(node)?;
        }
    }

    if let Some(added_tokens) = root.get_mut("added_tokens") {
        canonicalize_added_tokens(added_tokens)?;
    }

    Ok(())
}

/// The canonical format this pass emits.
const VERSION: &str = "2.0";

const COMPONENT_KEYS: [&str; 4] = ["normalizer", "pre_tokenizer", "post_processor", "decoder"];

/// The top-level keys besides [`COMPONENT_KEYS`].
const OTHER_TOP_LEVEL_KEYS: [&str; 5] =
    ["version", "truncation", "padding", "added_tokens", "model"];

/// The top-level keys only a `"2.0"` file has. This pass writes them and never reads them.
const KEYS_ADDED_IN_2_0: [&str; 2] = ["role_to_token", "piece_normalizer"];

/// The file's version. Refuses an unknown `version`, an unknown key, and a component that is
/// neither an object nor null. A file without `"version"` is a `"1.0"` one.
fn check_top_level(root: &Map<String, Value>) -> Result<&'static str, ConvertError> {
    let version = match root.get("version") {
        None => "1.0",
        Some(Value::String(v)) if v == "1.0" => "1.0",
        Some(Value::String(v)) if v == VERSION => VERSION,
        Some(v) => {
            return Err(ConvertError::UnknownVersion {
                version: v.to_string(),
            });
        }
    };
    let keys: Vec<String> = root
        .keys()
        .filter(|key| {
            !COMPONENT_KEYS.contains(&key.as_str())
                && !OTHER_TOP_LEVEL_KEYS.contains(&key.as_str())
                && !(KEYS_ADDED_IN_2_0.contains(&key.as_str()) && version == "2.0")
        })
        .cloned()
        .collect();
    if !keys.is_empty() {
        return Err(ConvertError::UnknownKeys { keys });
    }
    for key in COMPONENT_KEYS {
        match root.get(key) {
            None | Some(Value::Null | Value::Object(_)) => {}
            Some(other) => {
                return Err(ConvertError::ComponentNotObject {
                    key,
                    found: kind_of(other),
                });
            }
        }
    }
    Ok(version)
}

/// Rewrites every `{"Regex": "..."}` under `node` as
/// `{"Regex": {"pattern": "...", "syntax": "oniguruma"}}`, with the pattern replaced when it has
/// a [`rewrite_regex_pattern`] equivalent.
/// Releases up to 0.23 compiled the regexes of a `"1.0"` file with Oniguruma.
fn convert_regex(node: &mut Value) {
    match node {
        Value::Object(obj) => {
            if let Some(Value::String(pattern)) = obj.get("Regex") {
                let pattern = regex::rewrite_regex_pattern(pattern).unwrap_or(pattern);
                let nested = serde_json::json!({"pattern": pattern, "syntax": "oniguruma"});
                obj.insert("Regex".to_string(), nested);
            }
            for value in obj.values_mut() {
                convert_regex(value);
            }
        }
        Value::Array(items) => {
            for item in items {
                convert_regex(item);
            }
        }
        _ => {}
    }
}

/// `{"type": tag, ...fields}`.
fn tagged(tag: &str, fields: &[(&str, Value)]) -> Value {
    let mut obj = Map::new();
    obj.insert("type".to_string(), Value::String(tag.to_string()));
    for (k, v) in fields {
        obj.insert((*k).to_string(), v.clone());
    }
    Value::Object(obj)
}

/// Give the model a `"type"` if it has none, in the order both read paths use.
///
/// `merges` **must** be tested before `continuing_subword_prefix`: a serialized BPE writes
/// `"continuing_subword_prefix": null`, so gpt2 would otherwise read as a WordPiece with no merges.
/// Key presence, not non-null, for the same reason.
fn fill_model_type(model: &mut Map<String, Value>) {
    // An unknown tag is not this pass's business to refuse; a newer reader may know it.
    if model.get("type").and_then(Value::as_str).is_some() {
        return;
    }
    let kind = if model.contains_key("merges") {
        "BPE"
    } else if model.contains_key("continuing_subword_prefix") {
        "WordPiece"
    } else if model.get("vocab").is_some_and(Value::is_array) {
        // Only Unigram's vocab is an array of [token, score] pairs.
        "Unigram"
    } else {
        "WordLevel"
    };
    model.insert("type".to_string(), Value::String(kind.to_string()));
}

/// A `"a b"` merge as its two tokens, or `None` for the `#version` header.
fn merge_line(line: &str) -> Result<Option<(&str, &str)>, ConvertError> {
    // Dropped, not rewritten: the config path filters it before numbering the ranks.
    if line.starts_with("#version") {
        return Ok(None);
    }
    // Exactly two parts, never `split_once`: a merge whose token contains a space has
    // never loaded, and guessing would produce a different tokenizer rather than an error.
    let mut parts = line.split(' ');
    match (parts.next(), parts.next(), parts.next()) {
        (Some(a), Some(b), None) => Ok(Some((a, b))),
        _ => Err(ConvertError::BadMerge {
            merge: line.to_owned(),
        }),
    }
}

/// Rewrite `merges` from the `merges.txt` spelling into pairs.
fn canonicalize_merges(model: &mut Map<String, Value>) -> Result<(), ConvertError> {
    let Some(merges) = model.get_mut("merges") else {
        return Ok(());
    };
    // An explicit null is how some writers spell "not a BPE".
    if merges.is_null() {
        return Ok(());
    }
    let found = kind_of(merges);
    let items = merges
        .as_array_mut()
        .ok_or(ConvertError::MergesNotArray { found })?;

    let mut out = Vec::with_capacity(items.len());
    for entry in items.drain(..) {
        match entry {
            Value::Array(ref pair) if pair.len() == 2 && pair.iter().all(|p| p.is_string()) => {
                out.push(entry);
            }
            Value::Array(_) => return Err(ConvertError::BadMergeShape),
            Value::String(s) => {
                if let Some((a, b)) = merge_line(&s)? {
                    out.push(Value::Array(vec![Value::from(a), Value::from(b)]));
                }
            }
            _ => return Err(ConvertError::BadMergeShape),
        }
    }
    *items = out;
    Ok(())
}

const SEQUENCE_CHILDREN: [&str; 4] = ["normalizers", "pretokenizers", "decoders", "processors"];

/// Only `Sequence` children are descended into: a blind walk would eventually meet a data object
/// with a `"type"` key (a post-processor's `special_tokens`) and rewrite it.
fn canonicalize_component(node: &mut Value) -> Result<(), ConvertError> {
    let is_metaspace = component_type(node) == Some("Metaspace");
    match node {
        Value::Object(obj) => {
            if is_metaspace {
                canonicalize_metaspace(obj)?;
            }
            for key in SEQUENCE_CHILDREN {
                if let Some(children) = obj.get_mut(key) {
                    canonicalize_component(children)?;
                }
            }
            Ok(())
        }
        Value::Array(items) => {
            for item in items {
                canonicalize_component(item)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// `Metaspace`, the one spelling change that is not a rename. Reproduced from the two read paths,
/// quirks included, because token ids depend on them:
///
/// - an absent `prepend_scheme` is `"always"`, not `"never"` (the old `add_prefix_space` defaulted
///   to `true`);
/// - `add_prefix_space: true` is ignored outright, so an explicit `prepend_scheme` always wins;
/// - `add_prefix_space: false` is checked against the *defaulted* scheme, so it is an error unless
///   `prepend_scheme: "never"` is spelled beside it;
/// - `str_rep` is thrown away.
///
/// Returns the `prepend_scheme` it settled on.
fn canonicalize_metaspace(obj: &mut Map<String, Value>) -> Result<String, ConvertError> {
    // Filter null, not plain `get`: an explicit null means "not spelled", as `get_some` does.
    let declared = obj
        .get("prepend_scheme")
        .filter(|v| !v.is_null())
        .map(|v| match v.as_str() {
            Some(s @ ("always" | "first" | "never")) => Ok(s.to_string()),
            _ => Err(ConvertError::UnknownPrependScheme {
                scheme: match v.as_str() {
                    Some(s) => s.to_string(),
                    None => v.to_string(),
                },
            }),
        })
        .transpose()?;
    let scheme = declared.unwrap_or_else(|| "always".to_string());

    let add_prefix_space = obj
        .get("add_prefix_space")
        .filter(|v| !v.is_null())
        .and_then(Value::as_bool);
    if add_prefix_space == Some(false) && scheme != "never" {
        return Err(ConvertError::PrefixSpaceMismatch);
    }

    // Checked here so a two-character `replacement` is refused rather than silently truncated.
    match obj.get("replacement").and_then(Value::as_str) {
        None => return Err(ConvertError::MetaspaceNoReplacement),
        Some(s) => {
            let mut chars = s.chars();
            if !(chars.next().is_some() && chars.next().is_none()) {
                return Err(ConvertError::MetaspaceBadReplacement { got: s.to_string() });
            }
        }
    }

    obj.insert("prepend_scheme".to_string(), Value::String(scheme.clone()));
    obj.remove("add_prefix_space");
    obj.remove("str_rep");
    // Only the pre-tokenizer form had `split`, and that form is lowered away. What is left is a
    // decoder, which the canonical writer spells as `{type, replacement, prepend_scheme}`.
    obj.remove("split");
    Ok(scheme)
}

fn canonicalize_added_tokens(node: &mut Value) -> Result<(), ConvertError> {
    let found = kind_of(node);
    let tokens = node
        .as_array_mut()
        .ok_or(ConvertError::AddedTokensNotArray { found })?;
    for token in tokens {
        let found = kind_of(token);
        let token = token
            .as_object_mut()
            .ok_or(ConvertError::AddedTokenNotObject { found })?;
        token.entry("control").or_insert(Value::Bool(false));
    }
    Ok(())
}

fn component_type(component: &Value) -> Option<&str> {
    component.get("type").and_then(Value::as_str)
}

/// `serde_json` has no public name for a `Value`'s variant.
fn kind_of(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(_) => "a number",
        Value::String(_) => "a string",
        Value::Array(_) => "an array",
        Value::Object(_) => "an object",
    }
}

/// Transform the Metaspace pre-tokenizer to two components of the new pipeline:
/// - A `piece_normalizer` that normalizes text after special tokens are matched and split
/// - a `Split` pre-tokenizer on the metaspace delimiter
///
/// `Sequence[Metaspace]` is equivalent to a single, root-level `Metaspace`.
///
/// `Sequence[WhitespaceSplit, Metaspace]` (eg, t5 or albert) becomes the same `Metaspace`, set to
/// treat any Unicode whitespace as a space and to collapse each run of it into one delimiter.
///
/// Members after the `Metaspace` (it5 puts `Digits` and `Punctuation` there) stay behind the
/// `Split`. They cut the rewritten text, and that is the text the piece normalizer hands them.
///
/// `split: false` leaves this slot empty. The reader reads a null `pre_tokenizer` as one span
/// covering the whole text, which is what not cutting means.
fn lower_metaspace_pre_tokenizer(root: &mut Map<String, Value>) -> Result<(), ConvertError> {
    let Some(pretokenizer) = root.get("pre_tokenizer") else {
        return Ok(());
    };
    let members = if component_type(pretokenizer) == Some("Sequence") {
        let Some(items) = pretokenizer.get("pretokenizers").and_then(Value::as_array) else {
            return Ok(());
        };
        items.as_slice()
    } else {
        std::slice::from_ref(pretokenizer)
    };
    let (metaspace, drop_whitespace, after) = match members {
        [metaspace, after @ ..] if component_type(metaspace) == Some("Metaspace") => {
            (metaspace, false, after)
        }
        [split, metaspace, after @ ..]
            if component_type(split) == Some("WhitespaceSplit")
                && component_type(metaspace) == Some("Metaspace") =>
        {
            (metaspace, true, after)
        }
        _ => return Ok(()),
    };
    let after: Vec<Value> = after.to_vec();

    let mut metaspace = metaspace
        .as_object()
        .expect("a component with a `type` is an object")
        .clone();

    // Read before `canonicalize_metaspace` drops the field.
    let split = metaspace
        .get("split")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    // Reuse the field normalisation written for the decoder case, so the `add_prefix_space` quirk
    // is applied in exactly one place.
    let prepend = canonicalize_metaspace(&mut metaspace)?;

    if drop_whitespace && prepend != "always" {
        return Err(ConvertError::MetaspaceDropWhitespaceScheme { scheme: prepend });
    }
    // Upstream still cuts on whitespace, giving one span per word. We would give one span for
    // the whole text.
    if drop_whitespace && !split {
        return Err(ConvertError::MetaspaceDropWhitespaceNoSplit);
    }

    let delimiter = metaspace
        .get("replacement")
        .and_then(Value::as_str)
        .ok_or(ConvertError::MetaspaceNoReplacement)?
        .to_string();

    let metaspace = tagged(
        "Metaspace",
        &[
            ("replacement", Value::String(delimiter.clone())),
            ("prepend", Value::String(prepend)),
            // The `WhitespaceSplit` in front dropped any whitespace and gave each word a prefix.
            (
                "whitespace_match",
                Value::String(
                    if drop_whitespace {
                        "any_unicode"
                    } else {
                        "only_space"
                    }
                    .into(),
                ),
            ),
        ],
    );
    root.insert("piece_normalizer".to_string(), metaspace);
    let metaspace_split = split.then(|| {
        tagged(
            "Split",
            &[
                ("pattern", serde_json::json!({ "String": delimiter })),
                ("behavior", Value::String("MergedWithNext".to_string())),
                ("invert", Value::Bool(false)),
            ],
        )
    });
    // No `metaspace_split` means an empty pre-tokenizer slot.
    let pre_tokenizer = if after.is_empty() {
        metaspace_split.unwrap_or(Value::Null)
    } else {
        let members: Vec<Value> = metaspace_split.into_iter().chain(after).collect();
        tagged("Sequence", &[("pretokenizers", Value::Array(members))])
    };
    root.insert("pre_tokenizer".to_string(), pre_tokenizer);
    Ok(())
}

/// Unpacks a legacy `ByteLevel` pre-tokenizer into v1's separate pieces.
///
/// In the old format, `ByteLevel` bundled three jobs into one pre-tokenizer:
/// 1. Byte-mapping raw UTF-8 bytes into a fixed alphabet of 256 printable characters, which moves
///    onto the BPE model as `"byte_level": true` and always runs last (after all pre-tokenizers).
/// 2. Splitting with the GPT-2 regex when `use_regex` is true (the default), which becomes a plain
///    `Split` pre-tokenizer.
/// 3. Optionally prepending a leading space (`add_prefix_space`), which becomes a `PrefixSpace`
///    piece normalizer.
///
/// Because byte-mapping now runs last, any pre-tokenizer that came *after* `ByteLevel` has to move
/// *before* it and run on raw text instead of byte-mapped text. We only allow that when
/// [`raw_text_cut`] can guarantee identical output.
fn lower_byte_level_pre_tokenizer(root: &mut Map<String, Value>) -> Result<(), ConvertError> {
    let Some(pretok) = root.get("pre_tokenizer") else {
        return Ok(());
    };
    let in_sequence = component_type(pretok) == Some("Sequence");
    let members: &[Value] = match pretok.get("pretokenizers").and_then(Value::as_array) {
        Some(members) if in_sequence => members,
        _ => slice::from_ref(pretok),
    };
    let Some(at) = members
        .iter()
        .position(|m| component_type(m) == Some("ByteLevel"))
    else {
        return Ok(());
    };
    let model = match root.get("model") {
        Some(model) if component_type(model) == Some("BPE") => model,
        model => {
            let kind = model.and_then(component_type).unwrap_or("an untyped model");
            return Err(ConvertError::ByteLevelOnNonBpeModel {
                model: kind.to_string(),
            });
        }
    };

    let byte_level = &members[at];
    let prefix_space = adds_prefix_space(byte_level);
    // `PrefixSpace` adds one space to the whole input, whereas `ByteLevel` added one to every
    // chunk already split by other pre-tokenizers. If `ByteLevel` isn't alone, those diverge.
    if prefix_space && members.len() > 1 {
        return Err(ConvertError::ByteLevelAddPrefixSpace);
    }
    let mut rewritten: Vec<Value> = members[..at].to_vec();
    rewritten.extend(regex_split_of(byte_level));
    for member in &members[at + 1..] {
        let cut = raw_text_cut(member, model).ok_or_else(|| ConvertError::ByteLevelNotLast {
            member: component_type(member).unwrap_or("untyped").to_string(),
        })?;
        rewritten.push(cut);
    }

    let pre_tokenizer = match rewritten.len() {
        0 => None,
        1 if !in_sequence => rewritten.pop(),
        _ => Some(serde_json::json!({"type": "Sequence", "pretokenizers": rewritten})),
    };
    match pre_tokenizer {
        Some(pre_tokenizer) => root.insert("pre_tokenizer".to_string(), pre_tokenizer),
        None => root.remove("pre_tokenizer"),
    };
    set_model_flag(root, "byte_level", true)?;
    if prefix_space {
        root.insert("piece_normalizer".to_string(), tagged("PrefixSpace", &[]));
    }
    Ok(())
}

fn adds_prefix_space(byte_level: &Value) -> bool {
    byte_level.get("add_prefix_space").and_then(Value::as_bool) == Some(true)
}

/// Returns the GPT-2 regex `Split` that `ByteLevel` ran before byte-mapping, if any.
///
/// `use_regex` defaults to true (used by GPT-2, RoBERTa, etc.). When false, `ByteLevel` did no
/// splitting of its own.
fn regex_split_of(byte_level: &Value) -> Option<Value> {
    match byte_level
        .get("use_regex")
        .and_then(Value::as_bool)
        .unwrap_or(true)
    {
        true => Some(tagged(
            "Split",
            &[(
                "pattern",
                serde_json::json!({
                    "Regex": {"pattern": bitcannon::regexes::GPT2, "syntax": "fancy_regex"}
                }),
            )],
        )),
        false => None,
    }
}

/// Rewrites a pre-tokenizer that ran *after* `ByteLevel` (on byte-mapped text) into one that runs
/// *before* byte-mapping (on raw text) with the same effect, if possible.
///
/// Two cases are safe:
/// - A `Split` matching only ASCII `[0-9]` sequences: the byte map leaves `'0'`–`'9'` untouched
///   and never maps any other byte into them, so it cuts in the exact same places on raw text.
/// - A `Digits` pre-tokenizer: can be rewritten into a `[0-9]` `Split` whenever
///   [`vocab_joins_across_numeric_bytes`] confirms the model's vocab cannot merge across the few
///   extra non-ASCII cuts `Digits` would make on byte-mapped text.
fn raw_text_cut(member: &Value, model: &Value) -> Option<Value> {
    match component_type(member) {
        Some("Split") if is_ascii_digit_pattern(member) => Some(member.clone()),
        Some("Digits") => {
            let individual = member
                .get("individual_digits")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            if vocab_joins_across_numeric_bytes(model, individual) {
                return None;
            }
            let behavior = if individual { "Isolated" } else { "Contiguous" };
            Some(tagged(
                "Split",
                &[
                    (
                        "pattern",
                        serde_json::json!({"Regex": {"pattern": "[0-9]", "syntax": "fancy_regex"}}),
                    ),
                    ("behavior", Value::String(behavior.to_string())),
                ],
            ))
        }
        _ => None,
    }
}

/// Returns whether `member` is a regex `Split` matching only one or more `[0-9]` (e.g. `[0-9]`,
/// `[0-9][0-9]`).
fn is_ascii_digit_pattern(member: &Value) -> bool {
    let pattern = member
        .get("pattern")
        .and_then(|p| p.get("Regex")?.get("pattern"))
        .and_then(Value::as_str)
        .unwrap_or("");
    !pattern.is_empty() && pattern.replace("[0-9]", "").is_empty()
}

/// The only non-ASCII characters in the 256-symbol byte-map alphabet that Unicode considers
/// numeric (and thus that `Digits` matches).
///
/// They come from raw UTF-8 bytes `0xB2`, `0xB3`, `0xB9`, `0xBC`, `0xBD`, `0xBE`, which only ever
/// appear inside multi-byte UTF-8 characters (such as accented letters, emojis, or CJK text).
const NUMERIC_MAPPED_BYTES: [char; 6] = ['²', '³', '¹', '¼', '½', '¾'];

/// Returns whether skipping `Digits`'s cuts around [`NUMERIC_MAPPED_BYTES`] could change BPE's
/// output token IDs.
///
/// Because those 6 bytes only appear inside multi-byte UTF-8 characters, `Digits` running after
/// `ByteLevel` slices right through the middle of those characters—something a raw-text `[0-9]`
/// `Split` cannot do. However, a cut only changes BPE's output if BPE could actually merge across
/// it. If no token in the vocab pairs one of these 6 symbols with a neighbor across a `Digits`
/// boundary (any neighbor when `individual`, or any character outside those 6 otherwise), BPE
/// produces the exact same token IDs without those cuts.
fn vocab_joins_across_numeric_bytes(model: &Value, individual: bool) -> bool {
    // Word-boundary markers (like `##` or `</w>`) are injected at every pre-tokenizer cut, so
    // dropping any cut changes the tokens even if BPE never merges across it.
    let has_affix = ["continuing_subword_prefix", "end_of_word_suffix"]
        .iter()
        .any(|key| model.get(key).is_some_and(|v| !v.is_null()));
    if has_affix {
        return true;
    }
    let Some(vocab) = model.get("vocab").and_then(Value::as_object) else {
        return true;
    };
    for token in vocab.keys() {
        for (left, right) in token.chars().zip(token.chars().skip(1)) {
            let left_numeric = NUMERIC_MAPPED_BYTES.contains(&left);
            let right_numeric = NUMERIC_MAPPED_BYTES.contains(&right);
            let cut = if individual {
                left_numeric || right_numeric
            } else {
                left_numeric != right_numeric
            };
            if cut {
                return true;
            }
        }
    }
    false
}

/// Set a boolean on the `model` object.
fn set_model_flag(
    root: &mut Map<String, Value>,
    key: &str,
    value: bool,
) -> Result<(), ConvertError> {
    let model = root.get_mut("model").ok_or(ConvertError::MissingModel)?;
    let found = kind_of(model);
    model
        .as_object_mut()
        .ok_or(ConvertError::ModelNotObject { found })?
        .insert(key.to_string(), Value::Bool(value));
    Ok(())
}

/// Everything the reader requires of a model that a legacy writer left out.
fn fill_model_defaults(root: &mut Map<String, Value>) -> Result<(), ConvertError> {
    let model = root.get_mut("model").ok_or(ConvertError::MissingModel)?;
    let found = kind_of(model);
    let is_bpe = component_type(model) == Some("BPE");
    let model = model
        .as_object_mut()
        .ok_or(ConvertError::ModelNotObject { found })?;
    if is_bpe {
        // Only set when the `ByteLevel` lowering did not already say otherwise.
        model.entry("byte_level").or_insert(Value::Bool(false));
    }
    Ok(())
}

/// A `TemplateProcessing` used to name its special tokens and carry a table to look them up in.
/// The pipeline keeps only the ids, so the canonical piece states them directly and the table goes:
///
/// ```text
///   {"SpecialToken": {"id": "[CLS]", "type_id": 0}}   ->  {"ids": [2], "type_id": 0}
///   {"Sequence":     {"id": "A",     "type_id": 0}}   ->  {"seq": "A", "type_id": 0}
/// ```
fn lower_template_processing(root: &mut Map<String, Value>) -> Result<(), ConvertError> {
    let Some(pp) = root.get_mut("post_processor") else {
        return Ok(());
    };
    lower_template_node(pp)
}

/// Whether a `Sequence` member adds no tokens, so dropping it changes no ids.
///
/// Anything that is not a `TemplateProcessing` is one: a `ByteLevel` post-processor only re-tags
/// offsets, which the pipeline does not keep. A `TemplateProcessing` is one when its pieces are
/// the default arrangement, `$A` and `$A $B` with type ids 0 then 1.
fn adds_no_tokens(member: &Value) -> bool {
    if component_type(member) != Some("TemplateProcessing") {
        return true;
    }
    let default_seq = |piece: &Value, id: &str, type_id: u64| {
        piece.get("seq").and_then(Value::as_str) == Some(id)
            && piece.get("type_id").map_or(0, |t| t.as_u64().unwrap_or(1)) == type_id
    };
    let is = |key, expected: &[(&str, u64)]| {
        member
            .get(key)
            .and_then(Value::as_array)
            .is_some_and(|pieces| {
                pieces.len() == expected.len()
                    && pieces
                        .iter()
                        .zip(expected)
                        .all(|(piece, &(id, type_id))| default_seq(piece, id, type_id))
            })
    };
    is("single", &[("A", 0)]) && is("pair", &[("A", 0), ("B", 1)])
}

/// Replace a `Sequence` post-processor with the one member that actually adds tokens.
///
fn collapse_sequence(node: &mut Value) -> Result<(), ConvertError> {
    let members = node
        .get_mut("processors")
        .and_then(Value::as_array_mut)
        .ok_or(ConvertError::PostProcessorSequenceEmpty)?;
    let mut adding = members
        .iter()
        .enumerate()
        .filter(|(_, m)| !adds_no_tokens(m));
    let chosen = match (adding.next(), adding.next()) {
        (Some(_), Some(_)) => return Err(ConvertError::PostProcessorSequenceAmbiguous),
        (Some((i, _)), None) => i,
        (None, _) if members.is_empty() => return Err(ConvertError::PostProcessorSequenceEmpty),
        (None, _) => 0,
    };
    *node = members.swap_remove(chosen);
    Ok(())
}

/// `BertProcessing` and `RobertaProcessing` name the template they imply, only this pass has to know what the old names meant.
///
/// ```text
///   Bert     `[CLS] $A [SEP]`  and  `[CLS] $A [SEP] $B:1 [SEP]:1`
///   Roberta  `<s> $A </s>`     and  `<s> $A </s></s> $B </s>`, all at type id 0
/// ```
fn lower_bert_like(pp: &Map<String, Value>, kind: &str) -> Result<Value, ConvertError> {
    // `["<token>", id]`, which is how both spell `cls` and `sep`. Only the id is kept; the string
    // is in the vocabulary, so naming it here would only repeat it.
    let id_of = |key: &str| -> Result<u64, ConvertError> {
        pp.get(key)
            .and_then(Value::as_array)
            .filter(|pair| pair.len() == 2)
            .and_then(|pair| pair[1].as_u64())
            .ok_or_else(|| ConvertError::PostProcessorBadSpecial {
                kind: kind.to_string(),
                key: key.to_string(),
            })
    };
    let (cls, sep) = (id_of("cls")?, id_of("sep")?);

    let piece = |key: &str, value: Value, type_id: u64| {
        let mut piece = Map::new();
        piece.insert(key.to_string(), value);
        if type_id != 0 {
            piece.insert("type_id".to_string(), Value::from(type_id));
        }
        Value::Object(piece)
    };
    let ids = |run: &[u64], type_id: u64| piece("ids", Value::from(run.to_vec()), type_id);
    let seq = |name: &str, type_id: u64| piece("seq", Value::from(name), type_id);

    let single = vec![ids(&[cls], 0), seq("A", 0), ids(&[sep], 0)];
    let pair = if kind == "BertProcessing" {
        vec![
            ids(&[cls], 0),
            seq("A", 0),
            ids(&[sep], 0),
            seq("B", 1),
            ids(&[sep], 1),
        ]
    } else {
        vec![
            ids(&[cls], 0),
            seq("A", 0),
            ids(&[sep, sep], 0),
            seq("B", 0),
            ids(&[sep], 0),
        ]
    };

    let mut out = Map::new();
    out.insert("type".to_string(), Value::from("TemplateProcessing"));
    out.insert("single".to_string(), Value::Array(single));
    out.insert("pair".to_string(), Value::Array(pair));
    Ok(Value::Object(out))
}

/// A `TemplateProcessing` can sit inside a `Sequence` post-processor -- llama-3 puts one behind a
/// `ByteLevel` -- so the whole subtree is walked rather than just the slot.
fn lower_template_node(node: &mut Value) -> Result<(), ConvertError> {
    if let Value::Array(items) = node {
        for item in items {
            lower_template_node(item)?;
        }
        return Ok(());
    }
    // Owned, so `node` stays free to be written through below.
    let kind = component_type(node).unwrap_or_default().to_string();
    let Some(pp) = node.as_object_mut() else {
        return Ok(());
    };
    if kind == "Sequence"
        && let Some(children) = pp.get_mut("processors")
    {
        lower_template_node(children)?;
        return collapse_sequence(node);
    }
    match kind.as_str() {
        "BertProcessing" | "RobertaProcessing" => {
            let lowered = lower_bert_like(pp, &kind)?;
            *node = lowered;
            return Ok(());
        }
        // TODO: depending on how we implement the byte level post processor we might have to re implement that
        "ByteLevel" => {
            *node = Value::Null;
            return Ok(());
        }
        "TemplateProcessing" => {}
        _ => return Ok(()),
    }
    let specials = pp.get("special_tokens").cloned().unwrap_or(Value::Null);
    // Already canonical: the table is what a legacy file has, and the pieces are flat without it.
    if specials.is_null() {
        return Ok(());
    }

    for key in ["single", "pair"] {
        let Some(pieces) = pp.get(key).and_then(Value::as_array).cloned() else {
            continue;
        };
        let mut out = Vec::with_capacity(pieces.len());
        for piece in &pieces {
            // Already flat, so leave it: this pass has to be safe to run twice.
            if piece.get("seq").is_some() || piece.get("ids").is_some() {
                out.push(piece.clone());
                continue;
            }
            let mut flat = Map::new();
            if let Some(seq) = piece.get("Sequence") {
                flat.insert(
                    "seq".to_string(),
                    seq.get("id")
                        .cloned()
                        .ok_or(ConvertError::BadTemplatePiece)?,
                );
                if let Some(t) = seq.get("type_id") {
                    flat.insert("type_id".to_string(), t.clone());
                }
            } else if let Some(tok) = piece.get("SpecialToken") {
                let name = tok
                    .get("id")
                    .and_then(Value::as_str)
                    .ok_or(ConvertError::BadTemplatePiece)?;
                let ids = specials
                    .get(name)
                    .and_then(|e| e.get("ids"))
                    .cloned()
                    .ok_or_else(|| ConvertError::UnknownTemplateSpecial {
                        name: name.to_string(),
                    })?;
                flat.insert("ids".to_string(), ids);
                if let Some(t) = tok.get("type_id") {
                    flat.insert("type_id".to_string(), t.clone());
                }
            } else {
                return Err(ConvertError::BadTemplatePiece);
            }
            out.push(Value::Object(flat));
        }
        pp.insert(key.to_string(), Value::Array(out));
    }
    pp.remove("special_tokens");
    Ok(())
}
