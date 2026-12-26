//! The canonicalisation rules, and the gate that proves the point: after this pass, the canonical
//! reader can read the file.

use serde_json::{Map, Value};
use tk_convert::{ConvertError, canonicalize_file, canonicalize_str, canonicalize_value};

const DATA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../data");

/// The smallest config that is a valid `tokenizer.json`, around `model` plus any extra slots.
fn config(model: &str, extra: &str) -> Value {
    serde_json::from_str(&format!(r#"{{"version": "1.0", "model": {model}{extra}}}"#))
        .expect("the test literal is not JSON")
}

fn done(model: &str, extra: &str) -> Value {
    let mut v = config(model, extra);
    canonicalize_value(&mut v).expect("canonicalisation failed");
    assert_no_legacy_residue(&v, "the hand-written literal");
    v
}

/// The message a config is refused with.
fn err(model: &str, extra: &str) -> String {
    let mut v = config(model, extra);
    canonicalize_value(&mut v)
        .expect_err("expected a refusal")
        .to_string()
}

/// The config the pass gives through a whole `Value`, which [`canonicalize_str`] must match.
fn through_value(json: &str) -> Value {
    let mut v: Value = serde_json::from_str(json).expect("the test literal is not JSON");
    canonicalize_value(&mut v).expect("canonicalisation failed");
    v
}

/// A regex pattern as the canonical file spells it, in each syntax.
fn fancy(pattern: &str) -> Value {
    serde_json::json!({"Regex": {"pattern": pattern, "syntax": "fancy_regex"}})
}

fn oniguruma(pattern: &str) -> Value {
    serde_json::json!({"Regex": {"pattern": pattern, "syntax": "oniguruma"}})
}

const UNIGRAM: &str = r#"{"type": "Unigram", "vocab": [["a", 0.0]], "unk_id": 0}"#;

const BPE: &str = r#"{"vocab": {"a": 0, "b": 1, "ab": 2}, "merges": [["a", "b"]]}"#;

/// Not one legacy shape survived. Checkable on the JSON alone, so it does not depend on what the
/// reader happens to tolerate -- which is what lets the reader keep no legacy branch at all.
fn assert_no_legacy_residue(v: &Value, what: &str) {
    assert_eq!(
        v.get("version").and_then(Value::as_str),
        Some("2.0"),
        "{what}: version"
    );
    let model = v["model"].as_object().expect("no model object");
    assert!(
        model.contains_key("type"),
        "{what}: the model has no `type`"
    );
    assert!(
        !model.contains_key("files"),
        "{what}: the vocabulary is a path"
    );
    assert!(!model["vocab"].is_string(), "{what}: `vocab` is a path");
    if model.get("type").and_then(Value::as_str) == Some("BPE") {
        assert!(
            model.contains_key("byte_level"),
            "{what}: BPE without `byte_level`"
        );
    }
    for m in model
        .get("merges")
        .and_then(Value::as_array)
        .unwrap_or(&Vec::new())
    {
        assert!(!m.is_string(), "{what}: a merge is still space-joined");
    }
    for key in ["normalizer", "pre_tokenizer", "decoder"] {
        walk(&v[key], &mut |o| {
            let bare = o.get("Regex").is_some_and(Value::is_string);
            assert!(
                !bare,
                "{what}: a regex in the {key} does not state its syntax. This is required in v1 "
            );
        });
    }
    // Both are two components in disguise; the canonical file spells them as what they are.
    walk(&v["pre_tokenizer"], &mut |o| {
        let tag = o.get("type").and_then(Value::as_str);
        assert!(
            tag != Some("Metaspace") && tag != Some("ByteLevel"),
            "{what}: a {tag:?} survives in the pre_tokenizer slot"
        );
    });
    // The writer spells a `Metaspace` decoder without the legacy keys.
    walk(&v["decoder"], &mut |o| {
        if o.get("type").and_then(Value::as_str) == Some("Metaspace") {
            assert!(
                o.contains_key("prepend_scheme"),
                "{what}: Metaspace without a scheme"
            );
            for dead in ["add_prefix_space", "str_rep", "split"] {
                assert!(
                    !o.contains_key(dead),
                    "{what}: a Metaspace still has `{dead}`"
                );
            }
        }
    });
}

fn walk(node: &Value, f: &mut impl FnMut(&Map<String, Value>)) {
    match node {
        Value::Object(o) => {
            f(o);
            o.values().for_each(|v| walk(v, f));
        }
        Value::Array(items) => items.iter().for_each(|v| walk(v, f)),
        _ => {}
    }
}

// ---- the model ------------------------------------------------------------------------------

#[test]
fn infers_a_missing_model_type() {
    // `merges` **must** beat `continuing_subword_prefix`: a serialized BPE writes that key as
    // null, so gpt2 would otherwise read as a WordPiece with no merges.
    for (model, want) in [
        (
            r#"{"vocab": {}, "merges": [], "continuing_subword_prefix": null}"#,
            "BPE",
        ),
        (
            r###"{"vocab": {}, "continuing_subword_prefix": "##"}"###,
            "WordPiece",
        ),
        (r#"{"vocab": [["a", 0.0]], "unk_id": 0}"#, "Unigram"),
        (r#"{"vocab": {}}"#, "WordLevel"),
        (
            r#"{"type": "WordLevel", "vocab": {}, "merges": []}"#,
            "WordLevel",
        ),
    ] {
        assert_eq!(done(model, "")["model"]["type"], want, "{model}");
    }
}

#[test]
fn rewrites_legacy_merges_into_pairs() {
    let pairs = |m: &str| done(m, "")["model"]["merges"].clone();
    // The `merges.txt` header is dropped, not rewritten: it is not a merge.
    assert_eq!(
        pairs(r##"{"vocab": {}, "merges": ["#version: 0.2", "a b"]}"##),
        serde_json::json!([["a", "b"]])
    );
    assert_eq!(
        pairs(r#"{"vocab": {}, "merges": [["a", "b"]]}"#),
        serde_json::json!([["a", "b"]])
    );
    // A token containing a space has never loaded, so guessing where to split would invent a
    // different tokenizer rather than report one.
    let mut bad = config(r#"{"vocab": {}, "merges": ["a b c"]}"#, "");
    assert!(matches!(
        canonicalize_value(&mut bad).unwrap_err(),
        ConvertError::BadMerge { .. }
    ));
}

// ---- Metaspace ------------------------------------------------------------------------------

#[test]
fn metaspace_fields_follow_the_legacy_rules() {
    let ms = |fields: &str| format!(r#", "decoder": {{"type": "Metaspace"{fields}}}"#);
    let scheme = |fields: &str| done(BPE, &ms(fields))["decoder"]["prepend_scheme"].clone();

    // Absent means `always`: the old `add_prefix_space` defaulted to true.
    assert_eq!(scheme(r#", "replacement": "▁""#), "always");
    // `add_prefix_space: true` is ignored outright, so an explicit scheme always wins.
    assert_eq!(
        scheme(r#", "replacement": "▁", "add_prefix_space": true, "prepend_scheme": "never""#),
        "never"
    );
    // `false` is checked against the *defaulted* scheme, so it needs an agreeing `never`.
    assert_eq!(
        scheme(r#", "replacement": "▁", "add_prefix_space": false, "prepend_scheme": "never""#),
        "never"
    );
    assert!(
        err(
            BPE,
            &ms(r#", "replacement": "▁", "add_prefix_space": false"#)
        )
        .contains("does not match")
    );
    assert!(
        err(
            BPE,
            &ms(r#", "replacement": "▁", "prepend_scheme": "sometimes""#)
        )
        .contains("unknown metaspace prepend_scheme")
    );
    // Checked, not truncated.
    assert!(err(BPE, &ms(r#", "replacement": "ab""#)).contains("exactly one character"));
    assert!(err(BPE, &ms("")).contains("no `replacement`"));
}

#[test]
fn a_metaspace_pre_tokenizer_becomes_a_piece_normalizer_and_a_split() {
    // Lone: the delimiter half goes to `piece_normalizer`, the cut stays a `Split`.
    let v = done(
        BPE,
        r#", "pre_tokenizer": {"type": "Metaspace", "replacement": "▁"}"#,
    );
    assert_eq!(
        v["piece_normalizer"],
        serde_json::json!({"type": "Metaspace", "replacement": "▁", "prepend": "always",
                           "whitespace_match": "only_space"})
    );
    assert_eq!(
        v["pre_tokenizer"],
        serde_json::json!({"type": "Split", "pattern": {"String": "▁"},
                           "behavior": "MergedWithNext", "invert": false})
    );

    // All three schemes carry through by name.
    for scheme in ["always", "first", "never"] {
        let v = done(
            BPE,
            &format!(
                r#", "pre_tokenizer": {{"type": "Metaspace", "replacement": "▁",
                     "prepend_scheme": "{scheme}"}}"#
            ),
        );
        assert_eq!(v["piece_normalizer"]["prepend"], scheme);
    }

    // `split: false`: the normalizer stays, the pre-tokenizer slot is empty.
    let v = done(
        BPE,
        r#", "pre_tokenizer": {"type": "Metaspace", "replacement": "▁",
             "prepend_scheme": "first", "split": false}"#,
    );
    assert_eq!(
        v["piece_normalizer"],
        serde_json::json!({"type": "Metaspace", "replacement": "▁", "prepend": "first",
                           "whitespace_match": "only_space"})
    );
    assert_eq!(v["pre_tokenizer"], serde_json::Value::Null);

    // The t5/albert pair: the `WhitespaceSplit` becomes settings of the `Metaspace`.
    let v = done(
        BPE,
        r#", "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
             {"type": "WhitespaceSplit"}, {"type": "Metaspace", "replacement": "▁"}]}"#,
    );
    assert_eq!(
        v["piece_normalizer"],
        serde_json::json!({"type": "Metaspace", "replacement": "▁", "prepend": "always",
                           "whitespace_match": "any_unicode"})
    );
    assert_eq!(v["pre_tokenizer"]["type"], "Split");

    // That pair only works under `always`. Under the others, released gives the words no
    // delimiter, but a collapsed run of whitespace always writes one.
    for scheme in ["first", "never"] {
        let e = err(
            BPE,
            &format!(
                r#", "pre_tokenizer": {{"type": "Sequence", "pretokenizers": [
                     {{"type": "WhitespaceSplit"}},
                     {{"type": "Metaspace", "replacement": "▁", "prepend_scheme": "{scheme}"}}]}}"#
            ),
        );
        assert!(
            e.contains(&format!("with `prepend_scheme: {scheme}` is not supported")),
            "{scheme}: {e}"
        );
    }
    // Nor under `split: false`. Upstream keeps one span per word.
    let e = err(
        BPE,
        r#", "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
             {"type": "WhitespaceSplit"},
             {"type": "Metaspace", "replacement": "▁", "split": false}]}"#,
    );
    assert!(e.contains("with `split: false` is not supported"), "{e}");

    // A declared normalizer keeps its key. Added tokens are matched after it and before the
    // delimiter is written.
    let v = done(
        BPE,
        r#", "normalizer": {"type": "NFKC"}
           , "pre_tokenizer": {"type": "Metaspace", "replacement": "▁"}"#,
    );
    assert_eq!(v["normalizer"], serde_json::json!({"type": "NFKC"}));
    assert_eq!(v["piece_normalizer"]["type"], "Metaspace");
}

#[test]
fn a_metaspace_sequence_keeps_the_members_after_the_metaspace() {
    // it5's shape. Upstream runs the later members on the text the `Metaspace` rewrote, which is
    // the text the piece normalizer now hands them, so they carry over unchanged.
    let v = done(
        UNIGRAM,
        r#", "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
             {"type": "Metaspace", "replacement": "▁"},
             {"type": "Digits", "individual_digits": true},
             {"type": "Punctuation", "behavior": "Isolated"}]}"#,
    );
    assert_eq!(v["piece_normalizer"]["type"], "Metaspace");
    assert_eq!(
        v["pre_tokenizer"],
        serde_json::json!({"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"String": "▁"},
             "behavior": "MergedWithNext", "invert": false},
            {"type": "Digits", "individual_digits": true},
            {"type": "Punctuation", "behavior": "Isolated"}]})
    );

    // `split: false` leaves only the later members.
    let v = done(
        UNIGRAM,
        r#", "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
             {"type": "Metaspace", "replacement": "▁", "split": false},
             {"type": "Punctuation", "behavior": "Isolated"}]}"#,
    );
    assert_eq!(
        v["pre_tokenizer"]["pretokenizers"],
        serde_json::json!([{"type": "Punctuation", "behavior": "Isolated"}])
    );
}

#[test]
fn a_singleton_metaspace_sequence_lowers_like_a_bare_metaspace() {
    let bare = r#"{"type": "Metaspace", "replacement": "▁"}"#;
    let wrapped = format!(r#"{{"type": "Sequence", "pretokenizers": [{bare}]}}"#);
    assert_eq!(
        done(BPE, &format!(r#", "pre_tokenizer": {wrapped}"#)),
        done(BPE, &format!(r#", "pre_tokenizer": {bare}"#)),
    );
}

// ---- ByteLevel ------------------------------------------------------------------------------

#[test]
fn a_byte_level_pre_tokenizer_becomes_a_model_flag_and_a_split() {
    // `use_regex` defaults to true: the split it asked for is the GPT-2 regex.
    let v = done(BPE, r#", "pre_tokenizer": {"type": "ByteLevel"}"#);
    let pretok = &v["pre_tokenizer"];
    assert_eq!(v["model"]["byte_level"], true);
    assert_eq!(
        pretok["pattern"]["Regex"],
        serde_json::json!({"pattern": bitcannon::regexes::GPT2, "syntax": "fancy_regex"})
    );

    // `use_regex: false` asked only for the byte map, so the member simply goes.
    let v = done(
        BPE,
        r#", "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
             {"type": "WhitespaceSplit"}, {"type": "ByteLevel", "use_regex": false}]}"#,
    );
    assert_eq!(v["model"]["byte_level"], true);
    assert_eq!(
        v["pre_tokenizer"]["pretokenizers"],
        serde_json::json!([{"type": "WhitespaceSplit"}])
    );

    // A model that never had one still has to say so.
    assert_eq!(done(BPE, "")["model"]["byte_level"], false);

    let v = done(
        BPE,
        r#", "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": true}"#,
    );
    assert_eq!(
        v["piece_normalizer"],
        serde_json::json!({"type": "PrefixSpace"})
    );
    let v = done(
        BPE,
        r#", "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
             {"type": "ByteLevel", "add_prefix_space": true}]}"#,
    );
    assert_eq!(
        v["piece_normalizer"],
        serde_json::json!({"type": "PrefixSpace"})
    );

    // Guards the canonical reader no longer carries: it reads `byte_level` only off a BPE, so
    // one anywhere else would be silently ignored rather than refused.
    let bl = r#", "pre_tokenizer": {"type": "ByteLevel"}"#;
    assert!(
        err(
            BPE,
            r#", "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
             {"type": "WhitespaceSplit"}, {"type": "ByteLevel", "add_prefix_space": true}]}"#
        )
        .contains("add_prefix_space")
    );
    assert!(
        err(
            BPE,
            r#", "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
             {"type": "ByteLevel"}, {"type": "WhitespaceSplit"}]}"#
        )
        .contains("a `WhitespaceSplit` after a `ByteLevel`")
    );
    assert!(err(UNIGRAM, bl).contains("needs a BPE model"));
}

#[test]
fn a_byte_level_before_digit_cuts_leaves_its_regex_in_place_and_moves_its_byte_map_last() {
    // The original Falcon's shape. Falcon3 has `individual_digits` and no three-digit `Split`.
    let v = done(
        BPE,
        r#", "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
             {"type": "Punctuation", "behavior": "Contiguous"},
             {"type": "ByteLevel", "add_prefix_space": false},
             {"type": "Digits", "individual_digits": false},
             {"type": "Split", "pattern": {"Regex": "[0-9][0-9][0-9]"}, "behavior": "Isolated"}]}"#,
    );
    assert_eq!(v["model"]["byte_level"], true);
    assert_eq!(
        v["pre_tokenizer"]["pretokenizers"],
        serde_json::json!([
            {"type": "Punctuation", "behavior": "Contiguous"},
            {"type": "Split", "pattern": fancy(bitcannon::regexes::GPT2)},
            {"type": "Split", "pattern": fancy("[0-9]"), "behavior": "Contiguous"},
            {"type": "Split", "pattern": oniguruma("[0-9][0-9][0-9]"), "behavior": "Isolated"}])
    );

    // Falcon3's shape.
    let v = done(
        BPE,
        r#", "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
             {"type": "ByteLevel"}, {"type": "Digits", "individual_digits": true}]}"#,
    );
    assert_eq!(
        v["pre_tokenizer"]["pretokenizers"],
        serde_json::json!([
            {"type": "Split", "pattern": fancy(bitcannon::regexes::GPT2)},
            {"type": "Split", "pattern": fancy("[0-9]"), "behavior": "Isolated"}])
    );

    // Falcon-H1's shape.
    let v = done(
        BPE,
        r#", "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
             {"type": "ByteLevel", "use_regex": false},
             {"type": "Split", "pattern": {"Regex": "[0-9]"}, "behavior": "Isolated"}]}"#,
    );
    assert_eq!(
        v["pre_tokenizer"]["pretokenizers"],
        serde_json::json!([{"type": "Split", "pattern": oniguruma("[0-9]"), "behavior": "Isolated"}])
    );
}

#[test]
fn a_byte_level_before_cuts_it_would_change_is_refused() {
    let digits = |individual: bool| {
        format!(
            r#", "pre_tokenizer": {{"type": "Sequence", "pretokenizers": [
                 {{"type": "ByteLevel", "use_regex": false}},
                 {{"type": "Digits", "individual_digits": {individual}}}]}}"#
        )
    };
    // After the byte map, `Digits` cuts `β` (`Î²`) inside the character, which v1 cannot do.
    // Without the cut, BPE would build this token.
    let joins_a_letter = r#"{"vocab": {"Î": 0, "²": 1, "Î²": 2}, "merges": [["Î", "²"]]}"#;
    assert!(err(joins_a_letter, &digits(false)).contains("a `Digits` after a `ByteLevel`"));
    // Individual digits also cut between two of these bytes.
    let joins_two_digits = r#"{"vocab": {"²": 0, "³": 1, "²³": 2}, "merges": [["²", "³"]]}"#;
    assert!(err(joins_two_digits, &digits(true)).contains("a `Digits` after a `ByteLevel`"));
    done(joins_two_digits, &digits(false));
    // A prefix marks which pieces start a word, so every cut shows in the ids.
    let with_prefix = r#"{"vocab": {"a": 0}, "merges": [], "continuing_subword_prefix": "_"}"#;
    assert!(err(with_prefix, &digits(false)).contains("a `Digits` after a `ByteLevel`"));

    // BabyLM's gpt-bert: the chunks count bytes after the byte map, so they end inside characters.
    let byte_chunks = r#", "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
             {"type": "ByteLevel", "use_regex": false},
             {"type": "Split", "pattern": {"Regex": ".{1,24}"}, "behavior": "Isolated"}]}"#;
    assert!(err(BPE, byte_chunks).contains("a `Split` after a `ByteLevel`"));

    // `add_prefix_space` would add a space to each piece the `[0-9]` split cuts.
    let prefix_space = r#", "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
             {"type": "ByteLevel", "use_regex": false, "add_prefix_space": true},
             {"type": "Split", "pattern": {"Regex": "[0-9]"}, "behavior": "Isolated"}]}"#;
    assert!(err(BPE, prefix_space).contains("add_prefix_space"));
}

// ---- the post-processor ------------------------------------------------------------------------

#[test]
fn a_template_states_its_ids_instead_of_naming_them() {
    let v = done(
        BPE,
        r#", "post_processor": {"type": "TemplateProcessing",
             "single": [{"SpecialToken": {"id": "[CLS]", "type_id": 0}},
                        {"Sequence": {"id": "A", "type_id": 0}}],
             "pair": [],
             "special_tokens": {"[CLS]": {"id": "[CLS]", "ids": [2], "tokens": ["[CLS]"]}}}"#,
    );
    let pp = &v["post_processor"];
    assert_eq!(
        pp["single"],
        serde_json::json!([{"ids": [2], "type_id": 0}, {"seq": "A", "type_id": 0}])
    );
    // The lookup table was the reason for the names, and both go.
    assert!(pp.get("special_tokens").is_none());
}

/// The canonical form has no `Sequence` post-processor -- the writer cannot spell one -- so the
/// upgrade drops the wrapper rather than leaving the reader to collapse it at load time.
#[test]
fn a_sequence_post_processor_collapses_to_the_member_that_adds_tokens() {
    // llama-3's shape: a `ByteLevel` in front of a `TemplateProcessing`.
    let v = done(
        BPE,
        r#", "post_processor": {"type": "Sequence", "processors": [
             {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
             {"type": "TemplateProcessing",
              "single": [{"SpecialToken": {"id": "<s>", "type_id": 0}},
                         {"Sequence": {"id": "A", "type_id": 0}}],
              "pair": [],
              "special_tokens": {"<s>": {"id": "<s>", "ids": [1], "tokens": ["<s>"]}}}]}"#,
    );
    let pp = &v["post_processor"];
    assert_eq!(pp["type"], "TemplateProcessing");
    assert_eq!(
        pp["single"],
        serde_json::json!([{"ids": [1], "type_id": 0}, {"seq": "A", "type_id": 0}])
    );

    // Nothing adds tokens, so the first member stands and still means the default frame -- which a
    // `ByteLevel` lowers to, and `null` is how the writer spells it.
    let v = done(
        BPE,
        r#", "post_processor": {"type": "Sequence", "processors": [
             {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true}]}"#,
    );
    assert_eq!(v["post_processor"], serde_json::Value::Null);

    // Two members that both add tokens: there is no one canonical answer.
    let msg = err(
        BPE,
        r#", "post_processor": {"type": "Sequence", "processors": [
             {"type": "TemplateProcessing", "single": [{"seq": "A"}], "pair": [],
              "special_tokens": {}},
             {"type": "TemplateProcessing",
              "single": [{"SpecialToken": {"id": "<s>", "type_id": 0}},
                         {"Sequence": {"id": "A", "type_id": 0}}],
              "pair": [],
              "special_tokens": {"<s>": {"id": "<s>", "ids": [1], "tokens": ["<s>"]}}}]}"#,
    );
    assert!(
        msg.contains("more than one member that adds tokens"),
        "{msg}"
    );
}

/// `BertProcessing` and `RobertaProcessing` name a frame, so this pass spells it as the template
/// it is. The reader has no arm for either name; this is the only place that knows what they meant.
#[test]
fn bert_and_roberta_processing_lower_to_the_frame_they_name() {
    // `[CLS] $A [SEP]` and `[CLS] $A [SEP] $B:1 [SEP]:1`.
    let v = done(
        BPE,
        r#", "post_processor": {"type": "BertProcessing", "cls": ["a", 0], "sep": ["b", 1]}"#,
    );
    assert_eq!(
        v["post_processor"],
        serde_json::json!({"type": "TemplateProcessing",
            "single": [{"ids": [0]}, {"seq": "A"}, {"ids": [1]}],
            "pair": [{"ids": [0]}, {"seq": "A"}, {"ids": [1]},
                     {"seq": "B", "type_id": 1}, {"ids": [1], "type_id": 1}]})
    );

    // `<s> $A </s>` and `<s> $A </s></s> $B </s>`, all at type id 0.
    let v = done(
        BPE,
        r#", "post_processor": {"type": "RobertaProcessing", "cls": ["a", 0], "sep": ["b", 1],
             "trim_offsets": true, "add_prefix_space": true}"#,
    );
    assert_eq!(
        v["post_processor"],
        serde_json::json!({"type": "TemplateProcessing",
            "single": [{"ids": [0]}, {"seq": "A"}, {"ids": [1]}],
            "pair": [{"ids": [0]}, {"seq": "A"}, {"ids": [1, 1]}, {"seq": "B"}, {"ids": [1]}]})
    );

    // A bare `ByteLevel` only ever re-tagged offsets, which the pipeline does not keep.
    let v = done(
        BPE,
        r#", "post_processor": {"type": "ByteLevel", "add_prefix_space": true,
             "trim_offsets": true, "use_regex": true}"#,
    );
    assert_eq!(v["post_processor"], serde_json::Value::Null);

    // Only the id half of `["<token>", id]` is kept, so a pair that is not one cannot be read.
    let msg = err(
        BPE,
        r#", "post_processor": {"type": "BertProcessing", "sep": ["b"], "cls": ["a", 0]}"#,
    );
    assert!(msg.contains("[token, id] pair"), "{msg}");
}

#[test]
fn data_objects_are_not_mistaken_for_components() {
    // No `replacement`, so if the component walk reached this it would be
    // `MetaspaceNoReplacement`. It does not: the table is data, and the template lowering
    // consumes it rather than descending into it.
    let v = done(
        BPE,
        r#", "post_processor": {"type": "TemplateProcessing", "single": [], "pair": [],
             "special_tokens": {"x": {"type": "Metaspace"}}}"#,
    );
    assert!(v["post_processor"].get("special_tokens").is_none());
}

// ---- the pass itself -------------------------------------------------------------------------

#[test]
fn refuses_something_that_is_not_a_tokenizer_config() {
    use ConvertError::*;
    assert!(matches!(canonicalize_str("[]"), Err(NotAnObject { .. })));
    assert!(matches!(canonicalize_str("{}"), Err(MissingModel)));
    assert!(matches!(
        canonicalize_str(r#"{"model": 3}"#),
        Err(ModelNotObject { .. })
    ));
    assert!(matches!(canonicalize_str("not json"), Err(Json(_))));
}

/// Safe to run unconditionally in front of a reader, which means running it twice must change
/// nothing the first pass did not.
#[test]
fn is_idempotent() {
    let legacy = r##"{"version": "1.0",
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "WhitespaceSplit"},
            {"type": "Metaspace", "replacement": "▁", "str_rep": "▁", "add_prefix_space": true}]},
        "decoder": {"type": "Metaspace", "replacement": "▁", "add_prefix_space": true},
        "model": {"continuing_subword_prefix": null, "vocab": {"a": 0, "b": 1, "ab": 2},
                  "merges": ["#version: 0.2", "a b"]}}"##;
    let once = canonicalize_str(legacy).unwrap();
    assert_eq!(
        once,
        canonicalize_str(&once).unwrap(),
        "the pass is not idempotent"
    );
    assert_no_legacy_residue(&serde_json::from_str(&once).unwrap(), "the legacy literal");
}

/// What the pass gives through a whole `Value`, printed.
fn printed_through_value(json: &str) -> String {
    serde_json::to_string_pretty(&through_value(json)).unwrap()
}

/// The error the pass gives through a whole `Value`.
fn refused_through_value(json: &str) -> String {
    match serde_json::from_str::<Value>(json) {
        Err(e) => ConvertError::from(e).to_string(),
        Ok(mut v) => canonicalize_value(&mut v).unwrap_err().to_string(),
    }
}

/// The vocab and merges are written out while parsed, in `to_string_pretty`'s layout: with the
/// vocab already in the order a printed `Value` puts it, the text is the same to the byte, escapes
/// and `"a b"` merges included.
#[test]
fn a_written_out_vocab_and_merges_print_as_the_value_prints() {
    for merges in [
        r##"["#version: 0.2", "a b", "\" \\"]"##,
        r#"[["a", "b"], ["\"", "\\"]]"#,
        "[]",
    ] {
        let json = format!(
            r#"{{"version": "1.0",
                "pre_tokenizer": {{"type": "ByteLevel", "use_regex": true}},
                "model": {{"type": "BPE", "dropout": null, "merges": {merges}, "vocab": {{
                    "\u0001x": 5, "\"": 3, "\\": 4, "a": 0, "ab": 2, "b": 1, "é": 6}}}}}}"#
        );
        assert_eq!(
            canonicalize_str(&json).unwrap(),
            printed_through_value(&json),
            "{merges}"
        );
    }
    for json in [
        r#"{"model": {"type": "WordLevel", "vocab": {}, "unk_token": "a"}}"#,
        r#"{"model": {"type": "Unigram", "vocab": [["<unk>", 0], ["\"a", -1.5], ["é", -2.25e-7]],
            "unk_id": 0}}"#,
        r#"{"model": {"vocab": [["a", 0.0]]}}"#,
        r#"{"model": {"type": "Unigram", "vocab": [], "unk_id": null}}"#,
    ] {
        assert_eq!(
            canonicalize_str(json).unwrap(),
            printed_through_value(json),
            "{json}"
        );
    }
}

/// The vocab keeps the file's order, where a printed `Value` sorts it; the config is the same.
#[test]
fn a_written_out_vocab_keeps_the_files_order() {
    let json =
        r#"{"model": {"type": "BPE", "vocab": {"b": 1, "a": 0, "ab": 2}, "merges": ["a b"]}}"#;
    let canonical = canonicalize_str(json).unwrap();
    assert!(
        canonical
            .contains("\"vocab\": {\n      \"b\": 1,\n      \"a\": 0,\n      \"ab\": 2\n    }"),
        "{canonical}"
    );
    assert_eq!(
        serde_json::from_str::<Value>(&canonical).unwrap(),
        through_value(json)
    );
}

#[test]
fn digits_before_byte_level_does_not_need_the_vocab() {
    let digits_first = r#"{"type":"Sequence","pretokenizers":[
        {"type":"Digits","individual_digits":true},
        {"type":"ByteLevel","add_prefix_space":false}]}"#;
    let model = r#"{"type":"BPE","vocab":{"b":1,"a":0,"ab":2},"merges":["a b"]}"#;
    for json in [
        format!(r#"{{"model":{model},"pre_tokenizer":{digits_first}}}"#),
        format!(r#"{{"pre_tokenizer":{digits_first},"model":{model}}}"#),
    ] {
        let result = canonicalize_str(&json).unwrap();
        assert!(result.contains("\"vocab\": {\n      \"b\": 1,"), "{result}");
        assert_eq!(
            serde_json::from_str::<Value>(&result).unwrap(),
            through_value(&json)
        );
    }
}

#[test]
fn repeated_fields_and_trailing_data_use_the_original_parser() {
    for json in [
        r#"{"model":{"vocab":{"x":1}},"model":{"vocab":{"a":0}}}"#,
        r#"{"model":{"vocab":{"x":1},"vocab":[["a",0.0]]}}"#,
        r#"{"model":{"merges":["a b"],"merges":null}}"#,
        r#"{"model":{"vocab":{"a":1,"\u0061":2}}}"#,
        r#"{"model":{"vocab":{"z":-1,"a":4294967296}}}"#,
    ] {
        assert_eq!(canonicalize_str(json).unwrap(), printed_through_value(json));
    }
    let json = r#"{"model":{"vocab":{"a":0}}} true"#;
    assert_eq!(
        canonicalize_str(json).unwrap_err().to_string(),
        refused_through_value(json)
    );
}

/// What is not written out goes through the `Value`, and comes out as it did before.
#[test]
fn what_is_not_written_out_is_printed_from_the_value() {
    let digits = r#"{"type": "Sequence", "pretokenizers": [
        {"type": "ByteLevel", "add_prefix_space": false, "use_regex": true},
        {"type": "Digits", "individual_digits": true}]}"#;
    let bpe = r#"{"type": "BPE", "vocab": {"a": 0, "b": 1, "ab": 2}, "merges": [["a", "b"]]}"#;
    for (what, json) in [
        (
            "ByteLevel and Digits before the model",
            format!(r#"{{"pre_tokenizer": {digits}, "model": {bpe}}}"#),
        ),
        (
            "ByteLevel and Digits after the model",
            format!(r#"{{"model": {bpe}, "pre_tokenizer": {digits}}}"#),
        ),
        (
            "a token named twice",
            r#"{"model": {"type": "WordLevel", "vocab": {"a": -1, "a": 0}, "unk_token": "a"}}"#
                .to_string(),
        ),
        (
            "an id that is not a number",
            r#"{"model": {"type": "WordLevel", "vocab": {"a": "0"}, "unk_token": "a"}}"#
                .to_string(),
        ),
        (
            "null merges",
            r#"{"model": {"type": "WordLevel", "vocab": {"a": 0}, "merges": null,
                "unk_token": "a"}}"#
                .to_string(),
        ),
        (
            "a Unigram entry that is not a token and a score",
            r#"{"model": {"type": "Unigram", "vocab": [["a", 0.0, 1]], "unk_id": 0}}"#.to_string(),
        ),
    ] {
        assert_eq!(
            canonicalize_str(&json).unwrap(),
            printed_through_value(&json),
            "{what}"
        );
    }
}

/// A vocab or merges the pass refuses is refused with the same error. The last two need the
/// vocab's tokens: `Î²` is `β` after the byte map, which `Digits` would cut in two.
#[test]
fn a_vocab_or_merges_the_pass_refuses_is_refused_the_same_way() {
    let digits = r#"{"type": "Sequence", "pretokenizers": [
        {"type": "ByteLevel", "add_prefix_space": false, "use_regex": true},
        {"type": "Digits", "individual_digits": true}]}"#;
    let joins = r#"{"type": "BPE", "vocab": {"Î": 0, "²": 1, "Î²": 2},
        "merges": [["Î", "²"]]}"#;
    for json in [
        r#"{"model": {"vocab": {"\ud800": 0}, "merges": []}}"#.to_string(),
        r#"{"model": {"vocab": {"a": 1e400}, "merges": []}}"#.to_string(),
        r#"{"model": {"vocab": {"a": 0}, "merges": [["a", "b", "c"]]}}"#.to_string(),
        r#"{"model": {"vocab": {"a": 0}, "merges": [["a"]]}}"#.to_string(),
        r#"{"model": {"vocab": {"a": 0}, "merges": [["a", 1]]}}"#.to_string(),
        r#"{"model": {"vocab": {"a": 0}, "merges": ["a b c"]}}"#.to_string(),
        r#"{"model": {"vocab": {"a": 0}, "merges": [1]}}"#.to_string(),
        r#"{"model": {"vocab": {"a": 0}, "merges": {}}}"#.to_string(),
        r#"{"model": {"vocab": {"a": 0}, "merges": ["\ud800 a"]}}"#.to_string(),
        r#"{"model": {"vocab": {"a": 0}, "merges": []}, "unknown": 1}"#.to_string(),
        r#"{"model": [], "version": "1.0"}"#.to_string(),
        r#"[]"#.to_string(),
        format!(r#"{{"pre_tokenizer": {digits}, "model": {joins}}}"#),
        format!(r#"{{"model": {joins}, "pre_tokenizer": {digits}}}"#),
    ] {
        assert_eq!(
            canonicalize_str(&json).unwrap_err().to_string(),
            refused_through_value(&json),
            "{json}"
        );
    }
}

// ---- end to end ------------------------------------------------------------------------------

/// The test that proves the point of the module: after this pass the *canonical* reader can read
/// the file. `tk_serialize` is a dev-dependency with every component feature on, so this cannot
/// silently drop to "read nothing and pass".
///
/// The contract is absolute -- every fixture converts and reads.
/// Comparing the reader's verdict before and after would say nothing now: the reader refuses every
/// raw `1.0` file, so "before" is the same version error every time.
#[test]
fn every_fixture_canonicalises_into_something_the_canonical_reader_accepts() {
    let Ok(entries) = std::fs::read_dir(std::path::Path::new(DATA)) else {
        eprintln!("skipping: no fixtures at {DATA} (populated by `make data models`)");
        return;
    };
    let mut files: Vec<_> = entries
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "json"))
        .collect();
    files.sort();

    let (mut read, mut skipped) = (0usize, 0usize);
    for path in &files {
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        let text = std::fs::read_to_string(path).unwrap();
        // `gpt2-vocab.json` is a bare {token: id} map and `unigram.json` a bare model: neither is
        // a tokenizer.json.
        if !serde_json::from_str::<Value>(&text)
            .is_ok_and(|v| v.get("model").is_some_and(Value::is_object))
        {
            skipped += 1;
            continue;
        }
        let canonical = canonicalize_file(path)
            .unwrap_or_else(|e| panic!("{name}: this pass refuses to convert it: {e}"));
        assert_no_legacy_residue(&serde_json::from_str(&canonical).unwrap(), &name);
        if let Err(e) = tk_serialize::from_json(&canonical) {
            panic!("{name}: canonicalised, but the canonical reader still refuses it: {e}");
        }
        read += 1;
    }
    eprintln!("{read} converted and read; {skipped} not configs");
    assert!(read > 0, "no fixture was actually read");
}

/// On every fixture, writing the model's `vocab` and `merges` out while parsing gives the config,
/// or the error, the whole-`Value` pass gives.
#[test]
fn every_fixture_gives_the_same_config_with_its_vocab_and_merges_written_out() {
    let Ok(entries) = std::fs::read_dir(std::path::Path::new(DATA)) else {
        eprintln!("skipping: no fixtures at {DATA} (populated by `make data models`)");
        return;
    };
    let mut files: Vec<_> = entries
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "json"))
        .collect();
    files.sort();

    let mut compared = 0usize;
    for path in &files {
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        let text = std::fs::read_to_string(path).unwrap();
        let Ok(mut value) = serde_json::from_str::<Value>(&text) else {
            continue;
        };
        if !value.get("model").is_some_and(Value::is_object) {
            continue;
        }
        match (canonicalize_value(&mut value), canonicalize_str(&text)) {
            (Ok(()), Ok(canonical)) => {
                // Both paths must undergo the same float formatting and parsing.
                let printed = serde_json::to_string_pretty(&value).unwrap();
                assert_eq!(
                    serde_json::from_str::<Value>(&canonical).unwrap(),
                    serde_json::from_str::<Value>(&printed).unwrap(),
                    "{name}"
                )
            }
            (Err(expected), Err(got)) => {
                assert_eq!(got.to_string(), expected.to_string(), "{name}")
            }
            (expected, got) => panic!(
                "{name}: the Value pass gave {expected:?}, canonicalize_str {:?}",
                got.map(|_| ())
            ),
        }
        compared += 1;
    }
    eprintln!("{compared} fixtures compared");
    assert!(compared > 0, "no fixture was actually compared");
}

#[test]
fn refuse_unknown_keys() {
    for (text, error) in [
        (r#"{"model": {}, "extra": 1}"#, "`extra`"),
        (r#"{"version": "2.0", "model": {}, "extra": 1}"#, "`extra`"),
        // role_to_token only exists from 2.0 on.
        (
            r#"{"version": "1.0", "role_to_token": {}, "model": {}}"#,
            "`role_to_token`",
        ),
        (r#"{"version": "3.0", "model": {}}"#, "version \"3.0\""),
        (r#"{"normalizer": [], "model": {}}"#, "`normalizer` must be"),
    ] {
        let message = canonicalize_str(text).unwrap_err().to_string();
        assert!(message.contains(error), "{text}: {message}");
    }
}

#[test]
fn keeps_role_to_token() {
    let text = r#"{"version": "2.0", "role_to_token": {"bos_token": "<s>"},
        "model": {"type": "WordLevel", "vocab": {"<s>": 0}, "unk_token": "<s>"}}"#;
    let mut v: Value = serde_json::from_str(text).unwrap();
    canonicalize_value(&mut v).unwrap();
    assert_eq!(v["role_to_token"], serde_json::json!({"bos_token": "<s>"}));
}

#[test]
fn fills_a_missing_control_and_keeps_a_declared_one() {
    let v = done(
        UNIGRAM,
        r#", "added_tokens": [{"id": 0, "content": "<a>"},
                              {"id": 1, "content": "<b>", "control": true}]"#,
    );
    assert_eq!(v["added_tokens"][0]["control"], false);
    assert_eq!(v["added_tokens"][1]["control"], true);
}

#[test]
fn refuses_added_tokens_that_are_not_an_array_of_objects() {
    // The reader takes anything but an array as "no added tokens", and would drop them silently.
    let mut not_an_array = config(UNIGRAM, r#", "added_tokens": {}"#);
    assert!(matches!(
        canonicalize_value(&mut not_an_array).unwrap_err(),
        ConvertError::AddedTokensNotArray { .. }
    ));
    // An added token needs its `content` and `id` keys, which only an object has.
    let mut not_an_object = config(UNIGRAM, r#", "added_tokens": ["<a>"]"#);
    assert!(matches!(
        canonicalize_value(&mut not_an_object).unwrap_err(),
        ConvertError::AddedTokenNotObject { .. }
    ));
}

#[test]
fn the_regexes_of_a_1_0_file_become_oniguruma() {
    let split = |pattern: &str| {
        format!(
            r#"{{"type": "Split", "pattern": {pattern}, "behavior": "Isolated", "invert": false}}"#
        )
    };
    let regex = r#"{"Regex": "\\d{3}+"}"#;
    let components = format!(
        r#", "pre_tokenizer": {{"type": "Sequence", "pretokenizers": [{}, {}]}},
           "decoder": {{"type": "Replace", "pattern": {regex}, "content": ""}}"#,
        split(regex),
        split(r#"{"String": "-"}"#),
    );
    let v = done(UNIGRAM, &components);
    let splits = &v["pre_tokenizer"]["pretokenizers"];
    assert_eq!(splits[0]["pattern"], oniguruma(r"\d{3}+"));
    assert_eq!(splits[1]["pattern"], serde_json::json!({"String": "-"}));
    assert_eq!(v["decoder"]["pattern"], oniguruma(r"\d{3}+"));

    // A `"2.0"` file states its syntaxes itself, so its regexes are left as written.
    let stated = r#"{"Regex": {"pattern": "a", "syntax": "fancy_regex"}}"#;
    let text = format!(
        r#"{{"version": "2.0", "model": {UNIGRAM}, "pre_tokenizer": {}}}"#,
        split(stated)
    );
    let mut v: Value = serde_json::from_str(&text).unwrap();
    canonicalize_value(&mut v).unwrap();
    assert_eq!(v["pre_tokenizer"]["pattern"], fancy("a"));
}
