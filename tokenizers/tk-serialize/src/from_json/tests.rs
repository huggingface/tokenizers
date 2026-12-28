//! The reader's own tests: one case per component it reads, plus the refusals that hand a file to
//! tk-convert instead.

use super::decoders::read_one_decoder;
use super::*;
use tk_encode::pipeline::{DecodeOptions, EncodeOptions};
use tk_encode::{PaddingDirection, PaddingStrategy};

/// A minimal BPE that needs no data files: two merges over a four-token vocab.
const TINY_BPE: &str = r#"{"type": "BPE", "byte_level": false, "vocab": {"a": 0, "b": 1, "ab": 2, "abab": 3},
    "merges": [["a", "b"], ["ab", "ab"]]}"#;

/// A whole `tokenizer.json`. Every component is `null` and the model is [`TINY_BPE`] unless
/// `overrides` names it, so a test states the document it reads rather than patching one by text.
fn config<'a>(overrides: &'a [(&'a str, &'a str)]) -> String {
    let field = |name: &str, default: &'a str| -> &'a str {
        overrides
            .iter()
            .find(|(n, _)| *n == name)
            .map_or(default, |(_, json)| *json)
    };
    format!(
        r#"{{"version": "2.0", "added_tokens": {}, "normalizer": {}, "piece_normalizer": {}, "pre_tokenizer": {},
            "post_processor": {}, "decoder": {}, "model": {}, "padding": {}}}"#,
        field("added_tokens", "[]"),
        field("normalizer", "null"),
        field("piece_normalizer", "null"),
        field("pre_tokenizer", "null"),
        field("post_processor", "null"),
        field("decoder", "null"),
        field("model", TINY_BPE),
        field("padding", "null"),
    )
}

/// The message from a config the reader must refuse. Not `unwrap_err`: `Tokenizer` has no
/// `Debug`, which is what that would need on the `Ok` side.
fn read_err(text: &str) -> String {
    match from_json(text) {
        Ok(_) => panic!("expected the reader to refuse this config"),
        Err(e) => e.to_string(),
    }
}

fn ids(text: &str, input: &str) -> Vec<u32> {
    from_json(text)
        .expect("the config reads")
        .encode(input, &EncodeOptions::default())
        .wait()
        .unwrap()
        .iter()
        .flat_map(|e| e.ids())
        .copied()
        .collect()
}

#[cfg(feature = "bpe")]
#[test]
fn kimi_han_categories_preserve_encoded_ids() {
    let pre = serde_json::json!({
        "type": "Split",
        "pattern": {"Regex": {"pattern": bitcannon::regexes::KIMI_K2, "syntax": "fancy_regex"}},
        "behavior": "Isolated",
        "invert": false
    })
    .to_string();
    let model = serde_json::json!({
        "type": "BPE", "byte_level": false,
        "vocab": {
            "1": 0, "〇": 1, "1〇": 2, "⺀": 3, " ": 4, " ⺀": 5,
            "!": 6, " !": 7, " !⺀": 8, "a": 9, "\u{16FE2}": 10,
            "\u{16FF0}": 11, "a\u{16FF0}": 12, "\u{16FE2}a": 13
        },
        "merges": [["1", "〇"], [" ", "⺀"], [" ", "!"], [" !", "⺀"],
            ["a", "\u{16FF0}"], ["\u{16FE2}", "a"]]
    })
    .to_string();
    let json = config(&[("model", &model), ("pre_tokenizer", &pre)]);
    for (text, expected) in [
        ("1〇", vec![2]),
        (" ⺀", vec![5]),
        (" !⺀", vec![8]),
        ("\u{16FE2}a", vec![10, 9]),
        ("a\u{16FF0}", vec![9, 11]),
    ] {
        assert_eq!(ids(&json, text), expected, "{text:?}");
    }
}

#[cfg(all(feature = "wordlevel", feature = "fancy-regex"))]
#[test]
fn generic_regex_split_encodes_from_json() {
    let json = config(&[
        (
            "model",
            r#"{"type": "WordLevel", "unk_token": "<unk>", "vocab": {"a": 0, "b": 1, "<unk>": 2}}"#,
        ),
        (
            "pre_tokenizer",
            r#"{"type": "Split", "pattern": {"Regex": {"pattern": " +", "syntax": "fancy_regex"}}, "behavior": "Removed", "invert": false}"#,
        ),
    ]);
    assert_eq!(ids(&json, "a    b"), [0, 1]);
}

/// The reader does not guess a syntax. A `"1.0"` file gets one from tk-convert.
#[test]
fn refuses_a_regex_that_does_not_state_its_syntax() {
    for pattern in [
        r#"{"Regex": " +"}"#,
        r#"{"Regex": {"pattern": " +"}}"#,
        r#"{"Regex": {"pattern": " +", "syntax": "Oniguruma"}}"#,
    ] {
        let split = format!(r#"{{"type": "Split", "pattern": {pattern}, "behavior": "Removed"}}"#);
        let error = read_err(&config(&[("pre_tokenizer", &split)]));
        assert!(error.contains("syntax"), "{pattern}: {error}");
    }
}

/// `(slot, json, text, ids)`: what a component does to an encode, which is the only thing a caller
/// can observe. `ab` scoring better than `a`+`a` is what makes the Unigram row a lattice test.
#[rustfmt::skip]
const ENCODES: &[(&str, &str, &str, &[u32])] = &[
    ("model", TINY_BPE, "abab", &[3]),
    // [CLS] $A [SEP] around the single sequence. The `BertProcessing` and `RobertaProcessing`
    // spellings of this frame are tk-convert's to rewrite, so the reader sees only this one.
    ("post_processor", r#"{"type": "TemplateProcessing", "single": [{"ids": [0]}, {"seq": "A"}, {"ids": [1]}],
        "pair": [{"seq": "A"}, {"seq": "B", "type_id": 1}]}"#, "abab", &[0, 3, 1]),
];

#[cfg(feature = "unigram")]
#[rustfmt::skip]
const UNIGRAM: &[(&str, &str, &str, &[u32])] = &[
    ("model", r#"{"type": "Unigram", "unk_id": 0, "byte_fallback": false,
        "vocab": [["<unk>", 0.0], ["a", -1.0], ["ab", -0.5]]}"#, "ab", &[2]),
];
#[cfg(not(feature = "unigram"))]
const UNIGRAM: &[(&str, &str, &str, &[u32])] = &[];

#[cfg(feature = "wordpiece")]
#[rustfmt::skip]
const WORDPIECE: &[(&str, &str, &str, &[u32])] = &[
    ("model", r#"{"type": "WordPiece", "unk_token": "[UNK]", "continuing_subword_prefix": "@@",
        "max_input_chars_per_word": 100, "vocab": {"[UNK]": 0, "ab": 1, "@@c": 2}}"#, "abc", &[1, 2]),
    ("model", r#"{"type": "WordPiece", "unk_token": "[UNK]", "continuing_subword_prefix": "@@",
        "max_input_chars_per_word": 2, "vocab": {"[UNK]": 0, "ab": 1, "@@c": 2}}"#, "abc", &[0]),
    ("model", r#"{"type": "WordPiece", "unk_token": "[UNK]", "continuing_subword_prefix": "@@",
        "max_input_chars_per_word": null, "vocab": {"[UNK]": 0, "ab": 1, "@@c": 2}}"#, "abc", &[1, 2]),
];
#[cfg(not(feature = "wordpiece"))]
const WORDPIECE: &[(&str, &str, &str, &[u32])] = &[];

#[cfg(feature = "wordlevel")]
#[rustfmt::skip]
const WORDLEVEL: &[(&str, &str, &str, &[u32])] = &[
    ("model", r#"{"type": "WordLevel", "unk_token": "<unk>", "vocab": {"<unk>": 0, "hello": 1}}"#, "hello", &[1]),
];
#[cfg(not(feature = "wordlevel"))]
const WORDLEVEL: &[(&str, &str, &str, &[u32])] = &[];

#[test]
fn every_component_encodes_what_it_should() {
    for (slot, json, text, expected) in ENCODES
        .iter()
        .chain(UNIGRAM)
        .chain(WORDPIECE)
        .chain(WORDLEVEL)
    {
        assert_eq!(
            ids(&config(&[(slot, json)]), text),
            *expected,
            "{slot}: {json}"
        );
    }
}

/// `(slot, json, in the message)`: a legacy or malformed shape, and what the refusal has to name so
/// the caller knows what to convert. Inferring a model kind from its keys, rewriting `"a b"` merges,
/// and folding a `Metaspace` or `ByteLevel` pre-tokenizer are all tk-convert's job now.
#[rustfmt::skip]
const REFUSED: &[(&str, &str, &str)] = &[
    ("model", r#"{"vocab": {"a": 0, "b": 1}, "merges": [["a", "b"]]}"#, "`model` with no `type`"),
    ("model", r#"{"type": "BPE", "byte_level": false, "vocab": {"a": 0, "b": 1, "ab": 2},
        "merges": ["a b"]}"#, "[left, right] pair"),
    ("normalizer", r#"{"type": "Strip", "strip_left": true}"#, "strip_right"),
    ("normalizer", r#"{"type": "Invented"}"#, "`Invented` normalizer"),
    ("piece_normalizer", r#"{"type": "Metaspace", "replacement": "▁", "prepend": "sometimes"}"#,
        "unknown metaspace prepend \"sometimes\""),
    ("pre_tokenizer", r#"{"type": "ByteLevel", "use_regex": true}"#, "`ByteLevel` pre-tokenizer"),
    ("pre_tokenizer", r#"{"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always"}"#,
        "`Metaspace` pre-tokenizer"),
    ("post_processor", r#"{"type": "BertProcessing", "sep": ["b", 1], "cls": ["a", 0]}"#, "`BertProcessing` post-processor"),
    ("post_processor", r#"{"type": "Sequence", "processors": []}"#, "`Sequence` post-processor"),
    ("padding", r#"{"direction": "Right", "pad_id": 0, "pad_type_id": 0, "pad_token": "[PAD]"}"#, "no `strategy`"),
    ("padding", r#"{"strategy": "Invented", "direction": "Right", "pad_id": 0, "pad_type_id": 0,
        "pad_token": "[PAD]"}"#, "unknown padding strategy"),
    ("padding", r#"{"strategy": "BatchLongest", "direction": "Up", "pad_id": 0, "pad_type_id": 0,
        "pad_token": "[PAD]"}"#, "unknown padding direction"),
];

#[cfg(feature = "unigram")]
#[rustfmt::skip]
const REFUSED_UNIGRAM: &[(&str, &str, &str)] = &[
    ("model", r#"{"type": "Unigram", "vocab": [["a"]]}"#, "[token, score] pair"),
];
#[cfg(not(feature = "unigram"))]
const REFUSED_UNIGRAM: &[(&str, &str, &str)] = &[];

/// `AddedToken` and `WordPiece` have no defaults on either path, so a missing field is an error.
#[cfg(feature = "wordpiece")]
#[rustfmt::skip]
const REFUSED_WORDPIECE: &[(&str, &str, &str)] = &[
    ("model", r#"{"type": "WordPiece", "unk_token": "[UNK]", "continuing_subword_prefix": "@@",
        "vocab": {"[UNK]": 0, "ab": 1}}"#, "max_input_chars_per_word"),
    ("model", r#"{"type": "WordPiece", "unk_token": "[UNK]", "continuing_subword_prefix": "@@",
        "max_input_chars_per_word": "100", "vocab": {"[UNK]": 0, "ab": 1}}"#, "max_input_chars_per_word"),
];
#[cfg(not(feature = "wordpiece"))]
const REFUSED_WORDPIECE: &[(&str, &str, &str)] = &[];

/// `strip_accents: null` means "decide from `lowercase`", so the key has to be there.
#[cfg(feature = "normalizers")]
#[rustfmt::skip]
const REFUSED_BERT: &[(&str, &str, &str)] = &[
    ("normalizer", r#"{"type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true,
        "lowercase": true}"#, "strip_accents"),
];
#[cfg(not(feature = "normalizers"))]
const REFUSED_BERT: &[(&str, &str, &str)] = &[];

#[test]
fn a_legacy_or_malformed_shape_is_refused_by_name() {
    for (slot, json, message) in REFUSED
        .iter()
        .chain(REFUSED_UNIGRAM)
        .chain(REFUSED_WORDPIECE)
        .chain(REFUSED_BERT)
    {
        let error = read_err(&config(&[(slot, json)]));
        assert!(error.contains(message), "{slot}: {json}\ngot: {error}");
    }
}

#[test]
fn padding_null_reads_as_no_padding() {
    let tokenizer = from_json(&config(&[])).unwrap();

    assert!(tokenizer.get_padding().is_none());
}

#[test]
fn padding_batch_longest_reads_back() {
    let padding = r#"{"strategy": "BatchLongest", "direction": "Right", "pad_to_multiple_of": null,
        "pad_id": 0, "pad_type_id": 0, "pad_token": "[PAD]"}"#;

    let tokenizer = from_json(&config(&[("padding", padding)])).unwrap();
    let params = tokenizer.get_padding().unwrap();

    assert!(matches!(params.strategy, PaddingStrategy::BatchLongest));
    assert!(matches!(params.direction, PaddingDirection::Right));
    assert_eq!(params.pad_to_multiple_of, None);
    assert_eq!(params.pad_id, 0);
    assert_eq!(params.pad_type_id, 0);
    assert_eq!(params.pad_token, "[PAD]");
}

#[test]
fn padding_fixed_reads_back() {
    let padding = r#"{"strategy": {"Fixed": 128}, "direction": "Left", "pad_to_multiple_of": 8,
        "pad_id": 3, "pad_type_id": 1, "pad_token": "<pad>"}"#;

    let tokenizer = from_json(&config(&[("padding", padding)])).unwrap();
    let params = tokenizer.get_padding().unwrap();

    assert!(matches!(params.strategy, PaddingStrategy::Fixed(128)));
    assert!(matches!(params.direction, PaddingDirection::Left));
    assert_eq!(params.pad_to_multiple_of, Some(8));
    assert_eq!(params.pad_id, 3);
    assert_eq!(params.pad_type_id, 1);
    assert_eq!(params.pad_token, "<pad>");
}

/// `crate::BASE64` is a spelled-out engine rather than `STANDARD`, purely so that decoding stays
/// indifferent to padding the way `spm_precompiled`'s `base64` 0.13 was. That is the only decision
/// left here -- swap the engine for `STANDARD` and this fails.
#[cfg(feature = "normalizers")]
#[test]
fn a_charsmap_decodes_padded_or_not() {
    use base64::Engine as _;

    assert_eq!(crate::BASE64.decode("Zm9v").unwrap(), b"foo");
    assert_eq!(crate::BASE64.decode("Zg==").unwrap(), b"f");
    assert_eq!(crate::BASE64.decode("Zg").unwrap(), b"f", "unpadded");
    assert!(crate::BASE64.decode("Zm9v!").is_err(), "illegal character");
}

#[test]
fn flattens_a_normalizer_sequence_and_drops_an_empty_one() {
    let seq = config(&[(
        "normalizer",
        r#"{"type": "Sequence", "normalizers": [{"type": "Lowercase"},
            {"type": "Strip", "strip_left": true, "strip_right": true}]}"#,
    )]);
    let doc = Json::parse(&seq).unwrap();
    assert_eq!(
        read_normalizers(doc.field("normalizer"), &LoadLimits::default())
            .unwrap()
            .len(),
        2
    );

    let empty = config(&[("normalizer", r#"{"type": "Sequence", "normalizers": []}"#)]);
    let doc = Json::parse(&empty).unwrap();
    assert!(
        read_normalizers(doc.field("normalizer"), &LoadLimits::default())
            .unwrap()
            .is_empty()
    );
}

/// The byte-level map is a model field, and the pre-tokenizer half it used to imply is gone: with
/// no `pre_tokenizer` there is no splitter at all, whatever the model says.
#[test]
fn byte_level_is_a_model_field_not_a_pre_tokenizer() {
    let json = config(&[(
        "model",
        r#"{"type": "BPE", "byte_level": true, "vocab": {"a": 0, "b": 1, "ab": 2, "abab": 3},
            "merges": [["a", "b"], ["ab", "ab"]]}"#,
    )]);
    let doc = Json::parse(&json).unwrap();
    let pretok = read_pre_tokenizer(doc.field("pre_tokenizer")).unwrap();
    assert!(matches!(pretok, PreTokenizer::None));
    assert_eq!(ids(&json, "abab"), vec![3]);
    assert_eq!(ids(&json, "ab-ab"), vec![3]);
}

/// One config per decoder variant, so a field rename fails here rather than silently producing a
/// decoder that decodes nothing.
#[test]
#[rustfmt::skip]
fn builds_every_decoder_variant_and_refuses_the_rest() {
    for json in [
        r#"{"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true}"#,
        r#"{"type": "Replace", "pattern": {"String": "▁"}, "content": " "}"#,
        r#"{"type": "ByteFallback"}"#,
        r#"{"type": "Fuse"}"#,
        r#"{"type": "Strip", "content": " ", "start": 1, "stop": 0}"#,
        r#"{"type": "BPEDecoder", "suffix": "</w>"}"#,
        r#"{"type": "WordPiece", "prefix": "@@", "cleanup": true}"#,
        r#"{"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always"}"#,
        r#"{"type": "CTC", "pad_token": "<pad>", "word_delimiter_token": "|", "cleanup": true}"#,
        r#"{"type": "Sequence", "decoders": [{"type": "Fuse"}, {"type": "ByteFallback"}]}"#,
    ] {
        let doc = Json::parse(json).unwrap();
        read_one_decoder(&doc).unwrap_or_else(|e| panic!("{json}: {e}"));
    }
    let doc = Json::parse(r#"{"type": "Invented"}"#).unwrap();
    let error = read_one_decoder(&doc).unwrap_err().to_string();
    assert!(error.contains("`Invented` decoder"), "{error}");
}

#[test]
fn a_decoder_reads_back_what_the_slim_path_wired_up() {
    let json = config(&[(
        "decoder",
        r#"{"type": "Sequence", "decoders": [
            {"type": "Replace", "pattern": {"String": "▁"}, "content": " "}, {"type": "Fuse"}]}"#,
    )]);
    let tok = from_json(&json).expect("the config reads");
    // `abab` is id 3; without a decoder the ids would join with a space instead.
    assert_eq!(
        tok.decode(&[3, 0], &DecodeOptions::keep_specials())
            .unwrap(),
        "ababa"
    );
}

/// A Unigram score is read as `serde_json`'s `f64`, not the correctly-rounded one: `t5-base` spells
/// `▁` as `-2.0122928619384766`, correctly rounded `c000192d00000000`, and the vendored serde path
/// lands one ULP away on `c000192d00000001` -- as it does for 8334 of t5's 32100 scores. Scores
/// feed a Viterbi lattice, so reproducing serde bit for bit is what keeps the ids that ship today.
/// One ULP is also the *bound*: a real bug in the float path would miss by more, so this fails
/// either way -- if the deviation disappears, or if it grows.
#[test]
#[cfg(feature = "unigram")]
fn a_unigram_score_is_serdes_f64_one_ulp_off_the_correctly_rounded_one() {
    let json = config(&[(
        "model",
        r#"{"type": "Unigram", "unk_id": 0,
            "vocab": [["<unk>", 0.0], ["▁", -2.0122928619384766]]}"#,
    )]);
    let doc = Json::parse(&json).unwrap();
    let unigram = read_unigram(doc.field("model").unwrap(), &LoadLimits::default()).unwrap();
    let (_, score) = &unigram.vocab()[1];
    assert_eq!(score.to_bits(), 0xc000_192d_0000_0001, "serde's f64");
    let correctly_rounded = f64::from(*score as f32);
    assert_eq!(
        (score.to_bits() as i64).abs_diff(correctly_rounded.to_bits() as i64),
        1,
        "the score must sit exactly one ULP from the f32 the file encodes"
    );
}

#[test]
fn invalid_json_error_downcasts_to_json_error() {
    let Err(err) = from_json("{not valid json") else {
        panic!("expected invalid JSON to fail");
    };
    assert!(
        err.is::<crate::json::Error>(),
        "expected crate::json::Error, got: {err}"
    );
}

#[test]
fn padding_rejects_pad_type_id_above_u8_max() {
    let json = r#"{"strategy": "BatchLongest", "direction": "Right",
        "pad_to_multiple_of": null, "pad_id": 0, "pad_type_id": 256, "pad_token": "[PAD]"}"#;
    assert!(padding_from_json(json).is_err());
}

fn limit_err(text: &str, limits: &LoadLimits) -> String {
    match from_json_with_limits(text, limits) {
        Ok(_) => panic!("expected the reader to refuse this config"),
        Err(e) => e.to_string(),
    }
}

#[test]
fn max_vocab_entries_bounds_the_model_vocab() {
    let json = config(&[]);
    let mut limits = LoadLimits::default();
    limits.max_vocab_entries = 4;
    from_json_with_limits(&json, &limits).unwrap();
    limits.max_vocab_entries = 3;
    let error = limit_err(&json, &limits);
    assert!(
        error.contains("max_vocab_entries") && error.contains('3'),
        "{error}"
    );
}

#[test]
fn max_token_id_bounds_vocab_added_tokens_and_templates() {
    let json = config(&[]);
    let mut limits = LoadLimits::default();
    limits.max_token_id = 3;
    from_json_with_limits(&json, &limits).unwrap();
    limits.max_token_id = 2;
    let error = limit_err(&json, &limits);
    assert!(
        error.contains("max_token_id") && error.contains('2'),
        "{error}"
    );
}

#[test]
fn max_merges_bounds_the_merge_list() {
    let json = config(&[]);
    let mut limits = LoadLimits::default();
    limits.max_merges = 2;
    from_json_with_limits(&json, &limits).unwrap();
    limits.max_merges = 1;
    let error = limit_err(&json, &limits);
    assert!(
        error.contains("max_merges") && error.contains('1'),
        "{error}"
    );
}

#[test]
fn max_added_tokens_bounds_the_added_token_list() {
    let added = r#"[{"id": 0, "content": "a", "single_word": false, "lstrip": false,
        "rstrip": false, "normalized": false, "special": false, "control": false}]"#;
    let json = config(&[("added_tokens", added)]);
    let mut limits = LoadLimits::default();
    limits.max_added_tokens = 1;
    from_json_with_limits(&json, &limits).unwrap();
    limits.max_added_tokens = 0;
    let error = limit_err(&json, &limits);
    assert!(
        error.contains("max_added_tokens") && error.contains('0'),
        "{error}"
    );
}

#[test]
fn max_token_bytes_bounds_tokens_and_merge_sides() {
    let json = config(&[]);
    let mut limits = LoadLimits::default();
    limits.max_token_bytes = 4;
    from_json_with_limits(&json, &limits).unwrap();
    limits.max_token_bytes = 3;
    let error = limit_err(&json, &limits);
    assert!(
        error.contains("max_token_bytes") && error.contains('3'),
        "{error}"
    );

    let strict_merges = config(&[(
        "model",
        r#"{"type": "BPE", "byte_level": false, "vocab": {"a": 0, "bb": 1, "abb": 2},
            "merges": [["a", "bb"]]}"#,
    )]);
    limits.max_token_bytes = 2;
    let error = limit_err(&strict_merges, &limits);
    assert!(
        error.contains("max_token_bytes") && error.contains('2'),
        "{error}"
    );
}

#[cfg(feature = "normalizers")]
#[test]
fn max_charsmap_bytes_bounds_the_decoded_charsmap() {
    let json = config(&[(
        "normalizer",
        r#"{"type": "Precompiled", "precompiled_charsmap": "AAAAAA=="}"#,
    )]);
    let mut limits = LoadLimits::default();
    limits.max_charsmap_bytes = 4;
    from_json_with_limits(&json, &limits).unwrap();
    limits.max_charsmap_bytes = 3;
    let error = limit_err(&json, &limits);
    assert!(
        error.contains("max_charsmap_bytes") && error.contains('3'),
        "{error}"
    );
}

#[test]
fn every_real_config_loads_with_default_limits() {
    let dir = std::path::Path::new("../data");
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut files: Vec<_> = entries
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "json"))
        .collect();
    files.sort();
    let mut checked = 0usize;
    for path in files {
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        if name == "tokenizer.json" {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        if !serde_json::from_str::<serde_json::Value>(&text)
            .is_ok_and(|v| v.get("model").is_some_and(serde_json::Value::is_object))
        {
            continue;
        }
        let canonical = tk_convert::canonicalize_str(&text)
            .unwrap_or_else(|e| panic!("{name}: conversion refused: {e}"));
        from_json_with_limits(&canonical, &LoadLimits::default())
            .unwrap_or_else(|e| panic!("{name}: refused under default limits: {e}"));
        checked += 1;
    }
    assert!(checked > 0, "../data exists but held no config to check");
}
