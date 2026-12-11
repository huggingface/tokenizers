//! Tests for [`BPE`], the only BPE in this crate.
//!
//! Everything here goes through [`BPE::from_vocab_and_merges`], which is the serde-free door
//! both readers come in by. The config-shaped `BPE` — its builder, its serde, its `read_file` — and
//! the tests that pin the two engines against each other moved to `tk-convert` with the type.
use super::*;
use crate::pipeline;
use crate::tokenizer::Result;

use crate::{pipeline::Tokenize, utils::byte_level::BYTES_CHAR_LOOKUP};

const HELLO_VOCAB: &[(&str, u32)] = &[
    ("h", 0),
    ("e", 1),
    ("l", 2),
    ("o", 3),
    ("he", 4),
    ("hel", 5),
    ("hell", 6),
    ("hello", 7),
];
const HELLO_MERGES: &[(&str, &str)] = &[("h", "e"), ("he", "l"), ("hel", "l"), ("hell", "o")];

fn v(pairs: &[(&str, u32)]) -> Vocab {
    pairs.iter().map(|&(s, i)| (s.into(), i)).collect()
}

fn m(pairs: &[(&str, &str)]) -> Merges {
    pairs.iter().map(|&(a, b)| (a.into(), b.into())).collect()
}

/// The `hello` model: `h`/`e`/`l`/`o` plus the four merges that fold them into one id.
fn hello(options: BpeConfig) -> Result<BPE> {
    BPE::from_config(BpeConfig {
        vocab: v(HELLO_VOCAB),
        merges: m(HELLO_MERGES),
        ..options
    })
}

fn pipeline_ids(model: &BPE, sequence: &str) -> Vec<u32> {
    let mut out = Vec::new();
    let mut scratch = model.init_scratch();
    pipeline::Tokenize::tokenize(model, sequence, &mut scratch, &mut out).unwrap();
    out.iter().map(|t| t.id()).collect()
}

#[test]
fn encodes_a_vocab_holding_every_utf8_byte() {
    let chars = crate::models::chars_covering_every_utf8_byte();
    let vocab: Vocab = chars
        .iter()
        .zip(0u32..)
        .map(|(c, id)| (c.to_string(), id))
        .collect();
    let pipeline = BPE::from_config(BpeConfig {
        vocab,
        ..BpeConfig::default()
    })
    .unwrap();

    for (c, id) in chars.iter().zip(0u32..) {
        let token = c.to_string();
        assert_eq!(pipeline_ids(&pipeline, &token), [id], "{c:?}");
        assert_eq!(pipeline.token_to_id(&token), Some(id), "{c:?}");
    }
}

#[test]
fn applies_merges() {
    let pipeline = hello(BpeConfig::default()).unwrap();
    for (input, want) in [
        ("hello", vec![7]),
        ("hell", vec![6]),
        ("helo", vec![5, 3]),
        ("oleh", vec![3, 2, 1, 0]),
    ] {
        assert_eq!(pipeline_ids(&pipeline, input), want, "{input:?}");
    }
}

#[test]
fn empty_input_yields_no_tokens() {
    let pipeline = hello(BpeConfig::default()).unwrap();
    assert!(pipeline_ids(&pipeline, "").is_empty());
}

// The scratch pool hands the SAME scratch to successive encodes. A bug leaking
// state between calls (an undrained merge queue, a stale word buffer) would
// corrupt every encode after the first. Drive several inputs — including
// repeats and an empty string — through one reused scratch and check each still
// matches what a fresh scratch produces. This is the invariant the pool relies on.
#[test]
fn reused_scratch_matches_fresh() {
    let model = hello(BpeConfig::default()).unwrap();
    let mut scratch = model.init_scratch();
    for input in ["hello", "hell", "helo", "oleh", "hello", "", "hxe"] {
        let mut out = Vec::new();
        pipeline::Tokenize::tokenize(&model, input, &mut scratch, &mut out).unwrap();
        let got: Vec<u32> = out.iter().map(|t| t.id()).collect();
        assert_eq!(got, pipeline_ids(&model, input), "{input:?}");
    }
}

// A cache may forget a word, but it must never change one. Run every word twice
// through one scratch, the second time answered from the cache, against a model
// built with no cache at all.
#[test]
fn cached_ids_match_uncached() {
    let cached = hello(BpeConfig::default()).unwrap();
    let uncached = hello(BpeConfig {
        cache_capacity: 0,
        ..Default::default()
    })
    .unwrap();

    let mut scratch = cached.init_scratch();
    assert!(scratch.word_cache.is_some(), "nothing is being cached");
    for _ in 0..2 {
        for word in [
            "hello",
            "hell",
            "o",
            "hellohello",
            "hello-a-word-past-fifteen-bytes",
            "hxe",
        ] {
            let mut out = Vec::new();
            pipeline::Tokenize::tokenize(&cached, word, &mut scratch, &mut out).unwrap();
            let got: Vec<u32> = out.iter().map(|t| t.id()).collect();
            assert_eq!(got, pipeline_ids(&uncached, word), "{word:?}");
        }
    }
}

#[test]
fn unknown_char_without_unk_is_dropped() {
    let pipeline = hello(BpeConfig::default()).unwrap();
    // 'x' vanishes, making 'h' and 'e' adjacent, so the (h,e) merge applies.
    assert_eq!(pipeline_ids(&pipeline, "hxe"), vec![4]);
}

#[test]
fn unk_replaces_unknown_chars() {
    let mut vocab = v(HELLO_VOCAB);
    vocab.insert("<unk>".into(), 8);
    let pipeline = BPE::from_config(BpeConfig {
        vocab,
        merges: m(HELLO_MERGES),
        ..BpeConfig {
            unk_token: Some("<unk>".into()),
            ..Default::default()
        }
    })
    .unwrap();
    for (input, want) in [
        ("hxe", vec![0, 8, 1]),
        ("xh", vec![8, 0]),
        ("hxxe", vec![0, 8, 8, 1]),
        ("xx", vec![8, 8]),
    ] {
        assert_eq!(pipeline_ids(&pipeline, input), want, "{input:?}");
    }
}

#[test]
fn fused_unk_collapses_runs() {
    let mut vocab = v(HELLO_VOCAB);
    vocab.insert("<unk>".into(), 8);
    let pipeline = BPE::from_config(BpeConfig {
        vocab,
        merges: m(HELLO_MERGES),
        ..BpeConfig {
            unk_token: Some("<unk>".into()),
            fuse_unk: true,
            ..Default::default()
        }
    })
    .unwrap();
    for (input, want) in [
        ("hxxe", vec![0, 8, 1]),
        ("xxh", vec![8, 0]),
        ("xxxx", vec![8]),
        ("xhx", vec![8, 0, 8]),
    ] {
        assert_eq!(pipeline_ids(&pipeline, input), want, "{input:?}");
    }
}

fn byte_fallback_vocab() -> Vocab {
    let mut vocab = v(&[("h", 300), ("e", 301), ("<unk>", 400)]);
    vocab.extend((0..=255u8).map(|b| (format!("<0x{b:02X}>"), u32::from(b))));
    vocab
}

#[test]
fn byte_fallback_encodes_missing_chars_as_byte_tokens() {
    let pipeline = BPE::from_config(BpeConfig {
        vocab: byte_fallback_vocab(),
        merges: vec![],
        ..BpeConfig {
            byte_fallback: true,
            ..Default::default()
        }
    })
    .unwrap();
    // 'é' is not in the vocab: falls back to its UTF-8 bytes C3 A9
    assert_eq!(pipeline_ids(&pipeline, "hé"), vec![300, 0xC3, 0xA9]);
    assert_eq!(pipeline_ids(&pipeline, "🤗"), vec![0xF0, 0x9F, 0xA4, 0x97]);
    assert_eq!(pipeline_ids(&pipeline, "he"), vec![300, 301]);
}

#[test]
fn byte_fallback_wins_over_unk() {
    let pipeline = BPE::from_config(BpeConfig {
        vocab: byte_fallback_vocab(),
        merges: vec![],
        ..BpeConfig {
            byte_fallback: true,
            unk_token: Some("<unk>".into()),
            ..Default::default()
        }
    })
    .unwrap();
    assert_eq!(pipeline_ids(&pipeline, "é"), vec![0xC3, 0xA9]);
}

#[test]
fn ignore_merges_prefers_whole_word() {
    let pipeline = hello(BpeConfig {
        ignore_merges: true,
        ..Default::default()
    })
    .unwrap();
    // direct vocab hit bypasses the merge loop; a miss falls through to it
    assert_eq!(pipeline_ids(&pipeline, "hello"), vec![7]);
    assert_eq!(pipeline_ids(&pipeline, "helo"), vec![5, 3]);
}

#[test]
fn fuse_unk_applies_to_models_with_affixes() {
    let build = |continuing_subword_prefix: Option<&str>, end_of_word_suffix: Option<&str>| {
        BPE::from_config(BpeConfig {
            vocab: v(&[("a", 0), ("##a", 1), ("a</w>", 2), ("<unk>", 3)]),
            unk_token: Some("<unk>".into()),
            continuing_subword_prefix: continuing_subword_prefix.map(Into::into),
            end_of_word_suffix: end_of_word_suffix.map(Into::into),
            fuse_unk: true,
            ..Default::default()
        })
        .unwrap()
    };

    let suffix = build(None, Some("</w>"));
    assert_eq!(pipeline_ids(&suffix, "xyz"), vec![3]);
    assert_eq!(pipeline_ids(&suffix, "xyaxyz"), vec![3, 0, 3]);

    let prefix = build(Some("##"), None);
    assert_eq!(pipeline_ids(&prefix, "xyz"), vec![3]);
    assert_eq!(pipeline_ids(&prefix, "xyaxyz"), vec![3, 1, 3]);
}

#[test]
fn end_of_word_suffix_applies_to_single_char_words() {
    let pipeline = BPE::from_config(BpeConfig {
        vocab: v(&[
            ("a", 0),
            ("b", 1),
            ("a</w>", 2),
            ("b</w>", 3),
            ("##b</w>", 4),
            ("ab</w>", 5),
        ]),
        merges: m(&[("a", "##b</w>")]),
        continuing_subword_prefix: Some("##".into()),
        end_of_word_suffix: Some("</w>".into()),
        ..Default::default()
    })
    .unwrap();
    // a one-character word is both the first and the last character, so it takes the suffix
    assert_eq!(pipeline_ids(&pipeline, "a"), vec![2]);
    assert_eq!(pipeline_ids(&pipeline, "b"), vec![3]);
    assert_eq!(pipeline_ids(&pipeline, "ab"), vec![5]);
}

#[test]
fn rejects_unsupported_configs() {
    let build = |options: BpeConfig| {
        BPE::from_config(BpeConfig {
            vocab: v(HELLO_VOCAB),
            merges: vec![],
            ..options
        })
    };
    // dropout is a valid config this engine cannot run...
    assert!(
        build(BpeConfig {
            dropout: Some(0.5),
            ..Default::default()
        })
        .is_err()
    );
    // ...while a dropout outside 0..=1 was never a valid config at all. Both are rejected, but
    // the second is the range check that used to live in `BpeBuilder::build`.
    let out_of_range = build(BpeConfig {
        dropout: Some(1.5),
        ..Default::default()
    })
    .err()
    .unwrap();
    assert!(matches!(
        out_of_range.downcast_ref::<Error>(),
        Some(Error::InvalidDropout)
    ));
    // affixes are supported: `convert_affixed` decorates each character before the lookup
    assert!(
        build(BpeConfig {
            continuing_subword_prefix: Some("##".into()),
            ..Default::default()
        })
        .is_ok()
    );
    assert!(
        build(BpeConfig {
            end_of_word_suffix: Some("</w>".into()),
            ..Default::default()
        })
        .is_ok()
    );
    // no-op values must not be rejected: gpt2's tokenizer.json serializes
    // prefix/suffix as "" and the reference treats dropout 0.0 as disabled
    assert!(
        build(BpeConfig {
            continuing_subword_prefix: Some(String::new()),
            end_of_word_suffix: Some(String::new()),
            dropout: Some(0.0),
            ..Default::default()
        })
        .is_ok()
    );
}

#[test]
fn rejects_unk_token_missing_from_vocab() {
    assert!(
        hello(BpeConfig {
            unk_token: Some("<unk>".into()),
            ..Default::default()
        })
        .is_err()
    );
}

fn byte_fallback_config(vocab: Vocab) -> BpeConfig {
    BpeConfig {
        vocab,
        merges: vec![],
        byte_fallback: true,
        ..Default::default()
    }
}

/// The bytes `config` is refused for. Panics if it loads or fails for another reason.
fn missing_byte_codes(config: BpeConfig) -> Vec<u8> {
    let Err(error) = BPE::from_config(config) else {
        panic!("expected ByteFallbackOutOfVocabulary, but the config loaded");
    };
    match error.downcast_ref::<Error>() {
        Some(Error::ByteFallbackOutOfVocabulary(bytes)) => bytes.clone(),
        _ => panic!("expected ByteFallbackOutOfVocabulary, got: {error}"),
    }
}

#[test]
fn byte_fallback_without_any_byte_token_falls_back_to_unk() {
    let vocab = v(&[("h", 300), ("<unk>", 400)]);
    let pipeline = BPE::from_config(BpeConfig {
        unk_token: Some("<unk>".into()),
        ..byte_fallback_config(vocab)
    })
    .unwrap();
    assert_eq!(pipeline_ids(&pipeline, "hé"), vec![300, 400]);
}

#[test]
fn byte_fallback_loads_vocab_missing_an_ascii_code_it_holds_literally() {
    // SigLIP 2's vocab has "\t" but no <0x09>. A tab never falls back, so only the other bytes
    // are checked.
    let mut vocab = byte_fallback_vocab();
    vocab.remove("<0x09>");
    vocab.insert("\t".into(), 500);
    let pipeline = BPE::from_config(byte_fallback_config(vocab)).unwrap();
    assert_eq!(pipeline_ids(&pipeline, "h\té"), vec![300, 500, 0xC3, 0xA9]);
}

#[test]
fn byte_fallback_lists_every_missing_code() {
    let mut vocab = byte_fallback_vocab();
    vocab.remove("<0x09>");
    vocab.remove("<0x0A>");
    assert_eq!(
        missing_byte_codes(byte_fallback_config(vocab)),
        vec![0x09, 0x0A]
    );
}

#[test]
fn byte_fallback_missing_non_ascii_code_errors() {
    // The character U+00A9 is two bytes in UTF-8 (C2 A9), so its token is not the byte 0xA9.
    let mut vocab = byte_fallback_vocab();
    vocab.remove("<0xA9>");
    vocab.insert("\u{a9}".into(), 501);
    assert_eq!(missing_byte_codes(byte_fallback_config(vocab)), vec![0xA9]);
}

#[test]
fn byte_fallback_missing_code_with_affixes_errors() {
    // A tab ending a word is looked up as `\t</w>`, which can miss and fall back.
    let mut vocab = byte_fallback_vocab();
    vocab.remove("<0x09>");
    vocab.insert("\t".into(), 500);
    let config = BpeConfig {
        end_of_word_suffix: Some("</w>".into()),
        ..byte_fallback_config(vocab)
    };
    assert_eq!(missing_byte_codes(config), vec![0x09]);
}

#[test]
fn byte_fallback_missing_code_with_prefix_errors() {
    // A tab inside a word is looked up as `##\t`, which can miss and fall back.
    let mut vocab = byte_fallback_vocab();
    vocab.remove("<0x09>");
    vocab.insert("\t".into(), 500);
    let config = BpeConfig {
        continuing_subword_prefix: Some("##".into()),
        ..byte_fallback_config(vocab)
    };
    assert_eq!(missing_byte_codes(config), vec![0x09]);
}

#[test]
fn rejects_merge_token_out_of_vocabulary() {
    // The merge-map derivation is now part of this constructor, so its errors are its own.
    // "z" is not in the vocab. "e" and "l" are, but the token they merge into is not.
    for (merge, missing) in [(("h", "z"), "z"), (("e", "l"), "el")] {
        let err = BPE::from_config(BpeConfig {
            vocab: v(HELLO_VOCAB),
            merges: m(&[merge]),
            ..BpeConfig::default()
        })
        .err()
        .unwrap();
        match err.downcast_ref::<Error>() {
            Some(Error::MergeTokenOutOfVocabulary(token)) => assert_eq!(token, missing),
            other => panic!("expected MergeTokenOutOfVocabulary, got {other:?}"),
        }
    }
}

#[test]
fn merges_a_right_token_carrying_the_prefix() {
    let model = BPE::from_config(BpeConfig {
        vocab: v(&[("a", 0), ("##b", 1), ("ab", 2)]),
        merges: m(&[("a", "##b")]),
        continuing_subword_prefix: Some("##".into()),
        ..BpeConfig::default()
    })
    .unwrap();
    assert_eq!(pipeline_ids(&model, "ab"), vec![2]);
}

#[test]
fn rejects_merge_token_without_prefix() {
    // Cutting the prefix's length off "xé" would split the "é".
    let err = BPE::from_config(BpeConfig {
        vocab: v(&[("a", 0), ("xé", 1)]),
        merges: m(&[("a", "xé")]),
        continuing_subword_prefix: Some("##".into()),
        ..BpeConfig::default()
    })
    .err()
    .unwrap();
    match err.downcast_ref::<Error>() {
        Some(Error::MergeTokenWithoutPrefix { token, prefix }) => {
            assert_eq!((token.as_str(), prefix.as_str()), ("xé", "##"));
        }
        other => panic!("expected MergeTokenWithoutPrefix, got {other:?}"),
    }
}

fn projected(s: &str) -> String {
    s.bytes().map(|b| BYTES_CHAR_LOOKUP[b as usize]).collect()
}

/// A gpt2-shaped miniature: the 256 projected single-byte tokens
/// (id == byte value) plus `extra` tokens and merges, given in raw
/// space and projected here — like a real byte-level tokenizer.json,
/// whose vocab is stored in the projected alphabet.
fn byte_level_bpe(
    extra: &[(&str, u32)],
    merges: &[(&str, &str)],
    ignore_merges: bool,
) -> Result<BPE> {
    let mut vocab: Vocab = (0..=255u8)
        .map(|b| (BYTES_CHAR_LOOKUP[b as usize].to_string(), u32::from(b)))
        .collect();
    vocab.extend(extra.iter().map(|&(s, i)| (projected(s), i)));
    let merges: Merges = merges
        .iter()
        .map(|&(a, b)| (projected(a), projected(b)))
        .collect();
    BPE::from_config(BpeConfig {
        vocab,
        merges,
        ..BpeConfig {
            ignore_merges,
            byte_level: true,
            ..Default::default()
        }
    })
}

#[test]
fn byte_level_merges_raw_bytes() {
    let pipeline = byte_level_bpe(
        &[("he", 300), (" he", 301)],
        &[("h", "e"), (" ", "he")],
        false,
    )
    .unwrap();
    assert_eq!(pipeline_ids(&pipeline, " he"), vec![301]);
    // single bytes hit the un-projected single-byte tokens (id == byte value)
    assert_eq!(pipeline_ids(&pipeline, "é"), vec![0xC3, 0xA9]);
    assert_eq!(pipeline_ids(&pipeline, "\x00\x7f"), vec![0x00, 0x7f]);
    assert_eq!(
        pipeline_ids(&pipeline, "hé llo"),
        vec![
            u32::from(b'h'),
            0xC3,
            0xA9,
            u32::from(b' '),
            u32::from(b'l'),
            u32::from(b'l'),
            u32::from(b'o')
        ]
    );
}

#[test]
fn byte_level_ignore_merges_whole_word() {
    let pipeline = byte_level_bpe(&[(" hello", 300)], &[], true).unwrap();
    assert_eq!(pipeline_ids(&pipeline, " hello"), vec![300]);
    // not in vocab → falls through to single-byte atoms
    assert_eq!(
        pipeline_ids(&pipeline, "zz"),
        vec![u32::from(b'z'), u32::from(b'z')]
    );
}

#[test]
fn byte_level_end_of_word_suffix_decorates_the_last_byte() {
    // "é" is C3 A9, spelled "Ã©" in the projected alphabet
    let (c3, a9) = (BYTES_CHAR_LOOKUP[0xC3], BYTES_CHAR_LOOKUP[0xA9]);
    let mut vocab: Vocab = (0..=255u8)
        .map(|b| (BYTES_CHAR_LOOKUP[b as usize].to_string(), u32::from(b)))
        .collect();
    vocab.extend([
        ("x</w>".to_string(), 256),
        (format!("{a9}</w>"), 257),
        (format!("{c3}{a9}"), 258),
        (format!("{a9}x</w>"), 259),
    ]);
    let pipeline = BPE::from_config(BpeConfig {
        vocab,
        merges: vec![
            (a9.to_string(), "x</w>".to_string()),
            (c3.to_string(), a9.to_string()),
        ],
        end_of_word_suffix: Some("</w>".into()),
        byte_level: true,
        ..Default::default()
    })
    .unwrap();
    // the suffix goes on the last byte of "é", not on the whole character
    assert_eq!(
        pipeline_ids(&pipeline, "xé"),
        vec![u32::from(b'x'), 0xC3, 257]
    );
    // merging starts from bytes even though "é" is in the vocab, so (©, x</w>) wins over (Ã, ©)
    assert_eq!(pipeline_ids(&pipeline, "éx"), vec![0xC3, 259]);
}

#[test]
fn byte_level_id_to_token_spells_the_projected_alphabet() {
    let pipeline = byte_level_bpe(&[(" he", 300)], &[], true).unwrap();
    assert_eq!(pipeline.id_to_token(300).as_deref(), Some("Ġhe"));
    assert_eq!(pipeline.id_to_token(0xC3).as_deref(), Some("Ã"));
    assert_eq!(pipeline.id_to_token(301), None);
}

// The same bytes spelled outside the projected alphabet are not a token of the vocabulary.
#[test]
fn byte_level_token_to_id_reads_the_projected_alphabet() {
    let pipeline = byte_level_bpe(&[(" he", 300)], &[], true).unwrap();
    assert_eq!(pipeline.token_to_id("Ġhe"), Some(300));
    assert_eq!(pipeline.token_to_id("Ã"), Some(0xC3));
    assert_eq!(pipeline.token_to_id(" he"), None);
}

/// The gpt2-shaped miniature without a token for each byte in `missing`
fn byte_level_bpe_without(missing: &[u8], merges: &[(&str, &str)]) -> Result<BPE> {
    let mut vocab: Vocab = (0..=255u8)
        .filter(|b| !missing.contains(b))
        .map(|b| (BYTES_CHAR_LOOKUP[b as usize].to_string(), u32::from(b)))
        .collect();
    vocab.extend(
        (300..)
            .zip(merges)
            .map(|(id, (a, b))| (format!("{a}{b}"), id)),
    );
    let merges: Merges = merges
        .iter()
        .map(|&(a, b)| (a.to_string(), b.to_string()))
        .collect();
    BPE::from_config(BpeConfig {
        vocab,
        merges,
        byte_level: true,
        ..Default::default()
    })
}

#[test]
fn byte_level_merges_across_a_dropped_byte() {
    let pipeline = byte_level_bpe_without(b"-", &[("a", "b")]).unwrap();
    let ab = pipeline.vocab.token_to_id("ab").unwrap();
    assert_eq!(pipeline_ids(&pipeline, "a-b"), vec![ab]);
}

#[test]
fn byte_level_drops_bytes_real_text_can_contain() {
    // bloom has no token for 0x0B, SmolLM none for 0x04: it loads, warns, and drops the byte.
    let pipeline = byte_level_bpe_without(&[0x0B, 0x04], &[]).unwrap();
    assert_eq!(
        pipeline_ids(&pipeline, "a\x0bb\x04"),
        vec![u32::from(b'a'), u32::from(b'b')]
    );
    // A pretoken made only of missing bytes encodes to nothing.
    assert_eq!(pipeline_ids(&pipeline, "\x0b\x0b"), Vec::<u32>::new());
    // A word long enough for the hot/cold queue engine drops the same way.
    let long = "ab\x0b".repeat(64);
    let want: Vec<u32> = "ab".repeat(64).bytes().map(u32::from).collect();
    assert_eq!(pipeline_ids(&pipeline, &long), want);
}

#[test]
fn fold_with_end_of_word_suffix() {
    // "hi</w>" (5 bytes, inline key <= 7) and "elephant</w>" (12 bytes, long key > 7)
    // should both prove foldable and emit in a single lookup without running merges.
    let model = BPE::from_config(BpeConfig {
        vocab: v(&[
            ("h", 0),
            ("i", 1),
            ("i</w>", 2),
            ("hi</w>", 3),
            ("e", 4),
            ("l", 5),
            ("p", 6),
            ("a", 7),
            ("n", 8),
            ("t", 9),
            ("t</w>", 10),
            ("el", 11),
            ("ep", 12),
            ("ha", 13),
            ("nt</w>", 14),
            ("elep", 15),
            ("hant</w>", 16),
            ("elephant</w>", 17),
            // Bare "hi" without suffix must NOT fold for pretoken "hi" when suffix is "</w>"
            ("hi", 18),
        ]),
        merges: m(&[
            ("h", "i</w>"),
            ("e", "l"),
            ("e", "p"),
            ("h", "a"),
            ("n", "t</w>"),
            ("el", "ep"),
            ("ha", "nt</w>"),
            ("elep", "hant</w>"),
        ]),
        end_of_word_suffix: Some("</w>".into()),
        ..Default::default()
    })
    .unwrap();

    // Single-atom with suffix ("i" -> "i</w>"), short folded ("hi" -> "hi</w>"),
    // and long folded ("elephant" -> "elephant</w>")
    assert_eq!(pipeline_ids(&model, "i"), vec![2]);
    assert_eq!(pipeline_ids(&model, "hi"), vec![3]);
    assert_eq!(pipeline_ids(&model, "elephant"), vec![17]);
}

#[test]
fn fold_with_prefix_and_suffix() {
    // Continuing subword prefix applies only after the first atom; end_of_word_suffix
    // applies to the last atom. Whole word "ab" -> atoms ["a", "##b</w>"] -> "ab</w>".
    let model = BPE::from_config(BpeConfig {
        vocab: v(&[("a", 0), ("a</w>", 1), ("##b</w>", 2), ("ab</w>", 3)]),
        merges: m(&[("a", "##b</w>")]),
        continuing_subword_prefix: Some("##".into()),
        end_of_word_suffix: Some("</w>".into()),
        ..Default::default()
    })
    .unwrap();

    assert_eq!(pipeline_ids(&model, "a"), vec![1]);
    assert_eq!(pipeline_ids(&model, "ab"), vec![3]);
}

#[test]
fn fold_with_suffix_and_ignore_merges() {
    // `ignore_merges` looks the bare pretoken up, as tokenizers 0.x does, so "cat" is 4 and
    // not "cat</w>" (3). A word with no bare entry falls through to the merges, which do add
    // the suffix.
    let build = |vocab: &[(&str, u32)]| {
        BPE::from_config(BpeConfig {
            vocab: v(vocab),
            merges: m(&[("c", "a"), ("ca", "t</w>")]),
            end_of_word_suffix: Some("</w>".into()),
            ignore_merges: true,
            ..Default::default()
        })
        .unwrap()
    };
    let base = [
        ("c", 0),
        ("a", 1),
        ("t</w>", 2),
        ("cat</w>", 3),
        ("ca", 5),
        ("a</w>", 6),
    ];

    let mut with_bare = base.to_vec();
    with_bare.push(("cat", 4));
    let model = build(&with_bare);
    assert_eq!(pipeline_ids(&model, "cat"), vec![4]);
    assert_eq!(pipeline_ids(&model, "a"), vec![1]);

    let model = build(&base);
    assert_eq!(pipeline_ids(&model, "cat"), vec![3]);
}

#[test]
fn suffix_fold_is_off_under_ignore_merges() {
    // The suffix fold only probes `word + suffix` for proven entries; under `ignore_merges`
    // every entry is foldable, so the probe has to stay on the bare word.
    let config = |ignore_merges| BpeConfig {
        vocab: v(&[("h", 0), ("i</w>", 1), ("hi</w>", 2)]),
        merges: m(&[("h", "i</w>")]),
        end_of_word_suffix: Some("</w>".into()),
        ignore_merges,
        ..Default::default()
    };
    assert!(
        BPE::from_config(config(false))
            .unwrap()
            .fold_suffix
            .is_some()
    );
    assert!(
        BPE::from_config(config(true))
            .unwrap()
            .fold_suffix
            .is_none()
    );
}

#[test]
fn tokenize_spans_folds_with_end_of_word_suffix() {
    use crate::pipeline::{PreTokenizer, PreTokenizerScratch, Span};
    use crate::pre_tokenizers::whitespace::WhitespaceSplit;

    let model = BPE::from_config(BpeConfig {
        vocab: v(&[
            ("h", 0),
            ("i", 1),
            ("i</w>", 2),
            ("hi</w>", 3),
            ("a", 4),
            ("a</w>", 5),
        ]),
        merges: m(&[("h", "i</w>")]),
        end_of_word_suffix: Some("</w>".into()),
        ..Default::default()
    })
    .unwrap();

    let chunk = "hi a i";
    let pt = PreTokenizer::WhitespaceSplit(WhitespaceSplit);
    let mut spans: Vec<Span> = Vec::new();
    let mut pt_scratch = PreTokenizerScratch::default();
    let pre_tokens = pt.pre_tokens(chunk, &mut pt_scratch, &mut spans).unwrap();

    let mut scratch = model.init_scratch();
    let mut out = Vec::new();
    pipeline::Tokenize::tokenize_spans(&model, pre_tokens, &mut scratch, &mut out).unwrap();
    let got: Vec<u32> = out.iter().map(|t| t.id()).collect();
    assert_eq!(got, vec![3, 5, 2]);
}

#[test]
fn byte_level_does_not_fold_unreachable_single_multibyte_char() {
    let proj = |bytes: &[u8]| -> String {
        bytes
            .iter()
            .map(|&b| BYTES_CHAR_LOOKUP[b as usize])
            .collect()
    };
    let build = |ignore_merges: bool| -> BPE {
        let mut vocab: Vocab = (0..=255u8)
            .map(|b| (BYTES_CHAR_LOOKUP[b as usize].to_string(), u32::from(b)))
            .collect();
        // "무" (EB AC B4): only AC+B4 merges, no merge produces EB AC B4.
        vocab.insert(proj(&[0xAC, 0xB4]), 300);
        vocab.insert(proj("무".as_bytes()), 301);
        // "초" (EC B4 88): B4+88 merges before EC+B4, so (EC B4, 88) is unreachable.
        vocab.insert(proj(&[0xB4, 0x88]), 310);
        vocab.insert(proj(&[0xEC, 0xB4]), 311);
        vocab.insert(proj("초".as_bytes()), 312);
        // "고" (EA B3 A0): reachable in rank order, so it must still fold.
        vocab.insert(proj(&[0xEA, 0xB3]), 320);
        vocab.insert(proj("고".as_bytes()), 321);

        let merges: Merges = vec![
            (proj(&[0xAC]), proj(&[0xB4])),
            (proj(&[0xB4]), proj(&[0x88])),
            (proj(&[0xEC]), proj(&[0xB4])),
            (proj(&[0xEC, 0xB4]), proj(&[0x88])),
            (proj(&[0xEA]), proj(&[0xB3])),
            (proj(&[0xEA, 0xB3]), proj(&[0xA0])),
        ];
        BPE::from_config(BpeConfig {
            vocab,
            merges,
            ignore_merges,
            byte_level: true,
            ..Default::default()
        })
        .unwrap()
    };

    let model = build(false);
    let proven = model.prove_fold();
    assert!(!proven[301], "unreachable single char '무' must not fold");
    assert!(!proven[312], "rank-blocked single char '초' must not fold");
    assert!(proven[321], "reachable single char '고' should still fold");

    assert_eq!(pipeline_ids(&model, "무"), vec![0xEB, 300]);
    assert_eq!(pipeline_ids(&model, "초"), vec![0xEC, 310]);
    assert_eq!(pipeline_ids(&model, "고"), vec![321]);

    // When `ignore_merges` is explicitly enabled, whole-pretoken lookup still folds them.
    let ignore = build(true);
    assert_eq!(pipeline_ids(&ignore, "무"), vec![301]);
    assert_eq!(pipeline_ids(&ignore, "초"), vec![312]);
    assert_eq!(pipeline_ids(&ignore, "고"), vec![321]);
}

#[test]
fn byte_level_rejects_unk_token_missing_from_vocab() {
    let err = BPE::from_config(BpeConfig {
        vocab: v(&[("a", 0)]),
        byte_level: true,
        unk_token: Some("<unk>".into()),
        ..Default::default()
    })
    .err()
    .unwrap();
    assert!(matches!(
        err.downcast_ref::<Error>(),
        Some(Error::UnkTokenOutOfVocabulary(name)) if name == "<unk>"
    ));
}

#[test]
fn byte_level_ignores_out_of_vocab_unk_when_all_bytes_exist() {
    let vocab: Vocab = (0..=255u8)
        .map(|b| (BYTES_CHAR_LOOKUP[b as usize].to_string(), u32::from(b)))
        .collect();
    let model = BPE::from_config(BpeConfig {
        vocab,
        byte_level: true,
        unk_token: Some("<unk>".into()),
        ..Default::default()
    })
    .unwrap();
    assert_eq!(
        pipeline_ids(&model, "héllo"),
        vec![
            u32::from(b'h'),
            0xC3,
            0xA9,
            u32::from(b'l'),
            u32::from(b'l'),
            u32::from(b'o'),
        ]
    );
}
