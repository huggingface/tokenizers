use crate::pipeline::Tokenize;

use super::*;

#[test]
fn encodes_a_vocab_holding_every_utf8_byte() {
    let chars = crate::models::chars_covering_every_utf8_byte();
    let mut pieces = vec![("<unk>".to_string(), 0.0)];
    pieces.extend(chars.iter().map(|c| (c.to_string(), -1.0)));
    let model = Unigram::from(pieces, Some(0), false).unwrap();
    let mut scratch = model.init_scratch();

    for (c, id) in chars.iter().zip(1u32..) {
        let token = c.to_string();
        let mut output = Vec::new();
        model.tokenize(&token, &mut scratch, &mut output).unwrap();
        let ids: Vec<u32> = output.iter().map(|token| token.id()).collect();
        assert_eq!(ids, [id], "{c:?}");
        assert_eq!(model.token_to_id(&token), Some(id), "{c:?}");
    }
}

#[test]
fn test_populate_nodes_unk() {
    let pieces = vec![("<unk>".to_string(), 0.0)];
    let model = Unigram::from(pieces, Some(0), false).unwrap();

    let mut lattice = Lattice::from("abc", model.bos_id(), model.eos_id());
    model.populate_nodes(&mut lattice);

    assert_eq!(lattice.begin_nodes[0].len(), 1);
    assert_eq!(lattice.begin_nodes[1].len(), 1);
    assert_eq!(lattice.begin_nodes[2].len(), 1);
    assert_eq!(lattice.begin_nodes[0][0].borrow().id, 0);
    assert_eq!(lattice.begin_nodes[1][0].borrow().id, 0);
    assert_eq!(lattice.begin_nodes[2][0].borrow().id, 0);
    assert_eq!(lattice.begin_nodes[0][0].borrow().node_id, 2);
    assert_eq!(lattice.begin_nodes[1][0].borrow().node_id, 3);
    assert_eq!(lattice.begin_nodes[2][0].borrow().node_id, 4);
}

#[test]
fn test_populate_nodes() {
    let pieces = vec![
        ("<unk>".to_string(), 0.0),
        ("a".to_string(), 0.1),
        ("b".to_string(), 0.2),
        ("ab".to_string(), 0.3),
        ("bc".to_string(), 0.4),
    ];
    let model = Unigram::from(pieces, Some(0), false).unwrap();

    let mut lattice = Lattice::from("abc", model.bos_id(), model.eos_id());
    model.populate_nodes(&mut lattice);

    assert_eq!(lattice.begin_nodes[0].len(), 2); // a, ab
    assert_eq!(lattice.begin_nodes[1].len(), 2); // b, bc
    assert_eq!(lattice.begin_nodes[2].len(), 1); // c(unk)

    // Id is the vocabulary id from Unigram model
    // node_id is simply the rank of the given node in the lattice.
    assert_eq!(lattice.begin_nodes[0][0].borrow().id, 1);
    assert_eq!(lattice.begin_nodes[0][1].borrow().id, 3);
    assert_eq!(lattice.begin_nodes[1][0].borrow().id, 2);
    assert_eq!(lattice.begin_nodes[1][1].borrow().id, 4);
    assert_eq!(lattice.begin_nodes[2][0].borrow().id, 0);
    assert_eq!(lattice.begin_nodes[0][0].borrow().node_id, 2);
    assert_eq!(lattice.begin_nodes[0][1].borrow().node_id, 3);
    assert_eq!(lattice.begin_nodes[1][0].borrow().node_id, 4);
    assert_eq!(lattice.begin_nodes[1][1].borrow().node_id, 5);
    assert_eq!(lattice.begin_nodes[2][0].borrow().node_id, 6);
}

#[test]
fn test_encode() {
    let sentencepieces = vec![
        ("<unk>".to_string(), 0.0),
        ("a".to_string(), 0.0),
        ("b".to_string(), 0.0),
        ("c".to_string(), 0.0),
        ("d".to_string(), 0.0),
        ("cd".to_string(), 1.0),
        ("ab".to_string(), 2.0),
        ("abc".to_string(), 5.0),
        ("abcd".to_string(), 10.0),
    ];

    let model = Unigram::from(sentencepieces, Some(0), false).unwrap();
    let result = model.encode("abcd").unwrap();
    assert_eq!(result, vec!["abcd"]);
}

#[test]
fn test_encode2() {
    let sentencepieces = vec![
        ("<unk>".to_string(), 0.0),
        ("ab".to_string(), 0.0),
        ("cd".to_string(), -0.1),
        ("abc".to_string(), -0.2),
        ("a".to_string(), -0.3),
        ("b".to_string(), -0.4),
        ("c".to_string(), -0.5),
        ("ABC".to_string(), -0.5),
        ("abcdabcd".to_string(), 20.0), // User defined just max the scores.
        ("q".to_string(), 20.5),
        ("r".to_string(), 20.5),
        ("qr".to_string(), -0.5),
    ];

    let mut model = Unigram::from(sentencepieces, Some(0), false).unwrap();

    for is_optimized in &[true, false] {
        model.set_optimized(*is_optimized);
        println!("IsOptimized {is_optimized:?}");
        assert_eq!(model.encode("abc").unwrap(), vec!["abc"]);
        assert_eq!(model.encode("AB").unwrap(), vec!["AB"]);

        model.set_fuse_unk(false);
        assert_eq!(model.encode("AB").unwrap(), vec!["A", "B"]);
        model.set_fuse_unk(true);
        assert_eq!(model.encode("AB").unwrap(), vec!["AB"]);

        assert_eq!(model.encode("abcd").unwrap(), vec!["ab", "cd"]);
        assert_eq!(model.encode("abcc").unwrap(), vec!["abc", "c"]);
        assert_eq!(
            model.encode("xabcabaabcdd").unwrap(),
            vec!["x", "abc", "ab", "a", "ab", "cd", "d"]
        );
        model.set_fuse_unk(false);
        assert_eq!(
            model.encode("xyz東京").unwrap(),
            vec!["x", "y", "z", "東", "京"]
        );
        model.set_fuse_unk(true);
        assert_eq!(model.encode("xyz東京").unwrap(), vec!["xyz東京"]);

        // User encoded in original version
        assert_eq!(model.encode("ABC").unwrap(), vec!["ABC"]);
        assert_eq!(model.encode("abABCcd").unwrap(), vec!["ab", "ABC", "cd"]);
        assert_eq!(
            model.encode("ababcdabcdcd").unwrap(),
            vec!["ab", "abcdabcd", "cd"]
        );
        assert_eq!(model.encode("abqrcd").unwrap(), vec!["ab", "q", "r", "cd"]);
    }
}

#[test]
fn test_unigram_bytefallback() {
    // In [97]: processor.encode_as_pieces("⅐⅛⅑ ")
    // Out[97]: ['▁', '<0xE2>', '<0x85>', '<0x90>', '⅛', '<0xE2>', '<0x85>', '<0x91>', '▁']
    let sentencepieces = vec![
        ("<unk>".to_string(), 0.0),
        ("<0xC3>".to_string(), -0.01),
        ("<0xA9>".to_string(), -0.03),
    ];
    let unigram = Unigram::from(sentencepieces, Some(0), true).unwrap();
    let mut scratch = Tokenize::init_scratch(&unigram);
    assert_eq!(pipeline_ids(&unigram, "?é", &mut scratch)[0], 0);
}

/// Ids 0..=8 are `<unk>`, `a`, `b`, `c`, `d`, `cd`, `ab`, `abc`, `abcd`.
fn abcd_vocab() -> Vocab {
    vec![
        ("<unk>".to_string(), 0.0),
        ("a".to_string(), 0.0),
        ("b".to_string(), 0.0),
        ("c".to_string(), 0.0),
        ("d".to_string(), 0.0),
        ("cd".to_string(), 1.0),
        ("ab".to_string(), 2.0),
        ("abc".to_string(), 5.0),
        ("abcd".to_string(), 10.0),
    ]
}

fn pipeline_ids(model: &Unigram, sequence: &str, scratch: &mut UnigramScratch) -> Vec<u32> {
    let mut output = vec![];
    Tokenize::tokenize(model, sequence, scratch, &mut output).unwrap();
    output.iter().map(|token| token.id()).collect()
}

#[test]
fn pipeline_remembers_what_a_sequence_encoded_to() {
    let model = Unigram::from(abcd_vocab(), Some(0), false).unwrap();
    let mut scratch = Tokenize::init_scratch(&model);

    let ids = pipeline_ids(&model, "abcd", &mut scratch);

    assert_eq!(scratch.word_cache.lookup(b"abcd").hit(), Some(&ids[..]));
}

#[test]
fn cache_hits_agree_with_a_cold_run() {
    let model = Unigram::from(abcd_vocab(), Some(0), false).unwrap();
    let long = "abcd".repeat(400);
    let corpus = [
        "abcdacdxx",
        "ab",
        // The same sequence again, so this one is served from the cache.
        "abcdacdxx",
        // Out of the vocabulary, and multibyte.
        "東京",
        // 1600 bytes, past the longest word the cache will store.
        long.as_str(),
        "abcdacdxx",
    ];

    let mut warm_scratch = Tokenize::init_scratch(&model);
    let warm = corpus.map(|sequence| pipeline_ids(&model, sequence, &mut warm_scratch));
    let cold = corpus.map(|sequence| {
        let mut scratch = Tokenize::init_scratch(&model);
        pipeline_ids(&model, sequence, &mut scratch)
    });

    assert_eq!(warm, cold);
}

#[test]
fn caches_only_the_ids_this_sequence_produced() {
    // Every sequence the pipeline hands the model appends to one output buffer,
    // so a sequence has to remember its own ids, not everything the buffer holds.
    let model = Unigram::from(abcd_vocab(), Some(0), false).unwrap();
    let mut scratch = Tokenize::init_scratch(&model);
    let mut output = vec![];
    Tokenize::tokenize(&model, "ab", &mut scratch, &mut output).unwrap();
    Tokenize::tokenize(&model, "cd", &mut scratch, &mut output).unwrap();

    let ids: Vec<u32> = output.iter().map(|token| token.id()).collect();
    assert_eq!(ids, [6, 5]);
    assert_eq!(scratch.word_cache.lookup(b"cd").hit(), Some(&[5u32][..]));
}

#[test]
fn byte_fallback_ids_survive_the_cache() {
    // A piece the vocabulary has no id for becomes one id per byte. The cache
    // stores what came out, so a hit has to replay all of them.
    let vocab = vec![
        ("<unk>".to_string(), 0.0),
        ("<0xC3>".to_string(), -0.01),
        ("<0xA9>".to_string(), -0.03),
    ];
    let model = Unigram::from(vocab, Some(0), true).unwrap();
    let mut scratch = Tokenize::init_scratch(&model);

    let ids = pipeline_ids(&model, "é", &mut scratch);

    assert_eq!(ids, [1, 2]);
    assert_eq!(pipeline_ids(&model, "é", &mut scratch), ids);
}

#[test]
fn sampling_is_never_cached() {
    // A sampled tokenization is one draw out of many. Remembering it would turn
    // every later call on the same text into that same draw.
    let mut model = Unigram::from(abcd_vocab(), Some(0), false).unwrap();
    model.alpha = Some(0.5);
    let mut scratch = Tokenize::init_scratch(&model);

    pipeline_ids(&model, "abcd", &mut scratch);

    assert_eq!(scratch.word_cache.lookup(b"abcd").hit(), None);
}

fn reference_ids(model: &Unigram, sequence: &str) -> Vec<u32> {
    if sequence.is_empty() {
        return Vec::new();
    }
    model
        .encode_reference(sequence)
        .unwrap()
        .into_iter()
        .flat_map(|piece| {
            if let Some(id) = model.token_to_id(&piece) {
                vec![id]
            } else if model.byte_fallback() {
                let bytes: Option<Vec<u32>> = piece
                    .bytes()
                    .map(|b| model.token_to_id(&format!("<0x{b:02X}>")))
                    .collect();
                match bytes {
                    Some(ids) => ids,
                    None => vec![model.unk_id.expect("unk_id must exist")],
                }
            } else {
                vec![model.unk_id.expect("unk_id must exist")]
            }
        })
        .collect()
}

fn unoptimized_pipeline_ids(model: &mut Unigram, sequence: &str) -> Vec<u32> {
    let prev = model.set_optimized(false);
    let mut scratch = Tokenize::init_scratch(model);
    let ids = pipeline_ids(model, sequence, &mut scratch);
    model.set_optimized(prev);
    ids
}

fn tokenize_spans_ids(model: &Unigram, chunks: &[&str], scratch: &mut UnigramScratch) -> Vec<u32> {
    // Separate chunks with ASCII record separator `\x1E` and split on it via `CharDelimiterSplit`
    // to exercise `Tokenize::tokenize_spans` through the public `PreTokenizer` interface.
    let joined: String = chunks.join("\x1e");
    let mut pt_scratch = crate::pipeline::PreTokenizerScratch::default();
    let mut spans = Vec::new();
    let pretok = crate::pipeline::PreTokenizer::Delimiter(
        crate::pre_tokenizers::delimiter::CharDelimiterSplit::new('\x1e'),
    );
    let pre_tokens = pretok
        .pre_tokens(&joined, &mut pt_scratch, &mut spans)
        .unwrap();
    let mut out = Vec::new();
    Tokenize::tokenize_spans(model, pre_tokens, scratch, &mut out).unwrap();
    out.into_iter().map(|t| t.id()).collect()
}

#[test]
fn optimized_viterbi_matches_reference_encoder() {
    let mut vocab = vec![
        ("<unk>".to_string(), 0.0),
        ("▁".to_string(), -1.0),
        ("a".to_string(), -1.1),
        ("ab".to_string(), -1.5),
        ("abc".to_string(), -2.0),
        ("abcd".to_string(), -2.5),
        ("▁the".to_string(), -1.2),
        ("▁there".to_string(), -2.1),
        ("東京".to_string(), -1.3),
        ("京".to_string(), -2.4),
        ("한국".to_string(), -1.4),
        ("مرحبا".to_string(), -1.6),
        ("🦀".to_string(), -1.7),
    ];
    for byte in 0u8..=255 {
        vocab.push((format!("<0x{byte:02X}>"), -10.0 - byte as f64 * 0.001));
    }

    for (fuse_unk, byte_fallback) in [(true, false), (false, false), (true, true), (false, true)] {
        let mut model = Unigram::from(vocab.clone(), Some(0), byte_fallback).unwrap();
        model.set_fuse_unk(fuse_unk);

        let long_word = "▁the".repeat(400);
        let cases = [
            "",
            "a",
            "東",
            "한",
            "🦀",
            "🔥",
            "▁there",
            "abcd",
            "a", // shorter after longer: guards against stale DP state
            "abcdxxyz",
            "▁the▁abcd東京한국مرحبا🦀🔥",
            "🔥🦀東京",
            "🔥", // repeated to exercise warm WordCache hit
            long_word.as_str(),
            "▁there",
        ];

        let mut scratch = Tokenize::init_scratch(&model);
        for seq in cases {
            let expected = reference_ids(&model, seq);

            let got_tokenize = pipeline_ids(&model, seq, &mut scratch);
            let mut cold_scratch = Tokenize::init_scratch(&model);
            let got_spans = if seq.contains('\x1e') {
                pipeline_ids(&model, seq, &mut cold_scratch)
            } else {
                tokenize_spans_ids(&model, &[seq], &mut cold_scratch)
            };

            assert_eq!(
                got_tokenize,
                expected,
                "tokenize mismatch (fuse={fuse_unk}, bf={byte_fallback}) on {:?}",
                &seq[..seq.len().min(32)]
            );
            assert_eq!(
                got_spans,
                expected,
                "tokenize_spans mismatch (fuse={fuse_unk}, bf={byte_fallback}) on {:?}",
                &seq[..seq.len().min(32)]
            );
        }

        // Multi-span `tokenize_spans` check (mixing warm, cold, single-char, multi-char, unk).
        let chunks = ["▁there", "abcd", "🔥", "東京", "▁there", "a", "abcdxxyz"];
        let warm_spans = tokenize_spans_ids(&model, &chunks, &mut scratch);
        let expected_spans: Vec<u32> = chunks
            .iter()
            .flat_map(|c| reference_ids(&model, c))
            .collect();
        assert_eq!(warm_spans, expected_spans);
    }
}

#[test]
fn literal_unk_fusion_matches_unoptimized_all_modes() {
    let mut base_vocab = vec![
        ("<unk>".to_string(), 0.0),
        ("a".to_string(), -1.0),
        ("b".to_string(), -1.0),
        ("ab".to_string(), -0.5),
    ];
    for byte in 0u8..=255 {
        base_vocab.push((format!("<0x{byte:02X}>"), -10.0 - byte as f64 * 0.001));
    }

    let mut vocab_with_fused = base_vocab.clone();
    vocab_with_fused.push(("x<unk>".to_string(), -2.0));
    vocab_with_fused.push(("<unk><unk>".to_string(), -2.0));

    // Partial byte fallback missing `<0x78>` (`'x'`), so `"x<unk>"` falls back to `<unk>`.
    let partial_vocab: Vec<(String, f64)> = base_vocab
        .iter()
        .filter(|(tok, _)| tok != "<0x78>")
        .cloned()
        .collect();

    // Positive-score vocab where `unk_score = min_score - 10.0 = 15.0`, so two `UNK_NODE`
    // edges (`30.0`) beat the 2-char vocabulary entries (`25.0`) and fuse into a vocab hit even
    // when `byte_fallback == false`.
    let mut positive_vocab = vec![
        ("<unk>".to_string(), 25.0),
        ("a".to_string(), 25.0),
        ("xy".to_string(), 25.0),
        ("<unk><unk>".to_string(), 25.0),
        ("x<unk>".to_string(), 25.0),
    ];
    for byte in 0u8..=255 {
        positive_vocab.push((format!("<0x{byte:02X}>"), 25.0));
    }

    let inputs = [
        "x<unk>",
        "<unk><unk>",
        "a<unk>b",
        "xy<unk>zw",
        "<unk>",
        "x<unk><unk>y",
        "ab<unk>",
        "x",
        "x<unk>a",
        "xy",
        "xya",
        "axy",
        "🔥🔥",
    ];

    for vocab in [
        &base_vocab,
        &vocab_with_fused,
        &partial_vocab,
        &positive_vocab,
    ] {
        for (fuse_unk, byte_fallback) in
            [(true, false), (false, false), (true, true), (false, true)]
        {
            let mut model = Unigram::from(vocab.clone(), Some(0), byte_fallback).unwrap();
            model.set_fuse_unk(fuse_unk);
            let mut scratch = Tokenize::init_scratch(&model);

            for seq in inputs {
                let expected = reference_ids(&model, seq);
                let expected_unopt = unoptimized_pipeline_ids(&mut model, seq);
                assert_eq!(
                    expected, expected_unopt,
                    "reference vs unoptimized (fuse={fuse_unk}, bf={byte_fallback}) on {seq:?}"
                );

                let mut cold_scratch = Tokenize::init_scratch(&model);
                let got_cold = pipeline_ids(&model, seq, &mut cold_scratch);
                let got_warm = pipeline_ids(&model, seq, &mut scratch);
                let got_spans = tokenize_spans_ids(&model, &[seq], &mut cold_scratch);

                assert_eq!(
                    got_cold, expected,
                    "cold tokenize (fuse={fuse_unk}, bf={byte_fallback}) on {seq:?}"
                );
                assert_eq!(
                    got_warm, expected,
                    "warm tokenize (fuse={fuse_unk}, bf={byte_fallback}) on {seq:?}"
                );
                assert_eq!(
                    got_spans, expected,
                    "tokenize_spans (fuse={fuse_unk}, bf={byte_fallback}) on {seq:?}"
                );
            }
        }
    }
}

#[test]
fn tokenize_spans_early_error_preserves_output_integrity() {
    let model = Unigram::from(
        vec![
            ("a".to_string(), -1.0),
            ("b".to_string(), -1.0),
            ("ab".to_string(), -0.5),
        ],
        None,
        false,
    )
    .unwrap();

    // Multi-char DP error mid-way through spans: preceding spans ["ab", "a", "b"] -> [2, 0, 1].
    for failing_tail in [&["ax", "ab", "a"][..], &["x", "a"][..], &["xab", "a"][..]] {
        let chunks: Vec<&str> = ["ab", "a", "b"]
            .iter()
            .copied()
            .chain(failing_tail.iter().copied())
            .collect();
        let joined = chunks.join("\x1e");
        let mut pt_scratch = crate::pipeline::PreTokenizerScratch::default();
        let mut spans = Vec::new();
        let pretok = crate::pipeline::PreTokenizer::Delimiter(
            crate::pre_tokenizers::delimiter::CharDelimiterSplit::new('\x1e'),
        );
        let pre_tokens = pretok
            .pre_tokens(&joined, &mut pt_scratch, &mut spans)
            .unwrap();

        let mut scratch = Tokenize::init_scratch(&model);
        let mut out = Vec::new();
        let res = Tokenize::tokenize_spans(&model, pre_tokens, &mut scratch, &mut out);
        assert!(
            res.is_err(),
            "expected MissingUnkId for tail {failing_tail:?}"
        );
        let got_ids: Vec<u32> = out.iter().map(|t| t.id()).collect();
        assert_eq!(
            got_ids,
            vec![2, 0, 1],
            "output must retain exact valid prefix on early error (tail={failing_tail:?})"
        );
    }
}

#[test]
fn tokenize_spans_spilled_cache_hit_and_sampling() {
    let mut vocab = vec![("<unk>".to_string(), 0.0), ("a".to_string(), -1.0)];
    for byte in 0u8..=255 {
        vocab.push((format!("<0x{byte:02X}>"), -10.0 - byte as f64 * 0.001));
    }
    let model = Unigram::from(vocab, Some(0), true).unwrap();

    // Single span whose output has 20 ids (> MAX_INLINE_IDS == 8), exercising `ProbeEmit::Hit`
    // spilled cache entries and `output` reallocation across repeated spilled hits.
    let long_span = "zzzzzzzzzzzzzzzzzzzz";
    let expected = reference_ids(&model, long_span);
    assert_eq!(expected.len(), 20);

    let mut scratch = Tokenize::init_scratch(&model);
    // Prime the cache with `long_span`.
    assert_eq!(
        tokenize_spans_ids(&model, &[long_span], &mut scratch),
        expected
    );

    // Now run on an empty `output` (capacity 0) so `ProbeEmit::Hit` must reallocate `output`
    // multiple times while alternating with inline hits (`"a"`).
    let chunks = ["a", long_span, "a", long_span, long_span, "a"];
    let joined = chunks.join("\x1e");
    let mut pt_scratch = crate::pipeline::PreTokenizerScratch::default();
    let mut spans = Vec::new();
    let pretok = crate::pipeline::PreTokenizer::Delimiter(
        crate::pre_tokenizers::delimiter::CharDelimiterSplit::new('\x1e'),
    );
    let pre_tokens = pretok
        .pre_tokens(&joined, &mut pt_scratch, &mut spans)
        .unwrap();
    let mut out = Vec::new();
    Tokenize::tokenize_spans(&model, pre_tokens, &mut scratch, &mut out).unwrap();
    let expected_all: Vec<u32> = chunks
        .iter()
        .flat_map(|c| reference_ids(&model, c))
        .collect();
    let got_all: Vec<u32> = out.iter().map(|t| t.id()).collect();
    assert_eq!(got_all, expected_all);

    // Sampling mode (`samples() == true`) skips cache reservation/checks and emits valid tokens.
    let mut sampling_model = model.clone();
    sampling_model.alpha = Some(0.5);
    let mut sampling_scratch = Tokenize::init_scratch(&sampling_model);
    let sampled = tokenize_spans_ids(
        &sampling_model,
        &["a", "zzzz", "a", long_span],
        &mut sampling_scratch,
    );
    assert!(!sampled.is_empty());
    assert_eq!(sampling_scratch.word_cache.lookup(b"a").hit(), None);
    assert_eq!(
        sampling_scratch
            .word_cache
            .lookup(long_span.as_bytes())
            .hit(),
        None
    );
}

#[test]
fn nan_score_matches_reference_and_unoptimized() {
    let vocab = vec![
        ("<unk>".to_string(), 0.0),
        ("a".to_string(), f64::NAN),
        ("b".to_string(), -2.0),
        ("ab".to_string(), -1.0),
        ("nan_tok".to_string(), f64::NAN),
    ];
    let mut model = Unigram::from(vocab, Some(0), false).unwrap();
    let mut scratch = Tokenize::init_scratch(&model);

    for seq in ["a", "b", "ab", "aba", "nan_tok", "xnan_tok", "abx"] {
        let expected = reference_ids(&model, seq);
        let expected_unopt = unoptimized_pipeline_ids(&mut model, seq);
        let got_tokenize = pipeline_ids(&model, seq, &mut scratch);
        let mut cold = Tokenize::init_scratch(&model);
        let got_spans = tokenize_spans_ids(&model, &[seq], &mut cold);

        assert_eq!(expected, expected_unopt, "ref vs unopt on {seq:?}");
        assert_eq!(got_tokenize, expected, "tokenize mismatch on {seq:?}");
        assert_eq!(got_spans, expected, "tokenize_spans mismatch on {seq:?}");
    }
}

#[test]
fn nul_bytes_in_input_and_vocab() {
    // Case 1: vocab has NO NUL tokens; input contains NUL bytes.
    // Input `\0` must never alias empty `Unit(0)` slots in the double array.
    let vocab_no_nul = vec![
        ("<unk>".to_string(), 0.0),
        ("a".to_string(), -1.0),
        ("b".to_string(), -1.0),
        ("ab".to_string(), -2.0),
    ];
    let model_no_nul = Unigram::from(vocab_no_nul, Some(0), false).unwrap();
    let mut scratch = Tokenize::init_scratch(&model_no_nul);
    for seq in ["\0", "\0\0", "a\0b", "\0ab\0"] {
        let expected = reference_ids(&model_no_nul, seq);
        assert_eq!(pipeline_ids(&model_no_nul, seq, &mut scratch), expected);
        assert_eq!(
            tokenize_spans_ids(&model_no_nul, &[seq], &mut scratch),
            expected
        );
    }

    // Case 2: vocab DOES contain NUL tokens; `0x00 -> 0xFF` remapping round-trips losslessly.
    let vocab_with_nul = vec![
        ("<unk>".to_string(), 0.0),
        ("\0".to_string(), -1.0),
        ("a\0b".to_string(), -1.5),
        ("\0\0".to_string(), -1.2),
        ("a".to_string(), -1.1),
        ("b".to_string(), -1.1),
    ];
    let model_with_nul = Unigram::from(vocab_with_nul, Some(0), false).unwrap();
    let mut scratch_nul = Tokenize::init_scratch(&model_with_nul);
    for seq in ["\0", "\0\0", "a\0b", "a\0c", "\0a\0b\0"] {
        let expected = reference_ids(&model_with_nul, seq);
        assert_eq!(
            pipeline_ids(&model_with_nul, seq, &mut scratch_nul),
            expected
        );
        assert_eq!(
            tokenize_spans_ids(&model_with_nul, &[seq], &mut scratch_nul),
            expected
        );
    }
}

#[test]
fn duplicate_vocab_tokens_keep_latest_id() {
    let vocab = vec![
        ("<unk>".to_string(), 0.0),
        ("a".to_string(), -10.0),
        ("b".to_string(), -10.0),
        ("ab".to_string(), -20.0),
        ("a".to_string(), -1.0),
        ("ab".to_string(), -1.5),
    ];
    let model = Unigram::from(vocab, Some(0), false).unwrap();
    let mut scratch = Tokenize::init_scratch(&model);
    for seq in ["a", "ab", "ba", "aba"] {
        let expected = reference_ids(&model, seq);
        assert_eq!(pipeline_ids(&model, seq, &mut scratch), expected);
        assert_eq!(tokenize_spans_ids(&model, &[seq], &mut scratch), expected);
    }
}

#[test]
fn empty_token_and_empty_trie_handling() {
    // Empty token alongside non-empty tokens: `""` is skipped by trie, valid tokens still match.
    let model = Unigram::from(
        vec![
            ("<unk>".to_string(), 0.0),
            ("".to_string(), 5.0),
            ("x".to_string(), -1.0),
        ],
        Some(0),
        false,
    )
    .unwrap();
    let mut scratch = Tokenize::init_scratch(&model);
    assert_eq!(pipeline_ids(&model, "", &mut scratch), Vec::<u32>::new());
    assert_eq!(pipeline_ids(&model, "x", &mut scratch), vec![2]);
    assert_eq!(pipeline_ids(&model, "y", &mut scratch), vec![0]);

    // Vocabulary containing only empty string (`units.is_empty()`) and no `unk_id`:
    // empty input succeeds, non-empty input returns MissingUnkId.
    let empty_trie = Unigram::from(vec![("".to_string(), 0.0)], None, false).unwrap();
    let mut empty_scratch = Tokenize::init_scratch(&empty_trie);
    let mut out = Vec::new();
    Tokenize::tokenize(&empty_trie, "", &mut empty_scratch, &mut out).unwrap();
    assert!(out.is_empty());
    assert!(Tokenize::tokenize(&empty_trie, "a", &mut empty_scratch, &mut out).is_err());
}

#[test]
fn missing_unk_id_only_errors_when_unk_edge_needed() {
    // Every character in `"abc"` has a single-char token, so `unk_id: None` succeeds.
    let model = Unigram::from(
        vec![
            ("a".to_string(), -1.0),
            ("b".to_string(), -1.0),
            ("c".to_string(), -1.0),
            ("abc".to_string(), -0.5),
        ],
        None,
        false,
    )
    .unwrap();
    let mut scratch = Tokenize::init_scratch(&model);
    let expected = reference_ids(&model, "abc");
    assert_eq!(expected, vec![3]);
    assert_eq!(pipeline_ids(&model, "abc", &mut scratch), expected);
    assert_eq!(tokenize_spans_ids(&model, &["abc"], &mut scratch), expected);

    // `"xabc"` and `"abx"` require an unknown-character edge -> MissingUnkId error.
    let mut out = Vec::new();
    assert!(model.encode_reference("xabc").is_err());
    assert!(Tokenize::tokenize(&model, "xabc", &mut scratch, &mut out).is_err());
    assert!(model.encode_reference("abx").is_err());
    assert!(Tokenize::tokenize(&model, "abx", &mut scratch, &mut out).is_err());

    // Missing single-char token for `'a'` triggers the unk edge at position 0 -> MissingUnkId.
    let no_prefix = Unigram::from(vec![("abc".to_string(), -1.0)], None, false).unwrap();
    assert!(no_prefix.encode_reference("abc").is_err());
    let mut no_prefix_scratch = Tokenize::init_scratch(&no_prefix);
    assert!(Tokenize::tokenize(&no_prefix, "abc", &mut no_prefix_scratch, &mut out).is_err());
}

#[test]
fn missing_unk_id_single_char_unknown_with_byte_fallback_errors() {
    let mut vocab = vec![("a".to_string(), -1.0)];
    for byte in 0u8..=255 {
        vocab.push((format!("<0x{byte:02X}>"), -10.0 - byte as f64 * 0.001));
    }

    for fuse_unk in [true, false] {
        let mut model = Unigram::from(vocab.clone(), None, true).unwrap();
        model.set_fuse_unk(fuse_unk);
        let mut scratch = Tokenize::init_scratch(&model);

        // Known single-char input still succeeds without `unk_id`.
        assert_eq!(pipeline_ids(&model, "a", &mut scratch), vec![0]);
        assert_eq!(tokenize_spans_ids(&model, &["a"], &mut scratch), vec![0]);

        // Single-char unknown input must error with MissingUnkId just like multi-char unknown
        // input and `encode_reference`, even when all byte-fallback tokens exist.
        assert!(model.encode_reference("🔥").is_err());
        let mut out = Vec::new();
        assert!(Tokenize::tokenize(&model, "🔥", &mut scratch, &mut out).is_err());

        let mut pt_scratch = crate::pipeline::PreTokenizerScratch::default();
        let mut spans = Vec::new();
        let joined = "a\x1e🔥";
        let pre_tokens = crate::pipeline::PreTokenizer::Delimiter(
            crate::pre_tokenizers::delimiter::CharDelimiterSplit::new('\x1e'),
        )
        .pre_tokens(joined, &mut pt_scratch, &mut spans)
        .unwrap();
        let mut span_out = Vec::new();
        assert!(Tokenize::tokenize_spans(&model, pre_tokens, &mut scratch, &mut span_out).is_err());

        // Multi-char unknown input returns the same MissingUnkId error.
        assert!(model.encode_reference("🔥🔥").is_err());
        assert!(Tokenize::tokenize(&model, "🔥🔥", &mut scratch, &mut out).is_err());
    }
}

#[test]
fn partial_byte_fallback_falls_back_to_unk() {
    // `<0xC3>` exists, `<0xA9>` is missing -> `"é"` (0xC3 0xA9) must fall back to `<unk>`.
    let vocab = vec![("<unk>".to_string(), 0.0), ("<0xC3>".to_string(), -0.01)];
    let model = Unigram::from(vocab, Some(0), true).unwrap();
    let mut scratch = Tokenize::init_scratch(&model);
    assert_eq!(pipeline_ids(&model, "é", &mut scratch), vec![0]);
    assert_eq!(pipeline_ids(&model, "é", &mut scratch), vec![0]);
}

#[test]
fn viterbi_tie_breaking_and_neg_inf_match_reference() {
    // Exact score ties: ("a" + "bc") = -1.5 + -1.5 = -3.0 vs ("ab" + "c") = -2.0 + -1.0 = -3.0.
    // Strict `>` comparison preserves the earlier-finishing / earlier-starting winning path.
    let vocab = vec![
        ("<unk>".to_string(), 0.0),
        ("a".to_string(), -1.5),
        ("b".to_string(), -2.0),
        ("c".to_string(), -1.0),
        ("ab".to_string(), -2.0),
        ("bc".to_string(), -1.5),
        ("abc".to_string(), -3.0),
        ("neginf".to_string(), f64::NEG_INFINITY),
    ];
    let model = Unigram::from(vocab, Some(0), false).unwrap();
    let mut scratch = Tokenize::init_scratch(&model);
    for seq in ["abc", "ab", "bc", "neginf", "abcneginfabc"] {
        let expected = reference_ids(&model, seq);
        assert_eq!(pipeline_ids(&model, seq, &mut scratch), expected);
        assert_eq!(tokenize_spans_ids(&model, &[seq], &mut scratch), expected);
    }
}
