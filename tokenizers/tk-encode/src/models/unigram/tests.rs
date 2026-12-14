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

/// The ids the pipeline produced before `encode_ids`: the best path as strings, each looked up
/// again, with byte fallback and `unk` for the misses.
fn legacy_ids(model: &Unigram, sequence: &str) -> Vec<u32> {
    let mut ids = vec![];
    for piece in model.encode(sequence).unwrap() {
        if let Some(id) = model.token_to_id(&piece) {
            ids.push(id);
            continue;
        }
        if model.byte_fallback() {
            let bytes: Option<Vec<u32>> = piece
                .bytes()
                .map(|b| model.token_to_id(&format!("<0x{b:02X}>")))
                .collect();
            if let Some(bytes) = bytes {
                ids.extend(bytes);
                continue;
            }
        }
        ids.push(model.unk_id.unwrap());
    }
    ids
}

#[test]
fn encode_ids_matches_the_string_path() {
    // `xy` is an entry, but neither `x` nor `y` is: an unk run that fuses into `xy` must be
    // looked up again and come out as that entry. `é` has byte-fallback tokens for only one of
    // its two bytes, so it falls through to `unk`; `ü` has both.
    let vocab = vec![
        ("<unk>".to_string(), 0.0),
        ("a".to_string(), -2.0),
        ("b".to_string(), -2.5),
        ("ab".to_string(), -3.0),
        ("abc".to_string(), -4.0),
        ("c".to_string(), -2.0),
        ("xy".to_string(), -40.0),
        ("<0xC3>".to_string(), -1.0),
        ("<0xBC>".to_string(), -1.0),
        ("東".to_string(), -5.0),
        ("東京".to_string(), -6.0),
        // Duplicate entry: whichever id the store keeps, both paths must agree.
        ("c".to_string(), -1.0),
    ];
    let inputs = [
        "",
        "a",
        "abc",
        "abcab",
        "xy",
        "axyb",
        "xyxy",
        "zz",
        "é",
        "ü",
        "aéüb",
        "東京京東",
        "q東z京",
        "🙂🙂a",
    ];
    for byte_fallback in [false, true] {
        for fuse_unk in [false, true] {
            let mut model = Unigram::from(vocab.clone(), Some(0), byte_fallback).unwrap();
            model.set_fuse_unk(fuse_unk);
            for input in inputs {
                let mut scratch = Tokenize::init_scratch(&model);
                assert_eq!(
                    pipeline_ids(&model, input, &mut scratch),
                    legacy_ids(&model, input),
                    "{input:?} byte_fallback={byte_fallback} fuse_unk={fuse_unk}"
                );
            }
        }
    }
}

#[test]
fn encode_ids_reports_a_missing_unk_like_the_string_path() {
    let model = Unigram::from(abcd_vocab(), None, false).unwrap();
    let mut scratch = Tokenize::init_scratch(&model);
    let mut output = vec![];
    assert!(Tokenize::tokenize(&model, "zz", &mut scratch, &mut output).is_err());
    assert!(model.encode("zz").is_err());
}

/// `tokenize_spans` hashes the next words ahead and keeps their keys in a ring. Over random
/// chunks (shorter and longer than the lookahead, with empty spans, repeats, unknown characters
/// and a cache small enough to evict), every word must come out as a cold `tokenize` makes it.
#[test]
fn tokenize_spans_matches_cold_word_by_word() {
    use crate::pipeline::{PreTokens, Span};
    use crate::utils::word_cache::WordCache;
    use rand::{RngExt, SeedableRng};
    let pieces = [
        ("<unk>", 0.0),
        ("ab", 0.0),
        ("cd", -0.1),
        ("abc", -0.2),
        ("a", -0.3),
        ("b", -0.4),
        ("c", -0.5),
        ("d", -0.6),
        ("abcdabcd", 20.0),
        ("qr", -0.5),
    ]
    .map(|(piece, score)| (piece.to_string(), score))
    .to_vec();
    let model = Unigram::from(pieces, Some(0), false).unwrap();
    let mut scratch = Tokenize::init_scratch(&model);
    // 16 slots: the windows overlap and evict, so hits, misses and stale slots all happen.
    scratch.word_cache = WordCache::new(16);
    let alphabet = ['a', 'b', 'c', 'd', 'q', 'r', 'x', '東'];
    let mut rng = rand::rngs::StdRng::seed_from_u64(29);
    for _ in 0..4000 {
        let count = rng.random_range(0..13);
        let mut chunk = String::new();
        let mut spans = vec![];
        for _ in 0..count {
            if rng.random_bool(0.5) {
                chunk.push(' ');
            }
            let start = chunk.len() as u32;
            // Short words repeat often; up to 10 characters reaches the hashed (long) keys.
            for _ in 0..rng.random_range(0..11) {
                chunk.push(alphabet[rng.random_range(0..alphabet.len())]);
            }
            spans.push(Span::new(start, chunk.len() as u32));
        }
        let pre_tokens = PreTokens::checked(&chunk, &spans);

        let mut output = vec![];
        Tokenize::tokenize_spans(&model, pre_tokens, &mut scratch, &mut output).unwrap();

        let mut expected = vec![];
        for (_, word) in pre_tokens.iter() {
            let mut cold = Tokenize::init_scratch(&model);
            Tokenize::tokenize(&model, word, &mut cold, &mut expected).unwrap();
        }
        let ids =
            |tokens: &[crate::pipeline::Token]| tokens.iter().map(|t| t.id()).collect::<Vec<_>>();
        assert_eq!(ids(&output), ids(&expected), "{chunk:?}");
    }
}
