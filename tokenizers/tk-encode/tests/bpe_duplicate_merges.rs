use std::collections::BTreeMap;

use tk_encode::models::bpe::{BPE, BpeConfig, Vocab};
use tk_encode::pipeline::{EncodeOptions, Model, PostProcessor, PreTokenizer, Tokenizer};
use tk_encode::vocab::AddedVocabulary;

#[test]
fn duplicate_merge_pair_keeps_earliest_rank() {
    let vocab: Vocab = [("a", 0u32), ("b", 1), ("c", 2), ("ab", 3), ("bc", 4)]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();

    // ("a", "b") appears at rank 0 and again at rank 2.
    // The earliest occurrence (rank 0) must win over ("b", "c") at rank 1,
    // so "abc" encodes as ["ab", "c"] -> [3, 2], not ["a", "bc"] -> [0, 4].
    let mut config = BpeConfig::default();
    config.vocab = vocab;
    config.merges = vec![
        ("a".to_string(), "b".to_string()),
        ("b".to_string(), "c".to_string()),
        ("a".to_string(), "b".to_string()),
    ];
    let bpe = BPE::from_config(config).unwrap();
    let tokenizer = Tokenizer::from_parts(
        AddedVocabulary::new(),
        Vec::new(),
        None,
        PreTokenizer::None,
        Model::BPE(bpe),
        PostProcessor::default(),
        None,
        BTreeMap::new(),
        None,
        None,
    );

    let enc = tokenizer
        .encode("abc", &EncodeOptions::no_specials())
        .wait()
        .unwrap();
    assert_eq!(enc[0].ids(), [3, 2]);
}
