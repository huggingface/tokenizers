use super::super::merge_multipass::merge_multipass;
use super::*;
use crate::models::bpe::{BpeConfig, Vocab};
use crate::pipeline::Tokenize;
use crate::utils::byte_level::BYTES_CHAR_LOOKUP;

// Exercise indexed paths even when constructing tiny artificial grammars.
fn raw(s: &[u8]) -> Vec<u8> {
    s.iter().map(|b| b | 0x80).collect()
}
fn spell(s: &str) -> String {
    raw(s.as_bytes())
        .iter()
        .map(|&b| BYTES_CHAR_LOOKUP[b as usize])
        .collect()
}
fn adversarial() -> BPE {
    let mut vocab: Vocab = BYTES_CHAR_LOOKUP
        .iter()
        .enumerate()
        .map(|(i, c)| (c.to_string(), i as u32))
        .collect();
    let mut merges = Vec::<(String, String)>::new();
    for (i, (a, b)) in [
        ("c", "d"),
        ("b", "cd"),
        ("a", "b"),
        ("x", "a"),
        ("a", "a"),
        ("aa", "a"),
        ("y", "x"),
    ]
    .iter()
    .copied()
    .enumerate()
    {
        vocab.insert(format!("{a}{b}"), 256 + i as u32);
        merges.push((a.into(), b.into()));
    }
    for (i, (a, b)) in merges.clone().into_iter().enumerate() {
        let (l, r) = (spell(&a), spell(&b));
        vocab.insert(format!("{l}{r}"), 400 + i as u32);
        merges.push((l, r));
    }
    // No path from the alphabet to this entry.
    vocab.insert("abc".into(), 300);
    BPE::from_config(BpeConfig {
        byte_level: true,
        vocab,
        merges,
        ignore_merges: true,
        cache_capacity: 0,
        ..Default::default()
    })
    .unwrap()
}

#[test]
fn packed_edges_distinguish_empty_slots_and_other_parents() {
    let mut model = adversarial();
    let trie = model.trie.as_mut().unwrap();
    let mut cursors = [trie.nodes.len(); 9];
    let mut used = Vec::new();
    // Different degrees start in different cursor bands. Reusing a base
    // would permit following a sibling's edge, even for a missing byte.
    trie.insert(&[(&[128, 128, 0], 1)], 2, 0x8080, &mut cursors, &mut used)
        .unwrap();
    trie.insert(
        &[(&[129, 129, 1], 2), (&[129, 129, 255], 3)],
        2,
        0x8181,
        &mut cursors,
        &mut used,
    )
    .unwrap();
    for b in 0..=255 {
        assert_eq!(
            trie.longest(&[128, 128, b]),
            if b == 0 { (3, 1) } else { (1, 128) }
        );
        assert_eq!(
            trie.longest(&[129, 129, b]),
            match b {
                1 => (3, 2),
                255 => (3, 3),
                _ => (1, 129),
            }
        );
    }
    let mut full = [Node::BASE as usize; 9];
    assert!(
        trie.insert(&[(&[130, 130, 1], 1)], 2, 0x8282, &mut full, &mut used)
            .is_none()
    );
}

#[test]
fn an_excluded_ascii_pair_rejects_the_entire_proposal_even_late() {
    let mut model = adversarial();
    let trie = model.trie.as_ref().unwrap();
    let mut out = Vec::new();
    assert!(!trie.try_merge(&model.tables, b"", &mut out));
    assert!(!trie.try_merge(&model.tables, b"aa", &mut out));
    assert!(trie.try_merge(&model.tables, "你x好".as_bytes(), &mut out));
    let text = "你好你好aabcd";
    assert!(!trie.try_merge(&model.tables, text.as_bytes(), &mut out));
    let mut tmp = Default::default();
    model.merge_word(text, &mut out, &mut tmp);
    model.trie = None;
    let mut expected = Vec::new();
    model.merge_word(text, &mut expected, &mut tmp);
    assert_eq!(expected, out);
}

#[test]
fn short_multipass_fallback_clears_a_partial_prediction() {
    let mut model = adversarial();
    let mut actual = Vec::new();
    let mut expected = Vec::new();
    let text = "你aab";
    assert!(
        !model
            .trie
            .as_ref()
            .unwrap()
            .try_merge(&model.tables, text.as_bytes(), &mut actual)
    );
    assert!(!actual.is_empty());
    let mut scratch = Default::default();
    model.merge_word(text, &mut actual, &mut scratch);
    model.trie = None;
    model.merge_word(text, &mut expected, &mut scratch);
    assert_eq!(actual, expected);
}

#[test]
fn repair_rechecks_the_previous_boundary() {
    let model = adversarial();
    let trie = model.trie.as_ref().unwrap();
    let mut proposals = Vec::new();
    let mut result = Vec::new();
    // Greedy ab | cd. b+c is absent but b+cd outranks a+b.
    trie.propose(&raw(b"abcd"), &mut proposals);
    assert!(trie.try_merge(&model.tables, &raw(b"abcd"), &mut result));
    let mut reference = Vec::new();
    merge(&model.tables, &raw(b"abcd"), &mut reference);
    assert_eq!(result, reference);
    assert_eq!(proposals.iter().map(|p| p.0).collect::<Vec<_>>(), [2, 4]);
    assert!(trie.try_merge(&model.tables, &raw(&b"abcd".repeat(16)), &mut result));
    assert_eq!(result, reference.repeat(16));
    // yx | ab passes. After repair, x + a outranks y + x.
    assert!(!trie.try_merge(&model.tables, &raw(b"yxabcd"), &mut result));
    let mut tokens = Vec::new();
    let long = "yxabcd".repeat(15);
    model
        .tokenize(long.as_str(), &mut model.init_scratch(), &mut tokens)
        .unwrap();
    assert_eq!(
        tokens.iter().map(|t| t.id()).collect::<Vec<_>>(),
        [121, 259, 257].repeat(15)
    );
    tokens.clear();
    model
        .tokenize("yxabcd", &mut model.init_scratch(), &mut tokens)
        .unwrap();
    assert_eq!(
        tokens.iter().map(|t| t.id()).collect::<Vec<_>>(),
        [121, 259, 257]
    );
}

#[test]
fn byte_spans_and_ids_match_reference_for_overlaps_and_partial_utf8() {
    let mut model = adversarial();
    let trie = model.trie.take().unwrap();

    let mut result = Vec::new();
    let mut expected = Vec::new();
    let mut queue = Default::default();
    let mut check = |s: &str| {
        let high = raw(s.as_bytes());
        merge(&model.tables, &high, &mut expected);
        if trie.try_merge(&model.tables, &high, &mut result) {
            assert_eq!(expected, result);
        }
        model.merge_word(s, &mut expected, &mut queue);
        if trie.try_merge(&model.tables, s.as_bytes(), &mut result) {
            assert_eq!(expected, result, "{s:?}");
            let mut pos = 0;
            for &id in &result {
                let bytes = model
                    .id_to_token_bytes(model.tables.unmap[id as usize])
                    .unwrap();
                assert_eq!(bytes, &s.as_bytes()[pos..pos + bytes.len()]);
                pos += bytes.len();
            }
            assert_eq!(pos, s.len());
        }
    };
    for len in 1..=7 {
        for mut k in 0..5usize.pow(len) {
            let s: String = (0..len)
                .map(|_| {
                    let b = b"abcdx"[k % 5];
                    k /= 5;
                    b as char
                })
                .collect();
            check(&s);
        }
    }
    for s in ["aa你🦀ab", "aa\0ab", "a\u{301}abcd", "aa\r\ncd", "abcabc"] {
        check(s);
    }
    check(&"yxabcd".repeat(100));
    check(&"a".repeat(1024));
}
#[test]
fn compare_every_boundary_to_full_bpe_with_nonmonotone_ranks() {
    // Every string over a,b,c up to length four, with all possible binary
    // splits and distinct random ranks. This includes repeated operands,
    // multiple producers, and newly enabled merges of higher priority.
    let mut vocab: Vocab = BYTES_CHAR_LOOKUP
        .iter()
        .enumerate()
        .map(|(i, c)| (c.to_string(), i as u32))
        .collect();
    let mut rules = Vec::new();
    let mut words = vec!["a".to_string(), "b".to_string(), "c".to_string()];
    for len in 2..=4 {
        for mut k in 0..3usize.pow(len) {
            let s: String = (0..len)
                .map(|_| {
                    let c = b"abc"[k % 3];
                    k /= 3;
                    c as char
                })
                .collect();
            vocab.insert(spell(&s), vocab.len() as u32);
            for cut in 1..s.len() {
                rules.push((spell(&s[..cut]), spell(&s[cut..])));
            }
            words.push(s);
        }
    }
    let mut seed = 243u32;
    let mut raw = Vec::new();
    let mut proposed = Vec::new();
    let mut out = Vec::new();
    for _ in 0..12 {
        for i in (1..rules.len()).rev() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            rules.swap(i, (seed as usize) % (i + 1));
        }
        let model = BPE::from_config(BpeConfig {
            byte_level: true,
            vocab: vocab.clone(),
            merges: rules.clone(),
            ..Default::default()
        })
        .unwrap();
        let trie = model.trie.as_ref().unwrap();
        for l in &words {
            for r in &words {
                let word = format!("{l}{r}");
                let bytes = &self::raw(word.as_bytes());
                if trie.try_merge(&model.tables, bytes, &mut out) {
                    merge(&model.tables, bytes, &mut raw);
                    assert_eq!(out, raw, "{word}");
                }
                trie.propose(bytes, &mut proposed);
                for i in 1..proposed.len() {
                    let begin = if i == 1 { 0 } else { proposed[i - 2].0 };
                    let (end, b) = proposed[i];
                    let a = proposed[i - 1].1;
                    merge(&model.tables, &bytes[begin..end], &mut raw);
                    for span in [end - begin, MAX_TOKEN + 1] {
                        assert_eq!(
                            trie.bounds.compatible(
                                &model.tables,
                                a,
                                b,
                                span,
                                bytes[proposed[i - 1].0]
                            ),
                            raw == [trie.bounds.symbol(a), trie.bounds.symbol(b)],
                            "{word} {i} {span}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn a_merge_past_the_trie_limit_still_invalidates_the_boundary() {
    let mut vocab: Vocab = BYTES_CHAR_LOOKUP
        .iter()
        .enumerate()
        .map(|(id, c)| (c.to_string(), id as u32))
        .collect();
    let mut merges = Vec::new();
    let mut word = spell("a");
    while word.chars().count() <= MAX_TOKEN {
        merges.push((word.clone(), word.clone()));
        word = word.repeat(2);
        vocab.insert(word.clone(), vocab.len() as u32);
    }
    let model = BPE::from_config(BpeConfig {
        vocab,
        merges,
        byte_level: true,
        ..Default::default()
    })
    .unwrap();
    let bytes = raw(&[b'a'; 2 * MAX_TOKEN]);
    let trie = model.trie.as_ref().unwrap();
    let mut out = Vec::new();
    assert!(trie.try_merge(&model.tables, &bytes[..MAX_TOKEN], &mut out));
    assert_eq!(out.len(), 1);
    assert!(!trie.try_merge(&model.tables, &bytes, &mut out));
    merge(&model.tables, &bytes, &mut out);
    assert_eq!(out.len(), 1);
}

#[test]
fn unsupported_alphabets_and_missing_bytes_use_the_original_engines() {
    let vocab: Vocab = BYTES_CHAR_LOOKUP
        .iter()
        .enumerate()
        .map(|(id, c)| (c.to_string(), id as u32))
        .collect();
    for (byte_level, complete) in [(true, true), (true, false), (false, true)] {
        let mut partial = vocab.clone();
        if !complete {
            partial.remove(&BYTES_CHAR_LOOKUP[0x81].to_string());
        }
        partial.insert(spell("ab"), 256);
        let model = BPE::from_config(BpeConfig {
            vocab: partial,
            merges: vec![(spell("a"), spell("b"))],
            byte_level,
            ..Default::default()
        })
        .unwrap();
        assert_eq!(model.trie.is_some(), byte_level && complete);
    }
}

// Work on raw bytes. A proposed boundary may bisect a Unicode character.
fn merge(tables: &BpeTables, bytes: &[u8], result: &mut Vec<u32>) {
    result.clear();
    result.extend(bytes.iter().map(|&b| tables.byte_internal[b as usize]));
    let best = result
        .windows(2)
        .map(|w| tables.get_value(&w[0], &w[1]))
        .min()
        .unwrap_or(u64::MAX);
    merge_multipass(tables, result, best);
}

fn dense_alphabet(end: u32) -> (Vocab, Vec<(String, String)>) {
    let mut vocab: Vocab = BYTES_CHAR_LOOKUP
        .iter()
        .enumerate()
        .map(|(id, c)| (c.to_string(), id as u32))
        .collect();
    let mut merges = Vec::new();
    // Enough two-byte folds to trip the cutoff if E0 counts the whole
    // bitmap block, and enough E5 folds to deliberately trip it.
    for cp in (0x400..0x500).chain(0x5000..end) {
        let mut buf = [0; 4];
        let bytes = char::from_u32(cp).unwrap().encode_utf8(&mut buf).as_bytes();
        let mut left = BYTES_CHAR_LOOKUP[bytes[0] as usize].to_string();
        for &b in &bytes[1..] {
            let right = BYTES_CHAR_LOOKUP[b as usize].to_string();
            let key = format!("{left}{right}");
            if !vocab.contains_key(&key) {
                vocab.insert(key.clone(), vocab.len() as u32);
                merges.push((left, right));
            }
            left = key;
        }
    }
    (vocab, merges)
}

#[test]
fn dense_three_byte_leads_do_not_count_shorter_encodings() {
    let (vocab, merges) = dense_alphabet(0x5100);
    let model = BPE::from_config(BpeConfig {
        vocab,
        merges,
        byte_level: true,
        ..Default::default()
    })
    .unwrap();
    let trie = model.trie.as_ref().unwrap();
    assert!(!trie.dense[0xe0]);
    assert!(trie.dense[0xe5]);
    let mut ids = Vec::new();
    assert!(!trie.try_merge(&model.tables, "\u{400}\u{401}\u{5000}".as_bytes(), &mut ids));
}

#[test]
fn a_conditional_fold_never_steals_from_ascii() {
    // A rule taking 9D also disqualifies some E5 scalars. Keep more
    // than 256 unconditional folds so we exercise the dense path.
    let (mut vocab, mut merges) = dense_alphabet(0x5200);
    // The ASCII steals outrank both steps assembling 朝. The extra
    // folds must stay out of the unconditional table and out of the trie.
    for (left, right) in [("æ", "ľ"), ("æľ", "Ŀ"), ("x", "æ"), ("Ŀ", "x")] {
        vocab.insert(format!("{left}{right}"), vocab.len() as u32);
        merges.insert(0, (left.into(), right.into()));
    }
    let model = BPE::from_config(BpeConfig {
        vocab,
        merges,
        byte_level: true,
        ..Default::default()
    })
    .unwrap();
    let fold = &model.tables.fold;
    assert_eq!(fold.get_char('朝'), NO_SYMBOL);
    let inside = fold.get_bytes("朝朝".as_bytes(), 0, 0xe6, 3);
    assert_ne!(inside, NO_SYMBOL);
    assert_eq!(fold.get_bytes("朝朝".as_bytes(), 3, 0xe6, 3), inside);
    assert_eq!(fold.get_bytes("x朝".as_bytes(), 1, 0xe6, 3), NO_SYMBOL);
    assert_eq!(fold.get_bytes("朝x".as_bytes(), 0, 0xe6, 3), NO_SYMBOL);

    // Compare the actual multipass and queue conversions to byte BPE
    // without seeding any folds, including consecutive conditional folds.
    let mut ids = Vec::new();
    let mut queue = Default::default();
    let mut reference = Vec::new();
    for left in ["", "x", "朝", "倀", "é", "🙂"] {
        for right in ["", "x", "朝", "倀", "é", "🙂"] {
            for n in 1..=5 {
                let word = format!("{left}{}{right}", "朝".repeat(n));
                model.merge_word(&word, &mut ids, &mut queue);
                merge(&model.tables, word.as_bytes(), &mut reference);
                assert_eq!(ids, reference, "{word}");
            }
        }
    }
}

#[test]
fn dense_and_indexed_runs_obey_the_same_crossing_ranks() {
    // The additional characters in the second vocabulary change routing
    // without changing the relative order of any rule used by the inputs.
    for (end, dense) in [(0x5010, false), (0x5200, true)] {
        let (mut vocab, mut merges) = dense_alphabet(end);
        let token = |s: &str| {
            s.bytes()
                .map(|b| BYTES_CHAR_LOOKUP[b as usize])
                .collect::<String>()
        };
        // Greedy 倀倁 | 倂倃 loses to 倀 | 倁倂倃. Also force an overlap
        // where forming a pair enables a higher-priority rule.
        for (x, y) in [
            ("倂", "倃"),
            ("倁", "倂倃"),
            ("倀", "倁"),
            ("倀倀", "倀"),
            ("倀", "倀"),
        ] {
            let (a, b) = (token(x), token(y));
            vocab.insert(format!("{a}{b}"), vocab.len() as u32);
            merges.push((a, b));
        }
        let model = BPE::from_config(BpeConfig {
            vocab,
            merges,
            byte_level: true,
            cache_capacity: 0,
            ..Default::default()
        })
        .unwrap();
        let trie = model.trie.as_ref().unwrap();
        assert_eq!(trie.dense[0xe5], dense);
        assert!(model.tables.any_unsafe);
        let mut ids = Vec::new();
        let mut expected = Vec::new();
        let mut queue = Default::default();
        let word = "倀倁倂倃";
        let accepted = trie.try_merge(&model.tables, word.as_bytes(), &mut ids);
        assert_eq!(accepted, !dense);
        merge(&model.tables, word.as_bytes(), &mut expected);
        if accepted {
            assert_eq!(ids, expected);
        }
        let mut check = |text: &str| {
            model.merge_word(text, &mut ids, &mut queue);
            merge(&model.tables, text.as_bytes(), &mut expected);
            assert_eq!(ids, expected, "{text}");
        };
        for mut bits in 0..4096 {
            let text: String = (0..6)
                .map(|_| {
                    let c = ['倀', '倁', '倂', '倃'][bits & 3];
                    bits >>= 2;
                    c
                })
                .collect();
            check(&text);
        }
        check(&word.repeat(64));
        check(&"倀".repeat(129));
        check(&format!("é🙂{}ab倀", word.repeat(20)));
    }
}

#[test]
fn ascii_misses_match_ranked_bpe_across_the_short_word_limit() {
    let model = adversarial();
    // Reorder a producer after a consumer. Creating "aa" now enables
    // "aa" + "a" at a better rank than another instance of "a" + "a".
    let mut config = model.to_config().unwrap();
    let pair = config
        .merges
        .iter()
        .position(|(a, b)| a == "a" && b == "a")
        .unwrap();
    let triple = config
        .merges
        .iter()
        .position(|(a, b)| a == "aa" && b == "a")
        .unwrap();
    config.merges.swap(pair, triple);
    let model = BPE::from_config(config).unwrap();
    assert!(model.trie.is_some());
    assert!(model.tables.any_unsafe);
    let (mut actual, mut expected, mut queue) = (Vec::new(), Vec::new(), Default::default());
    let mut check = |text: &str| {
        model.merge_word(text, &mut actual, &mut queue);
        merge(&model.tables, text.as_bytes(), &mut expected);
        assert_eq!(actual, expected, "{text:?}");
    };
    for n in 1..=34 {
        check(&"a".repeat(n));
        check(&format!("{}ab", "z".repeat(n)));
        check(&format!("{}a", "x".repeat(n)));
        check(&format!("{}bc", "a".repeat(n)));
    }
    for mut value in 0..5usize.pow(6) {
        let text: String = (0..6)
            .map(|_| {
                let c = b"abcdx"[value % 5] as char;
                value /= 5;
                c
            })
            .collect();
        check(&text);
    }
    for word in [
        "\0",
        "\t \r\n",
        "  aa+a^2",
        "aé",
        "中文abcd",
        "0123{}",
        "x\\frac{a}{b}",
    ] {
        check(word);
    }
}
