use std::borrow::Cow;

use icu_normalizer::DecomposingNormalizerBorrowed;
use icu_normalizer::properties::CanonicalCombiningClassMapBorrowed;
use unicode_categories::UnicodeCategories;

use super::*;
use crate::normalizers::utils::lowercases_to_self;
use crate::pipeline::Normalize as _;

/// BERT normalization as specified, one step at a time over the whole input
fn reference(n: &BertNormalizer, text: &str) -> String {
    let cleaned = text.chars().filter_map(|c| match c {
        _ if !n.clean_text => Some(c),
        '\0' | '\u{fffd}' => None,
        _ if predicates::is_control(c) => None,
        _ if predicates::is_whitespace(c) => Some(' '),
        _ => Some(c),
    });
    let padded = cleaned.flat_map(|c| {
        let space = (n.handle_chinese_chars && predicates::is_chinese_char(c)).then_some(' ');
        space.into_iter().chain([c]).chain(space)
    });
    let stripped: String = if n.strip_accents.unwrap_or(n.lowercase) {
        let nfd = DecomposingNormalizerBorrowed::new_nfd();
        nfd.normalize_iter(padded)
            .filter(|c| !c.is_mark_nonspacing())
            .collect()
    } else {
        padded.collect()
    };
    if n.lowercase {
        stripped.chars().flat_map(char::to_lowercase).collect()
    } else {
        stripped
    }
}

/// The 24 configs, in the order of the sweep digest
fn all_normalizers() -> impl Iterator<Item = BertNormalizer> {
    let strip = [None, Some(true), Some(false)];
    (0..24).map(move |i| BertNormalizer::new(i < 12, i / 6 % 2 == 0, strip[i / 2 % 3], i % 2 == 0))
}

/// `normalize` gives the reference's output in every config, borrowed exactly when unchanged
fn assert_matches_reference(input: &str) {
    for n in all_normalizers() {
        let expected = reference(&n, input);
        let normalized = n.normalize(input).unwrap();
        assert_eq!(normalized, expected, "{input:?} {n:?}");
        let borrowed = matches!(normalized, Cow::Borrowed(_));
        assert_eq!(borrowed, expected == input, "{input:?} {n:?}");
    }
}

const TRICKY: &[&str] = &[
    // Clean-text removes `\x07`, so NFD puts the marks around it in canonical order.
    "x\u{1D16D}\x07\u{1D165}y",
    // `が` decomposes to `か` and a mark of class 8, which a later mark of class 6 moves past.
    "\u{304C}\u{16FF0}x",
    "\u{304C}\x07\u{16FF0}",
    "\u{30D1}\u{334}\u{301}",
    "lowercase ascii, 123! в начале было слово, и слово было у бога. αβ ひら",
    "aaaaaaaaaaaaaaaяébbbbbbbbbbbbbbbbbbbb",
    "line\r\nnext\r\n\ttab\u{b}\u{c}\u{85}end\u{a0}nbsp\u{202f}\u{3000}\u{2028}",
    "“Curly” ‘quotes’ — dashes… «guillemets» ½ × ＦＵＬＬ，０１",
    "한국어 텍스트, 각 글자. Tiếng Việt: Nguyễn Ẩn. Ελληνικά: Άλφα, ΐ, ᾈ, Σίσυφος",
    "עִבְרִית, العَرَبِيَّة, हिन्दी, ไทย",
    "日本語、ガギグ、パピプ、ヴ。中文：「你好」㐀䶿鿿\u{f900}\u{2f800}\u{20000}",
    "zero\u{200b}width\u{200d}\u{feff}\u{ad}soft\u{202e}bidi\u{e000}\u{fffd}",
];

/// The reference on curated text, on every char a fast path may take between marks that NFD
/// reorders or drops, at every lane of a chunk, and on random text
#[test]
fn normalize_matches_reference() {
    TRICKY
        .iter()
        .chain(INPUTS)
        .for_each(|s| assert_matches_reference(s));

    let n = BertNormalizer::default();
    let chars = ('\u{80}'..'\u{800}')
        .chain('\u{800}'..'\u{1000}')
        .chain('\u{1E00}'..='\u{1FFF}')
        .chain('\u{3000}'..='\u{30FF}')
        .chain('\u{FB1D}'..='\u{FB4F}')
        .chain(
            ('\u{1000}'..=char::MAX)
                .filter(|&c| n.clean(c) != Some(c))
                .step_by(7),
        );
    for c in chars {
        for prefix in ["", "e\u{301}", "\x07", "\u{4e2d}"] {
            for suffix in [
                "",
                "\u{327}",
                "\u{1D16D}\u{1D165}",
                "\x07\u{1D165}",
                "\u{ad}\u{301}",
            ] {
                assert_matches_reference(&format!("{prefix}{c}{suffix}"));
            }
        }
    }

    for c in '\u{80}'..'\u{800}' {
        for pad in 0..17 {
            assert_matches_reference(&format!("{}{c}ЯБББББББББ{c}", "a".repeat(pad)));
        }
    }
    // A walk of `unchanged_len` must not end between two non-starters that NFD reorders.
    for k in 0..80 {
        assert_matches_reference(&format!("a{}\u{1D16D}\u{1D165}", "\u{e01}".repeat(k)));
    }

    let runs: Vec<char> = "abc .αωяклאتابيʃéÀçłАИЯΑΣΩ中文㐀かがヴーｱﾞ、「」０ａ…“"
        .chars()
        .collect();
    let other: Vec<char> = "AZ019\t\n\r\x07\x7f\0\u{a0}\u{ad}\u{200b}\u{3000}\u{feff}\u{301}\u{308}\u{327}\u{345}\u{5b8}\u{64e}\u{941}\u{903}\u{e48}\u{3099}\u{1D165}\u{1D16D}\u{16ff0}\u{212b}\u{2126}\u{344}йЙΆΐᾷאּآ«ÉßİıŉſヴệẠ각\u{1100}\u{1161}\u{FB30}\u{958}ǅ\u{f900}\u{20000}"
        .chars()
        .collect();
    let mut x: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut next = |n: usize| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x as usize % n
    };
    for _ in 0..20_000 {
        let mut s = String::new();
        for _ in 0..=next(4) {
            for _ in 0..next(40) {
                s.push(runs[next(runs.len())]);
            }
            for _ in 0..next(5) {
                s.push(other[next(other.len())]);
            }
        }
        assert_matches_reference(&s);
    }
}

/// The hand-written byte tests and code point ranges, against what they stand for
#[test]
fn tables_match_definitions() {
    for n in all_normalizers() {
        let cleaned = n.push_cleaned("\x07a", &mut String::new());
        assert!(cleaned == if n.clean_text { "a" } else { "\x07a" });
        for b in 0..0x80u8 {
            let c = char::from(b).to_string();
            let expected = reference(&n, &c);
            assert_eq!(n.is_unchanged_ascii(b), expected == c, "{b:#x} {n:?}");
            if n.is_bulk_ascii(b) {
                assert_eq!(char::from(n.normalize_ascii_byte(b)).to_string(), expected);
            }
        }
    }
    let ccc = CanonicalCombiningClassMapBorrowed::new();
    let nfd = DecomposingNormalizerBorrowed::new_nfd();
    let cleaner = BertNormalizer::default();
    let in_ranges = |ranges: &[(u16, u16)], c: char| {
        ranges
            .iter()
            .any(|&(lo, hi)| (lo..=hi).contains(&(c as u16)))
    };
    for c in '\0'..=char::MAX {
        let utf8 = c.to_string();
        let bytes = utf8.as_bytes();
        let at = |i: usize| bytes.get(i).copied().unwrap_or(0);
        let unchanged = nfd.normalize(&utf8) == utf8;
        let removed = c == '\0' || c == '\u{fffd}' || predicates::is_control(c);
        assert!(predicates::clean_text_removes(c) == removed, "{c:?}");
        assert!(
            cleaner.clean(c) == Some(c) || predicates::may_start_cleaned(at(0)),
            "{c:?}"
        );
        let mn = c.is_mark_nonspacing();
        assert!(predicates::is_mark_nonspacing(c) == mn, "{c:?}");
        assert!(predicates::may_be_mark(c) || ccc.get_u8(c) == 0, "{c:?}");
        assert!(!predicates::is_dropped_mark(c) || mn && unchanged, "{c:?}");
        assert!(
            predicates::lowercase_changes(c) != lowercases_to_self(c),
            "{c:?}"
        );
        let starts_run = scan::starts_run::<true>([at(0), at(1), at(2)], &|b| b.is_ascii());
        assert!(!starts_run || predicates::may_start_run(at(0)), "{c:?}");
        let latin_len = latin::push_latin(bytes, cleaner.latin_map(), &mut String::new());
        assert!(
            (latin_len == 2) == ('\u{C0}'..='\u{17F}').contains(&c),
            "{c:?}"
        );
        if c.len_utf8() == 2 {
            let kept = in_ranges(&predicates::KEPT_2BYTE, c);
            let cap = in_ranges(&predicates::CAPS_2BYTE, c);
            let kept_len = scan::leading_kept_len::<false>(bytes, |_| false).0;
            let bulk_len = scan::leading_kept_len::<true>(bytes, |_| false).0;
            assert!(
                (kept_len == 2) == kept && (bulk_len == 2) == kept | cap,
                "{c:?}"
            );
            if kept | cap {
                assert!(ccc.get_u8(c) == 0 && unchanged, "{c:?}");
                assert!(predicates::is_cap_in_bulk(at(0), at(1)) == cap, "{c:?}");
                let lower = char::from_u32(c as u32 + 0x20 * u32::from(cap)).unwrap();
                let mut pushed = bytes.to_vec();
                caps::lowercase_caps(bytes, &mut pushed);
                assert!(pushed == lower.to_string().as_bytes(), "{c:?}");
                assert!(c.to_lowercase().eq([lower]), "{c:?}");
            }
        }
        for n in all_normalizers().filter(|n| n.strips_accents()) {
            let table = &other::STRIPPED[usize::from(n.lowercase)];
            if let Some(out) = other::stripped(table, c) {
                assert!(
                    reference(&n, &utf8) == out.iter().flatten().collect::<String>(),
                    "{c:?}"
                );
            }
        }
        let cjk = c.len_utf8() == 3 && in_ranges(&predicates::CJK_3BYTE, c);
        assert!((cjk::leading_cjk_len(bytes) == 3) == cjk, "{c:?}");
        if cjk {
            let bytes = bytes.try_into().unwrap();
            assert!(ccc.get_u8(c) == 0, "{c:?}");
            assert!(
                predicates::is_ideograph(bytes) == predicates::is_chinese_char(c),
                "{c:?}"
            );
            assert!(predicates::is_voiced_kana(bytes) != unchanged, "{c:?}");
        }
    }
}

const INPUTS: &[&str] = &[
    "Héllo World",
    "中文字",
    "a中b文c",
    "  spaced  ",
    "abc",
    "",
    "\tTab\n\r",
    "MiXeD Café",
    "e\u{0301}",        // already-NFD combining acute
    "\u{fb01}ligature", // NFKC ligature (unchanged by NFD)
    "null\0here",
    "repl\u{fffd}char",
    "ctrl\u{0007}char",
    "ǅ",        // titlecase, lowercases to multi-mapping
    "İstanbul", // dotted capital I: lowercases to 2 chars
    "straße",
];

/// The 24-config x 16-input sweep this used to run against the legacy `NormalizedString`
/// normalizer, pinned as one FNV-1a digest over every `(config, output)` pair instead of 384
/// literals. The value was captured from the legacy oracle's own output on the commit that
/// removed it, so it still encodes exactly what the two implementations agreed on.
///
/// If this fires, print the pairs in the loop below and diff them to find the cell that moved.
#[test]
fn pipeline_bert_sweep_digest() {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for n in all_normalizers() {
        for input in INPUTS {
            let out = n.normalize(input).unwrap();
            for bytes in [
                format!("{n:?}").as_bytes(),
                &[0x01],
                out.as_bytes(),
                &[0x02],
            ] {
                for &b in bytes {
                    hash ^= u64::from(b);
                    hash = hash.wrapping_mul(0x100_0000_01b3);
                }
            }
        }
    }
    assert_eq!(
        hash, 0x9cde_0fd5_9e74_731d,
        "sweep digest moved: {hash:#018x}"
    );
}
