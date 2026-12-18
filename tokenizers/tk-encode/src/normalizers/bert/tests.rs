use super::*;
use crate::normalizers::utils::lowercases_to_self;
use unicode_categories::UnicodeCategories;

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
/// Clean-text removes `\x07` before NFD runs, so NFD sees two adjacent spacing marks
/// (`Mc`, which strip-accents keeps) and puts them in canonical order: ccc 216 before 226.
/// A run split at the removed byte would keep them in input order.
#[test]
fn removed_control_does_not_split_nfd_reordering() {
    let n = BertNormalizer::default();
    let out = pipeline::Normalize::normalize(&n, "x\u{1D16D}\x07\u{1D165}y").unwrap();
    assert_eq!(out, "x\u{1D165}\u{1D16D}y");
}

#[test]
fn unchanged_input_is_borrowed() {
    let n = BertNormalizer::default();
    // Greek and hiragana with no case, marks or decompositions to change
    for input in [
        "",
        "lowercase ascii, 123!",
        "\u{3b1}\u{3b2} \u{3072}\u{3089}",
    ] {
        let out = pipeline::Normalize::normalize(&n, input).unwrap();
        assert!(matches!(out, Cow::Borrowed(_)), "{input:?}");
    }
}

fn all_normalizers() -> Vec<BertNormalizer> {
    let mut normalizers = vec![];
    for bits in 0..16u8 {
        for strip in [None, Some(false), Some(true)] {
            normalizers.push(BertNormalizer::new(
                bits & 1 != 0,
                bits & 2 != 0,
                strip,
                bits & 4 != 0,
            ));
        }
    }
    normalizers
}

/// The ASCII shortcuts against the general char-by-char path, on every byte
#[test]
fn ascii_shortcuts_match_char_by_char() {
    for n in all_normalizers() {
        for b in 0..0x80u8 {
            let c = char::from(b).to_string();
            let mut expected = String::new();
            n.push_char_by_char(&c, &mut expected);
            assert_eq!(n.is_unchanged_ascii(b), expected == c, "{b:#x} {n:?}");
            if n.is_bulk_ascii(b) {
                let mapped = char::from(n.normalize_ascii_byte(b)).to_string();
                assert_eq!(mapped, expected, "{b:#x} {n:?}");
            }
        }
        assert!(!n.is_unchanged_ascii(0x80) && !n.is_bulk_ascii(0x80));
    }
}

/// The fast paths of `normalize` against the char-by-char chain over the whole input, on
/// random strings with long ASCII stretches, controls, marks, decomposable chars and CJK
#[test]
fn normalize_matches_char_by_char() {
    use crate::pipeline::Normalize as _;

    let pool: Vec<char> = "abcxyz019 .,!ABZ\t\n\r\x07\x7f\u{0}\u{e9}\u{301}\u{308}\u{327}\u{3b1}\u{3b2}\u{1D165}\u{1D16D}\u{4e2d}\u{fffd}\u{200b}\u{c5}\u{212b}\u{3072}"
        .chars()
        .collect();
    let mut x: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    let normalizers = all_normalizers();
    for _ in 0..20_000 {
        let mut s = String::new();
        for _ in 0..=next() % 4 {
            for _ in 0..next() % 40 {
                s.push(char::from(b'a' + (next() % 26) as u8));
            }
            for _ in 0..next() % 4 {
                s.push(pool[(next() % pool.len() as u64) as usize]);
            }
        }
        for n in &normalizers {
            let mut expected = String::new();
            n.push_char_by_char(&s, &mut expected);
            let normalized = n.normalize(&s).unwrap();
            assert_eq!(normalized, expected, "{s:?} {n:?}");
            assert_eq!(
                matches!(normalized, Cow::Borrowed(_)),
                expected == s,
                "{s:?} {n:?}"
            );
        }
    }
}

#[test]
fn may_be_other_covers_is_other() {
    for c in (0..=char::MAX as u32).filter_map(char::from_u32) {
        assert!(
            predicates::may_be_other(c) || !c.is_other(),
            "U+{:04X}",
            c as u32
        );
    }
}

#[test]
fn is_combining_mark_covers_mark_nonspacing() {
    for c in (0..=char::MAX as u32).filter_map(char::from_u32) {
        assert_eq!(
            predicates::is_mark_nonspacing(c),
            c.is_mark_nonspacing(),
            "U+{:04X}",
            c as u32
        );
    }
}

#[test]
fn lowercase_changes_matches_to_lowercase() {
    for c in (0..=char::MAX as u32).filter_map(char::from_u32) {
        assert_eq!(
            predicates::lowercase_changes(c),
            !lowercases_to_self(c),
            "U+{:04X}",
            c as u32
        );
    }
}

#[test]
fn pipeline_bert_sweep_digest() {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut feed = |bytes: &[u8]| {
        for b in bytes {
            hash ^= u64::from(*b);
            hash = hash.wrapping_mul(0x100_0000_01b3);
        }
    };
    for &clean_text in &[true, false] {
        for &handle_chinese_chars in &[true, false] {
            for &strip_accents in &[None, Some(true), Some(false)] {
                for &lowercase in &[true, false] {
                    let n = BertNormalizer::new(
                        clean_text,
                        handle_chinese_chars,
                        strip_accents,
                        lowercase,
                    );
                    for input in INPUTS {
                        let out = pipeline::Normalize::normalize(&n, input).unwrap();
                        feed(format!("{n:?}").as_bytes());
                        feed(&[0x01]);
                        feed(out.as_bytes());
                        feed(&[0x02]);
                    }
                }
            }
        }
    }
    assert_eq!(
        hash, 0x9cde_0fd5_9e74_731d,
        "sweep digest moved: {hash:#018x}"
    );
}
