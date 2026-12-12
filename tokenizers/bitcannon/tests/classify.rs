//! `classify` (the vectorized dispatcher) against `classify_scalar` (the reference walk).
use bitcannon::classify::{classify, classify_scalar};

fn check(text: &[u8], what: &str) {
    let (mut a, mut b) = (vec![0u8; text.len()], vec![0u8; text.len()]);
    classify(text, &mut a);
    classify_scalar(text, &mut b);
    if let Some(i) = (0..text.len()).find(|&i| a[i] != b[i]) {
        let lo = i.saturating_sub(4);
        panic!(
            "{what}: tag differs at byte {i} ({:02x?}): classify={:#04x} scalar={:#04x}",
            &text[lo..(i + 4).min(text.len())],
            a[i],
            b[i]
        );
    }
}

/// Every scalar value, in order, then at every phase against the 64-byte chunking.
#[test]
fn every_codepoint() {
    let all: String = (0..=0x10FFFFu32).filter_map(char::from_u32).collect();
    check(all.as_bytes(), "all");
    for phase in 1..64 {
        let s: String = std::iter::repeat_n('a', phase)
            .chain(all.chars().step_by(97))
            .collect();
        check(s.as_bytes(), "phase");
    }
}

/// Mixed scripts, random lengths: what real chunks look like.
#[test]
fn mixed_scripts() {
    let pieces = [
        "the ",
        "Ünïcödé ",
        "Привет ",
        "مرحبا ",
        "שלום ",
        "नमस्ते ",
        "中文字符",
        "かなカナ",
        "한국어 ",
        "ጤና ",
        "ქართ ",
        "😀👍🏽",
        "\u{200d}",
        "x\u{301}",
        "\t\r\n",
        "123 ",
        "١٢٣",
        "_'",
        "\u{7f}\u{0}",
        "𝔘𝔫𝔦",
        "鿿龥",
        "﷽",
        "\u{feff}",
        "¼½",
        "〇",
    ];
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    for _ in 0..300 {
        let mut s = String::new();
        let n = seed % 400;
        for _ in 0..n {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            s.push_str(pieces[(seed % pieces.len() as u64) as usize]);
        }
        check(s.as_bytes(), "mixed");
    }
}
