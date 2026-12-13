//! Byte-exactness gate for the bitstream splitters. Oracle = oniguruma, composed exactly as HF
//! applies it (deepseek is a `Sequence` of three Isolated splits, not one regex).
//!
//! - The SWEEP is the point. A bitstream program is only interesting where a rule straddles the
//!   64-byte grid: `starts[bi-1] |= patch`, the `anl` retraction, every `pb`/`nb` edge peek. Slicing
//!   the corpus at every char boundary walks every construct through every block phase, and the
//!   oracle re-runs on the same slice so the expectation is never hand-written.
//! - `find_iter` is the Isolated split only because these regexes match the whole input with no
//!   gaps; deepseek's three passes do leave gaps, hence `split_iso`.
#![cfg(not(target_arch = "wasm32"))]

use bitcannon::Span;
use bitcannon::classify::classify;
use bitcannon::regexes::{
    CL100K, DEEPSEEK_BIG as DS_BIG, DEEPSEEK_CJK as DS_CJK, DEEPSEEK_NUM as DS_NUM, GPT2, KIMI_K2,
    O200K, QWEN4, TEKKEN,
};
use onig::Regex;

const CORPUS: &str = "The quick brown fox. Don't 12345 numbers, \u{00BD}\u{00B2}\u{00BC} \u{2168}! \
     café × naïve — Привет, наука! Ελλάδα 中文分词。ひらがな カタカナ 한글 مرحبا العربية \
     नरेंद्र मोदी x_y a1b2c3 e-mail@host.com 😀👍 hello  world\ttabs\nnewlines   end ";

const EDGE: &str = "IT'S O'Brien can't 'quoted' l'été rock'n'roll\r\n\
     0 42 999 1000 1234567 v1.2.3 3.14159 1,000,000 \
     https://host/a/b?c=1&d=2 path/to//file /\r\n/ ///x \
     CamelCase XMLHttpRequest ĲSSELMEER ǅAMBO ŀl a\u{0301}b \
     日本語1234テスト ½3¼ \u{2168}42\u{2169} #tag @user $9.99 100% \
     end\n\n\nlines\r\n\r\n  \t  trailing   ";

/// Code points new in Unicode 17, which onig (Unicode 16) still classifies as `\p{Cn}` (unassigned category):
/// one per general category they were assigned, each against a space, a letter, a digit and punctuation
/// (See issue #2557: ` \u{1FAEA}`).
const UNICODE_17: &str = " \u{1FAEA} \u{1FAEA}\u{1FAEA}a \u{088F}a\u{088F}1 x\u{1ACF}! \u{20C1}9 \u{2B96}. \
     \u{A7CE}\u{A7CF}b \u{A7F1} \u{10ED0}\u{10ED0} \u{11B61}c 4\u{11DE0}5 \u{16FF4}\u{1CEF0}?\r\n\
     \u{1FAEA}\n \u{088F}  \u{1ACF}";

/// A bitstream splitter, normalised to one shape (`starts` + `flag` + `later` scratch; only the
/// o200k family reads `later`, and deepseek ignores `flag` too).
type Split = fn(&[u8], &[u8], &mut [u64], &mut [u64], &mut [u64], &mut [Span]) -> usize;

fn bs_deepseek(
    t: &[u8],
    g: &[u8],
    s: &mut [u64],
    _f: &mut [u64],
    _l: &mut [u64],
    o: &mut [Span],
) -> usize {
    bitcannon::bitcannon_deepseek(t, g, s, o)
}
fn bs_byte_level(
    t: &[u8],
    g: &[u8],
    s: &mut [u64],
    f: &mut [u64],
    _l: &mut [u64],
    o: &mut [Span],
) -> usize {
    bitcannon::bitcannon_byte_level(t, g, s, f, o)
}
fn bs_cl100k(
    t: &[u8],
    g: &[u8],
    s: &mut [u64],
    f: &mut [u64],
    _l: &mut [u64],
    o: &mut [Span],
) -> usize {
    bitcannon::bitcannon_cl100k(t, g, s, f, o)
}
fn bs_qwen(
    t: &[u8],
    g: &[u8],
    s: &mut [u64],
    f: &mut [u64],
    _l: &mut [u64],
    o: &mut [Span],
) -> usize {
    bitcannon::bitcannon_qwen(t, g, s, f, o)
}
fn bs_qwen4(
    t: &[u8],
    g: &[u8],
    s: &mut [u64],
    f: &mut [u64],
    _l: &mut [u64],
    o: &mut [Span],
) -> usize {
    bitcannon::bitcannon_qwen4(t, g, s, f, o)
}
fn bs_o200k(
    t: &[u8],
    g: &[u8],
    s: &mut [u64],
    f: &mut [u64],
    _l: &mut [u64],
    o: &mut [Span],
) -> usize {
    bitcannon::bitcannon_o200k(t, g, s, f, _l, o)
}
fn bs_tekken(
    t: &[u8],
    g: &[u8],
    s: &mut [u64],
    f: &mut [u64],
    _l: &mut [u64],
    o: &mut [Span],
) -> usize {
    bitcannon::bitcannon_tekken(t, g, s, f, _l, o)
}
fn bs_kimi(
    t: &[u8],
    g: &[u8],
    s: &mut [u64],
    f: &mut [u64],
    _l: &mut [u64],
    o: &mut [Span],
) -> usize {
    bitcannon::bitcannon_kimi(t, g, s, f, _l, o)
}

fn spans(f: Split, s: &str) -> Vec<Span> {
    if s.is_empty() {
        return Vec::new();
    }
    let b = s.as_bytes();
    let mut tags = vec![0u8; b.len()];
    classify(b, &mut tags);
    let nblk = b.len().div_ceil(64);
    let (mut starts, mut flag) = (vec![0u64; nblk], vec![0u64; nblk]);
    let mut later = vec![0u64; 2 * nblk];
    let mut out = vec![Span::default(); b.len() + 1];
    let k = f(b, &tags, &mut starts, &mut flag, &mut later, &mut out);
    out.truncate(k);
    out
}

fn onig_spans(re: &Regex, s: &str) -> Vec<Span> {
    re.find_iter(s)
        .map(|(a, b)| Span::new(a as u32, b as u32))
        .collect()
}

/// One Isolated split of `text[s..e]`: gaps + matches, absolute offsets.
fn split_iso(text: &str, s: usize, e: usize, re: &Regex, out: &mut Vec<(usize, usize)>) {
    let sub = &text[s..e];
    let mut prev = 0usize;
    for (ms, me) in re.find_iter(sub) {
        if ms > prev {
            out.push((s + prev, s + ms));
        }
        out.push((s + ms, s + me));
        prev = me;
    }
    if prev < sub.len() {
        out.push((s + prev, e));
    }
}

fn deepseek_ref(text: &str) -> Vec<Span> {
    let (rn, rc, rb) = (
        Regex::new(DS_NUM).unwrap(),
        Regex::new(DS_CJK).unwrap(),
        Regex::new(DS_BIG).unwrap(),
    );
    let mut a = Vec::new();
    split_iso(text, 0, text.len(), &rn, &mut a);
    let mut b = Vec::new();
    for (s, e) in a {
        split_iso(text, s, e, &rc, &mut b);
    }
    let mut c = Vec::new();
    for (s, e) in b {
        split_iso(text, s, e, &rb, &mut c);
    }
    c.into_iter()
        .map(|(s, e)| Span::new(s as u32, e as u32))
        .collect()
}

/// The oracle for a grammar, over an arbitrary slice.
enum Oracle {
    Whole(Regex),
    DeepSeek,
}

impl Oracle {
    fn spans(&self, s: &str) -> Vec<Span> {
        match self {
            Oracle::Whole(re) => onig_spans(re, s),
            Oracle::DeepSeek => deepseek_ref(s),
        }
    }
}

fn long_corpus() -> String {
    let mut s = String::new();
    while s.len() < 4096 {
        s.push_str(CORPUS);
        s.push_str(EDGE);
        s.push_str(UNICODE_17);
    }
    s
}

/// Both corpora whole, then the block-phase sweep: every char-boundary prefix and suffix of a
/// >4 KB text, so each rule crosses a block edge in every alignment.
fn check(name: &str, f: Split, oracle: &Oracle) {
    for text in [CORPUS, EDGE, UNICODE_17] {
        assert_eq!(spans(f, text), oracle.spans(text), "{name}: whole {text:?}");
    }

    let long = long_corpus();
    let mut checked = 0usize;

    // suffixes: shifts the whole text across the grid
    for off in 0..512.min(long.len()) {
        if !long.is_char_boundary(off) {
            continue;
        }
        let sub = &long[off..];
        assert_eq!(spans(f, sub), oracle.spans(sub), "{name}: suffix off={off}");
        checked += 1;
    }
    // prefixes: exercises the last-block / EOF rules (`\s+(?!\S)` vs plain `\s+`) in every phase
    for end in (long.len().saturating_sub(512))..=long.len() {
        if !long.is_char_boundary(end) {
            continue;
        }
        let sub = &long[..end];
        assert_eq!(spans(f, sub), oracle.spans(sub), "{name}: prefix end={end}");
        checked += 1;
    }
    assert!(checked > 500, "{name}: sweep too small ({checked})");
}

/// Deterministic pseudo-random text from a weighted alphabet — always valid UTF-8 by construction.
/// Aimed at the carry logic: long digit runs, whitespace/newline runs and apostrophes next to
/// letters are what the `\p{N}{1,3}` grouping, the `\s*[\r\n]+` fill and the contraction escape
/// disagree about.
fn fuzz_texts(n: usize) -> Vec<String> {
    const ALPHA: &[&str] = &[
        "a",
        "b",
        "z",
        "A",
        "Q",
        "é",
        "ß",
        "Ĳ",
        "0",
        "1",
        "9",
        " ",
        "  ",
        "\n",
        "\r\n",
        "\t",
        "'",
        "'s",
        "'ll",
        ".",
        "!",
        "/",
        "#",
        "_",
        "中",
        "文",
        "ひ",
        "カ",
        "한",
        "م",
        "😀",
        "\u{0301}",
        "\u{200D}",
        "½",
        "\u{2168}",
        "ſ",
        "⺀",
        "〇",
        "\u{16FE2}",
        "\u{16FE3}",
        "\u{16FF0}",
        "\u{16FF1}",
    ];
    let mut st = 0x243F_6A88_85A3_08D3u64;
    let mut next = move || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        st
    };
    (0..n)
        .map(|_| {
            let len = 1 + (next() % 300) as usize;
            (0..len)
                .map(|_| ALPHA[(next() % ALPHA.len() as u64) as usize])
                .collect()
        })
        .collect()
}

fn check_fuzz(name: &str, f: Split, oracle: &Oracle) {
    for (i, t) in fuzz_texts(4000).iter().enumerate() {
        assert_eq!(spans(f, t), oracle.spans(t), "{name}: fuzz #{i} {t:?}");
    }
}

#[test]
fn byte_level_parity() {
    let o = Oracle::Whole(Regex::new(GPT2).unwrap());
    check("byte_level", bs_byte_level, &o);
    check_fuzz("byte_level", bs_byte_level, &o);
}

#[test]
fn cl100k_parity() {
    let o = Oracle::Whole(Regex::new(CL100K).unwrap());
    check("cl100k", bs_cl100k, &o);
    check_fuzz("cl100k", bs_cl100k, &o);
}

/// Qwen2 / Qwen3: cl100k with a bare `\p{N}`.
#[test]
fn qwen_parity() {
    let qwen = CL100K.replace(r"\p{N}{1,3}", r"\p{N}");
    let o = Oracle::Whole(Regex::new(&qwen).unwrap());
    check("qwen", bs_qwen, &o);
    check_fuzz("qwen", bs_qwen, &o);
}

/// Combining marks wherever Qwen4's `[\p{L}\p{M}]+` and `[^\s\p{L}\p{M}\p{N}]+` can disagree with
/// Qwen2's: a mark opening a run, after a space, a digit, punctuation, a newline, an apostrophe
/// literal; a lone mark; mark runs; ZWJ/ZWNJ (`\p{Cf}`, not marks) and an Other_Alphabetic symbol
/// (`\p{So}`); Indic and Hebrew text, where marks are everywhere.
const MARKS: &str = "\u{0301} \u{0301}a a\u{0301}\u{0308}b 1\u{0301}2 !\u{0301}x !!\u{0301}x \
     .\u{0301}\u{0301} \n\u{0301}\r\n\u{0301}a \u{0301}\u{0302}\u{0303} it's\u{0301} 's\u{0301}t \
     a\u{200D}b \u{200C}\u{0301} \u{24B6}\u{0301}a e\u{20DD} \u{20DD}! \
     नरेंद्र मोदी हिन्दी்  தமிழ் ক্ষ שָׁלוֹם 🇫🇷 👍🏽 \u{0301}";

/// Qwen3.5 / Qwen4: Qwen with `\p{M}` in the letter run.
#[test]
fn qwen4_parity() {
    let o = Oracle::Whole(Regex::new(QWEN4).unwrap());
    assert_eq!(spans(bs_qwen4, MARKS), o.spans(MARKS), "qwen4: marks");
    for off in 0..MARKS.len() {
        if MARKS.is_char_boundary(off) {
            let sub = &MARKS[off..];
            assert_eq!(spans(bs_qwen4, sub), o.spans(sub), "qwen4: marks off={off}");
        }
    }
    check("qwen4", bs_qwen4, &o);
    check_fuzz("qwen4", bs_qwen4, &o);
}

#[test]
fn deepseek_parity() {
    check("deepseek", bs_deepseek, &Oracle::DeepSeek);
    check_fuzz("deepseek", bs_deepseek, &Oracle::DeepSeek);
}

/// o200k_base / GPT-4o — and byte-for-byte the regex Llama-4, gpt-oss and MiniMax-M2 ship, so this
/// one test covers four families.
#[test]
fn o200k_parity() {
    let o = Oracle::Whole(Regex::new(O200K).unwrap());
    check("o200k", bs_o200k, &o);
    check_fuzz("o200k", bs_o200k, &o);
}

#[test]
fn tekken_parity() {
    let o = Oracle::Whole(Regex::new(TEKKEN).unwrap());
    check("tekken", bs_tekken, &o);
    check_fuzz("tekken", bs_tekken, &o);
}

#[test]
fn kimi_han_category_parity() {
    let re = Regex::new(KIMI_K2).unwrap();
    let cases = [" ⺀", " !⺀", "1〇", "2〇〇", "\u{16FE2}a", "a\u{16FF0}"];
    let expected = [
        vec![" ⺀"],
        vec![" !⺀"],
        vec!["1〇"],
        vec!["2〇〇"],
        vec!["\u{16FE2}", "a"],
        vec!["a", "\u{16FF0}"],
    ];
    let mut actual = Vec::new();
    for (text, expected) in cases.into_iter().zip(expected) {
        let oracle: Vec<_> = onig_spans(&re, text)
            .iter()
            .map(|s| &text[s.start as usize..s.end as usize])
            .collect();
        assert_eq!(oracle, expected, "oracle: {text:?}");
        let tokens: Vec<_> = spans(bs_kimi, text)
            .iter()
            .map(|s| &text[s.start as usize..s.end as usize])
            .collect();
        actual.push((tokens, expected));
    }
    assert!(actual.iter().all(|(got, want)| got == want), "{actual:?}");
    for phase in 0..64 {
        for tail in [
            "⺀中a",
            "1〇中",
            "12〇〇中",
            "123〇中",
            "!⺀中",
            "⺀!中",
            "\u{16FE2}a",
            "a\u{16FF0}",
            "\u{16FE3}ABC",
            "\u{16FF1}a",
            "\u{0301}A⺀",
            "a'ſ⺀",
            "A'ſ1〇",
            " \u{16FF0}A",
            "\n  !〇's",
            "a\r\n〇123",
        ] {
            let text = format!("{}{tail}", "x".repeat(phase));
            assert_eq!(
                spans(bs_kimi, &text),
                onig_spans(&re, &text),
                "{phase}: {tail:?}"
            );
        }
    }
}

#[test]
fn kimi_parity() {
    let o = Oracle::Whole(Regex::new(KIMI_K2).unwrap());
    check("kimi", bs_kimi, &o);
    check_fuzz("kimi", bs_kimi, &o);
}

/// Negative control: the gate above only means something if it can fail. gpt2 and cl100k disagree
/// on plenty (`\p{N}{1,3}`, the `[\r\n]*` tail, the non-space `?` prefix), so crossing them must
/// blow up — if this ever passes, `check` has stopped comparing anything.
#[test]
#[should_panic(expected = "negative-control")]
fn harness_discriminates() {
    check(
        "negative-control",
        bs_byte_level,
        &Oracle::Whole(Regex::new(CL100K).unwrap()),
    );
}

/// Every tag agrees with onig on the Unicode property it stands for, over the whole code space.
#[test]
fn classifier_matches_onig_categories() {
    use bitcannon::classify::Atom::*;

    let chars: Vec<char> = (0..=0x10FFFFu32).filter_map(char::from_u32).collect();
    let text: String = chars.iter().collect();
    let mut tags = vec![0u8; text.len()];
    classify(text.as_bytes(), &mut tags);

    // (oracle property, "is this tag in it?")
    type Tagged = fn(u8) -> bool;
    let classes: [(&str, Tagged); 10] = [
        // `NumericOther` too: a digit newer than onig's Unicode is still `char::is_numeric`.
        (r"\p{Cn}", |t| t == Control as u8 || t == NumericOther as u8),
        (r"\p{L}", |t| t & 0x0F == Letter as u8),
        // o200k / tekken / kimi read the case refinement of `Letter`
        (r"[\p{Lu}\p{Lt}]", |t| t == UpperLetter as u8),
        (r"\p{Ll}", |t| t == LowerLetter as u8),
        (r"[\p{Lm}\p{Lo}]", |t| {
            t == Letter as u8 || t == HanLetter as u8
        }),
        // kimi's `[\p{Han}]+`
        (r"\p{Han}", |t| t & 0xF0 == 0x30),
        (r"\p{N}", |t| matches!(t & 0x0F, 1 | 2)), // NumWord | NumOther
        (r"\p{M}", |t| t == Mark as u8 || t == HanMark as u8),
        (r"[\p{P}\p{S}]", |t| {
            t == AlphaSymMark as u8 || matches!(t & 0x0F, 7..=10) // Connector..=SymOther
        }),
        (r"\s", |t| matches!(t & 0x0F, 3..=5)), // Newline | Space | WsOther
    ];
    let mut bad = Vec::new();
    for (prop, tagged) in classes {
        let re = Regex::new(&format!(r"\A{prop}\z")).unwrap();
        let cn = prop == r"\p{Cn}";
        for (&c, (i, _)) in chars.iter().zip(text.char_indices()) {
            let oracle = re.is_match(c.encode_utf8(&mut [0; 4]));
            // `Control` is also Cc/Cf/Co/Cs, so for `\p{Cn}` only "oracle unassigned ⇒ Control" holds.
            let ok = if cn {
                !oracle || tagged(tags[i])
            } else {
                oracle == tagged(tags[i])
            };
            if !ok {
                bad.push(format!(
                    "U+{:04X} {prop} oracle={oracle} tag={:#04x}",
                    c as u32, tags[i]
                ));
            }
        }
    }
    assert!(
        bad.is_empty(),
        "{} mismatches, first: {:#?}",
        bad.len(),
        &bad[..bad.len().min(20)]
    );
}

/// The Digits pre-tokenizer splits on `mask::NUMERIC`, which stands for `char::is_numeric`.
/// `char::is_numeric` follows the Unicode version of the toolchain, so a new rustc can leave the tables stale.
#[test]
fn numeric_mask_matches_std_is_numeric() {
    use bitcannon::classify::{in_mask, mask};

    let chars: Vec<char> = (0..=0x10FFFFu32).filter_map(char::from_u32).collect();
    let text: String = chars.iter().collect();
    let mut tags = vec![0u8; text.len()];
    classify(text.as_bytes(), &mut tags);

    let mut bad = Vec::new();
    for (&c, (i, _)) in chars.iter().zip(text.char_indices()) {
        if in_mask(tags[i], mask::NUMERIC) != c.is_numeric() {
            bad.push(format!("U+{:04X} tag={:#04x}", c as u32, tags[i]));
        }
    }
    assert!(
        bad.is_empty(),
        "{} code points disagree with std (Unicode {:?}). Regenerate the tables with `cargo run -p bitmap_gen`. First: {:#?}",
        bad.len(),
        char::UNICODE_VERSION,
        &bad[..bad.len().min(20)]
    );
}
