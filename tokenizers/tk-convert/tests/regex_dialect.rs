//! A `"1.0"` file's regexes are read the way 0.23 read them, with Oniguruma.

use serde_json::{Value, json};
use tk_convert::{ConvertError, canonicalize_value};
use tokenizers_release::utils::SysRegex as Oniguruma;

/// The regex a `"version"` file's `Split` pattern holds after conversion.
fn converted(version: &str, pattern: &str) -> Result<String, ConvertError> {
    let mut config = json!({
        "version": version,
        "model": {"type": "WordLevel", "vocab": {"a": 0}, "unk_token": "a"},
        "pre_tokenizer": {
            "type": "Split", "pattern": {"Regex": pattern}, "behavior": "Isolated", "invert": false,
        },
    });
    canonicalize_value(&mut config)?;
    let Value::String(regex) = config["pre_tokenizer"]["pattern"]["Regex"].take() else {
        panic!("the converted Split has no regex pattern: {config}");
    };
    Ok(regex)
}

fn legacy(pattern: &str) -> String {
    converted("1.0", pattern).unwrap_or_else(|e| panic!("{pattern:?} is refused: {e}"))
}

/// Each pattern on a text where Oniguruma and fancy-regex read the original differently, or where
/// a rewrite that goes too far would: lazy `{n,m}?`, a `^` that can match at the end, the `’` case.
const CASES: &[(&str, &str)] = &[
    // A stacked interval repeats the quantified atom. ERNIE 5.5, Trinity, NeoLM.
    (r"\A\p{Nd}{1,2}(?=\p{Nd}{3}+\z)", "1234567"),
    (r"\d{1,2}+", "12345"),
    (r"\d{3}*", "1234567"),
    (r"\d{3}++", "1234567"),
    (r"\d{2}{2}", "12345"),
    (r"x\d{2}?y", "xy x12y"),
    (r"\d{1,2}?", "123"),
    // `$` and `^` match at every line. WeMM, phonon, llm-jp, sarashina.
    (r"\n$", "a\n\nb"),
    (r"\s+$", "a  \nb"),
    ("^a", "b\na"),
    ("^", "a\n"),
    ("^a*", "a\n"),
    (r"(?<!\n)^", "a\nb\n"),
    (r"(?<!\n)^", ""),
    (r"(?<!\n)^ ", " a\n b"),
    // Redundant trailing lookahead on Laguna's newline splitter.
    (r"(?:\r?\n)+(?!\r?\n)", "a\n\nb\r\n\r\nc\r\rd\n"),
    // `\w` covers `²³¹¼½¾` and not the zero-width joiner, and inside a class not `²³¹¼½¾` either.
    // robertuito, Cohere North, dictabert.
    (r"\w+", "a²b a\u{200d}b"),
    (r"\W+", "a²b a\u{200d}b"),
    (r"[\w-]+", "a²-b a\u{200d}b"),
    (r"[^\w\s]+", "a² a\u{200d}b"),
    (r"\b", "1234² a\u{200d}b"),
    (r"(\W)url(\W)", " url² "),
    (r"\d{1,3}(?=(?:\d{3})*\b)", "1234²"),
    // Case-insensitive `’` folds to itself.
    (
        "(?i: ?(?:[jtmslndcy]['’]|qu['’]|aujourd['’]hui)|['’][stmd]|['’][rv]e|['’]ll)",
        "l’homme L’HOMME aujourd’hui",
    ),
];

#[test]
fn reads_legacy_regexes_as_oniguruma_does() {
    let mut found = Vec::new();
    for (pattern, text) in CASES {
        let want: Vec<(usize, usize)> = Oniguruma::new(pattern)
            .expect("Oniguruma compiles the original")
            .find_iter(text)
            .collect();
        let translation = legacy(pattern);
        let fancy = match fancy_regex::Regex::new(&translation) {
            Ok(fancy) => fancy,
            Err(e) => {
                found.push(format!(
                    "{pattern:?} -> {translation:?}: fancy-regex refuses it: {e}"
                ));
                continue;
            }
        };
        let got: Vec<(usize, usize)> = fancy
            .find_iter(text)
            .map(|m| {
                m.map(|m| (m.start(), m.end()))
                    .expect("short texts stay below the backtrack limit")
            })
            .collect();
        if want != got {
            found.push(format!(
                "{pattern:?} -> {translation:?} on {text:?}: \
                 Oniguruma {want:?}, fancy-regex {got:?}"
            ));
        }
    }
    assert!(found.is_empty(), "{}", found.join("\n"));
}

/// A lookaround runs the whole pattern on fancy-regex's backtracking engine, which gives up on long
/// texts. phonon-31m ships about a hundred patterns like `^a`.
#[test]
fn a_line_start_before_a_character_needs_no_lookaround() {
    let text = "ba\n".repeat(400_000);
    for pattern in ["^a", r"^\s", "^[ab]", "^.", "^ab*"] {
        let regex =
            fancy_regex::Regex::new(&legacy(pattern)).expect("fancy-regex compiles the rewrite");
        let failure = regex.find_iter(&text).find_map(Result::err);
        assert!(
            failure.is_none(),
            "{pattern:?} -> {:?}: {failure:?}",
            legacy(pattern)
        );
    }
}

/// `(?<!\n)^` (llm-jp, sarashina) and `(?:\r?\n)+(?!\r?\n)` (Laguna) hit fancy-regex's backtrack
/// count limit on long plain texts (~500k chars) and its stack limit on long newline runs (~1M
/// `\n`s) if their lookarounds are kept. Rewriting them drops the lookarounds so they run on the
/// linear-time engine.
#[test]
fn rewritten_lookarounds_handle_long_documents() {
    assert_eq!(legacy(r"(?<!\n)^"), r"\A");
    assert_eq!(legacy(r"(?<!\n)^ "), r"\A ");
    assert_eq!(legacy(r"(?:\r?\n)+(?!\r?\n)"), r"(?:\r?\n)+");

    let plain = "word ".repeat(120_000);
    let newlines = "\n".repeat(1_050_000);
    for pattern in [r"(?<!\n)^", r"(?<!\n)^ ", r"(?:\r?\n)+(?!\r?\n)"] {
        let translated = legacy(pattern);
        let regex = fancy_regex::Regex::new(&translated).expect("fancy-regex compiles the rewrite");
        for text in [&plain, &newlines] {
            let failure = regex.find_iter(text).find_map(Result::err);
            assert!(
                failure.is_none(),
                "{pattern:?} -> {translated:?}: {failure:?}"
            );
        }
    }
}

#[test]
fn refuses_what_it_cannot_translate() {
    let refused = [
        // fancy-regex reads POSIX classes over ASCII only. Oniguruma reads them over Unicode.
        "[[:alpha:]]+",
        "[^[:space:]]",
        // Oniguruma folds case across lengths (`ß` matches "ss"). fancy-regex folds one character
        // at a time.
        "(?i)ss",
        "(?i:strasse)",
        "(?i)ß",
        "(?i:[ß])",
        "(?i)ᾳ",
        "(?i:αι)",
        // Oniguruma's `m` is fancy-regex's `s`, and Oniguruma has no `s`. No Hub config uses
        // either.
        "(?m)a.b",
        "(?s)a.b",
        // Extended mode turns whitespace and `#` into syntax, which this rewrite does not parse.
        "(?x) a b",
        // Oniguruma reads `a(?i)b|c` as `a(?i:b|c)`. No Hub config puts flags after the start.
        "a(?i)b|c",
        // fancy-regex reads these differently, and no Hub config uses them.
        r"a\Z",
        r"\B",
        // The rewrite wraps the atom before a stacked quantifier, and finds no atom before a `)`.
        "(?:ab){2}+",
    ];
    let accepted: Vec<String> = refused
        .iter()
        .filter_map(|pattern| {
            converted("1.0", pattern)
                .ok()
                .map(|out| format!("{pattern:?} -> {out:?}"))
        })
        .collect();
    assert!(
        accepted.is_empty(),
        "converted instead of refused:\n{}",
        accepted.join("\n")
    );
}

/// bitcannon recognises these spellings byte for byte. Any change sends them to the regex engine.
#[test]
fn keeps_every_natively_split_pattern_byte_for_byte() {
    let natives = [
        bitcannon::regexes::GPT2,
        bitcannon::regexes::CL100K,
        bitcannon::regexes::O200K,
        bitcannon::regexes::TEKKEN,
        bitcannon::regexes::KIMI_K2,
    ];
    let changed: Vec<String> = natives
        .into_iter()
        .chain(tk_encode::utils::DEEPSEEK_PATTERNS)
        .map(|pattern| (pattern, legacy(pattern)))
        .filter(|(pattern, out)| pattern != out)
        .map(|(pattern, out)| format!("{pattern:?} -> {out:?}"))
        .collect();
    assert!(changed.is_empty(), "{}", changed.join("\n"));
}

#[test]
fn reads_a_2_0_regex_in_fancy_regex_syntax() {
    for pattern in [
        r"a$",
        r"\d{3}+",
        r"\w+",
        "(?s)a.b",
        "[[:alpha:]]",
        r"(?<!\n)^",
        r"(?:\r?\n)+(?!\r?\n)",
    ] {
        assert_eq!(
            converted("2.0", pattern).expect("2.0 regexes are not checked"),
            pattern
        );
    }
}
