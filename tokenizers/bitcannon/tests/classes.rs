//! Differential test for the class-run family: the bitstream `ClassSplit` against the scalar
//! FSM it replaced. Truncating the corpus at every char boundary walks every construct through
//! every block phase, which is the only thing that exercises the cross-block carries.

use bitcannon::classify::{ClassMask, Tag, classify};
use bitcannon::{ClassSplit, Scratch, Span, Splitter};

/// The scalar class-run FSM, verbatim from `classes.rs` before the bitstream port.
fn reference(
    text: &str,
    tags: &[Tag],
    dropm: ClassMask,
    isolatem: ClassMask,
    keepa: ClassMask,
) -> Vec<Span> {
    let n = text.len();
    let run_end = |mut i: usize, m: ClassMask, invert: bool| {
        while i < n {
            let t = tags[i];
            if !t.is_cont() && (t.in_mask(m) == invert) {
                break;
            }
            i += 1;
        }
        i
    };
    let all_named = dropm | isolatem | keepa;
    let (mut i, mut out) = (0usize, Vec::new());
    while i < n {
        let t = tags[i];
        if t.is_cont() {
            i += 1;
        } else if t.in_mask(dropm) {
            i = run_end(i, dropm, false);
        } else if t.in_mask(isolatem) {
            let s = i;
            let ch = text[i..].chars().next().unwrap();
            i += ch.len_utf8();
            out.push(Span::new(s as u32, i as u32));
        } else {
            let s = i;
            i = if t.in_mask(keepa) {
                run_end(i, keepa, false)
            } else {
                run_end(i, all_named, true)
            };
            out.push(Span::new(s as u32, i as u32));
        }
    }
    out
}

fn check(
    name: &str,
    mode: ClassSplit,
    dropm: ClassMask,
    isolatem: ClassMask,
    keepa: ClassMask,
    text: &str,
) {
    let mut tags = vec![Tag::CONT; text.len()];
    classify(text, &mut tags);
    let want = reference(text, &tags, dropm, isolatem, keepa);
    let mut scratch = Scratch::new();
    let got = mode.split(text, &mut scratch);
    assert_eq!(got, &want[..], "{name} {mode:?} len={}", text.len());
}

/// Every live instantiation across `tk-encode`'s pre-tokenizers.
fn all_combos(name: &str, t: &str) {
    let none = ClassMask::NONE;
    check(
        name,
        ClassSplit::WhitespaceSplit,
        ClassMask::WS,
        none,
        none,
        t,
    );
    check(
        name,
        ClassSplit::Punctuation { isolated: true },
        none,
        ClassMask::PUNCT,
        none,
        t,
    );
    check(
        name,
        ClassSplit::Punctuation { isolated: false },
        ClassMask::PUNCT,
        none,
        none,
        t,
    );
    check(
        name,
        ClassSplit::Digits { individual: false },
        none,
        none,
        ClassMask::NUMERIC,
        t,
    );
    check(
        name,
        ClassSplit::Digits { individual: true },
        none,
        ClassMask::NUMERIC,
        none,
        t,
    );
    check(
        name,
        ClassSplit::Whitespace,
        ClassMask::WS,
        none,
        ClassMask::WORD,
        t,
    );
    check(
        name,
        ClassSplit::Bert,
        ClassMask::WS,
        ClassMask::PUNCT,
        none,
        t,
    );
}

/// Mixed enough that every branch is live, and long enough to span several blocks.
const MIXED: &str = "Hello, world! 42 items — naïve café 3.14\tX\r\n\n  ¡Hola!  \
     日本語テスト、句読点。 Ⅻ ½ ٣٤٥ देवनागरी ｆｕｌｌ width 007 a_b-c'd \
     tabs\t\tand   spaces, ends with digits 12345";

#[test]
fn block_phase_sweep() {
    let s = MIXED;
    for (i, _) in s.char_indices().chain(std::iter::once((s.len(), ' '))) {
        all_combos("MIXED", &s[..i]);
    }
}

#[test]
fn corpora() {
    let dir = std::path::Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../tokbench/data/fixtures"
    ));
    let Ok(entries) = std::fs::read_dir(dir) else {
        eprintln!("skip: no fixtures at {}", dir.display());
        return;
    };
    let mut files: Vec<_> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "txt"))
        .collect();
    files.sort();
    assert!(!files.is_empty(), "fixture dir exists but has no .txt");
    for p in &files {
        let Ok(s) = std::fs::read_to_string(p) else {
            continue;
        };
        let name = p.file_name().unwrap().to_string_lossy().to_string();
        // a few lengths, each cut to a char boundary
        for frac in [1usize, 3, 17, 4096] {
            let want = (s.len() / frac).min(1 << 20);
            let end = (0..=want)
                .rev()
                .find(|&i| s.is_char_boundary(i))
                .unwrap_or(0);
            all_combos(&name, &s[..end]);
        }
    }
    eprintln!("{} corpora x 4 lengths x 7 combos ok", files.len());
}
