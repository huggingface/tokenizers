//! Rewrites the regexes of a `"1.0"` file from Oniguruma's dialect into fancy-regex's.
//!
//! # Why
//!
//! A `Split` or `Replace` regex decides where a tokenizer cuts the text before its model sees it.
//! Releases up to 0.23 compiled these regexes with the Oniguruma engine, so every `"1.0"` file on
//! the Hub was written and trained against Oniguruma's reading. v1 compiles them with fancy-regex,
//! which reads a few constructs differently. Read as written, such a pattern cuts the text in
//! other places, and the tokenizer returns different token ids than it did in 0.23.
//!
//! A `"2.0"` file is written for fancy-regex, so only `"1.0"` files go through this rewrite.
//!
//! # How
//!
//! The rewrite is a short list of text replacements, taken from the regexes Hub tokenizers ship.
//! A pattern that none of them matches is read by fancy-regex as written.
//!
//! Two of the rewrites are about speed, not meaning. fancy-regex hands a pattern without
//! lookarounds to the `regex` crate, which runs in linear time. A pattern with a lookaround runs on
//! fancy-regex's own backtracking engine instead, which gives up after a million backtracking
//! steps. On a long document, that limit turns into an encoding error.
//!
//! # What changes
//!
//! - **`$`** matches at the end of every line in Oniguruma, and only at the end of the text in
//!   fancy-regex. A `$` that ends the pattern, a group or an alternative becomes `(?m:$)`, the
//!   per-line `$` in fancy-regex.
//! - **`^`** matches at the start of every line in Oniguruma. A leading `^` becomes `(?m:^)`.
//!   A pattern that is only `^` becomes `(?:\A|(?<=\n)(?!\z))`. `(?m:^)` would also match after
//!   a newline that ends the text, where Oniguruma's `^` does not.
//! - **`(?<!\n)^`** matches only at the start of the text in Oniguruma, because every other line
//!   start follows a `\n`. It becomes `\A`, which drops the lookbehind.
//! - **`(?:\r?\n)+(?!\r?\n)`** becomes `(?:\r?\n)+`, which drops the lookahead. A greedy run of
//!   newlines only stops where no newline follows, so the lookahead never rejects a match.
//! - **`\p{Nd}{3}+` and `\p{N}{1,3}+`** mean "one or more groups of three digits" in Oniguruma.
//!   fancy-regex reads `{3}+` as a possessive `{3}`, so they become `(?:\p{Nd}{3})+` and
//!   `(?:\p{N}{1,3})+`.
//! - **`\w`** is the set of word characters. Oniguruma's set differs from fancy-regex's by eight
//!   code points, listed at [`WORD`]. `\W` and `\b` are defined from `\w`, so they change too.
//!
//! # What stays different
//!
//! - **A leading `^` before something that can match nothing**, such as `^a*`: `(?m:^)` also
//!   matches after a newline that ends the text.
//! - **Constructs no Hub tokenizer ships**: a `^` or `$` elsewhere, other stacked quantifiers,
//!   POSIX classes, and the `m`, `s` and `x` flags.

/// Patterns replaced as a whole.
const WHOLE_PATTERNS: [(&str, &str); 2] = [
    // Laguna's newline splitter.
    (r"(?:\r?\n)+(?!\r?\n)", r"(?:\r?\n)+"),
    ("^", r"(?:\A|(?<=\n)(?!\z))"),
];

/// Spellings replaced wherever they occur in a pattern.
const SPELLINGS: [(&str, &str); 3] = [
    // llm-jp and sarashina.
    (r"(?<!\n)^", r"\A"),
    // ERNIE 5.5 and Trinity group digits from the right with this one.
    (r"\p{Nd}{3}+", r"(?:\p{Nd}{3})+"),
    // NeoLM.
    (r"\p{N}{1,3}+", r"(?:\p{N}{1,3})+"),
];

const LINE_START: &str = "(?m:^)";
const LINE_END: &str = "(?m:$)";

/// Oniguruma's `\w`, spelled for fancy-regex.
///
/// Oniguruma's `\w` takes six characters that fancy-regex's leaves out:
/// - `²` (U+00B2), `³` (U+00B3) and `¹` (U+00B9), the superscript digits of Latin-1;
/// - `¼` (U+00BC), `½` (U+00BD) and `¾` (U+00BE), the fractions of Latin-1.
///
/// It also leaves out two characters that fancy-regex's takes: the zero-width non-joiner (U+200C)
/// and the zero-width joiner (U+200D). Persian and Indic text uses them inside words, and emoji
/// sequences such as 👩‍💻 use the joiner.
///
/// `[A&&[^B]]` is a class intersection: the characters of `A` that are not in `B`.
const WORD: &str = r"[\w\x{B2}\x{B3}\x{B9}\x{BC}-\x{BE}&&[^\x{200C}\x{200D}]]";
/// Oniguruma's `\W`: every character that is not in [`WORD`].
const NOT_WORD: &str = r"[^\w\x{B2}\x{B3}\x{B9}\x{BC}-\x{BE}&&[^\x{200C}\x{200D}]]";

/// Oniguruma's `\w` inside a character class, such as `[\w-]`.
///
/// There, Oniguruma leaves out the two joiners but does not add the six Latin-1 characters of
/// [`WORD`].
const WORD_IN_CLASS: &str = r"[\w&&[^\x{200C}\x{200D}]]";
/// Oniguruma's `\W` inside a character class: every character that is not in [`WORD_IN_CLASS`].
const NOT_WORD_IN_CLASS: &str = r"[^\w&&[^\x{200C}\x{200D}]]";

/// `pattern`, read as Oniguruma reads it, spelled for fancy-regex.
///
/// For example, WeMM's `\n$` becomes `\n(?m:$)`, and ERNIE's `\A\p{Nd}{1,2}(?=\p{Nd}{3}+\z)`
/// becomes `\A\p{Nd}{1,2}(?=(?:\p{Nd}{3})+\z)`.
pub(crate) fn oniguruma_to_fancy(pattern: &str) -> String {
    for (oniguruma, fancy) in WHOLE_PATTERNS {
        if pattern == oniguruma {
            return fancy.to_string();
        }
    }
    let mut fancy = pattern.to_string();
    for (oniguruma, replacement) in SPELLINGS {
        fancy = fancy.replace(oniguruma, replacement);
    }
    if let Some(rest) = fancy.strip_prefix('^') {
        fancy = format!("{LINE_START}{rest}");
    }
    translate_word_classes_and_line_ends(&fancy)
}

/// `pattern` with `\w`, `\W`, `\b` and every `$` that ends the pattern, a group or an alternative
/// written for fancy-regex.
///
/// The scan skips escaped characters and tracks whether it is inside a character class, because
/// a class changes what these mean. Inside one, `$` is a dollar sign, `\b` a backspace, and `\w`
/// is [`WORD_IN_CLASS`].
fn translate_word_classes_and_line_ends(pattern: &str) -> String {
    let mut fancy = String::with_capacity(pattern.len());
    let mut chars = pattern.chars().peekable();
    let mut class_depth = 0;
    while let Some(c) = chars.next() {
        let in_class = class_depth > 0;
        match c {
            '\\' => {
                let Some(escaped) = chars.next() else {
                    fancy.push(c);
                    break;
                };
                match (escaped, in_class) {
                    ('w', false) => fancy.push_str(WORD),
                    ('W', false) => fancy.push_str(NOT_WORD),
                    ('b', false) => fancy.push_str(&word_boundary()),
                    ('w', true) => fancy.push_str(WORD_IN_CLASS),
                    ('W', true) => fancy.push_str(NOT_WORD_IN_CLASS),
                    _ => {
                        fancy.push(c);
                        fancy.push(escaped);
                    }
                }
            }
            // Classes nest, as in Kimi K2's `[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]`.
            '[' => {
                class_depth += 1;
                fancy.push(c);
            }
            ']' if in_class => {
                class_depth -= 1;
                fancy.push(c);
            }
            '$' if !in_class && matches!(chars.peek(), None | Some(')' | '|')) => {
                fancy.push_str(LINE_END);
            }
            c => fancy.push(c),
        }
    }
    fancy
}

/// Oniguruma's `\b`: a position with a [`WORD`] character on one side only.
///
/// The text's start and end count as non-word sides.
fn word_boundary() -> String {
    format!("(?:(?<={WORD})(?!{WORD})|(?<!{WORD})(?={WORD}))")
}
