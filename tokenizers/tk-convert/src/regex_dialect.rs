//! Rewrites the regexes of a `"1.0"` file from Oniguruma's dialect into fancy-regex's.
//!
//! Releases up to 0.23 compiled every `Split` and `Replace` regex with Oniguruma.
//! v1 compiles them with fancy-regex, which reads a few constructs differently.
//! A `"2.0"` file is written for fancy-regex, so only `"1.0"` files go through this rewrite.
//!
//! The rewrite is a short list of text replacements, taken from the regexes Hub tokenizers ship.
//! A pattern that none of them matches is read by fancy-regex as written.
//!
//! # What changes
//!
//! - **`$`** matches at the end of every line in Oniguruma, and only at the end of the text in
//!   fancy-regex. A `$` that ends the pattern, a group or an alternative becomes `(?m:$)`.
//! - **`^`** matches at the start of every line in Oniguruma. A leading `^` becomes `(?m:^)`.
//!   A pattern that is only `^` becomes `(?:\A|(?<=\n)(?!\z))`, because `(?m:^)` also matches
//!   after a final newline.
//! - **`(?<!\n)^`** matches only at the start of the text in Oniguruma, so it becomes `\A`.
//!   Its lookbehind would send the pattern to fancy-regex's backtracking engine, which gives up on
//!   long documents.
//! - **`(?:\r?\n)+(?!\r?\n)`** becomes `(?:\r?\n)+`. A greedy run of newlines always ends where
//!   the lookahead holds, and dropping it keeps the pattern off the backtracking engine.
//! - **`\p{Nd}{3}+` and `\p{N}{1,3}+`** repeat the quantified atom in Oniguruma. fancy-regex
//!   would read `{3}+` as possessive, so they become `(?:\p{Nd}{3})+` and `(?:\p{N}{1,3})+`.
//! - **`\w`** takes `²³¹¼½¾` in Oniguruma and leaves out the zero-width joiner and non-joiner.
//!   Inside a character class, it leaves out only the joiners. `\W` and `\b` follow `\w`.
//!
//! # What stays different
//!
//! - **A leading `^` before something that can match nothing**, such as `^a*`: `(?m:^)` also
//!   matches after a final newline.
//! - **Constructs no Hub tokenizer ships**: a `^` or `$` elsewhere, other stacked quantifiers,
//!   POSIX classes, and the `m`, `s` and `x` flags.

/// Patterns replaced as a whole.
const WHOLE_PATTERNS: [(&str, &str); 2] = [
    (r"(?:\r?\n)+(?!\r?\n)", r"(?:\r?\n)+"),
    ("^", r"(?:\A|(?<=\n)(?!\z))"),
];

/// Spellings replaced wherever they occur in a pattern.
const SPELLINGS: [(&str, &str); 3] = [
    (r"(?<!\n)^", r"\A"),
    (r"\p{Nd}{3}+", r"(?:\p{Nd}{3})+"),
    (r"\p{N}{1,3}+", r"(?:\p{N}{1,3})+"),
];

const LINE_START: &str = "(?m:^)";
const LINE_END: &str = "(?m:$)";

/// Oniguruma's `\w` and `\W`, spelled for fancy-regex.
const WORD: &str = r"[\w\x{B2}\x{B3}\x{B9}\x{BC}-\x{BE}&&[^\x{200C}\x{200D}]]";
const NOT_WORD: &str = r"[^\w\x{B2}\x{B3}\x{B9}\x{BC}-\x{BE}&&[^\x{200C}\x{200D}]]";

/// Oniguruma's `\w` and `\W` inside a character class, which leave out `²³¹¼½¾` again.
const WORD_IN_CLASS: &str = r"[\w&&[^\x{200C}\x{200D}]]";
const NOT_WORD_IN_CLASS: &str = r"[^\w&&[^\x{200C}\x{200D}]]";

/// `pattern`, read as Oniguruma reads it, spelled for fancy-regex.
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
/// A character class changes their meaning: inside one, `$` is a dollar sign, `\b` a backspace,
/// and `\w` leaves out only the zero-width joiner and non-joiner.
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

/// Oniguruma's `\b`: a position between a [`WORD`] character and anything else.
fn word_boundary() -> String {
    format!("(?:(?<={WORD})(?!{WORD})|(?<!{WORD})(?={WORD}))")
}
