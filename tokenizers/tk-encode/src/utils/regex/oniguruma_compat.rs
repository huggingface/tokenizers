//! Oniguruma's word characters class.
//!
//! Oniguruma and fancy-regex have slightly different definitions for \w character class
//! This module exposes utils to replace \w and related classes with character classes that
//! fancy-regex can read, and makes fancy-regex behave the same way as Oniguruma.
//!
//! Only useful when converting legacy, 1.0 tokenizer.json files to the new format to preserve parity with
//! previous versions of tokenizers.

/// Oniguruma's `\w` outside a character class, spelled for fancy-regex.
///
/// It adds six characters that fancy-regex's `\w` leaves out: `²`, `³`, `¹`, `¼`, `½`, `¾`.
/// It removes the zero-width non-joiner (U+200C) and the zero-width joiner (U+200D).
const WORD: &str = r"[\w\x{B2}\x{B3}\x{B9}\x{BC}-\x{BE}&&[^\x{200C}\x{200D}]]";
/// Inverted [`WORD`]
const NOT_WORD: &str = r"[^\w\x{B2}\x{B3}\x{B9}\x{BC}-\x{BE}&&[^\x{200C}\x{200D}]]";

/// Oniguruma's `\w` inside a character class, for example `[\w-]`.
///
/// Removes the zero-width non-joiner (U+200C) and the zero-width joiner (U+200D).
const WORD_IN_CLASS: &str = r"[\w&&[^\x{200C}\x{200D}]]";
/// Inverted [`WORD_IN_CLASS`]
const NOT_WORD_IN_CLASS: &str = r"[^\w&&[^\x{200C}\x{200D}]]";

/// Rewrites `\w`, `\W`, `\b` and `\B` so fancy-regex matches Oniguruma.
pub(super) fn rewrite_word_class(pattern: &str) -> String {
    let mut rewritten = String::with_capacity(pattern.len());
    let mut chars = pattern.chars();
    let mut class_depth = 0;
    // 2 right after `[`, 1 right after `[^`, 0 once class content has started.
    let mut class_header = 0u8;
    while let Some(c) = chars.next() {
        let in_class = class_depth > 0;
        let header = class_header;
        class_header = 0;
        match c {
            '\\' => {
                match (chars.next(), in_class) {
                    (Some('w'), false) => rewritten.push_str(WORD),
                    (Some('W'), false) => rewritten.push_str(NOT_WORD),
                    (Some('w'), true) => rewritten.push_str(WORD_IN_CLASS),
                    (Some('W'), true) => rewritten.push_str(NOT_WORD_IN_CLASS),
                    // A word boundary has a word character on one side only.
                    // Inside a class, `\b` is a backspace.
                    // Note: this forces the use of fancy-regex's backtracking engine, which is way slower
                    (Some('b'), false) => rewritten
                        .push_str(&format!("(?:(?<={WORD})(?!{WORD})|(?<!{WORD})(?={WORD}))")),
                    (Some('B'), false) => rewritten
                        .push_str(&format!("(?:(?<={WORD})(?={WORD})|(?<!{WORD})(?!{WORD}))")),
                    (Some(escaped), _) => rewritten.extend([c, escaped]),
                    (None, _) => rewritten.push(c),
                }
            }
            // Classes nest, as in `[\p{L}&&[^\p{Han}]]`.
            '[' => {
                class_depth += 1;
                class_header = 2;
                rewritten.push(c);
            }
            '^' if header == 2 => {
                class_header = 1;
                rewritten.push(c);
            }
            // A `]` immediately after `[` or `[^` is a literal member, not the closing bracket.
            ']' if in_class && header == 0 => {
                class_depth -= 1;
                rewritten.push(c);
            }
            c => rewritten.push(c),
        }
    }
    rewritten
}

#[cfg(test)]
mod tests {
    use crate::utils::SysRegex;
    use crate::{RegexPattern, RegexSyntax};

    fn spans(pattern: &str, syntax: RegexSyntax, text: &str) -> Vec<(usize, usize)> {
        let regex = SysRegex::new(&RegexPattern::new(pattern.to_string(), syntax)).unwrap();
        regex.find_iter(text).map(Result::unwrap).collect()
    }

    #[test]
    fn oniguruma_syntax_reads_word_characters_as_oniguruma() {
        // Bytes: `a` 0, `½` 1..3, `b` 3, zero-width joiner 4..7, `c` 7.
        let text = "a½b\u{200D}c";
        let cases: [(&str, &[(usize, usize)]); 6] = [
            (r"\w+", &[(0, 4), (7, 8)]),
            (r"\W+", &[(4, 7)]),
            (r"[\w]+", &[(0, 1), (3, 4), (7, 8)]),
            (r"[^\w]+", &[(1, 3), (4, 7)]),
            (r"\b", &[(0, 0), (4, 4), (7, 7), (8, 8)]),
            (r"\B", &[(1, 1), (3, 3)]),
        ];
        for (pattern, expected) in cases {
            assert_eq!(
                spans(pattern, RegexSyntax::Oniguruma, text),
                expected,
                "{pattern}"
            );
        }
        // `\\w` is a backslash followed by `w`.
        assert_eq!(spans(r"\\w", RegexSyntax::Oniguruma, r"w\w"), [(1, 3)]);
        assert_eq!(
            spans(r"\w+", RegexSyntax::FancyRegex, text),
            [(0, 1), (3, 8)]
        );
    }

    #[test]
    fn leading_closing_bracket_keeps_character_class_open() {
        // In `[]\b]+`, the first `]` is a literal member of the class, so `\b` stays
        // a backspace escape inside the class instead of expanding as a word boundary.
        assert_eq!(
            spans(r"[]\b]+", RegexSyntax::Oniguruma, "a]\x08b"),
            [(1, 3)]
        );
        // Same for negated class `[^]\b]+`.
        assert_eq!(
            spans(r"[^]\b]+", RegexSyntax::Oniguruma, "a]\x08b"),
            [(0, 1), (3, 4)]
        );
        // Leading `]` followed by `\w` must still use `WORD_IN_CLASS` (excluding `½` and ZWJ).
        let text = "a½]b\u{200D}c";
        assert_eq!(
            spans(r"[]\w]+", RegexSyntax::Oniguruma, text),
            [(0, 1), (3, 5), (8, 9)]
        );
        assert_eq!(
            spans(r"[^]\w]+", RegexSyntax::Oniguruma, text),
            [(1, 3), (5, 8)]
        );
        // In `[^^]\b`, the second `^` is class content, so `]` closes the class and `\b`
        // is a word boundary outside the class (matches `a` before `\x08`, not `^` or `\x08`).
        assert_eq!(
            spans(r"[^^]\b", RegexSyntax::Oniguruma, "^a\x08 "),
            [(1, 2)]
        );
        // Nested class whose inner class begins with `[^]`: `[\w&&[^]\b]]`.
        assert_eq!(
            spans(r"[\w&&[^]\b]]+", RegexSyntax::Oniguruma, "a]\x08b"),
            [(0, 1), (3, 4)]
        );
    }
}
