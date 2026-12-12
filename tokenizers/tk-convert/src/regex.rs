//! Hub regexes that fail on long documents in v1, and their replacements.
//!
//! A lookaround makes fancy-regex run the whole pattern on its backtracking engine. That engine
//! gives up after a fixed number of steps, so a document of a few hundred thousand characters
//! fails to encode or decode. Oniguruma, which releases up to 0.23 used, has no such limit.
//!
//! Each pattern in [`REPLACEMENTS`] matches the same spans in Oniguruma as its replacement, which
//! has no lookaround. tk-convert swaps them when it upgrades a `"1.0"` file.

/// `(pattern, replacement)`, for patterns that real tokenizers ship.
const REPLACEMENTS: [(&str, &str); 4] = [
    // In Oniguruma `^` matches after every newline, so `(?<!\n)^` only matches at the start of the
    // text. llm-jp's normalizer and decoder, sarashina1-13b's decoder.
    (r"(?<!\n)^", r"\A"),
    (r"(?<!\n)^ ", r"\A "),
    (r"(?<!\n)^ +", r"\A +"),
    // A greedy run of `\r?\n` never stops before another `\r?\n`, so the lookahead always holds.
    // Laguna's pre-tokenizer.
    (r"(?:\r?\n)+(?!\r?\n)", r"(?:\r?\n)+"),
];

/// The replacement for `pattern`, if it has one.
pub(crate) fn rewrite_regex_pattern(pattern: &str) -> Option<&'static str> {
    for (original, replacement) in REPLACEMENTS {
        if pattern == original {
            return Some(replacement);
        }
    }
    None
}
