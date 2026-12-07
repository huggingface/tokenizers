//! Rewrites the regexes of a `"1.0"` file from Oniguruma's dialect into fancy-regex's.
//!
//! Releases up to 0.23 compiled every `Split` and `Replace` regex with Oniguruma, in its Ruby
//! syntax. v1 compiles them with fancy-regex, which reads a few constructs differently.
//! A `"2.0"` file is written for fancy-regex, so only `"1.0"` files go through this rewrite.
//!
//! The rewrite covers the constructs that Hub tokenizers use, and refuses the others that the two
//! engines read differently. It cuts the pattern into [`Piece`]s, then writes each piece out in
//! fancy-regex's spelling.
//!
//! # What changes
//!
//! - **A stacked quantifier** such as `\p{Nd}{3}+` repeats the quantified atom in Oniguruma. It
//!   becomes `(?:\p{Nd}{3})+`, because fancy-regex would read `{3}+` as possessive.
//! - **`^` and `$`** match at every line in Oniguruma, and only at the ends of the text in
//!   fancy-regex. `$` becomes `(?m:$)`. `^` becomes `(?m:^)` before a character. Elsewhere it
//!   needs a lookaround, because `(?m:^)` also matches after a final newline.
//! - **`(?<!\n)^`** is Oniguruma's idiom for start of text only, since `^` matches after every
//!   `\n`. It becomes `\A`, avoiding a lookbehind that would send the pattern to fancy-regex's
//!   backtracking engine and fail on long documents.
//! - **`(?:\r?\n)+(?!\r?\n)`** becomes `(?:\r?\n)+`: because `\r?\n` is prefix-free and `+` is
//!   greedy, the trailing lookahead is always satisfied at the end of a match, and dropping it
//!   keeps the pattern off fancy-regex's backtracking engine.
//! - **`\w`** covers six more characters in Oniguruma (`²³¹¼½¾`) and two fewer (the zero-width
//!   joiner and non-joiner). Inside a class it leaves out the six again. `\W` and `\b` follow.
//!
//! # What is refused
//!
//! - POSIX classes such as `[[:alpha:]]`, which fancy-regex reads over ASCII only.
//! - The `m`, `s` and `x` flags, and inline flags such as `(?i)` after the start of the pattern.
//! - `\B` and `\Z`.
//! - A stacked quantifier on a group, such as `(?:ab){2}+`.
//! - Ignoring case on a pattern with a non-ASCII letter or a letter pair such as "ss". Oniguruma
//!   matches some of those against a different number of characters: `ß` against "ss".
//!
//! Every other construct reads the same in both engines, or fancy-regex refuses to compile it.

use crate::convert::ConvertError;

/// Oniguruma's `\w` and `\W`, spelled for fancy-regex.
const WORD: &str = r"[\w\x{B2}\x{B3}\x{B9}\x{BC}-\x{BE}&&[^\x{200C}\x{200D}]]";
const NOT_WORD: &str = r"[^\w\x{B2}\x{B3}\x{B9}\x{BC}-\x{BE}&&[^\x{200C}\x{200D}]]";

/// Inside a class, Oniguruma's `\w` leaves out `²³¹¼½¾` again.
const WORD_IN_CLASS: &str = r"[\w&&[^\x{200C}\x{200D}]]";
const NOT_WORD_IN_CLASS: &str = r"[^\w&&[^\x{200C}\x{200D}]]";

const LINE_START: &str = r"(?:\A|(?<=\n)(?!\z))";
const LINE_START_BEFORE_A_CHARACTER: &str = "(?m:^)";
const LINE_END: &str = "(?m:$)";
const NEWLINE_RUN_WITH_REDUNDANT_LOOKAHEAD: &str = r"(?:\r?\n)+(?!\r?\n)";
const NEWLINE_RUN: &str = r"(?:\r?\n)+";

/// The escapes that match one character.
const CHARACTER_ESCAPES: [char; 12] = ['d', 'D', 's', 'S', 'w', 'W', 'h', 'H', 'p', 'P', 'x', 'u'];

/// The ASCII letter pairs that Oniguruma matches against one character when case is ignored.
const LETTER_PAIRS_FOLDED_INTO_ONE: [&str; 5] = ["ss", "st", "ff", "fi", "fl"];

/// Why a pattern cannot be rewritten: the construct it uses.
type Refusal = &'static str;

/// `pattern`, read as Oniguruma reads it, spelled for fancy-regex.
pub(crate) fn oniguruma_to_fancy(pattern: &str) -> Result<String, ConvertError> {
    translate(pattern).map_err(|construct| ConvertError::UntranslatableRegex {
        pattern: pattern.to_string(),
        construct,
    })
}

fn translate(pattern: &str) -> Result<String, Refusal> {
    if pattern == NEWLINE_RUN_WITH_REDUNDANT_LOOKAHEAD {
        return Ok(NEWLINE_RUN.to_string());
    }
    let ignores_case = check_flags(pattern)?;
    let pieces = cut_into_pieces(pattern);
    if ignores_case {
        refuse_case_folds(pattern, &pieces)?;
    }
    let mut fancy = String::with_capacity(pattern.len());
    let mut i = 0;
    while i < pieces.len() {
        // In Oniguruma, `^` matches at every line, so `(?<!\n)^` only matches at the start of
        // the text (`\A`). Rewriting it to `\A` keeps the pattern off fancy-regex's backtracking
        // engine, which otherwise fails on long documents.
        if starts_with_not_after_newline_line_start(&pieces[i..]) {
            fancy.push_str(r"\A");
            i += 6;
            continue;
        }
        pieces[i].write(pieces.get(i + 1), &mut fancy)?;
        i += 1;
    }
    Ok(fancy)
}

/// Whether `pieces` starts with `(?<!\n)^` (a negative lookbehind for `\n` followed by bare `^`).
fn starts_with_not_after_newline_line_start(pieces: &[Piece]) -> bool {
    let [open, lt, bang, nl, close, caret, ..] = pieces else {
        return false;
    };
    open.text == "("
        && open.quantifiers.as_slice() == ["?"]
        && lt.text == "<"
        && lt.quantifiers.is_empty()
        && bang.text == "!"
        && bang.quantifiers.is_empty()
        && nl.text == r"\n"
        && nl.quantifiers.is_empty()
        && close.text == ")"
        && close.quantifiers.is_empty()
        && caret.text == "^"
        && caret.quantifiers.is_empty()
}

/// Whether the pattern ignores case. Refuses the flags this rewrite does not translate.
fn check_flags(pattern: &str) -> Result<bool, Refusal> {
    let mut ignores_case = false;
    for (at, _) in pattern.match_indices("(?") {
        let after = &pattern[at + 2..];
        let flags_len = after
            .find(|c: char| !matches!(c, 'i' | 'm' | 's' | 'x' | '-'))
            .unwrap_or(after.len());
        let (flags, tail) = after.split_at(flags_len);
        if !tail.starts_with([':', ')']) || pattern[..at].ends_with('\\') {
            continue;
        }
        if flags.contains(['m', 's', 'x']) {
            return Err("the m, s or x flag");
        }
        // Oniguruma turns `(?i)` into a group that swallows the alternatives after it.
        if tail.starts_with(')') && at > 0 {
            return Err("inline flags after the start of the pattern");
        }
        let (turned_on, _) = flags.split_once('-').unwrap_or((flags, ""));
        if turned_on.contains('i') {
            ignores_case = true;
        }
    }
    Ok(ignores_case)
}

/// Refuses what Oniguruma matches against a different number of characters when case is ignored:
/// a non-ASCII letter (`ß` against "ss"), or two letters in a row ("ss" against `ß`).
fn refuse_case_folds(pattern: &str, pieces: &[Piece]) -> Result<(), Refusal> {
    const REFUSAL: Refusal =
        "a non-ASCII letter or a letter pair such as \"ss\" while case is ignored";
    for c in pattern.chars() {
        if !c.is_ascii() && c.is_alphabetic() {
            return Err(REFUSAL);
        }
    }
    for pair in pieces.windows(2) {
        let letters = format!("{}{}", pair[0].text, pair[1].text).to_ascii_lowercase();
        if LETTER_PAIRS_FOLDED_INTO_ONE.contains(&letters.as_str()) {
            return Err(REFUSAL);
        }
    }
    Ok(())
}

/// An escape, a class or one character, and the quantifiers after it.
struct Piece<'p> {
    text: &'p str,
    quantifiers: Vec<&'p str>,
}

fn cut_into_pieces(pattern: &str) -> Vec<Piece<'_>> {
    let mut pieces = Vec::new();
    let mut rest = pattern;
    while let Some(c) = rest.chars().next() {
        let len = match c {
            '\\' => escape_len(rest),
            '[' => class_len(rest),
            c => c.len_utf8(),
        };
        let (text, after) = rest.split_at(len);
        rest = after;
        let mut quantifiers = Vec::new();
        while let Some(len) = quantifier_len(rest) {
            let (quantifier, after) = rest.split_at(len);
            quantifiers.push(quantifier);
            rest = after;
        }
        pieces.push(Piece { text, quantifiers });
    }
    pieces
}

impl Piece<'_> {
    /// Writes the piece in fancy-regex's spelling. `next` is the piece after it.
    fn write(&self, next: Option<&Piece>, fancy: &mut String) -> Result<(), Refusal> {
        // Each quantifier after the first repeats what comes before it: `\d{3}+` is `(?:\d{3})+`.
        let stacked = self.quantifiers.len().saturating_sub(1);
        if stacked > 0 && self.text == ")" {
            return Err("a stacked quantifier on a group");
        }
        for _ in 0..stacked {
            fancy.push_str("(?:");
        }
        self.write_atom(next, fancy)?;
        for (i, quantifier) in self.quantifiers.iter().enumerate() {
            if i > 0 {
                fancy.push(')');
            }
            fancy.push_str(quantifier);
        }
        Ok(())
    }

    fn write_atom(&self, next: Option<&Piece>, fancy: &mut String) -> Result<(), Refusal> {
        match self.text {
            r"\w" => fancy.push_str(WORD),
            r"\W" => fancy.push_str(NOT_WORD),
            r"\b" => fancy.push_str(&format!("(?:(?<={WORD})(?!{WORD})|(?<!{WORD})(?={WORD}))")),
            r"\B" | r"\Z" => return Err(r"\B or \Z"),
            "$" => fancy.push_str(LINE_END),
            "^" if next.is_some_and(Piece::consumes_a_character) => {
                fancy.push_str(LINE_START_BEFORE_A_CHARACTER);
            }
            "^" => fancy.push_str(LINE_START),
            class if class.starts_with('[') => write_class(class, fancy)?,
            text => fancy.push_str(text),
        }
        Ok(())
    }

    /// Whether the piece always matches at least one character.
    fn consumes_a_character(&self) -> bool {
        for quantifier in &self.quantifiers {
            let allows_none = quantifier.starts_with(['*', '?'])
                || quantifier.starts_with("{0")
                || quantifier.starts_with("{,");
            if allows_none {
                return false;
            }
        }
        let mut chars = self.text.chars();
        match (chars.next(), chars.next()) {
            (Some('\\'), Some(c)) => CHARACTER_ESCAPES.contains(&c) || !c.is_ascii_alphanumeric(),
            (Some('\\'), None) | (None, _) => false,
            (Some(c), _) => !"|()^$".contains(c),
        }
    }
}

fn write_class(class: &str, fancy: &mut String) -> Result<(), Refusal> {
    if class.contains("[:") {
        return Err("a POSIX class such as [[:alpha:]]");
    }
    let mut rest = class;
    while let Some(c) = rest.chars().next() {
        let len = if c == '\\' {
            escape_len(rest)
        } else {
            c.len_utf8()
        };
        let (member, after) = rest.split_at(len);
        match member {
            r"\w" => fancy.push_str(WORD_IN_CLASS),
            r"\W" => fancy.push_str(NOT_WORD_IN_CLASS),
            member => fancy.push_str(member),
        }
        rest = after;
    }
    Ok(())
}

/// The length of the quantifier at the start of `rest`, as Oniguruma reads it: `+`, `*` or `?`,
/// optionally lazy (`+?`) or possessive (`++`), or an interval, optionally lazy (`{2,3}?`). After
/// `{3}`, a `?` is a second quantifier, not a lazy mark.
fn quantifier_len(rest: &str) -> Option<usize> {
    match rest.chars().next()? {
        '+' | '*' | '?' if rest[1..].starts_with(['?', '+']) => Some(2),
        '+' | '*' | '?' => Some(1),
        '{' => {
            let len = interval_len(rest)?;
            let lazy = rest[..len].contains(',') && rest[len..].starts_with('?');
            Some(if lazy { len + 1 } else { len })
        }
        _ => None,
    }
}

/// The length of the interval at the start of `rest`, braces included: `{3}`, `{3,}`, `{,5}`,
/// `{3,5}`. A `{` that opens no interval is a literal.
fn interval_len(rest: &str) -> Option<usize> {
    let close = rest.find('}')?;
    let body = &rest[1..close];
    let (min, max) = body.split_once(',').unwrap_or((body, body));
    if (min.is_empty() && max.is_empty()) || !is_number(min) || !is_number(max) {
        return None;
    }
    Some(close + 1)
}

/// Whether `text` holds only ASCII digits. An empty bound such as the one in `{3,}` is a number.
fn is_number(text: &str) -> bool {
    text.bytes().all(|b| b.is_ascii_digit())
}

/// The length of the escape at the start of `rest`, backslash included: `\d`, `\p{L}`, `\pL`,
/// `\x41`, `\x{41}`, `\u{41}`, `\k<name>`.
fn escape_len(rest: &str) -> usize {
    let Some(c) = rest[1..].chars().next() else {
        return 1;
    };
    let after = &rest[1 + c.len_utf8()..];
    let operand = match c {
        'p' | 'P' | 'x' | 'u' if after.starts_with('{') => through(after, '}'),
        'k' | 'g' if after.starts_with('<') => through(after, '>'),
        'x' => hex_digits(after, 2),
        'u' => hex_digits(after, 4),
        'p' | 'P' | 'c' => after.chars().next().map_or(0, char::len_utf8),
        _ => 0,
    };
    1 + c.len_utf8() + operand
}

/// The length of the class at the start of `rest`, brackets included, or all of `rest` when the
/// class does not close. Classes nest, as in `[\p{L}&&[^\p{Han}]]`.
fn class_len(rest: &str) -> usize {
    // A `]` right after the opening bracket, or after `[^`, is a member, not the end.
    let literal_bracket = if rest.starts_with("[^") { 2 } else { 1 };
    let mut depth = 0;
    let mut chars = rest.char_indices();
    while let Some((i, c)) = chars.next() {
        match c {
            '\\' => {
                chars.next();
            }
            '[' => depth += 1,
            ']' if i != literal_bracket => {
                depth -= 1;
                if depth == 0 {
                    return i + 1;
                }
            }
            _ => {}
        }
    }
    rest.len()
}

/// The length of `text` up to and including the first `close`, or all of it.
fn through(text: &str, close: char) -> usize {
    match text.find(close) {
        Some(i) => i + close.len_utf8(),
        None => text.len(),
    }
}

fn hex_digits(rest: &str, max: usize) -> usize {
    let mut count = 0;
    for byte in rest.bytes().take(max) {
        if !byte.is_ascii_hexdigit() {
            break;
        }
        count += 1;
    }
    count
}
