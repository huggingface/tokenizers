use fancy_regex::Regex;
use std::borrow::Cow;
use std::error::Error;

/// Rewrites stacked quantifiers to the nested repeats that tokenizers 0.23 compiled.
///
/// 0.23 compiled patterns with Oniguruma's Ruby syntax. There, an interval followed by another
/// quantifier repeats the whole quantified atom: `\d{3}+` is `(?:\d{3})+`, one or more runs of
/// three digits, and `x{2}?` is `(?:x{2})?`. `fancy-regex` reads `{3}+` as a possessive `{3}` and
/// `{2}?` as a lazy `{2}`, and rejects `{3}*`. ERNIE 5.5's pre-tokenizer relies on the Oniguruma
/// meaning to group digits by three from the right.
///
/// Wrapping the atom and its interval in a non-capturing group means the same in both engines. A
/// lazy range such as `{1,2}?` already means the same in both and is left alone.
fn nest_stacked_intervals(pattern: &str) -> Cow<'_, str> {
    if !pattern.contains('}') {
        return Cow::Borrowed(pattern);
    }
    let mut out = String::with_capacity(pattern.len() + 8);
    // Where the last complete atom starts in `out`: the target of a quantifier that follows.
    let mut atom: Option<usize> = None;
    // Where each open group starts in `out`.
    let mut groups: Vec<usize> = Vec::new();
    let mut changed = false;
    let mut i = 0;
    while let Some(c) = pattern[i..].chars().next() {
        let rest = &pattern[i..];
        let len = match c {
            '\\' => {
                atom = Some(out.len());
                escape_len(rest)
            }
            '[' => {
                atom = Some(out.len());
                // An unterminated class does not compile anyway: copy the rest as it is.
                class_len(rest).unwrap_or(rest.len())
            }
            '(' if rest.starts_with("(?#") => rest.find(')').map_or(rest.len(), |end| end + 1),
            '(' => {
                groups.push(out.len());
                atom = None;
                1
            }
            ')' => {
                atom = groups.pop();
                1
            }
            '{' => match interval_len(rest) {
                Some((len, exact)) => {
                    let next = &rest[len..];
                    let stacked = next.starts_with(['+', '*'])
                        || (exact && next.starts_with('?'))
                        || (next.starts_with('{') && interval_len(next).is_some());
                    if let (true, Some(start)) = (stacked, atom) {
                        out.insert_str(start, "(?:");
                        out.push_str(&rest[..len]);
                        out.push(')');
                        changed = true;
                        i += len;
                        continue;
                    }
                    len
                }
                // Not an interval: Oniguruma reads the brace as a literal.
                None => {
                    atom = Some(out.len());
                    1
                }
            },
            // Quantifiers apply to the atom before them, which stays the target of the next one.
            '*' | '+' | '?' => 1,
            '|' | '^' | '$' => {
                atom = None;
                1
            }
            _ => {
                atom = Some(out.len());
                c.len_utf8()
            }
        };
        out.push_str(&rest[..len]);
        i += len;
    }
    if changed {
        Cow::Owned(out)
    } else {
        Cow::Borrowed(pattern)
    }
}

/// The length of the escape at the start of `s`, which starts with a backslash.
fn escape_len(s: &str) -> usize {
    let mut chars = s.char_indices().skip(1);
    let Some((_, c)) = chars.next() else {
        return s.len();
    };
    let after = 1 + c.len_utf8();
    let tail = &s[after..];
    // `\p{L}`, `\x{41}`, `\k<name>`: the braces belong to the escape.
    let close = match tail.chars().next() {
        Some('{') if matches!(c, 'p' | 'P' | 'x' | 'u' | 'o') => Some('}'),
        Some('<') if matches!(c, 'k' | 'g') => Some('>'),
        Some('\'') if matches!(c, 'k' | 'g') => Some('\''),
        _ => None,
    };
    if let Some(close) = close {
        return tail[1..]
            .find(close)
            .map_or(s.len(), |end| after + 1 + end + 1);
    }
    // `\xHH`, `\uHHHH` and octal or back-reference digits.
    let (digits, max): (fn(&u8) -> bool, usize) = match c {
        'x' => (u8::is_ascii_hexdigit, 2),
        'u' => (u8::is_ascii_hexdigit, 4),
        '0'..='9' => (u8::is_ascii_digit, 2),
        _ => return after,
    };
    after + tail.bytes().take(max).take_while(digits).count()
}

/// The length of the character class at the start of `s`, which starts with `[`, or `None` if
/// it is not closed.
fn class_len(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut depth = 0usize;
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' => {
                i += escape_len(&s[i..]);
                continue;
            }
            b'[' => {
                depth += 1;
                i += 1;
                // A `]` right after the opening bracket (or `[^`) is a literal.
                if bytes.get(i) == Some(&b'^') {
                    i += 1;
                }
                if bytes.get(i) == Some(&b']') {
                    i += 1;
                }
                continue;
            }
            b']' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i + 1);
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

/// The length of the interval at the start of `s` (`{n}`, `{n,}`, `{,m}` or `{n,m}`), and whether
/// it is an exact count `{n}`. `None` if the brace does not open an interval.
fn interval_len(s: &str) -> Option<(usize, bool)> {
    let body = &s[1..];
    let end = body.find('}')?;
    let body = &body[..end];
    let (low, high) = match body.split_once(',') {
        Some((low, high)) => (low, Some(high)),
        None => (body, None),
    };
    let is_number = |n: &str| n.bytes().all(|b| b.is_ascii_digit());
    let valid = is_number(low)
        && high.is_none_or(is_number)
        && !(low.is_empty() && high.is_none_or(str::is_empty));
    valid.then_some((end + 2, high.is_none()))
}

#[derive(Debug)]
pub struct SysRegex {
    regex: Regex,
}

impl SysRegex {
    pub(crate) fn find_iter<'r, 't>(
        &'r self,
        inside: &'t str,
    ) -> Matches<fancy_regex::Matches<'r, 't, str>> {
        Matches {
            matches: self.regex.find_iter(inside),
            previous_end: 0,
        }
    }

    pub fn new(regex_str: &str) -> Result<Self, Box<dyn Error + Send + Sync + 'static>> {
        Ok(Self {
            regex: Regex::new(&nest_stacked_intervals(regex_str))?,
        })
    }
}

/// The matches of a [`SysRegex`], checked to come in order without overlaps.
///
/// `Split` builds spans from these matches and its `unsafe impl PreTokenize` relies on this check.
pub struct Matches<I> {
    matches: I,
    previous_end: usize,
}

impl<'t, I> Iterator for Matches<I>
where
    I: Iterator<Item = fancy_regex::Result<fancy_regex::Match<'t>>>,
{
    type Item = crate::Result<(usize, usize)>;

    fn next(&mut self) -> Option<Self::Item> {
        let found = match self.matches.next()? {
            Ok(found) => found,
            Err(error) => return Some(Err(error.into())),
        };
        let (start, end) = (found.start(), found.end());
        if start < self.previous_end || end < start {
            return Some(Err(format!(
                "the regex matched bytes {start}..{end}, a range that is reversed or overlaps the \
                 previous match, which ended at byte {}.",
                self.previous_end,
            )
            .into()));
        }
        self.previous_end = end;
        Some(Ok((start, end)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn find_all<'t>(pattern: &str, text: &'t str) -> Vec<&'t str> {
        SysRegex::new(pattern)
            .unwrap()
            .find_iter(text)
            .map(|found| {
                let (start, end) = found.unwrap();
                &text[start..end]
            })
            .collect()
    }

    /// Oniguruma, the engine of 0.23, reads an interval followed by another quantifier as a
    /// repeat of the quantified atom.
    #[test]
    fn stacked_intervals_repeat_the_quantified_atom() {
        for (pattern, expected) in [
            (r"\d{3}+", r"(?:\d{3})+"),
            (r"\d{1,2}+", r"(?:\d{1,2})+"),
            (r"\d{3}*", r"(?:\d{3})*"),
            (r"\d{3}++", r"(?:\d{3})++"),
            (r"\d{3}{2}", r"(?:\d{3}){2}"),
            (r"x\d{2}?y", r"x(?:\d{2})?y"),
            (r"\p{Nd}{3}+\z", r"(?:\p{Nd}{3})+\z"),
            (r"\x41{2}+", r"(?:\x41{2})+"),
            (r"\x{41}{2}+", r"(?:\x{41}{2})+"),
            (r"[{}]{3}+", r"(?:[{}]{3})+"),
            (r"[]a]{3}+", r"(?:[]a]{3})+"),
            (r"(?:ab){2}+", r"(?:(?:ab){2})+"),
            (r"a(b|c){2}+", r"a(?:(b|c){2})+"),
            // Already the same in both engines.
            (r"\d{1,2}?", r"\d{1,2}?"),
            (r"\d{3}", r"\d{3}"),
            (r"\d+?", r"\d+?"),
            (r"\{3}+", r"\{3}+"),
            (r"a{,}+", r"a{,}+"),
            (r"[\d{3}+]", r"[\d{3}+]"),
            (r"(?#{3}+)a", r"(?#{3}+)a"),
        ] {
            assert_eq!(nest_stacked_intervals(pattern), expected, "{pattern}");
        }
    }

    /// ERNIE 5.5 isolates the leading one or two digits of a number so the rest splits in
    /// threes. Matches checked against tokenizers 0.23.
    #[test]
    fn ernie_leading_digits_group_from_the_right() {
        let leading = r"\A\p{Nd}{1,2}(?=\p{Nd}{3}+\z)";
        assert_eq!(find_all(leading, "1234"), ["1"]);
        assert_eq!(find_all(leading, "1234567"), ["1"]);
        assert_eq!(find_all(leading, "1234567890"), ["1"]);
        assert_eq!(find_all(leading, "12345678"), ["12"]);
        assert!(find_all(leading, "123456").is_empty());
        assert_eq!(find_all(r"\d{3}+", "1234567"), ["123456"]);
        assert_eq!(find_all(r"x\d{2}?y", "xy x12y"), ["xy", "x12y"]);
    }

    #[test]
    fn matches_preserve_errors_before_and_after_a_match() {
        let regex = Regex::new("a").unwrap();
        for with_prefix in [true, false] {
            let mut source = Vec::new();
            if with_prefix {
                source.push(Ok(regex.find("a").unwrap().unwrap()));
            }
            source.push(Err(fancy_regex::Error::RuntimeError(
                fancy_regex::RuntimeError::BacktrackLimitExceeded,
            )));
            let mut matches = Matches {
                matches: source.into_iter(),
                previous_end: 0,
            };
            if with_prefix {
                assert_eq!(matches.next().unwrap().unwrap(), (0, 1));
            }
            let error = matches
                .next()
                .expect("a regex error is an iterator item, not the end of iteration")
                .unwrap_err();
            assert!(matches!(
                error.downcast_ref::<fancy_regex::Error>(),
                Some(fancy_regex::Error::RuntimeError(
                    fancy_regex::RuntimeError::BacktrackLimitExceeded
                ))
            ));
            assert_eq!(matches.previous_end, usize::from(with_prefix));
            assert!(matches.next().is_none());
        }
    }
}
