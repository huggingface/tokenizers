use std::{borrow::Cow, ops::Range};

use crate::pipeline;
use crate::utils::search::Search;

// `ReplacePattern` moved to `utils::search` with the matcher it configures; re-exported so the
// historical path keeps working.
use crate::tokenizer::Result;
pub use crate::utils::search::ReplacePattern;

/// This normalizer will take a `pattern` (for now only a String)
/// and replace every occurrence with `content`.
///
/// The on-disk shape is in [`super::serialization`]: `search` is derived from `pattern` by a
/// constructor that can fail, so a config can only ever be turned into a `Replace` through
/// `Replace::new`, never field by field.
#[derive(Debug)]
pub struct Replace {
    pattern: ReplacePattern,
    pub content: String,
    search: Search,
}

impl Clone for Replace {
    fn clone(&self) -> Self {
        Self::new(self.pattern.clone(), &self.content).unwrap()
    }
}

impl PartialEq for Replace {
    fn eq(&self, other: &Self) -> bool {
        self.pattern == other.pattern && self.content == other.content
    }
}

impl Replace {
    pub fn new<I: Into<ReplacePattern>, C: Into<String>>(pattern: I, content: C) -> Result<Self> {
        let pattern: ReplacePattern = pattern.into();
        let search = Search::new(&pattern)?;

        Ok(Self {
            pattern,
            content: content.into(),
            search,
        })
    }
}

impl Replace {
    /// The pattern as written in the config. Needed to write it back out.
    pub fn pattern(&self) -> &ReplacePattern {
        &self.pattern
    }

    fn for_each_match(&self, input: &str, mut visit: impl FnMut(usize, usize)) -> Result<()> {
        match &self.search {
            Search::Literal(literal) => {
                let width = literal.pattern().len();
                for start in literal.matches(input.as_bytes()) {
                    visit(start, start + width);
                }
            }
            Search::Regex(regex) => {
                for found in regex.find_iter(input) {
                    let (start, end) = found?;
                    visit(start, end);
                }
            }
            Search::Nothing => {}
        }
        Ok(())
    }

    /// Emit the unchanged spans and replacements, keeping the consumed range of each match.
    pub(crate) fn rewrite(
        &self,
        input: &str,
        mut emit: impl FnMut(Range<usize>, Option<&str>),
    ) -> Result<bool> {
        let mut previous = None;
        self.for_each_match(input, |start, end| {
            emit(previous.unwrap_or(0)..start, None);
            emit(start..end, Some(&self.content));
            previous = Some(end);
        })?;
        if let Some(end) = previous {
            emit(end..input.len(), None);
        }
        Ok(previous.is_some())
    }
}

impl pipeline::Normalize for Replace {
    fn normalize<'a>(&self, input: &'a str, _offset: usize) -> Result<Cow<'a, str>> {
        let mut output = None;
        self.rewrite(input, |range, replacement| {
            output
                .get_or_insert_with(|| String::with_capacity(input.len()))
                .push_str(replacement.unwrap_or_else(|| &input[range]));
        })?;
        Ok(output.map_or(Cow::Borrowed(input), Cow::Owned))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The two JSON round-trip tests went with `super::serialization` and the serde they exercised.
    // What is left here tests the normalizer itself rather than its on-disk shape.

    // Expected values were captured from the legacy `NormalizedString` normalizer this compared
    // against, on the commit that removed it, so they still pin what the two agreed on.
    fn assert_pipeline(n: &Replace, cases: &[(&str, &str)]) {
        for &(input, expected) in cases {
            assert_eq!(
                &*pipeline::Normalize::normalize(n, input, 0).unwrap(),
                expected,
                "input={input:?}"
            );
        }
    }

    #[test]
    fn pipeline_replace() {
        let n = Replace::new("''", "\"").unwrap();
        assert_pipeline(
            &n,
            &[
                ("This is a ''test''", "This is a \"test\""),
                ("no quotes", "no quotes"),
                ("", ""),
            ],
        );
    }

    #[test]
    #[cfg(feature = "fancy-regex")] // a regex pattern needs a system-regex backend
    fn pipeline_replace_for_a_regex() {
        let n = Replace::new(ReplacePattern::Regex(r"\s+".into()), " ").unwrap();
        assert_pipeline(
            &n,
            &[("a   b   c", "a b c"), ("single", "single"), ("", "")],
        );
    }
}
