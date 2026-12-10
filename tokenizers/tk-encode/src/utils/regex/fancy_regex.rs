use fancy_regex::{Regex, RegexBuilder};
use std::borrow::Cow;
use std::error::Error;

use super::oniguruma_compat;
use crate::utils::{RegexPattern, RegexSyntax};

// A search that finds no match counts about two backtracks per byte it scans, and the default
// limit of 1M stops it at ~500 KB. 100M should let a 1M-token document through with some extra room.
const BACKTRACK_LIMIT: usize = 100_000_000;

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

    pub fn new(regex: &RegexPattern) -> Result<Self, Box<dyn Error + Send + Sync + 'static>> {
        let pattern = match regex.syntax {
            RegexSyntax::FancyRegex => Cow::Borrowed(regex.pattern.as_str()),
            RegexSyntax::Oniguruma => {
                Cow::Owned(oniguruma_compat::rewrite_word_class(&regex.pattern))
            }
        };
        let mut builder = RegexBuilder::new(&pattern);
        builder.backtrack_limit(BACKTRACK_LIMIT);
        if regex.syntax == RegexSyntax::Oniguruma {
            builder.oniguruma_mode(true).multi_line(true);
        }
        let regex = builder.build()?;
        Ok(Self { regex })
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
