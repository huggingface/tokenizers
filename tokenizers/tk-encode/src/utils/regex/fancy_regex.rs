use fancy_regex::{Regex, RegexBuilder};
use std::borrow::Cow;
use std::error::Error;
use std::sync::atomic::{AtomicBool, Ordering};
use thread_local::ThreadLocal;

use super::oniguruma_compat;
use crate::{RegexPattern, RegexSyntax};

// A search that finds no match counts about two backtracks per byte it scans, and the default
// limit of 1M stops it at ~500 KB. 100M should let a 1M-token document through with some extra room.
const BACKTRACK_LIMIT: usize = 100_000_000;

#[derive(Debug)]
pub struct SysRegex {
    regex: Regex,
    workers: Box<Workers>,
}

#[derive(Debug)]
struct Workers {
    builder: RegexBuilder,
    claimed: AtomicBool,
    local: ThreadLocal<Option<Box<Regex>>>,
}

impl SysRegex {
    #[inline(always)]
    pub(crate) fn find_iter<'r, 't>(
        &'r self,
        inside: &'t str,
    ) -> Matches<fancy_regex::Matches<'r, 't, str>> {
        // The first caller reuses the regex compiled at load time. A clone
        // can still share the VM scratch pool, so give each additional thread
        // its own compiled program. Fall back to the original on a build error.
        let local = self.workers.local.get_or(|| {
            if self.workers.claimed.swap(true, Ordering::Relaxed) {
                self.workers.builder.build().ok().map(Box::new)
            } else {
                None
            }
        });
        let regex = local.as_deref().unwrap_or(&self.regex);
        Matches {
            matches: regex.find_iter(inside),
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
        Ok(Self {
            regex,
            workers: Box::new(Workers {
                builder,
                claimed: AtomicBool::new(false),
                local: ThreadLocal::new(),
            }),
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

    #[test]
    fn concurrent_searches_preserve_lookaround_and_byte_offsets() {
        let regex = SysRegex::new(&r"\p{L}+(?=!)".into()).unwrap();
        let start = std::sync::Barrier::new(4);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    let matches = regex.find_iter("é! 99 no β!");
                    // Keep all four thread-local entries live at once.
                    start.wait();
                    let found = matches.collect::<crate::Result<Vec<_>>>().unwrap();
                    assert_eq!(found, [(0, 2), (10, 12)]);
                });
            }
        });
        assert_eq!(regex.workers.local.iter().flatten().count(), 3);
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
