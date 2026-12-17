use fancy_regex::{Regex, RegexBuilder};
use std::borrow::Cow;
use std::error::Error;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

use super::oniguruma_compat;
use crate::{RegexPattern, RegexSyntax};

// A search that finds no match counts about two backtracks per byte it scans, and the default
// limit of 1M stops it at ~500 KB. 100M should let a 1M-token document through with some extra room.
const BACKTRACK_LIMIT: usize = 100_000_000;

// Bound the number of compiled programs. A later thread can reuse a slot, but
// only the first thread to search it gets the regex engine's faster scratch path.
const SLOTS: usize = u32::BITS as usize;
thread_local! {
    static SLOT: usize = {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        NEXT.fetch_add(1, Ordering::Relaxed) % SLOTS
    };
}

#[derive(Debug)]
pub struct SysRegex {
    regex: Regex,
    builder: RegexBuilder,
    claimed: AtomicU32,
    copies: Box<[OnceLock<Box<Regex>>; SLOTS]>,
}

impl SysRegex {
    fn for_slot(&self, slot: usize) -> &Regex {
        let bit = 1 << slot;
        let copy = &self.copies[slot];
        // The bitmap selects one writer per slot. OnceLock publishes the copy.
        if self.claimed.load(Ordering::Relaxed) & bit == 0 {
            let previous = self.claimed.fetch_or(bit, Ordering::Relaxed);
            // Reuse the original for the first slot or if another caller won the race.
            if previous == 0 || previous & bit != 0 {
                return &self.regex;
            }
            // A clone can still share the VM scratch pool.
            match self.builder.build() {
                Ok(regex) => copy.set(Box::new(regex)).unwrap(),
                Err(err) => debug_assert!(false, "failed to rebuild regex: {err}"),
            }
        }
        // Never wait for a builder. It may be on a thread that fork left behind.
        copy.get().map_or(&self.regex, Box::as_ref)
    }

    #[inline(always)]
    pub(crate) fn find_iter<'r, 't>(
        &'r self,
        inside: &'t str,
    ) -> Matches<fancy_regex::Matches<'r, 't, str>> {
        let regex = SLOT.with(|&slot| self.for_slot(slot));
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
            builder,
            claimed: AtomicU32::new(0),
            copies: Box::default(),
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
    fn concurrent_searches_preserve_syntax_and_byte_offsets() {
        let onig = RegexPattern::new(r"^\d{3}+".into(), RegexSyntax::Oniguruma);
        for (pattern, text, expected) in [
            (r"\p{L}+(?=!)".into(), "é! 99 no β!", [(0, 2), (10, 12)]),
            (onig, "123456\n789", [(0, 6), (7, 10)]),
        ] {
            let regex = SysRegex::new(&pattern).unwrap();
            let original: Vec<_> = regex.find_iter(text).map(Result::unwrap).collect();
            assert_eq!(original, expected);

            // Make both workers use the same new slot, regardless of thread order.
            let next = SLOT.with(|&slot| (slot + 1) % SLOTS);
            let check = || {
                let matches = regex.for_slot(next).find_iter(text);
                let spans: Vec<_> = matches.map(|m| m.unwrap().range()).collect();
                assert_eq!(spans, expected.map(|(start, end)| start..end));
            };
            std::thread::scope(|scope| {
                scope.spawn(check);
                scope.spawn(check);
            });
            assert!(regex.copies[next].get().is_some());
        }
    }

    #[cfg(unix)]
    #[test]
    fn forked_child_does_not_wait_for_a_regex_copy() {
        let regex = SysRegex::new(&"abc".into()).unwrap();
        let slot = SLOT.with(|&slot| slot);
        regex.claimed.store(1 << slot, Ordering::Relaxed);
        regex.copies[slot].get_or_init(|| {
            assert!(crate::test_utils::in_forked_child(|| {
                i32::from(!matches!(regex.find_iter("abc").next(), Some(Ok((0, 3)))))
            }));
            Box::new(regex.builder.build().unwrap())
        });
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
