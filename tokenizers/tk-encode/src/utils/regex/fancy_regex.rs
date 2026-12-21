use fancy_regex::{Regex, RegexBuilder};
use std::borrow::Cow;
use std::error::Error;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use super::oniguruma_compat;
use crate::utils::thread_index;
use crate::{RegexPattern, RegexSyntax};

// A search that finds no match counts about two backtracks per byte it scans, and the default
// limit of 1M stops it at ~500 KB. 100M should let a 1M-token document through with some extra room.
const BACKTRACK_LIMIT: usize = 100_000_000;

// Cap compiled slot copies. A later thread can reuse a slot, though only the first gets the
// regex engine's fast scratch path.
const SLOTS: usize = 32;

#[derive(Debug, Default)]
struct RegexSlot {
    claimed: AtomicBool,
    regex: OnceLock<Regex>,
}

#[derive(Debug)]
pub struct SysRegex {
    fallback: Regex,
    builder: RegexBuilder,
    slots: Box<[RegexSlot; SLOTS]>,
}

impl SysRegex {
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
        let fallback = builder.build()?;
        Ok(Self {
            fallback,
            builder,
            slots: Box::default(),
        })
    }

    #[inline(always)]
    pub(crate) fn find_iter<'r, 't>(
        &'r self,
        inside: &'t str,
    ) -> Matches<fancy_regex::Matches<'r, 't, str>> {
        let regex = self.for_slot(thread_index() % SLOTS);
        Matches {
            matches: regex.find_iter(inside),
            previous_end: 0,
        }
    }

    fn for_slot(&self, slot: usize) -> &Regex {
        let slot = &self.slots[slot];
        if let Some(regex) = slot.regex.get() {
            return regex;
        }
        // Separate `claimed` + `OnceLock::get()` avoids blocking after `fork` (unlike `get_or_init`).
        if slot.claimed.swap(true, Ordering::Relaxed) {
            return &self.fallback;
        }
        self.build_copy(slot)
    }

    #[cold]
    fn build_copy<'a>(&'a self, slot: &'a RegexSlot) -> &'a Regex {
        // Rebuild via `builder` because cloning can share the VM scratch pool.
        // `new()` already built this same `builder`, so failure is only expected on OOM or a bug.
        match self.builder.build() {
            Ok(regex) => slot
                .regex
                .set(regex)
                .expect("claimed flag selects one writer per slot"),
            Err(err) => debug_assert!(false, "failed to rebuild regex: {err}"),
        }
        slot.regex.get().unwrap_or(&self.fallback)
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
            let next = (thread_index() + 1) % SLOTS;
            let check = || {
                let matches = regex.for_slot(next).find_iter(text);
                let spans: Vec<_> = matches.map(|m| m.unwrap().range()).collect();
                assert_eq!(spans, expected.map(|(start, end)| start..end));
            };
            std::thread::scope(|scope| {
                scope.spawn(check);
                scope.spawn(check);
            });
            assert!(regex.slots[next].regex.get().is_some());
        }
    }

    #[cfg(unix)]
    #[test]
    fn forked_child_does_not_wait_for_a_regex_copy() {
        let regex = SysRegex::new(&"abc".into()).unwrap();
        let slot = thread_index() % SLOTS;
        regex.slots[slot].claimed.store(true, Ordering::Relaxed);
        regex.slots[slot].regex.get_or_init(|| {
            assert!(crate::test_utils::in_forked_child(|| {
                i32::from(!matches!(regex.find_iter("abc").next(), Some(Ok((0, 3)))))
            }));
            regex.builder.build().unwrap()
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
