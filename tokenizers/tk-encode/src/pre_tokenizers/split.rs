use crate::RegexPattern;
use crate::pipeline;
use crate::utils::{Grammar, SysRegex, recognize};
use bitcannon::literal::Literal;

use crate::tokenizer::{Result, SplitDelimiterBehavior};

/// Represents the different patterns that `Split` can use
///
/// Written down as `{"String": "..."}` or `{"Regex": {"pattern": "...", "syntax": "..."}}`.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum SplitPattern {
    String(String),
    Regex(RegexPattern),
}

impl From<String> for SplitPattern {
    fn from(v: String) -> Self {
        Self::String(v)
    }
}

impl From<&str> for SplitPattern {
    fn from(v: &str) -> Self {
        Self::String(v.to_owned())
    }
}

/// How a [`Split`] looks for its pattern.
#[derive(Debug)]
pub(crate) enum Search {
    /// A plain string, scanned for directly — no regex engine involved, so this works in every build.
    Literal(Literal),
    /// A real regex, which needs the system backend (the `fancy-regex` feature).
    Regex(SysRegex),
    /// No way to search: no backend is compiled and the pattern is a regex. Splitting then only works
    /// through the native FSM below, and errors otherwise.
    Unavailable,
}

/// Only `pattern`, `behavior` and `invert` are ever written down: `search` and `fsm` are both
/// *derived* from `pattern` by [`Split::new`], so a config carrying them would be a config that can
/// disagree with itself. That is also why the serde in `super::serialization` goes through the
/// constructor rather than a struct literal, and why reading one can fail: compiling the pattern
/// can.
#[derive(Debug)]
pub struct Split {
    pub pattern: SplitPattern,
    /// How the pattern is found. A plain string never needs a backend; a regex does, unless it is one
    /// of the GPT patterns the native FSM below covers.
    pub(crate) search: Search,
    pub behavior: SplitDelimiterBehavior,
    pub invert: bool,
    /// Native `bitcannon` FSM for a recognized GPT regex (gpt2 / cl100k-Llama-3 / o200k), used on the
    /// pipeline path when `behavior == Isolated && !invert` (how these regexes always ship). Byte-exact
    /// with `regex`; `None` falls back to `regex`.
    fsm: Option<Grammar>,
}

impl Clone for Split {
    fn clone(&self) -> Self {
        Self::new(self.pattern.clone(), self.behavior, self.invert).unwrap()
    }
}

impl PartialEq for Split {
    fn eq(&self, other: &Self) -> bool {
        self.pattern == other.pattern
            && self.behavior == other.behavior
            && self.invert == other.invert
    }
}

impl Split {
    pub fn new<I: Into<SplitPattern>>(
        pattern: I,
        behavior: SplitDelimiterBehavior,
        invert: bool,
    ) -> Result<Self> {
        let pattern: SplitPattern = pattern.into();
        let fsm = match &pattern {
            SplitPattern::String(_) => None,
            SplitPattern::Regex(r) => recognize(&r.pattern),
        };
        let search = match &pattern {
            SplitPattern::String(s) => Search::Literal(Literal::new(s.as_bytes())?),
            // A regex needs the system backend. Missing it is only fatal when the native FSM cannot
            // cover this pattern either — which `pre_tokenize` reports, since a recognized GPT
            // pattern in its usual form splits without any backend.
            SplitPattern::Regex(r) => match SysRegex::new(r) {
                Ok(regex) => Search::Regex(regex),
                Err(_) if fsm.is_some() => Search::Unavailable,
                Err(e) => return Err(e),
            },
        };

        Ok(Self {
            pattern,
            search,
            behavior,
            invert,
            fsm,
        })
    }

    /// A `Split` that is known to be driven natively, so no regex backend is compiled.
    ///
    /// [`Split::new`] asks the system regex to compile every regex pattern, which a build without
    /// `fancy-regex` has no engine for. Two cases do not need one: a pattern [`recognize`] recognises,
    /// and a member of a composition the pipeline runs as a single native pass -- deepseek's three
    /// regexes are individually unrecognised but never individually run, so `Split::new` would
    /// reject them. A literal pattern is searched for directly and never needed an engine either.
    // Public for tk-serialize's reader.
    #[doc(hidden)]
    pub fn native(
        pattern: SplitPattern,
        behavior: SplitDelimiterBehavior,
        invert: bool,
    ) -> Result<Self> {
        let fsm = match &pattern {
            SplitPattern::String(_) => None,
            SplitPattern::Regex(r) => recognize(&r.pattern),
        };
        let search = match &pattern {
            SplitPattern::String(s) => Search::Literal(Literal::new(s.as_bytes())?),
            SplitPattern::Regex(_) => Search::Unavailable,
        };
        Ok(Self {
            pattern,
            search,
            behavior,
            invert,
            fsm,
        })
    }

    /// Pipeline canonicalization. A recognized whole-covering GPT regex shipped
    /// as `(invert=true, behavior=Removed)` — the tiktoken-conversion convention
    /// used by cl100k/o200k — is byte-exactly equivalent to `(invert=false,
    /// Isolated)`, the form the native FSM fast path requires (the inverted match
    /// set is the gaps, and these patterns leave no gaps). Rewrite to it so
    /// cl100k/o200k route to `fsm_cl100k`/`fsm_o200k` instead of the SysRegex fallback.
    // Public for tk-serialize's reader.
    #[doc(hidden)]
    pub fn canonicalized_for_pipeline(self) -> Result<Self> {
        use crate::tokenizer::SplitDelimiterBehavior::{Isolated, Removed};
        if self.fsm.is_some() && self.invert && self.behavior == Removed {
            Split::new(self.pattern, Isolated, false)
        } else {
            Ok(self)
        }
    }
}

// SAFETY: both routes cut only at character boundaries of `text`. The native route is a `bitcannon`
// grammar, see "What the spans guarantee" in its docs. The search route streams offsets from
// `Literal::matches` or `SysRegex::find_iter` directly into `out`, and every source reports char
// boundaries: a regex matches on a `&str`, and `Literal` holds the bytes of a non-empty `&str`
// pattern, which well-formed UTF-8 can only contain starting and ending on a boundary. No span is
// reversed or out of bounds: `Literal::matches` yields strictly non-overlapping in-bounds offsets,
// and `SysRegex::find_iter` errors on any reversed or overlapping match.
unsafe impl pipeline::PreTokenize for Split {
    fn pre_tokenize(
        &self,
        text: &str,
        scratch: &mut pipeline::PreTokenizerScratch,
        out: &mut Vec<pipeline::Span>,
    ) -> Result<()> {
        // A recognized GPT regex in its only real usage -- `Isolated`, not inverted -- routes
        // straight to the native bitcannon grammar. These regexes cover the whole input, so
        // `Isolated` == the match list, and the grammar is byte-exact with `regex` (see the tests).
        if let Some(grammar) = self
            .fsm
            .filter(|_| !self.invert && self.behavior == SplitDelimiterBehavior::Isolated)
        {
            scratch.split_on_bits(
                text.as_bytes(),
                |t, tags, starts, flag, later, out| {
                    grammar.split(t, tags, starts, flag, later, out)
                },
                out,
            );
            return Ok(());
        }
        // Not a natively-routed GPT regex: stream Literal or Regex matches straight into `out`.
        match &self.search {
            Search::Literal(literal) if !self.invert => {
                split_literal(text, literal, self.behavior, out);
                Ok(())
            }
            Search::Literal(literal) => match literal.pattern() {
                &[byte] => pipeline::split_matches(
                    out,
                    text.len(),
                    memchr::memchr_iter(byte, text.as_bytes()).map(|start| Ok((start, start + 1))),
                    self.behavior,
                    true,
                ),
                pattern => {
                    let width = pattern.len();
                    pipeline::split_matches(
                        out,
                        text.len(),
                        literal
                            .matches(text.as_bytes())
                            .map(|start| Ok((start, start + width))),
                        self.behavior,
                        true,
                    )
                }
            },
            Search::Regex(regex) => pipeline::split_matches(
                out,
                text.len(),
                regex.find_iter(text),
                self.behavior,
                self.invert,
            ),
            Search::Unavailable => Err(
                "this `Split` pattern needs a system-regex backend; enable the `fancy-regex` feature"
                    .into(),
            ),
        }
    }
}

/// Non-inverted `Literal` fast path: every match is infallible and non-empty (`width >= 1`), so
/// each [`SplitDelimiterBehavior`] streams match offsets directly into `out`.
fn split_literal(
    text: &str,
    literal: &Literal,
    behavior: SplitDelimiterBehavior,
    out: &mut Vec<pipeline::Span>,
) {
    if text.is_empty() {
        return;
    }
    match literal.pattern() {
        &[byte] => split_literal_offsets(
            text.len(),
            1,
            memchr::memchr_iter(byte, text.as_bytes()),
            behavior,
            out,
        ),
        pattern => split_literal_offsets(
            text.len(),
            pattern.len(),
            literal.matches(text.as_bytes()),
            behavior,
            out,
        ),
    }
}

fn split_literal_offsets(
    len: usize,
    width: usize,
    offsets: impl Iterator<Item = usize>,
    behavior: SplitDelimiterBehavior,
    out: &mut Vec<pipeline::Span>,
) {
    use SplitDelimiterBehavior::*;

    match behavior {
        MergedWithNext => {
            let mut start = 0usize;
            for pos in offsets {
                if pos > start {
                    out.push(pipeline::Span {
                        start: start as u32,
                        end: pos as u32,
                    });
                }
                start = pos;
            }
            if start < len {
                out.push(pipeline::Span {
                    start: start as u32,
                    end: len as u32,
                });
            }
        }
        MergedWithPrevious => {
            let mut start = 0usize;
            for pos in offsets {
                let end = pos + width;
                out.push(pipeline::Span {
                    start: start as u32,
                    end: end as u32,
                });
                start = end;
            }
            if start < len {
                out.push(pipeline::Span {
                    start: start as u32,
                    end: len as u32,
                });
            }
        }
        Removed => {
            let mut start = 0usize;
            for pos in offsets {
                if pos > start {
                    out.push(pipeline::Span {
                        start: start as u32,
                        end: pos as u32,
                    });
                }
                start = pos + width;
            }
            if start < len {
                out.push(pipeline::Span {
                    start: start as u32,
                    end: len as u32,
                });
            }
        }
        Isolated => {
            let mut start = 0usize;
            for pos in offsets {
                let end = pos + width;
                if pos > start {
                    out.push(pipeline::Span {
                        start: start as u32,
                        end: pos as u32,
                    });
                }
                out.push(pipeline::Span {
                    start: pos as u32,
                    end: end as u32,
                });
                start = end;
            }
            if start < len {
                out.push(pipeline::Span {
                    start: start as u32,
                    end: len as u32,
                });
            }
        }
        Contiguous => {
            let mut start = 0usize;
            let mut run: Option<(usize, usize)> = None;
            for pos in offsets {
                let end = pos + width;
                if pos > start {
                    if let Some((rs, re)) = run.take() {
                        out.push(pipeline::Span {
                            start: rs as u32,
                            end: re as u32,
                        });
                    }
                    out.push(pipeline::Span {
                        start: start as u32,
                        end: pos as u32,
                    });
                    run = Some((pos, end));
                } else if let Some((_, re)) = &mut run {
                    *re = end;
                } else {
                    run = Some((pos, end));
                }
                start = end;
            }
            if let Some((rs, re)) = run {
                out.push(pipeline::Span {
                    start: rs as u32,
                    end: re as u32,
                });
            }
            if start < len {
                out.push(pipeline::Span {
                    start: start as u32,
                    end: len as u32,
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `Split::new` compiles every regex through the system backend, so a build without
    /// `fancy-regex` cannot construct deepseek's three patterns -- they are individually
    /// unrecognised by `recognize` (the pipeline runs them as one native pass). `Split::native`
    /// never asks for an engine.
    #[test]
    fn native_accepts_patterns_new_would_need_an_engine_for() {
        use crate::utils::DEEPSEEK_PATTERNS;

        for pattern in DEEPSEEK_PATTERNS {
            let split = Split::native(
                SplitPattern::Regex(pattern.into()),
                SplitDelimiterBehavior::Isolated,
                false,
            )
            .expect("native must not need a regex backend");
            assert!(
                split.fsm.is_none(),
                "deepseek's patterns are not individually FSM-recognised"
            );
        }

        // The premise: with no backend compiled, `Split::new` rejects exactly these.
        #[cfg(not(feature = "fancy-regex"))]
        for pattern in DEEPSEEK_PATTERNS {
            assert!(
                Split::new(
                    SplitPattern::Regex(pattern.into()),
                    SplitDelimiterBehavior::Isolated,
                    false,
                )
                .is_err(),
                "without a backend `Split::new` must fail here -- that is why `native` exists"
            );
        }

        // A recognised pattern still reports its family, so a caller can route it natively.
        let gpt2 = Split::native(
            SplitPattern::Regex(bitcannon::regexes::GPT2.into()),
            SplitDelimiterBehavior::Isolated,
            false,
        )
        .unwrap();
        assert_eq!(gpt2.fsm, Some(Grammar::Gpt2));
    }

    use SplitDelimiterBehavior::*;

    fn pipeline_split(
        pattern: SplitPattern,
        behavior: SplitDelimiterBehavior,
        invert: bool,
        text: &str,
    ) -> Vec<(&str, (u32, u32))> {
        let pretok = Split::new(pattern, behavior, invert).unwrap();
        let mut scratch = pipeline::PreTokenizerScratch::default();
        let mut splits = Vec::with_capacity(text.len() / 5);
        crate::pipeline::PreTokenize::pre_tokenize(&pretok, text, &mut scratch, &mut splits)
            .unwrap();
        splits
            .iter()
            .map(|s| (&text[s.range()], (s.start, s.end)))
            .collect()
    }

    #[test]
    fn qwen35_keeps_combining_marks_in_letter_runs() {
        let pattern = SplitPattern::Regex(bitcannon::regexes::QWEN35.into());
        let text = "a\u{0301}b";
        assert_eq!(
            pipeline_split(pattern, Isolated, false, text),
            [(text, (0, 4))]
        );
    }

    #[cfg(feature = "fancy-regex")] // needs a system-regex backend
    #[test]
    fn pipeline_matches_legacy() {
        let regex = SplitPattern::Regex(r"\w+|[^\w\s]+".into());
        #[allow(clippy::type_complexity)]
        let cases: Vec<(SplitDelimiterBehavior, Vec<(&str, (u32, u32))>)> = vec![
            (
                Removed,
                vec![
                    ("How", (0, 3)),
                    ("are", (4, 7)),
                    ("you", (8, 11)),
                    ("doing", (12, 17)),
                    ("?", (17, 18)),
                ],
            ),
            (
                Isolated,
                vec![
                    ("How", (0, 3)),
                    (" ", (3, 4)),
                    ("are", (4, 7)),
                    (" ", (7, 8)),
                    ("you", (8, 11)),
                    (" ", (11, 12)),
                    ("doing", (12, 17)),
                    ("?", (17, 18)),
                ],
            ),
            (
                MergedWithPrevious,
                vec![
                    ("How ", (0, 4)),
                    ("are ", (4, 8)),
                    ("you ", (8, 12)),
                    ("doing", (12, 17)),
                    ("?", (17, 18)),
                ],
            ),
            (
                MergedWithNext,
                vec![
                    ("How", (0, 3)),
                    (" are", (3, 7)),
                    (" you", (7, 11)),
                    (" doing", (11, 17)),
                    ("?", (17, 18)),
                ],
            ),
            (
                Contiguous,
                vec![
                    ("How", (0, 3)),
                    (" ", (3, 4)),
                    ("are", (4, 7)),
                    (" ", (7, 8)),
                    ("you", (8, 11)),
                    (" ", (11, 12)),
                    ("doing?", (12, 18)),
                ],
            ),
        ];
        for (behavior, expected) in cases {
            assert_eq!(
                pipeline_split(regex.clone(), behavior, true, "How are you doing?"),
                expected,
                "behavior: {behavior:?}",
            );
        }
    }

    #[cfg(feature = "fancy-regex")] // needs a system-regex backend
    #[test]
    fn pipeline_invert_and_edges() {
        // invert = false: split *on* the regex (whitespace), Removed drops it
        assert_eq!(
            pipeline_split(SplitPattern::Regex(r"\s+".into()), Removed, false, "a b  c"),
            vec![("a", (0, 1)), ("b", (2, 3)), ("c", (5, 6))],
        );
        // empty input
        assert_eq!(
            pipeline_split(SplitPattern::Regex(r"\s+".into()), Removed, false, ""),
            Vec::<(&str, (u32, u32))>::new(),
        );
        // string pattern (escaped literal), Isolated keeps the delimiter
        assert_eq!(
            pipeline_split("-".into(), Isolated, false, "a-b"),
            vec![("a", (0, 1)), ("-", (1, 2)), ("b", (2, 3))],
        );
    }

    /// Independent reference implementation of the legacy materialized
    /// `Pattern::find_matches` + `Invert` + `NormalizedString::split` fold.
    fn oracle_split_from_matches(
        text_len: usize,
        raw_matches: &[(usize, usize)],
        behavior: SplitDelimiterBehavior,
        invert: bool,
    ) -> Vec<pipeline::Span> {
        let mut segs: Vec<((usize, usize), bool)> = if text_len == 0 {
            vec![((0, 0), false)]
        } else {
            let mut prev = 0usize;
            let mut v = Vec::new();
            for &(start, end) in raw_matches {
                if prev != start {
                    v.push(((prev, start), false));
                }
                v.push(((start, end), true));
                prev = end;
            }
            if prev != text_len {
                v.push(((prev, text_len), false));
            }
            v
        };
        if invert {
            for (_, flag) in &mut segs {
                *flag = !*flag;
            }
        }
        let folded: Vec<((usize, usize), bool)> = match behavior {
            Isolated => segs.into_iter().map(|(o, _)| (o, false)).collect(),
            Removed => segs,
            Contiguous => {
                let mut prev_match = false;
                segs.into_iter()
                    .fold(Vec::new(), |mut acc, (offsets, is_match)| {
                        if is_match == prev_match {
                            if let Some(((_, end), _)) = acc.last_mut() {
                                *end = offsets.1;
                            } else {
                                acc.push((offsets, false));
                            }
                        } else {
                            acc.push((offsets, false));
                        }
                        prev_match = is_match;
                        acc
                    })
            }
            MergedWithPrevious => {
                let mut prev_match = false;
                segs.into_iter()
                    .fold(Vec::new(), |mut acc, (offsets, is_match)| {
                        if is_match && !prev_match {
                            if let Some(((_, end), _)) = acc.last_mut() {
                                *end = offsets.1;
                            } else {
                                acc.push((offsets, false));
                            }
                        } else {
                            acc.push((offsets, false));
                        }
                        prev_match = is_match;
                        acc
                    })
            }
            MergedWithNext => {
                let mut prev_match = false;
                let mut v =
                    segs.into_iter()
                        .rev()
                        .fold(Vec::new(), |mut acc, (offsets, is_match)| {
                            if is_match && !prev_match {
                                if let Some(((start, _), _)) = acc.last_mut() {
                                    *start = offsets.0;
                                } else {
                                    acc.push((offsets, false));
                                }
                            } else {
                                acc.push((offsets, false));
                            }
                            prev_match = is_match;
                            acc
                        });
                v.reverse();
                v
            }
        };
        folded
            .into_iter()
            .filter_map(|((start, end), should_remove)| {
                (!should_remove && start != end).then_some(pipeline::Span {
                    start: start as u32,
                    end: end as u32,
                })
            })
            .collect()
    }

    #[test]
    fn streaming_literal_split_matches_oracle_across_all_behaviors_and_inversions() {
        let behaviors = [
            Removed,
            Isolated,
            MergedWithPrevious,
            MergedWithNext,
            Contiguous,
        ];
        let patterns = ["-", "▁", "aa", "ab", "▁▁", "zzz"];

        let mut inputs: Vec<String> = vec![
            "".into(),
            "a".into(),
            "-".into(),
            "--".into(),
            "---".into(),
            "▁".into(),
            "▁▁".into(),
            "▁a".into(),
            "a▁".into(),
            "▁▁a▁▁b▁▁".into(),
            "aaaaa".into(),
            "xababy".into(),
            "xab".into(),
            "ab".into(),
            "xyz".into(),
            "café▁naïve▁日本語▁😀👍🏽".into(),
            format!("{}▁w{}", "q".repeat(63), "z".repeat(70)),
            format!("{}▁{}▁▁{}", "a".repeat(64), "b".repeat(63), "c".repeat(65)),
        ];

        // Seeded randomized strings mixing ASCII, multi-byte `▁`, and overlapping tokens.
        let mut seed = 0x5EED_CAFE_1234_5678_u64;
        let atoms = ["a", "b", "-", "▁", "x", "é", "日"];
        for _ in 0..80 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let len = (seed as usize) % 24;
            let mut s = String::new();
            for _ in 0..len {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                s.push_str(atoms[(seed >> 32) as usize % atoms.len()]);
            }
            inputs.push(s);
        }

        let mut scratch = pipeline::PreTokenizerScratch::default();
        let mut got = Vec::new();
        for pat in patterns {
            let lit = Literal::new(pat.as_bytes()).unwrap();
            let width = pat.len();
            for text in &inputs {
                let raw: Vec<(usize, usize)> = lit
                    .matches(text.as_bytes())
                    .map(|s| (s, s + width))
                    .collect();
                for behavior in behaviors {
                    for invert in [false, true] {
                        let pretok = Split::new(pat, behavior, invert).unwrap();
                        got.clear();
                        pipeline::PreTokenize::pre_tokenize(&pretok, text, &mut scratch, &mut got)
                            .unwrap();
                        let expected =
                            oracle_split_from_matches(text.len(), &raw, behavior, invert);
                        assert_eq!(
                            got, expected,
                            "pat={pat:?} behavior={behavior:?} invert={invert} text={text:?}"
                        );
                    }
                }
            }
        }
    }

    #[cfg(feature = "fancy-regex")]
    #[test]
    fn streaming_regex_split_matches_oracle_including_zero_width_matches() {
        let behaviors = [
            Removed,
            Isolated,
            MergedWithPrevious,
            MergedWithNext,
            Contiguous,
        ];
        let patterns = [
            r"\w+|[^\w\s]+",
            r"\s+",
            r"(?=[A-Z])",
            r"\b",
            r"a*",
            r"\p{N}+",
            r"(?:ab)+",
        ];
        let inputs = [
            "",
            "a",
            "   ",
            "How are you doing?",
            "CamelCaseHTTPServer",
            "aaabbaa",
            "123abc456 789",
            "café naïve 日本語 42!",
            "ababxab",
        ];

        let mut scratch = pipeline::PreTokenizerScratch::default();
        let mut got = Vec::new();
        for pat in patterns {
            let regex = SysRegex::new(&pat.into()).unwrap();
            for text in inputs {
                let raw: Vec<(usize, usize)> = if text.is_empty() {
                    Vec::new()
                } else {
                    regex.find_iter(text).map(Result::unwrap).collect()
                };
                for behavior in behaviors {
                    for invert in [false, true] {
                        let pretok =
                            Split::new(SplitPattern::Regex(pat.into()), behavior, invert).unwrap();
                        got.clear();
                        pipeline::PreTokenize::pre_tokenize(&pretok, text, &mut scratch, &mut got)
                            .unwrap();
                        let expected =
                            oracle_split_from_matches(text.len(), &raw, behavior, invert);
                        assert_eq!(
                            got, expected,
                            "pat={pat:?} behavior={behavior:?} invert={invert} text={text:?}"
                        );
                    }
                }
            }
        }
    }

    #[cfg(feature = "fancy-regex")]
    #[test]
    fn regex_error_leaves_existing_output_spans_untouched() {
        // `\K` inside a look-behind moves match 1 back into match 0 after match 0 succeeds.
        let behaviors = [
            Removed,
            Isolated,
            MergedWithPrevious,
            MergedWithNext,
            Contiguous,
        ];
        let sentinel = pipeline::Span {
            start: 99,
            end: 100,
        };
        let mut scratch = pipeline::PreTokenizerScratch::default();

        for behavior in behaviors {
            for invert in [false, true] {
                let pretok =
                    Split::new(SplitPattern::Regex(r"(?<=\K.).|.".into()), behavior, invert)
                        .unwrap();
                let mut out = vec![sentinel];
                let err =
                    pipeline::PreTokenize::pre_tokenize(&pretok, "Hello", &mut scratch, &mut out);
                assert!(
                    err.is_err(),
                    "expected overlap error for behavior={behavior:?} invert={invert}"
                );
                assert_eq!(
                    out,
                    vec![sentinel],
                    "partial spans leaked on error for behavior={behavior:?} invert={invert}"
                );
            }
        }
    }
}
