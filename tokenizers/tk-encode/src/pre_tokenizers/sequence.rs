use crate::pipeline::{self, PreTokenizer};
use crate::tokenizer::Result;

#[derive(Clone, Debug, PartialEq)]
pub struct Sequence {
    pre_tokenizers: Vec<PreTokenizer>,
}

impl Sequence {
    pub fn new(pre_tokenizers: Vec<PreTokenizer>) -> Self {
        Self { pre_tokenizers }
    }

    /// The members, in order. For a writer, which has to spell the `Sequence` back out.
    pub fn pre_tokenizers(&self) -> &[PreTokenizer] {
        &self.pre_tokenizers
    }

    /// Same recognition as [`crate::utils::is_deepseek`], on the converted children: the first three are
    /// Isolated, non-inverted `Split`s carrying deepseek's `[\p{N}{1,3}, CJK, big]` regexes (the trailing
    /// byte-map `ByteLevel` converts to `PreTokenizer::None`). Routes the whole split to one
    /// `fsm_deepseek` pass.
    fn is_deepseek(&self) -> bool {
        use crate::pre_tokenizers::split::SplitPattern;
        use crate::tokenizer::SplitDelimiterBehavior::Isolated;
        let regex = |i: usize| match self.pre_tokenizers.get(i) {
            Some(PreTokenizer::Split(s)) if s.behavior == Isolated && !s.invert => {
                match &s.pattern {
                    SplitPattern::Regex(r) => Some(r.pattern.as_str()),
                    SplitPattern::String(_) => None,
                }
            }
            _ => None,
        };
        self.pre_tokenizers
            .get(3..)
            .is_some_and(|rest| rest.iter().all(|c| matches!(c, PreTokenizer::None)))
            && matches!(
                (regex(0), regex(1), regex(2)),
                (Some(a), Some(b), Some(c)) if crate::utils::is_deepseek(a, b, c)
            )
    }
}

// SAFETY: a `Sequence` runs its children in order. A child splits the spans emitted by the previous child.
// `Sequence` is safe because:
// - all of its children are safe
// - offsets added by the sequence are correct and land on character boundaries
//
// The deepseek fast path has no children to run: it calls an `bitcannon` fsm, which splits only at
// character boundaries of `text`. See the `bitcannon` docs.
unsafe impl pipeline::PreTokenize for Sequence {
    /// Runs each child in turn, where every child subdivides the spans produced
    /// so far. A child sees only the text of a span (`&text[span]`) and returns
    /// offsets relative to it, which we rebase to absolute mirroring how the
    /// legacy path worked.
    fn pre_tokenize(
        &self,
        text: &str,
        scratch: &mut pipeline::PreTokenizerScratch,
        out: &mut Vec<pipeline::Span>,
    ) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }

        // deepseek's 3-Split composition → one native FSM pass (also lets the Sequence handle the
        // trailing byte-map ByteLevel, which the generic child loop can't range-split).
        if self.is_deepseek() {
            scratch.split_on_bits(
                text.as_bytes(),
                |t, tags, starts, _flags, _later, out| {
                    bitcannon::bitcannon_deepseek(t, tags, starts, out)
                },
                out,
            );
            return Ok(());
        }

        // Fuse Split+ByteLevel: a byte-map `ByteLevel` (use_regex=false) converts to
        // `PreTokenizer::None`, a pure identity pass. Skipping the `None`s collapses the
        // dominant `Sequence[Split(regex), ByteLevel]` archetype (~40% of Hub usage) to a lone child we
        // run straight into `out` — no double-buffer, no rebase, no redundant identity pass over every
        // token. Sequences with ≥2 real children (or none) fall through to the generic loop unchanged.
        let mut work = self
            .pre_tokenizers
            .iter()
            .filter(|c| !matches!(c, PreTokenizer::None));
        if let (Some(only), None) = (work.next(), work.next()) {
            return pipeline::PreTokenize::pre_tokenize(only, text, scratch, out);
        }

        let [mut current, mut next] = scratch.take_pair();
        current.clear();
        current.push(pipeline::Span {
            start: 0,
            end: text.len() as u32,
        });

        for child in &self.pre_tokenizers {
            next.clear();
            for span in &current {
                let base = span.start;
                // The child appends span-relative spans straight into `next`;
                // rebase just those to absolute in place — no scratch buffer.
                let from = next.len();
                pipeline::PreTokenize::pre_tokenize(
                    child,
                    &text[span.range()],
                    scratch,
                    &mut next,
                )?;
                // FIXME: do we want to add an `offset` param to `pre_tokenize` so we don't have to
                // rebase?
                for s in &mut next[from..] {
                    s.start += base;
                    s.end += base;
                }
            }
            std::mem::swap(&mut current, &mut next);
        }

        // Every call the pipeline makes arrives with `out` empty, since `encode_sequence` clears
        // `pre_tokens` before pre-tokenizing: hand it the buffer the loop just filled instead of
        // copying. `current` takes `out`'s allocation in exchange and goes back to the scratch,
        // and both are pooled, so which buffer ends up where does not matter.
        if out.is_empty() {
            std::mem::swap(out, &mut current);
        } else {
            out.extend_from_slice(&current);
        }
        scratch.put_pair([current, next]);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::RegexPattern;
    #[cfg(feature = "fancy-regex")]
    use crate::pipeline::PreTokenize;
    use crate::pre_tokenizers::fixed_length::FixedLength;
    use crate::pre_tokenizers::split::{Split, SplitPattern};
    use crate::tokenizer::SplitDelimiterBehavior::Isolated;
    use crate::utils::DEEPSEEK_PATTERNS;

    #[test]
    fn deepseek_fast_path_does_not_drop_trailing_non_none_children() {
        let [num, cjk, big] = DEEPSEEK_PATTERNS;
        let ds_split = |pat: &str| {
            PreTokenizer::Split(
                Split::native(
                    SplitPattern::Regex(RegexPattern::from(pat)),
                    Isolated,
                    false,
                )
                .unwrap(),
            )
        };

        let seq_only_three = Sequence::new(vec![ds_split(num), ds_split(cjk), ds_split(big)]);
        assert!(seq_only_three.is_deepseek());

        let seq_with_none = Sequence::new(vec![
            ds_split(num),
            ds_split(cjk),
            ds_split(big),
            PreTokenizer::None,
        ]);
        assert!(seq_with_none.is_deepseek());

        let seq_with_extra = Sequence::new(vec![
            ds_split(num),
            ds_split(cjk),
            ds_split(big),
            PreTokenizer::FixedLength(FixedLength::new(1)),
        ]);
        assert!(!seq_with_extra.is_deepseek());

        #[cfg(feature = "fancy-regex")]
        {
            let ds_regex_split = |pat: &str| {
                PreTokenizer::Split(
                    Split::new(
                        SplitPattern::Regex(RegexPattern::from(pat)),
                        Isolated,
                        false,
                    )
                    .unwrap(),
                )
            };
            let seq = Sequence::new(vec![
                ds_regex_split(num),
                ds_regex_split(cjk),
                ds_regex_split(big),
                PreTokenizer::FixedLength(FixedLength::new(1)),
            ]);
            let text = "hello";
            let mut scratch = pipeline::PreTokenizerScratch::default();
            let mut spans = Vec::new();
            seq.pre_tokenize(text, &mut scratch, &mut spans).unwrap();
            let pieces: Vec<&str> = spans.iter().map(|s| &text[s.range()]).collect();
            assert_eq!(pieces, vec!["h", "e", "l", "l", "o"]);
        }
    }
}
