use std::ops::Range;

use crate::pipeline::{self, PreTokenizer, PreTokenizerScratch};
use crate::pre_tokenizers::digits::Digits;
use crate::pre_tokenizers::split::SplitPattern;
use crate::tokenizer::{Result, SplitDelimiterBehavior};
use crate::utils::byte_level::BYTES_CHAR_LOOKUP;

#[derive(Clone, Debug, PartialEq)]
pub struct Sequence {
    pre_tokenizers: Vec<PreTokenizer>,
    byte_level_digits: Option<Box<ByteLevelDigitReplay>>,
}

#[derive(Clone, Debug, PartialEq)]
struct ByteLevelDigitReplay {
    indices: Vec<usize>,
    prefix: PreTokenizer,
    suffix: PreTokenizer,
}

impl Sequence {
    pub fn new(pre_tokenizers: Vec<PreTokenizer>) -> Self {
        Self {
            pre_tokenizers,
            byte_level_digits: None,
        }
    }

    /// The members, in order. For a writer, which has to spell the `Sequence` back out.
    pub fn pre_tokenizers(&self) -> &[PreTokenizer] {
        &self.pre_tokenizers
    }

    /// Mark the ASCII splits converted from `Digits` after a legacy `ByteLevel`.
    #[doc(hidden)]
    pub fn with_byte_level_digits(mut self, indices: Vec<usize>) -> Result<Self> {
        let Some(&first) = indices.first() else {
            self.byte_level_digits = None;
            return Ok(self);
        };
        if indices.windows(2).any(|pair| pair[0] >= pair[1])
            || *indices.last().unwrap() >= self.pre_tokenizers.len()
        {
            return Err(
                "byte_level_digits indices must be in range and strictly increasing".into(),
            );
        }
        let prefix = PreTokenizer::Sequence(Self::new(self.pre_tokenizers[..first].to_vec()));
        let mut suffix = self.pre_tokenizers[first..].to_vec();
        for (index, child) in suffix.iter_mut().enumerate() {
            if indices.binary_search(&(first + index)).is_ok() {
                let individual = byte_level_digit_mode(child)
                    .ok_or("byte_level_digits must refer to non-inverted [0-9] splits with Isolated or Contiguous behavior")?;
                *child = PreTokenizer::Digits(Digits::new(individual));
            } else if !is_ascii_digit_split(child) {
                return Err("byte_level_digits must be followed only by ASCII digit splits".into());
            }
        }
        self.byte_level_digits = Some(Box::new(ByteLevelDigitReplay {
            indices,
            prefix,
            suffix: PreTokenizer::Sequence(Self::new(suffix)),
        }));
        Ok(self)
    }

    /// The indices marked by `with_byte_level_digits`.
    #[doc(hidden)]
    pub fn byte_level_digits(&self) -> &[usize] {
        self.byte_level_digits
            .as_ref()
            .map_or(&[], |replay| replay.indices.as_slice())
    }

    /// Replay legacy cuts for word IDs. These byte spans may end inside a character and
    /// must be used only as metadata, never as spans in the ordinary text splitter.
    pub(crate) fn byte_level_word_spans(
        &self,
        text: &str,
        scratch: &mut PreTokenizerScratch,
    ) -> Result<Option<Vec<Range<usize>>>> {
        let Some(replay) = &self.byte_level_digits else {
            return Ok(None);
        };
        // The raw splits agree when the byte map introduces no extra numeric symbols.
        if !text
            .bytes()
            .any(|byte| !byte.is_ascii() && BYTES_CHAR_LOOKUP[byte as usize].is_numeric())
        {
            return Ok(None);
        }

        let mut raw_spans = Vec::new();
        let parents = replay.prefix.pre_tokens(text, scratch, &mut raw_spans)?;
        let mut projected = String::new();
        let mut boundaries = Vec::new();
        let mut result = Vec::new();
        let mut spans = Vec::new();
        for (parent, raw) in parents.iter() {
            projected.clear();
            boundaries.clear();
            // A projected character represents exactly one original byte.
            for byte in raw.bytes() {
                boundaries.push(projected.len());
                projected.push(BYTES_CHAR_LOOKUP[byte as usize]);
            }
            boundaries.push(projected.len());
            let words = replay.suffix.pre_tokens(&projected, scratch, &mut spans)?;
            let source = |position: u32| {
                boundaries
                    .binary_search(&(position as usize))
                    .map(|byte| parent.start as usize + byte)
                    .map_err(|_| "invalid byte-mapped word boundary")
            };
            for word in words.spans() {
                result.push(source(word.start)?..source(word.end)?);
            }
        }
        Ok(Some(result))
    }

    /// Same recognition as [`crate::utils::is_deepseek`], on the converted children: the first three are
    /// Isolated, non-inverted `Split`s carrying deepseek's `[\p{N}{1,3}, CJK, big]` regexes (the trailing
    /// byte-map `ByteLevel` converts to `PreTokenizer::None`). Routes the whole split to one
    /// `fsm_deepseek` pass.
    fn is_deepseek(&self) -> bool {
        use crate::tokenizer::SplitDelimiterBehavior::Isolated;
        let regex = |i: usize| match self.pre_tokenizers.get(i) {
            Some(PreTokenizer::Split(s)) if s.behavior == Isolated && !s.invert => {
                match &s.pattern {
                    SplitPattern::Regex(r) => Some(r.as_str()),
                    SplitPattern::String(_) => None,
                }
            }
            _ => None,
        };
        matches!(
            (regex(0), regex(1), regex(2)),
            (Some(a), Some(b), Some(c)) if crate::utils::is_deepseek(a, b, c)
        )
    }
}

fn byte_level_digit_mode(child: &PreTokenizer) -> Option<bool> {
    if let PreTokenizer::Split(split) = child
        && !split.invert
        && matches!(&split.pattern, SplitPattern::Regex(pattern) if pattern == "[0-9]")
    {
        match split.behavior {
            SplitDelimiterBehavior::Contiguous => return Some(false),
            SplitDelimiterBehavior::Isolated => return Some(true),
            _ => {}
        }
    }
    None
}

fn is_ascii_digit_split(child: &PreTokenizer) -> bool {
    match child {
        PreTokenizer::None => true,
        PreTokenizer::Split(split) => {
            if let SplitPattern::Regex(pattern) = &split.pattern {
                let (groups, remainder) = pattern.as_bytes().as_chunks::<5>();
                !groups.is_empty()
                    && remainder.is_empty()
                    && groups.iter().all(|group| group == b"[0-9]")
            } else {
                false
            }
        }
        _ => false,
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
