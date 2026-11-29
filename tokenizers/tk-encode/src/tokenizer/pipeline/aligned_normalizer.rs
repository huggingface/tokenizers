//! Byte provenance for encoding calls that request alignment metadata.

use std::borrow::Cow;

#[cfg(feature = "normalizers")]
use unicode_categories::UnicodeCategories;
#[cfg(feature = "normalizers")]
use unicode_normalization::char::{
    canonical_combining_class, compose, decompose_canonical, decompose_compatible,
};

#[cfg(feature = "normalizers")]
use unicode_normalization::{
    IsNormalized, is_nfc_quick, is_nfd_quick, is_nfkc_quick, is_nfkd_quick,
};

use super::normalizer::{Normalize, Normalizer};
use crate::tokenizer::Result;
use crate::utils::byte_level::BYTES_CHAR_LOOKUP;

type SourceRange = (usize, usize);

pub(super) struct AlignedText<'a> {
    pub(super) text: Cow<'a, str>,
    // One original byte range per output byte. None means the text is unchanged.
    sources: Option<Vec<SourceRange>>,
}

impl AlignedText<'_> {
    pub(super) fn map_range(&self, start: usize, end: usize) -> SourceRange {
        debug_assert!(start <= end && end <= self.text.len());
        if start == end {
            let point = match &self.sources {
                Some(sources) => sources.get(start).map_or_else(
                    || sources.last().map_or(0, |range| range.1),
                    |range| range.0,
                ),
                None => start,
            };
            return (point, point);
        }

        if let Some(sources) = &self.sources {
            let mut covered = sources[start];
            for &(next_start, next_end) in &sources[start + 1..end] {
                covered.0 = covered.0.min(next_start);
                covered.1 = covered.1.max(next_end);
            }
            covered
        } else {
            // A byte-level piece may start or end inside a UTF-8 character.
            let mut first = start;
            let mut last = end;
            while !self.text.is_char_boundary(first) {
                first -= 1;
            }
            while !self.text.is_char_boundary(last) {
                last += 1;
            }
            (first, last)
        }
    }

    fn source_byte(&self, position: usize) -> SourceRange {
        self.sources.as_ref().map_or_else(
            || self.map_range(position, position + 1),
            |sources| sources[position],
        )
    }
}

/// Run exactly the regular normalizers, recording how each output byte projects
/// back to this chunk of the original input.
pub(super) fn normalize_aligned<'a>(
    normalizers: &[Normalizer],
    input: &'a str,
    offset: usize,
) -> Result<AlignedText<'a>> {
    let mut aligned = AlignedText {
        text: Cow::Borrowed(input),
        sources: None,
    };
    for normalizer in normalizers {
        let mut rewrite = Rewrite {
            input: &aligned,
            text: String::new(),
            sources: Vec::new(),
        };
        if rewrite.apply(normalizer, offset)? {
            let Rewrite { text, sources, .. } = rewrite;
            aligned = AlignedText {
                text: Cow::Owned(text),
                sources: Some(sources),
            };
        }
    }
    Ok(aligned)
}

/// Emits normalized text together with the source range of each byte.
struct Rewrite<'a, 'input> {
    input: &'a AlignedText<'input>,
    text: String,
    sources: Vec<SourceRange>,
}

impl Rewrite<'_, '_> {
    fn apply(&mut self, normalizer: &Normalizer, offset: usize) -> Result<bool> {
        let input = self.input;
        let text = input.text.as_ref();
        match normalizer {
            Normalizer::Strip(strip) => {
                let trimmed = strip.normalize(text, offset)?;
                if trimmed.len() == text.len() {
                    return Ok(false);
                }
                if !trimmed.is_empty() {
                    let start = trimmed.as_ptr() as usize - text.as_ptr() as usize;
                    self.copy(start, start + trimmed.len());
                }
            }
            Normalizer::Lowercase(_) => {
                use crate::normalizers::utils::lowercases_to_self;
                if text.chars().all(lowercases_to_self) {
                    return Ok(false);
                }
                self.copy_chars(char::to_lowercase);
            }
            Normalizer::Prepend(prepend) => {
                let normalized = prepend.normalize(text, offset)?;
                if normalized.len() == text.len() {
                    return Ok(false);
                }
                self.sources.extend(std::iter::repeat_n(
                    input.source_byte(0),
                    normalized.len() - text.len(),
                ));
                self.sources
                    .extend((0..text.len()).map(|i| input.source_byte(i)));
                self.text = normalized.into_owned();
            }
            Normalizer::ByteLevel(_) => {
                for (position, &byte) in text.as_bytes().iter().enumerate() {
                    self.character(
                        BYTES_CHAR_LOOKUP[byte as usize],
                        self.input.source_byte(position),
                    );
                }
            }
            Normalizer::Metaspace(metaspace) => {
                if text.is_empty() {
                    return Ok(false);
                }
                metaspace.rewrite(text, offset, |range, delimiter| match delimiter {
                    Some(delimiter) => self.character(delimiter, input.source_byte(range.start)),
                    None => self.copy(range.start, range.end),
                });
            }
            Normalizer::Replace(replace) => {
                return replace.rewrite(text, |range, replacement| {
                    if let Some(replacement) = replacement {
                        // The legacy replacement uses the last consumed character,
                        // or the preceding character for a zero-width match.
                        let source = range
                            .end
                            .checked_sub(1)
                            .map_or((0, 0), |position| input.source_byte(position));
                        self.replacement(replacement, source);
                    } else {
                        self.copy(range.start, range.end);
                    }
                });
            }
            #[cfg(feature = "normalizers")]
            Normalizer::StripAccents(strip) => {
                if !text.chars().any(|c| strip.is_combining_mark(c)) {
                    return Ok(false);
                }
                self.copy_chars(|c| (!strip.is_combining_mark(c)).then_some(c));
            }
            #[cfg(feature = "normalizers")]
            Normalizer::Nmt(_) => {
                use crate::normalizers::unicode::{nmt_removes, nmt_to_space};
                if !text.chars().any(|c| nmt_removes(c) || nmt_to_space(c) != c) {
                    return Ok(false);
                }
                self.copy_chars(|c| (!nmt_removes(c)).then(|| nmt_to_space(c)));
            }
            #[cfg(feature = "normalizers")]
            Normalizer::Bert(bert) => {
                let strip_accents = bert.strips_accents();
                if bert.is_noop(text, strip_accents) {
                    return Ok(false);
                }
                let cleaned = bert.clean(
                    text.char_indices()
                        .map(|(start, c)| (c, input.source_byte(start))),
                );
                let cleaned = if strip_accents {
                    normalize_unicode(cleaned, false, false)?
                } else {
                    cleaned.collect()
                };
                for (c, source) in cleaned {
                    if strip_accents && c.is_mark_nonspacing() {
                        continue;
                    }
                    if bert.lowercase {
                        for lower in c.to_lowercase() {
                            self.character(lower, source);
                        }
                    } else {
                        self.character(c, source);
                    }
                }
            }
            #[cfg(feature = "normalizers")]
            Normalizer::NFD(_) | Normalizer::NFKD(_) | Normalizer::NFC(_) | Normalizer::NFKC(_) => {
                let quick = match normalizer {
                    Normalizer::NFD(_) => is_nfd_quick(text.chars()),
                    Normalizer::NFKD(_) => is_nfkd_quick(text.chars()),
                    Normalizer::NFC(_) => is_nfc_quick(text.chars()),
                    _ => is_nfkc_quick(text.chars()),
                };
                if matches!(quick, IsNormalized::Yes) {
                    return Ok(false);
                }
                // The ID-only Unicode iterators yield characters without source positions.
                let compatible = matches!(normalizer, Normalizer::NFKD(_) | Normalizer::NFKC(_));
                let recompose = matches!(normalizer, Normalizer::NFC(_) | Normalizer::NFKC(_));
                let chars = text
                    .char_indices()
                    .map(|(start, c)| (c, self.input.source_byte(start)));
                for (c, source) in normalize_unicode(chars, compatible, recompose)? {
                    self.character(c, source);
                }
            }
            #[cfg(feature = "normalizers")]
            Normalizer::Precompiled(precompiled) => {
                let mut edits = Vec::new();
                let mut previous = None;
                precompiled.for_each_replacement(text, |start, end, replacement| {
                    edits.extend(text[previous.unwrap_or(0)..start].chars().map(|c| (c, 0)));
                    let original_len = text[start..end].chars().count();
                    let replacement_len = replacement.chars().count();
                    edits.extend(replacement.chars().map(|c| (c, 0)));
                    if replacement_len >= original_len {
                        let inserted = replacement_len - original_len;
                        for (_, change) in edits.iter_mut().rev().take(inserted) {
                            *change = 1;
                        }
                    } else if let Some((_, change)) = edits.last_mut() {
                        // Legacy SentencePiece alignment charges a deletion to the
                        // previous emitted character, even across replacement spans.
                        *change -= (original_len - replacement_len) as isize;
                    }
                    previous = Some(end);
                });
                let Some(previous) = previous else {
                    return Ok(false);
                };
                edits.extend(text[previous..].chars().map(|c| (c, 0)));
                let sources: Vec<_> = text
                    .char_indices()
                    .map(|(start, _)| self.input.source_byte(start))
                    .collect();
                for (c, source) in project_character_edits(edits, &sources)? {
                    self.character(c, source);
                }
            }
        }
        Ok(true)
    }

    fn copy_chars<I: IntoIterator<Item = char>>(&mut self, transform: impl Fn(char) -> I) {
        let input = self.input;
        for (start, c) in input.text.char_indices() {
            let source = input.source_byte(start);
            for replacement in transform(c) {
                self.character(replacement, source);
            }
        }
    }

    fn copy(&mut self, start: usize, end: usize) {
        let input = self.input;
        self.text.push_str(&input.text[start..end]);
        self.sources
            .extend((start..end).map(|position| input.source_byte(position)));
    }

    fn replacement(&mut self, text: &str, source: SourceRange) {
        self.text.push_str(text);
        self.sources.extend(std::iter::repeat_n(source, text.len()));
    }

    fn character(&mut self, c: char, source: SourceRange) {
        self.replacement(c.encode_utf8(&mut [0; 4]), source);
    }
}

#[cfg(feature = "normalizers")]
fn normalize_unicode(
    chars: impl IntoIterator<Item = (char, SourceRange)>,
    compatible: bool,
    recompose: bool,
) -> Result<Vec<(char, SourceRange)>> {
    // Keep the released normalizer's positional edits, using the current
    // normalizer's Unicode tables. Zero consumes one input character, one
    // appends a character, and a negative value also consumes the characters
    // combined into this replacement.
    let mut decomposed = Vec::new();
    let mut sources = Vec::new();
    for (c, source) in chars {
        sources.push(source);
        let mut change = 0;
        let append = |next| {
            decomposed.push((next, change));
            change = 1;
        };
        if compatible {
            decompose_compatible(c, append);
        } else {
            decompose_canonical(c, append);
        }
    }

    let mut mark_start = 0;
    for end in 0..decomposed.len() {
        if canonical_combining_class(decomposed[end].0) == 0 {
            decomposed[mark_start..end].sort_by_key(|&(c, _)| canonical_combining_class(c));
            mark_start = end + 1;
        }
    }
    decomposed[mark_start..].sort_by_key(|&(c, _)| canonical_combining_class(c));

    let edits = if recompose {
        recompose_unicode(decomposed)
    } else {
        decomposed
    };
    project_character_edits(edits, &sources)
}

#[cfg(feature = "normalizers")]
fn project_character_edits(
    edits: Vec<(char, isize)>,
    sources: &[SourceRange],
) -> Result<Vec<(char, SourceRange)>> {
    let mut consumed = 0usize;
    edits
        .into_iter()
        .map(|(c, change)| {
            let source = if change > 0 {
                consumed
                    .checked_sub(1)
                    .and_then(|index| sources.get(index).copied())
                    .unwrap_or((0, 0))
            } else {
                let source = sources
                    .get(consumed)
                    .copied()
                    .ok_or("normalization consumes more characters than the input")?;
                consumed = (consumed + 1 + change.unsigned_abs()).min(sources.len());
                source
            };
            Ok((c, source))
        })
        .collect()
}

#[cfg(feature = "normalizers")]
fn recompose_unicode(decomposed: Vec<(char, isize)>) -> Vec<(char, isize)> {
    let mut output = Vec::<(char, isize)>::with_capacity(decomposed.len());
    let mut starter: Option<usize> = None;
    let mut last_class = 0;
    for (c, change) in decomposed {
        let class = canonical_combining_class(c);
        if let Some(index) = starter
            && (last_class == 0 || last_class < class)
            && let Some(composed) = compose(output[index].0, c)
        {
            output[index] = (composed, output[index].1 + change - 1);
            continue;
        }
        if class == 0 {
            starter = Some(output.len());
        }
        output.push((c, change));
        last_class = class;
    }
    output
}
