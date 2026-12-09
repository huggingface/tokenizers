//! Byte provenance for encoding calls that request alignment metadata.

use std::borrow::Cow;
use std::ops::Range;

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
use super::{PieceNormalizer, PreTokenizerScratch, Span};
use crate::tokenizer::Result;
use crate::utils::byte_level::BYTES_CHAR_LOOKUP;

type SourceRange = (usize, usize);

pub(super) struct AlignedText<'a> {
    pub(super) text: Cow<'a, str>,
    // One original byte range per output byte. None means the text is unchanged.
    sources: Option<Vec<SourceRange>>,
}

impl<'a> From<Cow<'a, str>> for AlignedText<'a> {
    fn from(text: Cow<'a, str>) -> Self {
        Self {
            text,
            sources: None,
        }
    }
}

impl AlignedText<'_> {
    pub(super) fn map_range(&self, start: usize, end: usize) -> SourceRange {
        debug_assert!(start <= end && end <= self.text.len());
        let Some(sources) = &self.sources else {
            // A byte-level symbol may start or end inside a UTF-8 character.
            return (
                self.text.floor_char_boundary(start),
                self.text.ceil_char_boundary(end),
            );
        };
        if start == end {
            let point = sources.get(start).map_or_else(
                || sources.last().map_or(0, |range| range.1),
                |range| range.0,
            );
            return (point, point);
        }

        let mut covered = sources[start];
        for &(next_start, next_end) in &sources[start + 1..end] {
            covered.0 = covered.0.min(next_start);
            covered.1 = covered.1.max(next_end);
        }
        covered
    }

    fn source_byte(&self, position: usize) -> SourceRange {
        self.map_range(position, position + 1)
    }

    fn source_characters(&self) -> impl Iterator<Item = (char, SourceRange)> {
        self.text
            .char_indices()
            .map(|(start, ch)| (ch, self.source_byte(start)))
    }
}

/// Run exactly the regular normalizers, recording how each output byte projects
/// back to this chunk of the original input.
pub(super) fn normalize_aligned<'a>(
    normalizers: &[Normalizer],
    input: &'a str,
) -> Result<AlignedText<'a>> {
    let mut aligned = AlignedText::from(Cow::Borrowed(input));
    for normalizer in normalizers {
        let mut rewrite = Rewrite {
            input: &aligned,
            text: String::new(),
            sources: Vec::new(),
        };
        if rewrite.apply(normalizer)? {
            let Rewrite { text, sources, .. } = rewrite;
            aligned = AlignedText {
                text: Cow::Owned(text),
                sources: Some(sources),
            };
        }
    }
    Ok(aligned)
}

/// Rewrite one piece after added-token extraction. Its source ranges are still
/// relative to the original chunk, like the ranges in `input`.
pub(super) fn normalize_piece_aligned<'a>(
    normalizer: &PieceNormalizer,
    input: &'a AlignedText<'_>,
    piece: Range<usize>,
    opens_sequence: bool,
    scratch: &mut PreTokenizerScratch,
    words: &mut Vec<Span>,
) -> AlignedText<'a> {
    let piece_start = piece.start;
    let mut rewrite = Rewrite {
        input,
        text: String::new(),
        sources: Vec::new(),
    };
    normalizer.rewrite(
        &input.text[piece],
        opens_sequence,
        scratch,
        words,
        |range, character| {
            let start = piece_start + range.start;
            match character {
                Some(character) => rewrite.character(character, input.source_byte(start)),
                None => rewrite.copy(start, piece_start + range.end),
            }
        },
    );
    AlignedText {
        text: Cow::Owned(rewrite.text),
        sources: Some(rewrite.sources),
    }
}

/// Emits normalized text together with the source range of each byte.
struct Rewrite<'a, 'input> {
    input: &'a AlignedText<'input>,
    text: String,
    sources: Vec<SourceRange>,
}

impl Rewrite<'_, '_> {
    fn apply(&mut self, normalizer: &Normalizer) -> Result<bool> {
        let input = self.input;
        let text = input.text.as_ref();
        match normalizer {
            Normalizer::Strip(strip) => {
                let trimmed = strip.normalize(text)?;
                if trimmed.len() == text.len() {
                    return Ok(false);
                }
                if !trimmed.is_empty() {
                    let start = trimmed.as_ptr() as usize - text.as_ptr() as usize;
                    self.copy(start, start + trimmed.len());
                }
            }
            Normalizer::Lowercase(_) => return Ok(self.map_characters(char::to_lowercase)),
            Normalizer::Prepend(prepend) => {
                let normalized = prepend.normalize(text)?;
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
            Normalizer::Replace(replace) => {
                let mut previous = None;
                replace.for_each_match(text, |start, end| {
                    self.copy(previous.unwrap_or(0), start);
                    // Legacy replacement maps to the last consumed byte, or the
                    // preceding byte for a zero-width match.
                    let source = end
                        .checked_sub(1)
                        .map_or((0, 0), |position| input.source_byte(position));
                    self.replacement(&replace.content, source);
                    previous = Some(end);
                })?;
                let Some(end) = previous else {
                    return Ok(false);
                };
                self.copy(end, text.len());
            }
            #[cfg(feature = "normalizers")]
            Normalizer::StripAccents(strip) => {
                return Ok(self.map_characters(|c| (!strip.is_combining_mark(c)).then_some(c)));
            }
            #[cfg(feature = "normalizers")]
            Normalizer::Nmt(_) => {
                use crate::normalizers::unicode::{nmt_removes, nmt_to_space};

                return Ok(self.map_characters(|c| (!nmt_removes(c)).then(|| nmt_to_space(c))));
            }
            #[cfg(feature = "normalizers")]
            Normalizer::Bert(bert) => {
                let strip_accents = bert.strips_accents();
                if bert.is_noop(text, strip_accents) {
                    return Ok(false);
                }
                let cleaned = bert.clean(input.source_characters());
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
                for (c, source) in
                    normalize_unicode(input.source_characters(), compatible, recompose)?
                {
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
                    let written = edits.len();
                    edits.extend(replacement.chars().map(|c| (c, 0)));
                    let replacement_len = edits.len() - written;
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
                let sources: Vec<_> = input
                    .source_characters()
                    .map(|(_, source)| source)
                    .collect();
                for (c, source) in project_character_edits(edits, &sources)? {
                    self.character(c, source);
                }
            }
        }
        Ok(true)
    }

    fn map_characters<I: IntoIterator<Item = char>>(
        &mut self,
        transform: impl Fn(char) -> I,
    ) -> bool {
        if self.input.text.chars().all(|c| {
            let mut mapped = transform(c).into_iter();
            mapped.next() == Some(c) && mapped.next().is_none()
        }) {
            return false;
        }
        for (c, source) in self.input.source_characters() {
            for replacement in transform(c) {
                self.character(replacement, source);
            }
        }
        true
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::normalizers::utils::Lowercase;
    use crate::piece_normalizers::metaspace::{Metaspace, PrependScheme, WhitespaceMatch};

    #[test]
    fn piece_normalization_composes_source_offsets() {
        let input =
            normalize_aligned(&[Normalizer::Lowercase(Lowercase)], "Xİ A B\u{a0}C ").unwrap();
        let piece = input.text.find('a').unwrap()..input.text.len();
        let mut scratch = PreTokenizerScratch::default();
        let mut words = Vec::new();
        for (whitespace, text, ranges) in [
            (
                WhitespaceMatch::OnlySpace,
                "a▁b\u{a0}c▁",
                [(1..4, (5, 6)), (8..11, (10, 11))],
            ),
            (
                WhitespaceMatch::AnyUnicode,
                "a▁b▁c",
                [(1..4, (6, 7)), (5..8, (9, 10))],
            ),
        ] {
            let normalizer =
                PieceNormalizer::Metaspace(Metaspace::new('▁', PrependScheme::Never, whitespace));
            let aligned = normalize_piece_aligned(
                &normalizer,
                &input,
                piece.clone(),
                false,
                &mut scratch,
                &mut words,
            );
            assert_eq!(aligned.text, text);
            for (range, source) in ranges {
                assert_eq!(aligned.map_range(range.start, range.end), source);
            }
        }

        let normalizer = PieceNormalizer::PrefixSpace(Default::default());
        let aligned =
            normalize_piece_aligned(&normalizer, &input, piece, false, &mut scratch, &mut words);
        assert_eq!(aligned.text, " a b\u{a0}c ");
        assert_eq!(aligned.map_range(0, 2), (4, 5));
    }
}
