//! Byte provenance for encoding calls that request alignment metadata.

use std::borrow::Cow;

#[cfg(feature = "normalizers")]
use unicode_categories::UnicodeCategories;
#[cfg(feature = "normalizers")]
use unicode_normalization::char::{
    canonical_combining_class, compose, decompose_canonical, decompose_compatible,
};

use super::normalizer::{Normalize, Normalizer};
use crate::normalizers::metaspace::PrependScheme;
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
        let normalized = normalizer.normalize(&aligned.text, offset)?;
        match normalized {
            Cow::Borrowed(text) => {
                if text.as_ptr() == aligned.text.as_ptr() && text.len() == aligned.text.len() {
                    continue;
                }
                // The only borrowing rewrite is Strip, which returns an input subslice.
                let start = if text.is_empty() {
                    0
                } else {
                    text.as_ptr() as usize - aligned.text.as_ptr() as usize
                };
                let sources = (start..start + text.len())
                    .map(|position| aligned.source_byte(position))
                    .collect();
                aligned = AlignedText {
                    text: Cow::Owned(text.to_owned()),
                    sources: Some(sources),
                };
            }
            Cow::Owned(text) => {
                let mut rewrite = Rewrite {
                    input: &aligned,
                    expected: &text,
                    sources: Vec::with_capacity(text.len()),
                    matches: true,
                };
                rewrite.record(normalizer, offset)?;
                if !rewrite.matches || rewrite.sources.len() != text.len() {
                    return Err(format!("source ranges disagree with {normalizer:?} output").into());
                }
                let sources = rewrite.sources;
                aligned = AlignedText {
                    text: Cow::Owned(text),
                    sources: Some(sources),
                };
            }
        }
    }
    Ok(aligned)
}

/// Records the normalizer's edits against its actual output, keeping the regular
/// normalization path as the authority on which text the model sees.
struct Rewrite<'a, 'input> {
    input: &'a AlignedText<'input>,
    expected: &'a str,
    sources: Vec<SourceRange>,
    matches: bool,
}

impl Rewrite<'_, '_> {
    fn record(&mut self, normalizer: &Normalizer, offset: usize) -> Result<()> {
        let input = self.input;
        let text = input.text.as_ref();
        match normalizer {
            Normalizer::Strip(_) => unreachable!("Strip always borrows"),
            Normalizer::Lowercase(_) => self.copy_chars(|c| c.to_lowercase()),
            Normalizer::Prepend(prepend) => {
                let first = self.input.source_byte(0);
                self.replacement(&prepend.prepend, first);
                self.copy(0, text.len());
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
                let delimiter = metaspace.delimiter();
                let scheme = metaspace.prepend();
                if metaspace.drop_whitespace() {
                    let opens_sequence = offset == 0 && !text.starts_with(char::is_whitespace);
                    for (index, word) in text.split_whitespace().enumerate() {
                        let start = word.as_ptr() as usize - text.as_ptr() as usize;
                        if should_prepend(scheme, opens_sequence && index == 0)
                            && !word.starts_with(delimiter)
                        {
                            self.character(delimiter, self.input.source_byte(start));
                        }
                        self.copy(start, start + word.len());
                    }
                } else {
                    if should_prepend(scheme, offset == 0)
                        && !text.starts_with(' ')
                        && !text.starts_with(delimiter)
                    {
                        self.character(delimiter, self.input.source_byte(0));
                    }
                    self.copy_chars(|c| std::iter::once(if c == ' ' { delimiter } else { c }));
                }
            }
            Normalizer::Replace(replace) => {
                let mut previous = 0;
                replace.for_each_match(text, |start, end| {
                    self.copy(previous, start);
                    // The legacy replacement is attached to the last consumed character.
                    // A zero-width match is attached to the preceding character, if any.
                    let source = end
                        .checked_sub(1)
                        .map_or((0, 0), |position| self.input.source_byte(position));
                    self.replacement(&replace.content, source);
                    previous = end;
                })?;
                self.copy(previous, text.len());
            }
            #[cfg(feature = "normalizers")]
            Normalizer::StripAccents(strip) => {
                self.copy_chars(|c| (!strip.is_combining_mark(c)).then_some(c));
            }
            #[cfg(feature = "normalizers")]
            Normalizer::Nmt(_) => {
                use crate::normalizers::unicode::{nmt_removes, nmt_to_space};
                self.copy_chars(|c| (!nmt_removes(c)).then(|| nmt_to_space(c)));
            }
            #[cfg(feature = "normalizers")]
            Normalizer::Bert(bert) => {
                use crate::normalizers::bert::{
                    clean_text_map, clean_text_removes, is_chinese_char,
                };

                let mut cleaned = Vec::new();
                for (start, c) in text.char_indices() {
                    if bert.clean_text && clean_text_removes(c) {
                        continue;
                    }
                    let source = self.input.source_byte(start);
                    let c = if bert.clean_text {
                        clean_text_map(c)
                    } else {
                        c
                    };
                    if bert.handle_chinese_chars && is_chinese_char(c) {
                        cleaned.extend([(' ', source), (c, source), (' ', source)]);
                    } else {
                        cleaned.push((c, source));
                    }
                }
                let strip_accents = bert.strip_accents.unwrap_or(bert.lowercase);
                if strip_accents {
                    cleaned = normalize_unicode(cleaned, false, false)?;
                }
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
                let mut previous = 0;
                precompiled.for_each_replacement(text, |start, end, replacement| {
                    edits.extend(text[previous..start].chars().map(|c| (c, 0)));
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
                    previous = end;
                });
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
        Ok(())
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
        self.check(&input.text.as_bytes()[start..end]);
        self.sources
            .extend((start..end).map(|position| input.source_byte(position)));
    }

    fn replacement(&mut self, text: &str, source: SourceRange) {
        self.check(text.as_bytes());
        self.sources.extend(std::iter::repeat_n(source, text.len()));
    }

    fn character(&mut self, c: char, source: SourceRange) {
        self.replacement(c.encode_utf8(&mut [0; 4]), source);
    }

    fn check(&mut self, bytes: &[u8]) {
        let start = self.sources.len();
        self.matches &= self.expected.as_bytes().get(start..start + bytes.len()) == Some(bytes);
    }
}

fn should_prepend(scheme: PrependScheme, opens_sequence: bool) -> bool {
    match scheme {
        PrependScheme::Always => true,
        PrependScheme::First => opens_sequence,
        PrependScheme::Never => false,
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
