use std::collections::{BTreeMap, HashMap};
use std::iter::Enumerate;
use std::sync::Arc;
use std::vec::IntoIter;

#[cfg(feature = "unigram")]
use crate::models::unigram::{Unigram, UnigramScratch};
#[cfg(feature = "wordlevel")]
use crate::models::wordlevel::WordLevel;
#[cfg(feature = "wordpiece")]
use crate::models::wordpiece::{WordPiece, WordPieceScratch};
pub use crate::pipeline::encode_options::EncodeOptions;
pub use crate::pipeline::encode_options::Override;
use crate::utils::truncation::truncate_sequences;
use crate::{
    Decoder, PaddingParams, TruncationParams,
    models::bpe::{BPE, BpeScratch},
    pad_encodings,
    pipeline::scratch_pool::{EncodeScratch, ScratchPool},
    tokenizer::Decode as _,
    vocab::bucket_added_vocabulary::AddedVocabulary as BucketAddedVocabulary,
};
#[cfg(feature = "parallelism")]
pub use parallel::PARALLEL_MIN_BYTES;
#[cfg(feature = "parallelism")]
use parallel::StreamingIter;

use super::Result;

pub mod encode_options;
#[cfg(feature = "parallelism")]
mod parallel;
mod scratch_pool;

pub use bitcannon::Span;

mod aligned_normalizer;
mod normalizer;
mod post_processor;
mod pre_tokenizer;

pub use normalizer::{Normalize, Normalizer, NormalizerChain, normalize_all};
pub use post_processor::{PostProcessor, Template, TrimOffsets};
pub use pre_tokenizer::{PreTokenize, PreTokenizer, PreTokenizerScratch, PreTokens};
pub(crate) use pre_tokenizer::{split_delimiter, split_matches};

/// An output token. Carries only the vocabulary `id`, since offsets and the token
/// string are dropped, which is all an encode-only caller needs.
///
/// TODO: For RC0 this is abolutely fine. For v1, we need an enum, Token or Encoding, which can
/// both be outputed by the pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(transparent)]
pub struct Token(u32);

impl Token {
    /// The vocabulary id this token stands for.
    pub const fn id(self) -> u32 {
        self.0
    }

    pub const fn cast_slice(slice: &[Self]) -> &[u32] {
        // SAFETY: `Token` is `repr(transparent)` over u32
        unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u32>(), slice.len()) }
    }
}

impl From<u32> for Token {
    fn from(value: u32) -> Self {
        Self(value)
    }
}

impl From<Token> for u32 {
    fn from(value: Token) -> Self {
        value.0
    }
}

/// Compares a token against a bare id, so a caller can assert against `[u32]`
/// without mapping the ids out first.
impl PartialEq<u32> for Token {
    fn eq(&self, id: &u32) -> bool {
        self.0 == *id
    }
}

impl PartialEq<Token> for u32 {
    fn eq(&self, token: &Token) -> bool {
        *self == token.0
    }
}

/// Finds special/added tokens in a text segment so the pipeline can carve them
/// out before running the model.
pub trait PatternMatcher {
    /// Return the first special or added token in `input` as `Some(((start, end), id))`, where
    /// `start..end` is its byte range.
    ///
    /// Set `normalized` to true when the text is normalized.
    /// Set `encode_special_tokens` to `true` to treat special tokens as plain text and encode
    /// them through the tokenizer model, or `false` to extract them.
    ///
    /// Returns `None` if there are no added tokens left in `input`.
    fn extract_next(
        &self,
        full_input: &str,
        search_offset: usize,
        normalized: bool,
        encode_special_tokens: bool,
    ) -> Option<((usize, usize), u32)>;
}

/// A piece of the input produced by [`SpecialSegmentIterator`].
pub enum Segment<'a> {
    /// Ordinary text still to be (optonally normalized), pre-tokenized and run through the model.
    /// input_offset is the start position of `text` in the input
    Text { text: &'a str, input_offset: usize },
    /// A matched special token, identified by its vocabulary id.
    SpecialToken(u32),
}

/// Splits `input` into [`Segment`]s, in order: runs of ordinary text
/// ([`Segment::Text`]) interleaved with the special tokens
/// ([`Segment::SpecialToken`]) matched by the [`PatternMatcher`].
///
/// ```ignore
/// for segment in SpecialSegmentIterator::new(input, pattern_matcher, false, false) {
///     match segment {
///         Segment::SpecialToken(id) => { /* emit the special token */ }
///         Segment::Text { text, input_offset } => { /* tokenize this chunk */ }
///     }
/// }
/// ```
pub struct SpecialSegmentIterator<'a, 'b, M: PatternMatcher> {
    /// The chunk of text from which we want to extract special tokens
    input: &'a str,
    /// Implementor of [`PatternMatcher`] - the engine to match special tokens
    pattern_matcher: &'b M,
    /// Whether the input is normalized
    normalized: bool,
    /// [`EncodeOptions::encode_special_tokens`], forwarded to `extract_next` on every match
    encode_special_tokens: bool,
    offset: usize,
    pending: Option<u32>,
}

impl<'a, 'b, M: PatternMatcher> SpecialSegmentIterator<'a, 'b, M> {
    /// Create a new iterator over [`Segment`] of the [`input`].
    /// This iterator will yield [`Segment`] in order.
    pub fn new(
        input: &'a str,
        pattern_matcher: &'b M,
        normalized: bool,
        encode_special_tokens: bool,
    ) -> Self {
        Self {
            input,
            pattern_matcher,
            normalized,
            encode_special_tokens,
            pending: None,
            offset: 0,
        }
    }
}

impl<'a, 'b, M: PatternMatcher> Iterator for SpecialSegmentIterator<'a, 'b, M> {
    type Item = Segment<'a>;

    /// Get the next segment of the input.
    fn next(&mut self) -> Option<Self::Item> {
        // take resets the pending option to None
        if let Some(special_token) = self.pending.take() {
            return Some(Segment::SpecialToken(special_token));
        }

        let remaining_input = &self.input[self.offset..];
        if remaining_input.is_empty() {
            // We've processed all the input string, return
            return None;
        }
        if let Some(((start, end), token)) = self.pattern_matcher.extract_next(
            self.input,
            self.offset,
            self.normalized,
            self.encode_special_tokens,
        ) {
            // `extract_next` positions are absolute in `input`, not relative to `offset`.
            let before_token = &self.input[self.offset..start];
            let input_offset = self.offset;
            self.offset = end;
            if !before_token.is_empty() {
                // The iterator returns segments in order: we need to return the chunk of text and then the special token.
                // Store the special token to return in the next call and return a [`Segment::Text`]
                self.pending = Some(token);
                return Some(Segment::Text {
                    text: before_token,
                    input_offset,
                });
            } else {
                return Some(Segment::SpecialToken(token));
            }
        }
        let input_offset = self.offset;
        self.offset = self.input.len();
        Some(Segment::Text {
            text: remaining_input,
            input_offset,
        })
    }
}

struct TokenizerInner {
    added_vocabulary: BucketAddedVocabulary,
    normalizers: Vec<Normalizer>,
    pre_tokenizer: PreTokenizer,
    model: Model,
    post_processor: PostProcessor,
    decoder: Option<Decoder>,
    /// Lowest id owned by the added vocabulary, or `u32::MAX` when there is none.
    /// Allows to skip the added vocabulary lookup if the token id is lower than this value.
    added_id_min: u32,
    /// The model + added tokens vocab size
    total_vocab_size: usize,
    /// Which token plays which role (`"eos_token"` -> `"</s>"`), so a `tokenizer.json` can carry
    /// the special-token metadata that used to need a separate `tokenizer_config.json`. Empty
    /// when the config declares none. `BTreeMap` so the writer emits a stable key order.
    role_to_token: BTreeMap<String, String>,
    /// Padding configuration, overridden per call by [`EncodeOptions::padding`].
    padding: Option<PaddingParams>,
    /// Truncation configuration, overridden per call by [`EncodeOptions::truncation`].
    truncation: Option<TruncationParams>,
    /// Pool of scratch buffers. Scratch buffers hold intermediate state (cache, intermediate buffers, etc) required by the tokenization algorithms.
    scratch_pool: ScratchPool,
}

/// Experimental encode-only pipeline built from a [`Tokenizer`]. Runs the same
/// stages over borrowed ranges to avoid the reference path's allocations.
#[derive(Clone)]
pub struct Tokenizer {
    inner: Arc<TokenizerInner>,
}

// comptime verification that Tokenizer is Send + Sync
const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Tokenizer>();
};

impl Tokenizer {
    /// This is the new "constructor" we expose.
    ///
    /// `added_vocabulary` must already have had its tokens replayed *against the concrete model and
    /// in the order of the config*, because `add_tokens` reuses a model id when the token is
    /// already in the vocabulary; doing it later, or out of order, moves ids silently.
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        added_vocabulary: BucketAddedVocabulary,
        normalizers: Vec<Normalizer>,
        pre_tokenizer: PreTokenizer,
        model: Model,
        post_processor: PostProcessor,
        decoder: Option<Decoder>,
        role_to_token: BTreeMap<String, String>,
        padding: Option<PaddingParams>,
        truncation: Option<TruncationParams>,
    ) -> Self {
        let added_id_min = added_vocabulary
            .get_added_tokens_decoder()
            .keys()
            .copied()
            .min()
            .unwrap_or(u32::MAX);
        let added_outside_model = added_vocabulary
            .get_vocab()
            .keys()
            .filter(|token| model.token_to_id(token).is_none())
            .count();
        let total_vocab_size = model.get_vocab_size() + added_outside_model;
        Self {
            inner: Arc::new(TokenizerInner {
                added_vocabulary,
                normalizers,
                pre_tokenizer,
                model,
                post_processor,
                decoder,
                added_id_min,
                total_vocab_size,
                role_to_token,
                padding,
                truncation,
                scratch_pool: ScratchPool::new(),
            }),
        }
    }

    pub(crate) fn resolve_padding<'a>(
        &'a self,
        padding_override: &'a Override<PaddingParams>,
    ) -> Option<&'a PaddingParams> {
        match padding_override {
            Override::InheritConfig => self.inner.padding.as_ref(),
            Override::Off => None,
            Override::With(params) => Some(params),
        }
    }

    pub(crate) fn resolve_truncation<'a>(
        &'a self,
        truncation_override: &'a Override<TruncationParams>,
    ) -> Option<&'a TruncationParams> {
        match truncation_override {
            Override::InheritConfig => self.inner.truncation.as_ref(),
            Override::Off => None,
            Override::With(params) => Some(params),
        }
    }
}
#[derive(Clone)]
#[non_exhaustive]
pub enum Input {
    Single(String),
    Pair(String, String),
}

#[derive(Clone)]
#[non_exhaustive]
pub enum Inputs {
    Single(Input),
    Batch(Vec<Input>),
}

impl Inputs {
    fn as_slice(&self) -> &[Input] {
        match self {
            Self::Single(s) => std::slice::from_ref(s),
            Self::Batch(b) => b,
        }
    }

    fn len(&self) -> usize {
        self.as_slice().len()
    }
}

impl<'a> IntoIterator for &'a Inputs {
    type Item = &'a Input;
    type IntoIter = std::slice::Iter<'a, Input>;

    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

impl From<String> for Inputs {
    fn from(s: String) -> Self {
        Self::Single(Input::Single(s))
    }
}

impl From<&str> for Inputs {
    fn from(s: &str) -> Self {
        Self::Single(Input::Single(s.to_owned()))
    }
}

impl From<&String> for Inputs {
    fn from(s: &String) -> Self {
        Self::Single(Input::Single(s.to_owned()))
    }
}

impl From<Vec<String>> for Inputs {
    fn from(b: Vec<String>) -> Self {
        Self::Batch(b.into_iter().map(Input::Single).collect())
    }
}

impl From<&[&str]> for Inputs {
    fn from(b: &[&str]) -> Self {
        Self::Batch(b.iter().map(|s| Input::Single((*s).to_owned())).collect())
    }
}

impl From<Vec<&str>> for Inputs {
    fn from(b: Vec<&str>) -> Self {
        Self::Batch(b.into_iter().map(|s| Input::Single(s.to_owned())).collect())
    }
}

impl From<(String, String)> for Inputs {
    fn from(p: (String, String)) -> Self {
        Self::Single(Input::Pair(p.0, p.1))
    }
}

impl From<(&str, &str)> for Inputs {
    fn from(p: (&str, &str)) -> Self {
        Self::Single(Input::Pair(p.0.to_owned(), p.1.to_owned()))
    }
}

impl From<(&String, &String)> for Inputs {
    fn from(p: (&String, &String)) -> Self {
        Self::Single(Input::Pair(p.0.to_owned(), p.1.to_owned()))
    }
}

impl From<Vec<(String, String)>> for Inputs {
    fn from(b: Vec<(String, String)>) -> Self {
        Self::Batch(b.into_iter().map(|p| Input::Pair(p.0, p.1)).collect())
    }
}

impl From<&[(&str, &str)]> for Inputs {
    fn from(b: &[(&str, &str)]) -> Self {
        Self::Batch(
            b.iter()
                .map(|(s1, s2)| Input::Pair((*s1).to_owned(), (*s2).to_owned()))
                .collect(),
        )
    }
}

enum HandleState {
    Blocking(Enumerate<IntoIter<Result<Encoding>>>),
    #[cfg(feature = "parallelism")]
    Streaming(StreamingIter),
}

pub struct EncodeHandle {
    state: HandleState,
    padding: Option<PaddingParams>,
}

impl EncodeHandle {
    /// Fully computed results, for the serial case
    fn blocking(results: Vec<Result<Encoding>>, padding: Option<PaddingParams>) -> Self {
        Self {
            state: HandleState::Blocking(results.into_iter().enumerate()),
            padding,
        }
    }

    #[cfg(feature = "parallelism")]
    fn streaming(it: StreamingIter, padding: Option<PaddingParams>) -> Self {
        Self {
            state: HandleState::Streaming(it),
            padding,
        }
    }

    fn len(&self) -> usize {
        match &self.state {
            HandleState::Blocking(it) => it.len(),
            #[cfg(feature = "parallelism")]
            HandleState::Streaming(it) => it.len(),
        }
    }
}

impl EncodeHandle {
    /// Wait for all scheduled encoding to finish
    ///
    /// Returns in input order
    pub fn wait(mut self) -> Result<Vec<Encoding>> {
        let padding = self.padding.take();
        // XXX: `Vec::new` does not allocate anything when capacity == 0, so creating empty
        // Encodings should not allocate anything either
        let mut out = vec![Encoding::empty(); self.len()];
        for (seq, res) in self {
            out[seq] = res?;
        }
        if let Some(params) = padding {
            pad_encodings(&mut out, &params)?;
        }
        Ok(out)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Encoding {
    pub(crate) ids: Vec<Token>,
    /// `None` if every token has type id 0
    pub(crate) type_ids: Option<Vec<u8>>,
    /// `None` if the encoding is not padded (mask is all ones)
    pub(crate) attention_mask: Option<Vec<u8>>,
    pub(crate) alignment: Option<Box<Alignment>>,
}

/// Source positions for each token. Offsets use byte indices in a Rust encoding.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Alignment {
    pub offsets: Vec<(usize, usize)>,
    pub word_ids: Vec<Option<u32>>,
    pub sequence_ids: Vec<Option<usize>>,
}

impl Alignment {
    fn append(&mut self, tokens: Vec<AlignedToken>, sequence: usize) -> Vec<Token> {
        tokens
            .into_iter()
            .map(|token| {
                self.offsets.push(token.offsets);
                self.word_ids.push(Some(token.word));
                self.sequence_ids.push(Some(sequence));
                token.id
            })
            .collect()
    }

    pub(crate) fn pad(&mut self, count: usize, left: bool) {
        fn insert<T: Copy>(items: &mut Vec<T>, value: T, count: usize, left: bool) {
            if left {
                items.splice(0..0, std::iter::repeat_n(value, count));
            } else {
                items.resize(items.len() + count, value);
            }
        }
        insert(&mut self.offsets, (0, 0), count, left);
        insert(&mut self.word_ids, None, count, left);
        insert(&mut self.sequence_ids, None, count, left);
    }

    /// Find the first token covering `pos` within `sequence_index`.
    pub fn char_to_token(&self, pos: usize, sequence_index: usize) -> Option<usize> {
        self.offsets
            .iter()
            .zip(&self.sequence_ids)
            .position(|(&(start, end), &seq)| {
                seq == Some(sequence_index) && (start..end).contains(&pos)
            })
    }

    /// Find the word covering `pos` within `sequence_index`.
    pub fn char_to_word(&self, pos: usize, sequence_index: usize) -> Option<u32> {
        self.token_to_word(self.char_to_token(pos, sequence_index)?)
    }

    /// Return the source offset range for `token_index`, or `None` for special/padding tokens.
    pub fn token_to_chars(&self, token_index: usize) -> Option<(usize, usize)> {
        self.token_to_sequence(token_index)?;
        self.offsets.get(token_index).copied()
    }

    /// Return the originating sequence index for `token_index`.
    pub fn token_to_sequence(&self, token_index: usize) -> Option<usize> {
        self.sequence_ids.get(token_index).copied().flatten()
    }

    /// Return the originating word index within its sequence for `token_index`.
    pub fn token_to_word(&self, token_index: usize) -> Option<u32> {
        self.word_ids.get(token_index).copied().flatten()
    }

    /// Return the half-open token range covering `word_index` in `sequence_index`.
    pub fn word_to_tokens(&self, word_index: u32, sequence_index: usize) -> Option<(usize, usize)> {
        let mut indices = self
            .word_ids
            .iter()
            .zip(&self.sequence_ids)
            .enumerate()
            .filter_map(|(index, (&word, &seq))| {
                (word == Some(word_index) && seq == Some(sequence_index)).then_some(index)
            });
        let first = indices.next()?;
        let last = indices.next_back().unwrap_or(first);
        Some((first, last + 1))
    }

    /// Return the source offset range covering `word_index` in `sequence_index`.
    pub fn word_to_chars(&self, word_index: u32, sequence_index: usize) -> Option<(usize, usize)> {
        let (start, end) = self.word_to_tokens(word_index, sequence_index)?;
        Some((self.offsets[start].0, self.offsets[end - 1].1))
    }
}

struct AlignedToken {
    id: Token,
    offsets: (usize, usize),
    word: u32,
    // Added tokens can match whitespace absent from their vocabulary spelling.
    matched_whitespace: Option<TrimWhitespace>,
}

#[derive(Clone, Copy)]
struct TrimWhitespace {
    leading: usize,
    trailing: usize,
}

impl TrimWhitespace {
    fn of(text: &str) -> Self {
        let space = crate::utils::byte_level::BYTES_CHAR_LOOKUP[b' ' as usize];
        let is_space = |ch: &char| *ch == space || ch.is_whitespace();
        Self {
            leading: text.chars().take_while(is_space).count(),
            trailing: text.chars().rev().take_while(is_space).count(),
        }
    }
}

/// The segment iterator advances its cursor through a match before yielding the preceding
/// text; track the end of the last yielded segment to recover each segment's byte range.
#[inline]
fn segments_with_ranges<'a, 'b, M: PatternMatcher>(
    mut segments: SpecialSegmentIterator<'a, 'b, M>,
) -> impl Iterator<Item = (Segment<'a>, std::ops::Range<usize>)> + use<'a, 'b, M> {
    let mut end = 0;
    std::iter::from_fn(move || {
        let segment = segments.next()?;
        let start = end;
        end = match &segment {
            Segment::Text { text, input_offset } => input_offset + text.len(),
            Segment::SpecialToken(_) => segments.offset,
        };
        Some((segment, start..end))
    })
}

impl Encoding {
    fn empty() -> Self {
        Self {
            ids: Vec::new(),
            type_ids: None,
            attention_mask: None,
            alignment: None,
        }
    }

    pub fn new(
        ids: Vec<Token>,
        type_ids: Option<Vec<u8>>,
        attention_mask: Option<Vec<u8>>,
    ) -> Self {
        debug_assert!(type_ids.as_ref().is_none_or(|t| t.len() == ids.len()));
        Self {
            ids,
            type_ids,
            attention_mask,
            alignment: None,
        }
    }
}

impl Encoding {
    pub fn is_empty(&self) -> bool {
        self.ids.len() == 0
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn ids(&self) -> &[Token] {
        &self.ids
    }

    pub fn type_ids(&self) -> Option<&[u8]> {
        self.type_ids.as_deref()
    }

    pub fn attention_mask(&self) -> Option<&[u8]> {
        self.attention_mask.as_deref()
    }

    /// Attach alignment metadata to this encoding.
    #[must_use]
    pub fn with_alignment(mut self, alignment: Alignment) -> Self {
        debug_assert_eq!(alignment.offsets.len(), self.ids.len());
        debug_assert_eq!(alignment.word_ids.len(), self.ids.len());
        debug_assert_eq!(alignment.sequence_ids.len(), self.ids.len());
        self.alignment = Some(Box::new(alignment));
        self
    }

    /// Alignment metadata, if requested at encode time.
    pub fn alignment(&self) -> Option<&Alignment> {
        self.alignment.as_deref()
    }

    /// Mutable access to alignment metadata, e.g. for a binding translating byte offsets to char indices.
    pub fn alignment_mut(&mut self) -> Option<&mut Alignment> {
        self.alignment.as_deref_mut()
    }

    /// Half-open byte ranges in the original input, if requested at encode time.
    ///
    /// Multiple tokens may cover the same UTF-8 character. Inserted special and padding
    /// tokens use `(0, 0)`.
    pub fn offsets(&self) -> Option<&[(usize, usize)]> {
        self.alignment
            .as_ref()
            .map(|alignment| alignment.offsets.as_slice())
    }

    /// The word index within its input sequence for each token, if alignment was requested.
    /// Post-processor and padding tokens have no word index.
    pub fn word_ids(&self) -> Option<&[Option<u32>]> {
        self.alignment
            .as_ref()
            .map(|alignment| alignment.word_ids.as_slice())
    }

    /// The origin sequence (0 or 1) for each token, if alignment was requested.
    pub fn sequence_ids(&self) -> Option<&[Option<usize>]> {
        self.alignment
            .as_ref()
            .map(|alignment| alignment.sequence_ids.as_slice())
    }

    /// Find the first token covering byte position `pos` within `sequence_index`.
    pub fn char_to_token(&self, pos: usize, sequence_index: usize) -> Option<usize> {
        self.alignment.as_ref()?.char_to_token(pos, sequence_index)
    }

    /// Find the word covering byte position `pos` within `sequence_index`.
    pub fn char_to_word(&self, pos: usize, sequence_index: usize) -> Option<u32> {
        self.alignment.as_ref()?.char_to_word(pos, sequence_index)
    }

    /// Return the source byte range for `token_index`, or `None` for special/padding tokens.
    pub fn token_to_chars(&self, token_index: usize) -> Option<(usize, usize)> {
        self.alignment.as_ref()?.token_to_chars(token_index)
    }

    /// Return the originating sequence index for `token_index`.
    pub fn token_to_sequence(&self, token_index: usize) -> Option<usize> {
        self.alignment.as_ref()?.token_to_sequence(token_index)
    }

    /// Return the originating word index within its sequence for `token_index`.
    pub fn token_to_word(&self, token_index: usize) -> Option<u32> {
        self.alignment.as_ref()?.token_to_word(token_index)
    }

    /// Return the half-open token range covering `word_index` in `sequence_index`.
    pub fn word_to_tokens(&self, word_index: u32, sequence_index: usize) -> Option<(usize, usize)> {
        self.alignment
            .as_ref()?
            .word_to_tokens(word_index, sequence_index)
    }

    /// Return the source byte range covering `word_index` in `sequence_index`.
    pub fn word_to_chars(&self, word_index: u32, sequence_index: usize) -> Option<(usize, usize)> {
        self.alignment
            .as_ref()?
            .word_to_chars(word_index, sequence_index)
    }
}
/// Iterator yields results in completion order
pub struct HandleIter {
    handle: EncodeHandle,
}

impl Iterator for HandleIter {
    type Item = (usize, Result<Encoding>);

    fn next(&mut self) -> Option<Self::Item> {
        match &mut self.handle.state {
            HandleState::Blocking(it) => it.next(),
            #[cfg(feature = "parallelism")]
            HandleState::Streaming(it) => it.next(),
        }
    }
}

impl IntoIterator for EncodeHandle {
    type Item = (usize, Result<Encoding>);
    type IntoIter = HandleIter;

    fn into_iter(self) -> Self::IntoIter {
        Self::IntoIter { handle: self }
    }
}

impl Tokenizer {
    pub fn get_model(&self) -> &Model {
        &self.inner.model
    }

    pub fn get_pre_tokenizer(&self) -> &PreTokenizer {
        &self.inner.pre_tokenizer
    }

    pub fn get_post_processor(&self) -> &PostProcessor {
        &self.inner.post_processor
    }

    /// The whole flattened normalizer chain, in the order it runs.
    ///
    /// This is for a writer, which needs the members themselves. A config `Sequence` was
    /// flattened on the way in, so what comes back is the concatenation, not the nesting.
    pub fn get_normalizers(&self) -> &[Normalizer] {
        &self.inner.normalizers
    }

    /// The decoder, if the config declared one.
    pub fn get_decoder(&self) -> Option<&Decoder> {
        self.inner.decoder.as_ref()
    }

    /// The added vocabulary, whose `get_added_tokens_decoder` is the `added_tokens` array.
    pub fn get_added_vocabulary(&self) -> &BucketAddedVocabulary {
        &self.inner.added_vocabulary
    }

    /// Which token plays which role, as the config declared it. Empty when it declared none.
    pub fn get_role_to_token(&self) -> &BTreeMap<String, String> {
        &self.inner.role_to_token
    }

    /// The token a role points at, e.g. `get_token_for_role("eos_token")`.
    pub fn get_token_for_role(&self, role: &str) -> Option<&str> {
        self.inner.role_to_token.get(role).map(String::as_str)
    }

    pub fn get_padding(&self) -> Option<&PaddingParams> {
        self.inner.padding.as_ref()
    }

    pub fn get_truncation(&self) -> Option<&TruncationParams> {
        self.inner.truncation.as_ref()
    }

    /// The id of `token`, spelled as [`Self::get_vocab`] returns it.
    ///
    /// A token in both the added vocabulary and the model gets the added vocabulary's id.
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.inner
            .added_vocabulary
            .token_to_id(token)
            .or_else(|| self.inner.model.token_to_id(token))
    }

    /// The token for `id`.
    ///
    /// An id in both the added vocabulary and the model gets the added vocabulary's token.
    pub fn id_to_token(&self, id: u32) -> Option<String> {
        match self.inner.added_vocabulary.id_to_token_bytes(id) {
            Some((bytes, _)) => Some(String::from_utf8_lossy(bytes).into_owned()),
            None => self.inner.model.id_to_token(id),
        }
    }

    /// Each token of the model with its id, plus the added vocabulary when `with_added_tokens`.
    ///
    /// A token in both the added vocabulary and the model gets the added vocabulary's id.
    pub fn get_vocab(&self, with_added_tokens: bool) -> HashMap<String, u32> {
        let mut vocab = self.inner.model.get_vocab();
        if with_added_tokens {
            vocab.extend(self.inner.added_vocabulary.get_vocab());
        }
        vocab
    }

    /// The length of [`Self::get_vocab`], without building the model's vocabulary.
    pub fn get_vocab_size(&self, with_added_tokens: bool) -> usize {
        if with_added_tokens {
            self.inner.total_vocab_size
        } else {
            self.inner.model.get_vocab_size()
        }
    }

    /// Encode `input` into token ids.
    ///
    /// Special tokens are matched in two passes:
    ///  1. on the raw input,
    ///  2. then on each segment after normalization
    ///
    /// This way, special / added tokens declared on raw or normalized text are both caught.
    /// The remaining text is pre-tokenized and run through the model span by span.
    ///
    /// When offsets are requested, each input is processed whole and the handle is ready when
    /// this method returns. Batch inputs can still be processed in parallel.
    pub fn encode(&self, inputs: impl Into<Inputs>, options: &EncodeOptions) -> EncodeHandle {
        let inputs = inputs.into();
        assert!(
            inputs.len() < usize::MAX,
            "we use usize::MAX as a sentinel value for the completion queue, we don't support batches larger than that"
        );
        #[cfg(not(feature = "parallelism"))]
        return EncodeHandle::blocking(
            self.encode_serial(inputs, options),
            self.resolve_padding(&options.padding).cloned(),
        );

        #[cfg(feature = "parallelism")]
        parallel::encode(self, inputs, options)
    }

    fn encode_serial(&self, inputs: Inputs, options: &EncodeOptions) -> Vec<Result<Encoding>> {
        let mut scratch = self.inner.scratch_pool.get(&self.inner.model);
        match inputs {
            Inputs::Single(input) => {
                vec![self.encode_one(input, options, &mut scratch)]
            }
            Inputs::Batch(batch) => {
                let mut output = Vec::with_capacity(batch.len());
                for input in batch {
                    output.push(self.encode_one(input, options, &mut scratch));
                }
                output
            }
        }
    }

    fn encode_one(
        &self,
        input: Input,
        options: &EncodeOptions,
        scratch: &mut EncodeScratch,
    ) -> Result<Encoding> {
        let (a, b) = match &input {
            Input::Single(a) => (a.as_str(), None),
            Input::Pair(a, b) => (a.as_str(), Some(b.as_str())),
        };
        if options.return_offsets {
            return self.encode_with_alignment(a, b, options, scratch);
        }
        // Each side of a pair starts at offset zero.
        let a = self.encode_sequence_with(a, 0, options, scratch)?;
        let b = b
            .map(|text| self.encode_sequence_with(text, 0, options, scratch))
            .transpose()?;
        self.post_process(a, b, options)
    }

    fn encode_with_alignment(
        &self,
        a: &str,
        b: Option<&str>,
        options: &EncodeOptions,
        scratch: &mut EncodeScratch,
    ) -> Result<Encoding> {
        let a_tokens = self.encode_sequence_aligned(a, 0, options, scratch)?;
        let b_tokens = b
            .map(|text| self.encode_sequence_aligned(text, 0, options, scratch))
            .transpose()?;
        let template = self.template(b_tokens.is_some());
        let (mut a_tokens, mut b_tokens) =
            self.truncate_for_template(template, a_tokens, b_tokens, options)?;
        self.trim_byte_level_offsets(a, &mut a_tokens);
        if let Some((text, tokens)) = b.zip(b_tokens.as_mut()) {
            self.trim_byte_level_offsets(text, tokens);
        }

        let mut alignment = Alignment::default();
        if options.add_special_tokens {
            alignment.pad(template.prefix.len(), false);
        }
        let a_ids = alignment.append(a_tokens, 0);
        if options.add_special_tokens {
            alignment.pad(template.infix.len(), false);
        }
        let b_ids = b_tokens.map(|tokens| alignment.append(tokens, 1));
        if options.add_special_tokens {
            alignment.pad(template.suffix.len(), false);
        }

        let mut encoding = Self::apply_template(template, a_ids, b_ids, options);
        debug_assert_eq!(encoding.len(), alignment.offsets.len());
        encoding.alignment = Some(Box::new(alignment));
        Ok(encoding)
    }

    fn trim_byte_level_offsets(&self, input: &str, tokens: &mut [AlignedToken]) {
        let trim = self.inner.post_processor.trim_offsets();
        if trim == TrimOffsets::None {
            return;
        }
        for (index, token) in tokens.iter_mut().enumerate() {
            let Some(TrimWhitespace { leading, trailing }) =
                token.matched_whitespace.or_else(|| {
                    let value = self.inner.model.id_to_token(token.id.id())?;
                    Some(TrimWhitespace::of(&value))
                })
            else {
                continue;
            };
            let (start, end) = &mut token.offsets;
            let preserve_first =
                trim == TrimOffsets::PreservePrefix && leading == 1 && (index == 0 || *start == 0);
            if leading != 0 && !preserve_first {
                *start = input[*start..*end]
                    .char_indices()
                    .nth(leading)
                    .map_or(*end, |(offset, _)| *start + offset);
            }
            if trailing != 0
                && let Some((offset, _)) = input[..*end].char_indices().nth_back(trailing - 1)
            {
                *end = offset.max(*start);
            }
        }
    }

    /// Decode a slice of token ids to a Vec of the tokens' string representation
    pub fn decode_tokens(&self, ids: &[u32], skip_special_tokens: bool) -> Vec<String> {
        ids.iter()
            .filter_map(|&id| {
                if id >= self.inner.added_id_min
                    && let Some((bytes, flags)) = self.inner.added_vocabulary.id_to_token_bytes(id)
                {
                    return (!skip_special_tokens || !flags.special)
                        .then(|| String::from_utf8_lossy(bytes).into_owned());
                }
                self.inner.model.id_to_token(id)
            })
            .collect()
    }

    fn post_process(
        &self,
        s1: Vec<Token>,
        s2: Option<Vec<Token>>,
        options: &EncodeOptions,
    ) -> Result<Encoding> {
        let template = self.template(s2.is_some());
        let (s1, s2) = self.truncate_for_template(template, s1, s2, options)?;
        Ok(Self::apply_template(template, s1, s2, options))
    }

    fn template(&self, is_pair: bool) -> &Template {
        let processor = &self.inner.post_processor;
        if is_pair {
            processor.pair()
        } else {
            processor.single()
        }
    }

    fn truncate_for_template<T>(
        &self,
        template: &Template,
        s1: Vec<T>,
        s2: Option<Vec<T>>,
        options: &EncodeOptions,
    ) -> Result<(Vec<T>, Option<Vec<T>>)> {
        let num_added_specials = if options.add_special_tokens {
            template.n_special()
        } else {
            0
        };
        let truncation = self.resolve_truncation(&options.truncation);
        truncate_sequences(s1, s2, truncation, num_added_specials)
    }

    fn apply_template(
        template: &Template,
        s1: Vec<Token>,
        s2: Option<Vec<Token>>,
        options: &EncodeOptions,
    ) -> Encoding {
        if options.add_special_tokens {
            template.post_process::<true>(s1, s2)
        } else {
            template.post_process::<false>(s1, s2)
        }
    }

    /// Takes the buffer rather than returning one, so a caller that already owns somewhere to put
    /// the ids -- [`Self::encode_into`] -- pays neither an allocation nor a copy for them.
    ///
    /// `offset` is where `input` starts in its sequence: the parallel encoder hands over slices of
    /// a longer sequence, and `PrependScheme::First` needs to know which slice opens it.
    fn encode_sequence_into(
        &self,
        input: &str,
        offset: usize,
        options: &EncodeOptions,
        scratch: &mut EncodeScratch,
        output: &mut Vec<Token>,
    ) -> Result<()> {
        // First, we extract all special tokens from the non-normalized input
        for segment in SpecialSegmentIterator::new(
            input,
            &self.inner.added_vocabulary,
            false,
            options.encode_special_tokens,
        ) {
            match segment {
                Segment::SpecialToken(token) => {
                    output.push(Token::from(token));
                }
                Segment::Text {
                    text: chunk,
                    input_offset,
                } => {
                    let normalized =
                        normalize_all(&self.inner.normalizers, chunk, offset + input_offset)?;

                    // Extract special tokens from the normalized input
                    for segment in SpecialSegmentIterator::new(
                        &normalized,
                        &self.inner.added_vocabulary,
                        true,
                        options.encode_special_tokens,
                    ) {
                        match segment {
                            Segment::SpecialToken(token) => {
                                output.push(Token::from(token));
                            }
                            Segment::Text {
                                text: normalized_chunk,
                                ..
                            } => {
                                // Normalization can grow the text (`Metaspace` widens every space to a 3-byte delimiter),
                                // so the length limit of `pre_tokens` applies to the normalized chunk.
                                let EncodeScratch {
                                    model: model_scratch,
                                    pre_tokens,
                                    split: pre_tokenizer_scratch,
                                } = &mut *scratch;
                                let pre_tokens = self.inner.pre_tokenizer.pre_tokens(
                                    normalized_chunk,
                                    pre_tokenizer_scratch,
                                    pre_tokens,
                                )?;
                                output.reserve(pre_tokens.spans().len());
                                self.inner.model.tokenize_spans(
                                    pre_tokens,
                                    model_scratch,
                                    output,
                                )?;
                            }
                        }
                    }
                }
            };
        }
        Ok(())
    }

    fn encode_sequence_aligned(
        &self,
        input: &str,
        offset: usize,
        options: &EncodeOptions,
        scratch: &mut EncodeScratch,
    ) -> Result<Vec<AlignedToken>> {
        let mut tokens = Vec::new();
        let mut ids = Vec::new();
        let mut offsets = Vec::new();
        let mut word = 0u32;
        let vocab = &self.inner.added_vocabulary;
        let trim = self.inner.post_processor.trim_offsets() != TrimOffsets::None;
        for (segment, range) in segments_with_ranges(SpecialSegmentIterator::new(
            input,
            vocab,
            false,
            options.encode_special_tokens,
        )) {
            let (text, input_offset) = match segment {
                Segment::SpecialToken(id) => {
                    tokens.push(AlignedToken {
                        id: id.into(),
                        offsets: (offset + range.start, offset + range.end),
                        word,
                        matched_whitespace: trim.then(|| TrimWhitespace::of(&input[range])),
                    });
                    word += 1;
                    continue;
                }
                Segment::Text { text, input_offset } => (text, offset + input_offset),
            };
            let aligned =
                aligned_normalizer::normalize_aligned(&self.inner.normalizers, text, input_offset)?;
            let normalized = aligned.text.as_ref();
            let project = |start, end| {
                let (start, end) = aligned.map_range(start, end);
                (input_offset + start, input_offset + end)
            };

            for (segment, range) in segments_with_ranges(SpecialSegmentIterator::new(
                normalized,
                vocab,
                true,
                options.encode_special_tokens,
            )) {
                match segment {
                    Segment::SpecialToken(id) => {
                        tokens.push(AlignedToken {
                            id: id.into(),
                            offsets: project(range.start, range.end),
                            word,
                            matched_whitespace: trim
                                .then(|| TrimWhitespace::of(&normalized[range])),
                        });
                        word += 1;
                    }
                    Segment::Text { text, input_offset } => {
                        let pre_tokens = self.inner.pre_tokenizer.pre_tokens(
                            text,
                            &mut scratch.split,
                            &mut scratch.pre_tokens,
                        )?;
                        for (span, pre_token) in pre_tokens.iter() {
                            self.inner.model.tokenize_with_offsets(
                                pre_token,
                                &mut scratch.model,
                                &mut ids,
                                &mut offsets,
                            )?;
                            debug_assert_eq!(ids.len(), offsets.len());
                            let base = input_offset + span.start as usize;
                            for (id, (start, end)) in ids.drain(..).zip(offsets.drain(..)) {
                                tokens.push(AlignedToken {
                                    id,
                                    offsets: project(base + start, base + end),
                                    word,
                                    matched_whitespace: None,
                                });
                            }
                            word += 1;
                        }
                    }
                }
            }
        }
        Ok(tokens)
    }

    /// [`Self::encode_sequence_into`] into a fresh buffer, for the callers that want one back.
    fn encode_sequence_with(
        &self,
        input: &str,
        offset: usize,
        options: &EncodeOptions,
        scratch: &mut EncodeScratch,
    ) -> Result<Vec<Token>> {
        let mut output = Vec::with_capacity(input.len() / 4);
        self.encode_sequence_into(input, offset, options, scratch, &mut output)?;
        Ok(output)
    }

    /// Encode `input`, appending its ids to `out`.
    ///
    /// The entry point that allocates nothing per call: no `Encoding`, no `Vec<Encoding>` from the
    /// handle, and no copy out of either. [`Self::encode`] is this plus those wrappers, and an
    /// encode-only caller in a loop -- a server, a benchmark -- wants this one.
    ///
    /// Falls back to the general path when the post-processor actually has something to add
    /// around the sequence, since that has to assemble a whole `Encoding` anyway.
    /// Use `encode` to request offsets.
    pub fn encode_into(
        &self,
        input: &str,
        options: &EncodeOptions,
        out: &mut Vec<Token>,
    ) -> Result<()> {
        if options.return_offsets {
            return Err("use encode instead of encode_into to request offsets".into());
        }
        let mut scratch = self.inner.scratch_pool.get(&self.inner.model);
        let template = self.inner.post_processor.single();
        let reproduces_sequence = self.resolve_truncation(&options.truncation).is_none()
            && !template.has_type_ids()
            && (!options.add_special_tokens || template.n_special() == 0);
        if reproduces_sequence {
            return self.encode_sequence_into(input, 0, options, &mut scratch, out);
        }
        let encoding = self.encode_one(Input::Single(input.to_owned()), options, &mut scratch)?;
        out.extend_from_slice(encoding.ids());
        Ok(())
    }

    /// Decode token ids back to a `String`.
    ///
    /// Two routes, picked by what the model's vocab store actually holds:
    ///
    /// * **byte-level BPE** -- [`byte_level::transform_vocab`] already replaced every entry with
    ///   its decoded raw bytes when the model was built, so decoding is a concatenation of
    ///   borrowed slices. See [`Self::decode_byte_level`].
    /// * **everything else** -- the store holds the token strings as written, so the configured
    ///   [`DecoderWrapper`] still has to invert whatever the pre-tokenizer did. Same shape as the
    ///   released `Tokenizer::decode`.
    ///
    /// [`byte_level::transform_vocab`]: crate::utils::byte_level::transform_vocab
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        // Irrefutable in a `bpe`-only build, where `Model` has exactly one variant, and
        // nightly lints a leading irrefutable pattern in a let chain. Nesting the `if` instead
        // would trade this for `collapsible_if` on every build that has more than one model.
        #[allow(irrefutable_let_patterns)]
        if let Model::BPE(bpe) = &self.inner.model
            && bpe.is_byte_level()
        {
            return Ok(self.decode_byte_level(bpe, ids, skip_special_tokens));
        }
        let tokens = self.decode_tokens(ids, skip_special_tokens);
        match &self.inner.decoder {
            Some(decoder) => decoder.decode(tokens),
            None => Ok(tokens.join(" ")),
        }
    }

    /// Decode for a byte-level BPE, whose vocab entries are already decoded raw bytes.
    fn decode_byte_level(&self, bpe: &BPE, ids: &[u32], skip_special_tokens: bool) -> String {
        // Byte-level tokens average ~4 bytes
        let mut out: Vec<u8> = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            // Fetch added token metadata
            let added = if id >= self.inner.added_id_min {
                self.inner.added_vocabulary.id_to_token_bytes(id)
            } else {
                None
            };
            if skip_special_tokens && added.is_some_and(|(_, flags)| flags.special) {
                continue;
            }
            // Prefer the model vocab's bytes over the added token bytes
            let bytes = bpe.id_to_token_bytes(id).or(added.map(|(bytes, _)| bytes));
            if let Some(bytes) = bytes {
                out.extend_from_slice(bytes);
            }
        }
        match String::from_utf8(out) {
            Ok(decoded) => decoded,
            Err(invalid) => String::from_utf8_lossy(invalid.as_bytes()).into_owned(),
        }
    }

    /// Decode several id sequences at once, one `String` per input. Mirrors the
    /// released `decode_batch`; sequential (KISS), behavior-identical to a
    /// parallel map, since each [`decode`](Self::decode) is independent.
    pub fn decode_batch(
        &self,
        sentences: &[&[u32]],
        skip_special_tokens: bool,
    ) -> Result<Vec<String>> {
        sentences
            .iter()
            .map(|ids| self.decode(ids, skip_special_tokens))
            .collect()
    }
}

/// Decodes a stream of token ids, such as a model's output, into text as the ids arrive.
///
/// Decoding each id on its own gives wrong text, for two reasons. One character can span
/// several tokens: a byte-level tokenizer splits "é" into two byte tokens. And some decoders
/// join neighbouring tokens: WordPiece glues a `##` token to the token before it.
///
/// So each step decodes the recent ids together and returns only the new text at the end.
/// An incomplete character decodes to U+FFFD (`�`), so a step returns `None` while the text
/// ends with one.
#[derive(Clone)]
pub struct DecodeStream {
    skip_special_tokens: bool,
    ids: Vec<u32>,
    /// The text of `ids[..prefix_index]`. Each decode of `ids` must start with it, and the
    /// text after it is new.
    prefix: String,
    /// How many ids at the front of `ids` make up `prefix`
    prefix_index: usize,
}

impl DecodeStream {
    /// Creates a stream that continues `prompt`.
    ///
    /// The first steps decode the prompt ids as context, but never return their text.
    pub fn new(prompt: Vec<u32>, skip_special_tokens: bool) -> Self {
        Self {
            skip_special_tokens,
            ids: prompt,
            prefix: String::new(),
            prefix_index: 0,
        }
    }

    /// Adds `ids` to the stream and returns the new text.
    ///
    /// Returns `None` while the text ends with an incomplete character. Fails when the decode
    /// changes text that an earlier step already returned.
    pub fn step(&mut self, tokenizer: &Tokenizer, ids: &[u32]) -> Result<Option<String>> {
        // `new` has no tokenizer, so the first step decodes the prompt.
        if self.prefix.is_empty() && !self.ids.is_empty() {
            let new_prefix = tokenizer.decode(&self.ids, self.skip_special_tokens)?;
            if !new_prefix.ends_with(char::REPLACEMENT_CHARACTER) {
                self.prefix = new_prefix;
                self.prefix_index = self.ids.len();
            }
        }

        self.ids.extend_from_slice(ids);
        let decoded = tokenizer.decode(&self.ids, self.skip_special_tokens)?;
        if decoded.len() <= self.prefix.len() || decoded.ends_with(char::REPLACEMENT_CHARACTER) {
            Ok(None)
        } else {
            let Some(new_text) = decoded.strip_prefix(self.prefix.as_str()) else {
                // vLLM resets its stream when an error message starts with these words.
                return Err(format!(
                    "Invalid prefix encountered while decoding stream. Token ID: {}, Expected prefix: '{}', Actual string: '{decoded}'",
                    self.ids.last().expect("a non-empty decode has at least one id"),
                    self.prefix,
                )
                .into());
            };
            let new_text = new_text.to_owned();
            self.ids.drain(..self.prefix_index);
            self.prefix = tokenizer.decode(&self.ids, self.skip_special_tokens)?;
            self.prefix_index = self.ids.len();
            Ok(Some(new_text))
        }
    }
}

/// Turns pre-tokens into tokens. Every model (BPE, Unigram, WordPiece, WordLevel) implements it.
pub trait Tokenize {
    type Scratch;

    fn tokenize(
        &self,
        sequence: &str,
        scratch: &mut Self::Scratch,
        output: &mut Vec<Token>,
    ) -> Result<()>;

    /// Every pre-token of a chunk in one call.
    ///
    /// The pipeline has the whole span list before the model runs, so handing them over one at a
    /// time bought nothing and cost a virtual call, a slice, a `Result` and an output capacity
    /// check per pre-token -- on English that is one round trip per ~5 bytes.
    ///
    /// The default is the loop it replaces, so a model only overrides this if it has per-chunk
    /// work to hoist out of the loop.
    fn tokenize_spans(
        &self,
        pre_tokens: PreTokens<'_>,
        scratch: &mut Self::Scratch,
        output: &mut Vec<Token>,
    ) -> Result<()> {
        for (_, sequence) in pre_tokens.iter() {
            self.tokenize(sequence, scratch, output)?;
        }
        Ok(())
    }

    fn init_scratch(&self) -> Self::Scratch;
}

#[allow(
    clippy::large_enum_variant,
    reason = "BPE holds a 1kB byte -> id lookup table"
)]
#[non_exhaustive]
pub enum Model {
    BPE(BPE),
    #[cfg(feature = "unigram")]
    Unigram(Unigram),
    #[cfg(feature = "wordlevel")]
    WordLevel(WordLevel),
    #[cfg(feature = "wordpiece")]
    WordPiece(WordPiece),
}

// Every tokenization entry point pairs the model with its matching scratch variant.
macro_rules! tokenize_with_scratch {
    ($model:expr, $scratch:expr, $method:ident, $input:expr, $($output:expr),+) => {
        match ($model, $scratch) {
            (Self::BPE(model), ModelScratch::BPE(scratch)) => model.$method($input, scratch, $($output),+),
            #[cfg(feature = "unigram")]
            (Self::Unigram(model), ModelScratch::Unigram(scratch)) => model.$method($input, scratch, $($output),+),
            #[cfg(feature = "wordlevel")]
            (Self::WordLevel(model), ModelScratch::WordLevel(scratch)) => model.$method($input, scratch, $($output),+),
            #[cfg(feature = "wordpiece")]
            (Self::WordPiece(model), ModelScratch::WordPiece(scratch)) => model.$method($input, scratch, $($output),+),
            _ => unreachable!(),
        }
    };
}

impl Model {
    fn tokenize_with_offsets(
        &self,
        text: &str,
        scratch: &mut ModelScratch,
        ids: &mut Vec<Token>,
        offsets: &mut Vec<(usize, usize)>,
    ) -> Result<()> {
        tokenize_with_scratch!(self, scratch, tokenize_with_offsets, text, ids, offsets)
    }

    /// `id -> token` used by [`Tokenizer::decode`]
    pub(crate) fn id_to_token(&self, id: u32) -> Option<String> {
        match self {
            Self::BPE(model) => model.id_to_token(id),
            #[cfg(feature = "unigram")]
            Self::Unigram(model) => model.id_to_token(id),
            #[cfg(feature = "wordlevel")]
            Self::WordLevel(model) => model.id_to_token(id),
            #[cfg(feature = "wordpiece")]
            Self::WordPiece(model) => model.id_to_token(id),
        }
    }

    pub(crate) fn token_to_id(&self, token: &str) -> Option<u32> {
        match self {
            Self::BPE(model) => model.token_to_id(token),
            #[cfg(feature = "unigram")]
            Self::Unigram(model) => model.token_to_id(token),
            #[cfg(feature = "wordlevel")]
            Self::WordLevel(model) => model.token_to_id(token),
            #[cfg(feature = "wordpiece")]
            Self::WordPiece(model) => model.token_to_id(token),
        }
    }

    pub(crate) fn get_vocab(&self) -> HashMap<String, u32> {
        match self {
            Self::BPE(model) => model.get_vocab(),
            #[cfg(feature = "unigram")]
            Self::Unigram(model) => model.get_vocab(),
            #[cfg(feature = "wordlevel")]
            Self::WordLevel(model) => model.get_vocab(),
            #[cfg(feature = "wordpiece")]
            Self::WordPiece(model) => model.get_vocab(),
        }
    }

    pub(crate) fn get_vocab_size(&self) -> usize {
        match self {
            Self::BPE(model) => model.get_vocab_size(),
            #[cfg(feature = "unigram")]
            Self::Unigram(model) => model.get_vocab_size(),
            #[cfg(feature = "wordlevel")]
            Self::WordLevel(model) => model.get_vocab_size(),
            #[cfg(feature = "wordpiece")]
            Self::WordPiece(model) => model.get_vocab_size(),
        }
    }
}

/// A set of buffers and other state the model needs to encode efficiently,
/// reused among calls to [`Tokenizer::encode`].
///
/// Each model gets its own variant.
impl Tokenize for Model {
    type Scratch = ModelScratch;

    fn tokenize(
        &self,
        sequence: &str,
        scratch: &mut Self::Scratch,
        output: &mut Vec<Token>,
    ) -> Result<()> {
        tokenize_with_scratch!(self, scratch, tokenize, sequence, output)
    }

    // inlining was measured faster (4% e2e) on x86
    #[inline(always)]
    fn tokenize_spans(
        &self,
        pre_tokens: PreTokens<'_>,
        scratch: &mut Self::Scratch,
        output: &mut Vec<Token>,
    ) -> Result<()> {
        tokenize_with_scratch!(self, scratch, tokenize_spans, pre_tokens, output)
    }

    fn init_scratch(&self) -> Self::Scratch {
        match self {
            Self::BPE(bpe) => ModelScratch::BPE(bpe.init_scratch()),
            #[cfg(feature = "wordlevel")]
            Self::WordLevel(_) => Self::Scratch::WordLevel(()),
            #[cfg(feature = "wordpiece")]
            Self::WordPiece(wordpiece) => Self::Scratch::WordPiece(wordpiece.init_scratch()),
            #[cfg(feature = "unigram")]
            Self::Unigram(unigram) => Self::Scratch::Unigram(unigram.init_scratch()),
        }
    }
}

#[derive(Default)]
#[non_exhaustive]
pub enum ModelScratch {
    BPE(BpeScratch),
    #[cfg(feature = "wordlevel")]
    WordLevel(()),
    #[cfg(feature = "wordpiece")]
    WordPiece(WordPieceScratch),
    #[cfg(feature = "unigram")]
    Unigram(UnigramScratch),
    /// We need a default value to be able to use [`mem::take`] in [`ScratchGuard::drop`]
    #[default]
    None,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PaddingStrategy;
    use crate::tokenizer::{TruncationDirection, TruncationStrategy};
    use crate::utils::truncation::TruncationError;
    use crate::vocab::bucket_added_vocabulary::AddedToken;

    struct FixedMatcher(Vec<((usize, usize), u32)>);
    impl PatternMatcher for FixedMatcher {
        fn extract_next(
            &self,
            _input: &str,
            search_offset: usize,
            _normalized: bool,
            _encode_special_tokens: bool,
        ) -> Option<((usize, usize), u32)> {
            self.0
                .iter()
                .find(|((start, _), _)| *start >= search_offset)
                .copied()
        }
    }

    #[test]
    fn segment_iterator_yields_text_and_specials_in_order() {
        let input = "aa<s>bb<s>cc";
        let matcher = FixedMatcher(vec![((2, 5), 0), ((7, 10), 1)]);

        let segments: Vec<_> = SpecialSegmentIterator::new(input, &matcher, false, false)
            .map(|segment| match segment {
                Segment::Text { text, .. } => (Some(text), None),
                Segment::SpecialToken(id) => (None, Some(id)),
            })
            .collect();

        assert_eq!(
            segments,
            vec![
                (Some("aa"), None),
                (None, Some(0)),
                (Some("bb"), None),
                (None, Some(1)),
                (Some("cc"), None),
            ]
        );
    }

    #[test]
    fn padding_defaults_to_none() {
        let pipeline = hello_pipeline();

        assert!(pipeline.get_padding().is_none());
    }

    #[test]
    fn from_parts_padding_is_visible_through_get_padding() {
        let pipeline = hello_pipeline_with_padding(PaddingParams {
            pad_id: 42,
            ..PaddingParams::default()
        });

        assert_eq!(pipeline.get_padding().unwrap().pad_id, 42);
    }

    // "hhello" tokenizes to 2 ids and "hello" to 1 (both merge down to `hello`, but the leading
    // "h" in "hhello" has nothing left to merge with once "hello" is taken), which is exactly the
    // uneven batch padding exists for.
    #[test]
    fn wait_leaves_a_batch_unpadded_with_no_padding_config() {
        let pipeline = hello_pipeline();

        let encodings = pipeline
            .encode(vec!["hhello", "hello"], &EncodeOptions::no_specials())
            .wait()
            .unwrap();

        assert_eq!(encodings[0].len(), 2);
        assert_eq!(encodings[1].len(), 1);
    }

    #[test]
    fn wait_applies_the_tokenizers_configured_padding() {
        let pipeline = hello_pipeline_with_padding(PaddingParams {
            strategy: PaddingStrategy::BatchLongest,
            ..PaddingParams::default()
        });

        let encodings = pipeline
            .encode(vec!["hhello", "hello"], &EncodeOptions::no_specials())
            .wait()
            .unwrap();

        assert_eq!(encodings[0].len(), 2);
        assert_eq!(encodings[1].len(), 2);
    }

    #[test]
    fn override_with_replaces_the_tokenizers_configured_padding() {
        let pipeline = hello_pipeline_with_padding(PaddingParams {
            strategy: PaddingStrategy::BatchLongest,
            ..PaddingParams::default()
        });
        let options = EncodeOptions {
            padding: Override::With(PaddingParams {
                strategy: PaddingStrategy::Fixed(5),
                ..PaddingParams::default()
            }),
            ..EncodeOptions::no_specials()
        };

        let encodings = pipeline
            .encode(vec!["hhello", "hello"], &options)
            .wait()
            .unwrap();

        assert!(encodings.iter().all(|e| e.len() == 5));
    }

    // `lol` has no merge in the hello BPE, so it comes back as `l o l` when the model sees it and
    // as its added id when it is carved out first.
    #[test]
    fn encode_special_tokens_sends_the_special_through_the_model() {
        let pipeline = hello_pipeline_with_special("lol");
        let carved = EncodeOptions::no_specials();
        let encoded = EncodeOptions {
            encode_special_tokens: true,
            ..EncodeOptions::no_specials()
        };

        let ids = |options: &EncodeOptions| -> Vec<u32> {
            let encodings = pipeline.encode("lolhello", options).wait().unwrap();
            encodings[0].ids().iter().map(|t| t.id()).collect()
        };

        assert_eq!(ids(&carved), vec![8, 7]);
        assert_eq!(ids(&encoded), vec![2, 3, 2, 7]);
    }

    #[test]
    fn override_off_turns_off_the_tokenizers_configured_padding() {
        let pipeline = hello_pipeline_with_padding(PaddingParams {
            strategy: PaddingStrategy::BatchLongest,
            ..PaddingParams::default()
        });
        let options = EncodeOptions {
            padding: Override::Off,
            ..EncodeOptions::no_specials()
        };

        let encodings = pipeline
            .encode(vec!["hhello", "hello"], &options)
            .wait()
            .unwrap();

        assert_eq!(encodings[0].len(), 2);
        assert_eq!(encodings[1].len(), 1);
    }

    // "hhhhhhello" encodes to five lone `h` and one `hello`: six ids, enough for a cut at 2 and a
    // pad to 8 to each leave a visible trace.
    const SIX_TOKENS: &str = "hhhhhhello";
    const PAD: u32 = 9;

    fn truncate_to(max_length: usize) -> TruncationParams {
        TruncationParams {
            max_length,
            ..TruncationParams::default()
        }
    }

    fn pad_to(length: usize) -> PaddingParams {
        PaddingParams {
            strategy: PaddingStrategy::Fixed(length),
            pad_id: PAD,
            ..PaddingParams::default()
        }
    }

    fn encode_six_tokens(pipeline: &Tokenizer, options: &EncodeOptions) -> Encoding {
        pipeline
            .encode(SIX_TOKENS, options)
            .wait()
            .unwrap()
            .remove(0)
    }

    #[test]
    fn override_with_replaces_the_tokenizers_configured_truncation() {
        let pipeline = hello_pipeline_with_truncation(truncate_to(5));
        let options = EncodeOptions {
            truncation: Override::With(truncate_to(2)),
            ..EncodeOptions::default()
        };

        assert_eq!(ids(&encode_six_tokens(&pipeline, &options)), [0, 0]);
    }

    #[test]
    fn override_off_turns_off_the_tokenizers_configured_truncation() {
        let pipeline = hello_pipeline_with_truncation(truncate_to(2));
        let options = EncodeOptions {
            truncation: Override::Off,
            ..EncodeOptions::default()
        };

        assert_eq!(
            ids(&encode_six_tokens(&pipeline, &options)),
            [0, 0, 0, 0, 0, 7]
        );
    }

    // Truncating to 2 and then padding to 8 gives [h, h] and six pads. Padding first would leave the
    // six ids alone, and the cut would then give [h, h] and nothing else.
    const TRUNCATED_THEN_PADDED: [u32; 8] = [0, 0, PAD, PAD, PAD, PAD, PAD, PAD];

    #[test]
    fn configured_truncation_runs_before_configured_padding() {
        let pipeline = hello_pipeline_with(
            PostProcessor::default(),
            Some(pad_to(8)),
            Some(truncate_to(2)),
        );

        let encoding = encode_six_tokens(&pipeline, &EncodeOptions::default());

        assert_eq!(ids(&encoding), TRUNCATED_THEN_PADDED);
        assert_eq!(
            encoding.attention_mask().unwrap(),
            [1u8, 1, 0, 0, 0, 0, 0, 0]
        );
    }

    #[test]
    fn overridden_truncation_runs_before_overridden_padding() {
        let pipeline = hello_pipeline();
        let options = EncodeOptions {
            padding: Override::With(pad_to(8)),
            truncation: Override::With(truncate_to(2)),
            ..EncodeOptions::default()
        };

        let encoding = encode_six_tokens(&pipeline, &options);

        assert_eq!(ids(&encoding), TRUNCATED_THEN_PADDED);
        assert_eq!(
            encoding.attention_mask().unwrap(),
            [1u8, 1, 0, 0, 0, 0, 0, 0]
        );
    }

    #[test]
    fn overridden_truncation_keeps_the_configured_padding() {
        let pipeline = hello_pipeline_with_padding(pad_to(8));
        let options = EncodeOptions {
            truncation: Override::With(truncate_to(2)),
            ..EncodeOptions::default()
        };

        assert_eq!(
            ids(&encode_six_tokens(&pipeline, &options)),
            TRUNCATED_THEN_PADDED
        );
    }

    #[test]
    fn overridden_padding_keeps_the_configured_truncation() {
        let pipeline = hello_pipeline_with_truncation(truncate_to(2));
        let options = EncodeOptions {
            padding: Override::With(pad_to(8)),
            ..EncodeOptions::default()
        };

        assert_eq!(
            ids(&encode_six_tokens(&pipeline, &options)),
            TRUNCATED_THEN_PADDED
        );
    }

    #[test]
    fn padding_off_keeps_the_configured_truncation() {
        let pipeline = hello_pipeline_with(
            PostProcessor::default(),
            Some(pad_to(8)),
            Some(truncate_to(2)),
        );
        let options = EncodeOptions {
            padding: Override::Off,
            ..EncodeOptions::default()
        };

        assert_eq!(ids(&encode_six_tokens(&pipeline, &options)), [0, 0]);
    }

    #[test]
    fn truncation_off_keeps_the_configured_padding() {
        let pipeline = hello_pipeline_with(
            PostProcessor::default(),
            Some(pad_to(8)),
            Some(truncate_to(2)),
        );
        let options = EncodeOptions {
            truncation: Override::Off,
            ..EncodeOptions::default()
        };

        assert_eq!(
            ids(&encode_six_tokens(&pipeline, &options)),
            [0, 0, 0, 0, 0, 7, PAD, PAD]
        );
    }

    #[test]
    fn test_truncate_with_specials() {
        let pipeline = pipeline_with(
            bert_post_processor(),
            truncation(5, TruncationStrategy::LongestFirst),
        );

        let encoding = pipeline
            .post_process(tokens(1..=8), None, &EncodeOptions::default())
            .unwrap();

        assert_eq!(ids(&encoding), [CLS, 1, 2, 3, SEP]);
    }

    // Released 0.23.1 subtracts the specials from `max_length` only when it is about to add them
    // (`add_special_tokens && n_added_tokens > 0`, tokenizer/mod.rs:1243), so a caller that asks
    // for no specials gets a full `max_length` of sequence tokens.
    #[test]
    fn test_no_specials_added() {
        let pipeline = pipeline_with(
            bert_post_processor(),
            truncation(5, TruncationStrategy::LongestFirst),
        );

        let encoding = pipeline
            .post_process(tokens(1..=8), None, &EncodeOptions::no_specials())
            .unwrap();

        assert_eq!(ids(&encoding), [1, 2, 3, 4, 5]);
    }

    #[test]
    fn test_fits() {
        let pipeline = pipeline_with(
            bert_post_processor(),
            truncation(5, TruncationStrategy::LongestFirst),
        );

        let encoding = pipeline
            .post_process(tokens(1..=3), None, &EncodeOptions::default())
            .unwrap();

        assert_eq!(ids(&encoding), [CLS, 1, 2, 3, SEP]);
    }

    #[test]
    fn test_no_truncation() {
        let pipeline = pipeline_with(bert_post_processor(), None);

        let encoding = pipeline
            .post_process(tokens(1..=8), None, &EncodeOptions::default())
            .unwrap();

        assert_eq!(ids(&encoding), [CLS, 1, 2, 3, 4, 5, 6, 7, 8, SEP]);
    }

    #[test]
    fn test_truncate_left() {
        let pipeline = pipeline_with(
            bert_post_processor(),
            Some(TruncationParams {
                max_length: 5,
                direction: TruncationDirection::Left,
                ..TruncationParams::default()
            }),
        );

        let encoding = pipeline
            .post_process(tokens(1..=8), None, &EncodeOptions::default())
            .unwrap();

        assert_eq!(ids(&encoding), [CLS, 6, 7, 8, SEP]);
    }

    #[test]
    fn test_pair_specials() {
        let pipeline = pipeline_with(
            bert_post_processor(),
            truncation(8, TruncationStrategy::LongestFirst),
        );

        let encoding = pipeline
            .post_process(
                tokens(1..=4),
                Some(tokens(11..=14)),
                &EncodeOptions::default(),
            )
            .unwrap();

        assert_eq!(ids(&encoding), [CLS, 1, 2, SEP, 11, 12, 13, SEP]);
        assert_eq!(encoding.type_ids().unwrap(), [0, 0, 0, 0, 1, 1, 1, 1]);
    }

    #[test]
    fn test_only_second() {
        let pipeline = pipeline_with(
            bert_post_processor(),
            truncation(8, TruncationStrategy::OnlySecond),
        );

        let encoding = pipeline
            .post_process(
                tokens(1..=4),
                Some(tokens(11..=14)),
                &EncodeOptions::default(),
            )
            .unwrap();

        assert_eq!(ids(&encoding), [CLS, 1, 2, 3, 4, SEP, 11, SEP]);
        assert_eq!(encoding.type_ids().unwrap(), [0, 0, 0, 0, 0, 0, 1, 1]);
    }

    // `OnlySecond` names the sequence to cut, so a lone sequence has nothing to cut. The error has
    // to come back out of `post_process` rather than the first sequence being cut instead.
    #[test]
    fn test_only_second_no_pair() {
        let pipeline = pipeline_with(
            bert_post_processor(),
            truncation(5, TruncationStrategy::OnlySecond),
        );

        let err = pipeline
            .post_process(tokens(1..=8), None, &EncodeOptions::default())
            .err()
            .unwrap();

        assert!(matches!(
            err.downcast_ref::<TruncationError>(),
            Some(TruncationError::SecondSequenceNotProvided)
        ));
    }

    // `max_length` 1 cannot hold `[CLS] [SEP]`. The sequence goes and the specials stay, so the
    // encoding comes back longer than `max_length`. There is no upstream behaviour to match:
    // released 0.23.1 computes `max_length - n_added_tokens` unguarded (tokenizer/mod.rs:1245).
    #[test]
    fn test_max_length_below_specials() {
        let pipeline = pipeline_with(
            bert_post_processor(),
            truncation(1, TruncationStrategy::LongestFirst),
        );

        let encoding = pipeline
            .post_process(tokens(1..=8), None, &EncodeOptions::default())
            .unwrap();

        assert_eq!(ids(&encoding), [CLS, SEP]);
    }

    // Same case for a pair: the pair template places sequence B, so an emptied B still has to be
    // there for the template to lay out.
    #[test]
    fn test_max_length_below_specials_pair() {
        let pipeline = pipeline_with(
            bert_post_processor(),
            truncation(1, TruncationStrategy::LongestFirst),
        );

        let encoding = pipeline
            .post_process(
                tokens(1..=4),
                Some(tokens(11..=14)),
                &EncodeOptions::default(),
            )
            .unwrap();

        assert_eq!(ids(&encoding), [CLS, SEP, SEP]);
        assert_eq!(encoding.type_ids().unwrap(), [0, 0, 1]);
    }

    // A template that adds nothing takes the fast path, which hands the sequence buffer straight
    // back. It has to be the truncated buffer.
    #[test]
    fn test_empty_template() {
        let pipeline = pipeline_with(
            PostProcessor::default(),
            truncation(3, TruncationStrategy::LongestFirst),
        );

        let encoding = pipeline
            .post_process(tokens(1..=8), None, &EncodeOptions::default())
            .unwrap();

        assert_eq!(ids(&encoding), [1, 2, 3]);
    }

    // A single template that retags its sequence carries type ids, which rules out the fast path.
    // This is truncation reaching the template with no specials in the way.
    #[test]
    fn test_template_type_ids() {
        let pipeline = pipeline_with(
            PostProcessor::new(
                Template {
                    a_type_id: 1,
                    ..Template::default()
                },
                Template {
                    b_type_id: Some(1),
                    ..Template::default()
                },
            )
            .expect("a single template over A and a pair template over A and B"),
            truncation(3, TruncationStrategy::LongestFirst),
        );

        let encoding = pipeline
            .post_process(tokens(1..=8), None, &EncodeOptions::default())
            .unwrap();

        assert_eq!(ids(&encoding), [1, 2, 3]);
        assert_eq!(encoding.type_ids().unwrap(), [1, 1, 1]);
    }

    // The fast path returns the sequence buffer itself. A copy would be a silent regression that
    // no assertion on the ids can catch.
    #[test]
    fn test_fast_path_buffer() {
        let pipeline = pipeline_with(PostProcessor::default(), None);
        let sequence = tokens(1..=8);
        let address = sequence.as_ptr();

        let encoding = pipeline
            .post_process(sequence, None, &EncodeOptions::default())
            .unwrap();

        assert_eq!(encoding.ids().as_ptr(), address);
    }

    // `encode_into` has a shortcut of its own for a template that adds nothing, and it skips
    // `post_process`, which is where truncation happens. Whatever route it takes, it has to agree
    // with `encode`.
    #[test]
    fn test_encode_into() {
        let pipeline = pipeline_with(
            PostProcessor::default(),
            truncation(2, TruncationStrategy::LongestFirst),
        );
        let mut out = Vec::new();

        pipeline
            .encode_into("hhello hhello", &EncodeOptions::default(), &mut out)
            .unwrap();

        let encoded = pipeline
            .encode(vec!["hhello hhello"], &EncodeOptions::default())
            .wait()
            .unwrap();
        assert_eq!(out.len(), 2);
        assert_eq!(out, encoded[0].ids());
    }

    const CLS: u32 = 101;
    const SEP: u32 = 102;

    fn tokens(sequence_ids: impl IntoIterator<Item = u32>) -> Vec<Token> {
        sequence_ids.into_iter().map(Token::from).collect()
    }

    fn ids(encoding: &Encoding) -> Vec<u32> {
        encoding.ids().iter().copied().map(u32::from).collect()
    }

    /// `[CLS] $A [SEP]` and `[CLS] $A [SEP] $B:1 [SEP]:1`, the arrangement BERT's config declares.
    fn bert_post_processor() -> PostProcessor {
        PostProcessor::new(
            Template {
                prefix: Box::new([(CLS.into(), 0)]),
                suffix: Box::new([(SEP.into(), 0)]),
                ..Template::default()
            },
            Template {
                prefix: Box::new([(CLS.into(), 0)]),
                infix: Box::new([(SEP.into(), 0)]),
                suffix: Box::new([(SEP.into(), 1)]),
                b_type_id: Some(1),
                ..Template::default()
            },
        )
        .expect("BERT's single and pair templates follow the template rules")
    }

    fn truncation(max_length: usize, strategy: TruncationStrategy) -> Option<TruncationParams> {
        Some(TruncationParams {
            max_length,
            strategy,
            ..TruncationParams::default()
        })
    }

    fn pipeline_with(
        post_processor: PostProcessor,
        truncation: Option<TruncationParams>,
    ) -> Tokenizer {
        hello_pipeline_with(post_processor, None, truncation)
    }

    fn hello_pipeline_with(
        post_processor: PostProcessor,
        padding: Option<PaddingParams>,
        truncation: Option<TruncationParams>,
    ) -> Tokenizer {
        Tokenizer::from_parts(
            BucketAddedVocabulary::new(),
            Vec::new(),
            PreTokenizer::None,
            Model::BPE(hello_bpe()),
            post_processor,
            None,
            Default::default(),
            padding,
            truncation,
        )
    }

    #[test]
    fn decode_tokens_drops_ids_outside_the_vocabulary() {
        let pipeline = hello_pipeline();

        assert_eq!(pipeline.decode_tokens(&[7, 99, 4], false), ["hello", "he"]);
    }

    #[test]
    fn decode_tokens_skips_special_tokens_on_request() {
        use crate::vocab::bucket_added_vocabulary::AddedToken;

        let mut added = BucketAddedVocabulary::new();
        added
            .add_tokens(
                [AddedToken::from("<s>", true)],
                8,
                |_| None,
                None::<&Normalizer>,
            )
            .unwrap();
        let pipeline = Tokenizer::from_parts(
            added,
            Vec::new(),
            PreTokenizer::None,
            Model::BPE(hello_bpe()),
            PostProcessor::default(),
            None,
            Default::default(),
            None,
            None,
        );

        assert_eq!(pipeline.decode_tokens(&[8, 7], false), ["<s>", "hello"]);
        assert_eq!(pipeline.decode_tokens(&[8, 7], true), ["hello"]);
    }

    // 0.23 looks a token up in the added vocabulary first.
    #[test]
    fn vocab_lookups_prefer_the_added_vocabulary() {
        let pipeline = hello_pipeline_with_special("hello");

        assert_eq!(pipeline.token_to_id("hello"), Some(8));
        assert_eq!(pipeline.token_to_id("he"), Some(4));
        assert_eq!(pipeline.token_to_id("hey"), None);
        assert_eq!(pipeline.id_to_token(8).as_deref(), Some("hello"));
        assert_eq!(pipeline.id_to_token(7).as_deref(), Some("hello"));
        assert_eq!(pipeline.id_to_token(9), None);
        assert_eq!(pipeline.get_vocab(true)["hello"], 8);
        assert_eq!(pipeline.get_vocab(false)["hello"], 7);
    }

    // 0.23 counts a token found in both vocabularies once.
    #[test]
    fn vocab_size_counts_each_token_once() {
        let overlapping = hello_pipeline_with_special("hello");
        let distinct = hello_pipeline_with_special("lol");

        assert_eq!(overlapping.get_vocab_size(false), 8);
        assert_eq!(overlapping.get_vocab_size(true), 8);
        assert_eq!(distinct.get_vocab_size(false), 8);
        assert_eq!(distinct.get_vocab_size(true), 9);
        assert_eq!(distinct.get_vocab(true).len(), 9);
        assert!(!distinct.get_vocab(false).contains_key("lol"));
    }

    #[test]
    fn byte_level_decode_skips_only_special_tokens_on_request() {
        use crate::models::bpe::{BpeConfig, Vocab};
        use crate::utils::byte_level::BYTES_CHAR_LOOKUP;

        let byte_atoms: Vocab = (0..=255u8)
            .map(|b| (BYTES_CHAR_LOOKUP[b as usize].to_string(), u32::from(b)))
            .collect();
        let bpe = BPE::from_config(BpeConfig {
            vocab: byte_atoms,
            byte_level: true,
            ..BpeConfig::default()
        })
        .unwrap();
        let mut added = BucketAddedVocabulary::new();
        added
            .add_tokens(
                [
                    AddedToken::from("<s>", true),
                    AddedToken::from("<x>", false),
                ],
                256,
                |_| None,
                None::<&Normalizer>,
            )
            .unwrap();
        let pipeline = Tokenizer::from_parts(
            added,
            Vec::new(),
            PreTokenizer::None,
            Model::BPE(bpe),
            PostProcessor::default(),
            None,
            Default::default(),
            None,
            None,
        );

        let ids = [256, u32::from(b'h'), u32::from(b'i'), 257];
        assert_eq!(pipeline.decode(&ids, false).unwrap(), "<s>hi<x>");
        assert_eq!(pipeline.decode(&ids, true).unwrap(), "hi<x>");
    }

    #[test]
    fn decode_without_a_decoder_joins_tokens_with_a_space() {
        let pipeline = hello_pipeline();

        assert_eq!(pipeline.decode(&[7, 4], false).unwrap(), "hello he");
    }

    fn hello_bpe() -> BPE {
        use crate::models::bpe::{BpeConfig, Merges, Vocab};

        let vocab: Vocab = [
            ("h", 0u32),
            ("e", 1),
            ("l", 2),
            ("o", 3),
            ("he", 4),
            ("hel", 5),
            ("hell", 6),
            ("hello", 7),
        ]
        .into_iter()
        .map(|(s, i)| (s.to_string(), i))
        .collect();
        let merges: Merges = vec![
            ("h".to_string(), "e".to_string()),
            ("he".to_string(), "l".to_string()),
            ("hel".to_string(), "l".to_string()),
            ("hell".to_string(), "o".to_string()),
        ];
        BPE::from_config(BpeConfig {
            vocab,
            merges,
            ..BpeConfig::default()
        })
        .unwrap()
    }

    fn hello_pipeline() -> Tokenizer {
        hello_pipeline_with(PostProcessor::default(), None, None)
    }

    fn hello_pipeline_with_special(content: &str) -> Tokenizer {
        let mut added_vocabulary = BucketAddedVocabulary::new();
        added_vocabulary
            .add_tokens(
                [AddedToken::from(content, true)],
                8,
                |_| None,
                None::<&Normalizer>,
            )
            .unwrap();
        Tokenizer::from_parts(
            added_vocabulary,
            Vec::new(),
            PreTokenizer::None,
            Model::BPE(hello_bpe()),
            PostProcessor::default(),
            None,
            Default::default(),
            None,
            None,
        )
    }

    fn hello_pipeline_with_padding(padding: PaddingParams) -> Tokenizer {
        hello_pipeline_with(PostProcessor::default(), Some(padding), None)
    }

    fn hello_pipeline_with_truncation(truncation: TruncationParams) -> Tokenizer {
        hello_pipeline_with(PostProcessor::default(), None, Some(truncation))
    }

    #[test]
    fn alignment_helpers_cover_pairs_padding_and_truncation() {
        use crate::PaddingDirection;
        use crate::pre_tokenizers::whitespace::WhitespaceSplit;

        let post = PostProcessor::new(
            Template {
                prefix: vec![(Token::from(9), 0)].into(),
                infix: Box::default(),
                suffix: vec![(Token::from(10), 0)].into(),
                a_type_id: 0,
                b_type_id: None,
            },
            Template {
                prefix: vec![(Token::from(9), 0)].into(),
                infix: vec![(Token::from(10), 0)].into(),
                suffix: vec![(Token::from(10), 1)].into(),
                a_type_id: 0,
                b_type_id: Some(1),
            },
        )
        .unwrap();
        let pipeline = Tokenizer::from_parts(
            BucketAddedVocabulary::new(),
            Vec::new(),
            PreTokenizer::WhitespaceSplit(WhitespaceSplit),
            Model::BPE(hello_bpe()),
            post,
            None,
            Default::default(),
            None,
            None,
        );

        let default = pipeline
            .encode(("hello he", "hel"), &EncodeOptions::default())
            .wait()
            .unwrap();
        assert!(default[0].offsets().is_none());
        assert!(default[0].char_to_token(0, 0).is_none());

        let mut options = EncodeOptions {
            return_offsets: true,
            ..EncodeOptions::default()
        };
        assert!(
            pipeline
                .encode_into("hello", &options, &mut Vec::new())
                .is_err()
        );

        options.padding = Override::With(PaddingParams {
            strategy: PaddingStrategy::Fixed(7),
            direction: PaddingDirection::Left,
            pad_id: 0,
            pad_type_id: 0,
            pad_token: String::new(),
            pad_to_multiple_of: None,
        });
        let encoding = &pipeline
            .encode(("hello he", "hel"), &options)
            .wait()
            .unwrap()[0];
        // [PAD] [CLS] hello he [SEP] hel [SEP]
        assert_eq!(
            encoding.offsets(),
            Some([(0, 0), (0, 0), (0, 5), (6, 8), (0, 0), (0, 3), (0, 0)].as_slice())
        );
        assert_eq!(
            encoding.word_ids(),
            Some([None, None, Some(0), Some(1), None, Some(0), None].as_slice())
        );
        assert_eq!(
            encoding.sequence_ids(),
            Some([None, None, Some(0), Some(0), None, Some(1), None].as_slice())
        );
        assert_eq!(encoding.char_to_token(6, 0), Some(3));
        assert_eq!(encoding.char_to_word(6, 0), Some(1));
        assert_eq!(encoding.char_to_token(2, 1), Some(5));
        assert_eq!(encoding.token_to_chars(0), None);
        assert_eq!(encoding.token_to_chars(2), Some((0, 5)));
        assert_eq!(encoding.token_to_word(3), Some(1));
        assert_eq!(encoding.token_to_sequence(5), Some(1));
        assert_eq!(encoding.word_to_tokens(1, 0), Some((3, 4)));
        assert_eq!(encoding.word_to_chars(1, 0), Some((6, 8)));

        // Right truncation on sequence B keeps only its first word (`[CLS] hello [SEP] he [SEP]`).
        options.padding = Override::Off;
        options.truncation = Override::With(TruncationParams {
            max_length: 5,
            strategy: TruncationStrategy::OnlySecond,
            direction: TruncationDirection::Right,
            stride: 0,
        });
        let truncated = &pipeline
            .encode(("hello", "he hel"), &options)
            .wait()
            .unwrap()[0];
        assert_eq!(
            truncated.offsets(),
            Some([(0, 0), (0, 5), (0, 0), (0, 2), (0, 0)].as_slice())
        );
    }

    #[test]
    fn trim_offsets_trims_whitespace_and_lstrip_added_tokens() {
        use crate::models::bpe::{BpeConfig, Vocab};
        use crate::utils::byte_level::BYTES_CHAR_LOOKUP;
        use crate::vocab::bucket_added_vocabulary::AddedToken;

        let mut vocab: Vocab = (0..=255u8)
            .map(|b| (BYTES_CHAR_LOOKUP[b as usize].to_string(), u32::from(b)))
            .collect();
        vocab.insert("Ġh".to_string(), 256);
        vocab.insert("Ġhi".to_string(), 257);
        let bpe = BPE::from_config(BpeConfig {
            vocab,
            merges: vec![
                ("Ġ".to_string(), "h".to_string()),
                ("Ġh".to_string(), "i".to_string()),
            ],
            byte_level: true,
            ..BpeConfig::default()
        })
        .unwrap();
        let mut added = BucketAddedVocabulary::new();
        let mut mask = AddedToken::from("<mask>", false);
        mask.lstrip = true;
        added
            .add_tokens([mask], 258, |_| None, None::<&Normalizer>)
            .unwrap();

        let make = |trim| {
            Tokenizer::from_parts(
                added.clone(),
                Vec::new(),
                PreTokenizer::None,
                Model::BPE(BPE::from_config(bpe.to_config().unwrap()).unwrap()),
                PostProcessor::default().with_trim_offsets(trim),
                None,
                Default::default(),
                None,
                None,
            )
        };
        let options = EncodeOptions {
            return_offsets: true,
            ..EncodeOptions::default()
        };

        // `All` trims the leading space on the first token and the space absorbed by `lstrip`.
        let all = make(TrimOffsets::All);
        let enc = &all.encode(" hi <mask>", &options).wait().unwrap()[0];
        assert_eq!(enc.offsets(), Some([(1, 3), (4, 10)].as_slice()));

        // `PreservePrefix` keeps a single leading space at offset 0.
        let preserve = make(TrimOffsets::PreservePrefix);
        let enc = &preserve.encode(" hi <mask>", &options).wait().unwrap()[0];
        assert_eq!(enc.offsets(), Some([(0, 3), (4, 10)].as_slice()));
    }

    #[test]
    fn bpe_offsets_cover_long_words_unk_affixes_and_skipped_bytes() {
        use crate::models::bpe::{BpeConfig, Merges, Vocab};

        let options = EncodeOptions {
            return_offsets: true,
            ..EncodeOptions::default()
        };

        // Long word (> 24 bytes) exercises the hot/cold queue and word cache.
        let byte_atoms: Vocab = (0..=255u8)
            .map(|b| {
                (
                    crate::utils::byte_level::BYTES_CHAR_LOOKUP[b as usize].to_string(),
                    u32::from(b),
                )
            })
            .chain([("aa".to_string(), 256), ("aaaa".to_string(), 257)])
            .collect();
        let long_bpe = BPE::from_config(BpeConfig {
            vocab: byte_atoms,
            merges: vec![
                ("a".to_string(), "a".to_string()),
                ("aa".to_string(), "aa".to_string()),
            ],
            byte_level: true,
            ..BpeConfig::default()
        })
        .unwrap();
        let tok = Tokenizer::from_parts(
            BucketAddedVocabulary::new(),
            Vec::new(),
            PreTokenizer::None,
            Model::BPE(long_bpe),
            PostProcessor::default(),
            None,
            Default::default(),
            None,
            None,
        );
        let long = "a".repeat(40);
        let expected: Vec<(usize, usize)> = (0..10).map(|i| (i * 4, (i + 1) * 4)).collect();
        for _ in 0..2 {
            let enc = &tok.encode(long.as_str(), &options).wait().unwrap()[0];
            assert_eq!(enc.offsets(), Some(expected.as_slice()));
        }

        // Character BPE with fuse_unk, merged unk, and affixes.
        let vocab: Vocab = [
            ("<unk>", 0u32),
            ("a", 1),
            ("##b", 2),
            ("##c</w>", 3),
            ("ab", 4),
            ("a</w>", 5),
        ]
        .into_iter()
        .map(|(s, i)| (s.to_string(), i))
        .collect();
        let merges: Merges = vec![("a".to_string(), "##b".to_string())];
        let affixed = BPE::from_config(BpeConfig {
            vocab,
            merges,
            unk_token: Some("<unk>".to_string()),
            continuing_subword_prefix: Some("##".to_string()),
            end_of_word_suffix: Some("</w>".to_string()),
            fuse_unk: true,
            ..BpeConfig::default()
        })
        .unwrap();
        let tok = Tokenizer::from_parts(
            BucketAddedVocabulary::new(),
            Vec::new(),
            PreTokenizer::None,
            Model::BPE(affixed),
            PostProcessor::default(),
            None,
            Default::default(),
            None,
            None,
        );
        let enc = &tok.encode("abc", &options).wait().unwrap()[0];
        assert_eq!(enc.offsets(), Some([(0, 2), (2, 3)].as_slice()));
        let enc = &tok.encode("a~~c", &options).wait().unwrap()[0];
        assert_eq!(enc.offsets(), Some([(0, 1), (1, 3), (3, 4)].as_slice()));

        // Byte-level BPE with missing byte 0x04 skipped inside a merge ("a\x04b" -> "ab").
        let sparse: Vocab = [("a", 0u32), ("b", 1), ("ab", 2)]
            .into_iter()
            .map(|(s, i)| (s.to_string(), i))
            .collect();
        let skipped = BPE::from_config(BpeConfig {
            vocab: sparse,
            merges: vec![("a".to_string(), "b".to_string())],
            byte_level: true,
            ..BpeConfig::default()
        })
        .unwrap();
        let tok = Tokenizer::from_parts(
            BucketAddedVocabulary::new(),
            Vec::new(),
            PreTokenizer::None,
            Model::BPE(skipped),
            PostProcessor::default(),
            None,
            Default::default(),
            None,
            None,
        );
        let enc = &tok.encode("a\u{4}b", &options).wait().unwrap()[0];
        assert_eq!(enc.offsets(), Some([(0, 3)].as_slice()));
    }

    #[cfg(feature = "wordpiece")]
    #[test]
    fn wordpiece_offsets_cover_subwords_unk_and_cache() {
        use crate::models::wordpiece::{WordPiece, WordPieceConfig};
        use crate::pre_tokenizers::whitespace::WhitespaceSplit;

        let vocab = [("[UNK]", 0u32), ("un", 1), ("##bel", 2), ("##ieve", 3)]
            .into_iter()
            .map(|(s, i)| (s.to_string(), i))
            .collect();
        let wp = WordPiece::from_config(WordPieceConfig {
            vocab,
            unk_token: "[UNK]".to_string(),
            continuing_subword_prefix: "##".to_string(),
            max_input_chars_per_word: 100,
        })
        .unwrap();
        let tok = Tokenizer::from_parts(
            BucketAddedVocabulary::new(),
            Vec::new(),
            PreTokenizer::WhitespaceSplit(WhitespaceSplit),
            Model::WordPiece(wp),
            PostProcessor::default(),
            None,
            Default::default(),
            None,
            None,
        );
        let options = EncodeOptions {
            return_offsets: true,
            ..EncodeOptions::default()
        };
        // Repeating the same word exercises the word cache on the offset path.
        let enc = &tok
            .encode("unbelieve xyz unbelieve", &options)
            .wait()
            .unwrap()[0];
        assert_eq!(
            enc.offsets(),
            Some(
                [
                    (0, 2),
                    (2, 5),
                    (5, 9),
                    (10, 13),
                    (14, 16),
                    (16, 19),
                    (19, 23)
                ]
                .as_slice()
            )
        );
        assert_eq!(
            enc.word_ids(),
            Some(
                [
                    Some(0),
                    Some(0),
                    Some(0),
                    Some(1),
                    Some(2),
                    Some(2),
                    Some(2)
                ]
                .as_slice()
            )
        );
    }

    #[cfg(feature = "unigram")]
    #[test]
    fn unigram_offsets_cover_byte_fallback_and_unk() {
        use crate::models::unigram::Unigram;

        let mut vocab = vec![
            ("<unk>".to_string(), 0.0),
            ("a".to_string(), -1.0),
            ("b".to_string(), -1.0),
        ];
        for b in 0..=255u8 {
            vocab.push((format!("<0x{b:02X}>"), -10.0));
        }
        let unigram = Unigram::from(vocab, Some(0), true).unwrap();
        let tok = Tokenizer::from_parts(
            BucketAddedVocabulary::new(),
            Vec::new(),
            PreTokenizer::None,
            Model::Unigram(unigram),
            PostProcessor::default(),
            None,
            Default::default(),
            None,
            None,
        );
        let options = EncodeOptions {
            return_offsets: true,
            ..EncodeOptions::default()
        };
        let enc = &tok.encode("a~#b", &options).wait().unwrap()[0];
        assert_eq!(
            enc.offsets(),
            Some([(0, 1), (1, 3), (1, 3), (3, 4)].as_slice())
        );
    }

    #[cfg(feature = "wordlevel")]
    #[test]
    fn wordlevel_offsets_cover_words() {
        use crate::models::wordlevel::WordLevel;
        use crate::pre_tokenizers::whitespace::WhitespaceSplit;

        let vocab = [("<unk>", 0u32), ("hello", 1)]
            .into_iter()
            .map(|(s, i)| (s.to_string(), i))
            .collect();
        let wl = WordLevel::builder()
            .vocab(vocab)
            .unk_token("<unk>".to_string())
            .build()
            .unwrap();
        let tok = Tokenizer::from_parts(
            BucketAddedVocabulary::new(),
            Vec::new(),
            PreTokenizer::WhitespaceSplit(WhitespaceSplit),
            Model::WordLevel(wl),
            PostProcessor::default(),
            None,
            Default::default(),
            None,
            None,
        );
        let options = EncodeOptions {
            return_offsets: true,
            ..EncodeOptions::default()
        };
        let enc = &tok.encode("hello world", &options).wait().unwrap()[0];
        assert_eq!(enc.offsets(), Some([(0, 5), (6, 11)].as_slice()));
        assert_eq!(enc.word_ids(), Some([Some(0), Some(1)].as_slice()));
    }
}
