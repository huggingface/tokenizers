use std::collections::BTreeMap;
use std::iter::Enumerate;
use std::sync::Arc;
use std::vec::IntoIter;

#[cfg(feature = "unigram")]
use crate::models::unigram::{Unigram, UnigramScratch};
#[cfg(feature = "wordlevel")]
use crate::models::wordlevel::WordLevel;
#[cfg(feature = "wordpiece")]
use crate::models::wordpiece::{WordPiece, WordPieceScratch};
pub use crate::pipeline::decode_options::DecodeOptions;
pub use crate::pipeline::encode_options::EncodeOptions;
pub use crate::pipeline::encode_options::Override;
use crate::utils::padding::pad_encodings;
use crate::utils::truncation::{truncate_pair, truncate_single_in_place};
use crate::{
    PaddingParams, TruncationParams,
    decoders::{Decode as _, Decoder},
    models::bpe::{BPE, BpeScratch},
    pipeline::scratch_pool::{EncodeScratch, ScratchPool},
    vocab::bucket_added_vocabulary::AddedVocabulary as BucketAddedVocabulary,
};
// Public for tk-convert's oracle test, which sizes its input to cross it.
#[cfg(feature = "parallelism")]
#[doc(hidden)]
pub use parallel::PARALLEL_MIN_BYTES;
#[cfg(feature = "parallelism")]
use parallel::StreamingIter;

use super::Result;

pub(crate) mod decode_options;
pub(crate) mod encode_options;
#[cfg(feature = "parallelism")]
mod parallel;
mod scratch_pool;

// Public for tk-serialize's encode bench, which runs the pre-tokenizer on its own.
#[doc(hidden)]
pub use bitcannon::Span;

mod normalizer;
mod piece_normalizer;
mod post_processor;
mod pre_tokenizer;

pub use normalizer::{Normalize, Normalizer};
// Public for tk-serialize: its reader uses `NormalizerChain`, its encode bench `normalize_all`.
#[doc(hidden)]
pub use normalizer::{NormalizerChain, normalize_all};
pub use piece_normalizer::PieceNormalizer;
pub use post_processor::{PostProcessor, Template};
pub use pre_tokenizer::PreTokenizer;
// Public for tk-serialize's encode bench. `PreTokens` is also in the `Tokenize` signature.
#[doc(hidden)]
pub use pre_tokenizer::{PreTokenize, PreTokenizerScratch, PreTokens};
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

    pub(crate) const fn cast_slice(slice: &[Self]) -> &[u32] {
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
// The bound of `SpecialSegmentIterator`, public with it.
#[doc(hidden)]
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
// The item of `SpecialSegmentIterator`, public with it.
#[doc(hidden)]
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
// Public for tk-serialize's encode bench, which splits out special tokens on its own.
#[doc(hidden)]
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
    piece_normalizer: Option<PieceNormalizer>,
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
        piece_normalizer: Option<PieceNormalizer>,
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
            .map(|(id, _)| id)
            .min()
            .unwrap_or(u32::MAX);
        let added_outside_model = added_vocabulary
            .vocab_iter()
            .filter(|(token, _)| model.token_to_id(token).is_none())
            .count();
        let total_vocab_size = model.get_vocab_size() + added_outside_model;
        Self {
            inner: Arc::new(TokenizerInner {
                added_vocabulary,
                normalizers,
                piece_normalizer,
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
}

impl Encoding {
    fn empty() -> Self {
        Self {
            ids: Vec::new(),
            type_ids: None,
            attention_mask: None,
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

    pub fn ids(&self) -> &[u32] {
        Token::cast_slice(&self.ids)
    }

    pub fn type_ids(&self) -> Option<&[u8]> {
        self.type_ids.as_deref()
    }

    pub fn attention_mask(&self) -> Option<&[u8]> {
        self.attention_mask.as_deref()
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

    /// The step that rewrites each piece of text between added tokens, if the config declared one.
    pub fn get_piece_normalizer(&self) -> Option<&PieceNormalizer> {
        self.inner.piece_normalizer.as_ref()
    }

    /// The decoder, if the config declared one.
    pub fn get_decoder(&self) -> Option<&Decoder> {
        self.inner.decoder.as_ref()
    }

    /// The added vocabulary, whose `get_added_tokens_decoder` is the `added_tokens` array.
    pub fn get_added_vocabulary(&self) -> &BucketAddedVocabulary {
        &self.inner.added_vocabulary
    }

    /// Iterate over `(role, token)` pairs as the config declared them. Empty when it declared none.
    pub fn get_role_to_token(&self) -> impl ExactSizeIterator<Item = (&str, &str)> + '_ {
        self.inner
            .role_to_token
            .iter()
            .map(|(role, token)| (role.as_str(), token.as_str()))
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

    /// Iterate over each `(token, id)` of the model, plus the added vocabulary when
    /// `with_added_tokens` is `true`.
    ///
    /// A token in both the added vocabulary and the model is yielded once with the added
    /// vocabulary's id.
    pub fn get_vocab(&self, with_added_tokens: bool) -> impl Iterator<Item = (String, u32)> + '_ {
        let include_added = with_added_tokens && !self.inner.added_vocabulary.is_empty();
        let model_vocab = self.inner.model.vocab_iter().filter(move |(token, _)| {
            !include_added || !self.inner.added_vocabulary.contains_declared_token(token)
        });
        let added_vocab = include_added
            .then(|| self.inner.added_vocabulary.vocab_iter())
            .into_iter()
            .flatten();
        model_vocab.chain(added_vocab)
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
    /// Each piece of text left between them goes through the piece normalizer, then is
    /// pre-tokenized and run through the model span by span.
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
        match input {
            Input::Single(seq) => {
                let toks = self.encode_sequence_with(&seq, 0, options, scratch)?;
                Ok(self.post_process(toks, None, options)?)
            }
            // Each side of a pair is a sequence of its own, so both start at offset 0.
            Input::Pair(s1, s2) => {
                let a = self.encode_sequence_with(&s1, 0, options, scratch)?;
                let b = self.encode_sequence_with(&s2, 0, options, scratch)?;
                Ok(self.post_process(a, Some(b), options)?)
            }
        }
    }

    /// Converts token ids to their vocabulary strings, without running the decoder.
    ///
    /// Ids not in the vocabulary are dropped. See [`DecodeOptions`] for special tokens.
    pub fn decode_tokens(&self, ids: &[u32], options: &DecodeOptions) -> Vec<String> {
        let skip_special_tokens = options.skip_special_tokens;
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

    /// Pick the template the input shape calls for and let it add the specials.
    ///
    /// Two instantiations, chosen here, so `add_special_tokens` is a constant inside.
    fn post_process(
        &self,
        s1: Vec<Token>,
        s2: Option<Vec<Token>>,
        options: &EncodeOptions,
    ) -> Result<Encoding> {
        let pp = &self.inner.post_processor;
        let template = if s2.is_some() { pp.pair() } else { pp.single() };
        let num_added_specials = if options.add_special_tokens {
            template.n_special()
        } else {
            0
        };
        let truncation = self.resolve_truncation(&options.truncation);
        let (s1, s2) = truncate_pair(s1, s2, truncation, num_added_specials)?;
        Ok(if options.add_special_tokens {
            template.post_process::<true>(s1, s2)
        } else {
            template.post_process::<false>(s1, s2)
        })
    }

    /// Encode one sequence, appending its ids to `output`.
    ///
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
                    let normalized = normalize_all(&self.inner.normalizers, chunk)?;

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
                                text: piece,
                                input_offset: piece_offset,
                            } => {
                                let EncodeScratch {
                                    model: model_scratch,
                                    pre_tokens,
                                    split: pre_tokenizer_scratch,
                                    normalized_piece,
                                } = &mut *scratch;
                                let piece = match &self.inner.piece_normalizer {
                                    None => piece,
                                    Some(piece_normalizer) => {
                                        let opens_sequence =
                                            offset == 0 && input_offset == 0 && piece_offset == 0;
                                        normalized_piece.clear();
                                        // The pre-tokenizer's buffers are free until it runs on the result.
                                        piece_normalizer.normalize_into(
                                            piece,
                                            opens_sequence,
                                            pre_tokenizer_scratch,
                                            pre_tokens,
                                            normalized_piece,
                                        );
                                        normalized_piece.as_str()
                                    }
                                };
                                // Normalization can grow the text (`Metaspace` widens every space to a 3-byte delimiter),
                                // so the length limit of `pre_tokens` applies to the normalized chunk.
                                let pre_tokens = self.inner.pre_tokenizer.pre_tokens(
                                    piece,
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
    /// Single-sequence template specials and truncation run in place on `out`; batch padding does
    /// not apply here.
    pub fn encode_into(
        &self,
        input: &str,
        options: &EncodeOptions,
        out: &mut Vec<Token>,
    ) -> Result<()> {
        let mut scratch = self.inner.scratch_pool.get(&self.inner.model);
        let template = self.inner.post_processor.single();
        debug_assert!(
            template.infix.is_empty(),
            "[BUG] single template with an infix"
        );
        let num_added_specials = if options.add_special_tokens {
            template.n_special()
        } else {
            0
        };
        let truncation = self.resolve_truncation(&options.truncation);
        let out_start = out.len();
        // `type_ids` live on `Encoding`, which `encode_into` never builds.
        if num_added_specials == 0 && truncation.is_none() {
            return self
                .encode_sequence_into(input, 0, options, &mut scratch, out)
                .inspect_err(|_| out.truncate(out_start));
        }

        if num_added_specials > 0 {
            out.extend(template.prefix.iter().map(|&(id, _)| id));
        }
        let seq_start = out.len();
        if let Err(err) = self
            .encode_sequence_into(input, 0, options, &mut scratch, out)
            .and_then(|()| truncate_single_in_place(out, seq_start, truncation, num_added_specials))
        {
            // Leave any caller-supplied prefix in `out` untouched on error.
            out.truncate(out_start);
            return Err(err);
        }
        if num_added_specials > 0 {
            out.extend(template.suffix.iter().map(|&(id, _)| id));
        }
        Ok(())
    }

    /// Decode token ids back to a `String`.
    ///
    /// Two routes, picked by what the model's vocab store actually holds:
    ///
    /// * **byte-level BPE** -- the vocab already holds decoded raw bytes from when the model was
    ///   built, so decoding is a concatenation of borrowed slices.
    /// * **everything else** -- the store holds the token strings as written, so the configured
    ///   [`Decoder`] still has to invert whatever the pre-tokenizer did. Same shape as the
    ///   released `Tokenizer::decode`.
    pub fn decode(&self, ids: &[u32], options: &DecodeOptions) -> Result<String> {
        // Irrefutable in a `bpe`-only build, where `Model` has exactly one variant, and
        // nightly lints a leading irrefutable pattern in a let chain. Nesting the `if` instead
        // would trade this for `collapsible_if` on every build that has more than one model.
        #[allow(irrefutable_let_patterns)]
        if let Model::BPE(bpe) = &self.inner.model
            && bpe.is_byte_level()
        {
            return Ok(self.decode_byte_level(bpe, ids, options));
        }
        let tokens = self.decode_tokens(ids, options);
        match &self.inner.decoder {
            Some(decoder) => decoder.decode(tokens),
            None => Ok(tokens.join(" ")),
        }
    }

    /// Decode for a byte-level BPE, whose vocab entries are already decoded raw bytes.
    fn decode_byte_level(&self, bpe: &BPE, ids: &[u32], options: &DecodeOptions) -> String {
        let skip_special_tokens = options.skip_special_tokens;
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

    /// Decode several id sequences at once, one `String` per input, using the same `options`.
    ///
    /// Mirrors the released `decode_batch`; sequential (KISS), behavior-identical to a
    /// parallel map, since each [`decode`](Self::decode) is independent.
    pub fn decode_batch(
        &self,
        sentences: &[&[u32]],
        options: &DecodeOptions,
    ) -> Result<Vec<String>> {
        sentences
            .iter()
            .map(|ids| self.decode(ids, options))
            .collect()
    }

    /// Creates a [`DecodeStream`] bound to this tokenizer.
    ///
    /// The first steps decode `prompt` as context, without returning its text.
    pub fn decode_stream(&self, prompt: Vec<u32>, options: DecodeOptions) -> DecodeStream {
        DecodeStream::new(self.clone(), prompt, options)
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
    tokenizer: Tokenizer,
    options: DecodeOptions,
    ids: Vec<u32>,
    /// The text of `ids[..prefix_index]`. Each decode of `ids` must start with it, and the
    /// text after it is new.
    prefix: String,
    /// How many ids at the front of `ids` make up `prefix`
    prefix_index: usize,
}

impl DecodeStream {
    /// Creates a stream bound to `tokenizer` that continues `prompt`.
    ///
    /// The first steps decode the prompt ids as context, but never return their text.
    pub fn new(tokenizer: Tokenizer, prompt: Vec<u32>, options: DecodeOptions) -> Self {
        Self {
            tokenizer,
            options,
            ids: prompt,
            prefix: String::new(),
            prefix_index: 0,
        }
    }

    /// Adds `ids` to the stream and returns the new text.
    ///
    /// Returns `None` while the text ends with an incomplete character. Fails when the decode
    /// changes text that an earlier step already returned.
    pub fn step(&mut self, ids: &[u32]) -> Result<Option<String>> {
        // Decode the prompt lazily on the first step so construction stays infallible.
        if self.prefix.is_empty() && !self.ids.is_empty() {
            let new_prefix = self.tokenizer.decode(&self.ids, &self.options)?;
            if !new_prefix.ends_with(char::REPLACEMENT_CHARACTER) {
                self.prefix = new_prefix;
                self.prefix_index = self.ids.len();
            }
        }

        self.ids.extend_from_slice(ids);
        let decoded = self.tokenizer.decode(&self.ids, &self.options)?;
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
            self.prefix = self.tokenizer.decode(&self.ids, &self.options)?;
            self.prefix_index = self.ids.len();
            Ok(Some(new_text))
        }
    }
}

/// Turns pre-tokens into tokens. Every model (BPE, Unigram, WordPiece, WordLevel) implements it.
// Public for tk-serialize's encode bench and tokbench's binsize, which run a model on its own.
#[doc(hidden)]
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

impl Model {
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

    pub(crate) fn vocab_iter(&self) -> Box<dyn Iterator<Item = (String, u32)> + '_> {
        match self {
            Self::BPE(model) => Box::new(model.vocab_iter()),
            #[cfg(feature = "unigram")]
            Self::Unigram(model) => Box::new(model.vocab_iter()),
            #[cfg(feature = "wordlevel")]
            Self::WordLevel(model) => Box::new(model.vocab_iter()),
            #[cfg(feature = "wordpiece")]
            Self::WordPiece(model) => Box::new(model.vocab_iter()),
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
        match (self, scratch) {
            (Self::BPE(model), ModelScratch::BPE(scratch)) => {
                model.tokenize(sequence, scratch, output)
            }
            #[cfg(feature = "unigram")]
            (Self::Unigram(model), ModelScratch::Unigram(scratch)) => {
                model.tokenize(sequence, scratch, output)
            }
            #[cfg(feature = "wordlevel")]
            (Self::WordLevel(model), ModelScratch::WordLevel(scratch)) => {
                model.tokenize(sequence, scratch, output)
            }
            #[cfg(feature = "wordpiece")]
            (Self::WordPiece(model), ModelScratch::WordPiece(scratch)) => {
                model.tokenize(sequence, scratch, output)
            }
            _ => unreachable!(),
        }
    }

    // inlining was measured faster (4% e2e) on x86
    #[inline(always)]
    fn tokenize_spans(
        &self,
        pre_tokens: PreTokens<'_>,
        scratch: &mut Self::Scratch,
        output: &mut Vec<Token>,
    ) -> Result<()> {
        match (self, scratch) {
            (Self::BPE(model), ModelScratch::BPE(scratch)) => {
                model.tokenize_spans(pre_tokens, scratch, output)
            }
            #[cfg(feature = "unigram")]
            (Self::Unigram(model), ModelScratch::Unigram(scratch)) => {
                model.tokenize_spans(pre_tokens, scratch, output)
            }
            #[cfg(feature = "wordlevel")]
            (Self::WordLevel(model), ModelScratch::WordLevel(scratch)) => {
                model.tokenize_spans(pre_tokens, scratch, output)
            }
            #[cfg(feature = "wordpiece")]
            (Self::WordPiece(model), ModelScratch::WordPiece(scratch)) => {
                model.tokenize_spans(pre_tokens, scratch, output)
            }
            _ => unreachable!(),
        }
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
// The `Tokenize::Scratch` of `Model`, public with `Tokenize`.
#[doc(hidden)]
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
            encodings[0].ids().to_vec()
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

        assert_eq!(encode_six_tokens(&pipeline, &options).ids(), [0, 0]);
    }

    #[test]
    fn override_off_turns_off_the_tokenizers_configured_truncation() {
        let pipeline = hello_pipeline_with_truncation(truncate_to(2));
        let options = EncodeOptions {
            truncation: Override::Off,
            ..EncodeOptions::default()
        };

        assert_eq!(
            encode_six_tokens(&pipeline, &options).ids(),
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

        assert_eq!(encoding.ids(), TRUNCATED_THEN_PADDED);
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

        assert_eq!(encoding.ids(), TRUNCATED_THEN_PADDED);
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
            encode_six_tokens(&pipeline, &options).ids(),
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
            encode_six_tokens(&pipeline, &options).ids(),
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

        assert_eq!(encode_six_tokens(&pipeline, &options).ids(), [0, 0]);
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
            encode_six_tokens(&pipeline, &options).ids(),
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

        assert_eq!(encoding.ids(), [CLS, 1, 2, 3, SEP]);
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

        assert_eq!(encoding.ids(), [1, 2, 3, 4, 5]);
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

        assert_eq!(encoding.ids(), [CLS, 1, 2, 3, SEP]);
    }

    #[test]
    fn test_no_truncation() {
        let pipeline = pipeline_with(bert_post_processor(), None);

        let encoding = pipeline
            .post_process(tokens(1..=8), None, &EncodeOptions::default())
            .unwrap();

        assert_eq!(encoding.ids(), [CLS, 1, 2, 3, 4, 5, 6, 7, 8, SEP]);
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

        assert_eq!(encoding.ids(), [CLS, 6, 7, 8, SEP]);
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

        assert_eq!(encoding.ids(), [CLS, 1, 2, SEP, 11, 12, 13, SEP]);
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

        assert_eq!(encoding.ids(), [CLS, 1, 2, 3, 4, SEP, 11, SEP]);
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

        assert_eq!(encoding.ids(), [CLS, SEP]);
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

        assert_eq!(encoding.ids(), [CLS, SEP, SEP]);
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

        assert_eq!(encoding.ids(), [1, 2, 3]);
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

        assert_eq!(encoding.ids(), [1, 2, 3]);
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

        assert_eq!(encoding.ids().as_ptr(), address.cast());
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

    #[test]
    fn test_encode_into_templates_and_truncation() {
        use crate::utils::padding::{PaddingDirection, PaddingStrategy};

        const BOS: u32 = 128_000;
        const EOS: u32 = 128_001;

        let template_pp = |prefix: &[u32], suffix: &[u32], a_type_id: u8| {
            let map = |ids: &[u32]| ids.iter().map(|&id| (id.into(), a_type_id)).collect();
            PostProcessor::new(
                Template {
                    prefix: map(prefix),
                    suffix: map(suffix),
                    a_type_id,
                    ..Template::default()
                },
                Template {
                    prefix: map(prefix),
                    suffix: map(suffix),
                    a_type_id,
                    b_type_id: Some(a_type_id),
                    ..Template::default()
                },
            )
            .unwrap()
        };

        let left_trunc = |n, s| {
            Some(
                TruncationParams::new(n)
                    .with_strategy(s)
                    .with_direction(TruncationDirection::Left),
            )
        };
        let trunc_cases = [
            None,
            truncation(0, TruncationStrategy::LongestFirst),
            left_trunc(0, TruncationStrategy::LongestFirst),
            truncation(1, TruncationStrategy::LongestFirst),
            left_trunc(2, TruncationStrategy::LongestFirst),
            truncation(4, TruncationStrategy::LongestFirst),
            left_trunc(4, TruncationStrategy::LongestFirst),
            truncation(4, TruncationStrategy::OnlyFirst),
            left_trunc(4, TruncationStrategy::OnlyFirst),
            Some(TruncationParams::new(4).with_stride(2)),
        ];

        for trunc in &trunc_cases {
            for pp in [
                PostProcessor::default(),
                template_pp(&[BOS], &[], 0),
                template_pp(&[], &[EOS], 0),
                template_pp(&[BOS], &[EOS], 0),
                bert_post_processor(),
                template_pp(&[], &[], 1),
                template_pp(&[CLS, BOS], &[SEP], 1),
            ] {
                let pipeline = pipeline_with(pp, trunc.clone());
                let mut reusable = Vec::with_capacity(32);
                let (ptr, cap) = (reusable.as_ptr(), reusable.capacity());

                for opts in [EncodeOptions::default(), EncodeOptions::no_specials()] {
                    for text in ["", "hello", "hhello", "hhello hhello hello hhello"] {
                        let expected = pipeline.encode(text, &opts).wait().unwrap();
                        for _ in 0..4 {
                            reusable.clear();
                            pipeline.encode_into(text, &opts, &mut reusable).unwrap();
                            assert_eq!(reusable, expected[0].ids());
                            assert_eq!((reusable.as_ptr(), reusable.capacity()), (ptr, cap));
                        }
                        let mut prefixed = tokens([991, 992]);
                        pipeline.encode_into(text, &opts, &mut prefixed).unwrap();
                        assert_eq!(&prefixed[..2], [991, 992]);
                        assert_eq!(&prefixed[2..], expected[0].ids());
                    }
                }
                assert_eq!(pipeline.inner.scratch_pool.len(), 1);
            }
        }

        let tok = pipeline_with(
            bert_post_processor(),
            truncation(3, TruncationStrategy::LongestFirst),
        );
        for opts in [
            EncodeOptions::default().without_truncation(),
            EncodeOptions::default().with_truncation(
                TruncationParams::new(4).with_direction(TruncationDirection::Left),
            ),
            EncodeOptions::no_specials().with_truncation(TruncationParams::new(2)),
        ] {
            let expected = tok.encode("hhello hhello", &opts).wait().unwrap();
            let mut out = Vec::new();
            tok.encode_into("hhello hhello", &opts, &mut out).unwrap();
            assert_eq!(out, expected[0].ids());
        }

        let unpadded = pipeline_with(template_pp(&[BOS], &[EOS], 1), None);
        let unpadded_ids = unpadded
            .encode("hhello", &EncodeOptions::default())
            .wait()
            .unwrap();
        for (strategy, direction) in [
            (PaddingStrategy::BatchLongest, PaddingDirection::Right),
            (PaddingStrategy::Fixed(10), PaddingDirection::Left),
        ] {
            let pad = PaddingParams {
                strategy,
                direction,
                ..PaddingParams::default()
            };
            let padded = hello_pipeline_with(template_pp(&[BOS], &[EOS], 1), Some(pad), None);
            let mut out = tokens([991, 992]);
            padded
                .encode_into("hhello", &EncodeOptions::default(), &mut out)
                .unwrap();
            assert_eq!(&out[..2], [991, 992]);
            assert_eq!(&out[2..], unpadded_ids[0].ids());
        }

        for (max_len, text, should_err) in [
            (4, "hello", false),
            (1, "hhello", false),
            (4, "hhello hhello", true),
        ] {
            let tok = pipeline_with(
                bert_post_processor(),
                truncation(max_len, TruncationStrategy::OnlySecond),
            );
            let mut out = tokens([991, 992]);
            let res = tok.encode_into(text, &EncodeOptions::default(), &mut out);
            let enc = tok.encode(text, &EncodeOptions::default()).wait();
            assert_eq!((res.is_err(), enc.is_err()), (should_err, should_err));
            if should_err {
                assert!(matches!(
                    res.unwrap_err().downcast_ref::<TruncationError>(),
                    Some(TruncationError::SecondSequenceNotProvided)
                ));
                assert_eq!(out, [991, 992]);
            } else {
                assert_eq!(&out[..2], [991, 992]);
                assert_eq!(&out[2..], enc.unwrap()[0].ids());
            }
        }

        #[cfg(feature = "wordlevel")]
        {
            use crate::models::wordlevel::WordLevelBuilder;
            use crate::vocab::bucket_added_vocabulary::AddedToken;

            for pp in [template_pp(&[], &[], 1), template_pp(&[BOS], &[EOS], 0)] {
                let mut added = BucketAddedVocabulary::new();
                added
                    .add_tokens(
                        [AddedToken::from("<s>", true)],
                        1,
                        |_| None,
                        None::<&Normalizer>,
                    )
                    .unwrap();
                let wl = WordLevelBuilder::default()
                    .vocab([("hello".to_owned(), 0)])
                    .build()
                    .unwrap();
                let tok = Tokenizer::from_parts(
                    added,
                    Vec::new(),
                    None,
                    PreTokenizer::None,
                    Model::WordLevel(wl),
                    pp,
                    None,
                    Default::default(),
                    None,
                    None,
                );
                let mut out = tokens([991, 992]);
                assert!(
                    tok.encode_into("<s>unknown", &EncodeOptions::default(), &mut out)
                        .is_err()
                );
                assert_eq!(out, [991, 992]);
            }
        }
    }

    const CLS: u32 = 101;
    const SEP: u32 = 102;

    fn tokens(sequence_ids: impl IntoIterator<Item = u32>) -> Vec<Token> {
        sequence_ids.into_iter().map(Token::from).collect()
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
            None,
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

        assert_eq!(
            pipeline.decode_tokens(&[7, 99, 4], &DecodeOptions::keep_specials()),
            ["hello", "he"]
        );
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
            None,
            PreTokenizer::None,
            Model::BPE(hello_bpe()),
            PostProcessor::default(),
            None,
            Default::default(),
            None,
            None,
        );

        assert_eq!(
            pipeline.decode_tokens(&[8, 7], &DecodeOptions::keep_specials()),
            ["<s>", "hello"]
        );
        assert_eq!(
            pipeline.decode_tokens(&[8, 7], &DecodeOptions::default()),
            ["hello"]
        );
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
        let vocab_with_added: std::collections::HashMap<_, _> = pipeline.get_vocab(true).collect();
        let vocab_without_added: std::collections::HashMap<_, _> =
            pipeline.get_vocab(false).collect();
        assert_eq!(vocab_with_added["hello"], 8);
        assert_eq!(vocab_without_added["hello"], 7);
        // Overlapping token must be yielded once, not duplicated.
        assert_eq!(pipeline.get_vocab(true).count(), 8);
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
        assert_eq!(distinct.get_vocab(true).count(), 9);
        assert!(!distinct.get_vocab(false).any(|(tok, _)| tok == "lol"));
    }

    #[test]
    fn vocab_iter_dedups_normalized_added_token_by_declared_content() {
        use crate::models::bpe::{BPE, BpeConfig};
        use crate::normalizers::Lowercase;

        let bpe = BPE::from_config(BpeConfig {
            vocab: [
                ("hello".to_string(), 0u32),
                ("Hello".to_string(), 1u32),
                ("world".to_string(), 2u32),
            ]
            .into_iter()
            .collect(),
            ..BpeConfig::default()
        })
        .unwrap();
        let mut added = BucketAddedVocabulary::new();
        added
            .add_tokens(
                [AddedToken::from("Hello", false)],
                3,
                |_| None,
                Some(&Lowercase),
            )
            .unwrap();
        let tokenizer = Tokenizer::from_parts(
            added,
            vec![Normalizer::Lowercase(Lowercase)],
            None,
            PreTokenizer::None,
            Model::BPE(bpe),
            PostProcessor::default(),
            None,
            BTreeMap::new(),
            None,
            None,
        );

        let entries: Vec<_> = tokenizer.get_vocab(true).collect();
        let map: std::collections::HashMap<_, _> = entries.iter().cloned().collect();
        assert_eq!(
            entries.len(),
            3,
            "each token yielded exactly once: {entries:?}"
        );
        assert_eq!(map["hello"], 0);
        assert_eq!(map["Hello"], 3);
        assert_eq!(map["world"], 2);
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
            None,
            PreTokenizer::None,
            Model::BPE(bpe),
            PostProcessor::default(),
            None,
            Default::default(),
            None,
            None,
        );

        let ids = [256, u32::from(b'h'), u32::from(b'i'), 257];
        assert_eq!(
            pipeline
                .decode(&ids, &DecodeOptions::keep_specials())
                .unwrap(),
            "<s>hi<x>"
        );
        assert_eq!(
            pipeline.decode(&ids, &DecodeOptions::default()).unwrap(),
            "hi<x>"
        );
    }

    #[test]
    fn decode_without_a_decoder_joins_tokens_with_a_space() {
        let pipeline = hello_pipeline();

        assert_eq!(
            pipeline
                .decode(&[7, 4], &DecodeOptions::keep_specials())
                .unwrap(),
            "hello he"
        );
    }

    #[test]
    fn fluent_options_reach_truncation_and_padding() {
        let pipeline = hello_pipeline();

        let encodings = pipeline
            .encode(
                SIX_TOKENS,
                &EncodeOptions::no_specials()
                    .with_truncation(TruncationParams::new(2))
                    .with_padding(PaddingParams::fixed(5).with_pad_id(PAD)),
            )
            .wait()
            .unwrap();
        assert_eq!(encodings[0].ids(), [0, 0, PAD, PAD, PAD]);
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
            None,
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
}
