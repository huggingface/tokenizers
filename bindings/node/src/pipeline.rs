//! The Node surface: a [`Tokenizer`] loaded from a `tokenizer.json`, and its [`Encoding`].

use crate::hub::{self, PretrainedOptions};
use napi::bindgen_prelude::*;
use napi_derive::napi;
use tokenizers::pipeline::{self, Input, Inputs, Override};
use tokenizers::{
  PaddingDirection, PaddingParams, PaddingStrategy, TruncationDirection, TruncationParams,
  TruncationStrategy,
};

fn err<E: std::fmt::Display>(e: E) -> Error {
  Error::from_reason(format!("{e}"))
}

/// Per-call settings. A field left out keeps the tokenizer's own behaviour.
#[napi(object)]
#[derive(Default)]
pub struct EncodeOptions {
  /// Whether the post-processor adds its special tokens, such as `[CLS]` and `[SEP]`. `true`
  /// when left out.
  pub add_special_tokens: Option<bool>,
  /// Whether a special token written in the text goes through the model (`true`) or becomes its
  /// added-vocabulary id. `false` when left out.
  pub encode_special_tokens: Option<bool>,
  /// Padding for this call, replacing the tokenizer's configured padding. `false` disables
  /// padding. Left out, the configured padding applies.
  #[napi(ts_type = "false | Padding")]
  pub padding: Option<Either<bool, Padding>>,
  /// Truncation for this call, replacing the tokenizer's configured truncation. `false` disables
  /// truncation. Left out, the configured truncation applies.
  #[napi(ts_type = "false | Truncation")]
  pub truncation: Option<Either<bool, Truncation>>,
}

fn override_with<O, T>(
  option: Option<Either<bool, O>>,
  params: fn(O) -> Result<T>,
) -> Result<Override<T>> {
  Ok(match option {
    // `true` is outside the TS type; untyped callers passing it get the same as leaving it out.
    None | Some(Either::A(true)) => Override::InheritConfig,
    Some(Either::A(false)) => Override::Off,
    Some(Either::B(options)) => Override::With(params(options)?),
  })
}

fn padding_direction(name: &str) -> Result<PaddingDirection> {
  match name {
    "left" => Ok(PaddingDirection::Left),
    "right" => Ok(PaddingDirection::Right),
    other => Err(err(format!(
      "padding direction must be 'left' or 'right', not {other:?}"
    ))),
  }
}

/// Padding for one call. It replaces the tokenizer's configured padding as a whole, so a field
/// left out takes the value noted on the field, not the configured one.
#[napi(object)]
pub struct Padding {
  /// `right` when left out, or `left`: whether padding tokens are appended to the right or
  /// prepended to the left of encoded tokens.
  #[napi(ts_type = "'left' | 'right'")]
  pub direction: Option<String>,
  /// The id of the padding token. `0` when left out.
  pub pad_id: Option<u32>,
  /// The type id of the padding token. `0` when left out.
  pub pad_type_id: Option<u32>,
  /// The text of the padding token. `[PAD]` when left out.
  pub pad_token: Option<String>,
  /// Pads every encoding to exactly this many tokens. Left out, pads each batch to its longest
  /// item.
  pub length: Option<u32>,
  /// Rounds the padded length up to a multiple of this.
  pub pad_to_multiple_of: Option<u32>,
}

impl Padding {
  fn params(self) -> Result<PaddingParams> {
    let mut params = PaddingParams::default();
    params.strategy = self.length.map_or(PaddingStrategy::BatchLongest, |n| {
      PaddingStrategy::Fixed(n as usize)
    });
    params.direction = match self.direction {
      Some(name) => padding_direction(&name)?,
      None => PaddingDirection::Right,
    };
    params.pad_to_multiple_of = self.pad_to_multiple_of.map(|n| n as usize);
    params.pad_id = self.pad_id.unwrap_or(0);
    params.pad_type_id = match self.pad_type_id {
      Some(id) => u8::try_from(id).map_err(|_| {
        err(format!(
          "pad_type_id must be between 0 and {}, got {id}",
          u8::MAX
        ))
      })?,
      None => 0,
    };
    params.pad_token = self.pad_token.unwrap_or_else(|| "[PAD]".to_owned());
    Ok(params)
  }
}

fn truncation_direction(name: &str) -> Result<TruncationDirection> {
  match name {
    "left" => Ok(TruncationDirection::Left),
    "right" => Ok(TruncationDirection::Right),
    other => Err(err(format!(
      "truncation direction must be 'left' or 'right', not {other:?}"
    ))),
  }
}

fn truncation_strategy(name: &str) -> Result<TruncationStrategy> {
  match name {
    "longest_first" => Ok(TruncationStrategy::LongestFirst),
    "only_first" => Ok(TruncationStrategy::OnlyFirst),
    "only_second" => Ok(TruncationStrategy::OnlySecond),
    other => Err(err(format!(
      "truncation strategy must be 'longest_first', 'only_first' or 'only_second', not {other:?}"
    ))),
  }
}

/// Truncation for one call. It replaces the tokenizer's configured truncation as a whole, so a
/// field left out takes the value noted on the field, not the configured one.
#[napi(object)]
pub struct Truncation {
  /// The maximum number of tokens, including special tokens, to keep. Encodings with more tokens
  /// get truncated.
  pub max_length: u32,
  /// `longest_first` when left out, `only_first` or `only_second`: which sequence of a pair is
  /// truncated.
  #[napi(ts_type = "'longest_first' | 'only_first' | 'only_second'")]
  pub strategy: Option<String>,
  /// `right` when left out, or `left`: whether to truncate tokens at the end of the sequence or
  /// at its beginning.
  #[napi(ts_type = "'left' | 'right'")]
  pub direction: Option<String>,
}

impl Truncation {
  fn params(self) -> Result<TruncationParams> {
    let mut params = TruncationParams::default();
    params.max_length = self.max_length as usize;
    params.strategy = match self.strategy {
      Some(name) => truncation_strategy(&name)?,
      None => TruncationStrategy::LongestFirst,
    };
    params.direction = match self.direction {
      Some(name) => truncation_direction(&name)?,
      None => TruncationDirection::Right,
    };
    // The pipeline keeps only the first window, so a stride changes nothing and is not exposed.
    params.stride = 0;
    Ok(params)
  }
}

impl Tokenizer {
  fn encode_options(options: Option<EncodeOptions>) -> Result<pipeline::EncodeOptions> {
    let options = options.unwrap_or_default();
    let mut encode_options = pipeline::EncodeOptions::default();
    encode_options.add_special_tokens = options.add_special_tokens.unwrap_or(true);
    encode_options.encode_special_tokens = options.encode_special_tokens.unwrap_or(false);
    encode_options.padding = override_with(options.padding, Padding::params)?;
    encode_options.truncation = override_with(options.truncation, Truncation::params)?;
    Ok(encode_options)
  }
}

/// Text encoded to token ids by a tokenizer.
///
/// Each getter returns a `Uint32Array`, not a JS `Array`: an `Array` costs one napi value per
/// token, which on token-dense input is 13x the encode itself (gpt2 chinese 31 vs 616 MB/s).
#[napi]
pub struct Encoding(pipeline::Encoding);

#[napi]
impl Encoding {
  /// The id of each token.
  #[napi(getter)]
  pub fn ids(&self) -> Uint32Array {
    Uint32Array::new(self.0.ids().to_vec())
  }

  /// The type id of each token: 0 for the first sequence of a pair, 1 for the second.
  #[napi(getter)]
  pub fn type_ids(&self) -> Uint32Array {
    widen(self.0.type_ids(), 0, self.0.len())
  }

  /// 1 for each token, 0 for each padding token.
  #[napi(getter)]
  pub fn attention_mask(&self) -> Uint32Array {
    widen(self.0.attention_mask(), 1, self.0.len())
  }

  /// The number of tokens.
  #[napi(getter)]
  pub fn length(&self) -> u32 {
    self.0.len() as u32
  }
}

// The core leaves out the all-zeros type ids and the all-ones mask.
fn widen(values: Option<&[u8]>, absent: u32, len: usize) -> Uint32Array {
  Uint32Array::new(match values {
    Some(values) => values.iter().map(|&value| value as u32).collect(),
    None => vec![absent; len],
  })
}

/// A text, or a pair of texts.
type TextInput = Either<String, Vec<String>>;

// napi's tuple conversion would drop a third text without a word.
fn text_input(input: TextInput) -> Result<Input> {
  match input {
    Either::A(text) => Ok(Input::Single(text)),
    Either::B(pair) => match <[String; 2]>::try_from(pair) {
      Ok([first, second]) => Ok(Input::Pair(first, second)),
      Err(texts) => Err(err(format!("a pair holds 2 texts, not {}", texts.len()))),
    },
  }
}

/// A tokenizer. Encodes text into token ids, and decodes token ids back into text.
#[napi]
pub struct Tokenizer(pipeline::Tokenizer);

#[napi]
impl Tokenizer {
  /// Read a `tokenizer.json` (upgrading legacy "1.0" configs to canonical "2.0" automatically).
  #[napi(factory)]
  pub fn from_file(path: String) -> Result<Self> {
    Ok(Self(tokenizers::from_file(&path).map_err(err)?))
  }

  /// Loads a tokenizer from the contents of a `tokenizer.json` (upgrading legacy "1.0" configs to
  /// canonical "2.0" automatically).
  #[napi(factory)]
  pub fn from_json(json: String) -> Result<Self> {
    Ok(Self(tokenizers::from_str(&json).map_err(err)?))
  }

  /// Downloads `tokenizer.json` from a repo on the Hugging Face Hub and loads it.
  #[napi]
  pub fn from_pretrained<'env>(
    env: &'env Env,
    identifier: String,
    options: Option<PretrainedOptions<'env>>,
  ) -> Result<PromiseRaw<'env, Tokenizer>> {
    hub::from_pretrained(env, &identifier, options)
  }

  /// Encodes the given text, or pair of texts, to token ids. The post-processor joins a pair,
  /// for example as `[CLS] A [SEP] B [SEP]`.
  #[napi]
  pub fn encode(
    &self,
    #[napi(ts_arg_type = "string | [string, string]")] input: TextInput,
    options: Option<EncodeOptions>,
  ) -> Result<Encoding> {
    let encoding = self
      .0
      .encode(
        Inputs::Single(text_input(input)?),
        &Self::encode_options(options)?,
      )
      .wait()
      .map_err(err)?
      .pop()
      .expect("encoding a single input gives exactly one encoding");
    Ok(Encoding(encoding))
  }

  /// Encodes the given text, or pair of texts, and returns the token of each id.
  ///
  /// Shorthand for `decodeTokens(encode(input, options).ids)`.
  #[napi]
  pub fn tokenize(
    &self,
    #[napi(ts_arg_type = "string | [string, string]")] input: TextInput,
    options: Option<EncodeOptions>,
  ) -> Result<Vec<String>> {
    let encoding = self.encode(input, options)?;
    Ok(self.decode_tokens(encoding.0.ids(), None))
  }

  /// Encodes a batch of texts, or pairs of texts. A batch can mix both. The encodings come back
  /// in input order.
  #[napi]
  pub fn encode_batch(
    &self,
    #[napi(ts_arg_type = "Array<string | [string, string]>")] inputs: Vec<TextInput>,
    options: Option<EncodeOptions>,
  ) -> Result<Vec<Encoding>> {
    let inputs = inputs.into_iter().map(text_input).collect::<Result<_>>()?;
    let encodings = self
      .0
      .encode(Inputs::Batch(inputs), &Self::encode_options(options)?)
      .wait()
      .map_err(err)?;
    Ok(encodings.into_iter().map(Encoding).collect())
  }

  /// Drops the two remaining per-call costs of [`Self::encode`]: the JS string -> UTF-8 copy
  /// (as fast as the tokenizer itself, so it halves throughput) and the fresh `ArrayBuffer`
  /// (388 ns of a 789 ns call). Returns how many ids were written.
  #[napi]
  pub fn encode_bytes_into(
    &self,
    text: &[u8],
    mut out: Uint32Array,
    options: Option<EncodeOptions>,
  ) -> Result<u32> {
    let text = std::str::from_utf8(text).map_err(err)?;
    let encodings = self
      .0
      .encode(text, &Self::encode_options(options)?)
      .wait()
      .map_err(err)?;
    let ids = encodings.first().map(|e| e.ids()).unwrap_or(&[]);
    // SAFETY: JS is blocked for this synchronous call, so nothing else aliases `out`.
    let dst = unsafe { out.as_mut() };
    if ids.len() > dst.len() {
      return Err(err(format!(
        "need {} ids, buffer holds {}",
        ids.len(),
        dst.len()
      )));
    }
    dst[..ids.len()].copy_from_slice(ids);
    Ok(ids.len() as u32)
  }

  /// Decodes token ids back into text.
  ///
  /// `skipSpecialTokens` drops special tokens from the text. `true` when left out.
  #[napi]
  pub fn decode(&self, ids: &[u32], skip_special_tokens: Option<bool>) -> Result<String> {
    let options = pipeline::DecodeOptions::default()
      .with_skip_special_tokens(skip_special_tokens.unwrap_or(true));
    self.0.decode(ids, &options).map_err(err)
  }

  /// Converts token ids to their tokens. This does not run the decoder, so each token keeps its
  /// spelling in the vocabulary: a byte-level BPE token reads `Ġworld`, not ` world`.
  ///
  /// `skipSpecialTokens` drops special tokens. `false` when left out. Ids not in the vocabulary
  /// are dropped.
  #[napi]
  pub fn decode_tokens(&self, ids: &[u32], skip_special_tokens: Option<bool>) -> Vec<String> {
    let options = pipeline::DecodeOptions::default()
      .with_skip_special_tokens(skip_special_tokens.unwrap_or(false));
    self.0.decode_tokens(ids, &options)
  }
}
