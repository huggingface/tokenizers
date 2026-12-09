use tokenizers::pipeline::{self, Inputs};
use tsify::Ts;

use wasm_bindgen::prelude::*;

mod encoding;
mod hub;
mod input;
mod options;

use options::convert_encode_options;

pub use encoding::Encoding;
pub use hub::PretrainedOptions;
pub use input::TextInput;
pub use options::EncodeOptions;

#[wasm_bindgen]
/// A tokenizer loaded from a `tokenizer.json`.
///
/// It lives in WebAssembly memory, which the garbage collector frees once the tokenizer is unreachable.
/// To free it right away, call {@link Tokenizer.free | free()} or declare it with `using`.
///
/// @example
/// ```ts
/// using tokenizer = Tokenizer.fromJson(json);
/// const { ids } = tokenizer.encode("Hello world");
/// ```
pub struct Tokenizer(pipeline::Tokenizer);

#[wasm_bindgen]
impl Tokenizer {
    /// Loads a tokenizer from the contents of a `tokenizer.json`.
    ///
    /// @param json - The contents of a `tokenizer.json` file.
    /// @returns The tokenizer.
    /// @throws If `json` is not valid JSON or does not describe a tokenizer.
    #[wasm_bindgen(js_name = fromJson)]
    pub fn from_json(json: &str) -> Result<Self, JsError> {
        let tok = tokenizers::from_str(json).map_err(js_err)?;
        Ok(Self(tok))
    }

    /// Downloads `tokenizer.json` from a repo on the Hugging Face Hub and loads it.
    ///
    /// @param identifier - The id of a model repo, such as `"openai-community/gpt2"`.
    /// @param options - See {@link PretrainedOptions}.
    /// @returns The tokenizer.
    /// @throws If the download fails, or the file does not describe a tokenizer.
    ///
    /// @example
    /// ```ts
    /// using tokenizer = await Tokenizer.fromPretrained("openai-community/gpt2");
    /// using pinned = await Tokenizer.fromPretrained("openai-community/gpt2", { revision: "607a30d" });
    /// using private = await Tokenizer.fromPretrained("user/private-model", { token: "hf_xxxxxxxxxxxxxxxxxxxxxxxx" });
    /// ```
    #[wasm_bindgen(js_name = fromPretrained)]
    pub async fn from_pretrained(
        identifier: String,
        options: Option<Ts<PretrainedOptions>>,
    ) -> Result<Tokenizer, JsValue> {
        let json = hub::fetch_tokenizer_json(&identifier, options).await?;
        Ok(Self::from_json(&json)?)
    }

    /// Encodes the given text, or pair of texts, to token ids.
    ///
    /// @param input - A text, or a pair of texts given as a two-item array. The post-processor
    /// joins a pair, for example as `[CLS] A [SEP] B [SEP]`.
    /// @param options - Settings for this call: whether to add special tokens, padding or
    /// truncation. Defaults to the tokenizer's config. See {@link EncodeOptions}.
    /// @returns The {@link Encoding}.
    /// @throws If the input is not a text or a pair, or the options do not match {@link EncodeOptions}.
    pub fn encode(
        &self,
        input: Ts<TextInput>,
        options: Option<Ts<EncodeOptions>>,
    ) -> Result<Encoding, JsError> {
        let input = input.to_rust()?;
        let options = convert_encode_options(options)?;
        let encoding = self
            .0
            .encode(input, &options)
            .wait()
            .map_err(js_err)?
            .pop()
            .expect("encoding a single input gives exactly one encoding");
        Ok(Encoding(encoding))
    }

    /// Encodes the given text, or pair of texts, and returns the token of each id.
    ///
    /// Shorthand for `decodeTokens(encode(input, options).ids)`.
    ///
    /// @param input - A text, or a pair of texts given as a two-item array.
    /// @param options - Settings for this call. See {@link EncodeOptions}.
    /// @returns The token of each id, special tokens included.
    /// @throws If the input is not a text or a pair, or the options do not match {@link EncodeOptions}.
    pub fn tokenize(
        &self,
        input: Ts<TextInput>,
        options: Option<Ts<EncodeOptions>>,
    ) -> Result<Vec<String>, JsError> {
        let encoding = self.encode(input, options)?;
        Ok(self.decode_tokens(encoding.0.ids(), None))
    }

    /// Encodes a batch of texts, or pairs of texts.
    ///
    /// @param inputs - The batch to encode. Each item is a text, or a pair of texts given as a
    /// two-item array. A batch can mix both.
    /// @param options - Settings for this call, applied to every item. See {@link EncodeOptions}.
    /// @returns The {@link Encoding} of each item, in input order.
    /// @throws If an item is not a text or a pair, or the options do not match {@link EncodeOptions}.
    #[wasm_bindgen(js_name = encodeBatch)]
    pub fn encode_batch(
        &self,
        inputs: Vec<Ts<TextInput>>,
        options: Option<Ts<EncodeOptions>>,
    ) -> Result<Vec<Encoding>, JsError> {
        let inputs = inputs
            .into_iter()
            .map(|input| Ok(input.to_rust()?.into()))
            .collect::<Result<_, JsError>>()?;
        let options = convert_encode_options(options)?;
        let encodings = self
            .0
            .encode(Inputs::Batch(inputs), &options)
            .wait()
            .map_err(js_err)?;
        Ok(encodings.into_iter().map(Encoding).collect())
    }

    /// Decodes token ids back into text.
    ///
    /// @param ids - The ids to convert, such as {@link Encoding.ids}.
    /// @param skipSpecialTokens - Whether special tokens are ignored. `true` when not specified.
    /// @returns The decoded text.
    pub fn decode(
        &self,
        ids: &[u32],
        #[wasm_bindgen(js_name = skipSpecialTokens)] skip_special_tokens: Option<bool>,
    ) -> Result<String, JsError> {
        let options = pipeline::DecodeOptions::default()
            .with_skip_special_tokens(skip_special_tokens.unwrap_or(true));
        self.0.decode(ids, &options).map_err(js_err)
    }

    /// Converts token ids to their tokens. This does not run the decoder, so each token keeps its
    /// spelling in the vocabulary: a byte-level BPE token reads `Ġworld`, not ` world`.
    ///
    /// @param ids - The ids to convert, such as {@link Encoding.ids}.
    /// @param skipSpecialTokens - Whether special tokens are ignored. `false` when not specified.
    /// @returns The token of each id found in the vocabulary. Ids not in the vocabulary are dropped.
    #[wasm_bindgen(js_name = decodeTokens)]
    pub fn decode_tokens(
        &self,
        ids: &[u32],
        #[wasm_bindgen(js_name = skipSpecialTokens)] skip_special_tokens: Option<bool>,
    ) -> Vec<String> {
        let options = pipeline::DecodeOptions::default()
            .with_skip_special_tokens(skip_special_tokens.unwrap_or(false));
        self.0.decode_tokens(ids, &options)
    }
}

fn js_err(err: Box<dyn std::error::Error + Send + Sync>) -> JsError {
    JsError::new(&err.to_string())
}
