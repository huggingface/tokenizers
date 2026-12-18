/// Per-call options for [`Tokenizer::decode`] and the other decode methods.
///
/// [`DecodeOptions::default`] skips special tokens.
/// [`DecodeOptions::keep_specials`] keeps special tokens.
///
/// [`Tokenizer::decode`]: crate::pipeline::Tokenizer::decode
/// [`Tokenizer::decode_tokens`]: crate::pipeline::Tokenizer::decode_tokens
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct DecodeOptions {
    /// Whether to drop special tokens such as `[CLS]`, `<|endoftext|>` or `</s>` from the
    /// output. Defaults to `true`.
    pub skip_special_tokens: bool,
}

impl Default for DecodeOptions {
    fn default() -> Self {
        Self {
            skip_special_tokens: true,
        }
    }
}

impl DecodeOptions {
    /// Options that keep special tokens in the output.
    pub fn keep_specials() -> Self {
        Self {
            skip_special_tokens: false,
        }
    }

    /// Sets whether special tokens are skipped when decoding.
    pub fn with_skip_special_tokens(mut self, skip_special_tokens: bool) -> Self {
        self.skip_special_tokens = skip_special_tokens;
        self
    }
}
