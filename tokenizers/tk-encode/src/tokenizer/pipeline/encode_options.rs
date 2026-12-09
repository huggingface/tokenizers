use crate::{PaddingParams, TruncationParams};

#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct EncodeOptions {
    /// Whether the post-processor should add special tokens to the sequence,
    /// e.g. `[CLS]`, `[SEP]`, `<|endoftext|>`, `</s>`. Defaults to `true`.
    pub add_special_tokens: bool,
    /// Whether special tokens found in the sequence should go through the tokenizer model (`true`)
    /// or be replaced by their id in the vocabulary (`false`). Defaults to `false`.
    pub encode_special_tokens: bool,
    /// Collect original-text byte offsets and word/sequence IDs. Defaults to `false`.
    pub return_offsets: bool,
    /// Override the tokenizer's padding options. Defaults to [`Override::InheritConfig`].
    pub padding: Override<PaddingParams>,
    pub truncation: Override<TruncationParams>,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        Self {
            add_special_tokens: true,
            encode_special_tokens: false,
            return_offsets: false,
            padding: Override::InheritConfig,
            truncation: Override::InheritConfig,
        }
    }
}

impl EncodeOptions {
    pub fn no_specials() -> Self {
        Self {
            add_special_tokens: false,
            ..Default::default()
        }
    }

    pub fn with_add_special_tokens(mut self, add_special_tokens: bool) -> Self {
        self.add_special_tokens = add_special_tokens;
        self
    }

    pub fn with_encode_special_tokens(mut self, encode_special_tokens: bool) -> Self {
        self.encode_special_tokens = encode_special_tokens;
        self
    }

    /// Override padding for this call. Accepts either a [`PaddingParams`] (wrapped in
    /// [`Override::With`]) or an explicit [`Override<PaddingParams>`].
    pub fn with_padding(mut self, padding: impl Into<Override<PaddingParams>>) -> Self {
        self.padding = padding.into();
        self
    }

    /// Disable padding for this call, ignoring any padding configured on the tokenizer.
    pub fn without_padding(mut self) -> Self {
        self.padding = Override::Off;
        self
    }

    /// Override truncation for this call. Accepts either a [`TruncationParams`] (wrapped in
    /// [`Override::With`]) or an explicit [`Override<TruncationParams>`].
    pub fn with_truncation(mut self, truncation: impl Into<Override<TruncationParams>>) -> Self {
        self.truncation = truncation.into();
        self
    }

    /// Disable truncation for this call, ignoring any truncation configured on the tokenizer.
    pub fn without_truncation(mut self) -> Self {
        self.truncation = Override::Off;
        self
    }
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub enum Override<T> {
    #[default]
    InheritConfig,
    Off,
    With(T),
}

impl<T> From<T> for Override<T> {
    fn from(value: T) -> Self {
        Self::With(value)
    }
}
