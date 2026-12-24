use std::slice;

use pyo3::prelude::*;
use tk::pipeline;

use crate::compiled::CompiledTokenizer;
use crate::error::err;
use crate::type_hints::TokenIds;

/// Decodes a stream of token ids, such as a model's output, into text as the ids arrive.
///
/// One character can span several tokens, so `step` returns `None` until the character is
/// complete.
///
/// Prefer `CompiledTokenizer.decode_stream()` as a shorthand for `DecodeStream(compiled, ...)`.
///
/// Args:
///     tokenizer: CompiledTokenizer
///         The tokenizer that decodes the ids.
///     ids: list[int] | None
///         The prompt ids that come before the stream. `step` decodes them as context, but
///         never returns their text.
///     skip_special_tokens: bool
///         Whether to leave special tokens out of the text.
///
/// Example::
///
///     >>> from tokenizers import Tokenizer
///     >>> compiled = Tokenizer.from_pretrained("Qwen/Qwen3-0.6B").compile()
///     >>> stream = compiled.decode_stream()
///     >>> for id in compiled.encode("Hello, streaming world!").ids:
///     ...     print(stream.step(id) or "", end="")
#[pyclass(module = "tokenizers.decoders")]
pub struct DecodeStream(pipeline::DecodeStream);

impl DecodeStream {
    pub(crate) fn from_parts(
        tokenizer: pipeline::Tokenizer,
        ids: Option<TokenIds<'_>>,
        skip_special_tokens: bool,
    ) -> Self {
        let prompt: Vec<u32> = match ids {
            Some(ids) => ids.as_slice().to_vec(),
            None => Vec::new(),
        };
        let options =
            pipeline::DecodeOptions::default().with_skip_special_tokens(skip_special_tokens);
        Self(tokenizer.decode_stream(prompt, options))
    }
}

#[derive(FromPyObject)]
enum StepIds {
    One(u32),
    Many(Vec<u32>),
}

impl StepIds {
    fn as_slice(&self) -> &[u32] {
        match self {
            Self::One(id) => slice::from_ref(id),
            Self::Many(ids) => ids,
        }
    }
}

#[pymethods]
impl DecodeStream {
    #[new]
    #[pyo3(signature = (tokenizer, ids=None, skip_special_tokens=false))]
    fn new(
        tokenizer: &CompiledTokenizer,
        ids: Option<TokenIds<'_>>,
        skip_special_tokens: bool,
    ) -> Self {
        Self::from_parts(tokenizer.pipeline().clone(), ids, skip_special_tokens)
    }

    /// Adds the next id, or several ids, to the stream and returns the new text.
    ///
    /// Args:
    ///     id: int | list[int]
    ///         The next id, or a list of the next ids.
    ///
    /// Returns:
    ///     str | None
    ///         The new text, or `None` while the text ends with an incomplete character.
    fn step(&mut self, id: StepIds) -> PyResult<Option<String>> {
        self.0.step(id.as_slice()).map_err(err)
    }

    /// Returns the text that `step` holds back, without consuming it.
    ///
    /// `step` returns `None` while the text ends with an incomplete character. When the stream
    /// ends there, `flush` returns that text, trailing U+FFFD included. The stream does not
    /// change, so a later `step` still completes the character and returns it whole.
    ///
    /// Returns:
    ///     str | None
    ///         The held-back text, or `None` when nothing is held back.
    fn flush(&self) -> PyResult<Option<String>> {
        self.0.flush().map_err(err)
    }
}
