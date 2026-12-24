use std::slice;

use pyo3::prelude::*;
use pyo3::type_hint_union;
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

enum StepIds<'py> {
    One(u32),
    Many(TokenIds<'py>),
}

impl<'py> FromPyObject<'_, 'py> for StepIds<'py> {
    type Error = PyErr;
    const INPUT_TYPE: pyo3::inspect::PyStaticExpr =
        type_hint_union!(u32::INPUT_TYPE, TokenIds::INPUT_TYPE);

    fn extract(obj: pyo3::Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        if !obj.is_instance_of::<pyo3::types::PyInt>() && obj.hasattr("__dlpack__")? {
            // Even a one-element device tensor may implement __index__. Inspect its
            // device before Python can implicitly synchronize and convert it.
            return crate::dlpack::import_ids(obj, true)
                .map(|ids| Self::Many(TokenIds::Copied(ids)));
        }
        if let Ok(id) = obj.extract::<u32>() {
            return Ok(Self::One(id));
        }
        obj.extract::<TokenIds>().map(Self::Many)
    }
}

impl StepIds<'_> {
    fn as_slice(&self) -> &[u32] {
        match self {
            Self::One(id) => slice::from_ref(id),
            Self::Many(ids) => ids.as_slice(),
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
    ///     id:
    ///         The next id, or several ids as a sequence, Encoding or contiguous
    ///         one-dimensional CPU DLPack integer tensor. Wait for any asynchronous
    ///         writes to host tensors to finish before calling step.
    ///
    /// Returns:
    ///     str | None
    ///         The new text, or `None` while the text ends with an incomplete character.
    fn step(&mut self, id: StepIds<'_>) -> PyResult<Option<String>> {
        self.0.step(id.as_slice()).map_err(err)
    }
}
