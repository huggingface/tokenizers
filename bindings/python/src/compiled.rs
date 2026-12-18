use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;

use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBytes, PyDict};
use tk::PaddingParams;
use tk::TruncationParams;
use tk::pipeline;
use tk::pipeline::DecodeOptions;
use tk::pipeline::EncodeOptions;
use tk::pipeline::Input;
use tk::pipeline::Inputs;
use tk::pipeline::Tokenizer;

use crate::added_token::AddedToken;
use crate::decode_stream::DecodeStream;
use crate::encoding::Encoding;
use crate::error::err;
use crate::input::PyInput;
use crate::options::OverrideSentinel;
use crate::tokenizer::TokenizerSpec;
use crate::type_hints::AddedTokens;
use crate::type_hints::TokenIds;

/// A tokenizer built by `Tokenizer.compile()`. Encodes text into token ids, and decodes token
/// ids back into text.
///
/// A compiled tokenizer is immutable and can be shared across threads.
///
/// Unpickling a CompiledTokenizer runs the compilation logic again.
/// It is recommended to unpickle once per process.
#[pyclass(frozen, dict, module = "tokenizers")]
pub struct CompiledTokenizer {
    pipeline: Tokenizer,
    /// The config `pipeline` was compiled from. Used for pickling.
    spec: TokenizerSpec,
    /// The `added_tokens` dict, built on first read.
    added_tokens: PyOnceLock<Py<PyDict>>,
}

impl CompiledTokenizer {
    pub(crate) fn pipeline(&self) -> &Tokenizer {
        &self.pipeline
    }

    pub(crate) fn new(py: Python<'_>, spec: TokenizerSpec) -> PyResult<Self> {
        // py.detach releases the GIL while the Rust code runs.
        let pipeline = py.detach(|| spec.compile()).map_err(err)?;
        Ok(Self {
            pipeline,
            spec,
            added_tokens: PyOnceLock::new(),
        })
    }

    fn encode_one(
        &self,
        input: PyInput,
        options: &EncodeOptions,
    ) -> tk::Result<pipeline::Encoding> {
        let mut encodings = self.pipeline.encode(input, options).wait()?;
        Ok(encodings
            .pop()
            .expect("a single input encodes to one encoding"))
    }
}

fn encode_options(
    add_special_tokens: bool,
    encode_special_tokens: bool,
    padding: OverrideSentinel<PaddingParams>,
    truncation: OverrideSentinel<TruncationParams>,
) -> EncodeOptions {
    let mut options = EncodeOptions::default();
    options.add_special_tokens = add_special_tokens;
    options.encode_special_tokens = encode_special_tokens;
    options.padding = padding.into();
    options.truncation = truncation.into();
    options
}

#[pymethods]
impl CompiledTokenizer {
    /// Encodes the given text, or pair of texts, to token ids.
    ///
    /// Args:
    ///     input: str or tuple[str, str]
    ///         A text, or a pair of texts given as a two-item tuple or list.
    ///         The post-processor joins a pair, for example as `[CLS] A [SEP] B [SEP]`.
    ///     add_special_tokens: bool
    ///          Whether the post-processor adds its special tokens, such as `[CLS]` and `[SEP]`.
    ///     encode_special_tokens: bool
    ///         Whether special tokens should be encoded, ie go through the tokenizer model (`True`)
    ///         or be replaced by their id in the added vocabulary.
    ///     padding: `Padding` or `None`
    ///         Padding options. Pass `None` to disable padding.
    ///         When omitted, uses the padding the tokenizer had when compiled.
    ///     truncation: `Truncation` or `None`
    ///         Truncation options. Pass `None` to disable truncation.
    ///         When omitted, uses the truncation the tokenizer had when compiled.
    ///
    /// Returns:
    ///     Encoding
    #[pyo3(signature = (input, *, add_special_tokens=true, encode_special_tokens=false, padding=OverrideSentinel::<PaddingParams>::InheritConfig, truncation=OverrideSentinel::<TruncationParams>::InheritConfig))]
    fn encode(
        &self,
        py: Python<'_>,
        input: PyInput,
        add_special_tokens: bool,
        encode_special_tokens: bool,
        padding: OverrideSentinel<PaddingParams>,
        truncation: OverrideSentinel<TruncationParams>,
    ) -> PyResult<Encoding> {
        let options = encode_options(
            add_special_tokens,
            encode_special_tokens,
            padding,
            truncation,
        );
        // py.detach releases the GIL while the Rust code runs.
        let encoding = py
            .detach(|| self.encode_one(input, &options))
            .map_err(err)?;
        Ok(Encoding::from(encoding))
    }

    /// Encodes the given text, or pair of texts, and returns the string representation of each token.
    ///
    /// Shorthand for `decode_tokens(encode(input))`.
    /// If you also need to access token ids, use `encode(input)`.
    ///
    /// Args:
    ///     input: str or tuple[str, str]
    ///         A text, or a pair of texts given as a two-item tuple or list.
    ///         The post-processor joins a pair, for example as `[CLS] A [SEP] B [SEP]`.
    ///     add_special_tokens: bool
    ///          Whether the post-processor adds its special tokens, such as `[CLS]` and `[SEP]`.
    ///     encode_special_tokens: bool
    ///         Whether special tokens should be encoded, ie go through the tokenizer model (`True`)
    ///         or be replaced by their id in the added vocabulary.
    ///     padding: `Padding` or `None`
    ///         Padding options. Pass `None` to disable padding.
    ///         When omitted, uses the padding the tokenizer had when compiled.
    ///     truncation: `Truncation` or `None`
    ///         Truncation options. Pass `None` to disable truncation.
    ///         When omitted, uses the truncation the tokenizer had when compiled.
    ///
    /// Returns:
    ///     list[str]
    #[pyo3(signature = (input, *, add_special_tokens=true, encode_special_tokens=false, padding=OverrideSentinel::<PaddingParams>::InheritConfig, truncation=OverrideSentinel::<TruncationParams>::InheritConfig))]
    fn tokenize(
        &self,
        py: Python<'_>,
        input: PyInput,
        add_special_tokens: bool,
        encode_special_tokens: bool,
        padding: OverrideSentinel<PaddingParams>,
        truncation: OverrideSentinel<TruncationParams>,
    ) -> PyResult<Vec<String>> {
        let options = encode_options(
            add_special_tokens,
            encode_special_tokens,
            padding,
            truncation,
        );
        // py.detach releases the GIL while the Rust code runs.
        py.detach(|| -> tk::Result<Vec<String>> {
            let encoding = self.encode_one(input, &options)?;
            Ok(self
                .pipeline
                .decode_tokens(encoding.ids(), &DecodeOptions::keep_specials()))
        })
        .map_err(err)
    }

    /// Encodes a batch of texts, or pairs of texts.
    /// The encodings come back in input order.
    ///
    /// Args:
    ///     inputs: list[str | tuple[str, str]]
    ///         The batch to encode. Each item is a text, or a pair of texts given as a two-item
    ///         tuple or list. A batch can mix both.
    ///     add_special_tokens: bool
    ///         Whether the post-processor adds its special tokens, such as `[CLS]` and `[SEP]`.
    ///     encode_special_tokens: bool
    ///         Whether special tokens should be encoded, ie go through the tokenizer model (`True`)
    ///         or be replaced by their id in the added vocabulary.
    ///     padding: `Padding` or `None`
    ///         Padding options. Pass `None` to disable padding.
    ///         When omitted, uses the padding the tokenizer had when compiled.
    ///     truncation: `Truncation` or `None`
    ///         Truncation options. Pass `None` to disable truncation.
    ///         When omitted, uses the truncation the tokenizer had when compiled.
    ///
    /// Returns:
    ///     List[Encoding]
    #[pyo3(signature = (inputs, *, add_special_tokens=true, encode_special_tokens=false, padding=OverrideSentinel::<PaddingParams>::InheritConfig, truncation=OverrideSentinel::<TruncationParams>::InheritConfig))]
    fn encode_batch(
        &self,
        py: Python<'_>,
        inputs: Vec<PyInput>,
        add_special_tokens: bool,
        encode_special_tokens: bool,
        padding: OverrideSentinel<PaddingParams>,
        truncation: OverrideSentinel<TruncationParams>,
    ) -> PyResult<Vec<Encoding>> {
        let options = encode_options(
            add_special_tokens,
            encode_special_tokens,
            padding,
            truncation,
        );
        let inputs = Inputs::Batch(inputs.into_iter().map(Input::from).collect());
        // py.detach releases the GIL while the Rust code runs.
        let encodings = py
            .detach(|| self.pipeline.encode(inputs, &options).wait())
            .map_err(err)?;
        Ok(encodings.into_iter().map(Encoding::from).collect())
    }

    /// Encodes a UTF-8 text file in a stream, without loading it into Python.
    ///
    /// Rust threads read and encode the file piece by piece, and the returned iterator yields the token ids
    /// of each piece, in file order, as a ``DLPackExporter`` (no ``Encoding``, no Python string): read it with
    /// ``numpy.from_dlpack`` or ``torch.from_dlpack``, as ``int64``. Concatenated, they are ``encode(open(path).read(), add_special_tokens=add_special_tokens).ids``.
    /// The threads run at most ``window`` pieces ahead of the consumer, so memory stays bounded.
    /// The file is cut only where the tokenizer restarts identically (before a ``\n`` between ASCII letters or
    /// digits for GPT regexes, whitespace and BERT, before a space for a splitting ``Metaspace``); otherwise it is
    /// one piece.
    ///
    /// Args:
    ///     path: The file to encode.
    ///     threads: Number of encoding threads (default: all available cores).
    ///     chunk_kb: Approximate size of a piece, in KiB.
    ///     window: Maximum number of pieces encoded ahead of the consumer (default: 4 × threads).
    ///     add_special_tokens: Whether to add the post-processor's special tokens to each piece.
    ///
    /// Returns:
    ///     An iterator of ``DLPackExporter``
    #[pyo3(signature = (path, *, threads=None, chunk_kb=1024, window=None, add_special_tokens=false))]
    fn encode_file(
        &self,
        path: PathBuf,
        threads: Option<usize>,
        chunk_kb: usize,
        window: Option<usize>,
        add_special_tokens: bool,
    ) -> PyResult<crate::stream::EncodeStream> {
        let threads =
            threads.unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()));
        let mut options = EncodeOptions::no_specials();
        options.add_special_tokens = add_special_tokens;
        // a piece is not a sequence: padding or truncating it would change the concatenation
        options.padding = tk::pipeline::Override::Off;
        options.truncation = tk::pipeline::Override::Off;
        crate::stream::EncodeStream::start(
            &self.pipeline,
            &path.to_string_lossy(),
            options,
            threads,
            chunk_kb.max(1) << 10,
            window.unwrap_or(4 * threads).max(threads),
        )
    }

    /// Decodes token ids back into text
    ///
    /// Args:
    ///     ids:
    ///         The ids to decode, an `Encoding`, a numpy array or any sequence of ints.
    ///     skip_special_tokens: bool
    ///         Whether special tokens should not be added to the decoded text.
    ///
    /// Returns:
    ///     str
    #[pyo3(signature = (ids, skip_special_tokens=true))]
    fn decode(
        &self,
        py: Python<'_>,
        ids: TokenIds<'_>,
        skip_special_tokens: bool,
    ) -> PyResult<String> {
        let ids = ids.as_slice();
        let options = DecodeOptions::default().with_skip_special_tokens(skip_special_tokens);
        // py.detach releases the GIL while the Rust code runs.
        py.detach(|| self.pipeline.decode(ids, &options))
            .map_err(err)
    }

    /// Converts token ids to their string representation. This does NOT apply the decoder.
    ///
    /// Args:
    ///     ids:
    ///         The ids to convert, an `Encoding`, a numpy array or any sequence of ints.
    ///     skip_special_tokens: bool
    ///         Whether to skip special tokens
    ///
    /// Returns:
    ///     list[str]
    #[pyo3(signature = (ids, skip_special_tokens=false))]
    fn decode_tokens(
        &self,
        py: Python<'_>,
        ids: TokenIds<'_>,
        skip_special_tokens: bool,
    ) -> PyResult<Vec<String>> {
        let ids = ids.as_slice();
        let options = DecodeOptions::default().with_skip_special_tokens(skip_special_tokens);
        // py.detach releases the GIL while the Rust code runs.
        Ok(py.detach(|| self.pipeline.decode_tokens(ids, &options)))
    }

    /// Creates a `DecodeStream` bound to this tokenizer.
    ///
    /// Args:
    ///     ids:
    ///         The prompt ids that come before the stream. `step` decodes them as context, but
    ///         never returns their text.
    ///     skip_special_tokens: bool
    ///         Whether to leave special tokens out of the text.
    ///
    /// Returns:
    ///     DecodeStream
    #[pyo3(signature = (ids=None, skip_special_tokens=false))]
    fn decode_stream(&self, ids: Option<TokenIds<'_>>, skip_special_tokens: bool) -> DecodeStream {
        DecodeStream::from_parts(self.pipeline.clone(), ids, skip_special_tokens)
    }

    /// The added tokens, indexed by their token id, in ascending id order.
    // The core rebuilds its tokens on every call, so the dict is built once and cached.
    // Each read returns a shallow copy: a caller's edits never reach the cache.
    #[getter]
    fn added_tokens<'py>(&self, py: Python<'py>) -> PyResult<AddedTokens<'py>> {
        let added_tokens = self.added_tokens.get_or_try_init(py, || {
            let decoder = self
                .pipeline
                .get_added_vocabulary()
                .get_added_tokens_decoder();
            // Collect into a BTreeMap so the dict is sorted by id.
            let by_id: BTreeMap<u32, AddedToken> =
                decoder.map(|(id, token)| (id, token.into())).collect();
            PyResult::Ok(by_id.into_pyobject(py)?.unbind())
        })?;
        Ok(AddedTokens(added_tokens.bind(py).copy()?))
    }

    /// Returns `added_tokens`. Deprecated: use the `added_tokens` property instead.
    #[pyo3(warn(
        message = "`get_added_tokens_decoder()` is deprecated, use the `added_tokens` property instead",
        category = pyo3::exceptions::PyDeprecationWarning
    ))]
    fn get_added_tokens_decoder<'py>(&self, py: Python<'py>) -> PyResult<AddedTokens<'py>> {
        self.added_tokens(py)
    }

    /// Returns the vocabulary, as a dict from token to id.
    ///
    /// Args:
    ///     with_added_tokens: bool
    ///         Whether to include the added tokens, such as special tokens.
    ///
    /// Returns:
    ///     dict[str, int]
    #[pyo3(signature = (with_added_tokens=true))]
    fn get_vocab(&self, py: Python<'_>, with_added_tokens: bool) -> HashMap<String, u32> {
        // py.detach releases the GIL while the Rust code runs.
        py.detach(|| self.pipeline.get_vocab(with_added_tokens).collect())
    }

    /// Returns the size of the vocabulary.
    ///
    /// Args:
    ///     with_added_tokens: bool
    ///         Whether to count the added tokens, such as special tokens.
    ///
    /// Returns:
    ///     int
    #[pyo3(signature = (with_added_tokens=true))]
    fn get_vocab_size(&self, py: Python<'_>, with_added_tokens: bool) -> usize {
        // py.detach releases the GIL while the Rust code runs.
        py.detach(|| self.pipeline.get_vocab_size(with_added_tokens))
    }

    /// Converts a token to its id.
    ///
    /// Takes the token as `get_vocab()` returns it, e.g. `"Ġhe"` for GPT-2's `" he"`.
    ///
    /// Args:
    ///     token: str
    ///         The token to convert.
    ///
    /// Returns:
    ///     int or None: `None` when the token is not in the vocabulary.
    fn token_to_id(&self, token: &str) -> Option<u32> {
        self.pipeline.token_to_id(token)
    }

    /// Converts an id to its token.
    ///
    /// Args:
    ///     id: int
    ///         The id to convert.
    ///
    /// Returns:
    ///     str or None: `None` when the id is not in the vocabulary.
    fn id_to_token(&self, id: u32) -> Option<String> {
        self.pipeline.id_to_token(id)
    }

    /// Returns `self`: a compiled tokenizer cannot be changed, so a copy would be identical.
    fn __copy__(slf: Bound<'_, Self>) -> Bound<'_, Self> {
        slf
    }

    /// Returns `self`: a compiled tokenizer cannot be changed, so a copy would be identical.
    fn __deepcopy__<'py>(slf: Bound<'py, Self>, _memo: &Bound<'py, PyDict>) -> Bound<'py, Self> {
        slf
    }

    fn __reduce__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyAny>, (Bound<'py, PyBytes>,))> {
        // py.detach releases the GIL while the Rust code runs.
        let json = py.detach(|| self.spec.to_json()).map_err(err)?;
        // Bytes, not str, for the same reason as `Tokenizer.__reduce__`.
        let json = PyBytes::new(py, json.as_bytes());
        Ok((py.get_type::<Self>().getattr("_unpickle")?, (json,)))
    }

    #[staticmethod]
    fn _unpickle(py: Python<'_>, json: &[u8]) -> PyResult<Self> {
        // py.detach releases the GIL while the Rust code runs.
        let (spec, pipeline) = py
            .detach(|| -> tk::Result<_> {
                let json = std::str::from_utf8(json)?;
                let spec = TokenizerSpec::from_json(json)?;
                let pipeline = spec.compile()?;
                Ok((spec, pipeline))
            })
            .map_err(err)?;
        Ok(Self {
            pipeline,
            spec,
            added_tokens: PyOnceLock::new(),
        })
    }

    fn __repr__(&self) -> PyResult<String> {
        self.spec.repr("CompiledTokenizer")
    }
}
