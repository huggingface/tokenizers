use std::sync::OnceLock;

use pyo3::prelude::*;
use tk::pipeline::{self, Alignment, Token};

use crate::dlpack::{DLPackExporter, Field};
use crate::input::PyInput;

/// Text encoded to token ids by a tokenizer.
#[pyclass(frozen, eq, module = "tokenizers")]
pub struct Encoding {
    inner: pipeline::Encoding,
    type_ids: OnceLock<Vec<u32>>,
    attention_mask: OnceLock<Vec<u32>>,
}

impl From<pipeline::Encoding> for Encoding {
    fn from(encoding: pipeline::Encoding) -> Self {
        Self {
            inner: encoding,
            type_ids: OnceLock::new(),
            attention_mask: OnceLock::new(),
        }
    }
}

type PickledAlignment = (Vec<(usize, usize)>, Vec<Option<u32>>, Vec<Option<usize>>);

/// Index UTF-8 byte boundaries by their Python character index. ASCII positions already match.
pub(crate) struct CharacterPositions([Option<Vec<usize>>; 2]);

impl CharacterPositions {
    pub(crate) fn new(input: &PyInput) -> Self {
        fn positions(text: &str) -> Option<Vec<usize>> {
            if text.is_ascii() {
                return None;
            }
            let mut positions = Vec::with_capacity(text.len() + 1);
            for (index, (start, ch)) in text.char_indices().enumerate() {
                positions.resize(start + ch.len_utf8(), index);
            }
            let chars = positions.last().map_or(0, |&last| last + 1);
            positions.push(chars);
            Some(positions)
        }
        Self(match input {
            PyInput::Single(text) => [positions(text), None],
            PyInput::Pair([a, b]) => [positions(a), positions(b)],
        })
    }

    fn character_range(&self, sequence: usize, (start, end): (usize, usize)) -> (usize, usize) {
        self.0[sequence]
            .as_ref()
            .map_or((start, end), |positions| (positions[start], positions[end]))
    }
}

impl Encoding {
    pub(crate) fn with_positions(
        mut encoding: pipeline::Encoding,
        positions: CharacterPositions,
    ) -> Self {
        if let Some(alignment) = encoding.alignment_mut() {
            for (offset, &sequence) in alignment.offsets.iter_mut().zip(&alignment.sequence_ids) {
                *offset = sequence.map_or((0, 0), |sequence| {
                    positions.character_range(sequence, *offset)
                });
            }
        }
        Self::from(encoding)
    }

    pub(crate) fn get_ids(&self) -> &[u32] {
        Token::cast_slice(self.inner.ids())
    }
}

// The core stores "all zeros" type ids and an "all ones" mask as `None`, so equality compares
// the values Python sees, not the core's storage or which caches were filled.
impl PartialEq for Encoding {
    fn eq(&self, other: &Self) -> bool {
        self.ids() == other.ids()
            && self.type_ids() == other.type_ids()
            && self.attention_mask() == other.attention_mask()
            && self.inner.alignment() == other.inner.alignment()
    }
}

type UnpickleArguments = (Vec<u32>, Vec<u32>, Vec<u32>, Option<PickledAlignment>);

#[pymethods]
impl Encoding {
    /// The id of each token, as a list of ints.
    #[getter]
    pub(crate) fn ids(&self) -> &[u32] {
        self.get_ids()
    }

    /// The type id of each token, as a list of ints.
    #[getter]
    pub(crate) fn type_ids(&self) -> &[u32] {
        self.type_ids.get_or_init(|| {
            if let Some(inner) = self.inner.type_ids() {
                bytes_slice_to_u32(inner)
            } else {
                vec![0; self.inner.len()]
            }
        })
    }

    /// Attention mask when the encoding is padded: 1 for token ids, 0 for padding tokens.
    /// A list of ints.
    #[getter]
    pub(crate) fn attention_mask(&self) -> &[u32] {
        self.attention_mask.get_or_init(|| {
            if let Some(inner) = self.inner.attention_mask() {
                bytes_slice_to_u32(inner)
            } else {
                vec![1; self.inner.len()]
            }
        })
    }

    /// Half-open character ranges in the original input, if requested.
    #[getter]
    fn offsets(&self) -> Option<&[(usize, usize)]> {
        self.inner.offsets()
    }

    /// The originating word index within each input sequence, if requested.
    #[getter]
    fn word_ids(&self) -> Option<&[Option<u32>]> {
        self.inner.word_ids()
    }

    /// The originating input sequence for each token, if requested.
    #[getter]
    fn sequence_ids(&self) -> Option<&[Option<usize>]> {
        self.inner.sequence_ids()
    }

    /// Find the first token covering a character position within an input sequence.
    #[pyo3(signature = (char_pos, sequence_index = 0))]
    fn char_to_token(&self, char_pos: usize, sequence_index: usize) -> Option<usize> {
        self.inner.char_to_token(char_pos, sequence_index)
    }

    /// Return the original character range for a token.
    fn token_to_chars(&self, token_index: usize) -> Option<(usize, usize)> {
        self.inner.token_to_chars(token_index)
    }

    /// Return the originating input sequence for a token.
    fn token_to_sequence(&self, token_index: usize) -> Option<usize> {
        self.inner.token_to_sequence(token_index)
    }

    /// Return the originating word within the token's input sequence.
    fn token_to_word(&self, token_index: usize) -> Option<u32> {
        self.inner.token_to_word(token_index)
    }

    /// Return the half-open token range for a word in one input sequence.
    #[pyo3(signature = (word_index, sequence_index = 0))]
    fn word_to_tokens(&self, word_index: u32, sequence_index: usize) -> Option<(usize, usize)> {
        self.inner.word_to_tokens(word_index, sequence_index)
    }

    /// Return the original character range for a word in one input sequence.
    #[pyo3(signature = (word_index, sequence_index = 0))]
    fn word_to_chars(&self, word_index: u32, sequence_index: usize) -> Option<(usize, usize)> {
        self.inner.word_to_chars(word_index, sequence_index)
    }

    /// Find the word covering a character position within an input sequence.
    #[pyo3(signature = (char_pos, sequence_index = 0))]
    fn char_to_word(&self, char_pos: usize, sequence_index: usize) -> Option<u32> {
        self.inner.char_to_word(char_pos, sequence_index)
    }

    /// The id of each token, for `torch.tensor` and `numpy.from_dlpack` to read as `int64`.
    #[getter]
    fn ids_dlpack(slf: Bound<'_, Self>) -> DLPackExporter {
        DLPackExporter::new(slf, Field::Ids)
    }

    /// The type id of each token, for `torch.tensor` and `numpy.from_dlpack` to read as `int64`.
    #[getter]
    fn type_ids_dlpack(slf: Bound<'_, Self>) -> DLPackExporter {
        DLPackExporter::new(slf, Field::TypeIds)
    }

    /// The attention mask, for `torch.tensor` and `numpy.from_dlpack` to read as `int64`.
    /// When the encoding is padded: 1 for token ids, 0 for padding tokens.
    #[getter]
    fn attention_mask_dlpack(slf: Bound<'_, Self>) -> DLPackExporter {
        DLPackExporter::new(slf, Field::AttentionMask)
    }

    /// The number of tokens in the encoding
    fn __len__(&self) -> usize {
        self.ids().len()
    }

    /// Pickle rebuilds an `Encoding` by calling `_unpickle` with these arguments.
    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyAny>, UnpickleArguments)> {
        let arguments = (
            self.ids().to_vec(),
            self.type_ids().to_vec(),
            self.attention_mask().to_vec(),
            self.inner.alignment().map(|alignment| {
                (
                    alignment.offsets.clone(),
                    alignment.word_ids.clone(),
                    alignment.sequence_ids.clone(),
                )
            }),
        );
        Ok((py.get_type::<Self>().getattr("_unpickle")?, arguments))
    }

    /// Unpickles an `Encoding`
    #[staticmethod]
    #[pyo3(signature = (ids, type_ids, attention_mask, alignment=None))]
    fn _unpickle(
        ids: Vec<u32>,
        type_ids: Vec<u8>,
        attention_mask: Vec<u8>,
        alignment: Option<PickledAlignment>,
    ) -> PyResult<Self> {
        let length = ids.len();
        let mut inner = pipeline::Encoding::new(
            ids.into_iter().map(Token::from).collect(),
            Some(type_ids),
            Some(attention_mask),
        );
        if let Some((offsets, word_ids, sequence_ids)) = alignment {
            if offsets.len() != length || word_ids.len() != length || sequence_ids.len() != length {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "encoding alignment must have one entry per token",
                ));
            }
            inner = inner.with_alignment(Alignment {
                offsets,
                word_ids,
                sequence_ids,
            });
        }
        Ok(Self::from(inner))
    }

    fn __repr__(&self) -> String {
        format!(
            "Encoding(ids={:?}, type_ids={:?}, attention_mask={:?})",
            self.ids(),
            self.type_ids(),
            self.attention_mask()
        )
    }
}

fn bytes_slice_to_u32(slice: &[u8]) -> Vec<u32> {
    slice.iter().map(|&byte| byte as u32).collect()
}
