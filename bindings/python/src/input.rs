use pyo3::FromPyObject;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use tk::pipeline::Input;

// A two-item list of strings is a pair of texts, or two words with `is_pretokenized`.
#[derive(FromPyObject)]
pub enum PyInput {
    Single(String),
    // Ahead of `Words`: reading a pair as a `Vec` is slower.
    Pair([String; 2]),
    Words(Vec<String>),
    WordsPair([Vec<String>; 2]),
}

impl PyInput {
    pub fn into_input(self, is_pretokenized: bool) -> PyResult<Input> {
        match (self, is_pretokenized) {
            (Self::Single(text), false) => Ok(Input::Single(text)),
            (Self::Pair([left, right]), false) => Ok(Input::Pair(left, right)),
            (Self::Pair(words), true) => Ok(Input::Words(words.into())),
            (Self::Words(words), true) => Ok(Input::Words(words)),
            (Self::WordsPair([left, right]), true) => Ok(Input::WordsPair(left, right)),
            (Self::Single(_), true) => Err(PyTypeError::new_err(
                "with `is_pretokenized=True`, an input is a list of words or a pair of such lists",
            )),
            (Self::Words(_) | Self::WordsPair(_), false) => Err(PyTypeError::new_err(
                "an input is a str or a pair of str, pass `is_pretokenized=True` to encode words",
            )),
        }
    }
}
