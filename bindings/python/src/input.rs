use pyo3::FromPyObject;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use tk::pipeline::Input;

// A two-item list of strings is a pair of texts, or two words with `is_pretokenized`.
#[derive(FromPyObject)]
pub enum PyInput {
    Single(String),
    Strings(Vec<String>),
    WordsPair([Vec<String>; 2]),
}

impl PyInput {
    pub fn into_input(self, is_pretokenized: bool) -> PyResult<Input> {
        match (self, is_pretokenized) {
            (Self::Single(text), false) => Ok(Input::Single(text)),
            (Self::Strings(texts), false) => match <[String; 2]>::try_from(texts) {
                Ok([left, right]) => Ok(Input::Pair(left, right)),
                Err(_) => Err(not_a_text()),
            },
            (Self::WordsPair(_), false) => Err(not_a_text()),
            (Self::Strings(words), true) => Ok(Input::Words(words)),
            (Self::WordsPair([left, right]), true) => Ok(Input::WordsPair(left, right)),
            (Self::Single(_), true) => Err(PyTypeError::new_err(
                "with `is_pretokenized=True`, an input is a list of words or a pair of such lists",
            )),
        }
    }
}

fn not_a_text() -> PyErr {
    PyTypeError::new_err(
        "an input is a str or a pair of str, pass `is_pretokenized=True` to encode words",
    )
}
