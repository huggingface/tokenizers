//! The pattern argument of the components that search the text, like `Split` and `Replace`.
//!
//! Python passes either a `str`, matched literally, or a [`Regex`]. [`Pattern`] takes both and
//! converts them to the JSON `tokenizer.json` stores.

use pyo3::prelude::*;
use serde::{Deserialize, Serialize};
use tk::schemas::REGEX_SYNTAXES;
use tk::utils::SysRegex;
use tk::{RegexPattern, RegexSyntax};

use crate::components::macros::field_types::choice_json;
use crate::error::err;

/// `{"pattern": pattern, "syntax": syntax}`, the value of a pattern's `"Regex"` key in
/// `tokenizer.json`.
// `Deserialize` skips the compile check: it reads a pattern back from a spec, which `compile()`
// checks.
#[pyclass(frozen, from_py_object, module = "tokenizers")]
#[derive(Clone, Serialize, Deserialize)]
pub struct Regex {
    pattern: String,
    /// The `json` of one of [`REGEX_SYNTAXES`].
    syntax: String,
}

#[pymethods]
impl Regex {
    /// Fails on a pattern the rust regex engine cannot compile. `syntax` is `"fancy_regex"` or
    /// `"oniguruma"`, the dialect the pattern is written in.
    #[new]
    #[pyo3(signature = (pattern, *, syntax = "fancy_regex"))]
    fn new(pattern: String, syntax: &str) -> PyResult<Self> {
        let syntax = choice_json("syntax", syntax, REGEX_SYNTAXES)?;
        let regex_syntax = match syntax {
            "oniguruma" => RegexSyntax::Oniguruma,
            "fancy_regex" => RegexSyntax::FancyRegex,
            other => unreachable!("choice_json returns the json of a REGEX_SYNTAXES, got {other}"),
        };
        let regex = RegexPattern::new(pattern, regex_syntax);
        SysRegex::new(&regex).map_err(err)?;
        Ok(Self {
            pattern: regex.pattern,
            syntax: syntax.to_owned(),
        })
    }
}

/// A pattern from `tokenizer.json`: `{"String": ...}` or
/// `{"Regex": {"pattern": ..., "syntax": ...}}`.
#[derive(FromPyObject, IntoPyObject, Serialize, Deserialize)]
pub(crate) enum Pattern {
    String(String),
    Regex(Regex),
}
