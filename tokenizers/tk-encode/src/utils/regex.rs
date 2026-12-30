//! Regex patterns: the syntax a pattern is written in, and the engine that runs it.
//!
//! The engine is optional. Only a regex pattern that bitcannon does not cover needs it.
//! With the `fancy-regex` feature off, a stub compiles and those patterns fail at load.

#[cfg(feature = "fancy-regex")]
mod fancy_regex;
#[cfg(feature = "fancy-regex")]
mod oniguruma_compat;
#[cfg(feature = "fancy-regex")]
pub use self::fancy_regex::SysRegex;
#[cfg(not(feature = "fancy-regex"))]
mod no_regex;
#[cfg(not(feature = "fancy-regex"))]
pub use no_regex::SysRegex;

/// A regex pattern and the syntax it is written in.
///
/// Written down as `{"pattern": "...", "syntax": "..."}`, the value of a pattern's `"Regex"` key.
/// A pattern built from a string is in fancy-regex syntax.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct RegexPattern {
    pub pattern: String,
    pub syntax: RegexSyntax,
}

impl RegexPattern {
    pub fn new(pattern: String, syntax: RegexSyntax) -> Self {
        Self { pattern, syntax }
    }
}

impl<S: Into<String>> From<S> for RegexPattern {
    fn from(pattern: S) -> Self {
        Self::new(pattern.into(), RegexSyntax::FancyRegex)
    }
}

/// The dialect a regex pattern is written in.
///
/// Releases up to 0.23 compiled every regex with Oniguruma. fancy-regex reads a few constructs
/// differently: `\d{3}+` repeats `\d{3}` in Oniguruma and is possessive in fancy-regex.
///
/// The difference reaches token ids for tiktoken's `cl100k_base` pattern, whose digit rule is
/// `\p{N}{1,3}+`: fancy-regex cuts `1234567` into `123`, `456` and `7`, as tiktoken does, and
/// Oniguruma keeps the whole run in one piece.
///
/// [`RegexSyntax::Oniguruma`] compiles the pattern in fancy-regex's Oniguruma mode.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum RegexSyntax {
    /// The syntax of the regexes in a `tokenizer.json` written before version `"2.0"`.
    Oniguruma,
    #[default]
    FancyRegex,
}
