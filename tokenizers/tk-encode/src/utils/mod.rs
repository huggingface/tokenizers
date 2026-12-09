pub(crate) mod cache;
pub(crate) mod word_cache;

mod regex;
pub use regex::{RegexPattern, RegexSyntax, SysRegex};

// Recognize known GPT pre-tokenization regexes and route them to bitcannon's native (unrolled) FSM.
mod unrolled_regex;
pub use unrolled_regex::DEEPSEEK_PATTERNS;
pub(crate) use unrolled_regex::{Grammar, is_deepseek, recognize};

pub mod byte_level;
pub(crate) mod padding;
pub(crate) mod perfect_hash;
pub mod search;
pub(crate) mod truncation;

#[cfg(feature = "normalizers")]
pub(crate) mod unicode;
