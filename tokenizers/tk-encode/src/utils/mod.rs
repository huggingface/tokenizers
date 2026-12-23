pub(crate) mod cache;
pub(crate) mod word_cache;

pub(crate) mod regex;
pub use regex::SysRegex;

// Recognize known GPT pre-tokenization regexes and route them to bitcannon's native (unrolled) FSM.
mod unrolled_regex;
#[cfg(test)]
pub(crate) use unrolled_regex::DEEPSEEK_PATTERNS;
pub(crate) use bitcannon::Grammar;
pub(crate) use unrolled_regex::{is_deepseek, recognize};

pub(crate) mod byte_level;
pub(crate) mod padding;
pub(crate) mod perfect_hash;
pub(crate) mod search;
pub(crate) mod truncation;

#[cfg(feature = "normalizers")]
pub(crate) mod unicode;
