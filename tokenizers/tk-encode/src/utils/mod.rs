pub(crate) mod cache;
// With `bbt-residue` on (and the unigram/wordpiece features off), the BPE model reaches the
// retention tier through the residue alias and the concrete Swiss type goes unused -- a
// feature-combination artifact, so the module's dead-code lint is muted for that build only.
#[cfg_attr(feature = "bbt-residue", allow(dead_code))]
pub(crate) mod word_cache;
#[cfg(feature = "bbt-residue")]
pub(crate) mod residue_cache;

// BBT milestone 7: the `bbt-residue` feature swaps the BPE retention tier for the
// residue-indexed compact table behind the same interface. The unigram/wordpiece caches are
// untouched (they import the concrete type).
#[cfg(feature = "bbt-residue")]
pub(crate) use residue_cache::ResidueCache as WordCache;
#[cfg(not(feature = "bbt-residue"))]
pub(crate) use word_cache::WordCache;

pub(crate) mod regex;
pub use regex::SysRegex;

// Recognize known GPT pre-tokenization regexes and route them to bitcannon's native (unrolled) FSM.
mod unrolled_regex;
#[cfg(test)]
pub(crate) use unrolled_regex::DEEPSEEK_PATTERNS;
pub(crate) use unrolled_regex::{Grammar, is_deepseek, recognize};

pub(crate) mod byte_level;
pub(crate) mod padding;
pub(crate) mod perfect_hash;
pub(crate) mod search;
pub(crate) mod truncation;

#[cfg(feature = "normalizers")]
pub(crate) mod unicode;
