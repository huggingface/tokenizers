use std::sync::atomic::{AtomicUsize, Ordering};

pub(crate) mod cache;
pub(crate) mod word_cache;

pub(crate) mod regex;
pub use regex::SysRegex;

// Recognize known GPT pre-tokenization regexes and route them to bitcannon's native (unrolled) FSM.
mod unrolled_regex;
pub(crate) use bitcannon::Grammar;
#[cfg(test)]
pub(crate) use unrolled_regex::DEEPSEEK_PATTERNS;
pub(crate) use unrolled_regex::{is_deepseek, recognize};

pub(crate) mod byte_level;
pub(crate) mod padding;
pub(crate) mod perfect_hash;
pub(crate) mod search;
pub(crate) mod truncation;

#[cfg(feature = "normalizers")]
pub(crate) mod unicode;

static NEXT_THREAD_ID: AtomicUsize = AtomicUsize::new(0);

/// A stable index for this thread. Each pool maps it to its own number of shards.
pub(crate) fn thread_index() -> usize {
    thread_local! {
        static INDEX: usize = NEXT_THREAD_ID.fetch_add(1, Ordering::Relaxed);
    }
    INDEX.with(|&index| index)
}
