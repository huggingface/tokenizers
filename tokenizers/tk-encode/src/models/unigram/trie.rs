//! Byte trie used for Unigram prefix enumeration.
//!
//! This uses `yada`, the project's existing double-array trie implementation, so construction and
//! prefix lookup share the same layout and behavior as the other model crates.

use std::borrow::Cow;

use yada::DoubleArray;
use yada::builder::DoubleArrayBuilder;

/// yada cannot store the NUL byte as a label, so the trie holds NUL as 0xFF instead.
/// 0xFF is not a valid UTF-8 byte, and every key/query here comes from a `&str`
/// (vocabulary tokens and input text), so the mapping cannot collide with real input.
const NUL_IN_TRIE: u8 = 0xFF;

#[inline]
fn trie_byte(byte: u8) -> u8 {
    if byte == 0 { NUL_IN_TRIE } else { byte }
}

fn trie_key(bytes: &[u8]) -> Cow<'_, [u8]> {
    if !bytes.contains(&0) {
        Cow::Borrowed(bytes)
    } else {
        Cow::Owned(bytes.iter().copied().map(trie_byte).collect())
    }
}

#[derive(Default)]
pub struct TrieBuilder {
    entries: Vec<(Vec<u8>, u32)>,
}

impl TrieBuilder {
    pub fn push_with_value(&mut self, element: &[u8], value: u32) {
        if element.is_empty() {
            return;
        }
        self.entries
            .push((element.iter().copied().map(trie_byte).collect(), value));
    }

    pub fn build(mut self) -> Trie {
        let max_key_len = self
            .entries
            .iter()
            .map(|(key, _)| key.len())
            .max()
            .unwrap_or(0);
        // Stable sort: equal keys keep push order, so `dedup_by` below
        // deterministically retains the last-pushed value for a duplicate key
        // (`sort_unstable_by` would leave that choice arbitrary).
        self.entries
            .sort_by(|(left, _), (right, _)| left.cmp(right));
        self.entries.dedup_by(|right, left| {
            if left.0 == right.0 {
                left.1 = right.1;
                true
            } else {
                false
            }
        });

        if self.entries.is_empty() {
            return Trie::default();
        }

        let bytes = DoubleArrayBuilder::build(&self.entries)
            .expect("Unigram trie keys contain no NULs and values fit a u32");
        Trie {
            trie: Some(DoubleArray::new(bytes).expect("valid double-array trie")),
            max_key_len,
        }
    }
}

#[derive(Clone, Default)]
pub struct Trie {
    trie: Option<DoubleArray<Vec<u8>>>,
    /// Longest key, in bytes. Queries are truncated to this before the NUL
    /// scan/mapping, so looking up every position of a long input costs
    /// O(input * max_key_len), not O(input^2) when the input has no NUL.
    max_key_len: usize,
}

impl Trie {
    #[inline]
    pub fn for_each_common_prefix_value(&self, labels: &[u8], mut visit: impl FnMut(usize, u32)) {
        let Some(trie) = &self.trie else {
            return;
        };
        let key = trie_key(&labels[..labels.len().min(self.max_key_len)]);
        for (value, length) in trie.common_prefix_search(&key) {
            visit(length, value);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn values(trie: &Trie, query: &[u8]) -> Vec<(usize, u32)> {
        let mut values = Vec::new();
        trie.for_each_common_prefix_value(query, |length, value| {
            values.push((length, value));
        });
        values
    }

    #[test]
    fn returns_all_common_prefix_values() {
        let mut builder = TrieBuilder::default();
        builder.push_with_value(b"a", 3);
        builder.push_with_value(b"ab", 7);
        builder.push_with_value(b"abc", 11);
        let trie = builder.build();

        assert_eq!(values(&trie, b"abcd"), [(1, 3), (2, 7), (3, 11)]);
        assert_eq!(values(&trie, b"ax"), [(1, 3)]);
        assert!(values(&trie, b"x").is_empty());
    }

    #[test]
    fn duplicate_keys_keep_the_latest_value() {
        // Values are pushed out of order on purpose: the winner must be the
        // last pushed (7), not the largest value or an arbitrary equal key.
        let mut builder = TrieBuilder::default();
        builder.push_with_value(b"token", 9);
        builder.push_with_value(b"token", 3);
        builder.push_with_value(b"token", 7);
        let trie = builder.build();

        assert_eq!(values(&trie, b"token"), [(5, 7)]);
    }

    #[test]
    fn long_queries_are_truncated_to_the_longest_key() {
        let mut builder = TrieBuilder::default();
        builder.push_with_value(b"ab", 3);
        let trie = builder.build();

        let mut query = vec![b'a', b'b'];
        query.extend(std::iter::repeat_n(b'x', 10_000));
        assert_eq!(values(&trie, &query), [(2, 3)]);
    }

    #[test]
    fn empty_keys_are_not_matches() {
        let mut builder = TrieBuilder::default();
        builder.push_with_value(b"", 3);
        builder.push_with_value(b"a", 4);
        let trie = builder.build();

        assert_eq!(values(&trie, b"ab"), [(1, 4)]);
    }

    #[test]
    fn nul_is_mapped_without_colliding_with_utf8() {
        let mut builder = TrieBuilder::default();
        builder.push_with_value(&[0, b'a'], 3);
        let trie = builder.build();

        assert_eq!(values(&trie, &[0, b'a', b'b']), [(2, 3)]);
    }
}
