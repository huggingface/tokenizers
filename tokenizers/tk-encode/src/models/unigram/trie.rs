//! Byte trie used for Unigram prefix enumeration.
//!
//! This uses `yada`, the project's existing double-array trie implementation, so construction and
//! prefix lookup share the same layout and behavior as the other model crates.

use std::borrow::Cow;

use yada::DoubleArray;
use yada::builder::DoubleArrayBuilder;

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
        self.entries
            .sort_unstable_by(|(left, _), (right, _)| left.cmp(right));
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
        }
    }
}

#[derive(Clone, Default)]
pub struct Trie {
    trie: Option<DoubleArray<Vec<u8>>>,
}

impl Trie {
    #[inline]
    pub fn for_each_common_prefix_value(&self, labels: &[u8], mut visit: impl FnMut(usize, u32)) {
        let Some(trie) = &self.trie else {
            return;
        };
        let key = trie_key(labels);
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
        let mut builder = TrieBuilder::default();
        builder.push_with_value(b"token", 3);
        builder.push_with_value(b"token", 9);
        let trie = builder.build();

        assert_eq!(values(&trie, b"token"), [(5, 9)]);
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
