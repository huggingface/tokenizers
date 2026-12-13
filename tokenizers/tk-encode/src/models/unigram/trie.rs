//! A byte trie for the Unigram model's prefix search.
//!
//! Built as a map-of-maps (which makes insertion simple), then flattened into one arena so the
//! search -- run at every character of every word the cache misses -- touches flat arrays instead
//! of chasing a hash map per byte. The root, which every search starts from and which has the most
//! children, is a direct 256-entry table; every other node's children are a sorted run of labels.
use ahash::AHashMap;

const NONE: u32 = u32::MAX;

#[derive(Default)]
pub struct TrieBuilder {
    root: BuildNode,
}

#[derive(Default)]
struct BuildNode {
    value: Option<u32>,
    children: AHashMap<u8, BuildNode>,
}

impl TrieBuilder {
    /// Insert `element`, ending at a leaf that carries `value` (the token's vocab id), so a
    /// prefix search answers with the id directly instead of the caller re-hashing the match.
    /// Inserting the same element again replaces its value.
    pub fn push(&mut self, element: &[u8], value: u32) {
        let mut node = &mut self.root;
        for label in element {
            node = node.children.entry(*label).or_default();
        }
        node.value = Some(value);
    }

    pub fn build(self) -> Trie {
        let mut trie = Trie {
            root: Box::new([NONE; 256]),
            nodes: Vec::new(),
            labels: Vec::new(),
            targets: Vec::new(),
        };
        // Breadth-first, so that a node's children are allocated (and laid out) together.
        let mut queue: std::collections::VecDeque<(u32, BuildNode)> = Default::default();
        let mut root_children: Vec<(u8, BuildNode)> = self.root.children.into_iter().collect();
        root_children.sort_unstable_by_key(|&(label, _)| label);
        for (label, child) in root_children {
            let index = trie.alloc(child.value);
            trie.root[label as usize] = index;
            queue.push_back((index, child));
        }
        while let Some((index, node)) = queue.pop_front() {
            let mut children: Vec<(u8, BuildNode)> = node.children.into_iter().collect();
            children.sort_unstable_by_key(|&(label, _)| label);
            let start = trie.labels.len() as u32;
            // Reserve the edge slots first: the children's own nodes are allocated after.
            for &(label, _) in &children {
                trie.labels.push(label);
                trie.targets.push(NONE);
            }
            for (k, (_, child)) in children.into_iter().enumerate() {
                let child_index = trie.alloc(child.value);
                trie.targets[start as usize + k] = child_index;
                queue.push_back((child_index, child));
            }
            let node = &mut trie.nodes[index as usize];
            node.edges_start = start;
            node.edges_end = trie.labels.len() as u32;
        }
        trie
    }
}

#[derive(Clone, Copy)]
struct Node {
    /// The id of the entry that ends here, [`NONE`] if none does.
    value: u32,
    /// This node's children are `labels[edges_start..edges_end]`, sorted, with `targets` beside.
    edges_start: u32,
    edges_end: u32,
}

#[derive(Clone)]
pub struct Trie {
    /// The node each first byte leads to, [`NONE`] if no entry starts with it.
    root: Box<[u32; 256]>,
    nodes: Vec<Node>,
    labels: Vec<u8>,
    targets: Vec<u32>,
}

impl Trie {
    fn alloc(&mut self, value: Option<u32>) -> u32 {
        self.nodes.push(Node {
            value: value.unwrap_or(NONE),
            edges_start: 0,
            edges_end: 0,
        });
        (self.nodes.len() - 1) as u32
    }

    #[inline]
    fn child(&self, node: u32, label: u8) -> Option<u32> {
        let node = &self.nodes[node as usize];
        let range = node.edges_start as usize..node.edges_end as usize;
        let labels = &self.labels[range.clone()];
        // Most nodes have a handful of children: a scan beats a binary search there.
        let k = if labels.len() <= 16 {
            labels.iter().position(|&l| l == label)?
        } else {
            labels.binary_search(&label).ok()?
        };
        Some(self.targets[range.start + k])
    }

    /// Every entry that is a prefix of `labels`, shortest first, as `(length, value)`.
    ///
    /// Yields lengths rather than the matched bytes, so a search allocates nothing: the caller
    /// already holds the input and can slice it.
    pub fn common_prefix_search<'a>(&'a self, labels: &'a [u8]) -> TrieIterator<'a> {
        TrieIterator {
            trie: self,
            node: NONE,
            labels,
            depth: 0,
        }
    }
}

pub struct TrieIterator<'a> {
    trie: &'a Trie,
    /// [`NONE`] before the first byte, which goes through the root table.
    node: u32,
    labels: &'a [u8],
    depth: usize,
}

impl Iterator for TrieIterator<'_> {
    type Item = (usize, u32);
    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        loop {
            let label = *self.labels.get(self.depth)?;
            let next = if self.depth == 0 {
                self.trie.root[label as usize]
            } else {
                self.trie.child(self.node, label)?
            };
            if next == NONE {
                return None;
            }
            self.node = next;
            self.depth += 1;
            let value = self.trie.nodes[next as usize].value;
            if value != NONE {
                return Some((self.depth, value));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_search_finds_every_prefix_shortest_first() {
        let mut builder = TrieBuilder::default();
        for (i, word) in ["a", "ab", "abc", "b", "abd", "\u{e9}", "\u{e9}t\u{e9}"]
            .iter()
            .enumerate()
        {
            builder.push(word.as_bytes(), i as u32);
        }
        builder.push(b"ab", 9); // a repeat replaces the value
        let trie = builder.build();
        let search = |s: &str| trie.common_prefix_search(s.as_bytes()).collect::<Vec<_>>();
        assert_eq!(search("abcd"), [(1, 0), (2, 9), (3, 2)]);
        assert_eq!(search("abd"), [(1, 0), (2, 9), (3, 4)]);
        assert_eq!(search("b"), [(1, 3)]);
        assert_eq!(search("c"), []);
        assert_eq!(search(""), []);
        assert_eq!(search("\u{e9}t\u{e9}!"), [(2, 5), (5, 6)]);
    }

    #[test]
    fn matches_a_brute_force_prefix_search() {
        use rand::{RngExt, SeedableRng};
        use std::collections::HashMap;
        let mut rng = rand::rngs::StdRng::seed_from_u64(3);
        let alphabet = b"abc\xc3\xa9";
        let word = |rng: &mut rand::rngs::StdRng, max: usize| -> Vec<u8> {
            let len = rng.random_range(0..=max);
            (0..len)
                .map(|_| alphabet[rng.random_range(0..alphabet.len())])
                .collect()
        };
        let mut builder = TrieBuilder::default();
        let mut entries = HashMap::new();
        for id in 0..300u32 {
            let w = word(&mut rng, 6);
            builder.push(&w, id);
            entries.insert(w, id);
        }
        let trie = builder.build();
        for _ in 0..3_000 {
            let q = word(&mut rng, 10);
            let expected: Vec<(usize, u32)> = (1..=q.len())
                .filter_map(|n| entries.get(&q[..n]).map(|&id| (n, id)))
                .collect();
            assert_eq!(
                trie.common_prefix_search(&q).collect::<Vec<_>>(),
                expected,
                "{q:?}"
            );
        }
    }

    #[test]
    fn wide_nodes_use_the_sorted_search() {
        // A second level with all 256 children, past the linear-scan threshold.
        let mut builder = TrieBuilder::default();
        for b in 0..=255u8 {
            builder.push(&[b'x', b], b as u32);
        }
        let trie = builder.build();
        for b in 0..=255u8 {
            let found: Vec<_> = trie.common_prefix_search(&[b'x', b, 0]).collect();
            assert_eq!(found, [(2, b as u32)]);
        }
    }
}
