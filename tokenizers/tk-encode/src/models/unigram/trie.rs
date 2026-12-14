//! A byte trie for the Unigram model's prefix search.
//!
//! Built as a map-of-maps (which makes insertion simple), then flattened into one arena so the
//! search -- run at every character of every word the cache misses -- touches flat arrays instead
//! of chasing a hash map per byte. The root, which every search starts from and which has the most
//! children, is a direct 256-entry table; every other node's children are a sorted block of edges.
//! An edge carries what a step needs from the node it leads to (the id of the entry ending there,
//! where that node's children are), so a step reads one block and nothing else.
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
            root: Box::new([Edge::EMPTY; 256]),
            edges: Vec::new(),
        };
        // Breadth-first, so that a node's children are laid out together, in one block. Each
        // queued node remembers the edge that leads to it, which learns where the node's own
        // block starts once that block is allocated.
        let mut queue: std::collections::VecDeque<(Parent, BuildNode)> = Default::default();
        for (label, child) in sorted(self.root.children) {
            trie.root[label as usize] = Edge::to(&child, label);
            queue.push_back((Parent::Root(label), child));
        }
        while let Some((parent, node)) = queue.pop_front() {
            let start = trie.edges.len() as u32;
            match parent {
                Parent::Root(label) => trie.root[label as usize].children = start,
                Parent::Edge(index) => trie.edges[index as usize].children = start,
            }
            for (label, child) in sorted(node.children) {
                trie.edges.push(Edge::to(&child, label));
                queue.push_back((Parent::Edge(trie.edges.len() as u32 - 1), child));
            }
        }
        trie
    }
}

/// A node's children, by label.
fn sorted(children: AHashMap<u8, BuildNode>) -> Vec<(u8, BuildNode)> {
    let mut children: Vec<_> = children.into_iter().collect();
    children.sort_unstable_by_key(|&(label, _)| label);
    children
}

/// Where the edge leading to a queued node lives.
enum Parent {
    Root(u8),
    Edge(u32),
}

/// The edge to a node, carrying everything a search step needs from that node: the id of the
/// entry that ends there and where its own children are. A step therefore reads only the block of
/// edges it scans, not the node it lands on.
#[repr(C)]
#[derive(Clone, Copy)]
struct Edge {
    /// The node's children are `edges[children..children + count]`, sorted by label.
    children: u32,
    /// The id of the entry that ends at the node, [`NONE`] if none does.
    value: u32,
    count: u16,
    label: u8,
}

const _: () = assert!(size_of::<Edge>() == 12);

impl Edge {
    /// No node: no entry ends there and nothing continues from it, so a search stops.
    const EMPTY: Edge = Edge {
        children: 0,
        value: NONE,
        count: 0,
        label: 0,
    };

    /// The edge to `node` under `label`, its children's block still to be placed.
    fn to(node: &BuildNode, label: u8) -> Edge {
        Edge {
            children: 0,
            value: node.value.unwrap_or(NONE),
            // At most one child per byte value.
            count: node.children.len() as u16,
            label,
        }
    }
}

#[derive(Clone)]
pub struct Trie {
    /// The edge each first byte takes, [`Edge::EMPTY`] if no entry starts with it.
    root: Box<[Edge; 256]>,
    /// Every other edge, each node's children in one block.
    edges: Vec<Edge>,
}

impl Trie {
    /// The edge labelled `label` among `edges[start..start + count]`.
    #[inline]
    fn child(&self, start: u32, count: u16, label: u8) -> Option<Edge> {
        let block = &self.edges[start as usize..start as usize + count as usize];
        // Most nodes have a handful of children: a scan beats a binary search there.
        if block.len() <= 16 {
            block.iter().find(|edge| edge.label == label).copied()
        } else {
            let k = block.binary_search_by_key(&label, |edge| edge.label).ok()?;
            Some(block[k])
        }
    }

    /// Every entry that is a prefix of `labels`, shortest first, as `(length, value)`.
    ///
    /// Yields lengths rather than the matched bytes, so a search allocates nothing: the caller
    /// already holds the input and can slice it.
    pub fn common_prefix_search<'a>(&'a self, labels: &'a [u8]) -> TrieIterator<'a> {
        TrieIterator {
            trie: self,
            children: 0,
            count: 0,
            labels,
            depth: 0,
        }
    }
}

pub struct TrieIterator<'a> {
    trie: &'a Trie,
    /// The block of edges the next byte is looked up in; the root table before the first byte.
    children: u32,
    count: u16,
    labels: &'a [u8],
    depth: usize,
}

impl Iterator for TrieIterator<'_> {
    type Item = (usize, u32);
    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        loop {
            let label = *self.labels.get(self.depth)?;
            let edge = if self.depth == 0 {
                self.trie.root[label as usize]
            } else {
                self.trie.child(self.children, self.count, label)?
            };
            self.depth += 1;
            self.children = edge.children;
            self.count = edge.count;
            if edge.value != NONE {
                return Some((self.depth, edge.value));
            }
            if edge.count == 0 {
                return None;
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
