//! Byte trie used for Unigram prefix enumeration.
//!
//! This is a deliberate replacement of the `yada` double-array that used to
//! back [`Trie`]. A Unigram training loop rebuilds the model -- and with it the
//! trie -- dozens of times, and `yada`'s offset search made that rebuild the
//! single largest cost of training (about 10s of 17s on the Japanese tokbench
//! corpus). WordPiece still uses `yada` directly; only the Unigram trie moved.
//!
//! The trie is stored as a flat node array. A node with one child keeps that
//! child inline (label and id), which is the common case in a vocabulary trie;
//! only branching nodes point into a separate, sorted edge array. This is the
//! shape a lookup wants: one cache line touched per byte walked, like the
//! double-array it replaced, while construction stays a single depth-first
//! pass over the sorted keys.

/// NUL is a valid byte in a `&str` but not a useful edge label, so the trie
/// holds it as 0xFF. 0xFF is not valid UTF-8, and every key/query here comes
/// from a `&str`, so the mapping cannot collide with real input.
const NUL_IN_TRIE: u8 = 0xFF;

#[inline]
fn trie_byte(byte: u8) -> u8 {
    if byte == 0 { NUL_IN_TRIE } else { byte }
}

const TERMINAL: u8 = 1;
const BRANCHING: u8 = 2;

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

        let mut trie = Trie::default();
        if !self.entries.is_empty() {
            trie.build_node(&self.entries, 0, self.entries.len(), 0);
            let root = trie.nodes[0];
            if root.flags & BRANCHING == 0 {
                trie.root[root.label as usize] = root.child;
            } else {
                for edge in
                    &trie.edges[root.child as usize..(root.child + root.num_children) as usize]
                {
                    trie.root[edge.label as usize] = edge.child;
                }
            }
        }
        trie
    }
}

#[derive(Clone, Copy, Default)]
struct TrieNode {
    /// Terminal value, valid when `flags & TERMINAL`.
    value: u32,
    /// The only child's node id when not branching, else the first edge index.
    child: u32,
    /// The only child's label when not branching.
    label: u8,
    flags: u8,
    /// Child count, valid when branching.
    num_children: u32,
}

#[derive(Clone, Copy, Default)]
struct Edge {
    label: u8,
    child: u32,
}

#[derive(Clone)]
pub struct Trie {
    nodes: Vec<TrieNode>,
    edges: Vec<Edge>,
    /// Root children by first byte, so the widest node needs no search.
    root: [u32; 256],
}

impl Default for Trie {
    fn default() -> Self {
        Self {
            nodes: Vec::new(),
            edges: Vec::new(),
            root: [u32::MAX; 256],
        }
    }
}

impl Trie {
    /// Build the subtree for `entries[begin..end]`, all sharing `depth` bytes,
    /// and return its node id.
    fn build_node(
        &mut self,
        entries: &[(Vec<u8>, u32)],
        begin: usize,
        end: usize,
        depth: usize,
    ) -> u32 {
        let node_id = self.nodes.len() as u32;
        self.nodes.push(TrieNode::default());

        let mut child_count = 0;
        let mut index = begin;
        while index < end {
            if entries[index].0.len() == depth {
                let node = &mut self.nodes[node_id as usize];
                node.value = entries[index].1;
                node.flags |= TERMINAL;
                index += 1;
                continue;
            }
            index = group_end(entries, index, end, depth);
            child_count += 1;
        }

        match child_count {
            0 => {}
            1 => {
                let mut index = begin;
                while entries[index].0.len() == depth {
                    index += 1;
                }
                let label = entries[index].0[depth];
                let end_of_group = group_end(entries, index, end, depth);
                let child = self.build_node(entries, index, end_of_group, depth + 1);
                let node = &mut self.nodes[node_id as usize];
                node.label = label;
                node.child = child;
            }
            _ => {
                // Reserve the edge range before recursing so the children stay
                // contiguous; the recursion appends its own edges after it.
                let first_edge = self.edges.len() as u32;
                self.edges
                    .resize(first_edge as usize + child_count, Edge::default());
                {
                    let node = &mut self.nodes[node_id as usize];
                    node.flags |= BRANCHING;
                    node.child = first_edge;
                    node.num_children = child_count as u32;
                }

                let mut slot = first_edge as usize;
                let mut index = begin;
                while index < end {
                    if entries[index].0.len() == depth {
                        index += 1;
                        continue;
                    }
                    let end_of_group = group_end(entries, index, end, depth);
                    let label = entries[index].0[depth];
                    let child = self.build_node(entries, index, end_of_group, depth + 1);
                    self.edges[slot] = Edge { label, child };
                    slot += 1;
                    index = end_of_group;
                }
            }
        }
        node_id
    }

    #[inline]
    pub fn for_each_common_prefix_value(&self, labels: &[u8], mut visit: impl FnMut(usize, u32)) {
        let Some(&first) = labels.first() else {
            return;
        };
        // SAFETY: the root table is always 256 entries and `trie_byte` is a byte.
        let mut node = unsafe { *self.root.get_unchecked(trie_byte(first) as usize) };
        if node == u32::MAX {
            return;
        }
        let mut index = 0;
        loop {
            // SAFETY: every child id stored in the trie is a valid node index.
            let current = unsafe { *self.nodes.get_unchecked(node as usize) };
            if current.flags & TERMINAL != 0 {
                visit(index + 1, current.value);
            }
            index += 1;
            let Some(&byte) = labels.get(index) else {
                return;
            };
            let label = trie_byte(byte);
            node = if current.flags & BRANCHING == 0 {
                if current.label == label {
                    current.child
                } else {
                    return;
                }
            } else {
                let start = current.child as usize;
                let count = current.num_children as usize;
                // SAFETY: a branching node's children are a contiguous, valid edge range.
                let children = unsafe { self.edges.get_unchecked(start..start + count) };
                match children.binary_search_by_key(&label, |edge| edge.label) {
                    // SAFETY: `Ok(position)` is inside `children`.
                    Ok(position) => unsafe { children.get_unchecked(position).child },
                    Err(_) => return,
                }
            };
        }
    }
}

/// End of the run of `entries[begin..end]` that shares `entries[begin]`'s
/// `depth`-th byte. Sorted keys make each run contiguous.
#[inline]
fn group_end(entries: &[(Vec<u8>, u32)], begin: usize, end: usize, depth: usize) -> usize {
    let label = entries[begin].0[depth];
    let mut index = begin + 1;
    while index < end && entries[index].0.len() > depth && entries[index].0[depth] == label {
        index += 1;
    }
    index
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
