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

/// Lexicographic comparison over mapped bytes (`trie_byte`), without
/// materialising the mapped copy the old owning builder stored per key.
fn cmp_mapped(left: &[u8], right: &[u8]) -> std::cmp::Ordering {
    left.iter()
        .map(|&b| trie_byte(b))
        .cmp(right.iter().map(|&b| trie_byte(b)))
}

/// Borrowed-key builder: entries reference the caller's key bytes (the
/// model being built outlives the build), so building the seed model's
/// million-piece trie allocates no per-key byte vec. The `trie_byte`
/// mapping is applied on the fly in comparisons and edge labels.
#[derive(Default)]
pub struct TrieBuilder<'a> {
    entries: Vec<(&'a [u8], u32)>,
}

impl<'a> TrieBuilder<'a> {
    pub fn push_with_value(&mut self, element: &'a [u8], value: u32) {
        if element.is_empty() {
            return;
        }
        self.entries.push((element, value));
    }

    pub fn build(mut self) -> Trie {
        // Stable sort: equal keys keep push order, so `dedup_by` below
        // deterministically retains the last-pushed value for a duplicate key
        // (`sort_unstable_by` would leave that choice arbitrary).
        self.entries
            .sort_by(|(left, _), (right, _)| cmp_mapped(left, right));
        let before_dedup = self.entries.len();
        self.entries.dedup_by(|right, left| {
            if cmp_mapped(left.0, right.0) == std::cmp::Ordering::Equal {
                left.1 = right.1;
                true
            } else {
                false
            }
        });

        let mut trie = Trie {
            had_duplicates: self.entries.len() < before_dedup,
            ..Trie::default()
        };
        if !self.entries.is_empty() {
            trie.build_root(&self.entries);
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
    /// Whether the keys this trie was built from contained a duplicate.
    /// `retain` keeps the flag (retained duplicates stay duplicates), so
    /// `retrain` can skip its duplicate-winner check when it is clear.
    had_duplicates: bool,
    /// Root children by first byte, so the widest node needs no search.
    root: [u32; 256],
    /// Reused traversal buffers for `retain`, kept between calls because a
    /// training loop retains the same trie dozens of times. The spare
    /// node/edge buffers hold the previous call's taken allocations, so a
    /// retain swaps buffers instead of allocating fresh arrays each time.
    scratch_order: Vec<u32>,
    scratch_new_id: Vec<u32>,
    scratch_survives: Vec<bool>,
    scratch_stack: Vec<u32>,
    scratch_nodes: Vec<TrieNode>,
    scratch_edges: Vec<Edge>,
}

impl Default for Trie {
    fn default() -> Self {
        Self {
            nodes: Vec::new(),
            edges: Vec::new(),
            had_duplicates: false,
            root: [u32::MAX; 256],
            scratch_order: Vec::new(),
            scratch_new_id: Vec::new(),
            scratch_survives: Vec::new(),
            scratch_stack: Vec::new(),
            scratch_nodes: Vec::new(),
            scratch_edges: Vec::new(),
        }
    }
}

/// One in-progress node while building: the group cursor walks the node's
/// entries left to right, spawning a frame per child group.
struct BuildFrame {
    node_id: u32,
    end: usize,
    depth: usize,
    cursor: usize,
    group_index: u32,
    first_edge: u32,
    branching: bool,
}

impl Trie {
    /// Create the node for `entries[begin..end]`, all sharing `depth` bytes:
    /// mark its terminal (the entry of exactly `depth` bytes, which sorts
    /// first in the range), reserve its edge range when it branches, and
    /// return the frame that walks its child groups.
    fn enter_node(
        &mut self,
        entries: &[(&[u8], u32)],
        begin: usize,
        end: usize,
        depth: usize,
    ) -> BuildFrame {
        let node_id = self.nodes.len() as u32;
        self.nodes.push(TrieNode::default());

        let mut cursor = begin;
        if cursor < end && entries[cursor].0.len() == depth {
            let node = &mut self.nodes[node_id as usize];
            node.value = entries[cursor].1;
            node.flags |= TERMINAL;
            cursor += 1;
        }

        let mut child_count = 0;
        let mut index = cursor;
        while index < end {
            index = group_end(entries, index, end, depth);
            child_count += 1;
        }

        let mut first_edge = 0;
        let branching = child_count > 1;
        if branching {
            // Reserve before descending so the children stay contiguous; the
            // descendant edges are appended after this range.
            first_edge = self.edges.len() as u32;
            self.edges
                .resize(first_edge as usize + child_count, Edge::default());
            let node = &mut self.nodes[node_id as usize];
            node.flags |= BRANCHING;
            node.child = first_edge;
            node.num_children = child_count as u32;
        }

        BuildFrame {
            node_id,
            end,
            depth,
            cursor,
            group_index: 0,
            first_edge,
            branching,
        }
    }

    /// Build the whole trie iteratively. Depth is the longest key, which is
    /// unbounded, so the work stack lives on the heap instead of the call
    /// stack.
    fn build_root(&mut self, entries: &[(&[u8], u32)]) {
        let mut stack = vec![self.enter_node(entries, 0, entries.len(), 0)];
        while let Some(frame) = stack.last() {
            if frame.cursor >= frame.end {
                stack.pop();
                continue;
            }
            let begin = frame.cursor;
            let (end, depth, node_id, first_edge, branching, group_index) = (
                frame.end,
                frame.depth,
                frame.node_id,
                frame.first_edge,
                frame.branching,
                frame.group_index,
            );
            let label = trie_byte(entries[begin].0[depth]);
            let group_end = group_end(entries, begin, end, depth);
            let top = stack.last_mut().unwrap();
            top.cursor = group_end;
            top.group_index += 1;

            let child = self.enter_node(entries, begin, group_end, depth + 1);
            let child_id = child.node_id;
            if branching {
                self.edges[(first_edge + group_index) as usize] = Edge {
                    label,
                    child: child_id,
                };
            } else {
                let node = &mut self.nodes[node_id as usize];
                node.label = label;
                node.child = child_id;
            }
            stack.push(child);
        }
    }

    /// Keep only terminals whose value maps to a real id in `remap`
    /// (`u32::MAX` drops it), remapping the rest, and drop branches that lead
    /// to no kept terminal. A Unigram trainer's piece set only shrinks, so this
    /// is how its trie is rebuilt: no re-sort and no key copies.
    pub fn retain(&mut self, remap: &[u32]) {
        if self.nodes.is_empty() {
            return;
        }
        let mut survives = std::mem::take(&mut self.scratch_survives);
        survives.clear();
        survives.resize(self.nodes.len(), false);
        let mut order = std::mem::take(&mut self.scratch_order);
        let mut stack = std::mem::take(&mut self.scratch_stack);
        self.mark_surviving(remap, &mut survives, &mut order, &mut stack);
        self.root = [u32::MAX; 256];
        if !survives[0] {
            // Nothing survived: the trie is empty and the root table stays clear.
            self.nodes.clear();
            self.edges.clear();
            self.scratch_order = order;
            self.scratch_survives = survives;
            self.scratch_stack = stack;
            return;
        }

        // Assign new ids in pre-order without recursing (depth is the longest
        // key, which is unbounded), then lay out the surviving nodes.
        let mut new_id = std::mem::take(&mut self.scratch_new_id);
        new_id.clear();
        new_id.resize(self.nodes.len(), u32::MAX);
        order.clear();
        stack.clear();
        stack.push(0);
        while let Some(old_id) = stack.pop() {
            if new_id[old_id as usize] != u32::MAX {
                continue;
            }
            new_id[old_id as usize] = order.len() as u32;
            order.push(old_id);
            let node = self.nodes[old_id as usize];
            if node.flags & BRANCHING == 0 {
                if node.child != 0 && survives[node.child as usize] {
                    stack.push(node.child);
                }
            } else {
                let start = node.child as usize;
                for edge in self.edges[start..start + node.num_children as usize]
                    .iter()
                    .rev()
                {
                    if survives[edge.child as usize] {
                        stack.push(edge.child);
                    }
                }
            }
        }

        // Build into the spare buffers taken from the previous retain (or
        // empty on the first call) while reading the current arrays: the
        // old allocations become next call's spares instead of being freed
        // and reallocated. Peak memory is the same two arrays the fresh
        // allocation built alongside the old ones before.
        let old_nodes = std::mem::take(&mut self.nodes);
        let mut nodes = std::mem::take(&mut self.scratch_nodes);
        nodes.clear();
        nodes.reserve(order.len());
        let old_edges = std::mem::take(&mut self.edges);
        let mut edges = std::mem::take(&mut self.scratch_edges);
        edges.clear();
        edges.reserve(old_edges.len());
        for &old_id in &order {
            let old = old_nodes[old_id as usize];
            let terminal = old.flags & TERMINAL != 0 && remap[old.value as usize] != u32::MAX;
            let mut node = TrieNode {
                value: if terminal {
                    remap[old.value as usize]
                } else {
                    0
                },
                flags: if terminal { TERMINAL } else { 0 },
                ..TrieNode::default()
            };
            if old.flags & BRANCHING == 0 {
                if old.child != 0 && survives[old.child as usize] {
                    node.label = old.label;
                    node.child = new_id[old.child as usize];
                }
            } else {
                let start = old.child as usize;
                let end = start + old.num_children as usize;
                let kept = old_edges[start..end]
                    .iter()
                    .filter(|edge| survives[edge.child as usize])
                    .count();
                if kept == 1 {
                    // Canonical single-child form, as a fresh build would produce.
                    let edge = old_edges[start..end]
                        .iter()
                        .find(|edge| survives[edge.child as usize])
                        .unwrap();
                    node.label = edge.label;
                    node.child = new_id[edge.child as usize];
                } else if kept > 1 {
                    let first_edge = edges.len() as u32;
                    edges.resize(first_edge as usize + kept, Edge::default());
                    let mut slot = first_edge as usize;
                    for edge in &old_edges[start..end] {
                        if !survives[edge.child as usize] {
                            continue;
                        }
                        edges[slot] = Edge {
                            label: edge.label,
                            child: new_id[edge.child as usize],
                        };
                        slot += 1;
                    }
                    node.flags |= BRANCHING;
                    node.child = first_edge;
                    node.num_children = kept as u32;
                }
            }
            nodes.push(node);
        }
        self.nodes = nodes;
        self.edges = edges;
        let mut old_nodes = old_nodes;
        old_nodes.clear();
        self.scratch_nodes = old_nodes;
        let mut old_edges = old_edges;
        old_edges.clear();
        self.scratch_edges = old_edges;
        self.scratch_order = order;
        self.scratch_new_id = new_id;
        self.scratch_survives = survives;
        self.scratch_stack = stack;
        // shortcut: spare buffers sized for the pre-shrink trie are kept
        // for reuse only while within 4x the live trie, else dropped (the
        // next retain reallocates at the new size).
        fn release_if_oversized<T>(buf: &mut Vec<T>, live: usize) {
            if buf.capacity() > live.saturating_mul(4).max(4096) {
                *buf = Vec::new();
            }
        }
        release_if_oversized(&mut self.scratch_nodes, self.nodes.len());
        release_if_oversized(&mut self.scratch_edges, self.edges.len());
        release_if_oversized(&mut self.scratch_order, self.nodes.len());
        release_if_oversized(&mut self.scratch_new_id, self.nodes.len());
        release_if_oversized(&mut self.scratch_survives, self.nodes.len());

        let root = self.nodes[0];
        if root.flags & BRANCHING == 0 {
            if root.child != 0 {
                self.root[root.label as usize] = root.child;
            }
        } else {
            for edge in &self.edges[root.child as usize..(root.child + root.num_children) as usize]
            {
                self.root[edge.label as usize] = edge.child;
            }
        }
    }

    /// Mark every node that leads to a kept terminal, deepest first, without
    /// recursing along the longest key.
    fn mark_surviving(
        &self,
        remap: &[u32],
        survives: &mut [bool],
        order: &mut Vec<u32>,
        stack: &mut Vec<u32>,
    ) {
        order.clear();
        stack.clear();
        stack.push(0);
        while let Some(id) = stack.pop() {
            order.push(id);
            let node = self.nodes[id as usize];
            if node.flags & BRANCHING == 0 {
                if node.child != 0 {
                    stack.push(node.child);
                }
            } else {
                let start = node.child as usize;
                for edge in &self.edges[start..start + node.num_children as usize] {
                    stack.push(edge.child);
                }
            }
        }
        for &id in order.iter().rev() {
            let node = self.nodes[id as usize];
            let mut keep = node.flags & TERMINAL != 0 && remap[node.value as usize] != u32::MAX;
            if !keep {
                keep = if node.flags & BRANCHING == 0 {
                    node.child != 0 && survives[node.child as usize]
                } else {
                    let start = node.child as usize;
                    self.edges[start..start + node.num_children as usize]
                        .iter()
                        .any(|edge| survives[edge.child as usize])
                };
            }
            survives[id as usize] = keep;
        }
    }

    /// Whether the keys this trie was built from contained a duplicate.
    pub(crate) fn had_duplicates(&self) -> bool {
        self.had_duplicates
    }

    /// The value stored for exactly `key`, if it is a key of this trie.
    pub(crate) fn exact_value(&self, key: &[u8]) -> Option<u32> {
        let mut found = None;
        self.for_each_common_prefix_value(key, |length, value| {
            if length == key.len() {
                found = Some(value);
            }
        });
        found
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
fn group_end(entries: &[(&[u8], u32)], begin: usize, end: usize, depth: usize) -> usize {
    let label = trie_byte(entries[begin].0[depth]);
    let mut index = begin + 1;
    while index < end
        && entries[index].0.len() > depth
        && trie_byte(entries[index].0[depth]) == label
    {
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
    fn retain_matches_a_fresh_build() {
        let words = ["a", "ab", "abc", "b", "ba", "bad", "c"];
        let mut builder = TrieBuilder::default();
        for (id, word) in words.iter().enumerate() {
            builder.push_with_value(word.as_bytes(), id as u32);
        }
        let mut trie = builder.build();

        // Keep "a"(0), "abc"(2), "ba"(4), "c"(6), remapped to 0..=3.
        let remap = [0, u32::MAX, 1, u32::MAX, 2, u32::MAX, 3];
        trie.retain(&remap);

        let kept = ["a", "abc", "ba", "c"];
        let mut builder = TrieBuilder::default();
        for (id, word) in kept.iter().enumerate() {
            builder.push_with_value(word.as_bytes(), id as u32);
        }
        let fresh = builder.build();

        for query in ["a", "abc", "abcd", "b", "ba", "bad", "c", "d"] {
            assert_eq!(
                values(&trie, query.as_bytes()),
                values(&fresh, query.as_bytes())
            );
        }
    }

    #[test]
    fn retain_to_empty_keeps_an_empty_trie() {
        let mut builder = TrieBuilder::default();
        builder.push_with_value(b"a", 0);
        let mut trie = builder.build();

        trie.retain(&[u32::MAX]);
        assert_eq!(values(&trie, b"a"), []);
    }

    #[test]
    fn very_long_keys_build_and_retain_without_recursion() {
        // 100k single-child steps, then a branch at the far end: depth must
        // not come from the call stack in build or retain.
        let long_a = vec![b'a'; 100_000];
        let mut branched = long_a.clone();
        branched.push(b'b');
        let mut builder = TrieBuilder::default();
        builder.push_with_value(&long_a, 7);
        builder.push_with_value(&branched, 8);
        let mut trie = builder.build();

        assert_eq!(values(&trie, &long_a), [(100_000, 7)]);
        let mut query = branched.clone();
        query.push(b'c');
        assert_eq!(values(&trie, &query), [(100_000, 7), (100_001, 8)]);

        trie.retain(&[
            u32::MAX,
            u32::MAX,
            u32::MAX,
            u32::MAX,
            u32::MAX,
            u32::MAX,
            u32::MAX,
            0,
            1,
        ]);
        assert_eq!(values(&trie, &long_a), [(100_000, 0)]);
        assert_eq!(values(&trie, &query), [(100_000, 0), (100_001, 1)]);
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
        let key = [0, b'a'];
        builder.push_with_value(&key, 3);
        let trie = builder.build();

        assert_eq!(values(&trie, &[0, b'a', b'b']), [(2, 3)]);
    }
}
