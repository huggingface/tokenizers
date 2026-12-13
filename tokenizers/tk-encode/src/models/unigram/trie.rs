use ahash::AHashMap;
use std::hash::Hash;

#[derive(Default)]
pub struct TrieBuilder<Label> {
    trie: Trie<Label>,
}

impl<Label: Eq + Hash + Copy> TrieBuilder<Label> {
    /// Insert `element`, ending at a leaf that carries `value` (the token's vocab id), so a
    /// prefix search answers with the id directly instead of the caller re-hashing the match.
    pub fn push(&mut self, element: &[Label], value: u32) {
        self.trie.push(element, value);
    }

    pub fn build(self) -> Trie<Label> {
        self.trie
    }
}

#[derive(Clone)]
pub struct Trie<Label> {
    root: Node<Label>,
}

impl<Label: Eq + Hash + Copy> Trie<Label> {
    pub fn push(&mut self, element: &[Label], value: u32) {
        let mut node = &mut self.root;
        for label in element.iter() {
            node = node.children.entry(*label).or_default();
        }
        node.value = Some(value);
    }

    /// Every entry that is a prefix of `labels`, shortest first, as `(length, value)`.
    ///
    /// Yields lengths rather than the matched labels, so a search allocates nothing: the caller
    /// already holds the input and can slice it.
    pub fn common_prefix_search<'a>(&'a self, labels: &'a [Label]) -> TrieIterator<'a, Label> {
        TrieIterator {
            node: &self.root,
            labels,
            depth: 0,
        }
    }
}

pub struct TrieIterator<'a, Label> {
    node: &'a Node<Label>,
    labels: &'a [Label],
    depth: usize,
}

impl<Label> Iterator for TrieIterator<'_, Label>
where
    Label: Eq + Hash + Copy,
{
    type Item = (usize, u32);
    fn next(&mut self) -> Option<Self::Item> {
        loop {
            let label = self.labels.get(self.depth)?;
            self.node = self.node.children.get(label)?;
            self.depth += 1;
            if let Some(value) = self.node.value {
                return Some((self.depth, value));
            }
        }
    }
}

impl<Label> Default for Trie<Label> {
    fn default() -> Self {
        Self {
            root: Node::default(),
        }
    }
}

#[derive(Clone)]
pub struct Node<Label> {
    /// Set on a node that ends an entry.
    value: Option<u32>,
    children: AHashMap<Label, Node<Label>>,
}

impl<Label> Default for Node<Label> {
    fn default() -> Self {
        Self {
            value: None,
            children: AHashMap::new(),
        }
    }
}
