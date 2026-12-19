//! [Unigram](https://arxiv.org/abs/1804.10959) model.
pub(crate) mod lattice;
pub(crate) mod model;
mod trie;

#[cfg(test)]
mod tests;

pub use lattice::*;
pub use model::*;
