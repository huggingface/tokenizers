//! The step that rewrites each piece of text between added tokens.
//!
//! [`Tokenizer::encode`] cuts the added tokens out of the text twice, once before the normalizers run and once after.
//! A piece is the text left between two added tokens.
//! The piece normalizer rewrites each piece on its own, so a prefix it writes never lands in front of an added token.
//!
//! [`Tokenizer::encode`]: super::Tokenizer::encode

use std::ops::Range;

use crate::piece_normalizers::{Metaspace, PrefixSpace};
use crate::pipeline::{PreTokenizerScratch, Span};

/// Rewrites each piece of text between added tokens, after they are cut.
#[derive(Debug)]
#[non_exhaustive]
pub enum PieceNormalizer {
    Metaspace(Metaspace),
    PrefixSpace(PrefixSpace),
}

impl PieceNormalizer {
    /// Appends the rewritten `piece` to `out`. `opens_sequence` says whether `piece` starts its
    /// sequence. `scratch` and `words` are working buffers, whatever they hold is overwritten.
    pub(crate) fn normalize_into(
        &self,
        piece: &str,
        opens_sequence: bool,
        scratch: &mut PreTokenizerScratch,
        words: &mut Vec<Span>,
        out: &mut String,
    ) {
        match self {
            Self::Metaspace(metaspace) => {
                metaspace.normalize_into(piece, opens_sequence, scratch, words, out)
            }
            Self::PrefixSpace(prefix_space) => prefix_space.normalize_into(piece, out),
        }
    }

    /// Visit copied ranges and emitted characters, with each character anchored at its range start.
    pub(super) fn rewrite(
        &self,
        piece: &str,
        opens_sequence: bool,
        scratch: &mut PreTokenizerScratch,
        words: &mut Vec<Span>,
        emit: impl FnMut(Range<usize>, Option<char>),
    ) {
        match self {
            Self::Metaspace(metaspace) => {
                metaspace.rewrite(piece, opens_sequence, scratch, words, emit)
            }
            Self::PrefixSpace(prefix_space) => prefix_space.rewrite(piece, emit),
        }
    }
}
