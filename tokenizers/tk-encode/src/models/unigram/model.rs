use super::{
    lattice::Lattice,
    trie::{Trie, TrieBuilder},
};
use crate::utils::cache::DEFAULT_CACHE_CAPACITY;
use crate::utils::word_cache::{Lookup, WordCache};
use crate::vocab::bucket_vocab_store::{BucketVocabStore, key_and_hash, key_and_hash_readable};
use crate::{
    pipeline::{self, Token},
    tokenizer::Result,
};

pub(crate) type Vocab = Vec<(String, f64)>;

/// A `Unigram` model to encode sentences.
#[derive(Clone)]
pub struct Unigram {
    token_to_ids: BucketVocabStore,
    pub(crate) vocab: Vocab,
    // Compact, cache-friendly copy of `vocab`'s scores, indexed by vocabulary id.
    // `vocab` stores `(String, f64)` pairs, so reading a score through it strides
    // 16+ bytes and chases a heap allocation; this array is 8 bytes per entry.
    scores: Vec<f64>,
    trie: Trie,
    min_score: f64,
    pub(super) unk_id: Option<u32>,
    bos_id: usize,
    eos_id: usize,

    fuse_unk: bool,
    is_optimized: bool,
    byte_fallback: bool,

    pub(crate) alpha: Option<f64>,
    pub(crate) nbest_size: Option<usize>,
}
impl PartialEq for Unigram {
    fn eq(&self, other: &Self) -> bool {
        self.unk_id == other.unk_id
            && self.vocab == other.vocab
            && self.alpha == other.alpha
            && self.nbest_size == other.nbest_size
    }
}

impl std::fmt::Debug for Unigram {
    fn fmt(&self, fmt: &mut std::fmt::Formatter) -> std::fmt::Result {
        fmt.debug_struct("Unigram")
            .field("vocab", &self.vocab.len())
            .field("unk_id", &self.unk_id)
            .field("byte_fallback", &self.byte_fallback)
            .finish()
    }
}

static K_UNK_PENALTY: f64 = 10.0;

/// One row of the optimized Viterbi table.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BestPathNode {
    /// The vocab id. (maybe UNK)
    id: u32,
    /// The starting position (in utf-8) of this node, or u32::MAX for none.
    starts_at: u32,
    /// The total score of the best path ending at this node.
    best_path_score: f64,
}

impl Default for BestPathNode {
    fn default() -> Self {
        Self {
            id: 0,
            starts_at: u32::MAX,
            best_path_score: 0.0,
        }
    }
}

/// One piece of the best path, and the id the path gave it.
///
/// A piece is always a span of the input, so neither consumer has to build or own it.
enum Piece<'s> {
    /// A node the vocabulary has an entry for, with that entry's id.
    Token { text: &'s str, id: u32 },
    /// A span with no id of its own: one unknown character, or a run of them fused.
    Unknown(&'s str),
}

impl<'s> Piece<'s> {
    fn text(&self) -> &'s str {
        match self {
            Piece::Token { text, .. } | Piece::Unknown(text) => text,
        }
    }
}

#[inline]
fn utf8_char_width(lead: u8) -> usize {
    if lead < 0x80 {
        1
    } else if lead < 0xE0 {
        2
    } else if lead < 0xF0 {
        3
    } else {
        4
    }
}

#[derive(thiserror::Error, Debug)]
pub(crate) enum UnigramError {
    #[error("The vocabulary is empty but at least <unk> is needed")]
    EmptyVocabulary,
    #[error("The `unk_id` is larger than vocabulary size")]
    UnkIdNotInVocabulary,
    #[error("Encountered an unknown token but `unk_id` is missing")]
    MissingUnkId,
}

impl Default for Unigram {
    fn default() -> Self {
        let vocab = vec![("<unk>".to_string(), 0.0)];
        Self::from(vocab, Some(0), false).unwrap()
    }
}

impl Unigram {
    /// Create a `Unigram` model from a given vocabulary.
    /// Vocabulary are the various tokens and their associated score which is a sort of a logprob of
    /// their frequency, which will enable tokenization and sampling.
    /// unk_id, is the index within the vocabulary.
    /// For now `Unigram` *requires* at least `unk` because we might find a never seen char.
    /// Further versions might allow that part to be hidden.
    pub fn from(
        vocab: Vec<(String, f64)>,
        unk_id: Option<u32>,
        byte_fallback: bool,
    ) -> Result<Self> {
        let n = vocab.len();
        let mut pairs: Vec<(Vec<u8>, u32)> = Vec::with_capacity(n);
        let mut builder = TrieBuilder::default();

        if let Some(unk_id) = unk_id {
            if vocab.is_empty() {
                return Err(Box::new(UnigramError::EmptyVocabulary));
            }
            if unk_id as usize >= vocab.len() {
                return Err(Box::new(UnigramError::UnkIdNotInVocabulary));
            }
        }
        let bos_id = n + 1;
        let eos_id = n + 2;

        let mut min_score = f64::INFINITY;
        for (id, (token, score)) in vocab.iter().enumerate() {
            pairs.push((token.as_bytes().to_vec(), id as u32));
            builder.push_with_value(token.as_bytes(), id as u32);
            if score < &min_score {
                min_score = *score;
            }
        }
        let token_to_ids = BucketVocabStore::build(pairs)?;
        let trie = builder.build();
        let scores: Vec<f64> = vocab.iter().map(|(_, score)| *score).collect();
        let fuse_unk = true;
        let is_optimized = true;

        Ok(Self {
            vocab,
            scores,
            token_to_ids,
            trie,
            min_score,
            bos_id,
            eos_id,
            unk_id,
            fuse_unk,
            is_optimized,
            byte_fallback,
            alpha: None,
            nbest_size: None,
        })
    }

    /// Build a model for training loops. Skips the token-to-id store, which is
    /// not needed for populate_nodes/E-step/M-step, saving a significant part of
    /// rebuild cost.
    pub fn from_for_training(vocab: Vec<(String, f64)>, unk_id: Option<usize>) -> Result<Self> {
        let n = vocab.len();
        let mut builder = TrieBuilder::default();

        if let Some(unk_id) = unk_id {
            if vocab.is_empty() {
                return Err(Box::new(UnigramError::EmptyVocabulary));
            }
            if unk_id >= vocab.len() {
                return Err(Box::new(UnigramError::UnkIdNotInVocabulary));
            }
        }
        let bos_id = n + 1;
        let eos_id = n + 2;

        let mut min_score = f64::INFINITY;
        let mut scores = Vec::with_capacity(n);
        for (id, (token, score)) in vocab.iter().enumerate() {
            builder.push_with_value(token.as_bytes(), id as u32);
            scores.push(*score);
            if *score < min_score {
                min_score = *score;
            }
        }
        let trie = builder.build();

        Ok(Self {
            vocab,
            scores,
            token_to_ids: BucketVocabStore::new(),
            trie,
            min_score,
            bos_id,
            eos_id,
            unk_id: unk_id.map(|id| id as u32),
            fuse_unk: true,
            is_optimized: true,
            byte_fallback: false,
            alpha: None,
            nbest_size: None,
        })
    }

    /// Rebuild this model in place from a piece table that is a subset of the
    /// current one, where `old_ids[i]` is the previous id of new piece `i`.
    ///
    /// The trie is pruned and remapped instead of rebuilt: a Unigram training
    /// only ever drops pieces, so re-sorting the keys is wasted work. The
    /// unknown id is remapped too (dropped when its piece is), and a populated
    /// token-to-id store is rebuilt for the new table; a training model's
    /// empty store stays empty and costs nothing.
    ///
    /// Token ids change, so a `Tokenize` scratch created from this model
    /// before the call holds stale ids in its word cache and must be dropped,
    /// not reused.
    pub fn retrain(&mut self, vocab: Vec<(String, f64)>, old_ids: &[u32]) -> Result<()> {
        let mut remap = vec![u32::MAX; self.vocab.len()];
        for (new_id, &old_id) in old_ids.iter().enumerate() {
            remap[old_id as usize] = new_id as u32;
        }
        // The trie keeps only the last-pushed id for a duplicate token. If
        // retraining keeps a losing duplicate but drops the winner, pruning
        // would lose the token entirely, so rebuild the trie from the new
        // table for that case.
        let winner_changed = self.trie.had_duplicates()
            && old_ids.iter().any(|&old_id| {
                let token = &self.vocab[old_id as usize].0;
                self.trie.exact_value(token.as_bytes()) != Some(old_id)
            });
        if winner_changed {
            let mut builder = TrieBuilder::default();
            for (new_id, (token, _)) in vocab.iter().enumerate() {
                builder.push_with_value(token.as_bytes(), new_id as u32);
            }
            self.trie = builder.build();
        } else {
            self.trie.retain(&remap);
        }
        self.unk_id = self.unk_id.and_then(|old_id| {
            let new_id = remap[old_id as usize];
            (new_id != u32::MAX).then_some(new_id)
        });
        if !self.token_to_ids.is_empty() {
            let pairs: Vec<(Vec<u8>, u32)> = vocab
                .iter()
                .enumerate()
                .map(|(id, (token, _))| (token.as_bytes().to_vec(), id as u32))
                .collect();
            self.token_to_ids = BucketVocabStore::build(pairs)?;
        }

        let mut min_score = f64::INFINITY;
        self.scores.clear();
        self.scores.reserve(vocab.len());
        for (_, score) in &vocab {
            self.scores.push(*score);
            if *score < min_score {
                min_score = *score;
            }
        }
        self.min_score = min_score;
        self.vocab = vocab;
        self.bos_id = self.vocab.len() + 1;
        self.eos_id = self.vocab.len() + 2;
        Ok(())
    }

    /// [`Self::retrain`] for a caller that keeps a subset of the current
    /// pieces with new scores: the kept pieces' strings are *moved* out of
    /// the current vocabulary instead of being cloned by the caller and
    /// dropped here. `old_ids` must therefore be distinct (each old piece
    /// kept at most once), and `scores[i]` is the new score of piece
    /// `old_ids[i]`.
    pub fn retrain_scores(&mut self, old_ids: &[u32], scores: Vec<f64>) -> Result<()> {
        assert_eq!(
            old_ids.len(),
            scores.len(),
            "retrain_scores: one score per kept piece"
        );
        let mut remap = vec![u32::MAX; self.vocab.len()];
        // Validate bounds and distinctness while building the remap, before
        // the trie, vocab or unk id are touched: a duplicate or out-of-range
        // kept id panics here instead of corrupting the model mid-move.
        for (new_id, &old_id) in old_ids.iter().enumerate() {
            let slot = remap
                .get_mut(old_id as usize)
                .expect("retrain_scores: old id out of range");
            assert_eq!(*slot, u32::MAX, "retrain_scores: old id kept twice");
            *slot = new_id as u32;
        }
        // Same duplicate-winner check as `retrain`, against the current
        // table before any string moves.
        let winner_changed = self.trie.had_duplicates()
            && old_ids.iter().any(|&old_id| {
                let token = &self.vocab[old_id as usize].0;
                self.trie.exact_value(token.as_bytes()) != Some(old_id)
            });
        if winner_changed {
            let mut builder = TrieBuilder::default();
            for (new_id, &old_id) in old_ids.iter().enumerate() {
                let token = &self.vocab[old_id as usize].0;
                builder.push_with_value(token.as_bytes(), new_id as u32);
            }
            self.trie = builder.build();
        } else {
            self.trie.retain(&remap);
        }
        self.unk_id = self.unk_id.and_then(|old_id| {
            let new_id = remap[old_id as usize];
            (new_id != u32::MAX).then_some(new_id)
        });

        // Ascending kept ids (the M-step's shape) compact in place: each
        // source id is >= its destination index, sources are consumed in
        // increasing order, and a destination slot's displaced string is
        // never a future source, so swapping the kept string down and
        // truncating afterwards needs no auxiliary buffer. Other orders
        // (pruning appends candidates by loss) take the slots path.
        let ascending = old_ids.windows(2).all(|w| w[0] < w[1]);
        if ascending {
            for (new_id, (&old_id, &score)) in old_ids.iter().zip(&scores).enumerate() {
                let old_id = old_id as usize;
                if old_id != new_id {
                    self.vocab.swap(new_id, old_id);
                }
                self.vocab[new_id].1 = score;
            }
            self.vocab.truncate(old_ids.len());
        } else {
            let old_vocab = std::mem::take(&mut self.vocab);
            let mut slots: Vec<Option<String>> =
                old_vocab.into_iter().map(|(s, _)| Some(s)).collect();
            self.vocab = old_ids
                .iter()
                .zip(&scores)
                .map(|(&old_id, &score)| {
                    let s = slots[old_id as usize]
                        .take()
                        .expect("retrain_scores: old id kept twice");
                    (s, score)
                })
                .collect();
        }

        if !self.token_to_ids.is_empty() {
            let pairs: Vec<(Vec<u8>, u32)> = self
                .vocab
                .iter()
                .enumerate()
                .map(|(id, (token, _))| (token.as_bytes().to_vec(), id as u32))
                .collect();
            self.token_to_ids = BucketVocabStore::build(pairs)?;
        }

        let mut min_score = f64::INFINITY;
        for &score in &scores {
            if score < min_score {
                min_score = score;
            }
        }
        self.min_score = min_score;
        self.scores = scores;
        self.bos_id = self.vocab.len() + 1;
        self.eos_id = self.vocab.len() + 2;
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn set_fuse_unk(&mut self, fuse_unk: bool) {
        self.fuse_unk = fuse_unk;
    }

    #[cfg(test)]
    pub(super) fn set_optimized(&mut self, is_optimized: bool) {
        self.is_optimized = is_optimized;
    }
    pub fn byte_fallback(&self) -> bool {
        self.byte_fallback
    }
    pub fn len(&self) -> usize {
        self.vocab.len()
    }
    pub fn is_empty(&self) -> bool {
        self.vocab.is_empty()
    }

    // Public for tk-train, which fills its own lattices.
    #[doc(hidden)]
    pub fn populate_nodes(&self, lattice: &mut Lattice) {
        let _ = self.populate_nodes_inner(lattice, None);
    }

    /// Like [`Self::populate_nodes`], but the piece with id `exclude_id` gets
    /// no node, exactly as if that one trie entry were absent — including
    /// suppressing the unknown node at a position where the excluded piece
    /// is the single character, so no unknown path appears that the full
    /// lattice does not have. Returns whether the excluded piece matched
    /// anywhere (false for a duplicate token whose trie winner is another
    /// id, which callers must not mistake for the excluded piece gone).
    // Public for tk-train, which segments pieces with one piece removed.
    #[doc(hidden)]
    pub fn populate_nodes_excluding(&self, lattice: &mut Lattice, exclude_id: usize) -> bool {
        self.populate_nodes_inner(lattice, Some(exclude_id))
    }

    fn populate_nodes_inner(&self, lattice: &mut Lattice, exclude: Option<usize>) -> bool {
        let sentence_len = lattice.sentence.len();
        let unk_score = self.min_score - K_UNK_PENALTY;
        lattice.nodes.reserve(sentence_len * 2 + 4);
        lattice.begin_fill();
        let mut seen_excluded = false;
        let mut begin_pos = 0;
        while begin_pos < sentence_len {
            let mblen = utf8_char_width(lattice.sentence.as_bytes()[begin_pos]);
            let mut has_single_node = false;
            // Nodes go in position by position, so the begin index is just
            // these recorded offsets.
            lattice.note_begin_position(begin_pos);

            self.trie.for_each_common_prefix_value(
                &lattice.sentence.as_bytes()[begin_pos..],
                |n, id| {
                    if exclude == Some(id as usize) {
                        seen_excluded = true;
                        if !has_single_node && n == mblen {
                            has_single_node = true;
                        }
                        return;
                    }
                    let score: f64 = self.scores[id as usize];
                    lattice.insert_for_fill(begin_pos, n, score, id as usize);
                    if !has_single_node && n == mblen {
                        has_single_node = true;
                    }
                },
            );

            if !has_single_node
                && let Some(unk_id) = self.unk_id
                && exclude != Some(unk_id as usize)
            {
                lattice.insert_for_fill(begin_pos, mblen, unk_score, unk_id as usize);
            }

            begin_pos += mblen;
        }
        lattice.finish_begin_positions();
        seen_excluded
    }

    /// Whether [`Unigram::alpha`] asks for a tokenization drawn at random from the
    /// lattice instead of its best path. Such a result is one draw out of many, so no
    /// cache may hold it.
    fn samples(&self) -> bool {
        matches!(self.alpha, Some(alpha) if alpha != 0.0)
    }

    /// The pieces `sentence` encodes to: the lattice's best path, or a draw from it when
    /// [`Unigram::samples`].
    pub(super) fn encode(&self, sentence: &str) -> Result<Vec<String>> {
        if self.is_optimized && !self.samples() {
            self.encode_optimized(sentence)
        } else {
            self.encode_unoptimized(sentence)
        }
    }

    /// The pieces `sentence` encodes to, built into a fresh `Vec`.
    ///
    /// This is the model-level entry point, which has to hand back owned pieces. The pipeline
    /// calls [`Self::encode_ids_optimized`] instead, which skips the strings entirely.
    fn encode_optimized(&self, sentence: &str) -> Result<Vec<String>> {
        let mut best_path = Vec::new();
        let mut path = Vec::new();
        let mut results = Vec::new();
        self.fill_best_path(sentence, &mut best_path)?;
        backtrack(&best_path, &mut path);
        self.for_each_piece(sentence, &path, |piece| {
            results.push(piece.text().to_string());
            Ok(())
        })?;
        Ok(results)
    }

    /// Fill `best_path[i]` with the highest-scoring path that ends at byte `i`, and the byte it
    /// started at, so the best path can be read back by following `starts_at` from the end.
    fn fill_best_path(&self, sentence: &str, best_path: &mut Vec<BestPathNode>) -> Result<()> {
        // https://github.com/google/sentencepiece/blob/d48247191a6d50e469ed1a4a36e877befffd1851/src/unigram_model.cc#L600
        let size = sentence.len();
        let unk_score = self.min_score - K_UNK_PENALTY;

        // `starts_at` is what marks a row taken, so clearing is all a reused table needs.
        best_path.clear();
        best_path.resize(size + 1, BestPathNode::default());
        let mut starts_at = 0;
        while starts_at < size {
            let best_path_score_till_here = best_path[starts_at].best_path_score;
            let mut has_single_node = false;
            let mblen = utf8_char_width(sentence.as_bytes()[starts_at]);
            self.trie.for_each_common_prefix_value(
                &sentence.as_bytes()[starts_at..],
                |length, id| {
                    let key_pos = starts_at + length;
                    let target_node = &mut best_path[key_pos];
                    let score = self.scores[id as usize];
                    let candidate_best_path_score = score + best_path_score_till_here;
                    if target_node.starts_at == u32::MAX
                        || candidate_best_path_score > target_node.best_path_score
                    {
                        target_node.best_path_score = candidate_best_path_score;
                        target_node.starts_at = starts_at as u32;
                        target_node.id = id;
                    }
                    if !has_single_node && length == mblen {
                        has_single_node = true;
                    }
                },
            );
            if !has_single_node {
                let target_node = &mut best_path[starts_at + mblen];
                let candidate_best_path_score = unk_score + best_path_score_till_here;
                if target_node.starts_at == u32::MAX
                    || candidate_best_path_score > target_node.best_path_score
                {
                    target_node.best_path_score = candidate_best_path_score;
                    target_node.starts_at = starts_at as u32;
                    target_node.id = self.unk_id.ok_or(UnigramError::MissingUnkId)?;
                }
            }
            starts_at += mblen;
        }
        Ok(())
    }

    /// Walk the best path and hand the caller each piece, one span of `sentence` at a time,
    /// with runs of unknown tokens fused into a single piece when [`Unigram::fuse_unk`] says so.
    ///
    /// The path is walked forwards here, which is the reverse of the order it was backtracked
    /// in, so a fused run ends up as one `first..last` span of the input rather than a
    /// concatenation of its parts.
    fn for_each_piece<'s>(
        &self,
        sentence: &'s str,
        path: &[(usize, usize, usize)],
        mut emit: impl FnMut(Piece<'s>) -> Result<()>,
    ) -> Result<()> {
        let mut fused: Option<(usize, usize)> = None;
        for &(start, end, id) in path.iter().rev() {
            if self.fuse_unk && Some(id as u32) == self.unk_id {
                fused = Some(match fused {
                    Some((first, _)) => (first, end),
                    None => (start, end),
                });
                continue;
            }
            if let Some((first, last)) = fused.take() {
                emit(Piece::Unknown(&sentence[first..last]))?;
            }
            emit(match Some(id as u32) == self.unk_id {
                true => Piece::Unknown(&sentence[start..end]),
                false => Piece::Token {
                    text: &sentence[start..end],
                    id: id as u32,
                },
            })?;
        }
        if let Some((first, last)) = fused {
            emit(Piece::Unknown(&sentence[first..last]))?;
        }
        Ok(())
    }

    /// Optimized Viterbi that resolves each piece to its id directly.
    ///
    /// `encode` builds a `String` per piece only for the pipeline to look it straight back up.
    /// This keeps the same lattice, tie-breaking and unknown/byte-fallback rules, and fills
    /// caller-owned buffers instead.
    fn encode_ids_optimized(
        &self,
        sentence: &str,
        best_path: &mut Vec<BestPathNode>,
        path: &mut Vec<(usize, usize, usize)>,
        output: &mut Vec<Token>,
    ) -> Result<()> {
        self.fill_best_path(sentence, best_path)?;
        backtrack(best_path, path);
        self.for_each_piece(sentence, path, |piece| match piece {
            // The path already carries the id, so a known piece is never looked up again.
            Piece::Token { id, .. } => {
                output.push(Token::from(id));
                Ok(())
            }
            Piece::Unknown(text) => self.push_unresolved(text, output),
        })
    }

    /// A piece the best path has no id for: an unknown character, or a run of them fused into
    /// one span. The fused span may still name a real token, so it is looked up whole first,
    /// exactly as the piece path does with its `String`.
    fn push_unresolved(&self, text: &str, output: &mut Vec<Token>) -> Result<()> {
        match self.token_to_ids.token_to_id(text) {
            Some(id) => {
                output.push(Token::from(id));
                Ok(())
            }
            None => self.push_unknown(text, output),
        }
    }

    /// The pipeline's fallback for a piece the vocabulary has no id for: byte tokens when the
    /// model has them and every byte is covered, otherwise the unknown id.
    fn push_unknown(&self, text: &str, output: &mut Vec<Token>) -> Result<()> {
        if self.byte_fallback {
            const HEX: &[u8; 16] = b"0123456789ABCDEF";
            let start = output.len();
            let mut covered = true;
            for byte in text.bytes() {
                let mut token = *b"<0x00>";
                token[3] = HEX[(byte >> 4) as usize];
                token[4] = HEX[(byte & 0x0f) as usize];
                // Built entirely from ASCII above.
                let token = std::str::from_utf8(&token).unwrap();
                match self.token_to_ids.token_to_id(token) {
                    Some(id) => output.push(Token::from(id)),
                    None => {
                        covered = false;
                        break;
                    }
                }
            }
            if covered {
                return Ok(());
            }
            output.truncate(start);
        }
        output.push(Token::from(
            self.unk_id.ok_or(UnigramError::MissingUnkId)? as u32
        ));
        Ok(())
    }

    fn encode_unoptimized(&self, sentence: &str) -> Result<Vec<String>> {
        let mut lattice = Lattice::from(sentence, self.bos_id, self.eos_id);
        self.populate_nodes(&mut lattice);
        let path = match (self.nbest_size, self.alpha) {
            (Some(n), Some(alpha)) if n > 0 => lattice.sample_nbest(n, alpha),
            (_, Some(alpha)) => lattice.sample(alpha),
            _ => lattice.viterbi(),
        };
        if self.fuse_unk {
            let mut results = vec![];
            let mut token = String::new();
            for node in path.iter() {
                let item = lattice.piece(node);
                if node.id as u32 == self.unk_id.ok_or(UnigramError::MissingUnkId)? {
                    token.push_str(&item);
                } else {
                    if !token.is_empty() {
                        results.push(token);
                        token = String::new();
                    }
                    results.push(item);
                }
            }
            if !token.is_empty() {
                results.push(token);
            }
            Ok(results)
        } else {
            let results: Vec<String> = path.iter().map(|node| lattice.piece(node)).collect();
            Ok(results)
        }
    }

    /// The id of the unknown-token entry, if this model declares one.
    pub fn unk_id(&self) -> Option<u32> {
        self.unk_id
    }

    /// The lowest score in the vocabulary.
    pub fn min_score(&self) -> f64 {
        self.min_score
    }

    /// The id [`Lattice`] gives its start node.
    // Public for tk-train, which builds its own lattices.
    #[doc(hidden)]
    pub fn bos_id(&self) -> usize {
        self.bos_id
    }

    /// The id [`Lattice`] gives its end node.
    // Public for tk-train, which builds its own lattices.
    #[doc(hidden)]
    pub fn eos_id(&self) -> usize {
        self.eos_id
    }

    /// The `(token, score)` table, in id order.
    pub fn vocab(&self) -> &[(String, f64)] {
        &self.vocab
    }
}

/// The model methods the pipeline and the readers call. These used to be the legacy
/// `Model` trait; that trait had no implementor left that needed polymorphism, so they are
/// plain inherent methods now and every call site is unchanged.
impl Unigram {
    pub(crate) fn vocab_iter(&self) -> impl Iterator<Item = (String, u32)> + '_ {
        self.token_to_ids.content().into_iter()
    }

    pub fn get_vocab_size(&self) -> usize {
        self.vocab.len()
    }

    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.token_to_ids.token_to_id(token)
    }

    pub(crate) fn id_to_token(&self, id: u32) -> Option<String> {
        self.vocab.get(id as usize).map(|item| item.0.clone())
    }
}

/// Read the best path back from `best_path` into `path`, one `(start, end, id)` per node, in
/// the order the path was backtracked (last node first).
fn backtrack(best_path: &[BestPathNode], path: &mut Vec<(usize, usize, usize)>) {
    path.clear();
    let mut ends_at = best_path.len() - 1;
    while ends_at > 0 {
        let node = &best_path[ends_at];
        let starts_at = node.starts_at as usize;
        path.push((starts_at, ends_at, node.id as usize));
        ends_at = starts_at;
    }
}

/// How many ids an inline word-cache hit writes into the output at once.
const MAX_INLINE_IDS: usize = crate::utils::word_cache::MAX_INLINE_IDS;

// The `Tokenize::Scratch` of `Unigram`, public with `Tokenize`.
#[doc(hidden)]
pub struct UnigramScratch {
    /// Outlives the encode call that fills it, or it would never see a word twice.
    pub(crate) word_cache: WordCache,
    /// Reused Viterbi table; sized by the longest sequence this scratch has seen.
    pub(super) best_path: Vec<BestPathNode>,
    /// Reused best-path spans, `(start, end, id)`, filled from the end backwards.
    pub(super) path: Vec<(usize, usize, usize)>,
}

impl UnigramScratch {
    fn new() -> Self {
        Self {
            word_cache: WordCache::new(DEFAULT_CACHE_CAPACITY),
            best_path: Vec::new(),
            path: Vec::new(),
        }
    }
}

impl pipeline::Tokenize for Unigram {
    type Scratch = UnigramScratch;

    fn init_scratch(&self) -> Self::Scratch {
        UnigramScratch::new()
    }

    /// The word cache holds ids, not pieces. A hit skips the lattice and the vocabulary lookup;
    /// on a miss the optimized path backtracks to ids in the scratch buffers, so neither path
    /// builds a `String` per piece.
    fn tokenize(
        &self,
        sequence: &str,
        scratch: &mut Self::Scratch,
        output: &mut Vec<pipeline::Token>,
    ) -> Result<()> {
        if sequence.is_empty() {
            return Ok(());
        }
        let mut placement = None;
        if !self.samples() {
            // The same key indexes the cache and the vocabulary, so it is computed once.
            let (key, hash) = key_and_hash(sequence.as_bytes());
            match scratch.word_cache.lookup_keyed(key, hash) {
                Lookup::Hit(ids) => {
                    output.extend(ids.iter().copied().map(Token::from));
                    return Ok(());
                }
                Lookup::Miss(at) => placement = Some(at),
            }
        }

        let start = output.len();
        if self.is_optimized && !self.samples() {
            // Backtrack straight to ids: the piece strings `encode` builds exist only for
            // this lookup, and this loop already knows each piece's id.
            self.encode_ids_optimized(sequence, &mut scratch.best_path, &mut scratch.path, output)?;
        } else {
            for string in self.encode(sequence)? {
                match self.token_to_ids.token_to_id(&string) {
                    Some(id) => {
                        output.push(Token::from(id));
                    }
                    None => self.push_unknown(&string, output)?,
                }
            }
        }

        // Sampling skipped the lookup, so `placement` is `None` and this stores
        // nothing, which is what `samples` says has to happen.
        if let Some(at) = placement {
            scratch
                .word_cache
                .insert(at, output[start..].iter().map(|token| token.id()));
        }
        Ok(())
    }

    /// Every pre-token of a chunk in one call, which is what the pipeline asks for.
    ///
    /// Same work per word as [`Self::tokenize`]; what changes is what is not repeated: the
    /// scratch is destructured once, the output is grown once per chunk, the key and hash are
    /// computed once for the cache and the vocabulary, and an inline cache hit writes its ids
    /// straight into the output instead of re-reading the slot.
    fn tokenize_spans(
        &self,
        pre_tokens: pipeline::PreTokens<'_>,
        scratch: &mut Self::Scratch,
        output: &mut Vec<Token>,
    ) -> Result<()> {
        // Sampling draws a new tokenization every time and the piece path owns its strings, so
        // both keep the slow route.
        if self.samples() || !self.is_optimized {
            for (_, sequence) in pre_tokens.iter() {
                self.tokenize(sequence, scratch, output)?;
            }
            return Ok(());
        }

        let UnigramScratch {
            word_cache,
            best_path,
            path,
        } = scratch;
        let chunk = pre_tokens.chunk();
        output.reserve(pre_tokens.spans().len() + MAX_INLINE_IDS);
        let mut capacity = output.capacity();
        let mut cursor = output.len();
        // SAFETY: `cursor <= output.len() <= capacity`, so this is inside the allocation.
        let mut destination = unsafe { output.as_mut_ptr().add(cursor) };

        for (span, sequence) in pre_tokens.iter() {
            if sequence.is_empty() {
                continue;
            }
            if cursor + MAX_INLINE_IDS > capacity {
                // SAFETY: `cursor` counts what has been written so far.
                unsafe { output.set_len(cursor) };
                output.reserve(pre_tokens.spans().len() + MAX_INLINE_IDS);
                capacity = output.capacity();
                // `reserve` may have moved the buffer.
                // SAFETY: `cursor` was written before the move and is inside the new allocation.
                destination = unsafe { output.as_mut_ptr().add(cursor) };
            }

            // One key for the cache and the vocabulary, and `readable` tells the hash how many
            // bytes it may load past the word.
            let (key, hash) =
                key_and_hash_readable(sequence.as_bytes(), chunk.len() - span.start as usize);

            // SAFETY: the capacity check above leaves `MAX_INLINE_IDS` slots at `cursor`, and a
            // `Token` is a `u32`.
            let placement = match unsafe {
                word_cache.probe_emit_keyed(key, hash, destination.cast::<u32>())
            } {
                crate::utils::word_cache::ProbeEmit::Wrote(n) => {
                    cursor += n;
                    // SAFETY: the probe wrote `n <= MAX_INLINE_IDS` ids into the reserved room.
                    destination = unsafe { destination.add(n) };
                    continue;
                }
                crate::utils::word_cache::ProbeEmit::Miss(at) => Some(at),
                crate::utils::word_cache::ProbeEmit::Hit(ids) => {
                    // A spilled entry, which only holds words that encode to more than
                    // `MAX_INLINE_IDS` ids.
                    // SAFETY: `cursor` counts what has been written so far.
                    unsafe { output.set_len(cursor) };
                    output.extend(ids.iter().copied().map(Token::from));
                    cursor = output.len();
                    capacity = output.capacity();
                    // SAFETY: `cursor == output.len()`, inside the (possibly moved) allocation.
                    destination = unsafe { output.as_mut_ptr().add(cursor) };
                    continue;
                }
            };

            // SAFETY: `cursor` counts what the fast paths wrote.
            unsafe { output.set_len(cursor) };
            let start = output.len();
            self.encode_ids_optimized(sequence, best_path, path, output)?;
            if let Some(at) = placement {
                word_cache.insert(at, output[start..].iter().map(|token| token.id()));
            }
            cursor = output.len();
            capacity = output.capacity();
            // SAFETY: `cursor == output.len()`, inside the allocation.
            destination = unsafe { output.as_mut_ptr().add(cursor) };
        }
        // SAFETY: `cursor` counts every id written above, and the capacity checks kept room.
        unsafe { output.set_len(cursor) };
        Ok(())
    }
}
