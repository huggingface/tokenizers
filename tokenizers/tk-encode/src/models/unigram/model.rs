use super::{
    lattice::Lattice,
    trie::{Trie, TrieBuilder},
};
use crate::utils::cache::DEFAULT_CACHE_CAPACITY;
use crate::utils::word_cache::{Lookup, WordCache};
use crate::vocab::bucket_vocab_store::{BucketVocabStore, key_and_hash};
use crate::{
    pipeline::{self, PreTokens, Token},
    tokenizer::Result,
};

use std::convert::TryInto;

pub(crate) type Vocab = Vec<(String, f64)>;

/// A `Unigram` model to encode sentences.
#[derive(Clone)]
pub struct Unigram {
    token_to_ids: BucketVocabStore,
    pub(crate) vocab: Vocab,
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
            if score < &min_score {
                min_score = *score;
            }
        }
        let token_to_ids = BucketVocabStore::build(pairs)?;
        // Each leaf carries the id the store answers for its token, so a prefix search hands back
        // the id without hashing the match a second time. Asking the store (rather than using the
        // enumeration index) keeps a duplicated token resolving to whichever id the store keeps.
        let mut builder = TrieBuilder::default();
        for (token, _) in vocab.iter() {
            let id = token_to_ids
                .token_to_id(token)
                .expect("every vocab token was just stored");
            builder.push(token.as_bytes(), id);
        }
        let trie = builder.build();
        let fuse_unk = true;
        let is_optimized = true;

        Ok(Self {
            vocab,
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
        let unk_score = self.min_score - K_UNK_PENALTY;

        let len = lattice.len();

        let mut begin_pos = 0;
        while begin_pos < len {
            let mblen = lattice.sentence[begin_pos..]
                .chars()
                .next()
                .unwrap()
                .len_utf8();

            let mut has_single_node = false;

            for (n, id) in self
                .trie
                .common_prefix_search(&lattice.sentence.as_bytes()[begin_pos..])
            {
                let item = &self.vocab[id as usize];
                debug_assert_eq!(
                    item.0.as_bytes(),
                    &lattice.sentence.as_bytes()[begin_pos..begin_pos + n]
                );
                let score: f64 = item.1;
                lattice.insert(begin_pos, n, score, id.try_into().unwrap());
                if !has_single_node && n == mblen {
                    has_single_node = true;
                }
            }

            if !has_single_node && let Some(unk_id) = self.unk_id {
                lattice.insert(begin_pos, mblen, unk_score, unk_id as usize);
            }
            begin_pos += mblen
        }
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

    fn encode_optimized(&self, sentence: &str) -> Result<Vec<String>> {
        // https://github.com/google/sentencepiece/blob/d48247191a6d50e469ed1a4a36e877befffd1851/src/unigram_model.cc#L600
        #[derive(Debug, Clone)]
        struct BestPathNode {
            /// The vocab id. (maybe UNK)
            id: usize,
            /// The total score of the best path ending at this node.
            best_path_score: f64,
            /// The starting position (in utf-8) of this node. The entire best
            /// path can be constructed by backtracking along this link.
            starts_at: Option<usize>,
        }
        impl Default for BestPathNode {
            fn default() -> Self {
                Self {
                    id: 0,
                    best_path_score: 0.0,
                    starts_at: None,
                }
            }
        }
        let size = sentence.len();
        let unk_score = self.min_score - K_UNK_PENALTY;

        let mut best_path_ends_at = vec![BestPathNode::default(); size + 1];
        let mut starts_at = 0;
        while starts_at < size {
            let best_path_score_till_here = best_path_ends_at[starts_at].best_path_score;
            let mut has_single_node = false;
            let mblen = sentence[starts_at..].chars().next().unwrap().len_utf8();
            for (length, id) in self
                .trie
                .common_prefix_search(&sentence.as_bytes()[starts_at..])
            {
                let key_pos = starts_at + length;
                let target_node = &mut best_path_ends_at[key_pos];
                let score = self.vocab.get(id as usize).unwrap().1;
                let candidate_best_path_score = score + best_path_score_till_here;
                if target_node.starts_at.is_none()
                    || candidate_best_path_score > target_node.best_path_score
                {
                    target_node.best_path_score = candidate_best_path_score;
                    target_node.starts_at = Some(starts_at);
                    target_node.id = id as usize;
                }
                if !has_single_node && length == mblen {
                    has_single_node = true;
                }
            }
            if !has_single_node {
                let target_node = &mut best_path_ends_at[starts_at + mblen];
                let candidate_best_path_score = unk_score + best_path_score_till_here;
                if target_node.starts_at.is_none()
                    || candidate_best_path_score > target_node.best_path_score
                {
                    target_node.best_path_score = candidate_best_path_score;
                    target_node.starts_at = Some(starts_at);
                    target_node.id = self.unk_id.ok_or(UnigramError::MissingUnkId)? as usize;
                }
            }
            starts_at += mblen
        }
        let mut ends_at = size;
        let mut results: Vec<String> = vec![];
        let mut token = vec![];
        while ends_at > 0 {
            let node = &best_path_ends_at[ends_at];
            let starts_at = node.starts_at.unwrap();
            if self.fuse_unk && self.unk_id.is_some_and(|id| node.id == id as usize) {
                token.push(sentence[starts_at..ends_at].to_string());
            } else {
                if !token.is_empty() {
                    token.reverse();
                    results.push(token.concat());
                    token = vec![];
                }
                results.push(sentence[starts_at..ends_at].to_string());
            }
            ends_at = starts_at;
        }
        if !token.is_empty() {
            token.reverse();
            results.push(token.concat());
        }
        results.reverse();
        Ok(results)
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
                let item = lattice.piece(&node.borrow());
                if node.borrow().id == self.unk_id.ok_or(UnigramError::MissingUnkId)? as usize {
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
            let results: Vec<String> = path
                .iter()
                .map(|node| lattice.piece(&node.borrow()))
                .collect();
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

/// One position of the best-path table: the best path that ends at this byte.
#[derive(Clone, Copy)]
pub(crate) struct BestPath {
    score: f64,
    /// Where the last piece of that path starts, [`NO_PATH`] while no path reaches here.
    starts_at: u32,
    id: u32,
}

const NO_PATH: u32 = u32::MAX;

/// One piece of the best path, `sentence[start..end]`. `unk` pieces are looked up again by their
/// text, since a run of them is fused and the fused text may itself be a vocabulary entry.
#[derive(Clone, Copy)]
pub(crate) struct Piece {
    start: u32,
    end: u32,
    id: u32,
    unk: bool,
}

// The `Tokenize::Scratch` of `Unigram`, public with `Tokenize`.
#[doc(hidden)]
pub struct UnigramScratch {
    /// Outlives the encode call that fills it, or it would never see a word twice.
    pub(crate) word_cache: WordCache,
    /// Best-path table and backtracked pieces of [`Unigram::encode_ids`]; cleared, never shrunk.
    pub(crate) best_path: Vec<BestPath>,
    pub(crate) pieces: Vec<Piece>,
}

impl Unigram {
    /// [`Unigram::encode_optimized`] followed by the piece-to-id lookup [`Tokenize::tokenize`]
    /// used to run on its output, in one pass and without allocating: the trie hands back ids,
    /// the best path lives in the scratch, and a piece is a range of `sentence` rather than a
    /// `String`. Only for the best path (`!samples()`), which is the only thing
    /// `encode_optimized` computes.
    ///
    /// The result is the same id for id. A piece that is not `unk` is the vocabulary entry whose
    /// id the trie returned, so looking its text up again would return that id. A run of `unk`
    /// pieces is still looked up by its text, then byte fallback, then `unk_id`, exactly as before.
    fn encode_ids(
        &self,
        sentence: &str,
        best_path: &mut Vec<BestPath>,
        pieces: &mut Vec<Piece>,
        output: &mut Vec<Token>,
    ) -> Result<()> {
        let bytes = sentence.as_bytes();
        let size = bytes.len();
        let unk_score = self.min_score - K_UNK_PENALTY;

        best_path.clear();
        best_path.resize(
            size + 1,
            BestPath {
                score: 0.0,
                starts_at: NO_PATH,
                id: 0,
            },
        );
        let mut starts_at = 0;
        while starts_at < size {
            let best_path_score_till_here = best_path[starts_at].score;
            let mut has_single_node = false;
            let mblen = utf8_len(bytes[starts_at]);
            for (length, id) in self.trie.common_prefix_search(&bytes[starts_at..]) {
                let target = &mut best_path[starts_at + length];
                let candidate = self.vocab[id as usize].1 + best_path_score_till_here;
                if target.starts_at == NO_PATH || candidate > target.score {
                    target.score = candidate;
                    target.starts_at = starts_at as u32;
                    target.id = id;
                }
                if length == mblen {
                    has_single_node = true;
                }
            }
            if !has_single_node {
                let unk_id = self.unk_id.ok_or(UnigramError::MissingUnkId)?;
                let target = &mut best_path[starts_at + mblen];
                let candidate = unk_score + best_path_score_till_here;
                if target.starts_at == NO_PATH || candidate > target.score {
                    target.score = candidate;
                    target.starts_at = starts_at as u32;
                    target.id = unk_id;
                }
            }
            starts_at += mblen;
        }

        // Backtrack into `pieces`, last piece first, fusing consecutive `unk` pieces.
        pieces.clear();
        let mut ends_at = size;
        while ends_at > 0 {
            let node = best_path[ends_at];
            let start = node.starts_at;
            let unk = self.unk_id == Some(node.id);
            match pieces.last_mut() {
                Some(last) if self.fuse_unk && unk && last.unk => last.start = start,
                _ => pieces.push(Piece {
                    start,
                    end: ends_at as u32,
                    id: node.id,
                    unk,
                }),
            }
            ends_at = start as usize;
        }

        for piece in pieces.iter().rev() {
            if !piece.unk {
                output.push(Token::from(piece.id));
                continue;
            }
            let text = &bytes[piece.start as usize..piece.end as usize];
            if let Some(id) = self.token_to_ids.get_bytes(text) {
                output.push(Token::from(id));
                continue;
            }
            if self.byte_fallback && self.push_byte_fallback(text, output) {
                continue;
            }
            output.push(Token::from(self.unk_id.ok_or(UnigramError::MissingUnkId)?));
        }
        Ok(())
    }

    /// Push the `<0xNN>` token of every byte of `text`, or nothing (and `false`) if any is missing.
    fn push_byte_fallback(&self, text: &[u8], output: &mut Vec<Token>) -> bool {
        const HEX: &[u8; 16] = b"0123456789ABCDEF";
        let start = output.len();
        for &byte in text {
            let name = [
                b'<',
                b'0',
                b'x',
                HEX[(byte >> 4) as usize],
                HEX[(byte & 0xF) as usize],
                b'>',
            ];
            match self.token_to_ids.get_bytes(&name) {
                Some(id) => output.push(Token::from(id)),
                None => {
                    output.truncate(start);
                    return false;
                }
            }
        }
        true
    }
}

/// Length of the UTF-8 sequence a lead byte opens. `sentence` is a `&str` and the walk only ever
/// stops on character boundaries, so `lead` is always a lead byte.
#[inline(always)]
fn utf8_len(lead: u8) -> usize {
    match lead {
        0x00..=0x7F => 1,
        0xC0..=0xDF => 2,
        0xE0..=0xEF => 3,
        _ => 4,
    }
}

impl pipeline::Tokenize for Unigram {
    type Scratch = UnigramScratch;

    fn init_scratch(&self) -> Self::Scratch {
        Self::Scratch {
            word_cache: WordCache::new(DEFAULT_CACHE_CAPACITY),
            best_path: Vec::new(),
            pieces: Vec::new(),
        }
    }

    /// The word cache holds ids, not pieces. A hit skips the lattice, the `String` every piece
    /// is built into, and the vocabulary lookup that turns each one back into an id.
    fn tokenize(
        &self,
        sequence: &str,
        scratch: &mut Self::Scratch,
        output: &mut Vec<pipeline::Token>,
    ) -> Result<()> {
        if sequence.is_empty() {
            return Ok(());
        }
        let key = (!self.samples()).then(|| key_and_hash(sequence.as_bytes()));
        let UnigramScratch {
            word_cache,
            best_path,
            pieces,
        } = scratch;
        self.tokenize_keyed(sequence, key, word_cache, best_path, pieces, output)
    }

    /// [`WordCache::for_each_word`], so the cache lines of the next words are requested ahead.
    /// Sampling never reads the cache, so it keeps the plain loop.
    fn tokenize_spans(
        &self,
        pre_tokens: PreTokens<'_>,
        scratch: &mut Self::Scratch,
        output: &mut Vec<pipeline::Token>,
    ) -> Result<()> {
        if self.samples() {
            for (_, sequence) in pre_tokens.iter() {
                self.tokenize(sequence, scratch, output)?;
            }
            return Ok(());
        }
        let UnigramScratch {
            word_cache,
            best_path,
            pieces,
        } = scratch;
        word_cache.for_each_word(pre_tokens, |word_cache, sequence, key, hash| {
            self.tokenize_keyed(
                sequence,
                Some((key, hash)),
                word_cache,
                best_path,
                pieces,
                output,
            )
        })
    }
}

impl Unigram {
    /// [`pipeline::Tokenize::tokenize`] on a non-empty word, with its cache key and hash when
    /// the cache is in use (`None` when the model samples).
    #[inline(always)]
    fn tokenize_keyed(
        &self,
        sequence: &str,
        key: Option<(u64, u64)>,
        word_cache: &mut WordCache,
        best_path: &mut Vec<BestPath>,
        pieces: &mut Vec<Piece>,
        output: &mut Vec<pipeline::Token>,
    ) -> Result<()> {
        let mut placement = None;
        if let Some((key, hash)) = key {
            match word_cache.lookup_keyed(key, hash) {
                Lookup::Hit(ids) => {
                    output.extend(ids.iter().copied().map(Token::from));
                    return Ok(());
                }
                Lookup::Miss(at) => placement = Some(at),
            }
        }

        let start = output.len();
        if self.is_optimized && !self.samples() {
            self.encode_ids(sequence, best_path, pieces, output)?;
            if let Some(at) = placement {
                word_cache.insert(at, output[start..].iter().map(|token| token.id()));
            }
            return Ok(());
        }
        for string in self.encode(sequence)? {
            match self.token_to_ids.token_to_id(&string) {
                Some(id) => {
                    output.push(Token::from(id));
                }
                None => {
                    if self.byte_fallback {
                        let byte_token_ids: Option<Vec<_>> = string
                            .bytes()
                            .map(|byte| {
                                let byte_string = format!("<0x{byte:02X}>");
                                self.token_to_ids.token_to_id(&byte_string)
                            })
                            .collect();
                        if let Some(token_ids) = byte_token_ids {
                            output.extend(token_ids.iter().copied().map(Token::from));
                            continue;
                        }
                    }
                    output.push(Token::from(self.unk_id.ok_or(UnigramError::MissingUnkId)?));
                }
            };
        }

        // Sampling skipped the lookup, so `placement` is `None` and this stores
        // nothing, which is what `samples` says has to happen.
        if let Some(at) = placement {
            word_cache.insert(at, output[start..].iter().map(|token| token.id()));
        }
        Ok(())
    }
}
