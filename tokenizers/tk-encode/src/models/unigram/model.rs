use super::{lattice::Lattice, trie::DoubleArrayTrie};
use crate::utils::word_cache::{Lookup, MAX_INLINE_IDS, ProbeEmit, WordCache};
use crate::{
    pipeline::{self, Token},
    tokenizer::Result,
};
use crate::{utils::cache::DEFAULT_CACHE_CAPACITY, vocab::bucket_vocab_store::BucketVocabStore};

use std::convert::TryInto;

pub(crate) type Vocab = Vec<(String, f64)>;

/// UTF-8 byte length indexed by lead byte (`0..=255`). Invalid lead bytes fall back to 1.
const UTF8_LEN: [u8; 256] = {
    let mut l = [1u8; 256];
    let mut b = 0xC0usize;
    while b < 0xE0 {
        l[b] = 2;
        b += 1;
    }
    while b < 0xF0 {
        l[b] = 3;
        b += 1;
    }
    while b < 0xF8 {
        l[b] = 4;
        b += 1;
    }
    l
};

/// Sentinel `starts_at` marking an uninitialized Viterbi DP cell.
const UNSET_POS: u32 = u32::MAX;
/// Sentinel token id marking an unknown-character edge during Viterbi backtracking.
const UNK_NODE: u32 = u32::MAX;

/// One cell of the Viterbi dynamic-programming table (`best_path[byte_pos]`), packed to 16 bytes
/// so four cells share a cache line.
#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct BestPathNode {
    /// Total log-probability of the best path ending at this byte position.
    score: f64,
    /// Starting byte offset of the winning edge into this position, or [`UNSET_POS`].
    starts_at: u32,
    /// Vocabulary id of the winning edge, or [`UNK_NODE`] for an unknown character.
    id: u32,
}

impl BestPathNode {
    const UNSET: Self = Self {
        score: 0.0,
        starts_at: UNSET_POS,
        id: 0,
    };
}

/// A `Unigram` model to encode sentences.
#[derive(Clone)]
pub struct Unigram {
    token_to_ids: BucketVocabStore,
    pub(crate) vocab: Vocab,
    trie: DoubleArrayTrie,
    /// Compact score table indexed by vocabulary id (`8` bytes per entry instead of striding
    /// `vocab`'s 32-byte `(String, f64)` tuples during Viterbi).
    scores: Box<[f64]>,
    /// Precomputed `<0xXX>` byte-fallback token ids when `byte_fallback` is enabled (`u32::MAX`
    /// for missing bytes), avoiding per-byte `format!` and MPHF probes on unknown spans.
    byte_fallback_ids: Option<Box<[u32; 256]>>,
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
            let id = u32::try_from(id)?;
            if id > 0x7FFF_FFFF {
                return Err("vocabulary id exceeds 31-bit double-array leaf limit".into());
            }
            pairs.push((token.as_bytes().to_vec(), id));
            if score < &min_score {
                min_score = *score;
            }
        }
        let token_to_ids = BucketVocabStore::build(pairs)?;
        let trie = DoubleArrayTrie::build(&vocab)?;
        let scores: Box<[f64]> = vocab.iter().map(|(_, score)| *score).collect();
        let byte_fallback_ids = byte_fallback.then(|| {
            let mut table = [u32::MAX; 256];
            for (byte, slot) in table.iter_mut().enumerate() {
                if let Some(id) = token_to_ids.token_to_id(&format!("<0x{byte:02X}>")) {
                    *slot = id;
                }
            }
            Box::new(table)
        });
        let fuse_unk = true;
        let is_optimized = true;

        Ok(Self {
            vocab,
            token_to_ids,
            trie,
            scores,
            byte_fallback_ids,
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
    pub(super) fn set_optimized(&mut self, is_optimized: bool) -> bool {
        std::mem::replace(&mut self.is_optimized, is_optimized)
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
            let mblen = UTF8_LEN[lattice.sentence.as_bytes()[begin_pos] as usize] as usize;

            let has_single_node = self.trie.common_prefix_search(
                &lattice.sentence.as_bytes()[begin_pos..],
                mblen,
                |id, n| {
                    let score = self.scores[id as usize];
                    lattice.insert(begin_pos, n, score, id.try_into().unwrap());
                },
            );

            if !has_single_node && let Some(unk_id) = self.unk_id {
                lattice.insert(begin_pos, mblen, unk_score, unk_id as usize);
            }
            begin_pos += mblen
        }
    }

    /// Whether [`Unigram::alpha`] asks for a tokenization drawn at random from the
    /// lattice instead of its best path. Such a result is one draw out of many, so no
    /// cache may hold it.
    #[inline(always)]
    fn samples(&self) -> bool {
        matches!(self.alpha, Some(alpha) if alpha != 0.0)
    }

    /// Pushes the fallback encoding of an unknown byte span onto `rev_ids` (which is emitted in
    /// reverse). When `byte_fallback` is active and every byte in `span` has a `<0xXX>` token,
    /// those ids are pushed in reverse byte order so the final reverse emits them in forward order;
    /// otherwise a single `unk_id` is pushed.
    #[inline]
    fn push_unk_span_rev(&self, span: &[u8], rev_ids: &mut Vec<u32>) -> Result<()> {
        if let Some(lut) = self.byte_fallback_ids.as_deref()
            && span.iter().all(|&b| lut[b as usize] != u32::MAX)
        {
            for &b in span.iter().rev() {
                rev_ids.push(lut[b as usize]);
            }
        } else {
            rev_ids.push(self.unk_id.ok_or(UnigramError::MissingUnkId)?);
        }
        Ok(())
    }

    /// Flushes a `fuse_unk` run of unknown / literal-`unk_id` nodes onto `rev_ids`.
    ///
    /// When the run merged at least two nodes (e.g. `"xy"`, `"x<unk>"`, `"<unk><unk>"`) or
    /// included a literal `unk_id` token, `span` may itself exist in the vocabulary regardless of
    /// `byte_fallback`, so check `trie.exact_match(span)` before falling back to
    /// `push_unk_span_rev`. A single unknown character node cannot exist in the trie
    /// (`has_single_node` would have been true), so `can_match_vocab` is `false` and the trie
    /// probe is skipped.
    #[inline]
    fn push_fused_unk_span_rev(
        &self,
        span: &[u8],
        can_match_vocab: bool,
        rev_ids: &mut Vec<u32>,
    ) -> Result<()> {
        if can_match_vocab && let Some(id) = self.trie.exact_match(span) {
            rev_ids.push(id);
            return Ok(());
        }
        self.push_unk_span_rev(span, rev_ids)
    }

    /// Zero-allocation exact Viterbi encoding of `sequence`, writing external vocabulary ids
    /// straight to `output`. Reuses `best_path` and `rev_ids` from `UnigramScratch`.
    #[inline]
    fn tokenize_viterbi(
        &self,
        sequence: &str,
        best_path: &mut Vec<BestPathNode>,
        rev_ids: &mut Vec<u32>,
        output: &mut Vec<Token>,
    ) -> Result<()> {
        let bytes = sequence.as_bytes();
        let size = bytes.len();
        if size == 0 {
            return Ok(());
        }

        // Fast path for a single UTF-8 character: no DP table or backtracking needed.
        let first_mblen = UTF8_LEN[bytes[0] as usize] as usize;
        if first_mblen == size {
            if let Some(id) = self.trie.exact_match(bytes) {
                output.push(Token::from(id));
            } else {
                let _ = self.unk_id.ok_or(UnigramError::MissingUnkId)?;
                rev_ids.clear();
                self.push_unk_span_rev(bytes, rev_ids)?;
                output.extend(rev_ids.iter().rev().copied().map(Token::from));
            }
            return Ok(());
        }

        // `UNSET_POS == u32::MAX` requires byte offsets strictly below `u32::MAX`.
        if size >= UNSET_POS as usize {
            return self.tokenize_viterbi_large(sequence, rev_ids, output);
        }

        let unk_score = self.min_score - K_UNK_PENALTY;
        let table_len = size + 1;
        best_path.clear();
        best_path.resize(table_len, BestPathNode::UNSET);
        best_path[0].score = 0.0;

        let mut starts_at = 0usize;
        while starts_at < size {
            let best_path_score_till_here = best_path[starts_at].score;
            let mblen = if starts_at == 0 {
                first_mblen
            } else {
                UTF8_LEN[bytes[starts_at] as usize] as usize
            };

            let has_single_node =
                self.trie
                    .common_prefix_search(&bytes[starts_at..], mblen, |id, match_len| {
                        let key_pos = starts_at + match_len;
                        let candidate = self.scores[id as usize] + best_path_score_till_here;
                        let target = &mut best_path[key_pos];
                        if target.starts_at == UNSET_POS || candidate > target.score {
                            target.score = candidate;
                            target.starts_at = starts_at as u32;
                            target.id = id;
                        }
                    });

            if !has_single_node {
                let key_pos = starts_at + mblen;
                let candidate = unk_score + best_path_score_till_here;
                let target = &mut best_path[key_pos];
                if target.starts_at == UNSET_POS || candidate > target.score {
                    let _ = self.unk_id.ok_or(UnigramError::MissingUnkId)?;
                    target.score = candidate;
                    target.starts_at = starts_at as u32;
                    target.id = UNK_NODE;
                }
            }
            starts_at += mblen;
        }

        rev_ids.clear();
        let mut ends_at = size;
        let mut unk_run_end = 0usize;
        let mut unk_run_nodes = 0usize;
        let mut run_has_literal_unk = false;
        while ends_at > 0 {
            let node = best_path[ends_at];
            let starts_at = node.starts_at as usize;
            let is_unk_run = self.fuse_unk && (node.id == UNK_NODE || self.unk_id == Some(node.id));
            if is_unk_run {
                if unk_run_end == 0 {
                    unk_run_end = ends_at;
                    unk_run_nodes = 0;
                    run_has_literal_unk = false;
                }
                unk_run_nodes += 1;
                if node.id != UNK_NODE {
                    run_has_literal_unk = true;
                }
            } else {
                if unk_run_end != 0 {
                    self.push_fused_unk_span_rev(
                        &bytes[ends_at..unk_run_end],
                        unk_run_nodes > 1 || run_has_literal_unk,
                        rev_ids,
                    )?;
                    unk_run_end = 0;
                    unk_run_nodes = 0;
                    run_has_literal_unk = false;
                }
                if node.id == UNK_NODE {
                    self.push_unk_span_rev(&bytes[starts_at..ends_at], rev_ids)?;
                } else {
                    rev_ids.push(node.id);
                }
            }
            ends_at = starts_at;
        }
        if unk_run_end != 0 {
            self.push_fused_unk_span_rev(
                &bytes[0..unk_run_end],
                unk_run_nodes > 1 || run_has_literal_unk,
                rev_ids,
            )?;
        }

        output.extend(rev_ids.iter().rev().copied().map(Token::from));
        Ok(())
    }

    /// Cold fallback for sequences of length `>= u32::MAX` (unreachable through `PreTokens`, whose
    /// spans are `u32`, but kept total for direct `tokenize` callers).
    #[cold]
    fn tokenize_viterbi_large(
        &self,
        sentence: &str,
        rev_ids: &mut Vec<u32>,
        output: &mut Vec<Token>,
    ) -> Result<()> {
        for string in self.encode_unoptimized(sentence)? {
            match self.token_to_ids.token_to_id(&string) {
                Some(id) => output.push(Token::from(id)),
                None => {
                    rev_ids.clear();
                    self.push_unk_span_rev(string.as_bytes(), rev_ids)?;
                    output.extend(rev_ids.iter().rev().copied().map(Token::from));
                }
            }
        }
        Ok(())
    }

    /// The pieces `sentence` encodes to: the lattice's best path, or a draw from it when
    /// [`Unigram::samples`].
    #[cfg(test)]
    pub(super) fn encode(&self, sentence: &str) -> Result<Vec<String>> {
        if self.is_optimized && !self.samples() {
            self.encode_reference(sentence)
        } else {
            self.encode_unoptimized(sentence)
        }
    }

    #[cfg(test)]
    pub(super) fn encode_reference(&self, sentence: &str) -> Result<Vec<String>> {
        // https://github.com/google/sentencepiece/blob/d48247191a6d50e469ed1a4a36e877befffd1851/src/unigram_model.cc#L600
        #[derive(Debug, Clone)]
        struct BestPathNodeRef {
            id: usize,
            best_path_score: f64,
            starts_at: Option<usize>,
        }
        impl Default for BestPathNodeRef {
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

        let mut best_path_ends_at = vec![BestPathNodeRef::default(); size + 1];
        let mut starts_at = 0;
        while starts_at < size {
            let best_path_score_till_here = best_path_ends_at[starts_at].best_path_score;
            let mut has_single_node = false;
            let mblen = sentence[starts_at..].chars().next().unwrap().len_utf8();
            self.trie.common_prefix_search(
                &sentence.as_bytes()[starts_at..],
                mblen,
                |id, length| {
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
                },
            );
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

// The `Tokenize::Scratch` of `Unigram`, public with `Tokenize`.
#[doc(hidden)]
pub struct UnigramScratch {
    /// Outlives the encode call that fills it, or it would never see a word twice.
    pub(crate) word_cache: WordCache,
    /// Reusable Viterbi DP table (`len = sequence.len() + 1`).
    pub(crate) best_path: Vec<BestPathNode>,
    /// Reusable backtracking buffer for one sequence's ids.
    pub(crate) rev_ids: Vec<u32>,
}

impl pipeline::Tokenize for Unigram {
    type Scratch = UnigramScratch;

    fn init_scratch(&self) -> Self::Scratch {
        Self::Scratch {
            word_cache: WordCache::new(DEFAULT_CACHE_CAPACITY),
            best_path: Vec::with_capacity(64),
            rev_ids: Vec::with_capacity(16),
        }
    }

    /// The word cache holds ids, not pieces. A hit skips the Viterbi DP and backtracking entirely.
    fn tokenize(
        &self,
        sequence: &str,
        scratch: &mut Self::Scratch,
        output: &mut Vec<pipeline::Token>,
    ) -> Result<()> {
        if sequence.is_empty() {
            return Ok(());
        }
        let UnigramScratch {
            word_cache,
            best_path,
            rev_ids,
        } = scratch;

        let mut placement = None;
        if !self.samples() {
            match word_cache.lookup(sequence.as_bytes()) {
                Lookup::Hit(ids) => {
                    output.extend(ids.iter().copied().map(Token::from));
                    return Ok(());
                }
                Lookup::Miss(at) => placement = Some(at),
            }
        }

        let start = output.len();
        if self.is_optimized && !self.samples() {
            self.tokenize_viterbi(sequence, best_path, rev_ids, output)?;
        } else {
            for string in self.encode_unoptimized(sequence)? {
                match self.token_to_ids.token_to_id(&string) {
                    Some(id) => {
                        output.push(Token::from(id));
                    }
                    None => {
                        rev_ids.clear();
                        self.push_unk_span_rev(string.as_bytes(), rev_ids)?;
                        output.extend(rev_ids.iter().rev().copied().map(Token::from));
                    }
                }
            }
        }

        // Sampling skipped the lookup, so `placement` is `None` and this stores
        // nothing, which is what `samples` says has to happen.
        if let Some(at) = placement {
            word_cache.insert(at, output[start..].iter().map(|token| token.id()));
        }
        Ok(())
    }

    #[inline(always)]
    fn tokenize_spans(
        &self,
        pre_tokens: pipeline::PreTokens<'_>,
        scratch: &mut Self::Scratch,
        output: &mut Vec<pipeline::Token>,
    ) -> Result<()> {
        let UnigramScratch {
            word_cache,
            best_path,
            rev_ids,
        } = scratch;
        let chunk = pre_tokens.chunk();
        let spans = pre_tokens.spans();
        let samples = self.samples();

        if !samples {
            output.reserve(spans.len() + MAX_INLINE_IDS);
        }
        let mut capacity = output.capacity();
        let mut write_idx = output.len();
        // SAFETY: `write_idx <= output.len() <= capacity`, so this is inside the allocation.
        let mut destination = unsafe { output.as_mut_ptr().add(write_idx) };

        for (span, sequence) in pre_tokens.iter() {
            if sequence.is_empty() {
                continue;
            }

            let mut placement = None;
            if !samples {
                if write_idx + MAX_INLINE_IDS > capacity {
                    // SAFETY: `write_idx` counts what has been written so far.
                    unsafe { output.set_len(write_idx) };
                    output.reserve(spans.len() + MAX_INLINE_IDS);
                    capacity = output.capacity();
                    // SAFETY: `write_idx` is what was written so far, so it is within the new allocation.
                    destination = unsafe { output.as_mut_ptr().add(write_idx) };
                }

                let (key, hash) = crate::vocab::bucket_vocab_store::key_and_hash_readable(
                    sequence.as_bytes(),
                    chunk.len() - span.start as usize,
                );
                // SAFETY: the capacity check above leaves `MAX_INLINE_IDS` slots past `write_idx`,
                // and `Token` is a transparent `u32`.
                let found =
                    unsafe { word_cache.probe_emit_keyed(key, hash, destination.cast::<u32>()) };
                match found {
                    ProbeEmit::Wrote(n) => {
                        write_idx += n;
                        // SAFETY: the probe wrote `n <= MAX_INLINE_IDS` ids, which the capacity
                        // check above reserved room for.
                        destination = unsafe { destination.add(n) };
                        continue;
                    }
                    ProbeEmit::Hit(ids) => {
                        // SAFETY: `write_idx` counts what has been written so far.
                        unsafe { output.set_len(write_idx) };
                        output.extend(ids.iter().map(|&id| Token::from(id)));
                        write_idx = output.len();
                        capacity = output.capacity();
                        // SAFETY: `write_idx == output.len()`, inside the (possibly moved) allocation.
                        destination = unsafe { output.as_mut_ptr().add(write_idx) };
                        continue;
                    }
                    ProbeEmit::Miss(at) => placement = Some(at),
                }
            }

            // SAFETY: `write_idx` counts what the fast path wrote.
            unsafe { output.set_len(write_idx) };
            let start = output.len();
            if self.is_optimized && !samples {
                self.tokenize_viterbi(sequence, best_path, rev_ids, output)?;
            } else {
                for string in self.encode_unoptimized(sequence)? {
                    match self.token_to_ids.token_to_id(&string) {
                        Some(id) => output.push(Token::from(id)),
                        None => {
                            rev_ids.clear();
                            self.push_unk_span_rev(string.as_bytes(), rev_ids)?;
                            output.extend(rev_ids.iter().rev().copied().map(Token::from));
                        }
                    }
                }
            }

            if let Some(at) = placement {
                word_cache.insert(at, output[start..].iter().map(|token| token.id()));
            }
            write_idx = output.len();
            capacity = output.capacity();
            // SAFETY: `output.extend` inside `tokenize_viterbi` may have reallocated.
            destination = unsafe { output.as_mut_ptr().add(write_idx) };
        }
        // SAFETY: `write_idx` counts every token written, by the fast paths and the slow one alike.
        unsafe { output.set_len(write_idx) };
        Ok(())
    }
}
