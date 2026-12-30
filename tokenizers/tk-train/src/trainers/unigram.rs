use crate::Trainer;
use crate::progress::{ProgressBar, ProgressStyle};
use ahash::{AHashMap, AHashSet};
use log::debug;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::convert::Infallible;
use tk_encode::Result;
use tk_encode::models::unigram::{Lattice, Unigram};
use tk_encode::vocab::AddedToken;

// A token and a score
type SentencePiece = (String, f64);

// A full sentence or word + it's count within the dataset
type Sentence = (String, u32);

// Upper bound on the dense per-chunk `Vec<f64>` scratch (one array per
// parallel chunk, each vocab-sized) in the E-step and prune frequency
// pass: chunk count is at most `BUDGET / (8 * vocab)`, at least one.
const SCRATCH_BUDGET_BYTES: usize = 64 * 1024 * 1024;

// The same, borrowing the word instead of owning a clone of it. The
// training loops only ever read the words, so `train` can hand them the
// trainer's own word table instead of copying every distinct word.
type BorrowedSentence<'a> = (&'a str, u32);

/// What pruning decides for one piece: drop it, keep it unconditionally, or
/// keep it only if it ranks within the surviving candidate losses.
#[derive(Clone, Copy)]
enum PruneOutcome {
    Drop,
    Keep,
    Candidate(f64),
}

fn digamma(mut x: f64) -> f64 {
    let mut result = 0.0;
    while x < 7.0 {
        result -= 1.0 / x;
        x += 1.0;
    }
    x -= 1.0 / 2.0;
    let xx = 1.0 / x;
    let xx2 = xx * xx;
    let xx4 = xx2 * xx2;
    result += x.ln() + (1.0 / 24.0) * xx2 - 7.0 / 960.0 * xx4 + (31.0 / 8064.0) * xx4 * xx2
        - (127.0 / 30720.0) * xx4 * xx4;
    result
}

fn is_single_char(token: &str) -> bool {
    let bytes = token.as_bytes();
    match bytes.first() {
        Some(&lead) => {
            let width = if lead < 0x80 {
                1
            } else if lead < 0xE0 {
                2
            } else if lead < 0xF0 {
                3
            } else {
                4
            };
            width == bytes.len()
        }
        None => false,
    }
}

#[derive(thiserror::Error, Debug)]
#[non_exhaustive]
pub enum UnigramTrainerError {
    #[error("The vocabulary is not large enough to contain all chars")]
    VocabularyTooSmall,
}

fn to_log_prob(pieces: &mut [SentencePiece]) {
    let sum: f64 = pieces.iter().map(|(_, score)| score).sum();
    let logsum = sum.ln();
    for (_, score) in pieces.iter_mut() {
        *score = score.ln() - logsum;
    }
}

/// A `UnigramTrainer` can train a `Unigram` model from `word_counts`.
#[non_exhaustive]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UnigramTrainer {
    pub show_progress: bool,
    pub vocab_size: u32,
    pub n_sub_iterations: u32,
    pub shrinking_factor: f64,
    #[serde(with = "crate::added_token_serde")]
    pub special_tokens: Vec<AddedToken>,
    pub initial_alphabet: AHashSet<char>,

    pub unk_token: Option<String>,

    pub max_piece_length: usize,
    seed_size: usize,
    words: AHashMap<String, u32>,
}

/// Builds a [`UnigramTrainer`]. Every field has a default, so `build` cannot fail -- the
/// [`Infallible`] error is kept only so callers can go on writing `.build().unwrap()`.
#[derive(Debug, Clone, Default)]
pub struct UnigramTrainerBuilder {
    show_progress: Option<bool>,
    vocab_size: Option<u32>,
    n_sub_iterations: Option<u32>,
    shrinking_factor: Option<f64>,
    special_tokens: Option<Vec<AddedToken>>,
    initial_alphabet: Option<AHashSet<char>>,
    unk_token: Option<Option<String>>,
    max_piece_length: Option<usize>,
    seed_size: Option<usize>,
    words: Option<AHashMap<String, u32>>,
}

impl UnigramTrainerBuilder {
    pub fn show_progress(&mut self, show_progress: bool) -> &mut Self {
        self.show_progress = Some(show_progress);
        self
    }

    pub fn vocab_size(&mut self, vocab_size: u32) -> &mut Self {
        self.vocab_size = Some(vocab_size);
        self
    }

    pub fn n_sub_iterations(&mut self, n_sub_iterations: u32) -> &mut Self {
        self.n_sub_iterations = Some(n_sub_iterations);
        self
    }

    pub fn shrinking_factor(&mut self, shrinking_factor: f64) -> &mut Self {
        self.shrinking_factor = Some(shrinking_factor);
        self
    }

    pub fn special_tokens(&mut self, special_tokens: Vec<AddedToken>) -> &mut Self {
        self.special_tokens = Some(special_tokens);
        self
    }

    pub fn initial_alphabet(&mut self, initial_alphabet: AHashSet<char>) -> &mut Self {
        self.initial_alphabet = Some(initial_alphabet);
        self
    }

    pub fn unk_token(&mut self, unk_token: Option<String>) -> &mut Self {
        self.unk_token = Some(unk_token);
        self
    }

    pub fn max_piece_length(&mut self, max_piece_length: usize) -> &mut Self {
        self.max_piece_length = Some(max_piece_length);
        self
    }

    pub fn seed_size(&mut self, seed_size: usize) -> &mut Self {
        self.seed_size = Some(seed_size);
        self
    }

    pub fn words(&mut self, words: AHashMap<String, u32>) -> &mut Self {
        self.words = Some(words);
        self
    }

    fn finish(
        &self,
        words: AHashMap<String, u32>,
    ) -> std::result::Result<UnigramTrainer, Infallible> {
        Ok(UnigramTrainer {
            show_progress: self.show_progress.unwrap_or(true),
            vocab_size: self.vocab_size.unwrap_or(8000),
            n_sub_iterations: self.n_sub_iterations.unwrap_or(2),
            shrinking_factor: self.shrinking_factor.unwrap_or(0.75),
            special_tokens: self.special_tokens.clone().unwrap_or_default(),
            initial_alphabet: self.initial_alphabet.clone().unwrap_or_default(),
            unk_token: self.unk_token.clone().unwrap_or(None),
            max_piece_length: self.max_piece_length.unwrap_or(16),
            seed_size: self.seed_size.unwrap_or(1_000_000),
            words,
        })
    }

    pub fn build(&self) -> std::result::Result<UnigramTrainer, Infallible> {
        self.finish(self.words.clone().unwrap_or_default())
    }

    /// Like [`Self::build`], but consumes the builder so a pre-counted
    /// corpus set via `words()` moves into the trainer instead of cloning.
    pub fn build_owned(mut self) -> std::result::Result<UnigramTrainer, Infallible> {
        let words = self.words.take().unwrap_or_default();
        self.finish(words)
    }
}

impl Default for UnigramTrainer {
    fn default() -> Self {
        Self::builder().build().unwrap()
    }
}

impl UnigramTrainer {
    pub fn builder() -> UnigramTrainerBuilder {
        UnigramTrainerBuilder::default()
    }

    /// Setup a progress bar if asked to show progress
    fn setup_progress(&self) -> Option<ProgressBar> {
        if self.show_progress {
            let p = ProgressBar::new(0);
            p.set_style(
                ProgressStyle::default_bar()
                    .template("[{elapsed_precise}] {msg:<30!} {wide_bar} {pos:<9!}/{len:>9!}")
                    .expect("Invalid progress template"),
            );
            Some(p)
        } else {
            None
        }
    }

    fn is_valid_sentencepiece(&self, char_string: &[char]) -> bool {
        // Checks string length
        // Space not in the substring, numbers, hiragana and more should be taken
        // care of within pre_tokenizers.
        // https://github.com/google/sentencepiece/blob/26be9516cd81d5315ee31c48d2438018e0eab879/src/trainer_interface.cc#L203
        let n = char_string.len();
        !(char_string.is_empty() || n > self.max_piece_length)
    }

    fn finalize(&self, model: Unigram, required_chars: AHashSet<String>) -> Result<Unigram> {
        let mut min_score_penalty = 0.0;
        let min_score_penalty_delta = 0.0001;

        let mut pieces: Vec<(String, f64)> = vec![];
        // Borrowed keys throughout: each token string is cloned once, when
        // it is pushed into the final pieces, not once per index/set.
        let mut inserted: AHashSet<&str> = AHashSet::new();

        // We don't want to include the <UNK> that was used to train
        inserted.insert("<UNK>");

        let existing_pieces: AHashMap<&str, f64> = model
            .vocab()
            .iter()
            .map(|(t, s)| (t.as_str(), *s))
            .collect();
        // Sorted, so the penalised scores below do not depend on the hash
        // seed's iteration order for characters missing from the model.
        let mut required_chars: Vec<String> = required_chars.into_iter().collect();
        required_chars.sort();
        for c in &required_chars {
            inserted.insert(c.as_str());
            if let Some(t) = existing_pieces.get(c.as_str()) {
                pieces.push((c.clone(), *t));
            } else {
                let score = model.min_score() + min_score_penalty;

                pieces.push((c.clone(), score));
                min_score_penalty += min_score_penalty_delta;
            }
        }

        let (unk_id, need_add_unk) = if let Some(ref unk) = self.unk_token {
            let unk_id = self.special_tokens.iter().enumerate().find_map(|(i, t)| {
                if t.content == *unk {
                    Some(i as u32)
                } else {
                    None
                }
            });
            match unk_id {
                Some(id) => (Some(id), false),
                None => (Some(0), true),
            }
        } else {
            (None, false)
        };

        let vocab_size_without_special_tokens = if need_add_unk {
            self.vocab_size as usize - self.special_tokens.len() - 1
        } else {
            self.vocab_size as usize - self.special_tokens.len()
        };
        for (token, score) in model.vocab().iter() {
            if inserted.contains(token.as_str()) {
                continue;
            }
            inserted.insert(token.as_str());
            pieces.push((token.clone(), if score.is_nan() { 0.0 } else { *score }));

            if pieces.len() == vocab_size_without_special_tokens {
                break;
            }
        }
        pieces.sort_by(|(_, a), (_, b)| b.total_cmp(a));

        // Insert the necessary tokens
        let mut special_tokens = self
            .special_tokens
            .iter()
            .map(|t| (t.content.clone(), 0.0))
            .collect::<Vec<_>>();
        if need_add_unk {
            special_tokens.insert(0, (self.unk_token.clone().unwrap(), 0.0));
        }

        Unigram::from(
            special_tokens.into_iter().chain(pieces).collect(),
            unk_id,
            model.byte_fallback(),
        )
    }

    /// The required single-character pieces: the distinct characters the
    /// seed pass counted in the corpus, plus `initial_alphabet`. Dedup
    /// already happened as `char` during seeding, so owning a String per
    /// distinct character here is the only allocation.
    fn required_chars_from(&self, alphabet: &AHashSet<char>, saw_nul: bool) -> AHashSet<String> {
        let mut required: AHashSet<String> = alphabet.iter().map(|c| c.to_string()).collect();
        if saw_nul {
            required.insert('\0'.to_string());
        }
        required.extend(self.initial_alphabet.iter().map(|c| c.to_string()));
        required
    }

    /// Returns the seed pieces, the distinct-character alphabet counted
    /// while building them (every corpus char except `'\0'`, which the
    /// boundary uses), and whether `'\0'` occurred in the corpus text.
    fn make_seed_sentence_pieces(
        &self,
        sentences: &[BorrowedSentence],
        _progress: &Option<ProgressBar>,
    ) -> (Vec<SentencePiece>, AHashSet<char>, bool) {
        // Put all sentences in a string, separated by \0. Capacity is in
        // bytes: summing char counts would under-allocate multibyte text
        // and force regrowth copies of the whole flat string.
        let total: usize = sentences.iter().map(|(s, _)| s.len()).sum::<usize>() + sentences.len();
        let mut flat_string = String::with_capacity(total);
        // Non-ASCII counts go through the hash map; ASCII counts use an
        // inline array, so the common case costs one bounds-checked add
        // instead of one hash-map entry per character occurrence. Counts
        // accumulate in u64 and truncate to the map's old u32 values when
        // merged below, so the totals (and their order) are unchanged.
        let mut all_chars: AHashMap<char, u32> = AHashMap::new();
        let mut ascii_counts = [0u64; 128];
        // Presence is tracked separately from the counts: a char seen only
        // in zero-count sentences still belongs to the alphabet and the
        // seed pieces, as a zero-count non-ASCII map entry does.
        let mut ascii_seen = [false; 128];
        let mut saw_nul = false;
        for (string, n) in sentences {
            if string.is_empty() {
                continue;
            }
            flat_string.push_str(string);
            // XXX
            // Comment suggests we add sentence boundary, but it seems to be missing from actual
            // code in spm.
            flat_string.push('\0');
            for c in string.chars() {
                if c == '\0' {
                    saw_nul = true;
                } else if let Some(slot) = ascii_counts.get_mut(c as usize) {
                    *slot += u64::from(*n);
                    ascii_seen[c as usize] = true;
                } else {
                    *all_chars.entry(c).or_insert(0) += *n;
                }
            }
        }
        #[cfg(feature = "esaxx_fast")]
        let suffix = esaxx_rs::suffix(&flat_string).unwrap();
        #[cfg(not(feature = "esaxx_fast"))]
        let suffix = esaxx_rs::suffix_rs(&flat_string).unwrap();
        // The suffix structure owns its own copy of the chars; the flat
        // string is dead weight while the substrings are scanned below.
        drop(flat_string);

        //  Basic chars need to be in sentence pieces.
        let mut seed_sentencepieces: Vec<SentencePiece> = vec![];

        let mut alphabet: AHashSet<char> = all_chars.keys().copied().collect();
        let mut sall_chars: Vec<(u32, char)> = all_chars.into_iter().map(|(a, b)| (b, a)).collect();
        for (code, &count) in ascii_counts.iter().enumerate() {
            if ascii_seen[code] {
                // Code 0 is never seen: '\0' took the boundary branch.
                let c = char::from_u32(code as u32).unwrap();
                alphabet.insert(c);
                sall_chars.push((count as u32, c));
            }
        }
        // Reversed order
        sall_chars.sort_by_key(|&a| Reverse(a));

        // Fill seed_sentencepieces
        for (count, character) in sall_chars {
            seed_sentencepieces.push((character.to_string(), count.into()));
        }

        // First select the score cutoff using only u32s, then rescan the
        // suffixes to materialize just the winning candidates. This avoids
        // retaining a slice reference for every valid substring.
        let wanted = self.seed_size.saturating_sub(seed_sentencepieces.len());
        let candidate_score = |string: &[char], freq: u32| {
            if string.len() <= 1 {
                return None;
            }
            if !self.is_valid_sentencepiece(string) {
                return None;
            }
            if string.contains(&'\0') {
                return None;
            }
            Some(freq * string.len() as u32)
        };
        let (cutoff, above_count, ties_needed) = if wanted == 0 {
            (None, 0, 0)
        } else {
            let mut scores: Vec<u32> = suffix
                .iter()
                .filter_map(|(string, freq)| candidate_score(string, freq))
                .collect();
            let selection = if scores.len() > wanted {
                scores.select_nth_unstable_by(wanted - 1, |a, b| b.cmp(a));
                let cutoff = scores[wanted - 1];
                let above_count = scores.iter().filter(|&&score| score > cutoff).count();
                (Some(cutoff), above_count, wanted - above_count)
            } else {
                (None, scores.len(), 0)
            };
            drop(scores);
            selection
        };

        let mut top = Vec::with_capacity(above_count);
        let mut tied = BinaryHeap::with_capacity(ties_needed);
        if wanted > 0 {
            for (string, freq) in suffix.iter() {
                let Some(score) = candidate_score(string, freq) else {
                    continue;
                };
                match cutoff {
                    None => top.push((score, string)),
                    Some(cutoff) if score > cutoff => top.push((score, string)),
                    Some(cutoff) if score == cutoff && ties_needed > 0 => {
                        if tied.len() < ties_needed {
                            tied.push(Reverse(string));
                        } else if tied
                            .peek()
                            .is_some_and(|Reverse(smallest)| string > *smallest)
                        {
                            tied.pop();
                            tied.push(Reverse(string));
                        }
                    }
                    _ => {}
                }
            }
        }
        if let Some(cutoff) = cutoff {
            top.extend(tied.into_iter().map(|Reverse(string)| (cutoff, string)));
        }
        top.sort_by_key(|&a| Reverse(a));

        for (score, char_string) in top {
            let string: String = char_string.iter().collect();
            seed_sentencepieces.push((string, score.into()));
            if seed_sentencepieces.len() >= self.seed_size {
                break;
            }
        }

        to_log_prob(&mut seed_sentencepieces);

        (seed_sentencepieces, alphabet, saw_nul)
    }
    /// Approximate loss of removing piece `id`, assuming every occurrence
    /// of it is replaced by `alt` (its second-best segmentation's pieces).
    fn prune_loss(
        freq: &[f64],
        id: usize,
        alt: &[usize],
        sum: f64,
        logsum: f64,
        vsum: f64,
    ) -> PruneOutcome {
        let mut f = freq[id];
        // TODO: Temporary hack to avoid Nans.
        if f == 0.0 || f.is_nan() {
            return PruneOutcome::Drop;
        }
        f /= vsum; // normalizes by all sentence frequency.
        let logprob_sp = freq[id].ln() - logsum;

        // After removing the piece, its frequency is re-assigned to the
        // alternatives: new_sum = sum + freq[id] * (alternatives - 1).
        // NOTE: the original code wrote `alternatives.len()` on the outer
        // per-piece alternatives table — the piece *count*, not this
        // piece's alternative count (`alt.len()`). Kept bug-compatible
        // (`freq.len()` is that outer length here) so the losses, the
        // candidate rankings, and the final vocabulary are unchanged.
        let logsum_alt = (sum + freq[id] * (freq.len() - 1) as f64).ln();
        let mut logprob_alt = 0.0;
        for &n in alt {
            logprob_alt += (freq[n] + freq[id]).ln() - logsum_alt;
        }

        // loss: the diff of likelihood after removing the piece.
        let loss = f * (logprob_sp - logprob_alt);
        if loss.is_nan() {
            panic!("");
        }
        PruneOutcome::Candidate(loss)
    }

    /// The original per-piece decision via `nbest(2)` on the full lattice,
    /// kept for the cases the excluded-piece shortcut cannot reproduce:
    /// a score tie (within rounding) between the piece and its best
    /// alternative segmentation, and a piece the trie does not hold under
    /// its own id (a duplicate token whose winner is another id).
    #[allow(clippy::too_many_arguments)]
    fn prune_outcome_via_nbest<'a>(
        model: &Unigram,
        lattice: &mut Lattice<'a>,
        token: &'a str,
        id: usize,
        freq: &[f64],
        sum: f64,
        logsum: f64,
        vsum: f64,
    ) -> PruneOutcome {
        lattice.set_sentence(token);
        model.populate_nodes(lattice);
        let nbests = lattice.nbest(2);
        if freq[id] == 0.0 {
            // Kept only when the piece is the one segmentation.
            return if nbests.len() == 1 {
                PruneOutcome::Keep
            } else {
                PruneOutcome::Drop
            };
        }
        if nbests.len() == 1 || nbests[0].len() >= 2 {
            // No alternatives, or the piece is not its own best
            // segmentation: kept unconditionally when used.
            PruneOutcome::Keep
        } else {
            let alt: Vec<usize> = nbests[1].iter().map(|node| node.id).collect();
            Self::prune_loss(freq, id, &alt, sum, logsum, vsum)
        }
    }

    /// Decide one piece's pruning outcome on a reused lattice. The
    /// second-best segmentation of a piece is the best segmentation with
    /// the piece itself removed (any path through the piece node is that
    /// node alone), so one excluded Viterbi replaces the `nbest(2)` heap.
    /// When several alternative segmentations tie for best, the excluded
    /// Viterbi picks the first found in position order while the `nbest`
    /// heap may return a different tied segmentation: the classification
    /// is unchanged, only the approximate loss differs.
    #[allow(clippy::too_many_arguments)]
    fn prune_piece_outcome<'a>(
        model: &Unigram,
        lattice: &mut Lattice<'a>,
        ids: &mut Vec<usize>,
        token: &'a str,
        piece_score: f64,
        id: usize,
        freq: &[f64],
        sum: f64,
        logsum: f64,
        vsum: f64,
    ) -> PruneOutcome {
        // A single-character piece has exactly one segmentation (itself,
        // under its trie winner's id), so it is always kept.
        if is_single_char(token) {
            return PruneOutcome::Keep;
        }
        lattice.set_sentence(token);
        if !model.populate_nodes_excluding(lattice, id) {
            return Self::prune_outcome_via_nbest(
                model, lattice, token, id, freq, sum, logsum, vsum,
            );
        }
        let Some(excl_score) = lattice.viterbi_with_score(ids) else {
            // No alternative segmentation: kept whether used or not.
            return PruneOutcome::Keep;
        };
        if freq[id] == 0.0 {
            // An alternative exists, so the piece is not the unique
            // segmentation and removing it is safe.
            return PruneOutcome::Drop;
        }
        let diff = excl_score - piece_score;
        let scale = piece_score.abs().max(excl_score.abs()).max(1.0);
        if !diff.is_finite() || diff.abs() <= 1e-9 * scale {
            return Self::prune_outcome_via_nbest(
                model, lattice, token, id, freq, sum, logsum, vsum,
            );
        }
        if diff > 0.0 {
            // The best segmentation splits the piece: no alternatives.
            PruneOutcome::Keep
        } else {
            Self::prune_loss(freq, id, ids, sum, logsum, vsum)
        }
    }

    fn prune_sentence_pieces(
        &self,
        model: &Unigram,
        chunks: &[&[BorrowedSentence]],
    ) -> (Vec<u32>, Vec<f64>) {
        let pieces = model.vocab();
        let bos_id = pieces.len() + 1;
        let eos_id = pieces.len() + 2;

        // First, segments all sentences to compute likelihood
        // with a unigram language model. `freq[i]` is the total count of the
        // sentences whose Viterbi path uses sentencepiece[i], which is also
        // the `f` the loss below needs, so no per-piece sentence lists are kept.
        let (vsum, freq): (f64, Vec<f64>) = chunks
            .par_iter()
            .map(|&sentences_chunk| {
                let mut vsum = 0.0;
                let mut freq: Vec<f64> = vec![0.0; pieces.len()];
                let mut lattice = Lattice::from(sentences_chunk[0].0, bos_id, eos_id);
                let mut path = Vec::new();

                for (sentence, count) in sentences_chunk {
                    lattice.set_sentence(sentence);
                    model.populate_nodes(&mut lattice);
                    vsum += *count as f64;
                    lattice.viterbi_token_ids(&mut path);
                    for &id in &path {
                        freq[id] += *count as f64;
                    }
                }
                (vsum, freq)
            })
            .reduce(
                || (0.0, vec![0.0; pieces.len()]),
                |(vsum, mut freq), (lvsum, lfreq)| {
                    for (global_el, local_el) in freq.iter_mut().zip(lfreq) {
                        *global_el += local_el;
                    }
                    (vsum + lvsum, freq)
                },
            );

        let sum: f64 = freq.iter().sum();
        let logsum = sum.ln();

        // Second, decides every piece: segment it with itself removed (see
        // `prune_piece_outcome`) and, when that alternative segmentation is
        // its runner-up, compute how likely the LM likelihood is reduced if
        // the piece is removed — approximately, by assuming all of its
        // occurrences are replaced with the alternatives. Knowing `freq`
        // first means the alternatives never have to be stored: each
        // piece's are used and dropped inside its own outcome. One lattice
        // is reused per chunk instead of one fresh lattice per piece.
        let mut outcomes: Vec<PruneOutcome> =
            vec![PruneOutcome::Drop; pieces.len().saturating_sub(1)];
        if !outcomes.is_empty() {
            let seg_chunk = std::cmp::max(pieces.len() / (rayon::current_num_threads() * 16), 1);
            outcomes
                .par_chunks_mut(seg_chunk)
                .zip(pieces[1..].par_chunks(seg_chunk))
                .enumerate()
                .for_each(|(chunk_index, (out_chunk, chunk))| {
                    let mut lattice = Lattice::from(chunk[0].0.as_str(), bos_id, eos_id);
                    let mut ids: Vec<usize> = Vec::new();
                    for (offset, ((token, score), out)) in
                        chunk.iter().zip(out_chunk.iter_mut()).enumerate()
                    {
                        let id = chunk_index * seg_chunk + offset + 1;
                        *out = Self::prune_piece_outcome(
                            model,
                            &mut lattice,
                            &mut ids,
                            token,
                            *score,
                            id,
                            &freq,
                            sum,
                            logsum,
                            vsum,
                        );
                    }
                });
        }

        let desired_vocab_size: usize = (self.vocab_size as usize * 11) / 10; // * 1.1
        let pruned_size: usize = ((pieces.len() as f64) * self.shrinking_factor) as usize;
        let pruned_size = desired_vocab_size.max(pruned_size);

        let capacity = pruned_size.min(pieces.len());
        let mut kept_ids: Vec<u32> = Vec::with_capacity(capacity);
        let mut scores: Vec<f64> = Vec::with_capacity(capacity);
        let mut candidates: Vec<(usize, f64)> = Vec::new();
        kept_ids.push(0);
        scores.push(pieces[0].1);
        for (index, outcome) in outcomes.iter().enumerate() {
            let id = index + 1;
            match outcome {
                PruneOutcome::Drop => {}
                PruneOutcome::Keep => {
                    kept_ids.push(id as u32);
                    scores.push(pieces[id].1);
                }
                PruneOutcome::Candidate(loss) => candidates.push((id, *loss)),
            }
        }
        drop(outcomes);

        // Only the highest-loss candidates up to `pruned_size` survive.
        // Selecting that prefix and sorting it by (loss descending, id
        // ascending) is the order the old stable full sort produced. The
        // count replicates the old loop exactly, including its quirk:
        // it stopped only when the size *equalled* `pruned_size`, so if
        // the unconditional keeps already exceed it, every candidate is
        // pushed.
        let take = if kept_ids.len() > pruned_size {
            candidates.len()
        } else {
            (pruned_size - kept_ids.len()).min(candidates.len())
        };
        if take < candidates.len() {
            if take > 0 {
                candidates.select_nth_unstable_by(take, |a, b| {
                    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                });
            }
            candidates.truncate(take);
        }
        candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for (id, _loss) in candidates {
            if kept_ids.len() == pruned_size {
                break;
            }
            kept_ids.push(id as u32);
            scores.push(pieces[id].1);
        }

        (kept_ids, scores)
    }

    /// Update the progress bar with the new provided length and message
    fn update_progress(&self, p: &Option<ProgressBar>, len: usize, message: &'static str) {
        if let Some(p) = p {
            p.set_message(message);
            p.set_length(len as u64);
            p.reset();
        }
    }
    /// Set the progress bar in the finish state
    fn finalize_progress(&self, p: &Option<ProgressBar>, final_len: usize) {
        if let Some(p) = p {
            p.set_length(final_len as u64);
            p.finish();
            println!();
        }
    }

    /// Split `sentences` into at most `parts` non-empty contiguous chunks
    /// of roughly equal total byte length, in order. Work per sentence in
    /// the E-step and the prune frequency pass scales with its length, so
    /// equal-count chunks leave the longest sentence's thread as the tail;
    /// equal-byte chunks keep the chunk count (and therefore the
    /// vocab-sized reduction merges) at one per thread.
    fn balanced_chunks<'a>(
        sentences: &'a [BorrowedSentence<'a>],
        parts: usize,
    ) -> Vec<&'a [BorrowedSentence<'a>]> {
        if sentences.is_empty() || parts == 0 {
            return Vec::new();
        }
        let parts = parts.min(sentences.len());
        let total: usize = sentences.iter().map(|(s, _)| s.len()).sum();
        if total == 0 {
            let chunk = sentences.len().div_ceil(parts);
            return sentences.chunks(chunk).collect();
        }
        let mut bounds = vec![0usize];
        let mut acc = 0usize;
        let mut next = 1usize;
        for (i, (s, _)) in sentences.iter().enumerate() {
            acc += s.len();
            let remaining = sentences.len() - (i + 1);
            let reached = acc as u128 * parts as u128 >= next as u128 * total as u128;
            // Force the split when exactly enough sentences remain for the
            // chunks still required, even if the byte threshold was missed:
            // waiting any longer could not start them all.
            if next < parts && (remaining == parts - next || (reached && remaining >= parts - next))
            {
                bounds.push(i + 1);
                next += 1;
            }
        }
        bounds.push(sentences.len());
        bounds.windows(2).map(|w| &sentences[w[0]..w[1]]).collect()
    }

    /// Parallel chunk count bounded so the vocab-sized dense scratch
    /// arrays stay within `SCRATCH_BUDGET_BYTES` in total.
    fn scratch_parts(vocab_len: usize) -> usize {
        let per_array = vocab_len.saturating_mul(std::mem::size_of::<f64>()).max(1);
        rayon::current_num_threads().min((SCRATCH_BUDGET_BYTES / per_array).max(1))
    }

    fn run_e_step(
        &self,
        model: &Unigram,
        chunks: &[&[BorrowedSentence]],
        all_sentence_freq: u32,
    ) -> (f64, u32, Vec<f64>) {
        let collected: (f64, u32, Vec<f64>) = chunks
            .par_iter()
            .map(|&sentences_chunk| {
                let mut expected: Vec<f64> = vec![0.0; model.len()];
                let mut objs: f64 = 0.0;
                let mut ntokens: u32 = 0;
                // The token count only feeds a debug log; skip its extra
                // Viterbi pass unless someone is actually listening.
                let count_tokens = log::log_enabled!(log::Level::Debug);
                let mut lattice =
                    Lattice::from(sentences_chunk[0].0, model.bos_id(), model.eos_id());

                for (string, freq) in sentences_chunk {
                    lattice.set_sentence(string);
                    model.populate_nodes(&mut lattice);

                    let z: f64 = lattice.populate_marginal(*freq as f64, &mut expected);
                    if z.is_nan() {
                        panic!("likelihood is NAN. Input sentence may be too long.");
                    }
                    if count_tokens {
                        ntokens += lattice.viterbi().len() as u32;
                    }
                    objs -= z / (all_sentence_freq as f64);
                }
                (objs, ntokens, expected)
            })
            .reduce(
                || (0.0, 0, vec![0.0; model.len()]),
                |(objs, ntokens, mut expected), (lobjs, lntokens, lexpected)| {
                    for (global_el, local_el) in expected.iter_mut().zip(lexpected) {
                        *global_el += local_el;
                    }
                    (objs + lobjs, ntokens + lntokens, expected)
                },
            );

        collected
    }
    /// Returns the kept piece ids and their new scores (expected counts
    /// first, transformed in place below). The piece strings themselves
    /// stay in the model: `retrain_scores` moves them, so nothing here
    /// clones a string.
    fn run_m_step(&self, pieces: &[SentencePiece], expected: &[f64]) -> (Vec<u32>, Vec<f64>) {
        if pieces.len() != expected.len() {
            panic!(
                "Those two iterators are supposed to be the same length ({} vs {})",
                pieces.len(),
                expected.len()
            );
        }
        let mut kept_ids: Vec<u32> = Vec::with_capacity(pieces.len());
        let mut scores: Vec<f64> = Vec::with_capacity(pieces.len());

        let mut sum = 0.0;
        let expected_frequency_threshold = 0.5;

        for (i, freq) in expected.iter().enumerate() {
            // Always keep unk.
            if i == 0 {
                kept_ids.push(0);
                scores.push(f64::NAN);
                continue;
            }
            if *freq < expected_frequency_threshold {
                continue;
            }
            kept_ids.push(i as u32);
            scores.push(*freq);
            sum += freq;
        }
        // // Here we do not use the original EM, but use the
        // // Bayesianified/DPified EM algorithm.
        // // https://cs.stanford.edu/~pliang/papers/tutorial-acl2007-talk.pdf
        // // This modification will act as a sparse prior.
        let logsum = digamma(sum);
        // Per-element transform (the unk NaN stays NaN), so it parallelizes
        // without changing any result.
        scores.par_iter_mut().for_each(|c| {
            *c = digamma(*c) - logsum;
        });
        (kept_ids, scores)
    }
    pub fn do_train(
        &self,
        sentences: Vec<Sentence>,
        model: &mut Unigram,
    ) -> Result<Vec<AddedToken>> {
        let mut borrowed: Vec<BorrowedSentence> =
            sentences.iter().map(|(s, c)| (s.as_str(), *c)).collect();
        borrowed.sort_by(|a, b| a.0.cmp(b.0));
        self.do_train_borrowed(&borrowed, model)
    }

    fn do_train_borrowed(
        &self,
        sentences: &[BorrowedSentence],
        model: &mut Unigram,
    ) -> Result<Vec<AddedToken>> {
        let progress = self.setup_progress();
        //
        // 1. Compute frequent substrings
        // TODO Should be able to upgrade to u64 when needed
        self.update_progress(&progress, sentences.len(), "Suffix array seeds");
        let mut pieces: Vec<SentencePiece> = Vec::with_capacity(self.seed_size + 1);

        // We use a UNK token when training, whatever the `self.unk_token`
        pieces.push(("<UNK>".into(), f64::NAN));
        let (seed_pieces, alphabet, saw_nul) = self.make_seed_sentence_pieces(sentences, &progress);
        pieces.extend(seed_pieces);
        self.finalize_progress(&progress, sentences.len());

        // Useful to check compatibility with spm.
        debug!(
            "Using {} pieces on {} sentences for EM training",
            pieces.len(),
            sentences.len()
        );

        let desired_vocab_size: usize = (self.vocab_size as usize * 11) / 10; // * 1.1

        // 2. Run E-M Loops to fine grain the pieces.
        // We will shrink the vocab by shrinking_factor every loop on average
        // Some other pieces are dropped if logprob is too small
        // V = N * (f)**k
        // k = log(V / N) / log(f)
        let expected_loops = (((desired_vocab_size as f64).ln() - (pieces.len() as f64).ln())
            / self.shrinking_factor.ln()) as usize
            + 1;
        let expected_updates = expected_loops * self.n_sub_iterations as usize;
        self.update_progress(&progress, expected_updates, "EM training");
        // The seed pass already counted every distinct character; reuse
        // that alphabet instead of rescanning the corpus to rebuild it.
        let required_chars = self.required_chars_from(&alphabet, saw_nul);
        if required_chars.len() as u32 > self.vocab_size {
            return Err(Box::new(UnigramTrainerError::VocabularyTooSmall));
        }
        let all_sentence_freq: u32 = sentences.iter().map(|(_, c)| *c).sum();
        let mut new_model = Unigram::from_for_training(pieces, Some(0))?;
        // Partition once per distinct scratch-bounded chunk count; the
        // corpus and thread count do not change across EM rounds, only
        // the vocab size (hence the bound) does.
        let mut chunks: Vec<&[BorrowedSentence]> = Vec::new();
        let mut chunk_parts = 0usize;
        loop {
            // Sub-EM iteration.
            for _iter in 0..self.n_sub_iterations {
                let parts = Self::scratch_parts(new_model.len());
                if parts != chunk_parts {
                    chunks = Self::balanced_chunks(sentences, parts);
                    chunk_parts = parts;
                }
                // Executes E step
                let (_objective, _num_tokens, expected) =
                    self.run_e_step(&new_model, &chunks, all_sentence_freq);

                // Executes M step.
                let (kept_ids, scores) = self.run_m_step(new_model.vocab(), &expected);
                new_model.retrain_scores(&kept_ids, scores)?;
                // Useful comment for checking compatibility with spm
                debug!(
                    "Em iter={} size={} obj={} num_tokens={} num_tokens/piece={}",
                    _iter,
                    new_model.len(),
                    _objective,
                    _num_tokens,
                    _num_tokens as f64 / model.len() as f64
                );
                if let Some(p) = &progress {
                    p.inc(1);
                }
            } // end of Sub EM iteration

            // Stops the iteration when the size of sentences reaches to the
            // desired symbol size.
            if new_model.len() <= desired_vocab_size {
                break;
            }

            // Prunes pieces.
            let parts = Self::scratch_parts(new_model.len());
            if parts != chunk_parts {
                chunks = Self::balanced_chunks(sentences, parts);
                chunk_parts = parts;
            }
            let (kept_ids, scores) = self.prune_sentence_pieces(&new_model, &chunks);
            new_model.retrain_scores(&kept_ids, scores)?;
        }
        self.finalize_progress(&progress, expected_updates);

        // Finally, adjusts the size of sentencepices to be |vocab_size|.
        *model = self.finalize(new_model, required_chars)?;

        Ok(self.special_tokens.clone())
    }

    /// Count tokens from a parallel iterator. A borrowed token already in
    /// the map is counted in place; an owned `String` is allocated only
    /// for a token seen for the first time.
    fn collect_counts<P, S, F>(iter: P, process: &F) -> Result<AHashMap<String, u32>>
    where
        P: ParallelIterator<Item = S>,
        S: AsRef<str> + Send,
        F: for<'a> Fn(&'a str) -> Result<Vec<Cow<'a, str>>> + Sync,
    {
        iter.fold(
            || Ok(AHashMap::new()),
            |acc, sequence| {
                let mut acc = acc?;
                for word in process(sequence.as_ref())? {
                    match acc.get_mut(word.as_ref()) {
                        Some(count) => *count += 1,
                        None => {
                            acc.insert(word.into_owned(), 1);
                        }
                    }
                }
                Ok(acc)
            },
        )
        .reduce(
            || Ok(AHashMap::new()),
            |acc, ws| {
                let mut acc = acc?;
                for (k, v) in ws? {
                    *acc.entry(k).or_default() += v;
                }
                Ok(acc)
            },
        )
    }

    /// Like `Trainer::feed`, but `process` may return tokens borrowed from
    /// the input (`Cow::Borrowed`, e.g. sub-slices of the sequence), so a
    /// repeated token costs no allocation.
    pub fn feed_borrowed<I, S, F>(&mut self, iterator: I, process: F) -> Result<()>
    where
        I: Iterator<Item = S> + Send,
        S: AsRef<str> + Send,
        F: for<'a> Fn(&'a str) -> Result<Vec<Cow<'a, str>>> + Sync,
    {
        self.words = Self::collect_counts(iterator.par_bridge(), &process)?;
        Ok(())
    }

    /// [`Self::feed_borrowed`] without the `par_bridge`: for input that is
    /// already materialized (or otherwise parallelizable) by the caller.
    pub fn feed_parallel<I, S, F>(&mut self, iterator: I, process: F) -> Result<()>
    where
        I: IntoParallelIterator<Item = S>,
        S: AsRef<str> + Send,
        F: for<'a> Fn(&'a str) -> Result<Vec<Cow<'a, str>>> + Sync,
    {
        self.words = Self::collect_counts(iterator.into_par_iter(), &process)?;
        Ok(())
    }
}

impl Trainer for UnigramTrainer {
    type Model = Unigram;

    /// Train a Unigram model
    fn train(&self, model: &mut Unigram) -> Result<Vec<AddedToken>> {
        // Borrow the word table's strings instead of cloning every
        // distinct word into a second copy of the corpus. Sorting makes
        // the sentence order (and so every EM sum) independent of the
        // word table's hash iteration order, which varied run to run.
        let mut sentences: Vec<BorrowedSentence> =
            self.words.iter().map(|(s, i)| (s.as_str(), *i)).collect();
        sentences.sort_by(|a, b| a.0.cmp(b.0));
        self.do_train_borrowed(&sentences, model)
    }

    /// Whether we should show progress
    fn should_show_progress(&self) -> bool {
        self.show_progress
    }

    fn feed<I, S, F>(&mut self, iterator: I, process: F) -> Result<()>
    where
        I: Iterator<Item = S> + Send,
        S: AsRef<str> + Send,
        F: Fn(&str) -> Result<Vec<String>> + Sync,
    {
        self.words = Self::collect_counts(iterator.par_bridge(), &|sequence| {
            process(sequence).map(|words| words.into_iter().map(Cow::Owned).collect())
        })?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use assert_approx_eq::assert_approx_eq;
    use std::iter::FromIterator;

    #[test]
    fn test_unigram_chars() {
        let trainer = UnigramTrainerBuilder::default()
            .show_progress(false)
            .build()
            .unwrap();

        let sentences = [
            ("This is a".to_string(), 1),
            ("こんにちは友達".to_string(), 1),
        ];

        let borrowed: Vec<BorrowedSentence> =
            sentences.iter().map(|(s, c)| (s.as_str(), *c)).collect();
        let progress = None;
        let (table, alphabet, saw_nul) = trainer.make_seed_sentence_pieces(&borrowed, &progress);
        let required_chars = trainer.required_chars_from(&alphabet, saw_nul);
        assert_eq!(required_chars.len(), 13);
        assert!(!saw_nul);

        let target_strings = vec![
            "s", "i", " ", "達", "友", "ん", "は", "に", "ち", "こ", "h", "a", "T", "is ", "s ",
        ];

        let strings: Vec<_> = table.iter().map(|(string, _)| string).collect();
        assert_eq!(strings, target_strings);

        let scores = table.iter().map(|(_, score)| score);
        let target_scores = vec![
            -2.5649493574615367, // 2.0
            -2.5649493574615367, // 2.0
            -2.5649493574615367, // 2.0
            -3.258096538021482,  // 1.0
            -3.258096538021482,  // 1.0
            -3.258096538021482,  // 1.0
            -3.258096538021482,  // 1.0
            -3.258096538021482,  // 1.0
            -3.258096538021482,  // 1.0
            -3.258096538021482,  // 1.0
            -3.258096538021482,  // 1.0
            -3.258096538021482,  // 1.0
            -3.258096538021482,  // 1.0
            -1.4663370687934272, // 6.0
            -1.8718021769015916, // 4.0
        ];

        for (score, target_score) in scores.zip(target_scores) {
            assert_approx_eq!(*score, target_score, 0.01);
        }
    }

    #[test]
    fn seed_selection_keeps_stable_tie_order() {
        // Each repeated block yields substrings tying at scores 6 ("aa"/"aaa"
        // and friends), so a seed cap inside the ties must keep the same
        // pieces, in the same order, as the old stable full sort.
        let trainer = UnigramTrainerBuilder::default()
            .show_progress(false)
            .seed_size(6)
            .build()
            .unwrap();
        let sentences = [
            ("aaaa".to_string(), 1),
            ("bbbb".to_string(), 1),
            ("cccc".to_string(), 1),
            ("dddd".to_string(), 1),
        ];
        let borrowed: Vec<BorrowedSentence> =
            sentences.iter().map(|(s, c)| (s.as_str(), *c)).collect();
        let (table, _, _) = trainer.make_seed_sentence_pieces(&borrowed, &None);
        let strings: Vec<_> = table.iter().map(|(string, _)| string.as_str()).collect();
        assert_eq!(strings, vec!["d", "c", "b", "a", "ddd", "dd"]);
    }

    #[test]
    fn seed_pass_keeps_zero_count_ascii_chars() {
        // A char seen only in a zero-count sentence is still observed: it
        // belongs in the seed pieces and the alphabet (hence in
        // `required_chars_from`), exactly like a zero-count non-ASCII char
        // in the count map.
        let trainer = UnigramTrainerBuilder::default()
            .show_progress(false)
            .build()
            .unwrap();
        let sentences = [("a".to_string(), 0), ("b".to_string(), 1)];
        let borrowed: Vec<BorrowedSentence> =
            sentences.iter().map(|(s, c)| (s.as_str(), *c)).collect();
        let (table, alphabet, saw_nul) = trainer.make_seed_sentence_pieces(&borrowed, &None);
        assert!(alphabet.contains(&'a'));
        assert!(alphabet.contains(&'b'));
        assert!(table.iter().any(|(s, _)| s == "a"));
        let required_chars = trainer.required_chars_from(&alphabet, saw_nul);
        assert!(required_chars.contains("a"));
    }

    #[test]
    fn test_initial_alphabet() {
        let trainer = UnigramTrainerBuilder::default()
            .show_progress(false)
            .initial_alphabet(AHashSet::from_iter(vec!['a', 'b', 'c', 'd', 'e', 'f']))
            .build()
            .unwrap();

        let sentences = [("こんにちは友達".to_string(), 1)];
        let borrowed: Vec<BorrowedSentence> =
            sentences.iter().map(|(s, c)| (s.as_str(), *c)).collect();
        let (_, alphabet, saw_nul) = trainer.make_seed_sentence_pieces(&borrowed, &None);
        let required_chars = trainer.required_chars_from(&alphabet, saw_nul);
        assert_eq!(
            required_chars,
            vec![
                "こ", "ん", "に", "ち", "は", "友", "達", "a", "b", "c", "d", "e", "f"
            ]
            .into_iter()
            .map(|s| s.to_owned())
            .collect::<AHashSet<_>>()
        );
    }

    #[test]
    fn test_unk_token() {
        // 1. Should add `unk_token` as first special token
        let trainer = UnigramTrainerBuilder::default()
            .show_progress(false)
            .special_tokens(vec![
                AddedToken::from("[SEP]", true),
                AddedToken::from("[CLS]", true),
            ])
            .unk_token(Some("[UNK]".into()))
            .build()
            .unwrap();

        let mut unigram = Unigram::default();
        trainer
            .do_train(vec![("The".into(), 12), ("are".into(), 11)], &mut unigram)
            .unwrap();

        let mut pieces = unigram.vocab().iter();
        assert_eq!(pieces.next(), Some(&("[UNK]".into(), 0.0)));
        assert_eq!(pieces.next(), Some(&("[SEP]".into(), 0.0)));
        assert_eq!(pieces.next(), Some(&("[CLS]".into(), 0.0)));

        // 2. Let it where it is
        let trainer = UnigramTrainerBuilder::default()
            .show_progress(false)
            .special_tokens(vec![
                AddedToken::from("[SEP]", true),
                AddedToken::from("[CLS]", true),
                AddedToken::from("[UNK]", true),
            ])
            .unk_token(Some("[UNK]".into()))
            .build()
            .unwrap();

        let mut unigram = Unigram::default();
        trainer
            .do_train(vec![("The".into(), 12), ("are".into(), 11)], &mut unigram)
            .unwrap();

        let mut pieces = unigram.vocab().iter();
        assert_eq!(pieces.next(), Some(&("[SEP]".into(), 0.0)));
        assert_eq!(pieces.next(), Some(&("[CLS]".into(), 0.0)));
        assert_eq!(pieces.next(), Some(&("[UNK]".into(), 0.0)));

        // 3. Don't put it there if not needed
        let trainer = UnigramTrainerBuilder::default()
            .show_progress(false)
            .build()
            .unwrap();

        let mut unigram = Unigram::default();
        trainer
            .do_train(vec![("The".into(), 12), ("are".into(), 11)], &mut unigram)
            .unwrap();

        let mut pieces = unigram.vocab().iter();
        assert_eq!(pieces.next().unwrap().0, "e".to_string());
    }

    #[test]
    fn test_special_tokens() {
        let trainer = UnigramTrainerBuilder::default()
            .show_progress(false)
            .special_tokens(vec![
                AddedToken::from("[SEP]", true),
                AddedToken::from("[CLS]", true),
            ])
            .build()
            .unwrap();

        let mut unigram = Unigram::default();
        trainer
            .do_train(vec![("The".into(), 12), ("are".into(), 11)], &mut unigram)
            .unwrap();

        let mut pieces = unigram.vocab().iter();
        assert_eq!(pieces.next(), Some(&("[SEP]".into(), 0.0)));
        assert_eq!(pieces.next(), Some(&("[CLS]".into(), 0.0)));
    }

    /// The excluded-piece prune shortcut must reproduce the original
    /// `nbest(2)` classification and loss for every piece.
    #[test]
    fn prune_piece_outcome_matches_nbest_classification() {
        let pieces: Vec<SentencePiece> = vec![
            ("<UNK>".to_string(), 0.0),
            ("a".to_string(), -2.0),
            ("b".to_string(), -3.0),
            ("c".to_string(), -4.0),
            ("ab".to_string(), -1.0),   // whole wins over a+b (-5)
            ("abc".to_string(), -10.0), // split wins over the whole piece
            ("bc".to_string(), -2.5),   // whole wins over b+c (-7)
            ("aa".to_string(), -3.0),   // whole wins over a+a (-4)
            ("x".to_string(), -1.0),    // single char, unused below
            ("ax".to_string(), -1.5),   // whole wins over a+x (-3)
        ];
        let model = Unigram::from_for_training(pieces.clone(), Some(0)).unwrap();
        // Fabricated Viterbi frequencies: some pieces used, some not.
        let freq: Vec<f64> = vec![0.0, 5.0, 0.0, 3.0, 7.0, 0.0, 2.0, 0.0, 0.0, 4.0];
        let sum: f64 = freq.iter().sum();
        let logsum = sum.ln();
        let vsum = 100.0;

        let expected = |id: usize, token: &str| -> PruneOutcome {
            let mut lattice = Lattice::from(token, pieces.len() + 1, pieces.len() + 2);
            model.populate_nodes(&mut lattice);
            let nbests = lattice.nbest(2);
            let (keep, alt): (bool, Vec<usize>) = if nbests.len() == 1 {
                (true, Vec::new())
            } else if nbests[0].len() >= 2 {
                (false, Vec::new())
            } else {
                (true, nbests[1].iter().map(|node| node.id).collect())
            };
            if freq[id] == 0.0 && !keep {
                PruneOutcome::Drop
            } else if alt.is_empty() {
                PruneOutcome::Keep
            } else {
                UnigramTrainer::prune_loss(&freq, id, &alt, sum, logsum, vsum)
            }
        };

        // One reused lattice for all pieces, as in the parallel prune.
        let mut lattice = Lattice::from("a", pieces.len() + 1, pieces.len() + 2);
        let mut ids: Vec<usize> = Vec::new();
        for (id, (token, score)) in pieces.iter().enumerate().skip(1) {
            let got = UnigramTrainer::prune_piece_outcome(
                &model,
                &mut lattice,
                &mut ids,
                token,
                *score,
                id,
                &freq,
                sum,
                logsum,
                vsum,
            );
            let want = expected(id, token);
            match (got, want) {
                (PruneOutcome::Drop, PruneOutcome::Drop)
                | (PruneOutcome::Keep, PruneOutcome::Keep) => {}
                (PruneOutcome::Candidate(a), PruneOutcome::Candidate(b)) => {
                    assert!((a - b).abs() < 1e-12, "piece {id} ({token:?}): {a} vs {b}");
                }
                _ => panic!("piece {id} ({token:?}): outcome mismatch"),
            }
        }
    }

    #[test]
    fn prune_piece_outcome_tied_alternatives_pick_first_split() {
        // "abc" is the best segmentation (-1); its two alternatives tie at
        // -4 (`a`+`bc` and `ab`+`c`). The shortcut picks `a`+`bc` (first
        // split found in position order) while `nbest(2)`'s heap returns
        // `ab`+`c`: both are score-equal second-bests, so the outcome is
        // still Candidate and only the approximate loss differs.
        let pieces: Vec<SentencePiece> = vec![
            ("<UNK>".to_string(), 0.0),
            ("a".to_string(), -2.0),
            ("b".to_string(), -2.0),
            ("c".to_string(), -2.0),
            ("ab".to_string(), -2.0),
            ("bc".to_string(), -2.0),
            ("abc".to_string(), -1.0),
        ];
        let model = Unigram::from_for_training(pieces.clone(), Some(0)).unwrap();
        let freq: Vec<f64> = vec![0.0, 5.0, 1.0, 9.0, 7.0, 3.0, 11.0];
        let sum: f64 = freq.iter().sum();
        let logsum = sum.ln();

        let mut lattice = Lattice::from("abc", pieces.len() + 1, pieces.len() + 2);
        let mut ids: Vec<usize> = Vec::new();
        let got = UnigramTrainer::prune_piece_outcome(
            &model,
            &mut lattice,
            &mut ids,
            "abc",
            -1.0,
            6,
            &freq,
            sum,
            logsum,
            100.0,
        );

        // The shortcut's alternative is `a`+`bc` = [1, 5].
        assert_eq!(ids, [1, 5]);
        let want = UnigramTrainer::prune_loss(&freq, 6, &[1, 5], sum, logsum, 100.0);
        match (got, want) {
            (PruneOutcome::Candidate(a), PruneOutcome::Candidate(b)) => {
                assert!((a - b).abs() < 1e-12, "shortcut loss {a} vs expected {b}");
            }
            _ => panic!("expected Candidate outcome, shortcut alt {ids:?}"),
        }

        // Documented divergence: the full-lattice `nbest(2)` heap returns
        // the other tied alternative (`ab`+`c` = [4, 3]).
        let mut full = Lattice::from("abc", pieces.len() + 1, pieces.len() + 2);
        model.populate_nodes(&mut full);
        let nbests = full.nbest(2);
        assert_eq!(nbests.len(), 2);
        let alt: Vec<usize> = nbests[1].iter().map(|node| node.id).collect();
        assert_eq!(alt, [4, 3]);
    }

    #[test]
    fn balanced_chunks_cover_in_order_without_empty_chunks() {
        let owned: Vec<String> = (0..100)
            .map(|i| "x".repeat(if i % 10 == 0 { 50 } else { i % 7 + 1 }))
            .collect();
        let borrowed: Vec<BorrowedSentence> = owned.iter().map(|s| (s.as_str(), 1)).collect();
        for parts in [1, 3, 16, 1000] {
            let chunks = UnigramTrainer::balanced_chunks(&borrowed, parts);
            assert!(chunks.len() <= parts.min(borrowed.len()));
            assert!(chunks.iter().all(|c| !c.is_empty()));
            let joined: Vec<BorrowedSentence> =
                chunks.iter().flat_map(|c| c.iter().copied()).collect();
            assert_eq!(joined, borrowed);
        }
        // Skewed lengths still balance by bytes, not counts: the single
        // long sentence forms its own chunk instead of dragging counts.
        let skewed: Vec<String> = vec!["a".repeat(100), "b".to_string(), "c".to_string()];
        let skewed_b: Vec<BorrowedSentence> = skewed.iter().map(|s| (s.as_str(), 1)).collect();
        let chunks = UnigramTrainer::balanced_chunks(&skewed_b, 3);
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0].len(), 1);
        // Near-equal lengths can miss the first byte threshold just barely
        // (33 of 100 bytes where a third is 33.33); the split is then
        // forced while enough sentences remain for the required chunks.
        let near_equal: Vec<String> = [33, 33, 34].iter().map(|&n| "x".repeat(n)).collect();
        let near_equal_b: Vec<BorrowedSentence> =
            near_equal.iter().map(|s| (s.as_str(), 1)).collect();
        let chunks = UnigramTrainer::balanced_chunks(&near_equal_b, 3);
        assert_eq!(chunks.len(), 3);
        assert!(chunks.iter().all(|c| c.len() == 1));
        assert!(UnigramTrainer::balanced_chunks(&[], 4).is_empty());
        assert!(UnigramTrainer::balanced_chunks(&borrowed, 0).is_empty());
    }

    fn split_borrowed(s: &str) -> Result<Vec<Cow<'_, str>>> {
        Ok(s.split_whitespace().map(Cow::Borrowed).collect())
    }

    #[test]
    fn feed_borrowed_and_parallel_count_borrowed_tokens() {
        let split = split_borrowed;
        let mut trainer = UnigramTrainer::builder()
            .show_progress(false)
            .build()
            .unwrap();
        trainer
            .feed_borrowed(["the cat", "the dog"].iter().copied(), split)
            .unwrap();
        assert_eq!(trainer.words.get("the"), Some(&2));
        assert_eq!(trainer.words.get("cat"), Some(&1));
        assert_eq!(trainer.words.get("dog"), Some(&1));

        trainer.feed_parallel(vec!["a b", "a"], split).unwrap();
        assert_eq!(trainer.words.len(), 2);
        assert_eq!(trainer.words.get("a"), Some(&2));
    }

    #[test]
    fn build_owned_moves_words() {
        let words: AHashMap<String, u32> = [("x".to_string(), 3)].into_iter().collect();
        let expected = words.clone();
        let mut builder = UnigramTrainerBuilder::default();
        builder.words(words);
        let trainer = builder.build_owned().unwrap();
        assert_eq!(trainer.words, expected);
    }

    #[test]
    fn test_to_log_prob() {
        let mut a = vec![("".to_string(), 1.0), ("".to_string(), 2.0)];
        to_log_prob(&mut a);
        let scores = a.iter().map(|(_, score)| *score).collect::<Vec<_>>();
        // ln(1) - ln(3)
        assert_approx_eq!(scores[0], -1.098, 0.01);
        // ln(2) - ln(3)
        assert_approx_eq!(scores[1], -0.405, 0.01);
    }
}
