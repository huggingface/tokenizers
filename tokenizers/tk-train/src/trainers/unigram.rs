use crate::Trainer;
use crate::progress::{ProgressBar, ProgressStyle};
use ahash::{AHashMap, AHashSet};
use log::debug;
use serde::{Deserialize, Serialize};
use std::cmp::Reverse;
use std::convert::Infallible;
use std::convert::TryInto;
use tk_encode::Result;
use tk_encode::models::unigram::{lattice::Lattice, model::Unigram};
use tk_encode::utils::parallelism::*;
use tk_encode::vocab::bucket_added_vocabulary::AddedToken;

// A token and a score
type SentencePiece = (String, f64);

// A full sentence or word + it's count within the dataset
type Sentence = (String, u64);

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
    words: AHashMap<String, u64>,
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
    words: Option<AHashMap<String, u64>>,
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

    pub fn words(&mut self, words: AHashMap<String, u64>) -> &mut Self {
        self.words = Some(words);
        self
    }

    pub fn build(&self) -> std::result::Result<UnigramTrainer, Infallible> {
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
            words: self.words.clone().unwrap_or_default(),
        })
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
        let mut inserted: AHashSet<String> = AHashSet::new();

        // We don't want to include the <UNK> that was used to train
        inserted.insert("<UNK>".into());

        let existing_pieces: AHashMap<String, f64> = model.iter().cloned().collect();
        let mut required_chars: Vec<_> = required_chars.into_iter().collect();
        required_chars.sort();
        for c in required_chars {
            if let Some(t) = existing_pieces.get(&c) {
                inserted.insert(c.clone());
                pieces.push((c, *t));
            } else {
                let score = model.min_score + min_score_penalty;

                inserted.insert(c.clone());
                pieces.push((c, score));
                min_score_penalty += min_score_penalty_delta;
            }
        }

        let (unk_id, need_add_unk) = if let Some(ref unk) = self.unk_token {
            let unk_id = self
                .special_tokens
                .iter()
                .enumerate()
                .find_map(|(i, t)| if t.content == *unk { Some(i) } else { None });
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
        for (token, score) in model.iter() {
            if inserted.contains::<str>(token) {
                continue;
            }
            inserted.insert(token.to_string());
            pieces.push((token.to_string(), if score.is_nan() { 0.0 } else { *score }));

            if pieces.len() == vocab_size_without_special_tokens {
                break;
            }
        }
        // This is a stable sort: canonical insertion order breaks score ties without changing
        // the intended order of equal-scoring pieces.
        pieces.sort_by(|(_, score_a), (_, score_b)| score_b.partial_cmp(score_a).unwrap());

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

    fn required_chars(&self, word_counts: &[Sentence]) -> AHashSet<String> {
        // `char` is at most U+10FFFF, so a bitmap dedupes the corpus in one pass instead of
        // allocating a `String` per character occurrence.
        let mut seen = vec![false; char::MAX as usize + 1];
        for (sentence, _count) in word_counts {
            for c in sentence.chars() {
                seen[c as usize] = true;
            }
        }
        for c in &self.initial_alphabet {
            seen[*c as usize] = true;
        }
        seen.iter()
            .enumerate()
            .filter(|&(_, present)| *present)
            .map(|(code, _)| char::from_u32(code as u32).expect("a char code point"))
            .map(|c| c.to_string())
            .collect()
    }
    fn make_seed_sentence_pieces(
        &self,
        sentences: &[Sentence],
        _progress: &Option<ProgressBar>,
    ) -> Vec<SentencePiece> {
        // Put all sentences in a string, separated by \0
        let total: usize = sentences.iter().map(|(s, _)| s.len()).sum::<usize>() + sentences.len();
        let mut flat_string = String::with_capacity(total);
        let mut all_chars = vec![0u64; char::MAX as usize + 1];
        let c_sentence_boundary = '\0';
        for (string, n) in sentences {
            if string.is_empty() {
                continue;
            }
            flat_string.push_str(string);
            // XXX
            // Comment suggests we add sentence boundary, but it seems to be missing from actual
            // code in spm.
            flat_string.push(c_sentence_boundary);
            for c in string.chars() {
                if c != c_sentence_boundary {
                    all_chars[c as usize] += n;
                }
            }
        }
        #[cfg(feature = "esaxx_fast")]
        let suffix = esaxx_rs::suffix(&flat_string).unwrap();
        #[cfg(not(feature = "esaxx_fast"))]
        let suffix = esaxx_rs::suffix_rs(&flat_string).unwrap();

        //  Basic chars need to be in sentence pieces.
        let mut seed_sentencepieces: Vec<SentencePiece> = vec![];

        let mut sall_chars: Vec<_> = all_chars
            .iter()
            .enumerate()
            .filter(|&(_, count)| *count > 0)
            .map(|(code, count)| (*count, char::from_u32(code as u32).unwrap()))
            .collect();
        // Reversed order
        sall_chars.sort_by_key(|&(count, character)| (Reverse(count), character));
        let mut substr_index: Vec<_> = suffix
            .iter()
            .filter_map(|(string, freq)| {
                if string.len() <= 1 {
                    return None;
                }
                if string.contains(&c_sentence_boundary) {
                    return None;
                }
                if !self.is_valid_sentencepiece(string) {
                    return None;
                }
                let score = freq * string.len() as u32;
                // if let Some(p) = &progress {
                //     p.inc(1);
                // }
                Some((score, string))
            })
            .collect();

        // Fill seed_sentencepieces
        for (count, character) in sall_chars {
            seed_sentencepieces.push((character.to_string(), count as f64));
        }

        // sort by decreasing score
        substr_index.sort_by_key(|&a| std::cmp::Reverse(a));
        for (score, char_string) in substr_index {
            // Just in case
            assert!(self.is_valid_sentencepiece(char_string));
            let string: String = char_string.iter().collect();
            seed_sentencepieces.push((string, score.into()));
            if seed_sentencepieces.len() >= self.seed_size {
                break;
            }
        }
        to_log_prob(&mut seed_sentencepieces);
        seed_sentencepieces
    }
    fn prune_sentence_pieces(
        &self,
        model: &Unigram,
        pieces: &[SentencePiece],
        sentences: &[Sentence],
    ) -> Vec<SentencePiece> {
        let mut always_keep = vec![true; pieces.len()];
        let mut alternatives: Vec<Option<Vec<usize>>> = vec![None; pieces.len()];

        let bos_id = pieces.len() + 1;
        let eos_id = pieces.len() + 2;

        // First, segments the current sentencepieces to know
        // how each sentencepiece is resegmented if this sentencepiece is removed
        // from the vocabulary.
        // To do so, we take the second best segmentation of sentencepiece[i].
        // alternatives[i] stores the sequence of second best sentencepieces.
        // Reuse a single lattice across vocabulary pieces.
        let mut lattice = Lattice::from("", bos_id, eos_id);
        for (id, (token, _score)) in pieces.iter().enumerate() {
            // Always keep unk.
            if id == 0 {
                always_keep[id] = false;
                continue;
            }
            lattice.set_sentence(token);
            model.populate_nodes(&mut lattice);

            let nbests = lattice.nbest(2);
            if nbests.len() == 1 {
                always_keep[id] = true;
            } else if nbests[0].len() >= 2 {
                always_keep[id] = false;
            } else if nbests[0].len() == 1 {
                always_keep[id] = true;
                for node in &nbests[1] {
                    let alt_id = node.id;
                    alternatives[id].get_or_insert_with(Vec::new).push(alt_id);
                }
            }
        }

        // Second, segments all sentences to compute likelihood
        // with a unigram language model.
        let chunk_size = std::cmp::max(sentences.len() / current_num_threads(), 1);
        let collected: (f64, Vec<f64>) = sentences
            .maybe_par_chunks(chunk_size)
            .map(|sentence_count_chunk| {
                let mut vsum = 0.0;
                let mut freq: Vec<f64> = vec![0.0; pieces.len()];
                let mut lattice = Lattice::from(sentence_count_chunk[0].0.as_str(), bos_id, eos_id);
                let mut viterbi_ids = Vec::new();

                for (sentence, count) in sentence_count_chunk {
                    lattice.set_sentence(sentence);
                    model.populate_nodes(&mut lattice);
                    vsum += *count as f64;
                    lattice.viterbi_token_ids(&mut viterbi_ids);
                    for &id in &viterbi_ids {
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

        let (vsum, freq) = collected;

        let sum: f64 = freq.iter().sum();
        let logsum = sum.ln();
        let mut candidates: Vec<(usize, f64)> = vec![];
        let mut new_pieces: Vec<SentencePiece> = Vec::with_capacity(self.vocab_size as usize);
        new_pieces.push(pieces[0].clone());

        // Finally, computes how likely the LM likelihood is reduced if
        // the sentencepiece[i] is removed from the vocabulary.
        // Since the exact computation of loss is difficult, we compute the
        // loss approximately by assuming that all sentencepiece[i] in the sentences
        // are replaced with alternatives[i] when sentencepiece[i] is removed.
        for (id, (token, score)) in pieces.iter().enumerate() {
            if id == 0 {
                continue;
            }
            if freq[id] == 0.0 && !always_keep[id] {
                // not found in Viterbi path. Can remove this entry safely.
                continue;
            } else if alternatives[id].as_ref().is_none_or(|v| v.is_empty()) {
                // no alternatives. Keeps this entry.
                new_pieces.push((token.to_string(), *score));
            } else {
                let mut f = freq[id]; // the frequency of pieces[i].
                // TODO: Temporary hack to avoid Nans.
                if f == 0.0 || f.is_nan() {
                    // new_pieces.push((token.to_string(), *score));
                    continue;
                }
                f /= vsum; // normalizes by all sentence frequency.
                let logprob_sp = freq[id].ln() - logsum;

                // After removing the sentencepiece[i], its frequency freq[i] is
                // re-assigned to alternatives.
                // new_sum = current_sum - freq[i] + freq[i] * alternatives.size()
                //         = current_sum + freq[i] (alternatives - 1)

                let logsum_alt = (sum + freq[id] * (alternatives[id].as_ref().unwrap().len() as f64 - 1.0)).ln();

                // The frequencies of alternatives are increased by freq[i].
                let mut logprob_alt = 0.0;
                for n in alternatives[id].as_ref().unwrap() {
                    logprob_alt += (freq[*n] + freq[id]).ln() - logsum_alt;
                }

                // loss: the diff of likelihood after removing the sentencepieces[i].
                let loss = f * (logprob_sp - logprob_alt);
                if loss.is_nan() {
                    panic!("");
                }

                candidates.push((id, loss));
            }
        }
        let desired_vocab_size: usize = (self.vocab_size as usize * 11) / 10; // * 1.1
        let pruned_size: usize = ((pieces.len() as f64) * self.shrinking_factor) as usize;
        let pruned_size = desired_vocab_size.max(pruned_size);

        candidates.sort_by(|(id_a, score_a), (id_b, score_b)| {
            score_b
                .partial_cmp(score_a)
                .unwrap()
                .then_with(|| id_a.cmp(id_b))
        });
        for (id, _score) in candidates {
            if new_pieces.len() == pruned_size {
                break;
            }
            new_pieces.push(pieces[id].clone());
        }

        new_pieces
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

    fn run_e_step(&self, model: &Unigram, sentences: &[Sentence]) -> (f64, u64, Vec<f64>) {
        let all_sentence_freq: u64 = sentences.iter().map(|(_a, b)| *b).sum();

        let chunk_size = std::cmp::max(sentences.len() / current_num_threads(), 1);
        let collected: (f64, u64, Vec<f64>) = sentences
            .maybe_par_chunks(chunk_size)
            .map(|sentences_chunk| {
                let mut expected: Vec<f64> = vec![0.0; model.len()];
                let mut objs: f64 = 0.0;
                let mut ntokens: u64 = 0;
                let mut lattice =
                    Lattice::from(sentences_chunk[0].0.as_str(), model.bos_id, model.eos_id);

                for (string, freq) in sentences_chunk {
                    lattice.set_sentence(string);
                    model.populate_nodes(&mut lattice);

                    let z: f64 = lattice.populate_marginal(*freq as f64, &mut expected);
                    if z.is_nan() {
                        panic!("likelihood is NAN. Input sentence may be too long.");
                    }
                    if log::log_enabled!(log::Level::Debug) {
                        let mut ids = Vec::new();
                        lattice.viterbi_token_ids(&mut ids);
                        ntokens += ids.len() as u64;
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
    fn run_m_step(&self, pieces: &[SentencePiece], expected: &[f64]) -> Vec<SentencePiece> {
        if pieces.len() != expected.len() {
            panic!(
                "Those two iterators are supposed to be the same length ({} vs {})",
                pieces.len(),
                expected.len()
            );
        }
        let mut new_pieces: Vec<SentencePiece> =
            Vec::with_capacity(self.vocab_size.try_into().unwrap());

        let mut sum = 0.0;
        let expected_frequency_threshold = 0.5;

        for (i, (freq, (piece, _score))) in expected.iter().zip(pieces).enumerate() {
            // Always keep unk.
            if i == 0 {
                new_pieces.push((piece.clone(), f64::NAN));
                continue;
            }
            if *freq < expected_frequency_threshold {
                continue;
            }
            new_pieces.push((piece.clone(), *freq));
            sum += freq;
        }
        // // Here we do not use the original EM, but use the
        // // Bayesianified/DPified EM algorithm.
        // // https://cs.stanford.edu/~pliang/papers/tutorial-acl2007-talk.pdf
        // // This modification will act as a sparse prior.
        let logsum = digamma(sum);
        let new_pieces: Vec<_> = new_pieces
            .into_iter()
            .map(|(s, c)| (s, digamma(c) - logsum))
            .collect();
        new_pieces
    }
    pub fn do_train(
        &self,
        mut sentences: Vec<Sentence>,
        model: &mut Unigram,
    ) -> Result<Vec<AddedToken>> {
        sentences.sort_by(|(sentence_a, count_a), (sentence_b, count_b)| {
            sentence_a
                .cmp(sentence_b)
                .then_with(|| count_a.cmp(count_b))
        });

        let progress = self.setup_progress();
        //
        // 1. Compute frequent substrings
        // TODO Should be able to upgrade to u64 when needed
        self.update_progress(&progress, sentences.len(), "Suffix array seeds");
        let mut pieces: Vec<SentencePiece> =
            Vec::with_capacity(self.vocab_size.try_into().unwrap());

        // We use a UNK token when training, whatever the `self.unk_token`
        pieces.push(("<UNK>".into(), f64::NAN));
        pieces.extend(self.make_seed_sentence_pieces(&sentences, &progress));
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
        let required_chars = self.required_chars(&sentences);
        if required_chars.len() as u32 > self.vocab_size {
            return Err(Box::new(UnigramTrainerError::VocabularyTooSmall));
        }
        let mut new_model = Unigram::from(pieces.clone(), Some(0), false)?;
        loop {
            // Sub-EM iteration.
            for _iter in 0..self.n_sub_iterations {
                // Executes E step
                let (_objective, _num_tokens, expected) = self.run_e_step(&new_model, &sentences);

                // Executes M step.
                pieces = self.run_m_step(&pieces, &expected);
                new_model = Unigram::from(pieces.clone(), Some(0), false)?;

                // Useful comment for checking compatibility with spm
                debug!(
                    "Em iter={} size={} obj={} num_tokens={} num_tokens/piece={}",
                    _iter,
                    new_model.len(),
                    _objective,
                    _num_tokens,
                    _num_tokens as f64 / new_model.len() as f64
                );
                if let Some(p) = &progress {
                    p.inc(1);
                }
            } // end of Sub EM iteration

            // Stops the iteration when the size of sentences reaches to the
            // desired symbol size.
            if pieces.len() <= desired_vocab_size {
                break;
            }

            // Prunes pieces.
            pieces = self.prune_sentence_pieces(&new_model, &pieces, &sentences);
            new_model = Unigram::from(pieces.clone(), Some(0), false)?;
        }
        self.finalize_progress(&progress, expected_updates);

        // Finally, adjusts the size of sentencepices to be |vocab_size|.
        *model = self.finalize(new_model, required_chars)?;

        Ok(self.special_tokens.clone())
    }
}

impl Trainer for UnigramTrainer {
    type Model = Unigram;

    /// Train a Unigram model
    fn train(&self, model: &mut Unigram) -> Result<Vec<AddedToken>> {
        let sentences: Vec<_> = self.words.iter().map(|(s, i)| (s.to_owned(), *i)).collect();
        self.do_train(sentences, model)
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
        let words: Result<AHashMap<String, u64>> = iterator
            .maybe_par_bridge()
            .map(|sequence| {
                let words = process(sequence.as_ref())?;
                let mut map = AHashMap::new();
                for word in words {
                    *map.entry(word).or_default() += 1;
                }
                Ok(map)
            })
            .reduce(
                || Ok(AHashMap::new()),
                |acc, ws| {
                    let mut acc = acc?;
                    for (k, v) in ws? {
                        *acc.entry(k).or_default() += v;
                    }
                    Ok(acc)
                },
            );

        self.words = words?;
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

        let sentences = vec![
            ("This is a".to_string(), 1),
            ("こんにちは友達".to_string(), 1),
        ];

        let required_chars = trainer.required_chars(&sentences);
        assert_eq!(required_chars.len(), 13);

        let progress = None;
        let table = trainer.make_seed_sentence_pieces(&sentences, &progress);

        let target_strings = vec![
            " ", "i", "s", "T", "a", "h", "こ", "ち", "に", "は", "ん", "友", "達", "is ", "s ",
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
    fn test_initial_alphabet() {
        let trainer = UnigramTrainerBuilder::default()
            .show_progress(false)
            .initial_alphabet(AHashSet::from_iter(vec!['a', 'b', 'c', 'd', 'e', 'f']))
            .build()
            .unwrap();

        let sentences = vec![("こんにちは友達".to_string(), 1)];
        let required_chars = trainer.required_chars(&sentences);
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

        let mut pieces = unigram.iter();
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

        let mut pieces = unigram.iter();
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

        let mut pieces = unigram.iter();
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

        let mut pieces = unigram.iter();
        assert_eq!(pieces.next(), Some(&("[SEP]".into(), 0.0)));
        assert_eq!(pieces.next(), Some(&("[CLS]".into(), 0.0)));
    }

    #[test]
    fn training_matches_the_pre_optimization_trainer_bit_for_bit() {
        let trainer = UnigramTrainerBuilder::default()
            .show_progress(false)
            .vocab_size(10)
            .n_sub_iterations(2)
            .shrinking_factor(0.75)
            .max_piece_length(16)
            .seed_size(1_000_000)
            .build()
            .unwrap();
        let mut model = Unigram::default();
        trainer
            .do_train(
                vec![("abababab abababab abababab".to_string(), 40)],
                &mut model,
            )
            .unwrap();

        let mut actual: Vec<(String, u64)> = model
            .iter()
            .map(|(piece, score)| (piece.clone(), score.to_bits()))
            .collect();
        actual.sort_by(|a, b| a.0.cmp(&b.0));

        let expected: Vec<(String, u64)> = [
            (" ", 0xc017d0dd0c5bd1be),
            (" abababab", 0xbff0000f02450720),
            ("a", 0xbff46f3381142160),
            ("ab", 0xc0194ca0e0016eea),
            ("ababab abababab", 0xc012fed65f9aeb5c),
            ("abababab", 0xc00929c872c85503),
            ("b", 0xc01379d373689428),
            ("bababab abababab", 0xbff55ea738c00414),
        ]
        .iter()
        .map(|(piece, bits)| ((*piece).to_string(), *bits))
        .collect();
        assert_eq!(actual, expected);
    }

    #[test]
    fn training_preserves_token_probabilities_for_dump_corpus() {
        let templates = ["the quick brown fox jumps over the lazy dog"];
        let corpus: Vec<String> = (0..5_000usize)
            .map(|index| format!("{} sample{:08}", templates[index % templates.len()], index))
            .collect();
        let mut trainer = UnigramTrainer::builder()
            .show_progress(false)
            .vocab_size(256)
            .n_sub_iterations(2)
            .seed_size(50_000)
            .build()
            .unwrap();
        trainer
            .feed(corpus.iter().map(String::as_str), |sentence| {
                Ok(vec![sentence.to_owned()])
            })
            .unwrap();
        let mut model = Unigram::default();
        trainer.train(&mut model).unwrap();

        // Golden token probabilities (bit-exact) for this corpus, used to catch
        // regressions in optimized training paths.
        let expected: Vec<(String, u64)> = vec![
        (" ".to_string(), 13834694920946266472u64),
        ("0".to_string(), 13841779599036102871u64),
        ("00".to_string(), 13843278461317164080u64),
        ("01".to_string(), 13843277109706782975u64),
        ("02".to_string(), 13843277109781433352u64),
        ("03".to_string(), 13843277109833694268u64),
        ("04".to_string(), 13843274963836907469u64),
        ("05".to_string(), 13843022941862051463u64),
        ("055".to_string(), 13845343202983068528u64),
        ("056".to_string(), 13845343202983056004u64),
        ("057".to_string(), 13845343202983047654u64),
        ("058".to_string(), 13845343202983047654u64),
        ("059".to_string(), 13845343203024198492u64),
        ("06".to_string(), 13843022941862052055u64),
        ("065".to_string(), 13845343202983068528u64),
        ("066".to_string(), 13845343202983056003u64),
        ("067".to_string(), 13845343205072696158u64),
        ("068".to_string(), 13845343205072696158u64),
        ("069".to_string(), 13845343205111407566u64),
        ("07".to_string(), 13843022941862052458u64),
        ("075".to_string(), 13845343205072715856u64),
        ("076".to_string(), 13845343205072703389u64),
        ("077".to_string(), 13845343205072695083u64),
        ("078".to_string(), 13845343205072695083u64),
        ("079".to_string(), 13845343205111406489u64),
        ("08".to_string(), 13843022941862052460u64),
        ("085".to_string(), 13845343205072715856u64),
        ("086".to_string(), 13845343205072703389u64),
        ("087".to_string(), 13845343205072695083u64),
        ("088".to_string(), 13845343205072695083u64),
        ("089".to_string(), 13845343205111406489u64),
        ("09".to_string(), 13843022941862057822u64),
        ("095".to_string(), 13845343205066117139u64),
        ("096".to_string(), 13845343205066104673u64),
        ("097".to_string(), 13845343205066096360u64),
        ("098".to_string(), 13845343205066096360u64),
        ("099".to_string(), 13845343205104822717u64),
        ("1".to_string(), 13841911959174129158u64),
        ("10".to_string(), 13843280614766646987u64),
        ("11".to_string(), 13843278177599233760u64),
        ("12".to_string(), 13843278177672572717u64),
        ("13".to_string(), 13843278177739389492u64),
        ("14".to_string(), 13843274544003715058u64),
        ("15".to_string(), 13843022941866167300u64),
        ("155".to_string(), 13845342096101581526u64),
        ("156".to_string(), 13845342096101569134u64),
        ("157".to_string(), 13845342096101560874u64),
        ("158".to_string(), 13845342096101560874u64),
        ("159".to_string(), 13845342096141652135u64),
        ("16".to_string(), 13843022941866172809u64),
        ("165".to_string(), 13845342096101581526u64),
        ("166".to_string(), 13845342096101569134u64),
        ("167".to_string(), 13845342064634236316u64),
        ("168".to_string(), 13845342064634236316u64),
        ("169".to_string(), 13845342064673194991u64),
        ("17".to_string(), 13843022941866176482u64),
        ("175".to_string(), 13845342064634255888u64),
        ("176".to_string(), 13845342064634243502u64),
        ("177".to_string(), 13845342064634235245u64),
        ("178".to_string(), 13845342064634235245u64),
        ("179".to_string(), 13845342064673193924u64),
        ("18".to_string(), 13843022941866176482u64),
        ("185".to_string(), 13845342064634255888u64),
        ("186".to_string(), 13845342064634243502u64),
        ("187".to_string(), 13845342064634235245u64),
        ("188".to_string(), 13845342064634235245u64),
        ("189".to_string(), 13845342064673193924u64),
        ("19".to_string(), 13843022941863844201u64),
        ("194".to_string(), 13845467976292207983u64),
        ("195".to_string(), 13845342064628518681u64),
        ("196".to_string(), 13845342064628506296u64),
        ("197".to_string(), 13845342064628498038u64),
        ("198".to_string(), 13845342064628498038u64),
        ("199".to_string(), 13845342064667466783u64),
        ("2".to_string(), 13841911959159712598u64),
        ("20".to_string(), 13843280614772429454u64),
        ("21".to_string(), 13843278177604934209u64),
        ("22".to_string(), 13843278177678273224u64),
        ("23".to_string(), 13843278177745089972u64),
        ("24".to_string(), 13843274544009339866u64),
        ("25".to_string(), 13843022941863835567u64),
        ("254".to_string(), 13845467976292203076u64),
        ("255".to_string(), 13845342095965328473u64),
        ("256".to_string(), 13845342095965316083u64),
        ("257".to_string(), 13845342095965307821u64),
        ("258".to_string(), 13845342095965307821u64),
        ("259".to_string(), 13845342096005395996u64),
        ("26".to_string(), 13843022941863841075u64),
        ("264".to_string(), 13845467976292201257u64),
        ("265".to_string(), 13845342095965328473u64),
        ("266".to_string(), 13845342095965316083u64),
        ("267".to_string(), 13845342064497346486u64),
        ("268".to_string(), 13845342064497346486u64),
        ("269".to_string(), 13845342064536302023u64),
        ("27".to_string(), 13843022941863844748u64),
        ("274".to_string(), 13845467976292200045u64),
        ("275".to_string(), 13845342064497366050u64),
        ("276".to_string(), 13845342064497353671u64),
        ("277".to_string(), 13845342064497345413u64),
        ("278".to_string(), 13845342064497345413u64),
        ("279".to_string(), 13845342064536300956u64),
        ("28".to_string(), 13843022941863844748u64),
        ("284".to_string(), 13845467976292200045u64),
        ("285".to_string(), 13845342064497366050u64),
        ("286".to_string(), 13845342064497353671u64),
        ("287".to_string(), 13845342064497345413u64),
        ("288".to_string(), 13845342064497345413u64),
        ("289".to_string(), 13845342064536300956u64),
        ("29".to_string(), 13843022941863846701u64),
        ("294".to_string(), 13845467976292170330u64),
        ("295".to_string(), 13845342064490660040u64),
        ("296".to_string(), 13845342064490647657u64),
        ("297".to_string(), 13845342064490639404u64),
        ("298".to_string(), 13845342064490639404u64),
        ("299".to_string(), 13845342064529610300u64),
        ("3".to_string(), 13841911959059846797u64),
        ("30".to_string(), 13843280614828126493u64),
        ("31".to_string(), 13843278177658408856u64),
        ("32".to_string(), 13843278177732416123u64),
        ("33".to_string(), 13843278177799233261u64),
        ("34".to_string(), 13843274544061547161u64),
        ("35".to_string(), 13843022941863835717u64),
        ("354".to_string(), 13845467976292200680u64),
        ("355".to_string(), 13845342095956088113u64),
        ("356".to_string(), 13845342095956075722u64),
        ("357".to_string(), 13845342095956067460u64),
        ("358".to_string(), 13845342095956067460u64),
        ("359".to_string(), 13845342095996156040u64),
        ("36".to_string(), 13843153515066075681u64),
        ("364".to_string(), 13845458721577493232u64),
        ("365".to_string(), 13845342095942771388u64),
        ("366".to_string(), 13845342095942758350u64),
        ("367".to_string(), 13845342064474575234u64),
        ("368".to_string(), 13845342064474575234u64),
        ("369".to_string(), 13845342064513531174u64),
        ("37".to_string(), 13843153515066080517u64),
        ("374".to_string(), 13845458721577491859u64),
        ("375".to_string(), 13845342064474595886u64),
        ("376".to_string(), 13845342064474582851u64),
        ("377".to_string(), 13845342064474574170u64),
        ("378".to_string(), 13845342064474574170u64),
        ("379".to_string(), 13845342064513530109u64),
        ("38".to_string(), 13843153515066080517u64),
        ("384".to_string(), 13845458721577491859u64),
        ("385".to_string(), 13845342064474595886u64),
        ("386".to_string(), 13845342064474582851u64),
        ("387".to_string(), 13845342064474574170u64),
        ("388".to_string(), 13845342064474574170u64),
        ("389".to_string(), 13845342064513530109u64),
        ("39".to_string(), 13843153515066092413u64),
        ("394".to_string(), 13845458721577457977u64),
        ("395".to_string(), 13845342064467889783u64),
        ("396".to_string(), 13845342064467876758u64),
        ("397".to_string(), 13845342064467868066u64),
        ("398".to_string(), 13845342064467868066u64),
        ("399".to_string(), 13845342064506839370u64),
        ("4".to_string(), 13842191473637325948u64),
        ("40".to_string(), 13843285487731679038u64),
        ("41".to_string(), 13843281123266053503u64),
        ("42".to_string(), 13843281123339723225u64),
        ("43".to_string(), 13843281123430056539u64),
        ("44".to_string(), 13843274959345954138u64),
        ("45".to_string(), 13843153515072983770u64),
        ("454".to_string(), 13845458721576740881u64),
        ("455".to_string(), 13845340413739453645u64),
        ("456".to_string(), 13845340413739440738u64),
        ("457".to_string(), 13845340413739432133u64),
        ("458".to_string(), 13845340413739432133u64),
        ("459".to_string(), 13845340413778873823u64),
        ("46".to_string(), 13843153515072991040u64),
        ("464".to_string(), 13845458721576738823u64),
        ("465".to_string(), 13845340413739453645u64),
        ("466".to_string(), 13845340413739440738u64),
        ("467".to_string(), 13845340382783656584u64),
        ("468".to_string(), 13845340382783656584u64),
        ("469".to_string(), 13845340382821984374u64),
        ("47".to_string(), 13843153515072995888u64),
        ("474".to_string(), 13845458721576737449u64),
        ("475".to_string(), 13845340382783677031u64),
        ("476".to_string(), 13845340382783664130u64),
        ("477".to_string(), 13845340382783655535u64),
        ("478".to_string(), 13845340382783655535u64),
        ("479".to_string(), 13845340382821983315u64),
        ("48".to_string(), 13843153515072995888u64),
        ("484".to_string(), 13845458721576737449u64),
        ("485".to_string(), 13845340382783677031u64),
        ("486".to_string(), 13845340382783664130u64),
        ("487".to_string(), 13845340382783655535u64),
        ("488".to_string(), 13845340382783655535u64),
        ("489".to_string(), 13845340382821983315u64),
        ("49".to_string(), 13843153515073007795u64),
        ("494".to_string(), 13845458721576703502u64),
        ("495".to_string(), 13845340382777081812u64),
        ("496".to_string(), 13845340382777068911u64),
        ("497".to_string(), 13845340382777060316u64),
        ("498".to_string(), 13845340382777060316u64),
        ("499".to_string(), 13845340382815403214u64),
        ("5".to_string(), 13845467976292207983u64),
        ("55".to_string(), 13844232893510528362u64),
        ("56".to_string(), 13844232893510533246u64),
        ("57".to_string(), 13844232893510536500u64),
        ("58".to_string(), 13844232893510536500u64),
        ("59".to_string(), 13844232893482497092u64),
        ("6".to_string(), 13845467919997212641u64),
        ("65".to_string(), 13844232893510450543u64),
        ("66".to_string(), 13844232893510455425u64),
        ("67".to_string(), 13844232910729492148u64),
        ("68".to_string(), 13844232910729492148u64),
        ("69".to_string(), 13844232910702420704u64),
        ("7".to_string(), 13845467863702217299u64),
        ("75".to_string(), 13844232910729486725u64),
        ("76".to_string(), 13844232910729491596u64),
        ("77".to_string(), 13844232910729494842u64),
        ("78".to_string(), 13844232910729494842u64),
        ("79".to_string(), 13844232910702423400u64),
        ("8".to_string(), 13845467807407221957u64),
        ("85".to_string(), 13844232910729486725u64),
        ("86".to_string(), 13844232910729491596u64),
        ("87".to_string(), 13844232910729494842u64),
        ("88".to_string(), 13844232910729494842u64),
        ("89".to_string(), 13844232910702423400u64),
        ("9".to_string(), 13845467751112226614u64),
        ("95".to_string(), 13844232910734002156u64),
        ("96".to_string(), 13844232910734007026u64),
        ("97".to_string(), 13844232910734010273u64),
        ("98".to_string(), 13844232910734010273u64),
        ("99".to_string(), 13844232910706928939u64),
        ("a".to_string(), 13838500800256763020u64),
        ("b".to_string(), 13838500800256763024u64),
        ("c".to_string(), 13838500800256763016u64),
        ("d".to_string(), 13845467694817231272u64),
        ("e".to_string(), 13838500800256763024u64),
        ("f".to_string(), 13838500800256763036u64),
        ("g".to_string(), 13845467638522235930u64),
        ("h".to_string(), 13845467582227240588u64),
        ("i".to_string(), 13838500800256763012u64),
        ("j".to_string(), 13838500800256763068u64),
        ("k".to_string(), 13838500800256763020u64),
        ("l".to_string(), 13838500800256763024u64),
        ("m".to_string(), 13845467525932245246u64),
        ("mp".to_string(), 13838500800256763048u64),
        ("n".to_string(), 13838500800256763028u64),
        ("o".to_string(), 13836026795183168276u64),
        ("p".to_string(), 13845467469637249904u64),
        ("q".to_string(), 13838500800256763012u64),
        ("r".to_string(), 13836939858969101500u64),
        ("s".to_string(), 13838500800256763048u64),
        ("t".to_string(), 13845467413342254562u64),
        ("the ".to_string(), 13836939858969101496u64),
        ("u".to_string(), 13836939858969101500u64),
        ("v".to_string(), 13838500800256763028u64),
        ("w".to_string(), 13838500800256763024u64),
        ("x".to_string(), 13838500800256763068u64),
        ("y".to_string(), 13845467357047259220u64),
        ("y dog sample0000".to_string(), 13838500800256763020u64),
        ("z".to_string(), 13838500800256763020u64),

        ];
        let mut actual: Vec<(String, u64)> = model
            .vocab()
            .iter()
            .map(|(piece, score)| (piece.clone(), score.to_bits()))
            .collect();
        actual.sort_by(|a, b| a.0.cmp(&b.0));
        assert_eq!(actual, expected);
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

    #[test]
    fn train_is_deterministic_for_different_word_orders() {
        let words = [
            ("the quick brown fox".to_string(), 8u64),
            ("a tokenizer converts text".to_string(), 5u64),
            ("unicode includes characters".to_string(), 3u64),
            ("common patterns from data".to_string(), 4u64),
        ];
        let train = |words: AHashMap<String, u64>| {
            let trainer = UnigramTrainer::builder()
                .show_progress(false)
                .vocab_size(32)
                .seed_size(10_000)
                .words(AHashMap::from_iter(words))
                .build()
                .unwrap();
            let mut model = Unigram::default();
            trainer.train(&mut model).unwrap();
            model.vocab().to_vec()
        };

        assert_eq!(
            train(AHashMap::from_iter(words.iter().cloned())),
            train(AHashMap::from_iter(words.iter().rev().cloned()))
        );
    }

    #[test]
    fn finalize_preserves_order_for_equal_scores() {
        let model = Unigram::from(
            vec![
                ("z".to_string(), -1.0),
                ("a".to_string(), -1.0),
                ("b".to_string(), -2.0),
            ],
            None,
            false,
        )
        .unwrap();
        let trainer = UnigramTrainer::builder()
            .show_progress(false)
            .build()
            .unwrap();

        let finalized = trainer.finalize(model, AHashSet::new()).unwrap();

        assert_eq!(
            finalized
                .iter()
                .map(|(token, _)| token.as_str())
                .collect::<Vec<_>>(),
            ["z", "a", "b"]
        );
    }
}
