use super::{Pair, WithFirstLastIterator, Word, parity_fast};
use crate::progress::{ProgressBar, ProgressStyle};
use ahash::{AHashMap, AHashSet};
use compact_str::CompactString;
use dary_heap::OctonaryHeap;
use log::{info, warn};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::{HashSet, VecDeque};
use tk_encode::Result;
use tk_encode::models::bpe::{Merges, Vocab};
use tk_encode::vocab::AddedToken;

#[derive(Debug, Eq)]
struct PairMerge {
    pair: Pair,
    count: u64,
    /// String representations for tie-breaking (matches Python's string comparison)
    str_key: (CompactString, CompactString),
}
impl PartialEq for PairMerge {
    fn eq(&self, other: &Self) -> bool {
        self.count == other.count && self.pair == other.pair
    }
}
impl PartialOrd for PairMerge {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for PairMerge {
    fn cmp(&self, other: &Self) -> Ordering {
        if self.count != other.count {
            self.count.cmp(&other.count)
        } else {
            // String-based tie-breaking to match Python's max(stats, key=lambda x: (stats[x][lang], x))
            self.str_key.cmp(&other.str_key)
        }
    }
}

/// Parity selection variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ParityVariant {
    /// At each step, pick the language with the longest total dev-set token length.
    Base,
    /// Use a moving-window mechanism to prevent one language from monopolizing merges.
    Window,
}

/// Per-language length bookkeeping produced before the merge loop by
/// [`ParityBpeTrainer::init_lengths`].
struct LengthState {
    /// Dev-set vocabulary: token-id sequence -> per-language frequency. Used
    /// to recompute lengths after each merge in dev mode. Empty in ratio mode
    /// and in the training-data fallback.
    dev_vocab: AHashMap<Vec<u32>, Vec<i64>>,
    /// Current per-language total token length (from the dev set, or the
    /// training data when no dev set is supplied). Drives Base/Window
    /// selection when not in ratio mode.
    lengths: Vec<i64>,
    /// Ratio mode only: initial per-language training lengths, the baseline
    /// for the compression-rate computation.
    initial_lengths_f64: Vec<f64>,
    /// Ratio mode only: current per-language training lengths as `f64`.
    lengths_f64: Vec<f64>,
}

/// Configuration for the parity-aware BPE trainer.
struct ParityConfig {
    min_frequency: u64,
    num_merges: usize,
    show_progress: bool,
    special_tokens: Vec<AddedToken>,
    limit_alphabet: Option<usize>,
    initial_alphabet: AHashSet<char>,
    continuing_subword_prefix: Option<String>,
    end_of_word_suffix: Option<String>,
    max_token_length: Option<usize>,
    /// How many initial merges use global (concatenated) statistics.
    global_merges: usize,
    /// Parity variant (base or window).
    variant: ParityVariant,
    /// Window size for the moving-window variant.
    window_size: usize,
    /// Alpha parameter for the moving-window variant.
    alpha: f64,
    /// Desired compression ratios per language (alternative to dev set).
    ratio: Option<Vec<f64>>,
    /// If true, subtract unique char count from num_symbols.
    total_symbols: bool,
}

/// A `ParityBpeTrainerBuilder` can be used to create a `ParityBpeTrainer`
/// with a custom configuration.
pub struct ParityBpeTrainerBuilder {
    config: ParityConfig,
}

impl Default for ParityBpeTrainerBuilder {
    fn default() -> Self {
        Self {
            config: ParityConfig {
                min_frequency: 0,
                num_merges: 32000,
                show_progress: true,
                special_tokens: vec![],
                limit_alphabet: None,
                initial_alphabet: AHashSet::new(),
                continuing_subword_prefix: None,
                end_of_word_suffix: None,
                max_token_length: None,
                global_merges: 0,
                variant: ParityVariant::Base,
                window_size: 100,
                alpha: 2.0,
                ratio: None,
                total_symbols: false,
            },
        }
    }
}

impl ParityBpeTrainerBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the minimum frequency a pair must have to produce a merge operation
    #[must_use]
    pub fn min_frequency(mut self, frequency: u64) -> Self {
        self.config.min_frequency = frequency;
        self
    }

    /// Set the number of BPE merge operations to perform
    #[must_use]
    pub fn num_merges(mut self, n: usize) -> Self {
        self.config.num_merges = n;
        self
    }

    /// Set whether to show progress while training
    #[must_use]
    pub fn show_progress(mut self, show: bool) -> Self {
        self.config.show_progress = show;
        self
    }

    /// Set the special tokens that the model should know of
    #[must_use]
    pub fn special_tokens(mut self, tokens: Vec<AddedToken>) -> Self {
        self.config.special_tokens = tokens;
        self
    }

    /// Set the maximum number of initial tokens to keep in the alphabet
    #[must_use]
    pub fn limit_alphabet(mut self, limit: usize) -> Self {
        self.config.limit_alphabet = Some(limit);
        self
    }

    /// Set the initial alphabet to include, even if not in the training data
    #[must_use]
    pub fn initial_alphabet(mut self, alphabet: HashSet<char>) -> Self {
        let mut initial_alphabet = AHashSet::with_capacity(alphabet.len());
        initial_alphabet.extend(alphabet);
        self.config.initial_alphabet = initial_alphabet;
        self
    }

    /// Set an optional prefix for subwords that are not at the beginning of a word
    #[must_use]
    pub fn continuing_subword_prefix(mut self, prefix: String) -> Self {
        self.config.continuing_subword_prefix = Some(prefix);
        self
    }

    /// Set an optional suffix for subwords at the end of a word
    #[must_use]
    pub fn end_of_word_suffix(mut self, suffix: String) -> Self {
        self.config.end_of_word_suffix = Some(suffix);
        self
    }

    /// Set an optional maximum token length to prevent overly long tokens
    #[must_use]
    pub fn max_token_length(mut self, max_token_length: Option<usize>) -> Self {
        self.config.max_token_length = max_token_length;
        self
    }

    /// Set how many initial merges use global (concatenated) statistics
    #[must_use]
    pub fn global_merges(mut self, n: usize) -> Self {
        self.config.global_merges = n;
        self
    }

    /// Set the parity selection variant (`Base` or `Window`)
    #[must_use]
    pub fn variant(mut self, variant: ParityVariant) -> Self {
        self.config.variant = variant;
        self
    }

    /// Set the window size for the moving-window variant
    #[must_use]
    pub fn window_size(mut self, size: usize) -> Self {
        self.config.window_size = size;
        self
    }

    /// Set the alpha parameter for the moving-window variant
    #[must_use]
    pub fn alpha(mut self, alpha: f64) -> Self {
        self.config.alpha = alpha;
        self
    }

    /// Set target compression ratios per language (alternative to dev files)
    #[must_use]
    pub fn ratio(mut self, ratio: Vec<f64>) -> Self {
        self.config.ratio = Some(ratio);
        self
    }

    /// Set whether to subtract unique character count from `num_merges`
    #[must_use]
    pub fn total_symbols(mut self, total: bool) -> Self {
        self.config.total_symbols = total;
        self
    }

    pub fn build(self) -> ParityBpeTrainer {
        ParityBpeTrainer {
            min_frequency: self.config.min_frequency,
            num_merges: self.config.num_merges,
            show_progress: self.config.show_progress,
            special_tokens: self.config.special_tokens,
            limit_alphabet: self.config.limit_alphabet,
            initial_alphabet: self.config.initial_alphabet,
            continuing_subword_prefix: self.config.continuing_subword_prefix,
            end_of_word_suffix: self.config.end_of_word_suffix,
            max_token_length: self.config.max_token_length,
            global_merges: self.config.global_merges,
            variant: self.config.variant,
            window_size: self.config.window_size,
            alpha: self.config.alpha,
            ratio: self.config.ratio,
            total_symbols: self.config.total_symbols,
            language_words: Vec::new(),
            dev_language_words: Vec::new(),
        }
    }
}

/// Parity-aware BPE trainer.
///
/// Unlike the standard BPE trainer which operates on a single corpus,
/// this trainer accepts multiple corpora (one per language) and selects
/// which language to optimize at each merge step, ensuring cross-lingual
/// fairness in tokenization.
///
/// # Reference
///
/// Implements parity-aware BPE as introduced by Negar Foroutan, Clara
/// Meister, Debjit Paul, Joel Niklaus, Sina Ahmadi, Antoine Bosselut, and
/// Rico Sennrich, "Parity-Aware Byte-Pair Encoding: Improving Cross-lingual
/// Fairness in Tokenization", ACL 2026 (<https://arxiv.org/abs/2508.04796>).
///
/// ```bibtex
/// @inproceedings{foroutan-etal-2026-parity,
///     title = {Parity-Aware Byte-Pair Encoding: Improving Cross-lingual Fairness in Tokenization},
///     author = {Foroutan, Negar and Meister, Clara and Paul, Debjit and Niklaus, Joel and Ahmadi, Sina and Bosselut, Antoine and Sennrich, Rico},
///     booktitle = {Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics},
///     year = {2026},
///     url = {https://arxiv.org/abs/2508.04796},
/// }
/// ```
///
/// At each merge step the trainer selects one language to optimize, matching
/// the Python reference implementation exactly. The score is the language's
/// total token length (from the dev set when one is fed, otherwise the
/// training data), or, when per-language `ratio`s are given, the
/// ratio-adjusted compression rate. The `Base` variant takes the extreme
/// language directly; the `Window` variant routes the choice through a
/// moving window to keep any one language from monopolizing merges.
///
/// When every word splits into its characters (no `continuing_subword_prefix`, `end_of_word_suffix`,
/// `limit_alphabet` or `max_token_length`), training runs on the fixed-coordinate engine of the compact
/// [`BpeTrainer`](super::BpeTrainer) path, extended with counts per language: the same merges with lower
/// memory. Otherwise it runs the loop below.
///
/// Key optimizations over the Python implementation:
/// - **Linked-list Word representation** for O(1) merge operations
///   (vs regex-based string join/split in Python)
/// - **Integer token IDs (u32)** throughout instead of string comparisons
/// - **Rayon parallelism** for initial pair counting
/// - **Efficient hash maps** (AHashMap) for pair counts
///
/// # Why this does not implement the `Trainer` trait
///
/// The [`Trainer`](crate::Trainer) trait's `feed()` method
/// assumes a single-corpus workflow: it takes one iterator of sequences
/// and accumulates word counts into a single internal map. Parity-aware
/// BPE fundamentally requires **separate, labeled per-language corpora**
/// — the language-selection heuristic operates on independent
/// `Vec<AHashMap<…>>` statistics, not a merged map. Implementing
/// `feed()` as a no-op or error would violate the trait contract.
///
/// Instead, this trainer exposes
/// [`feed_language_from_iter`](Self::feed_language_from_iter) and
/// [`feed_dev_language_from_iter`](Self::feed_dev_language_from_iter),
/// which mirror [`Trainer::feed`](crate::Trainer::feed)'s
/// `<I, S, F>` shape (including the `Send` / `Sync` bounds for parallel
/// iteration via `par_bridge`) but take an explicit `lang_idx`
/// parameter. The Python binding wraps these in a single
/// `ParityBpeTrainer.train_from_iterator(tokenizer, train_iterators,
/// dev_iterators=, ratio=)` method, the multi-corpus analogue of
/// `Tokenizer.train_from_iterator`.
#[non_exhaustive]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParityBpeTrainer {
    /// The minimum frequency a pair must have to produce a merge operation
    pub(crate) min_frequency: u64,
    /// The number of BPE merge operations to perform
    pub(crate) num_merges: usize,
    /// Whether to show progress while training
    pub(crate) show_progress: bool,
    /// A list of special tokens that the model should know of
    #[serde(with = "crate::added_token_serde")]
    pub(crate) special_tokens: Vec<AddedToken>,
    /// Whether to limit the number of initial tokens that can be kept before computing merges
    pub(crate) limit_alphabet: Option<usize>,
    /// The initial alphabet we want absolutely to include. This allows to cover
    /// some characters that are not necessarily in the training set
    pub(crate) initial_alphabet: AHashSet<char>,
    /// An optional prefix to use on any subword that exist only behind another one
    pub(crate) continuing_subword_prefix: Option<String>,
    /// An optional suffix to characterize and end-of-word subword
    pub(crate) end_of_word_suffix: Option<String>,
    /// An optional parameter to limit the max length of any single token
    pub(crate) max_token_length: Option<usize>,
    /// How many initial merges use global (concatenated) statistics
    pub(crate) global_merges: usize,
    /// The parity selection variant (`Base` or `Window`)
    pub(crate) variant: ParityVariant,
    /// Window size for the moving-window variant
    pub(crate) window_size: usize,
    /// Alpha parameter for the moving-window variant
    pub(crate) alpha: f64,
    /// Target compression ratios per language (alternative to dev set)
    pub(crate) ratio: Option<Vec<f64>>,
    /// If true, subtract unique character count from `num_merges`
    pub(crate) total_symbols: bool,

    /// Per-language training word counts
    #[serde(skip)]
    language_words: Vec<AHashMap<CompactString, u64>>,

    /// Per-language dev word counts
    #[serde(skip)]
    dev_language_words: Vec<AHashMap<CompactString, u64>>,
}

impl Default for ParityBpeTrainer {
    fn default() -> Self {
        Self::builder().build()
    }
}

impl ParityBpeTrainer {
    pub fn builder() -> ParityBpeTrainerBuilder {
        ParityBpeTrainerBuilder::new()
    }

    /// Test-only: store pre-computed word counts at a specific language index
    /// (training data). The canonical public API is
    /// [`feed_language_from_iter`](Self::feed_language_from_iter), which mirrors
    /// [`BpeTrainer`](super::BpeTrainer)'s [`Trainer::feed`] shape; this helper
    /// exists only so the unit tests in this file can construct a populated
    /// trainer from a literal `AHashMap`.
    ///
    /// [`Trainer::feed`]: crate::Trainer::feed
    #[cfg(test)]
    fn feed_language(&mut self, lang_idx: usize, words: AHashMap<CompactString, u64>) {
        if self.language_words.len() <= lang_idx {
            self.language_words.resize_with(lang_idx + 1, AHashMap::new);
        }
        self.language_words[lang_idx] = words;
    }

    /// Test-only: store pre-computed word counts at a specific language index
    /// (dev data). See [`feed_language`](Self::feed_language) for the rationale.
    #[cfg(test)]
    fn feed_dev_language(&mut self, lang_idx: usize, words: AHashMap<CompactString, u64>) {
        if self.dev_language_words.len() <= lang_idx {
            self.dev_language_words
                .resize_with(lang_idx + 1, AHashMap::new);
        }
        self.dev_language_words[lang_idx] = words;
    }

    /// Feed training data for a specific language as an iterator of sequences,
    /// mirroring the [`Trainer::feed`](crate::Trainer::feed) pattern used
    /// by [`BpeTrainer`](super::BpeTrainer). The `process` closure is expected to
    /// apply the user's normalizer + pre-tokenizer to each sequence and return the
    /// resulting word strings; the trainer accumulates counts into its per-language
    /// word map.
    pub fn feed_language_from_iter<I, S, F>(
        &mut self,
        lang_idx: usize,
        iterator: I,
        process: F,
    ) -> Result<()>
    where
        I: Iterator<Item = S> + Send,
        S: AsRef<str> + Send,
        F: Fn(&str) -> Result<Vec<String>> + Sync,
    {
        let words: Result<AHashMap<CompactString, u64>> = iterator
            .par_bridge()
            .map(|sequence| {
                let words = process(sequence.as_ref())?;
                let mut map = AHashMap::new();
                for word in words {
                    *map.entry(CompactString::from(word)).or_default() += 1;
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

        if self.language_words.len() <= lang_idx {
            self.language_words.resize_with(lang_idx + 1, AHashMap::new);
        }
        self.language_words[lang_idx] = words?;
        Ok(())
    }

    /// Feed dev data for a specific language as an iterator of sequences. See
    /// [`feed_language_from_iter`](Self::feed_language_from_iter) for details.
    pub fn feed_dev_language_from_iter<I, S, F>(
        &mut self,
        lang_idx: usize,
        iterator: I,
        process: F,
    ) -> Result<()>
    where
        I: Iterator<Item = S> + Send,
        S: AsRef<str> + Send,
        F: Fn(&str) -> Result<Vec<String>> + Sync,
    {
        let words: Result<AHashMap<CompactString, u64>> = iterator
            .par_bridge()
            .map(|sequence| {
                let words = process(sequence.as_ref())?;
                let mut map = AHashMap::new();
                for word in words {
                    *map.entry(CompactString::from(word)).or_default() += 1;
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

        if self.dev_language_words.len() <= lang_idx {
            self.dev_language_words
                .resize_with(lang_idx + 1, AHashMap::new);
        }
        self.dev_language_words[lang_idx] = words?;
        Ok(())
    }

    fn setup_progress(&self) -> Option<ProgressBar> {
        if self.show_progress {
            let p = ProgressBar::new(0);
            p.set_style(
                ProgressStyle::default_bar()
                    .template("[{elapsed_precise}] {msg:<40!} {wide_bar} {pos:<9!}/{len:>9!}")
                    .expect("Invalid progress template"),
            );
            Some(p)
        } else {
            None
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

    /// Update the progress bar with the new provided length and message
    fn update_progress(&self, p: &Option<ProgressBar>, len: usize, message: &'static str) {
        if let Some(p) = p {
            p.set_message(message);
            p.set_length(len as u64);
            p.reset();
        }
    }

    /// Add the provided special tokens to the initial vocabulary
    #[allow(clippy::map_entry)]
    fn add_special_tokens(
        &self,
        w2id: &mut AHashMap<CompactString, u32>,
        id2w: &mut Vec<CompactString>,
    ) {
        for token in &self.special_tokens {
            if !w2id.contains_key(&CompactString::from(&token.content)) {
                id2w.push(CompactString::from(&token.content));
                w2id.insert(CompactString::from(&token.content), (id2w.len() - 1) as u32);
            }
        }
    }

    /// Compute the initial alphabet and limit it if relevant
    #[allow(clippy::map_entry)]
    fn compute_alphabet(
        &self,
        all_words: &[&AHashMap<CompactString, u64>],
        w2id: &mut AHashMap<CompactString, u32>,
        id2w: &mut Vec<CompactString>,
    ) {
        let mut alphabet: AHashMap<char, usize> = AHashMap::new();
        for wc in all_words {
            for (word, count) in *wc {
                for c in word.chars() {
                    *alphabet.entry(c).or_default() += *count as usize;
                }
            }
        }

        for c in &self.initial_alphabet {
            *alphabet.entry(*c).or_default() = usize::MAX;
        }

        let mut kept = alphabet.iter().collect::<Vec<_>>();

        let to_remove = self
            .limit_alphabet
            .map(|limit| alphabet.len().saturating_sub(limit))
            .unwrap_or(0);

        if to_remove > 0 {
            kept.sort_unstable_by_key(|k| *k.1);
            kept.drain(..to_remove);
        }

        kept.sort_unstable_by_key(|k| *k.0 as u32);
        kept.into_iter().for_each(|(c, _)| {
            let s = c.to_string();
            if !w2id.contains_key(&CompactString::from(&s)) {
                id2w.push(CompactString::from(&s));
                w2id.insert(CompactString::from(&s), (id2w.len() - 1) as u32);
            }
        });
    }

    /// Tokenize all words in a language into `Word` representations
    #[allow(clippy::map_entry)]
    fn tokenize_words(
        &self,
        wc: &AHashMap<CompactString, u64>,
        w2id: &mut AHashMap<CompactString, u32>,
        id2w: &mut Vec<CompactString>,
    ) -> (Vec<Word>, Vec<u64>) {
        let mut words: Vec<Word> = Vec::with_capacity(wc.len());
        let mut counts: Vec<u64> = Vec::with_capacity(wc.len());

        for (word, count) in wc {
            let mut current_word = Word::new();
            counts.push(*count);

            for (is_first, is_last, c) in word.chars().with_first_and_last() {
                let mut s = c.to_string();
                if w2id.contains_key(&CompactString::from(&s)) {
                    if !is_first && let Some(prefix) = &self.continuing_subword_prefix {
                        s.insert_str(0, prefix);
                    }
                    if is_last && let Some(suffix) = &self.end_of_word_suffix {
                        s.push_str(suffix);
                    }

                    if !w2id.contains_key(&CompactString::from(&s)) {
                        id2w.push(CompactString::from(&s));
                        w2id.insert(CompactString::from(&s), (id2w.len() - 1) as u32);
                    }
                    current_word.add(w2id[&CompactString::from(&s)], 1);
                }
            }
            words.push(current_word);
        }

        (words, counts)
    }

    /// Count pairs for a single language, returning per-pair counts and positions.
    fn count_pairs(
        &self,
        words: &[Word],
        counts: &[u64],
    ) -> (AHashMap<Pair, i64>, AHashMap<Pair, AHashSet<usize>>) {
        words
            .par_iter()
            .enumerate()
            .map(|(i, word)| {
                let mut pair_counts: AHashMap<Pair, i64> = AHashMap::new();
                let mut where_to_update: AHashMap<Pair, AHashSet<usize>> = AHashMap::new();

                for window in word.get_chars().windows(2) {
                    let cur_pair: Pair = (window[0], window[1]);
                    *pair_counts.entry(cur_pair).or_default() += counts[i] as i64;
                    where_to_update.entry(cur_pair).or_default().insert(i);
                }

                (pair_counts, where_to_update)
            })
            .reduce(
                || (AHashMap::new(), AHashMap::new()),
                |(mut pair_counts, mut where_to_update), (pc, wtu)| {
                    for (k, v) in pc {
                        *pair_counts.entry(k).or_default() += v;
                    }
                    for (k, v) in wtu {
                        where_to_update.entry(k).or_default().extend(v);
                    }
                    (pair_counts, where_to_update)
                },
            )
    }

    /// Select which language to optimize next using the moving-window approach.
    fn select_language_window(
        &self,
        lengths: &[i64],
        selected_indices: &VecDeque<usize>,
        selection_threshold: f64,
    ) -> usize {
        let num_langs = lengths.len();
        let mut mask = vec![true; num_langs];

        loop {
            let mut best_idx = 0;
            let mut best_val = i64::MIN;
            for i in 0..num_langs {
                if mask[i] && lengths[i] > best_val {
                    best_val = lengths[i];
                    best_idx = i;
                }
            }

            let count = selected_indices.iter().filter(|&&x| x == best_idx).count();
            let ratio = count as f64 / self.window_size as f64;
            if ratio <= selection_threshold {
                return best_idx;
            }

            mask[best_idx] = false;

            // If all masked out, fall back to the overall best
            if mask.iter().all(|&m| !m) {
                return best_idx;
            }
        }
    }

    /// Select which language to optimize next using the moving-window approach (f64 version for ratio mode).
    fn select_language_window_f64(
        &self,
        values: &[f64],
        selected_indices: &VecDeque<usize>,
        selection_threshold: f64,
    ) -> usize {
        let num_langs = values.len();
        let mut mask = vec![true; num_langs];

        loop {
            let mut best_idx = 0;
            let mut best_val = f64::NEG_INFINITY;
            for i in 0..num_langs {
                if mask[i] && values[i] > best_val {
                    best_val = values[i];
                    best_idx = i;
                }
            }

            let count = selected_indices.iter().filter(|&&x| x == best_idx).count();
            let ratio = count as f64 / self.window_size as f64;
            if ratio <= selection_threshold {
                return best_idx;
            }

            mask[best_idx] = false;

            if mask.iter().all(|&m| !m) {
                return best_idx;
            }
        }
    }

    /// Pop the best pair from a priority queue, lazily discarding stale entries.
    fn pop_best_pair(
        queue: &mut OctonaryHeap<PairMerge>,
        pair_counts: &AHashMap<Pair, i64>,
    ) -> Option<(Pair, u64)> {
        loop {
            let top = queue.pop()?;
            let current_count = pair_counts.get(&top.pair).copied().unwrap_or(0);
            if current_count <= 0 {
                continue;
            }
            if top.count != current_count as u64 {
                queue.push(PairMerge {
                    pair: top.pair,
                    count: current_count as u64,
                    str_key: top.str_key,
                });
                continue;
            }
            return Some((top.pair, top.count));
        }
    }

    /// Apply a merge to the dev vocabulary.
    /// Returns the per-language length change (positive = words got shorter).
    fn replace_pair_dev(
        pair: Pair,
        new_token_id: u32,
        dev_vocab: &mut AHashMap<Vec<u32>, Vec<i64>>,
        num_langs: usize,
    ) -> Vec<i64> {
        let mut length_change = vec![0i64; num_langs];

        // Find all words containing the pair
        let words_to_update: Vec<Vec<u32>> = dev_vocab
            .keys()
            .filter(|word| word.windows(2).any(|w| w[0] == pair.0 && w[1] == pair.1))
            .cloned()
            .collect();

        for old_word in words_to_update {
            let freq = dev_vocab.remove(&old_word).unwrap();

            // Merge the pair in the word
            let mut new_word = Vec::with_capacity(old_word.len());
            let mut i = 0;
            while i < old_word.len() {
                if i + 1 < old_word.len() && old_word[i] == pair.0 && old_word[i + 1] == pair.1 {
                    new_word.push(new_token_id);
                    i += 2;
                } else {
                    new_word.push(old_word[i]);
                    i += 1;
                }
            }

            let old_len = old_word.len() as i64;
            let new_len = new_word.len() as i64;
            for lang in 0..num_langs {
                length_change[lang] += (old_len - new_len) * freq[lang];
            }

            dev_vocab.insert(new_word, freq);
        }

        length_change
    }

    /// Validate the per-language configuration against the number of fed
    /// languages: ratio length and values, dev-language length, and the
    /// window-variant parameters.
    fn validate_train_config(&self, num_langs: usize) -> Result<()> {
        if let Some(ref ratio) = self.ratio
            && ratio.len() != num_langs
        {
            return Err(format!(
                "ratio length ({}) does not match number of languages ({})",
                ratio.len(),
                num_langs
            )
            .into());
        }

        if !self.dev_language_words.is_empty() && self.dev_language_words.len() != num_langs {
            return Err(format!(
                "dev_language_words length ({}) does not match number of languages ({})",
                self.dev_language_words.len(),
                num_langs
            )
            .into());
        }

        // Window-variant parameter validation
        if self.variant == ParityVariant::Window {
            if self.window_size == 0 {
                return Err("window_size must be > 0 when variant is Window".into());
            }
            if !self.alpha.is_finite() || self.alpha <= 0.0 {
                return Err(format!(
                    "alpha must be a positive finite number when variant is Window (got {})",
                    self.alpha
                )
                .into());
            }
        }

        // Ratio-value validation (length is already checked above)
        if let Some(ref ratio) = self.ratio {
            for (idx, &r) in ratio.iter().enumerate() {
                if !r.is_finite() || r <= 0.0 {
                    return Err(format!(
                        "ratio[{}] must be a positive finite number (got {})",
                        idx, r
                    )
                    .into());
                }
            }
        }

        Ok(())
    }

    /// Build the summed `global_pair_counts` map and the parallel
    /// `global_queue` heap for the hybrid global phase.
    ///
    /// The global phase selects merges on pair counts summed across all
    /// languages. Without a maintained heap this would require rescanning
    /// every language's `pair_counts` map (hundreds of millions of entries at
    /// full scale) every single merge — quadratic in corpus size ×
    /// `global_merges`. Instead the summed map and heap are built once here
    /// and updated incrementally by [`update_global_after_merge`] as the
    /// per-language counts shift.
    fn build_global_heap(
        &self,
        per_lang_pair_counts: &[AHashMap<Pair, i64>],
        id_to_word: &[CompactString],
    ) -> (AHashMap<Pair, i64>, OctonaryHeap<PairMerge>) {
        let mut global_pair_counts: AHashMap<Pair, i64> = AHashMap::new();
        for lang_counts in per_lang_pair_counts {
            for (&pair, &count) in lang_counts {
                if count > 0 {
                    *global_pair_counts.entry(pair).or_default() += count;
                }
            }
        }
        let mut global_queue = OctonaryHeap::with_capacity(global_pair_counts.len());
        for (&pair, &count) in &global_pair_counts {
            if count > 0 {
                global_queue.push(PairMerge {
                    pair,
                    count: count as u64,
                    str_key: (
                        id_to_word[pair.0 as usize].clone(),
                        id_to_word[pair.1 as usize].clone(),
                    ),
                });
            }
        }
        info!(
            "Global hybrid mode: initialized global pair heap with {} pairs \
             (first {} merges will use global mode)",
            global_pair_counts.len(),
            self.global_merges
        );
        (global_pair_counts, global_queue)
    }

    /// Compute the initial per-language lengths (and, in dev mode, the dev
    /// vocabulary) that drive language selection.
    ///
    /// Three mutually exclusive modes:
    /// - ratio mode (`ratio` set): initial and current lengths come from the
    ///   training data, as `f64`, and feed the compression-rate computation.
    /// - dev mode (dev data fed, no ratio): dev words are tokenized into the
    ///   same token IDs as training (applying `continuing_subword_prefix` /
    ///   `end_of_word_suffix`), and lengths are summed over the dev vocab.
    /// - fallback (neither): lengths come from the training data.
    fn init_lengths(
        &self,
        num_langs: usize,
        per_lang_words: &[Vec<Word>],
        per_lang_counts: &[Vec<u64>],
        word_to_id: &AHashMap<CompactString, u32>,
    ) -> LengthState {
        let has_dev = !self.dev_language_words.is_empty();
        let has_ratio = self.ratio.is_some();

        let mut dev_vocab: AHashMap<Vec<u32>, Vec<i64>> = AHashMap::new();
        let mut lengths: Vec<i64> = vec![0i64; num_langs];
        let mut initial_lengths_f64: Vec<f64> = Vec::new();
        let mut lengths_f64: Vec<f64> = Vec::new();

        if has_ratio {
            // Ratio mode: compute initial lengths from training data
            for lang in 0..num_langs {
                let total: f64 = per_lang_words[lang]
                    .iter()
                    .zip(per_lang_counts[lang].iter())
                    .map(|(word, &count)| word.get_chars().len() as f64 * count as f64)
                    .sum();
                initial_lengths_f64.push(total);
                lengths_f64.push(total);
            }
            info!(
                "Ratio mode: initial lengths: {:?}, ratios: {:?}",
                initial_lengths_f64,
                self.ratio.as_ref().unwrap()
            );
        } else if has_dev {
            // Tokenize dev words into char ID sequences, applying the same
            // continuing_subword_prefix / end_of_word_suffix as tokenize_words()
            // so that dev vocab tracks the same token IDs used during training.
            for (lang_idx, dev_wc) in self.dev_language_words.iter().enumerate() {
                for (word_str, &count) in dev_wc {
                    let mut char_ids = Vec::new();
                    let mut valid = true;
                    for (is_first, is_last, c) in word_str.chars().with_first_and_last() {
                        let bare = CompactString::from(c.to_string());
                        if word_to_id.contains_key(&bare) {
                            let mut s = c.to_string();
                            if !is_first && let Some(prefix) = &self.continuing_subword_prefix {
                                s.insert_str(0, prefix);
                            }
                            if is_last && let Some(suffix) = &self.end_of_word_suffix {
                                s.push_str(suffix);
                            }
                            let key = CompactString::from(&s);
                            if let Some(&id) = word_to_id.get(&key) {
                                char_ids.push(id);
                            } else {
                                valid = false;
                                break;
                            }
                        } else {
                            valid = false;
                            break;
                        }
                    }
                    if valid && !char_ids.is_empty() {
                        let entry = dev_vocab
                            .entry(char_ids)
                            .or_insert_with(|| vec![0i64; num_langs]);
                        entry[lang_idx] += count as i64;
                    }
                }
            }

            // Compute initial lengths from dev vocab: sum(word_len * freq) per language
            for (word, freqs) in &dev_vocab {
                for lang in 0..num_langs {
                    lengths[lang] += word.len() as i64 * freqs[lang];
                }
            }
            info!(
                "Dev vocab: {} unique words, initial lengths: {:?}",
                dev_vocab.len(),
                lengths
            );
        } else {
            // Fall back to training data lengths
            for lang in 0..num_langs {
                let total: i64 = per_lang_words[lang]
                    .iter()
                    .zip(per_lang_counts[lang].iter())
                    .map(|(word, &count)| word.get_chars().len() as i64 * count as i64)
                    .sum();
                lengths[lang] = total;
            }
        }

        LengthState {
            dev_vocab,
            lengths,
            initial_lengths_f64,
            lengths_f64,
        }
    }

    /// Resolve the number of merge operations to perform.
    ///
    /// When `total_symbols` is false this is simply `num_merges`. When it is
    /// true, `num_merges` is the TOTAL target vocabulary size, counting the
    /// special tokens, alphabet, affix-variant chars and merges together, so
    /// the merge count is `target - base_symbols`, where `base_symbols` is the
    /// number of symbols already placed (specials, alphabet, and any
    /// prefix/suffix char variants created during tokenization). The final
    /// vocabulary then equals the target.
    ///
    /// A previous version subtracted the count of distinct word-internal plus
    /// word-final characters. With no end-of-word suffix each character is a
    /// single token, so characters appearing in both positions were subtracted
    /// twice and the special tokens were ignored, leaving the final vocabulary
    /// short of the target.
    fn resolve_merge_count(&self, base_symbols: usize) -> usize {
        if self.total_symbols {
            let merge_target = self.num_merges.saturating_sub(base_symbols);
            info!(
                "total_symbols: target vocab {}, base symbols (specials+alphabet) {}, \
                 merge operations {}",
                self.num_merges, base_symbols, merge_target
            );
            merge_target
        } else {
            self.num_merges
        }
    }

    /// Select which language to optimize for the next merge.
    ///
    /// Returns `usize::MAX` while still in the global phase (`merge_count <
    /// global_merges`). Otherwise picks per `variant`: Base takes the extreme
    /// language directly; Window routes through the moving-window mechanism and
    /// records the choice in `selected_indices`. Exhausted languages are
    /// skipped. In ratio mode the score is the adjusted compression rate
    /// (`(initial / current) / ratio`); otherwise it is the current length.
    #[allow(clippy::too_many_arguments)]
    fn select_next_language(
        &self,
        merge_count: usize,
        has_ratio: bool,
        initial_lengths_f64: &[f64],
        lengths_f64: &[f64],
        lengths: &[i64],
        exhausted: &AHashSet<usize>,
        selection_threshold: f64,
        selected_indices: &mut VecDeque<usize>,
    ) -> usize {
        if merge_count < self.global_merges {
            return usize::MAX; // signals "use global"
        }

        if has_ratio {
            let ratio_vec = self.ratio.as_ref().unwrap();
            // compression_rates = initial_lengths / lengths
            // adjusted = compression_rates / ratio
            let adjusted: Vec<f64> = initial_lengths_f64
                .iter()
                .zip(lengths_f64.iter())
                .zip(ratio_vec.iter())
                .map(|((&init, &cur), &r)| (init / cur) / r)
                .collect();

            match self.variant {
                ParityVariant::Base => {
                    // min(enumerate(adjusted)) — pick language with least adjusted compression
                    // Skip exhausted languages
                    let mut best_idx = 0;
                    let mut best_val = f64::INFINITY;
                    for (idx, &val) in adjusted.iter().enumerate() {
                        if !exhausted.contains(&idx) && val < best_val {
                            best_val = val;
                            best_idx = idx;
                        }
                    }
                    best_idx
                }
                ParityVariant::Window => {
                    // Python: select_language_index(-adjusted_compression_rates, ...)
                    let mut neg_adjusted: Vec<f64> = adjusted.iter().map(|&v| -v).collect();
                    for &ex in exhausted {
                        neg_adjusted[ex] = f64::NEG_INFINITY;
                    }
                    let idx = self.select_language_window_f64(
                        &neg_adjusted,
                        selected_indices,
                        selection_threshold,
                    );
                    selected_indices.push_back(idx);
                    if selected_indices.len() > self.window_size {
                        selected_indices.pop_front();
                    }
                    idx
                }
            }
        } else {
            match self.variant {
                ParityVariant::Base => {
                    // Pick language with longest total token length.
                    // Skip exhausted languages.
                    let mut best_idx = 0;
                    let mut best_val = i64::MIN;
                    for (idx, &val) in lengths.iter().enumerate() {
                        if !exhausted.contains(&idx) && val > best_val {
                            best_val = val;
                            best_idx = idx;
                        }
                    }
                    best_idx
                }
                ParityVariant::Window => {
                    let mut effective_lengths = lengths.to_vec();
                    for &ex in exhausted {
                        effective_lengths[ex] = i64::MIN;
                    }
                    let idx = self.select_language_window(
                        &effective_lengths,
                        selected_indices,
                        selection_threshold,
                    );
                    selected_indices.push_back(idx);
                    if selected_indices.len() > self.window_size {
                        selected_indices.pop_front();
                    }
                    idx
                }
            }
        }
    }

    /// Recompute the global pair counts for every pair whose per-language
    /// count changed this merge, and push the updated entries onto the global
    /// heap. The heap uses lazy deletion, so stale entries are ignored on pop.
    fn update_global_after_merge(
        &self,
        changed_pairs: &AHashSet<Pair>,
        per_lang_pair_counts: &[AHashMap<Pair, i64>],
        id_to_word: &[CompactString],
        global_pair_counts: &mut AHashMap<Pair, i64>,
        global_queue: &mut OctonaryHeap<PairMerge>,
    ) {
        for pair in changed_pairs.iter().copied() {
            let mut total: i64 = 0;
            for lang_counts in per_lang_pair_counts {
                if let Some(&c) = lang_counts.get(&pair) {
                    total += c;
                }
            }
            if total < 0 {
                total = 0;
            }
            global_pair_counts.insert(pair, total);
            if total > 0 {
                global_queue.push(PairMerge {
                    pair,
                    count: total as u64,
                    str_key: (
                        id_to_word[pair.0 as usize].clone(),
                        id_to_word[pair.1 as usize].clone(),
                    ),
                });
            }
        }
    }

    /// Runs the training and returns the vocabulary and merge list it produced, plus the special
    /// tokens the caller has to add alongside them, like [`super::BpeTrainer::do_train`].
    #[allow(clippy::map_entry)]
    pub fn do_train(&self) -> Result<(Vocab, Merges, Vec<AddedToken>)> {
        let num_langs = self.language_words.len();
        if num_langs == 0 {
            return Err("No language data has been fed".into());
        }

        self.validate_train_config(num_langs)?;

        // The fixed-coordinate engine, with every option; the loop below is the reference it is tested against
        #[cfg(test)]
        let reference = REFERENCE_LOOP.with(|r| r.get());
        #[cfg(not(test))]
        let reference = false;
        if !reference {
            return self.do_train_compact(num_langs);
        }

        let max_token_length: usize = self.max_token_length.unwrap_or(usize::MAX);
        let progress = self.setup_progress();

        let mut word_to_id: AHashMap<CompactString, u32> = AHashMap::with_capacity(self.num_merges);
        let mut id_to_word: Vec<CompactString> = Vec::with_capacity(self.num_merges);

        // 1. Add special tokens
        self.add_special_tokens(&mut word_to_id, &mut id_to_word);

        // 2. Compute alphabet from ALL languages (train + dev)
        let mut all_words_refs: Vec<&AHashMap<CompactString, u64>> =
            self.language_words.iter().collect();
        for dw in &self.dev_language_words {
            all_words_refs.push(dw);
        }
        self.compute_alphabet(&all_words_refs, &mut word_to_id, &mut id_to_word);

        // 3. Tokenize training words per language
        self.update_progress(&progress, 0, "Tokenize words");
        let mut per_lang_words: Vec<Vec<Word>> = Vec::with_capacity(num_langs);
        let mut per_lang_counts: Vec<Vec<u64>> = Vec::with_capacity(num_langs);

        for lang_wc in &self.language_words {
            let (words, counts) = self.tokenize_words(lang_wc, &mut word_to_id, &mut id_to_word);
            per_lang_words.push(words);
            per_lang_counts.push(counts);
        }

        // 4. Count pairs per language
        self.update_progress(&progress, 0, "Count pairs");
        let mut per_lang_pair_counts: Vec<AHashMap<Pair, i64>> = Vec::with_capacity(num_langs);
        let mut per_lang_where: Vec<AHashMap<Pair, AHashSet<usize>>> =
            Vec::with_capacity(num_langs);

        for lang in 0..num_langs {
            let (pc, wtu) = self.count_pairs(&per_lang_words[lang], &per_lang_counts[lang]);
            per_lang_pair_counts.push(pc);
            per_lang_where.push(wtu);
        }

        // 4b. Build per-language priority queues
        let mut per_lang_queues: Vec<OctonaryHeap<PairMerge>> = Vec::with_capacity(num_langs);
        for lang_pair_counts in &per_lang_pair_counts {
            let mut queue = OctonaryHeap::with_capacity(lang_pair_counts.len());
            for (&pair, &count) in lang_pair_counts {
                if count > 0 {
                    queue.push(PairMerge {
                        pair,
                        count: count as u64,
                        str_key: (
                            id_to_word[pair.0 as usize].clone(),
                            id_to_word[pair.1 as usize].clone(),
                        ),
                    });
                }
            }
            per_lang_queues.push(queue);
        }

        // 4c. Build global pair counts + heap for the hybrid global phase.
        // Only needed when `global_merges > 0`; see `build_global_heap`.
        let want_global = self.global_merges > 0;
        let (mut global_pair_counts, mut global_queue) = if want_global {
            self.build_global_heap(&per_lang_pair_counts, &id_to_word)
        } else {
            (AHashMap::new(), OctonaryHeap::new())
        };

        // 5. Build dev vocab and compute initial per-language lengths.
        let has_dev = !self.dev_language_words.is_empty();
        let has_ratio = self.ratio.is_some();
        let parity_num_langs = num_langs;
        let LengthState {
            mut dev_vocab,
            mut lengths,
            initial_lengths_f64,
            mut lengths_f64,
        } = self.init_lengths(num_langs, &per_lang_words, &per_lang_counts, &word_to_id);

        // Moving-window state
        let selection_threshold = self.alpha / parity_num_langs as f64;
        let mut selected_indices: VecDeque<usize> = VecDeque::with_capacity(self.window_size);

        // 6. Resolve the number of merge operations (see `resolve_merge_count`).
        let num_merges = self.resolve_merge_count(id_to_word.len());

        self.update_progress(&progress, num_merges, "Compute merges");
        let mut merges: Vec<(Pair, u32)> = vec![];
        let mut exhausted: AHashSet<usize> = AHashSet::new();
        let mut merge_count = 0;

        // Scratch buffer reused across merges: collects the union of pairs
        // whose per-language counts changed in this step, so we can update
        // `global_pair_counts` / `global_queue` without rescanning all langs.
        // Allocated once; cleared each iteration to avoid repeated alloc.
        let mut global_changed_pairs: AHashSet<Pair> = if want_global {
            AHashSet::with_capacity(256)
        } else {
            AHashSet::new()
        };

        while merge_count < num_merges {
            // Check if all languages are exhausted
            if exhausted.len() >= num_langs {
                warn!(
                    "All {} languages exhausted after {} merges (requested {})",
                    num_langs, merge_count, num_merges
                );
                break;
            }

            // Select which language to optimize
            let lang_idx = self.select_next_language(
                merge_count,
                has_ratio,
                &initial_lengths_f64,
                &lengths_f64,
                &lengths,
                &exhausted,
                selection_threshold,
                &mut selected_indices,
            );

            // Find the best pair
            let best_pair = if lang_idx == usize::MAX {
                Self::pop_best_pair(&mut global_queue, &global_pair_counts)
            } else {
                Self::pop_best_pair(
                    &mut per_lang_queues[lang_idx],
                    &per_lang_pair_counts[lang_idx],
                )
            };

            let (best_pair, _best_count) = match best_pair {
                Some((p, c)) if c >= self.min_frequency => (p, c),
                _ => {
                    if lang_idx == usize::MAX {
                        // Global mode exhausted — no valid pairs across any language
                        warn!(
                            "Global-merge mode exhausted after {} merges: no valid pairs across any language",
                            merge_count
                        );
                        break;
                    }
                    info!(
                        "Language {} exhausted at merge {}, skipping",
                        lang_idx, merge_count
                    );
                    exhausted.insert(lang_idx);
                    continue;
                }
            };

            // Build new token
            let part_a = &id_to_word[best_pair.0 as usize];
            let mut part_b = id_to_word[best_pair.1 as usize].as_str();
            if let Some(prefix) = &self.continuing_subword_prefix
                && let Some(rest) = part_b.strip_prefix(prefix)
            {
                part_b = rest;
            }
            let new_token = format!("{part_a}{part_b}");
            let new_token_id = word_to_id
                .get(&CompactString::from(&new_token))
                .copied()
                .unwrap_or(id_to_word.len() as u32);
            if !word_to_id.contains_key(&CompactString::from(&new_token)) {
                id_to_word.push(CompactString::from(&new_token));
                word_to_id.insert(CompactString::from(&new_token), new_token_id);
            }
            merges.push((best_pair, new_token_id));

            if want_global {
                global_changed_pairs.clear();
            }

            // Apply merge to ALL languages' training words and update pair counts
            for lang in 0..num_langs {
                let (train_length_change, changed_pairs) = self.apply_merge_to_language(
                    best_pair,
                    new_token_id,
                    max_token_length,
                    &mut per_lang_words[lang],
                    &per_lang_counts[lang],
                    &mut per_lang_pair_counts[lang],
                    &mut per_lang_where[lang],
                );

                // Push changed pairs into this language's heap
                for changed_pair in &changed_pairs {
                    let count = per_lang_pair_counts[lang]
                        .get(changed_pair)
                        .copied()
                        .unwrap_or(0);
                    if count > 0 {
                        per_lang_queues[lang].push(PairMerge {
                            pair: *changed_pair,
                            count: count as u64,
                            str_key: (
                                id_to_word[changed_pair.0 as usize].clone(),
                                id_to_word[changed_pair.1 as usize].clone(),
                            ),
                        });
                    }
                }

                if want_global {
                    // Union across languages: any pair that changed anywhere
                    // needs its global sum recomputed.
                    for cp in &changed_pairs {
                        global_changed_pairs.insert(*cp);
                    }
                }

                if has_ratio {
                    // Ratio mode: update lengths from training data changes
                    lengths_f64[lang] -= train_length_change as f64;
                } else if !has_dev {
                    // No dev data and no ratio: update lengths from training data
                    lengths[lang] -= train_length_change;
                }
            }

            if want_global {
                // The best pair itself was consumed — zero it out even if
                // apply_merge_to_language didn't flag it as changed (it
                // already set per_lang_pair_counts[lang][best_pair] = 0).
                global_changed_pairs.insert(best_pair);
                self.update_global_after_merge(
                    &global_changed_pairs,
                    &per_lang_pair_counts,
                    &id_to_word,
                    &mut global_pair_counts,
                    &mut global_queue,
                );
            }

            // Apply merge to dev vocab and update lengths (only when using dev set, not ratio)
            if has_dev && !has_ratio {
                let length_change = Self::replace_pair_dev(
                    best_pair,
                    new_token_id,
                    &mut dev_vocab,
                    parity_num_langs,
                );
                for lang in 0..parity_num_langs {
                    lengths[lang] -= length_change[lang];
                }
            }

            merge_count += 1;
            if let Some(p) = &progress {
                p.inc(1);
            }
        }

        self.finalize_progress(&progress, merges.len());
        info!(
            "Training complete: {} merges, {} vocab size",
            merges.len(),
            id_to_word.len()
        );
        // Compare against the (possibly `total_symbols`-adjusted) target so we
        // don't false-positive when the user asked for `total_symbols=true`.
        if merges.len() < num_merges {
            warn!(
                "Produced {} merges but {} were targeted; training terminated early due to language exhaustion",
                merges.len(),
                num_merges
            );
        }

        let vocab: Vocab = word_to_id
            .into_iter()
            .map(|(_key, val)| (id_to_word[val as usize].to_string(), val))
            .collect();
        let merges: Merges = merges
            .into_iter()
            .map(|(pair, _new_token_id)| {
                (
                    id_to_word[pair.0 as usize].to_string(),
                    id_to_word[pair.1 as usize].to_string(),
                )
            })
            .collect();

        Ok((vocab, merges, self.special_tokens.clone()))
    }

    /// [`do_train`](Self::do_train) on the fixed-coordinate engine (`parity_fast.rs`): the same language choice,
    /// merges and vocabulary as the reference loop, with every option, faster and with less memory.
    fn do_train_compact(&self, num_langs: usize) -> Result<(Vocab, Merges, Vec<AddedToken>)> {
        let progress = self.setup_progress();
        let mut word_to_id: AHashMap<CompactString, u32> = AHashMap::with_capacity(self.num_merges);
        let mut id_to_word: Vec<CompactString> = Vec::with_capacity(self.num_merges);
        self.add_special_tokens(&mut word_to_id, &mut id_to_word);
        let mut all_words_refs: Vec<&AHashMap<CompactString, u64>> = self.language_words.iter().collect();
        all_words_refs.extend(self.dev_language_words.iter());
        self.compute_alphabet(&all_words_refs, &mut word_to_id, &mut id_to_word);
        // character -> symbol ID
        let mut ctab: Vec<u32> = Vec::new();
        for (s, &id) in &word_to_id {
            let mut cs = s.chars();
            if let (Some(c), None) = (cs.next(), cs.next()) {
                let c = c as usize;
                if ctab.len() <= c {
                    ctab.resize(c + 1, u32::MAX);
                }
                ctab[c] = id;
            }
        }
        let prefix = self.continuing_subword_prefix.as_deref();
        let suffix = self.end_of_word_suffix.as_deref();
        let affixed = |c: char, first: bool, last: bool| {
            let mut s = String::new();
            if !first && let Some(p) = prefix {
                s.push_str(p);
            }
            s.push(c);
            if last && let Some(x) = suffix {
                s.push_str(x);
            }
            s
        };
        let mut sym = parity_fast::Sym { bare: ctab, mid: Vec::new(), last: Vec::new(), solo: Vec::new() };
        if prefix.is_some() || suffix.is_some() {
            // the affixed symbols get their IDs in the order the reference loop gives them (`tokenize_words`)
            for wc in &self.language_words {
                for w in wc.keys() {
                    for (is_first, is_last, c) in w.chars().with_first_and_last() {
                        if sym.bare.get(c as usize).is_none_or(|&i| i == u32::MAX) {
                            continue;
                        }
                        let s = affixed(c, is_first, is_last);
                        if !word_to_id.contains_key(s.as_str()) {
                            id_to_word.push(CompactString::from(&s));
                            word_to_id.insert(CompactString::from(&s), (id_to_word.len() - 1) as u32);
                        }
                    }
                }
            }
            let table = |first: bool, last: bool| -> Vec<u32> {
                sym.bare
                    .iter()
                    .enumerate()
                    .map(|(c, &b)| match char::from_u32(c as u32) {
                        Some(ch) if b != u32::MAX => {
                            word_to_id.get(affixed(ch, first, last).as_str()).copied().unwrap_or(u32::MAX)
                        }
                        _ => u32::MAX,
                    })
                    .collect()
            };
            sym.mid = table(false, false);
            sym.last = table(false, true);
            sym.solo = table(true, true);
        }
        let maxl = self.max_token_length.map_or(u32::MAX, |m| m.min(u32::MAX as usize - 1) as u32);

        self.update_progress(&progress, 0, "Count pairs");
        let has_dev = !self.dev_language_words.is_empty();
        let has_ratio = self.ratio.is_some();
        let use_dev = has_dev && !has_ratio;
        let dev: &[AHashMap<CompactString, u64>] = if use_dev { &self.dev_language_words } else { &[] };
        let (mut engine, train_lengths, dev_lengths) =
            parity_fast::Engine::new(&self.language_words, dev, &sym, &id_to_word, maxl)?;
        let initial_lengths_f64: Vec<f64> = if has_ratio {
            train_lengths.iter().map(|&x| x as f64).collect()
        } else {
            Vec::new()
        };
        let mut lengths_f64 = initial_lengths_f64.clone();
        let mut lengths = if use_dev { dev_lengths } else { train_lengths };
        // the training lengths drive the choice in ratio mode and without dev data
        let track_train = !use_dev;

        let selection_threshold = self.alpha / num_langs as f64;
        let mut selected_indices: VecDeque<usize> = VecDeque::with_capacity(self.window_size);
        let num_merges = self.resolve_merge_count(id_to_word.len());
        self.update_progress(&progress, num_merges, "Compute merges");
        let mut merges: Vec<Pair> = vec![];
        let mut exhausted: AHashSet<usize> = AHashSet::new();
        while merges.len() < num_merges {
            if exhausted.len() >= num_langs {
                warn!(
                    "All {} languages exhausted after {} merges (requested {})",
                    num_langs,
                    merges.len(),
                    num_merges
                );
                break;
            }
            let lang_idx = self.select_next_language(
                merges.len(),
                has_ratio,
                &initial_lengths_f64,
                &lengths_f64,
                &lengths,
                &exhausted,
                selection_threshold,
                &mut selected_indices,
            );
            let col = (lang_idx != usize::MAX).then_some(lang_idx);
            let best_pair = match engine.best(col, &id_to_word) {
                Some((p, c)) if c >= self.min_frequency => p,
                _ => {
                    if col.is_none() {
                        warn!(
                            "Global-merge mode exhausted after {} merges: no valid pairs across any language",
                            merges.len()
                        );
                        break;
                    }
                    info!("Language {} exhausted at merge {}, skipping", lang_idx, merges.len());
                    exhausted.insert(lang_idx);
                    continue;
                }
            };
            let part_a = &id_to_word[best_pair.0 as usize];
            let mut part_b = id_to_word[best_pair.1 as usize].as_str();
            if let Some(p) = prefix
                && let Some(rest) = part_b.strip_prefix(p)
            {
                part_b = rest;
            }
            let new_token = format!("{part_a}{part_b}");
            let new_token_id = match word_to_id.get(new_token.as_str()) {
                Some(&id) => id,
                None => {
                    let id = id_to_word.len() as u32;
                    id_to_word.push(CompactString::from(&new_token));
                    word_to_id.insert(CompactString::from(&new_token), id);
                    id
                }
            };
            merges.push(best_pair);
            let (train_red, dev_red) = engine.merge(best_pair, new_token_id, &id_to_word, track_train);
            if has_ratio {
                for (l, r) in lengths_f64.iter_mut().zip(&train_red) {
                    *l -= *r as f64;
                }
            } else {
                for (l, r) in lengths.iter_mut().zip(if use_dev { &dev_red } else { &train_red }) {
                    *l -= r;
                }
            }
            if let Some(p) = &progress {
                p.inc(1);
            }
        }
        drop(engine);

        self.finalize_progress(&progress, merges.len());
        if merges.len() < num_merges {
            warn!(
                "Produced {} merges but {} were targeted; training terminated early due to language exhaustion",
                merges.len(),
                num_merges
            );
        }
        let vocab: Vocab = word_to_id
            .into_iter()
            .map(|(key, val)| (key.to_string(), val))
            .collect();
        let merges: Merges = merges
            .into_iter()
            .map(|(a, b)| (id_to_word[a as usize].to_string(), id_to_word[b as usize].to_string()))
            .collect();
        Ok((vocab, merges, self.special_tokens.clone()))
    }

    /// Apply a merge to one language's words, update pair counts.
    /// Returns (length_reduction, changed_pairs) for heap updates.
    #[allow(clippy::too_many_arguments)]
    fn apply_merge_to_language(
        &self,
        pair: Pair,
        new_token_id: u32,
        max_token_length: usize,
        words: &mut [Word],
        counts: &[u64],
        pair_counts: &mut AHashMap<Pair, i64>,
        where_to_update: &mut AHashMap<Pair, AHashSet<usize>>,
    ) -> (i64, Vec<Pair>) {
        let positions = match where_to_update.remove(&pair) {
            Some(pos) => pos,
            None => return (0, Vec::new()),
        };

        // --- Parallel phase: merge words at each position ---
        // Safety: same pattern as standard BPE (trainer.rs:521-544).
        // Each position appears at most once (AHashSet), so no two threads
        // mutate the same Word.
        let words_len = words.len();
        // FIXME: doesn't look great
        struct WordPtr(*mut Word);
        unsafe impl Sync for WordPtr {}
        let word_start = WordPtr(words.as_mut_ptr());

        #[allow(clippy::type_complexity)]
        let changes: Vec<(Vec<(Pair, i32)>, usize, i64)> = positions
            .par_iter()
            .map(|&i| unsafe {
                // Edition ≥2021 closures capture the `.0` field (a non-Sync raw
                // pointer) unless we force whole-struct capture of the Sync wrapper.
                let word_start = &word_start;
                assert!(i < words_len);
                let word = word_start.0.add(i);
                let old_len = (*word).get_chars().len() as i64;
                let merge_changes = (*word).merge(pair.0, pair.1, new_token_id, max_token_length);
                let new_len = (*word).get_chars().len() as i64;
                let reduction = (old_len - new_len) * counts[i] as i64;
                (merge_changes, i, reduction)
            })
            .collect();

        // --- Sequential phase: apply changes to pair_counts + where_to_update ---
        let mut length_reduction: i64 = 0;
        let mut changed_pairs = Vec::new();
        for (merge_changes, iw, reduction) in changes {
            length_reduction += reduction;
            for (change_pair, change) in merge_changes {
                let count = change as i64 * counts[iw] as i64;
                *pair_counts.entry(change_pair).or_default() += count;
                if change > 0 {
                    where_to_update.entry(change_pair).or_default().insert(iw);
                }
                changed_pairs.push(change_pair);
            }
        }

        pair_counts.insert(pair, 0);
        (length_reduction, changed_pairs)
    }
}

#[cfg(test)]
thread_local! {
    /// Tests: train with the reference loop instead of the fixed-coordinate engine.
    static REFERENCE_LOOP: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::assert_matches;
    use tk_encode::models::bpe::{BPE, BpeConfig};

    /// The trained vocabulary, and each merge written as `"a b"`.
    fn train(trainer: &ParityBpeTrainer) -> (Vocab, Vec<String>) {
        let (vocab, merges, _) = trainer.do_train().unwrap();
        let merges = merges
            .into_iter()
            .map(|(a, b)| format!("{a} {b}"))
            .collect();
        (vocab, merges)
    }

    #[test]
    fn test_parity_base_exact_merges() {
        // Symmetric two-language data, no dev set.
        // Lang 0: "aabb" x10, Lang 1: "ccdd" x10
        let lang0: AHashMap<CompactString, u64> =
            [("aabb".into(), 10u64)].iter().cloned().collect();
        let lang1: AHashMap<CompactString, u64> =
            [("ccdd".into(), 10u64)].iter().cloned().collect();

        let mut trainer = ParityBpeTrainer::builder()
            .show_progress(false)
            .min_frequency(1)
            .num_merges(6)
            .variant(ParityVariant::Base)
            .build();

        trainer.feed_language(0, lang0);
        trainer.feed_language(1, lang1);

        let (vocab, merge_strings) = train(&trainer);

        // Languages are tied in length, so lang 0 goes first (lower index wins ties).
        // String-based tie-breaking: pairs compared as string tuples.
        // Lang 0: "b b" > "a a" alphabetically → "b b" first, then "a bb".
        // Lang 1: "d d" > "c c" → "d d" first, then "c dd".
        assert_eq!(
            merge_strings,
            vec!["b b", "d d", "a bb", "c dd", "a abb", "c cdd"],
            "expected alternating merges; got {:?}",
            merge_strings
        );
        assert_matches!(
            vocab.get("aabb"),
            Some(_),
            "final token 'aabb' should be in vocab"
        );
        assert_matches!(
            vocab.get("ccdd"),
            Some(_),
            "final token 'ccdd' should be in vocab"
        );
    }

    #[test]
    fn test_total_symbols_targets_full_vocab_size() {
        // total_symbols=true reinterprets `num_merges` as the TOTAL target vocab
        // size (special tokens + alphabet + merges), not a raw merge count.
        // Invariant: a total_symbols=true run with target (reference_vocab +
        // n_specials) yields exactly that many tokens and the same number of
        // merges as a reference run with total_symbols=false and num_merges = M.
        // Holds regardless of how many merges the data can supply, since both
        // runs share the same data and selection.
        fn data() -> (AHashMap<CompactString, u64>, AHashMap<CompactString, u64>) {
            let lang0: AHashMap<CompactString, u64> = [
                ("aabb".into(), 10u64),
                ("abab".into(), 7u64),
                ("baba".into(), 5u64),
            ]
            .iter()
            .cloned()
            .collect();
            let lang1: AHashMap<CompactString, u64> = [
                ("ccdd".into(), 10u64),
                ("cdcd".into(), 7u64),
                ("dcdc".into(), 5u64),
            ]
            .iter()
            .cloned()
            .collect();
            (lang0, lang1)
        }

        const M: usize = 4;
        const N_SPECIALS: usize = 3;

        // Reference: plain merge count, no specials, no total_symbols.
        let (l0, l1) = data();
        let mut t_ref = ParityBpeTrainer::builder()
            .show_progress(false)
            .min_frequency(1)
            .num_merges(M)
            .variant(ParityVariant::Base)
            .build();
        t_ref.feed_language(0, l0);
        t_ref.feed_language(1, l1);
        let (vocab_ref, ref_merges) = train(&t_ref);
        let ref_vocab = vocab_ref.len();

        // total_symbols run: target = ref_vocab + N_SPECIALS, with that many
        // special tokens added. Final vocab must equal the target exactly.
        let specials: Vec<AddedToken> = (0..N_SPECIALS)
            .map(|i| AddedToken::from(format!("<sp{i}>"), true))
            .collect();
        let target = ref_vocab + N_SPECIALS;

        let (l0, l1) = data();
        let mut t_ts = ParityBpeTrainer::builder()
            .show_progress(false)
            .min_frequency(1)
            .num_merges(target)
            .total_symbols(true)
            .special_tokens(specials)
            .variant(ParityVariant::Base)
            .build();
        t_ts.feed_language(0, l0);
        t_ts.feed_language(1, l1);
        let (vocab_ts, ts_merges) = train(&t_ts);

        assert_eq!(
            vocab_ts.len(),
            target,
            "total_symbols=true should make final vocab == target {target}, got {}",
            vocab_ts.len()
        );
        assert_eq!(
            ts_merges.len(),
            ref_merges.len(),
            "total_symbols should subtract the base symbols, leaving the same \
             merge count as the reference run"
        );
    }

    #[test]
    fn test_parity_base_dev_drives_selection() {
        // Asymmetric training data with inverted dev data.
        // Train lang 0 is larger, but dev lang 1 is larger — dev should win.
        let train0: AHashMap<CompactString, u64> = [("ab".into(), 10u64)].iter().cloned().collect();
        let train1: AHashMap<CompactString, u64> = [("cd".into(), 5u64)].iter().cloned().collect();

        // Dev inverts the priority: lang 1 has more data
        let dev0: AHashMap<CompactString, u64> = [("ab".into(), 1u64)].iter().cloned().collect();
        let dev1: AHashMap<CompactString, u64> = [("cd".into(), 10u64)].iter().cloned().collect();

        let mut trainer = ParityBpeTrainer::builder()
            .show_progress(false)
            .min_frequency(1)
            .num_merges(2)
            .variant(ParityVariant::Base)
            .build();

        trainer.feed_language(0, train0);
        trainer.feed_language(1, train1);
        trainer.feed_dev_language(0, dev0);
        trainer.feed_dev_language(1, dev1);

        let (_, merge_strings) = train(&trainer);

        // Dev lengths: lang 0 = 2 chars, lang 1 = 20 chars
        // Lang 1 selected first despite smaller training data
        // 'c' + 'd' -> 'cd' (lang 1 first)
        // 'a' + 'b' -> 'ab' (lang 0 second)
        assert_eq!(
            merge_strings,
            vec!["c d", "a b"],
            "dev set should drive language selection: lang 1 first"
        );
    }

    #[test]
    fn test_parity_window_ensures_fairness() {
        // Highly asymmetric data: lang 0 dominates in length.
        // Base would give lang 0 all its merges first.
        // Window (alpha=1.0, window_size=2) forces lang 1 to get turns earlier.
        //
        // threshold = alpha / num_langs = 1.0 / 2 = 0.5
        // After lang 0 fills >50% of the window, it gets masked.
        let lang0: AHashMap<CompactString, u64> =
            [("aabb".into(), 100u64)].iter().cloned().collect();
        let lang1: AHashMap<CompactString, u64> = [("ccdd".into(), 1u64)].iter().cloned().collect();

        // Base variant: lang 0 monopolizes until exhausted
        let mut trainer = ParityBpeTrainer::builder()
            .show_progress(false)
            .min_frequency(1)
            .num_merges(6)
            .variant(ParityVariant::Base)
            .build();
        trainer.feed_language(0, lang0.clone());
        trainer.feed_language(1, lang1.clone());
        let (_, base_merges) = train(&trainer);
        // Base: lang 0 always longest, takes all 3 merges before lang 1 gets any.
        // String-based tie-breaking: "b b" > "a a", so "b b" first.
        assert_eq!(
            base_merges,
            vec!["b b", "a bb", "a abb", "d d", "c dd", "c cdd"],
            "Base should let lang 0 monopolize merges"
        );

        // Window variant: forces interleaving
        let mut trainer = ParityBpeTrainer::builder()
            .show_progress(false)
            .min_frequency(1)
            .num_merges(6)
            .variant(ParityVariant::Window)
            .window_size(2)
            .alpha(1.0)
            .build();
        trainer.feed_language(0, lang0);
        trainer.feed_language(1, lang1);
        let (_, window_merges) = train(&trainer);
        // Window: after 2 consecutive lang 0 picks, ratio=2/2=1.0 > 0.5 threshold,
        // so lang 0 is masked and lang 1 gets a turn at step 3 instead of step 4.
        assert_eq!(
            window_merges,
            vec!["b b", "a bb", "d d", "a abb", "c dd", "c cdd"],
            "Window should force lang 1's first merge earlier than Base"
        );
        // Key difference: lang 1's first merge is at index 2 (Window) vs 3 (Base)
        assert_ne!(
            base_merges, window_merges,
            "Window and Base should produce different merge orders"
        );
    }

    #[test]
    fn test_parity_exhausted_language_continues() {
        // Lang 0 has only 1 possible pair ("a"+"b"), lang 1 has 3 ("e"+"f", "d"+"ef", "c"+"def").
        // No dev set — training data lengths drive language selection.
        // Training should skip exhausted lang 0 and continue with lang 1.
        let lang0: AHashMap<CompactString, u64> = [("ab".into(), 10u64)].iter().cloned().collect();
        let lang1: AHashMap<CompactString, u64> =
            [("cdef".into(), 10u64)].iter().cloned().collect();

        let mut trainer = ParityBpeTrainer::builder()
            .show_progress(false)
            .min_frequency(1)
            .num_merges(10) // request more merges than possible
            .variant(ParityVariant::Base)
            .build();

        trainer.feed_language(0, lang0);
        trainer.feed_language(1, lang1);

        let (_, merge_strings) = train(&trainer);

        // Lang 1 selected first (longer: 4*10=40 vs 2*10=20)
        // String-based tie-breaking: "e f" > "d e" > "c d" alphabetically
        // 'e' + 'f' -> 'ef' (lang 1, length now 3*10=30)
        // Lang 1 still longer (30 vs 20), selected again:
        // 'd' + 'ef' -> 'def' (lang 1, length now 2*10=20)
        // Tied at 20, lang 0 wins by index:
        // 'a' + 'b' -> 'ab' (lang 0, now exhausted)
        // Lang 0 exhausted, skip to lang 1:
        // 'c' + 'def' -> 'cdef' (lang 1)
        // Only 4 merges possible despite requesting 10
        assert_eq!(
            merge_strings,
            vec!["e f", "d ef", "a b", "c def"],
            "should produce exactly 4 merges; exhausted lang 0 skipped"
        );
    }

    #[test]
    fn test_parity_global_merges() {
        // Same data trained with global_merges=1 vs global_merges=0.
        // Global warmup uses concatenated statistics, changing merge order.
        let make_data = || {
            let lang0: AHashMap<CompactString, u64> = [("ab".into(), 5u64), ("cd".into(), 1)]
                .iter()
                .cloned()
                .collect();
            let lang1: AHashMap<CompactString, u64> = [("ab".into(), 1u64), ("cd".into(), 5)]
                .iter()
                .cloned()
                .collect();
            (lang0, lang1)
        };

        // With global_merges=1: first merge uses global stats (ab:6, cd:6 — tied,
        // 'c'+'d' wins alphabetically), then per-language for the rest.
        let (lang0, lang1) = make_data();
        let mut trainer = ParityBpeTrainer::builder()
            .show_progress(false)
            .min_frequency(1)
            .num_merges(2)
            .global_merges(1)
            .variant(ParityVariant::Base)
            .build();
        trainer.feed_language(0, lang0);
        trainer.feed_language(1, lang1);
        let (_, merge_strings) = train(&trainer);
        assert_eq!(
            merge_strings,
            vec!["c d", "a b"],
            "global merge should pick 'c d' first (alphabetic tie-break)"
        );

        // With global_merges=0: per-language from the start.
        // Lang 0 selected first (longer: 5*2+1*2=12 vs 1*2+5*2=12 — tied,
        // lang 0 wins by index), lang 0's best pair is "ab" (freq 5).
        let (lang0, lang1) = make_data();
        let mut trainer = ParityBpeTrainer::builder()
            .show_progress(false)
            .min_frequency(1)
            .num_merges(2)
            .global_merges(0)
            .variant(ParityVariant::Base)
            .build();
        trainer.feed_language(0, lang0);
        trainer.feed_language(1, lang1);
        let (_, merge_strings) = train(&trainer);
        assert_eq!(
            merge_strings,
            vec!["a b", "c d"],
            "without global merges, lang 0 picks 'a b' first"
        );
    }

    #[test]
    fn test_parity_global_merges_many_merges_on_realistic_data() {
        // Stress test: many global merges on a corpus with enough pair variety
        // that the incremental-update logic is meaningfully exercised. Verifies
        // that after the global-merge heap fix, a multi-merge run still produces
        // the expected merges in the right order (highest global sum first,
        // alphabetic tie-break) and that per-language accounting remains
        // consistent when merges are driven by the global heap.
        //
        // Setup (two languages sharing some pairs, differing in others):
        //   lang 0: "abab" x10, "xyxy" x5
        //   lang 1: "abab" x5,  "xyxy" x10
        //
        // Global counts after initial char split (per (pair, lang0, lang1, total)):
        //   (a,b): 20, 10 → 30   <- tie with (x,y), "xy" wins alphabetically
        //   (b,a): 10,  5 → 15
        //   (x,y): 10, 20 → 30   <- tied with (a,b); alphabetic tie-break picks this
        //   (y,x):  5, 10 → 15
        // First global merge should be "x y" (alphabetic tie-break).
        // After that: (x,y) removed, (a,b) still 30 → "a b".
        let lang0: AHashMap<CompactString, u64> = [("abab".into(), 10u64), ("xyxy".into(), 5)]
            .iter()
            .cloned()
            .collect();
        let lang1: AHashMap<CompactString, u64> = [("abab".into(), 5u64), ("xyxy".into(), 10)]
            .iter()
            .cloned()
            .collect();

        // Run with global_merges=4 — forces the first four merges through the
        // global heap path, then the rest (if any) fall back to per-language.
        let mut trainer = ParityBpeTrainer::builder()
            .show_progress(false)
            .min_frequency(1)
            .num_merges(4)
            .global_merges(4)
            .variant(ParityVariant::Base)
            .build();
        trainer.feed_language(0, lang0.clone());
        trainer.feed_language(1, lang1.clone());
        let (vocab, merges) = train(&trainer);

        // The setup is fully deterministic, so assert the entire merge
        // sequence — the incremental global-heap update is exactly the
        // logic under test, so it must be pinned past the first two merges.
        //
        // Global sums drive selection; ties broken by larger str_key
        // (max(count, pair) — matches the Python reference):
        //   1. (a,b)=30 vs (x,y)=30 → "x y"  ("x">"a")           → token "xy"
        //   2. (a,b)=30 (now max)            → "a b"             → token "ab"
        //   3. (ab,ab)=15 vs (xy,xy)=15 → "xy xy" ("xy">"ab")    → token "xyxy"
        //   4. (ab,ab)=15 (now max)          → "ab ab"           → token "abab"
        assert_eq!(
            merges,
            &["x y", "a b", "xy xy", "ab ab"],
            "global heap must drive the full deterministic merge sequence \
             (count desc, str_key desc tie-break) across incremental updates"
        );
        // Sanity-check the resulting vocabulary contains every merged token.
        for tok in ["xy", "ab", "xyxy", "abab"] {
            assert_matches!(
                vocab.get(tok),
                Some(_),
                "final vocab should contain merged token {:?}",
                tok
            );
        }
    }

    #[test]
    fn test_parity_min_frequency() {
        // Lang 0: "ab" x10 (pair freq 10), "cd" x3 (pair freq 3 — below threshold)
        // Lang 1: "ef" x10, "gh" x10
        // min_frequency=5 filters out "cd" pair
        let lang0: AHashMap<CompactString, u64> = [("ab".into(), 10u64), ("cd".into(), 3)]
            .iter()
            .cloned()
            .collect();
        let lang1: AHashMap<CompactString, u64> = [("ef".into(), 10u64), ("gh".into(), 10)]
            .iter()
            .cloned()
            .collect();

        let mut trainer = ParityBpeTrainer::builder()
            .show_progress(false)
            .min_frequency(5)
            .num_merges(10)
            .variant(ParityVariant::Base)
            .build();

        trainer.feed_language(0, lang0);
        trainer.feed_language(1, lang1);

        let (vocab, merge_strings) = train(&trainer);

        // Lang 1 total length: 10*2 + 10*2 = 40, Lang 0: 10*2 + 3*2 = 26
        // Lang 1 first: 'g'+'h' -> 'gh' (freq 10, tied with 'ef'; 'g'>'e' — actually
        // the trainer picks highest freq first, both 10; tie-break by pair)
        // Lang 0: 'a'+'b' -> 'ab' (freq 10; 'cd' freq 3 < min_frequency=5, filtered)
        // Lang 1: 'e'+'f' -> 'ef' (freq 10)
        // Lang 0 exhausted (only valid pair was "ab"), all done
        assert_eq!(
            merge_strings.len(),
            3,
            "expected 3 merges; 'cd' pair (freq 3) should be filtered by min_frequency=5"
        );
        assert!(
            merge_strings.contains(&"a b".to_string()),
            "'a b' merge should be present"
        );
        assert!(
            merge_strings.contains(&"e f".to_string()),
            "'e f' merge should be present"
        );
        assert!(
            merge_strings.contains(&"g h".to_string()),
            "'g h' merge should be present"
        );
        assert_matches!(
            vocab.get("cd"),
            None,
            "'cd' should NOT be in vocab (pair freq 3 < min_frequency 5)"
        );
    }

    #[test]
    fn test_ratio_base_favors_high_ratio_language() {
        // Lang 0: "aabb" x10, ratio=1.0; Lang 1: "ccdd" x10, ratio=2.0
        // Lang 1 needs more compression → gets lower adjusted value → selected first
        // adjusted = [(init/cur)/ratio_i]: initially [1.0, 0.5], lang 1 wins.
        // After 2 merges on lang 1 (c c, d d): adjusted ties at [1.0, 1.0] → lang 0.
        // Then lang 1 finishes with "cc dd".
        let lang0: AHashMap<CompactString, u64> =
            [("aabb".into(), 10u64)].iter().cloned().collect();
        let lang1: AHashMap<CompactString, u64> =
            [("ccdd".into(), 10u64)].iter().cloned().collect();

        let mut trainer = ParityBpeTrainer::builder()
            .show_progress(false)
            .min_frequency(1)
            .num_merges(4)
            .variant(ParityVariant::Base)
            .ratio(vec![1.0, 2.0])
            .build();

        trainer.feed_language(0, lang0);
        trainer.feed_language(1, lang1);

        let (_, merge_strings) = train(&trainer);

        assert_eq!(
            merge_strings,
            vec!["d d", "c dd", "b b", "c cdd"],
            "high-ratio language should be selected first"
        );
    }

    #[test]
    fn test_ratio_equal_ratios_matches_no_ratio_symmetric() {
        // Symmetric data: both langs "aabb" x10, ratio=[1.0, 1.0].
        // With equal ratios and equal initial lengths, ratio mode should produce
        // the same merge order as no-ratio mode.
        let make_data = || {
            let lang0: AHashMap<CompactString, u64> =
                [("aabb".into(), 10u64)].iter().cloned().collect();
            let lang1: AHashMap<CompactString, u64> =
                [("ccdd".into(), 10u64)].iter().cloned().collect();
            (lang0, lang1)
        };

        // No-ratio mode
        let (lang0, lang1) = make_data();
        let mut trainer = ParityBpeTrainer::builder()
            .show_progress(false)
            .min_frequency(1)
            .num_merges(6)
            .variant(ParityVariant::Base)
            .build();
        trainer.feed_language(0, lang0);
        trainer.feed_language(1, lang1);
        let (_, no_ratio_merges) = train(&trainer);

        // Ratio mode with equal ratios
        let (lang0, lang1) = make_data();
        let mut trainer = ParityBpeTrainer::builder()
            .show_progress(false)
            .min_frequency(1)
            .num_merges(6)
            .variant(ParityVariant::Base)
            .ratio(vec![1.0, 1.0])
            .build();
        trainer.feed_language(0, lang0);
        trainer.feed_language(1, lang1);
        let (_, ratio_merges) = train(&trainer);

        assert_eq!(
            no_ratio_merges, ratio_merges,
            "equal ratios with symmetric data should match no-ratio mode"
        );
    }

    #[test]
    fn test_ratio_asymmetric_data_compensated_by_ratio() {
        // Lang 0: "ab" x100 (ratio=1.0), Lang 1: "cd" x10 (ratio=0.5)
        // Despite lang 1 having much less data, its low ratio means it's "already ahead".
        // adjusted[0] = (200/200)/1.0 = 1.0, adjusted[1] = (20/20)/0.5 = 2.0
        // → lang 0 selected first.
        let lang0: AHashMap<CompactString, u64> = [("ab".into(), 100u64)].iter().cloned().collect();
        let lang1: AHashMap<CompactString, u64> = [("cd".into(), 10u64)].iter().cloned().collect();

        let mut trainer = ParityBpeTrainer::builder()
            .show_progress(false)
            .min_frequency(1)
            .num_merges(2)
            .variant(ParityVariant::Base)
            .ratio(vec![1.0, 0.5])
            .build();

        trainer.feed_language(0, lang0);
        trainer.feed_language(1, lang1);

        let (_, merge_strings) = train(&trainer);

        assert_eq!(
            merge_strings,
            vec!["a b", "c d"],
            "lang 0 should go first despite smaller lang 1 data because ratio=0.5 marks lang 1 as ahead"
        );
    }

    #[test]
    fn test_ratio_window_variant() {
        // Lang 0: "aabb" x10 (ratio=1.0), Lang 1: "ccdd" x10 (ratio=3.0)
        // window_size=2, alpha=1.0. threshold = 1.0/2 = 0.5.
        // Lang 1 dominates initial selections (lower adjusted), but after 2 picks
        // its window ratio = 2/2 = 1.0 > 0.5 → masked, forcing lang 0 at merge 3.
        let lang0: AHashMap<CompactString, u64> =
            [("aabb".into(), 10u64)].iter().cloned().collect();
        let lang1: AHashMap<CompactString, u64> =
            [("ccdd".into(), 10u64)].iter().cloned().collect();

        let mut trainer = ParityBpeTrainer::builder()
            .show_progress(false)
            .min_frequency(1)
            .num_merges(4)
            .variant(ParityVariant::Window)
            .window_size(2)
            .alpha(1.0)
            .ratio(vec![1.0, 3.0])
            .build();

        trainer.feed_language(0, lang0);
        trainer.feed_language(1, lang1);

        let (_, merge_strings) = train(&trainer);

        // Merge 1-2: lang 1 (lower adjusted). Merge 3: window masks lang 1, forces lang 0.
        // Merge 4: lang 1 unmasked, finishes with "c cdd".
        assert_eq!(
            merge_strings,
            vec!["d d", "c dd", "b b", "c cdd"],
            "window should force lang 0 at merge 3 despite lang 1 having lower adjusted value"
        );
        // Verify the window masking actually mattered: merge 3 is from lang 0
        assert_eq!(
            merge_strings[2], "b b",
            "merge 3 should be from lang 0 due to window masking"
        );
    }

    #[test]
    fn test_parity_partial_dev_files() {
        // 3 languages, only langs 0 and 2 have dev data.
        // Should not panic and should use dev lengths for selection.
        let train0: AHashMap<CompactString, u64> = [("ab".into(), 10u64)].iter().cloned().collect();
        let train1: AHashMap<CompactString, u64> = [("cd".into(), 10u64)].iter().cloned().collect();
        let train2: AHashMap<CompactString, u64> = [("ef".into(), 10u64)].iter().cloned().collect();

        // Dev only for langs 0 and 2; lang 2 has more dev data → selected first
        let dev0: AHashMap<CompactString, u64> = [("ab".into(), 1u64)].iter().cloned().collect();
        let dev2: AHashMap<CompactString, u64> = [("ef".into(), 10u64)].iter().cloned().collect();

        let mut trainer = ParityBpeTrainer::builder()
            .show_progress(false)
            .min_frequency(1)
            .num_merges(3)
            .variant(ParityVariant::Base)
            .build();

        trainer.feed_language(0, train0);
        trainer.feed_language(1, train1);
        trainer.feed_language(2, train2);
        trainer.feed_dev_language(0, dev0);
        trainer.feed_dev_language(2, dev2);

        let (_, merge_strings) = train(&trainer);

        // Lang 2 has most dev data (20 chars), selected first: e+f -> ef
        // Lang 0 has some dev data (2 chars), lang 1 has none (0 chars)
        // After lang 2 merge, dev lengths: [2, 0, 10]
        // Lang 2 still highest → but it's exhausted after 1 merge
        // Lang 0 next (2 > 0): a+b -> ab
        // Lang 1 last: c+d -> cd
        assert_eq!(merge_strings.len(), 3, "all 3 merges should complete");
        assert_eq!(merge_strings[0], "e f", "lang 2 (most dev data) first");
    }

    #[test]
    fn test_trained_model_builds_a_pipeline_bpe() {
        let lang0: AHashMap<CompactString, u64> = [("ab".into(), 10u64)].iter().cloned().collect();
        let lang1: AHashMap<CompactString, u64> = [("cd".into(), 10u64)].iter().cloned().collect();

        let mut trainer = ParityBpeTrainer::builder()
            .show_progress(false)
            .min_frequency(1)
            .num_merges(2)
            .variant(ParityVariant::Base)
            .build();

        trainer.feed_language(0, lang0);
        trainer.feed_language(1, lang1);

        let (vocab, merges, _) = trainer.do_train().unwrap();
        let mut config = BpeConfig::default();
        config.vocab = vocab.clone();
        config.merges = merges.clone();
        let model = BPE::from_config(config).unwrap();

        let config = model.to_config().unwrap();
        assert_eq!(config.vocab, vocab);
        assert_eq!(config.merges, merges);
    }

    #[test]
    fn test_ratio_length_mismatch_error() {
        let lang0: AHashMap<CompactString, u64> = [("ab".into(), 10u64)].iter().cloned().collect();

        let mut trainer = ParityBpeTrainer::builder()
            .show_progress(false)
            .num_merges(1)
            .ratio(vec![1.0, 2.0, 3.0]) // 3 ratios but only 1 language
            .build();

        trainer.feed_language(0, lang0);

        let result = trainer.do_train();
        assert!(
            result.is_err(),
            "should fail when ratio length != num_langs"
        );
    }

    #[test]
    fn test_compact_engine_matches_reference_loop() {
        // Pseudo-random words over a small alphabet in 3 languages: the compact engine must match the reference
        // loop merge for merge, vocabulary included, with every option.
        let mut x: u64 = 12345;
        let mut rnd = |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % n
        };
        let alpha = ["a", "b", "c", "d", "é", "ж", "z"];
        let mut gen_lang = |skew: u64, words: usize| {
            let mut m: AHashMap<CompactString, u64> = AHashMap::new();
            for _ in 0..words {
                let len = 1 + rnd(8) as usize;
                let w: String = (0..len)
                    .map(|_| alpha[((rnd(7) + skew) % 7).min(rnd(7)) as usize])
                    .collect();
                *m.entry(w.into()).or_default() += 1 + rnd(20);
            }
            m
        };
        let train_words: Vec<_> = (0..3).map(|l| gen_lang(l, 400)).collect();
        let dev_words: Vec<_> = (0..3).map(|l| gen_lang(l + 1, 60)).collect();
        let configs: Vec<(&str, ParityBpeTrainerBuilder, bool)> = vec![
            ("base+dev", ParityBpeTrainer::builder(), true),
            ("base, no dev", ParityBpeTrainer::builder(), false),
            ("window+dev", ParityBpeTrainer::builder().variant(ParityVariant::Window).window_size(5), true),
            ("global+dev", ParityBpeTrainer::builder().global_merges(30), true),
            ("ratio", ParityBpeTrainer::builder().ratio(vec![1.0, 1.5, 0.8]), false),
            ("min_frequency", ParityBpeTrainer::builder().min_frequency(40), true),
            ("prefix+dev", ParityBpeTrainer::builder().continuing_subword_prefix("##".into()), true),
            ("suffix+dev", ParityBpeTrainer::builder().end_of_word_suffix("</w>".into()), true),
            (
                "prefix+suffix, ratio",
                ParityBpeTrainer::builder()
                    .continuing_subword_prefix("##".into())
                    .end_of_word_suffix("</w>".into())
                    .ratio(vec![1.0, 1.5, 0.8]),
                false,
            ),
            ("limit_alphabet+dev", ParityBpeTrainer::builder().limit_alphabet(5), true),
            ("limit_alphabet, no dev", ParityBpeTrainer::builder().limit_alphabet(4), false),
            ("max_token_length 3+dev", ParityBpeTrainer::builder().max_token_length(Some(3)), true),
            ("max_token_length 4, no dev", ParityBpeTrainer::builder().max_token_length(Some(4)), false),
            ("max_token_length 2, window", ParityBpeTrainer::builder().max_token_length(Some(2)).variant(ParityVariant::Window).window_size(5), true),
            ("max_token_length 5, global", ParityBpeTrainer::builder().max_token_length(Some(5)).global_merges(30), true),
            (
                "all four+dev",
                ParityBpeTrainer::builder()
                    .continuing_subword_prefix("##".into())
                    .end_of_word_suffix("</w>".into())
                    .limit_alphabet(5)
                    .max_token_length(Some(4)),
                true,
            ),
        ];
        for (name, builder, with_dev) in configs {
            let builder = builder.show_progress(false).num_merges(300);
            let mut fast = builder.build();
            let mut slow = fast.clone();
            for (l, w) in train_words.iter().enumerate() {
                fast.feed_language(l, w.clone());
                slow.feed_language(l, w.clone());
                if with_dev {
                    fast.feed_dev_language(l, dev_words[l].clone());
                    slow.feed_dev_language(l, dev_words[l].clone());
                }
            }
            let (fv, fm) = train(&fast);
            REFERENCE_LOOP.with(|r| r.set(true));
            let (sv, sm) = train(&slow);
            REFERENCE_LOOP.with(|r| r.set(false));
            assert!(fm.len() > 10, "{name}: only {} merges", fm.len());
            assert_eq!(fm, sm, "{name}: merges differ");
            assert_eq!(fv, sv, "{name}: vocabularies differ");
        }
    }
}
