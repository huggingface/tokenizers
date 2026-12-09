use crate::Trainer;
use ahash::{AHashMap, AHashSet};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::convert::Infallible;
use tk_encode::Result;
use tk_encode::models::wordlevel::WordLevel;
use tk_encode::vocab::bucket_added_vocabulary::AddedToken;

#[non_exhaustive]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WordLevelTrainer {
    /// The minimum frequency a word must have to be part of the vocabulary
    pub min_frequency: u64,
    /// The target vocabulary size
    pub vocab_size: usize,
    /// Whether to show progress while training
    pub show_progress: bool,
    /// A list of special tokens that the model should know of
    #[serde(with = "crate::added_token_serde")]
    pub special_tokens: Vec<AddedToken>,

    words: AHashMap<String, u64>,
}

/// Builds a [`WordLevelTrainer`]. Every field has a default, so `build` cannot fail -- the
/// [`Infallible`] error is kept only so callers can go on writing `.build().unwrap()`.
#[derive(Debug, Clone, Default)]
pub struct WordLevelTrainerBuilder {
    min_frequency: Option<u64>,
    vocab_size: Option<usize>,
    show_progress: Option<bool>,
    special_tokens: Option<Vec<AddedToken>>,
}

impl WordLevelTrainerBuilder {
    pub fn min_frequency(&mut self, min_frequency: u64) -> &mut Self {
        self.min_frequency = Some(min_frequency);
        self
    }

    pub fn vocab_size(&mut self, vocab_size: usize) -> &mut Self {
        self.vocab_size = Some(vocab_size);
        self
    }

    pub fn show_progress(&mut self, show_progress: bool) -> &mut Self {
        self.show_progress = Some(show_progress);
        self
    }

    pub fn special_tokens(&mut self, special_tokens: Vec<AddedToken>) -> &mut Self {
        self.special_tokens = Some(special_tokens);
        self
    }

    pub fn build(&self) -> std::result::Result<WordLevelTrainer, Infallible> {
        Ok(WordLevelTrainer {
            min_frequency: self.min_frequency.unwrap_or(0),
            vocab_size: self.vocab_size.unwrap_or(30_000),
            show_progress: self.show_progress.unwrap_or(true),
            special_tokens: self.special_tokens.clone().unwrap_or_default(),
            words: AHashMap::new(),
        })
    }
}

impl Default for WordLevelTrainer {
    fn default() -> Self {
        Self::builder().build().unwrap()
    }
}

impl WordLevelTrainer {
    pub fn builder() -> WordLevelTrainerBuilder {
        WordLevelTrainerBuilder::default()
    }

    fn do_train(
        &self,
        word_counts: &AHashMap<String, u64>,
        model: &mut WordLevel,
    ) -> Result<Vec<AddedToken>> {
        let mut ordered_counts = word_counts.iter().collect::<Vec<_>>();

        //sort the word counts first by inverse counts and then by word, in order
        //to keep the sorting deterministic in case of equal counts
        let cmp = |l: &(&String, &u64), r: &(&String, &u64)| -> Ordering {
            let count_comp: Ordering = l.1.cmp(r.1);
            if count_comp != Ordering::Equal {
                return count_comp.reverse();
            }
            l.0.cmp(r.0)
        };

        ordered_counts.sort_by(cmp);

        // A word that is also a special token must keep the special token's id instead of
        // taking a second one, otherwise the vocab ends up with unused ids.
        let mut seen = AHashSet::new();
        *model = WordLevel::builder()
            .vocab(
                self.special_tokens
                    .iter()
                    .map(|token| token.content.clone())
                    .chain(
                        ordered_counts
                            .into_iter()
                            .filter(|(_, n)| **n >= self.min_frequency)
                            .map(|(w, _)| w.to_owned()),
                    )
                    .filter(|w| seen.insert(w.clone()))
                    .take(self.vocab_size)
                    .enumerate()
                    .map(|(i, w)| (w, i as u32)),
            )
            .unk_token(model.unk_token().to_owned())
            .build()?;

        Ok(self.special_tokens.clone())
    }
}

impl Trainer for WordLevelTrainer {
    type Model = WordLevel;

    /// Train a WordLevel model
    fn train(&self, model: &mut WordLevel) -> Result<Vec<AddedToken>> {
        self.do_train(&self.words, model)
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
            .par_bridge()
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
    use tk_encode::models::wordlevel::WordLevel;

    #[test]
    fn test_train() {
        let word_counts: AHashMap<String, u64> = [
            ("the".into(), 25),
            ("roses".into(), 22),
            ("are".into(), 24),
            ("red".into(), 12),
            ("voilets".into(), 10),
            ("blue".into(), 16),
        ]
        .iter()
        .cloned()
        .collect();

        let mut trainer = WordLevelTrainer {
            vocab_size: 5,
            ..Default::default()
        };

        let mut model = WordLevel::default();
        trainer.do_train(&word_counts, &mut model).unwrap();
        let expected_vocab: AHashMap<String, u32> = [
            ("the".into(), 0),
            ("are".into(), 1),
            ("roses".into(), 2),
            ("blue".into(), 3),
            ("red".into(), 4),
        ]
        .iter()
        .cloned()
        .collect();
        let actual_vocab: AHashMap<String, u32> =
            model.vocab().map(|(k, v)| (k.to_owned(), v)).collect();
        assert_eq!(actual_vocab, expected_vocab);

        // If we specify a min_frequency
        trainer.min_frequency = 15;
        let mut model = WordLevel::default();
        trainer.do_train(&word_counts, &mut model).unwrap();
        let expected_vocab: AHashMap<String, u32> = [
            ("the".into(), 0),
            ("are".into(), 1),
            ("roses".into(), 2),
            ("blue".into(), 3),
        ]
        .iter()
        .cloned()
        .collect();

        let actual_vocab: AHashMap<String, u32> =
            model.vocab().map(|(k, v)| (k.to_owned(), v)).collect();
        assert_eq!(actual_vocab, expected_vocab);
    }

    #[test]
    fn training_keeps_the_models_unk_token() {
        let word_counts: AHashMap<String, u64> = [("roses".into(), 1)].into_iter().collect();
        let mut model = WordLevel::builder()
            .unk_token("[UNK]".to_string())
            .build()
            .unwrap();
        WordLevelTrainer::default()
            .do_train(&word_counts, &mut model)
            .unwrap();
        assert_eq!(model.unk_token(), "[UNK]");
    }

    #[test]
    fn test_train_special_tokens_in_corpus() {
        let word_counts: AHashMap<String, u64> = [
            ("the".into(), 25),
            ("[UNK]".into(), 3),
            ("roses".into(), 22),
        ]
        .iter()
        .cloned()
        .collect();

        let trainer = WordLevelTrainer {
            special_tokens: vec![
                AddedToken::from("[UNK]", true),
                AddedToken::from("[PAD]", true),
                AddedToken::from("[UNK]", true),
            ],
            ..Default::default()
        };

        let mut model = WordLevel::default();
        trainer.do_train(&word_counts, &mut model).unwrap();
        let expected_vocab: AHashMap<String, u32> = [
            ("[UNK]".into(), 0),
            ("[PAD]".into(), 1),
            ("the".into(), 2),
            ("roses".into(), 3),
        ]
        .iter()
        .cloned()
        .collect();
        let actual_vocab: AHashMap<String, u32> =
            model.vocab().map(|(k, v)| (k.to_owned(), v)).collect();
        assert_eq!(actual_vocab, expected_vocab);
    }
}
