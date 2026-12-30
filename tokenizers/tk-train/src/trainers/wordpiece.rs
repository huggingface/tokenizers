use std::collections::HashSet;

use crate::Trainer;
use crate::trainers::bpe::{BpeTrainer, BpeTrainerBuilder};
use serde::{Deserialize, Serialize};
use tk_encode::Result;
use tk_encode::models::wordpiece::WordPieceConfig;
use tk_encode::vocab::AddedToken;

/// A `WordPieceTrainerBuilder` can be used to create a `WordPieceTrainer` with a custom
/// configuration.
pub struct WordPieceTrainerBuilder {
    bpe_trainer_builder: BpeTrainerBuilder,
}

impl Default for WordPieceTrainerBuilder {
    fn default() -> Self {
        Self {
            bpe_trainer_builder: BpeTrainerBuilder::new().continuing_subword_prefix("##".into()),
        }
    }
}

impl WordPieceTrainerBuilder {
    /// Constructs a new `WordPieceTrainerBuilder`
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the expected minimum frequency
    #[must_use]
    pub fn min_frequency(mut self, frequency: u64) -> Self {
        self.bpe_trainer_builder = self.bpe_trainer_builder.min_frequency(frequency);
        self
    }

    /// Set the vocabulary size
    #[must_use]
    pub fn vocab_size(mut self, size: usize) -> Self {
        self.bpe_trainer_builder = self.bpe_trainer_builder.vocab_size(size);
        self
    }

    /// Set whether to show progress
    #[must_use]
    pub fn show_progress(mut self, show: bool) -> Self {
        self.bpe_trainer_builder = self.bpe_trainer_builder.show_progress(show);
        self
    }

    /// Set the special tokens
    #[must_use]
    pub fn special_tokens(mut self, tokens: Vec<AddedToken>) -> Self {
        self.bpe_trainer_builder = self.bpe_trainer_builder.special_tokens(tokens);
        self
    }

    /// Set whether to limit the alphabet
    #[must_use]
    pub fn limit_alphabet(mut self, limit: usize) -> Self {
        self.bpe_trainer_builder = self.bpe_trainer_builder.limit_alphabet(limit);
        self
    }

    /// Set the initial alphabet
    #[must_use]
    pub fn initial_alphabet(mut self, alphabet: HashSet<char>) -> Self {
        self.bpe_trainer_builder = self.bpe_trainer_builder.initial_alphabet(alphabet);
        self
    }

    /// Include continuation-prefixed forms of retained initial-alphabet characters,
    /// even if they never appeared as continuations in the training data.
    ///
    /// This is useful with a byte-level alphabet, where every byte may appear after
    /// another byte in an unseen word. Defaults to false.
    #[must_use]
    pub fn include_initial_alphabet_continuations(mut self, include: bool) -> Self {
        self.bpe_trainer_builder = self
            .bpe_trainer_builder
            .include_initial_alphabet_continuations(include);
        self
    }

    /// Set the continuing_subword_prefix
    #[must_use]
    pub fn continuing_subword_prefix(mut self, prefix: String) -> Self {
        self.bpe_trainer_builder = self.bpe_trainer_builder.continuing_subword_prefix(prefix);
        self
    }

    /// Set the end_of_word_suffix
    #[must_use]
    pub fn end_of_word_suffix(mut self, suffix: String) -> Self {
        self.bpe_trainer_builder = self.bpe_trainer_builder.end_of_word_suffix(suffix);
        self
    }

    /// Constructs the final WordPieceTrainer
    pub fn build(self) -> WordPieceTrainer {
        let bpe_trainer = self.bpe_trainer_builder.build();
        WordPieceTrainer { bpe_trainer }
    }
}

/// Trains a `WordPiece` model.
#[derive(Default, Clone, Deserialize, Serialize)]
pub struct WordPieceTrainer {
    bpe_trainer: BpeTrainer,
}

impl WordPieceTrainer {
    pub fn min_frequency(&self) -> u64 {
        self.bpe_trainer.min_frequency
    }

    pub fn vocab_size(&self) -> usize {
        self.bpe_trainer.vocab_size
    }

    pub fn show_progress(&self) -> bool {
        self.bpe_trainer.show_progress
    }

    pub fn special_tokens(&self) -> &[AddedToken] {
        &self.bpe_trainer.special_tokens
    }

    pub fn limit_alphabet(&self) -> Option<usize> {
        self.bpe_trainer.limit_alphabet
    }

    pub fn initial_alphabet(&self) -> impl ExactSizeIterator<Item = char> + '_ {
        self.bpe_trainer.initial_alphabet.iter().copied()
    }

    pub fn include_initial_alphabet_continuations(&self) -> bool {
        self.bpe_trainer.include_initial_alphabet_continuations
    }

    pub fn continuing_subword_prefix(&self) -> Option<&str> {
        self.bpe_trainer.continuing_subword_prefix.as_deref()
    }

    pub fn end_of_word_suffix(&self) -> Option<&str> {
        self.bpe_trainer.end_of_word_suffix.as_deref()
    }

    pub fn builder() -> WordPieceTrainerBuilder {
        WordPieceTrainerBuilder::default()
    }

    pub fn train(&self, model: &mut WordPieceConfig) -> Result<Vec<AddedToken>> {
        // WordPiece reinterprets a trained BPE's vocabulary as its own pieces; the merge list has no
        // meaning here and is dropped. This used to go through `tk_convert`'s `from_bpe`, which
        // built a whole `BPE` to read its vocabulary back off -- `train_vocab` hands over the same
        // vocabulary without building anything.
        let (vocab, _merges, special_tokens) = self.bpe_trainer.train_vocab()?;

        model.vocab = vocab;
        // The continuing_subword_prefix is the only other option to be overridden by the trainer
        if let Some(prefix) = &self.bpe_trainer.continuing_subword_prefix {
            model.continuing_subword_prefix = prefix.clone();
        }

        Ok(special_tokens)
    }
}

impl Trainer for WordPieceTrainer {
    type Model = WordPieceConfig;

    fn train(&self, model: &mut WordPieceConfig) -> Result<Vec<AddedToken>> {
        self.train(model)
    }

    fn should_show_progress(&self) -> bool {
        self.bpe_trainer.should_show_progress()
    }

    fn feed<I, S, F>(&mut self, iterator: I, process: F) -> Result<()>
    where
        I: Iterator<Item = S> + Send,
        S: AsRef<str> + Send,
        F: Fn(&str) -> Result<Vec<String>> + Sync,
    {
        self.bpe_trainer.feed(iterator, process)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tk_encode::models::wordpiece::WordPiece;
    use tk_encode::normalizers::ByteLevel;
    use tk_encode::pipeline::{
        EncodeOptions, Model, Normalizer, PostProcessor, PreTokenizer, Tokenizer,
    };
    use tk_encode::vocab::AddedVocabulary;

    #[test]
    fn initial_alphabet_continuations_encode_unseen_byte_pairs() {
        // U+0739 U+0741 becomes Ü¹Ýģ under the byte-level mapping. None of these
        // characters occurs in the training corpus.
        let text = "\u{0739}\u{0741}";
        let alphabet: HashSet<char> = ['Ü', '¹', 'Ý', 'ģ'].into_iter().collect();
        assert!(
            !WordPieceTrainer::builder()
                .build()
                .include_initial_alphabet_continuations()
        );

        for include in [false, true] {
            let mut trainer = WordPieceTrainer::builder()
                .show_progress(false)
                .special_tokens(vec![AddedToken::from("[UNK]", true)])
                .initial_alphabet(alphabet.clone())
                .include_initial_alphabet_continuations(include)
                .build();
            assert_eq!(trainer.include_initial_alphabet_continuations(), include);
            trainer
                .feed(["a"].into_iter(), |s| Ok(vec![s.to_owned()]))
                .unwrap();
            let mut config = WordPieceConfig::default();
            trainer.train(&mut config).unwrap();

            // The normalizer is applied to original UTF-8 in the public encode path.
            let tokenizer = Tokenizer::from_parts(
                AddedVocabulary::new(),
                vec![Normalizer::ByteLevel(ByteLevel)],
                None,
                PreTokenizer::None,
                Model::WordPiece(WordPiece::from_config(config).unwrap()),
                PostProcessor::default(),
                None,
                Default::default(),
                None,
                None,
            );
            let ids = tokenizer
                .encode(text, &EncodeOptions::no_specials())
                .wait()
                .unwrap();
            let expected = if include {
                ["Ü", "##¹", "##Ý", "##ģ"]
                    .iter()
                    .map(|t| tokenizer.token_to_id(t).unwrap())
                    .collect::<Vec<_>>()
            } else {
                vec![tokenizer.token_to_id("[UNK]").unwrap()]
            };
            assert_eq!(ids[0].ids(), expected.as_slice());
            if include {
                assert_eq!(ids[0].ids(), [3, 6, 8, 9]);
            } else {
                assert_eq!(ids[0].ids(), [0]);
            }
        }
    }
}
