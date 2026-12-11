use crate::pipeline::{self, Token, TrimWhitespace};
use crate::tokenizer::Result;
use ahash::AHashMap;

/// Only the tests name this now: reading a `vocab.json` into one is `tk-convert`'s job.
#[cfg(test)]
type Vocab = AHashMap<String, u32>;

#[derive(thiserror::Error, Debug)]
#[non_exhaustive]
pub enum Error {
    #[error("WordLevel error: Missing [UNK] token from the vocabulary")]
    MissingUnkToken,
}

struct Config {
    vocab: AHashMap<String, u32>,
    unk_token: String,
}

/// A `WordLevelBuilder` can be used to create a `WordLevel`
/// model with a custom configuration.
pub struct WordLevelBuilder {
    config: Config,
}

impl Default for WordLevelBuilder {
    fn default() -> Self {
        Self {
            config: Config {
                vocab: AHashMap::new(),
                unk_token: String::from("<unk>"),
            },
        }
    }
}

impl WordLevelBuilder {
    /// Construct a new `WordLevelBuilder`.
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Set the vocab (token -> ID) mapping.
    #[must_use]
    pub fn vocab(mut self, vocab: impl IntoIterator<Item = (String, u32)>) -> Self {
        self.config.vocab = vocab.into_iter().collect();
        self
    }

    /// Set the `UNK` token for the vocab.
    #[must_use]
    pub fn unk_token(mut self, unk_token: String) -> Self {
        self.config.unk_token = unk_token;
        self
    }

    /// Constructs a `WordLevel` model that uses the `WordLevelBuilder`'s configuration.
    pub fn build(self) -> Result<WordLevel> {
        let vocab_r = self
            .config
            .vocab
            .iter()
            .map(|(key, val)| (*val, key.to_owned()))
            .collect();

        Ok(WordLevel {
            vocab: self.config.vocab,
            vocab_r,
            unk_token: self.config.unk_token,
        })
    }
}

#[derive(PartialEq, Clone, Eq)]
pub struct WordLevel {
    vocab: AHashMap<String, u32>,
    /// The inverse of `vocab`, which [`WordLevelBuilder::build`] derives from it.
    vocab_r: AHashMap<u32, String>,
    unk_token: String,
}

impl std::fmt::Debug for WordLevel {
    fn fmt(&self, fmt: &mut std::fmt::Formatter) -> std::fmt::Result {
        fmt.debug_struct("WordLevel")
            .field("unk_token", &self.unk_token)
            .field("vocab", &self.vocab.len())
            .finish()
    }
}

impl WordLevel {
    pub fn builder() -> WordLevelBuilder {
        WordLevelBuilder::new()
    }

    /// Iterate over `(token, id)` entries in the vocabulary.
    pub fn vocab(&self) -> impl ExactSizeIterator<Item = (&str, u32)> + '_ {
        self.vocab.iter().map(|(token, &id)| (token.as_str(), id))
    }

    /// The token a word outside the vocabulary encodes to.
    pub fn unk_token(&self) -> &str {
        &self.unk_token
    }
}

impl Default for WordLevel {
    fn default() -> Self {
        Self {
            vocab: AHashMap::new(),
            vocab_r: AHashMap::new(),
            unk_token: String::from("<unk>"),
        }
    }
}

/// The model methods the pipeline and the readers call. These used to be the legacy
/// `Model` trait; that trait had no implementor left that needed polymorphism, so they are
/// plain inherent methods now and every call site is unchanged.
impl WordLevel {
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.vocab.get(token).copied()
    }

    pub(crate) fn id_to_token(&self, id: u32) -> Option<String> {
        self.vocab_r.get(&id).cloned()
    }

    pub(crate) fn vocab_iter(&self) -> impl Iterator<Item = (String, u32)> + '_ {
        self.vocab.iter().map(|(token, &id)| (token.clone(), id))
    }

    pub fn get_vocab_size(&self) -> usize {
        self.vocab.len()
    }

    fn find_token<'a>(&'a self, sequence: &'a str) -> Result<(u32, &'a str)> {
        if let Some(&id) = self.vocab.get(sequence) {
            Ok((id, sequence))
        } else if let Some(&id) = self.vocab.get(&self.unk_token) {
            Ok((id, &self.unk_token))
        } else {
            Err(Error::MissingUnkToken.into())
        }
    }

    pub(crate) fn tokenize_with_offsets(
        &self,
        sequence: &str,
        output: &mut Vec<Token>,
        offsets: &mut Vec<(usize, usize)>,
        whitespace: Option<&mut Vec<TrimWhitespace>>,
    ) -> Result<()> {
        let (id, spelling) = self.find_token(sequence)?;
        output.push(Token::from(id));
        offsets.push((0, sequence.len()));
        if let Some(whitespace) = whitespace {
            whitespace.push(TrimWhitespace::of(spelling));
        }
        Ok(())
    }
}

impl pipeline::Tokenize for WordLevel {
    type Scratch = ();
    fn init_scratch(&self) -> Self::Scratch {}
    fn tokenize(
        &self,
        sequence: &str,
        _scratch: &mut Self::Scratch,
        output: &mut Vec<pipeline::Token>,
    ) -> Result<()> {
        let (id, _) = self.find_token(sequence)?;
        output.push(Token::from(id));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tokenize(wordlevel: &WordLevel, sequence: &str) -> Result<Vec<u32>> {
        let mut output = Vec::new();
        pipeline::Tokenize::tokenize(wordlevel, sequence, &mut (), &mut output)?;
        Ok(output.iter().map(|token| token.id()).collect())
    }

    #[test]
    fn encodes_a_vocab_holding_every_utf8_byte() {
        let chars = crate::models::chars_covering_every_utf8_byte();
        let vocab: Vocab = chars
            .iter()
            .zip(0u32..)
            .map(|(c, id)| (c.to_string(), id))
            .collect();
        let wordlevel = WordLevelBuilder::default().vocab(vocab).build().unwrap();

        for (c, id) in chars.iter().zip(0u32..) {
            let token = c.to_string();
            let mut output = Vec::new();
            pipeline::Tokenize::tokenize(&wordlevel, &token, &mut (), &mut output).unwrap();
            let ids: Vec<u32> = output.iter().map(|token| token.id()).collect();
            assert_eq!(ids, [id], "{c:?}");
            assert_eq!(wordlevel.token_to_id(&token), Some(id), "{c:?}");
        }
    }

    #[test]
    fn test_tokenize_unk() {
        let vocab: Vocab = [("<unk>".into(), 0), ("a".into(), 1), ("b".into(), 2)]
            .iter()
            .cloned()
            .collect();
        let wordlevel = WordLevelBuilder::default()
            .vocab(vocab)
            .unk_token("<unk>".to_string())
            .build()
            .unwrap();
        assert_eq!(tokenize(&wordlevel, "c").unwrap(), [0]);
        assert_eq!(tokenize(&wordlevel, "a").unwrap(), [1]);
    }

    #[test]
    fn test_tokenize_missing_unk_token() {
        let vocab: Vocab = [("a".into(), 0), ("b".into(), 1)].iter().cloned().collect();
        let wordlevel = WordLevelBuilder::default().vocab(vocab).build().unwrap();
        assert_eq!(tokenize(&wordlevel, "a").unwrap(), [0]);

        let error = tokenize(&wordlevel, "c").err().unwrap();
        assert!(error.is::<Error>());
    }
}
