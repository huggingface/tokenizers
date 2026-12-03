//! [WordPiece](https://static.googleusercontent.com/media/research.google.com/en//pubs/archive/37842.pdf)
//! model.

use crate::pipeline::{self, Token, TrimWhitespace};
use crate::tokenizer::Result;
use crate::utils::cache::DEFAULT_CACHE_CAPACITY;
use crate::utils::word_cache::{Lookup, WordCache};
use ahash::AHashMap;
use std::borrow::Cow;
use std::collections::HashMap;
use yada::DoubleArray;
use yada::builder::DoubleArrayBuilder;

#[derive(thiserror::Error, Debug)]
#[non_exhaustive]
pub enum Error {
    #[error("WordPiece error: Missing [UNK] token from the vocabulary")]
    MissingUnkToken,
    #[error("WordPiece error: The vocabulary has no non-empty token")]
    EmptyVocab,
}

type Vocab = AHashMap<String, u32>;

/// The fields of a [`WordPiece`] model in `tokenizer.json`. [`WordPiece::from_config`] builds the
/// model from them.
// There is no way to load a vocabulary from its own files in rc0, in any spelling: `read_file` /
// `read_bytes` / `from_file` for a `vocab.txt`, `from_bytes` for a serialized model (which needs
// serde), and `from_bpe` all lived in the config layer, which is deleted. A `tokenizer.json`
// read by `tk-serialize` is the only route to a model now. See `REQUIRED_FOR_V1.md` §4.
#[derive(Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct WordPieceConfig {
    /// `{"token": id}`, in no particular order.
    pub vocab: Vocab,
    /// The token to emit for a word that cannot be split into vocabulary entries.
    pub unk_token: String,
    /// Prefix carried by every piece that is not the first of its word.
    pub continuing_subword_prefix: String,
    /// A word longer than this, in characters, becomes one unk token.
    pub max_input_chars_per_word: usize,
}

impl std::fmt::Debug for WordPieceConfig {
    fn fmt(&self, fmt: &mut std::fmt::Formatter) -> std::fmt::Result {
        fmt.debug_struct("WordPieceConfig")
            .field("unk_token", &self.unk_token)
            .field("continuing_subword_prefix", &self.continuing_subword_prefix)
            .field("max_input_chars_per_word", &self.max_input_chars_per_word)
            .field("vocab", &self.vocab.len())
            .finish()
    }
}

impl Default for WordPieceConfig {
    fn default() -> Self {
        Self {
            vocab: AHashMap::new(),
            unk_token: String::from("[UNK]"),
            continuing_subword_prefix: String::from("##"),
            max_input_chars_per_word: 100,
        }
    }
}

pub struct WordPieceScratch {
    candidate: Vec<u8>,
    /// Outlives the encode call that fills it, or it would never see a word twice.
    word_cache: WordCache,
}

/// yada cannot store the NUL byte as a token, the trie holds NUL as 0xFF instead.
/// 0xFF is not a valid UTF-8 byte.
const NUL_IN_TRIE: u8 = 0xFF;

fn trie_byte(byte: u8) -> u8 {
    if byte == 0 { NUL_IN_TRIE } else { byte }
}

fn trie_key(bytes: &[u8]) -> Cow<'_, [u8]> {
    if !bytes.contains(&0) {
        return Cow::Borrowed(bytes);
    }
    let key: Vec<u8> = bytes.iter().copied().map(trie_byte).collect();
    Cow::Owned(key)
}

pub struct WordPiece {
    vocab_trie: yada::DoubleArray<Vec<u8>>,
    vocab_r: Box<[Option<Box<str>>]>,
    vocab_size: usize,
    unk_token: Option<u32>,
    unk_whitespace: TrimWhitespace,
    continuing_subword_prefix: String,
    max_input_chars_per_word: usize,
}

impl WordPiece {
    /// Builds the model from its `tokenizer.json` fields. Fails if the vocabulary holds no
    /// non-empty token.
    pub fn from_config(config: WordPieceConfig) -> Result<Self> {
        let WordPieceConfig {
            vocab,
            unk_token,
            continuing_subword_prefix,
            max_input_chars_per_word,
            ..
        } = config;
        let unk_whitespace = TrimWhitespace::of(&unk_token);
        let unk_token = vocab.get(&unk_token).copied();

        let keyset: Vec<(String, u32)> = vocab.into_iter().collect();
        let vocab_trie = {
            // yada cannot hold the empty token, and no pre-token can be "".
            // Some vocabs store it anyway.
            let mut trie_keys: Vec<(Cow<[u8]>, u32)> = keyset
                .iter()
                .filter(|(token, _)| !token.is_empty())
                .map(|(token, id)| (trie_key(token.as_bytes()), *id))
                .collect();
            if trie_keys.is_empty() {
                return Err(Error::EmptyVocab.into());
            }
            trie_keys.sort_unstable_by(|(a, _), (b, _)| a.cmp(b));
            DoubleArray::new(DoubleArrayBuilder::build(&trie_keys)?)?
        };
        let vocab_size = keyset.len();
        let max_id = keyset.iter().map(|&(_, id)| id).max().unwrap_or(0) as usize;
        let mut vocab_r = vec![None; max_id + 1];
        for (token, id) in keyset {
            vocab_r[id as usize] = Some(token.into_boxed_str());
        }

        Ok(Self {
            continuing_subword_prefix,
            max_input_chars_per_word,
            unk_token,
            unk_whitespace,
            vocab_trie,
            vocab_r: vocab_r.into_boxed_slice(),
            vocab_size,
        })
    }

    /// One word, greedily: the longest vocabulary entry it starts with, then the
    /// longest entry the rest of it starts with once the continuing-subword prefix
    /// is put in front, and so on. A piece with no entry at all anywhere in the
    /// word makes the whole word one unk token.
    fn tokenize_word<const OFFSETS: bool>(
        &self,
        sequence: &str,
        candidate: &mut Vec<u8>,
        output: &mut Vec<Token>,
        offsets: &mut Vec<(usize, usize)>,
        mut whitespace: Option<&mut Vec<TrimWhitespace>>,
    ) -> Result<()> {
        let checkpoint = output.len();
        let offsets_checkpoint = offsets.len();
        let whitespace_checkpoint = if OFFSETS {
            whitespace.as_ref().map_or(0, |items| items.len())
        } else {
            0
        };

        let char_len = sequence.chars().count();
        if char_len > self.max_input_chars_per_word {
            let unk_id = self.unk_token.ok_or(Error::MissingUnkToken)?;
            output.push(Token::from(unk_id));
            if OFFSETS {
                offsets.push((0, sequence.len()));
                if let Some(whitespace) = whitespace {
                    whitespace.push(self.unk_whitespace);
                }
            }
            return Ok(());
        }

        let mut start = 0;

        while start < sequence.len() {
            candidate.clear();
            let prefix = if start > 0 {
                let prefix = self.continuing_subword_prefix.as_str();
                candidate.extend(prefix.bytes().map(trie_byte));
                prefix
            } else {
                ""
            };
            let prefix_len = prefix.len();
            candidate.extend(sequence[start..].bytes().map(trie_byte));

            // Matches must extend past the continuing-subword prefix: the
            // prefix alone (or a fragment of it) is not a valid subword here,
            // even if it happens to be in the vocab.
            let Some((token_id, match_len)) = self
                .vocab_trie
                .common_prefix_search(&candidate)
                .filter(|&(_, len)| len > prefix_len)
                .last()
            else {
                let unk_id = self.unk_token.ok_or(Error::MissingUnkToken)?;
                output.truncate(checkpoint);
                output.push(Token::from(unk_id));
                if OFFSETS {
                    offsets.truncate(offsets_checkpoint);
                    offsets.push((0, sequence.len()));
                    if let Some(whitespace) = whitespace {
                        whitespace.truncate(whitespace_checkpoint);
                        whitespace.push(self.unk_whitespace);
                    }
                }
                return Ok(());
            };
            output.push(Token::from(token_id));
            let end = start + (match_len - prefix_len);
            if OFFSETS {
                offsets.push((start, end));
                if let Some(whitespace) = whitespace.as_deref_mut() {
                    whitespace.push(TrimWhitespace::of_parts(prefix, &sequence[start..end]));
                }
            }
            start = end;
        }
        Ok(())
    }

    pub(crate) fn tokenize_with_offsets(
        &self,
        sequence: &str,
        scratch: &mut WordPieceScratch,
        output: &mut Vec<Token>,
        offsets: &mut Vec<(usize, usize)>,
        whitespace: Option<&mut Vec<TrimWhitespace>>,
    ) -> Result<()> {
        // The cache stores IDs only, so keep the byte positions from the matching pass.
        self.tokenize_word::<true>(
            sequence,
            &mut scratch.candidate,
            output,
            offsets,
            whitespace,
        )
    }

    pub(crate) fn id_to_token(&self, id: u32) -> Option<String> {
        self.vocab_r.get(id as usize)?.as_deref().map(str::to_owned)
    }

    pub(crate) fn token_to_id(&self, token: &str) -> Option<u32> {
        // The trie leaves the empty token out, because yada cannot hold it.
        if token.is_empty() {
            let id = self.vocab_r.iter().position(|t| t.as_deref() == Some(""))?;
            return Some(id as u32);
        }
        self.vocab_trie
            .exact_match_search(trie_key(token.as_bytes()))
    }

    pub(crate) fn get_vocab(&self) -> HashMap<String, u32> {
        self.vocab().into_iter().collect()
    }

    pub(crate) fn get_vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// `{"token": id}`, in id order. For a writer; the reverse table is dense over the ids, so the
    /// holes a config left are the `None`s that get skipped.
    pub fn vocab(&self) -> Vec<(String, u32)> {
        self.vocab_r
            .iter()
            .enumerate()
            .filter_map(|(id, token)| Some((token.as_deref()?.to_string(), id as u32)))
            .collect()
    }

    /// The unknown token, or `None` when the config named one that is not in the vocabulary -- the
    /// lowering keeps the id, so a name it could not resolve is not recoverable.
    pub fn unk_token(&self) -> Option<&str> {
        self.vocab_r.get(self.unk_token? as usize)?.as_deref()
    }

    pub fn continuing_subword_prefix(&self) -> &str {
        &self.continuing_subword_prefix
    }

    pub fn max_input_chars_per_word(&self) -> usize {
        self.max_input_chars_per_word
    }
}

impl pipeline::Tokenize for WordPiece {
    type Scratch = WordPieceScratch;

    fn init_scratch(&self) -> Self::Scratch {
        Self::Scratch {
            candidate: Vec::with_capacity(self.max_input_chars_per_word),
            word_cache: WordCache::new(DEFAULT_CACHE_CAPACITY),
        }
    }

    /// A hit skips `tokenize_word`: one trie search per piece of the word,
    /// each over a fresh copy of what is left to match.
    fn tokenize(
        &self,
        sequence: &str,
        scratch: &mut Self::Scratch,
        output: &mut Vec<pipeline::Token>,
    ) -> Result<()> {
        if sequence.is_empty() {
            return Ok(());
        }
        let WordPieceScratch {
            candidate,
            word_cache,
        } = scratch;

        let placement = match word_cache.lookup(sequence.as_bytes()) {
            Lookup::Hit(ids) => {
                output.extend(ids.iter().copied().map(Token::from));
                return Ok(());
            }
            Lookup::Miss(at) => at,
        };

        let start = output.len();
        self.tokenize_word::<false>(sequence, candidate, output, &mut Vec::new(), None)?;

        word_cache.insert(placement, output[start..].iter().map(|token| token.id()));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_error_display() {
        assert!(format!("{}", Error::MissingUnkToken).contains("Missing [UNK] token"));
    }

    /// `hello` is in the vocabulary whole and as `hell` + `##o`, so the
    /// longest-match walk has something to choose; `world` gives a second
    /// one-token word.
    fn pipeline_wordpiece() -> WordPiece {
        let vocab: Vocab = [
            ("[UNK]", 0u32),
            ("hell", 1),
            ("##o", 2),
            ("hello", 3),
            ("world", 4),
        ]
        .into_iter()
        .map(|(token, id)| (token.to_string(), id))
        .collect();
        let model = WordPieceConfig {
            vocab,
            max_input_chars_per_word: 8,
            ..Default::default()
        };
        WordPiece::from_config(model).unwrap()
    }

    fn pipeline_ids(model: &WordPiece, sequence: &str, scratch: &mut WordPieceScratch) -> Vec<u32> {
        let mut output = vec![];
        pipeline::Tokenize::tokenize(model, sequence, scratch, &mut output).unwrap();
        output.iter().map(|token| token.id()).collect()
    }

    #[test]
    fn offsets_follow_matches_when_spellings_share_an_id() {
        let model = WordPiece::from_config(WordPieceConfig {
            vocab: [("[UNK]", 0), ("a", 1), ("aaaa", 1), ("##b", 2)]
                .into_iter()
                .map(|(token, id)| (token.to_string(), id))
                .collect(),
            ..Default::default()
        })
        .unwrap();
        let mut scratch = pipeline::Tokenize::init_scratch(&model);
        for (input, split) in [("ab", 1), ("aaaab", 4)] {
            let (mut ids, mut offsets) = (Vec::new(), Vec::new());
            model
                .tokenize_with_offsets(input, &mut scratch, &mut ids, &mut offsets, None)
                .unwrap();
            assert_eq!(Token::cast_slice(&ids), [1, 2]);
            assert_eq!(offsets, [(0, split), (split, input.len())]);
        }
    }

    #[test]
    fn pipeline_remembers_what_a_word_encoded_to() {
        let model = pipeline_wordpiece();
        let mut scratch = pipeline::Tokenize::init_scratch(&model);

        let ids = pipeline_ids(&model, "hello", &mut scratch);

        assert_eq!(scratch.word_cache.lookup(b"hello").hit(), Some(&ids[..]));
    }

    #[test]
    fn cache_hits_agree_with_a_cold_run() {
        let model = pipeline_wordpiece();
        let long = "hello".repeat(300);
        let corpus = [
            "hello",
            // No id for `##w`, so the whole word is one unk token.
            "hellow",
            // Both again, so these two are served from the cache.
            "hello",
            "hellow",
            // Past `max_input_chars_per_word`, which is another unk token.
            "hellohello",
            "hellohello",
            // Out of the vocabulary, and multibyte.
            "東京",
            "東京",
            // 1500 bytes, past the longest word the cache will store.
            long.as_str(),
            long.as_str(),
        ];

        let mut warm_scratch = pipeline::Tokenize::init_scratch(&model);
        let warm = corpus.map(|sequence| pipeline_ids(&model, sequence, &mut warm_scratch));
        let cold = corpus.map(|sequence| {
            let mut scratch = pipeline::Tokenize::init_scratch(&model);
            pipeline_ids(&model, sequence, &mut scratch)
        });

        assert_eq!(warm, cold);
    }

    #[test]
    fn accepts_an_empty_token_in_the_vocab() {
        // aubmindlab/bert-base-arabert ships "" at id 0.
        let vocab: Vocab = [("", 0u32), ("[UNK]", 1), ("hello", 2)]
            .into_iter()
            .map(|(token, id)| (token.to_string(), id))
            .collect();
        let model = WordPieceConfig {
            vocab,
            ..Default::default()
        };
        let model = WordPiece::from_config(model).unwrap();
        let mut scratch = pipeline::Tokenize::init_scratch(&model);

        assert_eq!(pipeline_ids(&model, "hello", &mut scratch), [2]);
        assert_eq!(pipeline_ids(&model, "world", &mut scratch), [1]);
        assert_eq!(model.id_to_token(0).as_deref(), Some(""));
        assert_eq!(model.token_to_id(""), Some(0));
        assert_eq!(model.get_vocab_size(), 3);
    }

    #[test]
    fn encodes_a_vocab_holding_every_utf8_byte() {
        let chars = crate::models::chars_covering_every_utf8_byte();
        let mut vocab: Vocab = chars
            .iter()
            .zip(1u32..)
            .map(|(c, id)| (c.to_string(), id))
            .collect();
        vocab.insert("[UNK]".to_string(), 0);
        let model = WordPieceConfig {
            vocab,
            ..Default::default()
        };
        let model = WordPiece::from_config(model).unwrap();
        let mut scratch = pipeline::Tokenize::init_scratch(&model);

        for (c, id) in chars.iter().zip(1u32..) {
            let token = c.to_string();
            assert_eq!(pipeline_ids(&model, &token, &mut scratch), [id], "{c:?}");
            assert_eq!(model.token_to_id(&token), Some(id), "{c:?}");
        }
    }

    #[test]
    fn encodes_nul_like_any_other_character() {
        let vocab: Vocab = [
            ("[UNK]", 0u32),
            ("a", 1),
            ("\0", 2),
            ("##\0", 3),
            ("##a", 4),
        ]
        .into_iter()
        .map(|(token, id)| (token.to_string(), id))
        .collect();
        let model = WordPieceConfig {
            vocab,
            ..Default::default()
        };
        let model = WordPiece::from_config(model).unwrap();
        let mut scratch = pipeline::Tokenize::init_scratch(&model);

        assert_eq!(pipeline_ids(&model, "a\0a", &mut scratch), [1, 3, 4]);
        assert_eq!(pipeline_ids(&model, "\0", &mut scratch), [2]);
        assert_eq!(model.token_to_id("##\0"), Some(3));
        assert_eq!(model.id_to_token(3).as_deref(), Some("##\0"));
    }

    #[test]
    fn token_to_id_looks_up_a_nul_the_vocab_lacks() {
        assert_eq!(pipeline_wordpiece().token_to_id("hello\0"), None);
    }

    #[test]
    fn token_to_id_matches_whole_entries_only() {
        let model = pipeline_wordpiece();

        assert_eq!(model.token_to_id("hello"), Some(3));
        assert_eq!(model.token_to_id("##o"), Some(2));
        assert_eq!(model.token_to_id("hel"), None);
        assert_eq!(model.token_to_id("helloo"), None);
    }

    #[test]
    fn refuses_a_vocab_with_only_empty_token() {
        for tokens in [&[][..], &[""]] {
            let vocab: Vocab = tokens.iter().map(|token| (token.to_string(), 0)).collect();
            let model = WordPieceConfig {
                vocab,
                ..Default::default()
            };
            let err = WordPiece::from_config(model).err().unwrap();
            assert!(
                matches!(err.downcast_ref(), Some(Error::EmptyVocab)),
                "{err}"
            );
        }
    }

    #[test]
    fn caches_only_the_ids_this_word_produced() {
        // Every word the pipeline hands the model appends to one output buffer,
        // so a word has to remember its own ids, not everything the buffer holds.
        let model = pipeline_wordpiece();
        let mut scratch = pipeline::Tokenize::init_scratch(&model);
        let mut output = vec![];
        pipeline::Tokenize::tokenize(&model, "hello", &mut scratch, &mut output).unwrap();
        pipeline::Tokenize::tokenize(&model, "world", &mut scratch, &mut output).unwrap();

        let ids: Vec<u32> = output.iter().map(|token| token.id()).collect();
        assert_eq!(ids, [3, 4]);
        assert_eq!(scratch.word_cache.lookup(b"world").hit(), Some(&[4u32][..]));
    }
}
