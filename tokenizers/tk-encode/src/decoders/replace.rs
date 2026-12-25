//! The `Replace` **decoder**.
//! It is convenient to do the inverse operation of a Replace normalizer.

use crate::decoders::Decode;
use crate::tokenizer::Result;
use crate::utils::search::{ReplacePattern, Search};

/// Replaces every occurrence of `pattern` with `content` in each token being decoded.
#[derive(Debug)]
pub struct ReplaceDecoder {
    pattern: ReplacePattern,
    content: String,
    search: Search,
}

impl ReplaceDecoder {
    pub fn new<I: Into<ReplacePattern>, C: Into<String>>(pattern: I, content: C) -> Result<Self> {
        let pattern: ReplacePattern = pattern.into();
        let search = Search::new(&pattern)?;
        Ok(Self {
            pattern,
            content: content.into(),
            search,
        })
    }

    pub fn pattern(&self) -> &ReplacePattern {
        &self.pattern
    }

    pub fn content(&self) -> &str {
        &self.content
    }

    pub(crate) fn decode_token_into(&self, token: &str, out: &mut String) -> Result<()> {
        for ((start, stop), is_match) in self.search.find_matches(token)? {
            if is_match {
                out.push_str(&self.content);
            } else {
                out.push_str(&token[start..stop]);
            }
        }
        Ok(())
    }
}

// `search` is derived from `pattern`, so it is rebuilt rather than cloned, and ignored when
// comparing: two `ReplaceDecoder`s with the same pattern and content are the same decoder.
impl Clone for ReplaceDecoder {
    fn clone(&self) -> Self {
        Self::new(self.pattern.clone(), &self.content).unwrap()
    }
}

impl PartialEq for ReplaceDecoder {
    fn eq(&self, other: &Self) -> bool {
        self.pattern == other.pattern && self.content == other.content
    }
}

impl Decode for ReplaceDecoder {
    fn decode_chain(&self, tokens: Vec<String>) -> Result<Vec<String>> {
        tokens
            .into_iter()
            .map(|token| -> Result<String> {
                let mut new_token = String::new();
                self.decode_token_into(&token, &mut new_token)?;
                Ok(new_token)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_by_replacing_each_match() {
        let original = vec!["hello".to_string(), "_hello".to_string()];
        let replace = ReplaceDecoder::new("_", " ").unwrap();
        assert_eq!(
            replace.decode_chain(original).unwrap(),
            vec!["hello", " hello"]
        );
    }

    /// `search` is derived from `pattern`, so it must not participate in either.
    #[test]
    fn clone_and_eq_ignore_the_derived_matcher() {
        let a = ReplaceDecoder::new("_", " ").unwrap();
        assert_eq!(a.clone(), a);
        assert_ne!(a, ReplaceDecoder::new("-", " ").unwrap());
    }
}
