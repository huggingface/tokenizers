use crate::decoders::Decode;
use crate::tokenizer::Result;

#[derive(Clone, Debug)]
/// The WordPiece decoder takes care of decoding a list of wordpiece tokens
/// back into a readable string.
#[non_exhaustive]
pub struct WordPiece {
    /// The prefix to be used for continuing subwords
    pub prefix: String,
    /// Whether to cleanup some tokenization artifacts (spaces before punctuation, ...)
    pub cleanup: bool,
}

impl WordPiece {
    pub fn new(prefix: String, cleanup: bool) -> Self {
        Self { prefix, cleanup }
    }
}

impl Default for WordPiece {
    fn default() -> Self {
        Self {
            prefix: "##".to_owned(),
            cleanup: true,
        }
    }
}
pub(crate) fn cleanup(dirty_input: &str) -> String {
    dirty_input
        .replace(" .", ".")
        .replace(" ?", "?")
        .replace(" !", "!")
        .replace(" ,", ",")
        .replace(" ' ", "'")
        .replace(" n't", "n't")
        .replace(" 'm", "'m")
        .replace(" do not", " don't")
        .replace(" 's", "'s")
        .replace(" 've", "'ve")
        .replace(" 're", "'re")
}

impl Decode for WordPiece {
    fn decode_chain(&self, mut tokens: Vec<String>) -> Result<Vec<String>> {
        for (i, token) in tokens.iter_mut().enumerate() {
            if i != 0 {
                if let Some(tk) = token.strip_prefix(&self.prefix) {
                    *token = tk.to_string();
                } else {
                    *token = format!(" {token}");
                }
            }
        }
        if self.cleanup && !tokens.is_empty() {
            return Ok(vec![cleanup(&tokens.concat())]);
        }
        Ok(tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wordpiece_decoder_cleanup_spans_tokens() {
        let decoder = WordPiece::new("##".to_string(), true);

        assert_eq!(
            decoder
                .decode(vec![
                    "wasn".to_string(),
                    "'".to_string(),
                    "t".to_string(),
                    "it".to_string(),
                    "?".to_string()
                ])
                .unwrap(),
            "wasn't it?"
        );
        assert_eq!(
            decoder
                .decode(vec![
                    "it".to_string(),
                    "'".to_string(),
                    "s".to_string(),
                    "fine".to_string(),
                    ",".to_string(),
                    "i".to_string(),
                    "'".to_string(),
                    "m".to_string(),
                    "sure".to_string(),
                    ".".to_string()
                ])
                .unwrap(),
            "it's fine, i'm sure."
        );
    }

    #[test]
    fn wordpiece_decoder() {
        let decoder = WordPiece::new("##".to_string(), false);

        assert_eq!(
            decoder
                .decode(vec![
                    "##uelo".to_string(),
                    "Ara".to_string(),
                    "##új".to_string(),
                    "##o".to_string(),
                    "No".to_string(),
                    "##guera".to_string()
                ])
                .unwrap(),
            "##uelo Araújo Noguera"
        );
    }
}
