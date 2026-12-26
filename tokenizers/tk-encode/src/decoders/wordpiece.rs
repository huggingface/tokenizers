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
        for i in 0..tokens.len() {
            let current_is_suffix = tokens[i].strip_prefix(&self.prefix).unwrap_or(&tokens[i]);
            let previous_is_apostrophe = i > 0
                && tokens[i - 1] == "'"
                && matches!(current_is_suffix, "t" | "s" | "m" | "ve" | "re");

            if i != 0 {
                if let Some(tk) = tokens[i].strip_prefix(&self.prefix) {
                    tokens[i] = tk.to_string();
                } else if tokens[i] == "'" && self.cleanup {
                    // Keep the apostrophe attached to the preceding word.
                } else if previous_is_apostrophe && self.cleanup {
                    // Keep a recognised contraction suffix attached to its apostrophe.
                } else {
                    tokens[i] = format!(" {}", tokens[i]);
                }
            }

            if self.cleanup {
                tokens[i] = cleanup(&tokens[i]);
            }
        }

        Ok(tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
    #[test]
    fn wordpiece_decoder_contractions() {
        let decoder = WordPiece::new("##".to_string(), true);

        assert_eq!(
            decoder
                .decode(vec!["wasn".to_string(), "'".to_string(), "t".to_string()])
                .unwrap(),
            "wasn't"
        );

        assert_eq!(
            decoder
                .decode(vec!["it".to_string(), "'".to_string(), "s".to_string()])
                .unwrap(),
            "it's"
        );
    }
    #[test]
    fn wordpiece_decoder_contraction_suffixes_and_quotes() {
        let decoder = WordPiece::new("##".to_string(), true);

        assert_eq!(
            decoder
                .decode(vec!["I".into(), "'".into(), "m".into()])
                .unwrap(),
            "I'm"
        );
        assert_eq!(
            decoder
                .decode(vec!["we".into(), "'".into(), "ve".into()])
                .unwrap(),
            "we've"
        );
        assert_eq!(
            decoder
                .decode(vec!["they".into(), "'".into(), "re".into()])
                .unwrap(),
            "they're"
        );
        assert_eq!(
            decoder
                .decode(vec!["John".into(), "'".into(), "said".into()])
                .unwrap(),
            "John' said"
        );
    }
    #[test]
    fn wordpiece_decoder_contractions_preserve_prefixes() {
        let decoder = WordPiece::new("##".to_string(), true);

        let prefixes = [
            decoder.decode(vec!["John".into()]).unwrap(),
            decoder.decode(vec!["John".into(), "'".into()]).unwrap(),
            decoder
                .decode(vec!["John".into(), "'".into(), "s".into()])
                .unwrap(),
        ];

        assert_eq!(prefixes, ["John", "John'", "John's"]);
        assert!(prefixes[1].starts_with(&prefixes[0]));
        assert!(prefixes[2].starts_with(&prefixes[1]));
    }
}
