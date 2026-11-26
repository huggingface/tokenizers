use crate::decoders::Decode;
use crate::tokenizer::Result;

#[derive(Clone, Debug)]
/// Allows decoding Original BPE by joining all the tokens and then replacing
/// the suffix used to identify end-of-words by whitespaces
///
/// The tag is spelled `BPEDecoder`, not `BPE` -- that is what `#[serde(tag = "type")]` on a struct
/// of this name writes, and what `DecoderWrapper`'s `EnumType` matches. The tag is *not* required on
/// the way in: a bare `#[serde(tag = ...)]` only adds it on the way out, and what rejects a tag-less
/// object here is the missing `suffix` field.
#[non_exhaustive]
pub struct BPEDecoder {
    pub suffix: String,
}

impl BPEDecoder {
    pub fn new(suffix: String) -> Self {
        Self { suffix }
    }
}

impl Default for BPEDecoder {
    fn default() -> Self {
        Self::new("</w>".into())
    }
}

impl Decode for BPEDecoder {
    fn decode_chain(&self, tokens: Vec<String>) -> Result<Vec<String>> {
        let len = tokens.len();
        Ok(tokens
            .into_iter()
            .enumerate()
            .map(|(i, token)| {
                let replacement = if i + 1 == len { "" } else { " " };
                token.replace(&self.suffix, replacement)
            })
            .collect())
    }
}
