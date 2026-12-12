use crate::decoders::Decode;
use crate::tokenizer::Result;

#[derive(Clone, Debug, Default)]
/// Fuse simply fuses all tokens into one big string.
/// It's usually the last decoding step anyway, but this
/// decoder exists incase some decoders need to happen after that
/// step
///
/// Like `ByteFallback`, it used to carry a `monostate::MustBe!("Fuse")` field whose only job was to
/// make serde *require* the `"type"` tag; `super::serialization` does that with a tag enum.
#[non_exhaustive]
pub struct Fuse {}

impl Fuse {
    pub fn new() -> Self {
        Self {}
    }
}

impl Decode for Fuse {
    fn decode_chain(&self, tokens: Vec<String>) -> Result<Vec<String>> {
        let new_string = tokens.join("");
        Ok(vec![new_string])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode() {
        let decoder = Fuse::new();
        let res = decoder
            .decode_chain(vec!["Hey".into(), " friend!".into()])
            .unwrap();
        assert_eq!(res, vec!["Hey friend!"]);
    }
}
