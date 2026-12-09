pub(crate) mod bpe;
pub(crate) mod byte_fallback;
pub(crate) mod byte_level;
pub(crate) mod ctc;
pub(crate) mod fuse;
pub(crate) mod metaspace;
pub(crate) mod replace;
pub(crate) mod runtime;
pub(crate) mod strip;
pub(crate) mod wordpiece;

pub use bpe::BPEDecoder;
pub use byte_fallback::ByteFallback;
pub use byte_level::ByteLevelDecoder;
pub use ctc::CTC;
pub use fuse::Fuse;
pub use metaspace::MetaspaceDecoder;
pub use replace::ReplaceDecoder;
pub use runtime::Decoder;
pub use strip::Strip;
pub use wordpiece::WordPiece;

use crate::tokenizer::Result;

/// Turns tokens back into text. Every decoder implements it.
///
/// This lives here, with its implementors, rather than in `tokenizer` alongside the encode-side
/// traits: those were the legacy `NormalizedString` pipeline and are gone, while this one is what
/// `Tokenizer::decode` actually dispatches through.
pub trait Decode {
    fn decode(&self, tokens: Vec<String>) -> Result<String> {
        let results = self.decode_chain(tokens)?;
        Ok(results.join(""))
    }
    fn decode_chain(&self, tokens: Vec<String>) -> Result<Vec<String>>;
}
