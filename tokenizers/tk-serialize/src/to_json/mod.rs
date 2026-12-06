//! Write a [`Tokenizer`] back out as a `tokenizer.json`.
//!
//! ```no_run
//! let tokenizer = tk_serialize::from_json_file("./tokenizer.json")?;
//! let text = tk_serialize::to_json(&tokenizer)?;
//! # Ok::<(), tk_encode::Error>(())
//! ```

mod added_tokens;
mod decoders;
mod model;
mod normalizers;
mod padding;
mod post_processors;
mod pre_tokenizers;
mod truncation;
mod writer;

#[cfg(all(test, feature = "deserialize"))]
mod tests;

use self::added_tokens::write_added_tokens;
use self::decoders::write_decoder;
use self::model::write_model;
use self::normalizers::{write_normalizer, write_piece_normalizer};
use self::padding::write_padding;
use self::post_processors::write_post_processor;
use self::pre_tokenizers::write_pre_tokenizer;
use self::truncation::write_truncation;
use self::writer::{Out, escape_into};
use tk_encode::pipeline::Tokenizer;
use tk_encode::tokenizer::Result;

/// Write a lone `post_processor` -- the value of that one key -- rather than a whole
/// `tokenizer.json`. The default frame comes back as `null`, which is how a config spells it.
///
/// The counterpart of [`post_processor_from_json`](crate::post_processor_from_json), for a caller
/// holding a post-processor on its own.
pub fn post_processor_to_json(
    post_processor: &tk_encode::pipeline::PostProcessor,
) -> Result<String> {
    let mut out = Out::new();
    write_post_processor(&mut out, post_processor)?;
    Ok(out.finish())
}

/// Write a lone `piece_normalizer`, the value of that one key. `None` comes back as `null`.
pub fn piece_normalizer_to_json(
    piece_normalizer: Option<&tk_encode::pipeline::PieceNormalizer>,
) -> Result<String> {
    let mut out = Out::new();
    write_piece_normalizer(&mut out, piece_normalizer)?;
    Ok(out.finish())
}

/// Write a lone `padding`, the value of that one key. `None` comes back as `null`.
///
/// The counterpart of [`padding_from_json`](crate::padding_from_json).
pub fn padding_to_json(padding: Option<&tk_encode::tokenizer::PaddingParams>) -> Result<String> {
    let mut out = Out::new();
    write_padding(&mut out, padding)?;
    Ok(out.finish())
}

/// Write a lone `truncation`, the value of that one key. `None` comes back as `null`.
///
/// The counterpart of [`truncation_from_json`](crate::truncation_from_json).
pub fn truncation_to_json(
    truncation: Option<&tk_encode::tokenizer::TruncationParams>,
) -> Result<String> {
    let mut out = Out::new();
    write_truncation(&mut out, truncation)?;
    Ok(out.finish())
}

/// Write one string as the JSON literal `to_json` writes, quotes and escapes included.
pub fn str_to_json(value: &str) -> String {
    let mut out = String::new();
    escape_into(&mut out, value);
    out
}

/// Write a `tokenizer.json` as a string.
pub fn to_json(tokenizer: &Tokenizer) -> Result<String> {
    tokenizer.validate_byte_map()?;
    let mut out = Out::new();
    let model = tokenizer.get_model();
    let normalizers = tokenizer.get_normalizers();
    out.obj_open();
    out.field_str("version", "2.0");
    out.key("truncation");
    write_truncation(&mut out, tokenizer.get_truncation())?;
    out.key("padding");
    write_padding(&mut out, tokenizer.get_padding())?;
    // Which token plays which role, so this file can stand in for a `tokenizer_config.json`.
    out.key("role_to_token");
    let roles = tokenizer.get_role_to_token();
    if roles.is_empty() {
        out.null();
    } else {
        out.obj_open();
        for (role, token) in roles {
            out.field_str(role, token);
        }
        out.obj_close();
    }
    out.key("added_tokens");
    write_added_tokens(&mut out, tokenizer.get_added_vocabulary());
    out.key("normalizer");
    write_normalizer(&mut out, normalizers)?;
    out.key("piece_normalizer");
    write_piece_normalizer(&mut out, tokenizer.get_piece_normalizer())?;
    out.key("pre_tokenizer");
    write_pre_tokenizer(&mut out, tokenizer.get_pre_tokenizer())?;
    out.key("post_processor");
    write_post_processor(&mut out, tokenizer.get_post_processor())?;
    out.key("decoder");
    write_decoder(&mut out, tokenizer.get_decoder())?;
    out.key("model");
    write_model(&mut out, model)?;
    out.obj_close();
    Ok(out.finish())
}
