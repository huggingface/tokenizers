//! C bindings (`libtokenizers` + `tokenizers.h`) for the Hugging Face Tokenizers v1 pipeline.
//!
//! See `SPEC.md` for the ABI stability, ownership, and thread-safety contract.

#![deny(clippy::all)]
#![warn(unsafe_op_in_unsafe_fn)]
#![allow(clippy::missing_safety_doc)]

pub mod decode_stream;
pub mod encoding;
pub mod error;
pub mod options;
pub mod tokenizer;
pub mod types;

pub use decode_stream::*;
pub use encoding::*;
pub use error::*;
pub use options::*;
pub use tokenizer::*;
pub use types::*;

#[cfg(test)]
mod tests {
    #[cfg(any(
        not(feature = "http"),
        not(feature = "parallelism"),
        not(feature = "convert")
    ))]
    use super::*;
    #[cfg(any(not(feature = "http"), not(feature = "convert")))]
    use std::ptr;

    #[test]
    fn feature_gated_functions_return_unsupported_when_disabled() {
        #[cfg(not(feature = "http"))]
        unsafe {
            let mut tok: *mut HftokTokenizer = ptr::null_mut();
            let mut err: *mut HftokError = ptr::null_mut();
            let id = HftokStr {
                data: "gpt2".as_ptr().cast(),
                len: 4,
            };
            let st = hftok_tokenizer_from_pretrained(id, ptr::null(), &mut tok, &mut err);
            assert_eq!(st, HFTOK_ERR_UNSUPPORTED);
            assert!(tok.is_null());
            assert!(!err.is_null());
            hftok_error_free(err);
        }

        #[cfg(not(feature = "parallelism"))]
        {
            assert_eq!(hftok_set_num_threads(1), HFTOK_OK);
            assert_eq!(hftok_set_num_threads(4), HFTOK_ERR_UNSUPPORTED);
        }

        #[cfg(not(feature = "convert"))]
        unsafe {
            let legacy_v1 = r#"{"version": "1.0", "model": {"type": "BPE"}}"#;
            let mut tok: *mut HftokTokenizer = ptr::null_mut();
            let mut err: *mut HftokError = ptr::null_mut();
            let json = HftokStr {
                data: legacy_v1.as_ptr().cast(),
                len: legacy_v1.len(),
            };
            let st = hftok_tokenizer_from_json(json, &mut tok, &mut err);
            assert_eq!(st, HFTOK_ERR_UNSUPPORTED);
            assert!(tok.is_null());
            hftok_error_free(err);
        }
    }
}
