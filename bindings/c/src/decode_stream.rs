//! Stateful incremental streaming decoder (`hftok_decode_stream_t`).

use tk_encode::pipeline::DecodeStream;

use crate::error::{HFTOK_ERR_DECODE_STREAM, HftokError, HftokStatus, ffi_guard};
use crate::tokenizer::HftokTokenizer;
use crate::types::{HftokString, slice_from_raw};

/// Stateful incremental decoder for token-by-token LLM generation.
///
/// NOT thread-safe: use one stream per generation sequence or synchronize externally.
pub struct HftokDecodeStream(DecodeStream);

/// Creates a streaming decoder, optionally seeded with `prompt_ids` as decoding context
/// (pass `NULL, 0` for an empty prompt).
///
/// `out_stream` is zeroed to `NULL` on entry. `out_err` may be `NULL`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hftok_decode_stream_new(
    prompt_ids: *const u32,
    prompt_len: usize,
    skip_special_tokens: bool,
    out_stream: *mut *mut HftokDecodeStream,
    out_err: *mut *mut HftokError,
) -> HftokStatus {
    if !out_stream.is_null() {
        // SAFETY: caller passed a writable out-pointer.
        unsafe { *out_stream = std::ptr::null_mut() };
    }
    unsafe {
        ffi_guard(out_err, || {
            if out_stream.is_null() {
                return Err(HftokError::invalid_arg("out_stream must not be NULL"));
            }
            let prompt = slice_from_raw(prompt_ids, prompt_len, "prompt_ids")?;
            let stream = DecodeStream::new(prompt.to_vec(), skip_special_tokens);
            *out_stream = Box::into_raw(Box::new(HftokDecodeStream(stream)));
            Ok(())
        })
    }
}

/// Feeds `ids` (commonly one token: `&id, 1`) into `stream` and writes any newly
/// completed UTF-8 text into `*out_text`.
///
/// When no new complete text is ready yet (for example, mid-UTF-8 multibyte character),
/// returns `HFTOK_OK` with `out_text->data == NULL` and `out_text->len == 0`.
/// Call `hftok_string_free(out_text)` when done (calling it unconditionally is safe).
///
/// `out_text` is zeroed to `{NULL, 0}` on entry. `out_err` may be `NULL`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hftok_decode_stream_step(
    stream: *mut HftokDecodeStream,
    tok: *const HftokTokenizer,
    ids: *const u32,
    ids_len: usize,
    out_text: *mut HftokString,
    out_err: *mut *mut HftokError,
) -> HftokStatus {
    if !out_text.is_null() {
        // SAFETY: caller passed a writable out-pointer.
        unsafe { *out_text = HftokString::NULL };
    }
    unsafe {
        ffi_guard(out_err, || {
            if stream.is_null() {
                return Err(HftokError::invalid_arg("stream must not be NULL"));
            }
            if tok.is_null() {
                return Err(HftokError::invalid_arg("tok must not be NULL"));
            }
            if out_text.is_null() {
                return Err(HftokError::invalid_arg("out_text must not be NULL"));
            }
            let ids = slice_from_raw(ids, ids_len, "ids")?;
            let stream = &mut *stream;
            let tok = &*tok;
            let next = stream
                .0
                .step(&tok.0, ids)
                .map_err(|e| HftokError::new(HFTOK_ERR_DECODE_STREAM, e.to_string()))?;
            if let Some(text) = next {
                *out_text = HftokString::from_rust_string(text);
            }
            Ok(())
        })
    }
}

/// Frees an `hftok_decode_stream_t` handle. Passing `NULL` is a safe no-op.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hftok_decode_stream_free(stream: *mut HftokDecodeStream) {
    if stream.is_null() {
        return;
    }
    // SAFETY: `stream` was allocated by `hftok_decode_stream_new`.
    drop(unsafe { Box::from_raw(stream) });
}
