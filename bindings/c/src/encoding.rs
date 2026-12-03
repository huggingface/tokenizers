//! Opaque `hftok_encoding_t` and `hftok_encoding_batch_t` handles with zero-copy accessors.

use tk_encode::pipeline::{self, Token};

/// Immutable single encoding result (token IDs, optional type IDs, optional attention mask).
pub struct HftokEncoding(pub(crate) pipeline::Encoding);

/// Immutable batch of encodings, freed in a single `hftok_encoding_batch_free` call.
pub struct HftokEncodingBatch(pub(crate) Vec<HftokEncoding>);

/// Returns the number of tokens in `enc`, or `0` if `enc == NULL`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hftok_encoding_len(enc: *const HftokEncoding) -> usize {
    if enc.is_null() {
        return 0;
    }
    // SAFETY: `enc` is valid for reads when non-NULL.
    unsafe { (*enc).0.len() }
}

/// Returns a zero-copy pointer to `hftok_encoding_len(enc)` token IDs.
///
/// Returns `NULL` if `enc == NULL` or `hftok_encoding_len(enc) == 0`.
/// Valid until the owning `hftok_encoding_t` (or `hftok_encoding_batch_t`) is freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hftok_encoding_ids(enc: *const HftokEncoding) -> *const u32 {
    if enc.is_null() {
        return std::ptr::null();
    }
    // SAFETY: `enc` is valid for reads when non-NULL.
    let ids = Token::cast_slice(unsafe { (*enc).0.ids() });
    if ids.is_empty() {
        std::ptr::null()
    } else {
        ids.as_ptr()
    }
}

/// Returns a zero-copy pointer to `hftok_encoding_len(enc)` type IDs (`0` for first sequence,
/// `1` for second), or `NULL` when every token has type ID `0` (no allocation performed).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hftok_encoding_type_ids(enc: *const HftokEncoding) -> *const u8 {
    if enc.is_null() {
        return std::ptr::null();
    }
    // SAFETY: `enc` is valid for reads when non-NULL.
    match unsafe { (*enc).0.type_ids() } {
        Some(slice) if !slice.is_empty() => slice.as_ptr(),
        _ => std::ptr::null(),
    }
}

/// Returns a zero-copy pointer to `hftok_encoding_len(enc)` attention mask bytes
/// (`1` for real tokens, `0` for padding), or `NULL` when unpadded (all ones).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hftok_encoding_attention_mask(enc: *const HftokEncoding) -> *const u8 {
    if enc.is_null() {
        return std::ptr::null();
    }
    // SAFETY: `enc` is valid for reads when non-NULL.
    match unsafe { (*enc).0.attention_mask() } {
        Some(slice) if !slice.is_empty() => slice.as_ptr(),
        _ => std::ptr::null(),
    }
}

/// Frees a standalone `hftok_encoding_t` returned by `hftok_tokenizer_encode`.
///
/// Passing `NULL` is a safe no-op. Do NOT pass borrowed pointers obtained from
/// `hftok_encoding_batch_get`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hftok_encoding_free(enc: *mut HftokEncoding) {
    if enc.is_null() {
        return;
    }
    // SAFETY: `enc` was allocated via `Box::into_raw(Box::new(HftokEncoding))`.
    drop(unsafe { Box::from_raw(enc) });
}

/// Returns the number of encodings in `batch`, or `0` if `batch == NULL`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hftok_encoding_batch_len(batch: *const HftokEncodingBatch) -> usize {
    if batch.is_null() {
        return 0;
    }
    // SAFETY: `batch` is valid for reads when non-NULL.
    unsafe { (*batch).0.len() }
}

/// Returns a borrowed pointer to the encoding at `index`, or `NULL` if `batch == NULL`
/// or `index >= hftok_encoding_batch_len(batch)`.
///
/// Valid until `hftok_encoding_batch_free(batch)` is called. Do NOT pass to `hftok_encoding_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hftok_encoding_batch_get(
    batch: *const HftokEncodingBatch,
    index: usize,
) -> *const HftokEncoding {
    if batch.is_null() {
        return std::ptr::null();
    }
    // SAFETY: `batch` is valid for reads when non-NULL.
    let batch = unsafe { &*batch };
    match batch.0.get(index) {
        Some(enc) => enc as *const HftokEncoding,
        None => std::ptr::null(),
    }
}

/// Frees an `hftok_encoding_batch_t` and all encodings it owns. Passing `NULL` is a safe no-op.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hftok_encoding_batch_free(batch: *mut HftokEncodingBatch) {
    if batch.is_null() {
        return;
    }
    // SAFETY: `batch` was allocated via `Box::into_raw(Box::new(HftokEncodingBatch))`.
    drop(unsafe { Box::from_raw(batch) });
}
