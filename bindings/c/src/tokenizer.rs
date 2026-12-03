//! Tokenizer lifecycle, encoding, decoding, vocabulary/role queries,
//! ABI/version metadata, and parallelism configuration.

use std::ffi::c_char;
use std::path::Path;

use tk_encode::pipeline::{self, EncodeOptions, Inputs};

use crate::encoding::{HftokEncoding, HftokEncodingBatch};
#[cfg(not(feature = "parallelism"))]
use crate::error::HFTOK_ERR_UNSUPPORTED;
use crate::error::{
    FfiResult, HFTOK_ERR_INVALID_ARG, HFTOK_ERR_INVALID_UTF8, HFTOK_ERR_NOT_FOUND, HFTOK_OK,
    HftokError, HftokStatus, ffi_guard, ffi_status, is_unsupported_feature_msg,
};
use crate::options::{HftokEncodeOptions, HftokPretrainedOptions};
use crate::types::{HftokInput, HftokStr, HftokString, slice_from_raw};

/// Compile-time ABI major version. Must match `hftok_abi_version()`.
pub const HFTOK_ABI_VERSION: u32 = 1;

static VERSION_CSTR: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();

/// Immutable, thread-safe (`Send + Sync`) tokenizer pipeline.
pub struct HftokTokenizer(pub(crate) pipeline::Tokenizer);

// Compile-time check: HftokTokenizer is safe to share across threads with no locks.
const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<HftokTokenizer>();
};

/// Loads a canonical `2.0` `tokenizer.json` directly through `tk-serialize`,
/// falling back to `tk-convert` (when the `convert` Cargo feature is enabled)
/// for legacy `1.0` configs.
fn load_tokenizer_from_json(json: &str) -> FfiResult<pipeline::Tokenizer> {
    match tk_serialize::from_json(json) {
        Ok(tok) => Ok(tok),
        Err(first_err) => {
            let msg = first_err.to_string();
            // Feature-missing errors cannot be fixed by upgrading 1.0 -> 2.0.
            if is_unsupported_feature_msg(&msg) {
                return Err(HftokError::unsupported(msg));
            }
            #[cfg(feature = "convert")]
            {
                let canonical = tk_convert::canonicalize_str(json).map_err(HftokError::parse)?;
                tk_serialize::from_json(&canonical).map_err(HftokError::from_serialize_err)
            }
            #[cfg(not(feature = "convert"))]
            {
                if msg.contains("is not `2.0`") || msg.contains("legacy tokenizer.json") {
                    Err(HftokError::unsupported(format!(
                        "{msg} (rebuild libtokenizers with the `convert` feature to upgrade legacy 1.0 configs at load time)"
                    )))
                } else {
                    Err(HftokError::from_serialize_err(first_err))
                }
            }
        }
    }
}

fn load_tokenizer_from_path(path: &Path) -> FfiResult<pipeline::Tokenizer> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| HftokError::io(format!("failed to read {}: {e}", path.display())))?;
    load_tokenizer_from_json(&text)
}

/// Returns the runtime ABI major version (must match `HFTOK_ABI_VERSION`).
#[unsafe(no_mangle)]
pub extern "C" fn hftok_abi_version() -> u32 {
    HFTOK_ABI_VERSION
}

/// Returns the library version as a NUL-terminated static UTF-8 string (e.g. `"1.0.0"`).
#[unsafe(no_mangle)]
pub extern "C" fn hftok_version() -> *const c_char {
    VERSION_CSTR.as_ptr().cast()
}

/// Loads a tokenizer from a `tokenizer.json` buffer in memory.
///
/// When built with the `convert` feature (default), legacy `1.0` configs are
/// transparently upgraded to canonical `2.0` before loading.
/// `out_tokenizer` is zeroed to `NULL` on entry. `out_err` may be `NULL`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hftok_tokenizer_from_json(
    json: HftokStr,
    out_tokenizer: *mut *mut HftokTokenizer,
    out_err: *mut *mut HftokError,
) -> HftokStatus {
    if !out_tokenizer.is_null() {
        // SAFETY: caller passed a writable out-pointer.
        unsafe { *out_tokenizer = std::ptr::null_mut() };
    }
    unsafe {
        ffi_guard(out_err, || {
            if out_tokenizer.is_null() {
                return Err(HftokError::invalid_arg("out_tokenizer must not be NULL"));
            }
            let text = json.as_str("json")?;
            let tok = load_tokenizer_from_json(text)?;
            *out_tokenizer = Box::into_raw(Box::new(HftokTokenizer(tok)));
            Ok(())
        })
    }
}

/// Loads a tokenizer from a `tokenizer.json` file path.
///
/// `out_tokenizer` is zeroed to `NULL` on entry. `out_err` may be `NULL`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hftok_tokenizer_from_file(
    path: HftokStr,
    out_tokenizer: *mut *mut HftokTokenizer,
    out_err: *mut *mut HftokError,
) -> HftokStatus {
    if !out_tokenizer.is_null() {
        // SAFETY: caller passed a writable out-pointer.
        unsafe { *out_tokenizer = std::ptr::null_mut() };
    }
    unsafe {
        ffi_guard(out_err, || {
            if out_tokenizer.is_null() {
                return Err(HftokError::invalid_arg("out_tokenizer must not be NULL"));
            }
            let path_str = path.as_str("path")?;
            if path_str.is_empty() {
                return Err(HftokError::invalid_arg("path must not be empty"));
            }
            let tok = load_tokenizer_from_path(Path::new(path_str))?;
            *out_tokenizer = Box::into_raw(Box::new(HftokTokenizer(tok)));
            Ok(())
        })
    }
}

/// Downloads (with local HF cache) and loads `tokenizer.json` from a Hugging Face Hub
/// repository (e.g. `"openai-community/gpt2"`).
///
/// Respects `HF_HOME`, `HF_ENDPOINT`, `HF_TOKEN`, and the local `hf auth login` cache.
/// `options` may be `NULL` for defaults. `out_tokenizer` is zeroed to `NULL` on entry.
/// `out_err` may be `NULL`.
///
/// Returns `HFTOK_ERR_UNSUPPORTED` when built without the `http` Cargo feature.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hftok_tokenizer_from_pretrained(
    identifier: HftokStr,
    options: *const HftokPretrainedOptions,
    out_tokenizer: *mut *mut HftokTokenizer,
    out_err: *mut *mut HftokError,
) -> HftokStatus {
    if !out_tokenizer.is_null() {
        // SAFETY: caller passed a writable out-pointer.
        unsafe { *out_tokenizer = std::ptr::null_mut() };
    }
    unsafe {
        ffi_guard(out_err, || {
            if out_tokenizer.is_null() {
                return Err(HftokError::invalid_arg("out_tokenizer must not be NULL"));
            }
            let id = identifier.as_str("identifier")?;
            if id.is_empty() {
                return Err(HftokError::invalid_arg("identifier must not be empty"));
            }

            #[cfg(feature = "http")]
            {
                let mut params = tk_encode::FromPretrainedParameters::default();
                if !options.is_null() {
                    let opts = &*options;
                    params.revision = opts.revision.clone();
                    params.token = opts.token.clone();
                }
                let path = tk_encode::utils::from_pretrained::from_pretrained(id, Some(params))
                    .map_err(|e| {
                        let msg = e.to_string();
                        if msg.contains("contains invalid characters") {
                            HftokError::invalid_arg(msg)
                        } else {
                            HftokError::io(msg)
                        }
                    })?;
                let tok = load_tokenizer_from_path(&path)?;
                *out_tokenizer = Box::into_raw(Box::new(HftokTokenizer(tok)));
                Ok(())
            }
            #[cfg(not(feature = "http"))]
            {
                let _ = options;
                Err(HftokError::unsupported(
                    "hftok_tokenizer_from_pretrained requires building libtokenizers with the `http` Cargo feature",
                ))
            }
        })
    }
}

/// Cheaply clones a tokenizer handle (`O(1)` atomic refcount bump on the underlying `Arc`).
///
/// Returns `NULL` if `tok == NULL`. Each handle must be freed independently with
/// `hftok_tokenizer_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hftok_tokenizer_clone(tok: *const HftokTokenizer) -> *mut HftokTokenizer {
    if tok.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: `tok` is valid for shared reads when non-NULL.
    let cloned = unsafe { (*tok).0.clone() };
    Box::into_raw(Box::new(HftokTokenizer(cloned)))
}

/// Frees a tokenizer handle. Passing `NULL` is a safe no-op.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hftok_tokenizer_free(tok: *mut HftokTokenizer) {
    if tok.is_null() {
        return;
    }
    // SAFETY: `tok` was allocated via `Box::into_raw(Box::new(HftokTokenizer))`.
    drop(unsafe { Box::from_raw(tok) });
}

/// Encodes a single text or text pair into a heap-allocated `hftok_encoding_t`.
///
/// `options` may be `NULL` for defaults (zero allocation).
/// `out_encoding` is zeroed to `NULL` on entry. `out_err` may be `NULL`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hftok_tokenizer_encode(
    tok: *const HftokTokenizer,
    input: HftokInput,
    options: *const HftokEncodeOptions,
    out_encoding: *mut *mut HftokEncoding,
    out_err: *mut *mut HftokError,
) -> HftokStatus {
    if !out_encoding.is_null() {
        // SAFETY: caller passed a writable out-pointer.
        unsafe { *out_encoding = std::ptr::null_mut() };
    }
    unsafe {
        ffi_guard(out_err, || {
            if tok.is_null() {
                return Err(HftokError::invalid_arg("tok must not be NULL"));
            }
            if out_encoding.is_null() {
                return Err(HftokError::invalid_arg("out_encoding must not be NULL"));
            }
            let input = input.to_pipeline_input()?;
            let default_opts;
            let opts: &EncodeOptions = if options.is_null() {
                default_opts = EncodeOptions::default();
                &default_opts
            } else {
                &(*options).0
            };
            let encoding = (*tok)
                .0
                .encode(Inputs::Single(input), opts)
                .wait()
                .map_err(HftokError::from_encode_err)?
                .pop()
                .ok_or_else(|| {
                    HftokError::new(
                        crate::error::HFTOK_ERR_INTERNAL,
                        "encoding a single input returned no encoding",
                    )
                })?;
            *out_encoding = Box::into_raw(Box::new(HftokEncoding(encoding)));
            Ok(())
        })
    }
}

/// Encodes a batch of singles and/or pairs (parallelized automatically when built with
/// the `parallelism` feature and input size exceeds threshold).
///
/// Results are returned in input order inside `out_batch`.
/// `options` may be `NULL` for defaults. `out_batch` is zeroed to `NULL` on entry.
/// `out_err` may be `NULL`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hftok_tokenizer_encode_batch(
    tok: *const HftokTokenizer,
    inputs: *const HftokInput,
    count: usize,
    options: *const HftokEncodeOptions,
    out_batch: *mut *mut HftokEncodingBatch,
    out_err: *mut *mut HftokError,
) -> HftokStatus {
    if !out_batch.is_null() {
        // SAFETY: caller passed a writable out-pointer.
        unsafe { *out_batch = std::ptr::null_mut() };
    }
    unsafe {
        ffi_guard(out_err, || {
            if tok.is_null() {
                return Err(HftokError::invalid_arg("tok must not be NULL"));
            }
            if out_batch.is_null() {
                return Err(HftokError::invalid_arg("out_batch must not be NULL"));
            }
            let raw_inputs = slice_from_raw(inputs, count, "inputs")?;
            let mut batch_inputs = Vec::with_capacity(raw_inputs.len());
            for raw in raw_inputs {
                batch_inputs.push(raw.to_pipeline_input()?);
            }
            let default_opts;
            let opts: &EncodeOptions = if options.is_null() {
                default_opts = EncodeOptions::default();
                &default_opts
            } else {
                &(*options).0
            };
            let encodings = (*tok)
                .0
                .encode(Inputs::Batch(batch_inputs), opts)
                .wait()
                .map_err(HftokError::from_encode_err)?;
            let wrapped: Vec<HftokEncoding> = encodings.into_iter().map(HftokEncoding).collect();
            *out_batch = Box::into_raw(Box::new(HftokEncodingBatch(wrapped)));
            Ok(())
        })
    }
}

/// Decodes token IDs back into a library-owned, NUL-terminated UTF-8 `hftok_string_t`.
///
/// Free `out_text` with `hftok_string_free`.
/// `out_text` is zeroed to `{NULL, 0}` on entry. `out_err` may be `NULL`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hftok_tokenizer_decode(
    tok: *const HftokTokenizer,
    ids: *const u32,
    ids_len: usize,
    skip_special_tokens: bool,
    out_text: *mut HftokString,
    out_err: *mut *mut HftokError,
) -> HftokStatus {
    if !out_text.is_null() {
        // SAFETY: caller passed a writable out-pointer.
        unsafe { *out_text = HftokString::NULL };
    }
    unsafe {
        ffi_guard(out_err, || {
            if tok.is_null() {
                return Err(HftokError::invalid_arg("tok must not be NULL"));
            }
            if out_text.is_null() {
                return Err(HftokError::invalid_arg("out_text must not be NULL"));
            }
            let ids = slice_from_raw(ids, ids_len, "ids")?;
            let decoded = (*tok)
                .0
                .decode(ids, skip_special_tokens)
                .map_err(HftokError::from_encode_err)?;
            *out_text = HftokString::from_rust_string(decoded);
            Ok(())
        })
    }
}

/// Returns the vocabulary size (model vocab + added tokens when `with_added_tokens` is `true`),
/// or `0` if `tok == NULL`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hftok_tokenizer_vocab_size(
    tok: *const HftokTokenizer,
    with_added_tokens: bool,
) -> usize {
    if tok.is_null() {
        return 0;
    }
    // SAFETY: `tok` is valid for shared reads when non-NULL.
    unsafe { (*tok).0.get_vocab_size(with_added_tokens) }
}

/// Looks up the token ID for `token` (exact vocabulary spelling, e.g. `"Ġworld"`).
///
/// Returns `HFTOK_OK` and writes `*out_id`, or `HFTOK_ERR_NOT_FOUND` if absent.
/// Returns `HFTOK_ERR_INVALID_ARG` or `HFTOK_ERR_INVALID_UTF8` on invalid inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hftok_tokenizer_token_to_id(
    tok: *const HftokTokenizer,
    token: HftokStr,
    out_id: *mut u32,
) -> HftokStatus {
    ffi_status(|| {
        if !out_id.is_null() {
            // SAFETY: caller passed a writable out-pointer.
            unsafe { *out_id = 0 };
        }
        if tok.is_null() || out_id.is_null() {
            return HFTOK_ERR_INVALID_ARG;
        }
        let token_str = match unsafe { token.as_str("token") } {
            Ok(s) => s,
            Err(_) => {
                return if token.data.is_null() && token.len > 0 {
                    HFTOK_ERR_INVALID_ARG
                } else {
                    HFTOK_ERR_INVALID_UTF8
                };
            }
        };
        // SAFETY: `tok` is valid for shared reads when non-NULL.
        match unsafe { (*tok).0.token_to_id(token_str) } {
            Some(id) => {
                // SAFETY: `out_id` was checked non-NULL.
                unsafe { *out_id = id };
                HFTOK_OK
            }
            None => HFTOK_ERR_NOT_FOUND,
        }
    })
}

/// Looks up the vocabulary token string for `id`.
///
/// Returns `HFTOK_OK` and writes an owned `hftok_string_t` (free with `hftok_string_free`),
/// or `HFTOK_ERR_NOT_FOUND` if `id` is not in the vocabulary.
/// `out_token` is zeroed to `{NULL, 0}` on entry.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hftok_tokenizer_id_to_token(
    tok: *const HftokTokenizer,
    id: u32,
    out_token: *mut HftokString,
) -> HftokStatus {
    ffi_status(|| {
        if !out_token.is_null() {
            // SAFETY: caller passed a writable out-pointer.
            unsafe { *out_token = HftokString::NULL };
        }
        if tok.is_null() || out_token.is_null() {
            return HFTOK_ERR_INVALID_ARG;
        }
        // SAFETY: `tok` is valid for shared reads when non-NULL.
        match unsafe { (*tok).0.id_to_token(id) } {
            Some(s) => {
                // SAFETY: `out_token` was checked non-NULL.
                unsafe { *out_token = HftokString::from_rust_string(s) };
                HFTOK_OK
            }
            None => HFTOK_ERR_NOT_FOUND,
        }
    })
}

/// Looks up the token assigned to a named role (e.g. `"eos_token"`, `"bos_token"`, `"pad_token"`).
///
/// Returns `HFTOK_OK` and writes a borrowed `hftok_str_t` valid for the lifetime of `tok`,
/// or `HFTOK_ERR_NOT_FOUND` if the role is not declared.
/// `out_token` is zeroed to `{NULL, 0}` on entry.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hftok_tokenizer_token_for_role(
    tok: *const HftokTokenizer,
    role: HftokStr,
    out_token: *mut HftokStr,
) -> HftokStatus {
    ffi_status(|| {
        if !out_token.is_null() {
            // SAFETY: caller passed a writable out-pointer.
            unsafe { *out_token = HftokStr::EMPTY };
        }
        if tok.is_null() || out_token.is_null() {
            return HFTOK_ERR_INVALID_ARG;
        }
        let role_str = match unsafe { role.as_str("role") } {
            Ok(s) => s,
            Err(_) => {
                return if role.data.is_null() && role.len > 0 {
                    HFTOK_ERR_INVALID_ARG
                } else {
                    HFTOK_ERR_INVALID_UTF8
                };
            }
        };
        // SAFETY: `tok` is valid for shared reads; returned `&str` borrows from `Arc<TokenizerInner>`.
        match unsafe { (*tok).0.get_token_for_role(role_str) } {
            Some(s) => {
                // SAFETY: `out_token` was checked non-NULL.
                unsafe { *out_token = HftokStr::from_borrowed(s) };
                HFTOK_OK
            }
            None => HFTOK_ERR_NOT_FOUND,
        }
    })
}

/// Sets the process-wide number of worker threads used for parallel batch encoding.
///
/// - `0` resets to the default (available hardware parallelism).
/// - `1` disables the background thread pool and runs on caller threads.
///
/// Thread-safe and Unix fork-safe. Returns `HFTOK_ERR_UNSUPPORTED` when built without
/// the `parallelism` Cargo feature (unless `num_threads == 1`).
#[unsafe(no_mangle)]
pub extern "C" fn hftok_set_num_threads(num_threads: usize) -> HftokStatus {
    ffi_status(|| {
        #[cfg(feature = "parallelism")]
        {
            tk_encode::parallelism::set_num_threads(num_threads);
            HFTOK_OK
        }
        #[cfg(not(feature = "parallelism"))]
        {
            if num_threads == 1 {
                HFTOK_OK
            } else {
                HFTOK_ERR_UNSUPPORTED
            }
        }
    })
}
