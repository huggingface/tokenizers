//! Status codes, opaque error handle, and panic-catching FFI boundary helpers.

use std::ffi::{CString, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};

/// Status code returned by fallible `hftok_*` functions (`HFTOK_OK == 0`).
///
/// Backed by `int32_t` so new status codes can be appended across `1.x` without
/// changing ABI size or existing values.
pub type HftokStatus = i32;

/// Operation succeeded.
pub const HFTOK_OK: i32 = 0;
/// Invalid argument (e.g. NULL required pointer or invalid enum value).
pub const HFTOK_ERR_INVALID_ARG: i32 = 1;
/// Input bytes are not valid UTF-8.
pub const HFTOK_ERR_INVALID_UTF8: i32 = 2;
/// Filesystem or network I/O failure.
pub const HFTOK_ERR_IO: i32 = 3;
/// Invalid JSON, unsupported schema, or legacy config conversion error.
pub const HFTOK_ERR_PARSE: i32 = 4;
/// Requested feature or tokenizer component was compiled out of this build.
pub const HFTOK_ERR_UNSUPPORTED: i32 = 5;
/// Requested token ID, token string, or role was not found.
pub const HFTOK_ERR_NOT_FOUND: i32 = 6;
/// Truncation failed (e.g. `OnlySecond` without a pair, or sequence too short).
pub const HFTOK_ERR_TRUNCATION: i32 = 7;
/// Prefix mismatch during streaming decode.
pub const HFTOK_ERR_DECODE_STREAM: i32 = 8;
/// Unexpected internal error or caught Rust panic.
pub const HFTOK_ERR_INTERNAL: i32 = 9;

static EMPTY_CSTR: &[u8] = b"\0";

/// Opaque heap-allocated error object carrying a status code and detailed UTF-8 message.
pub struct HftokError {
    code: HftokStatus,
    message: CString,
}

impl HftokError {
    pub(crate) fn new(code: HftokStatus, message: impl Into<String>) -> Self {
        let mut msg = message.into();
        // Strip interior NUL bytes so CString::new cannot fail.
        if msg.contains('\0') {
            msg = msg.replace('\0', "\\0");
        }
        let message = CString::new(msg).unwrap_or_default();
        Self { code, message }
    }

    pub(crate) fn invalid_arg(message: impl Into<String>) -> Self {
        Self::new(HFTOK_ERR_INVALID_ARG, message)
    }

    pub(crate) fn invalid_utf8(err: std::str::Utf8Error) -> Self {
        Self::new(HFTOK_ERR_INVALID_UTF8, format!("invalid UTF-8: {err}"))
    }

    pub(crate) fn io(err: impl std::fmt::Display) -> Self {
        Self::new(HFTOK_ERR_IO, err.to_string())
    }

    #[cfg(feature = "convert")]
    pub(crate) fn parse(err: impl std::fmt::Display) -> Self {
        Self::new(HFTOK_ERR_PARSE, err.to_string())
    }

    pub(crate) fn unsupported(message: impl Into<String>) -> Self {
        Self::new(HFTOK_ERR_UNSUPPORTED, message)
    }

    pub(crate) fn from_encode_err(err: tk_encode::Error) -> Self {
        let msg = err.to_string();
        if msg.starts_with("Truncation error:") {
            Self::new(HFTOK_ERR_TRUNCATION, msg)
        } else {
            Self::new(HFTOK_ERR_INTERNAL, msg)
        }
    }

    pub(crate) fn from_serialize_err(err: tk_encode::Error) -> Self {
        let msg = err.to_string();
        if is_unsupported_feature_msg(&msg) {
            Self::new(HFTOK_ERR_UNSUPPORTED, msg)
        } else {
            Self::new(HFTOK_ERR_PARSE, msg)
        }
    }
}

pub(crate) fn is_unsupported_feature_msg(msg: &str) -> bool {
    msg.contains("which is off in this build")
}

/// Internal result alias for fallible FFI operations.
pub(crate) type FfiResult<T> = Result<T, HftokError>;

/// Writes `*out_err = NULL` on entry and populates it on error if non-NULL.
/// Wraps `f` in `catch_unwind` so no Rust panic can unwind across `extern "C"`.
pub(crate) unsafe fn ffi_guard<F>(out_err: *mut *mut HftokError, f: F) -> HftokStatus
where
    F: FnOnce() -> FfiResult<()>,
{
    if !out_err.is_null() {
        // SAFETY: caller passed a writable out-pointer.
        unsafe { *out_err = std::ptr::null_mut() };
    }

    let result = match catch_unwind(AssertUnwindSafe(f)) {
        Ok(res) => res,
        Err(payload) => {
            let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                format!("internal panic: {s}")
            } else if let Some(s) = payload.downcast_ref::<String>() {
                format!("internal panic: {s}")
            } else {
                "internal panic".to_owned()
            };
            Err(HftokError::new(HFTOK_ERR_INTERNAL, msg))
        }
    };

    match result {
        Ok(()) => HFTOK_OK,
        Err(err) => {
            let code = err.code;
            if !out_err.is_null() {
                // SAFETY: caller passed a writable out-pointer.
                unsafe { *out_err = Box::into_raw(Box::new(err)) };
            }
            code
        }
    }
}

/// Panic-safe wrapper for status-only functions without an `out_err` parameter.
pub(crate) fn ffi_status<F>(f: F) -> HftokStatus
where
    F: FnOnce() -> HftokStatus,
{
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(status) => status,
        Err(_) => HFTOK_ERR_INTERNAL,
    }
}

/// Returns the status code of `err`, or `HFTOK_OK` if `err == NULL`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hftok_error_code(err: *const HftokError) -> HftokStatus {
    if err.is_null() {
        return HFTOK_OK;
    }
    // SAFETY: caller guarantees `err` is valid when non-NULL.
    unsafe { (*err).code }
}

/// Returns a NUL-terminated UTF-8 message for `err`, or `""` if `err == NULL`.
///
/// The returned pointer is borrowed and remains valid until `hftok_error_free(err)` is called.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hftok_error_message(err: *const HftokError) -> *const c_char {
    if err.is_null() {
        return EMPTY_CSTR.as_ptr().cast();
    }
    // SAFETY: caller guarantees `err` is valid when non-NULL.
    unsafe { (*err).message.as_ptr() }
}

/// Frees an `hftok_error_t` handle. Passing `NULL` is a safe no-op.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hftok_error_free(err: *mut HftokError) {
    if err.is_null() {
        return;
    }
    // SAFETY: `err` was allocated via `Box::into_raw(Box::new(HftokError))`.
    drop(unsafe { Box::from_raw(err) });
}
