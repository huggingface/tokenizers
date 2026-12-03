//! Frozen core C value types (`hftok_str_t`, `hftok_string_t`, `hftok_input_t`)
//! and safe slice/UTF-8 conversion helpers.

use std::ffi::c_char;

use tk_encode::pipeline::Input;

use crate::error::{FfiResult, HftokError};

/// Static NUL sentinel used for empty owned strings (avoids heap allocation while
/// keeping `data` non-NULL and NUL-terminated).
static EMPTY_NUL: [u8; 1] = [0];

/// Borrowed UTF-8 byte slice (fixed layout for all `1.x`).
///
/// Not required to be NUL-terminated. `data` may be `NULL` only when `len == 0`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct HftokStr {
    pub data: *const c_char,
    pub len: usize,
}

impl HftokStr {
    pub const EMPTY: Self = Self {
        data: std::ptr::null(),
        len: 0,
    };

    pub(crate) fn from_borrowed(s: &str) -> Self {
        Self {
            data: s.as_ptr().cast(),
            len: s.len(),
        }
    }

    /// Validates `self` as a UTF-8 `&str`, safely handling `{NULL, 0}` without
    /// ever calling `std::slice::from_raw_parts` on a null pointer.
    pub(crate) unsafe fn as_str<'a>(self, name: &str) -> FfiResult<&'a str> {
        let bytes = unsafe { slice_from_raw(self.data.cast::<u8>(), self.len, name)? };
        std::str::from_utf8(bytes).map_err(HftokError::invalid_utf8)
    }
}

/// Library-owned UTF-8 string (fixed layout for all `1.x`).
///
/// Always NUL-terminated at `data[len] == '\0'` when `data != NULL`, so C callers
/// can pass `s.data` directly to C string APIs while Zig/C++ callers can use
/// `(s.data, s.len)`. Must be released with `hftok_string_free(&s)`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct HftokString {
    pub data: *const c_char,
    pub len: usize,
}

impl HftokString {
    /// Absent / cleared string (`{NULL, 0}`).
    pub const NULL: Self = Self {
        data: std::ptr::null(),
        len: 0,
    };

    /// Transfers ownership of a Rust `String` into a NUL-terminated `HftokString`.
    pub(crate) fn from_rust_string(mut s: String) -> Self {
        if s.is_empty() {
            return Self {
                data: EMPTY_NUL.as_ptr().cast(),
                len: 0,
            };
        }
        let len = s.len();
        s.push('\0');
        let boxed: Box<[u8]> = s.into_bytes().into_boxed_slice();
        debug_assert_eq!(boxed.len(), len + 1);
        let ptr = Box::into_raw(boxed).cast::<u8>();
        Self {
            data: ptr.cast(),
            len,
        }
    }
}

/// A single text or pair of texts (fixed layout for all `1.x`).
///
/// - If `second.data == NULL` and `second.len == 0`, this is a single sequence.
/// - If `second.data != NULL` (even when `second.len == 0`, i.e. `""`), this is a pair.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct HftokInput {
    pub first: HftokStr,
    pub second: HftokStr,
}

impl HftokInput {
    pub(crate) unsafe fn to_pipeline_input(self) -> FfiResult<Input> {
        let first = unsafe { self.first.as_str("input.first")? };
        if self.second.data.is_null() {
            if self.second.len != 0 {
                return Err(HftokError::invalid_arg(
                    "input.second.data is NULL while input.second.len > 0",
                ));
            }
            Ok(Input::Single(first.to_owned()))
        } else {
            let second = unsafe { self.second.as_str("input.second")? };
            Ok(Input::Pair(first.to_owned(), second.to_owned()))
        }
    }
}

/// Safely converts a C `(ptr, len)` pair into a Rust slice.
///
/// Short-circuits `len == 0` to `&[]` before calling `std::slice::from_raw_parts`,
/// avoiding Rust UB when C callers pass `{NULL, 0}` for empty slices.
pub(crate) unsafe fn slice_from_raw<'a, T>(
    ptr: *const T,
    len: usize,
    name: &str,
) -> FfiResult<&'a [T]> {
    if len == 0 {
        return Ok(&[]);
    }
    if ptr.is_null() {
        return Err(HftokError::invalid_arg(format!(
            "{name} pointer is NULL while length is {len}"
        )));
    }
    let byte_len = len
        .checked_mul(std::mem::size_of::<T>())
        .ok_or_else(|| HftokError::invalid_arg(format!("{name} length overflows usize")))?;
    if byte_len > isize::MAX as usize {
        return Err(HftokError::invalid_arg(format!(
            "{name} byte length exceeds isize::MAX"
        )));
    }
    // SAFETY: `ptr` is non-NULL, `len > 0`, and total byte size <= `isize::MAX`.
    // Caller upholds validity and alignment for the duration of the FFI call.
    Ok(unsafe { std::slice::from_raw_parts(ptr, len) })
}

/// Frees a library-owned `hftok_string_t` and resets `{data, len}` to `{NULL, 0}`.
///
/// Passing `NULL` or an already-freed `{NULL, 0}` string is a safe no-op.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hftok_string_free(str: *mut HftokString) {
    if str.is_null() {
        return;
    }
    // SAFETY: caller passed a valid writable pointer.
    let s = unsafe { &mut *str };
    if !s.data.is_null() && s.data != EMPTY_NUL.as_ptr().cast() {
        let slice_ptr =
            std::ptr::slice_from_raw_parts_mut(s.data.cast_mut().cast::<u8>(), s.len + 1);
        // SAFETY: non-sentinel `data` was allocated by `HftokString::from_rust_string`
        // as a `Box<[u8]>` of exact length `len + 1`.
        drop(unsafe { Box::from_raw(slice_ptr) });
    }
    s.data = std::ptr::null();
    s.len = 0;
}
