//! Opaque, forward-compatible options builders (`hftok_encode_options_t`,
//! `hftok_pretrained_options_t`) and UB-safe `int32_t` strategy/direction constants.

use tk_encode::pipeline::{self, Override};
use tk_encode::{
    PaddingDirection, PaddingParams, PaddingStrategy, TruncationDirection, TruncationParams,
    TruncationStrategy,
};

use crate::error::{
    HFTOK_ERR_INVALID_ARG, HFTOK_ERR_INVALID_UTF8, HFTOK_OK, HftokStatus, ffi_status,
};
use crate::types::HftokStr;

/// Padding or truncation direction (`int32_t`-backed for ABI stability).
pub type HftokDirection = i32;
/// Pad or truncate on the right (end of sequence). Default.
pub const HFTOK_DIRECTION_RIGHT: i32 = 0;
/// Pad or truncate on the left (beginning of sequence).
pub const HFTOK_DIRECTION_LEFT: i32 = 1;

/// Padding strategy (`int32_t`-backed for ABI stability).
pub type HftokPaddingStrategy = i32;
/// Pad every sequence in a batch to the length of the longest item. Default.
pub const HFTOK_PADDING_BATCH_LONGEST: i32 = 0;
/// Pad every sequence to an exact `fixed_length`.
pub const HFTOK_PADDING_FIXED: i32 = 1;

/// Truncation strategy (`int32_t`-backed for ABI stability).
pub type HftokTruncationStrategy = i32;
/// Truncate the longer sequence of a pair first. Default.
pub const HFTOK_TRUNCATION_LONGEST_FIRST: i32 = 0;
/// Truncate only the first sequence of a pair.
pub const HFTOK_TRUNCATION_ONLY_FIRST: i32 = 1;
/// Truncate only the second sequence of a pair (errors on single inputs).
pub const HFTOK_TRUNCATION_ONLY_SECOND: i32 = 2;

/// Opaque builder for `hftok_tokenizer_from_pretrained` options.
#[derive(Debug, Clone)]
pub struct HftokPretrainedOptions {
    pub(crate) revision: String,
    pub(crate) token: Option<String>,
}

impl Default for HftokPretrainedOptions {
    fn default() -> Self {
        Self {
            revision: "main".to_owned(),
            token: None,
        }
    }
}

/// Creates a `from_pretrained` options handle initialized to defaults
/// (`revision = "main"`, auth token from `HF_TOKEN` / local login cache).
#[unsafe(no_mangle)]
pub extern "C" fn hftok_pretrained_options_new() -> *mut HftokPretrainedOptions {
    Box::into_raw(Box::new(HftokPretrainedOptions::default()))
}

/// Sets the git revision (branch, tag, or commit). An empty slice resets to `"main"`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hftok_pretrained_options_set_revision(
    opts: *mut HftokPretrainedOptions,
    revision: HftokStr,
) -> HftokStatus {
    ffi_status(|| {
        if opts.is_null() {
            return HFTOK_ERR_INVALID_ARG;
        }
        let rev = match unsafe { revision.as_str("revision") } {
            Ok(s) => s,
            Err(_) => {
                return if revision.data.is_null() && revision.len > 0 {
                    HFTOK_ERR_INVALID_ARG
                } else {
                    HFTOK_ERR_INVALID_UTF8
                };
            }
        };
        // SAFETY: `opts` was checked non-NULL and caller holds exclusive access.
        let opts = unsafe { &mut *opts };
        opts.revision = if rev.is_empty() {
            "main".to_owned()
        } else {
            rev.to_owned()
        };
        HFTOK_OK
    })
}

/// Sets the Hugging Face Hub auth token. An empty slice resets to `HF_TOKEN` / local login cache.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hftok_pretrained_options_set_token(
    opts: *mut HftokPretrainedOptions,
    token: HftokStr,
) -> HftokStatus {
    ffi_status(|| {
        if opts.is_null() {
            return HFTOK_ERR_INVALID_ARG;
        }
        let tok = match unsafe { token.as_str("token") } {
            Ok(s) => s,
            Err(_) => {
                return if token.data.is_null() && token.len > 0 {
                    HFTOK_ERR_INVALID_ARG
                } else {
                    HFTOK_ERR_INVALID_UTF8
                };
            }
        };
        // SAFETY: `opts` was checked non-NULL and caller holds exclusive access.
        let opts = unsafe { &mut *opts };
        opts.token = if tok.is_empty() {
            None
        } else {
            Some(tok.to_owned())
        };
        HFTOK_OK
    })
}

/// Frees a pretrained options handle. Passing `NULL` is a safe no-op.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hftok_pretrained_options_free(opts: *mut HftokPretrainedOptions) {
    if opts.is_null() {
        return;
    }
    // SAFETY: `opts` was allocated by `hftok_pretrained_options_new`.
    drop(unsafe { Box::from_raw(opts) });
}

/// Opaque builder for `hftok_tokenizer_encode` / `hftok_tokenizer_encode_batch` options.
///
/// Safe to share (`const *`) concurrently across threads once configured.
#[derive(Debug, Clone, Default)]
pub struct HftokEncodeOptions(pub(crate) pipeline::EncodeOptions);

/// Creates an encode options handle initialized to defaults:
/// `add_special_tokens = true`, `encode_special_tokens = false`,
/// padding and truncation inherited from the tokenizer's config.
#[unsafe(no_mangle)]
pub extern "C" fn hftok_encode_options_new() -> *mut HftokEncodeOptions {
    Box::into_raw(Box::new(HftokEncodeOptions::default()))
}

/// Sets whether the post-processor inserts framing special tokens (e.g. `[CLS]`, `[SEP]`).
/// Default: `true`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hftok_encode_options_set_add_special_tokens(
    opts: *mut HftokEncodeOptions,
    value: bool,
) -> HftokStatus {
    ffi_status(|| {
        if opts.is_null() {
            return HFTOK_ERR_INVALID_ARG;
        }
        // SAFETY: `opts` is non-NULL and exclusively borrowed.
        unsafe { (*opts).0.add_special_tokens = value };
        HFTOK_OK
    })
}

/// Sets whether special tokens written in input text go through the model (`true`)
/// or match as added tokens (`false`). Default: `false`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hftok_encode_options_set_encode_special_tokens(
    opts: *mut HftokEncodeOptions,
    value: bool,
) -> HftokStatus {
    ffi_status(|| {
        if opts.is_null() {
            return HFTOK_ERR_INVALID_ARG;
        }
        // SAFETY: `opts` is non-NULL and exclusively borrowed.
        unsafe { (*opts).0.encode_special_tokens = value };
        HFTOK_OK
    })
}

/// Resets padding to inherit the tokenizer's configured padding.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hftok_encode_options_set_padding_inherit(
    opts: *mut HftokEncodeOptions,
) -> HftokStatus {
    ffi_status(|| {
        if opts.is_null() {
            return HFTOK_ERR_INVALID_ARG;
        }
        // SAFETY: `opts` is non-NULL and exclusively borrowed.
        unsafe { (*opts).0.padding = Override::InheritConfig };
        HFTOK_OK
    })
}

/// Disables padding for calls using these options.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hftok_encode_options_set_padding_off(
    opts: *mut HftokEncodeOptions,
) -> HftokStatus {
    ffi_status(|| {
        if opts.is_null() {
            return HFTOK_ERR_INVALID_ARG;
        }
        // SAFETY: `opts` is non-NULL and exclusively borrowed.
        unsafe { (*opts).0.padding = Override::Off };
        HFTOK_OK
    })
}

/// Overrides padding with explicit parameters.
///
/// `fixed_length` is used when `strategy == HFTOK_PADDING_FIXED`.
/// `pad_to_multiple_of == 0` disables rounding to a multiple.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hftok_encode_options_set_padding(
    opts: *mut HftokEncodeOptions,
    strategy: HftokPaddingStrategy,
    fixed_length: usize,
    direction: HftokDirection,
    pad_id: u32,
    pad_type_id: u32,
    pad_to_multiple_of: usize,
) -> HftokStatus {
    ffi_status(|| {
        if opts.is_null() {
            return HFTOK_ERR_INVALID_ARG;
        }
        let strategy = match strategy {
            HFTOK_PADDING_BATCH_LONGEST => PaddingStrategy::BatchLongest,
            HFTOK_PADDING_FIXED => PaddingStrategy::Fixed(fixed_length),
            _ => return HFTOK_ERR_INVALID_ARG,
        };
        let direction = match direction {
            HFTOK_DIRECTION_RIGHT => PaddingDirection::Right,
            HFTOK_DIRECTION_LEFT => PaddingDirection::Left,
            _ => return HFTOK_ERR_INVALID_ARG,
        };
        let mut params = PaddingParams::default();
        params.strategy = strategy;
        params.direction = direction;
        params.pad_id = pad_id;
        params.pad_type_id = pad_type_id;
        params.pad_to_multiple_of = (pad_to_multiple_of > 0).then_some(pad_to_multiple_of);
        // SAFETY: `opts` is non-NULL and exclusively borrowed.
        unsafe { (*opts).0.padding = Override::With(params) };
        HFTOK_OK
    })
}

/// Resets truncation to inherit the tokenizer's configured truncation.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hftok_encode_options_set_truncation_inherit(
    opts: *mut HftokEncodeOptions,
) -> HftokStatus {
    ffi_status(|| {
        if opts.is_null() {
            return HFTOK_ERR_INVALID_ARG;
        }
        // SAFETY: `opts` is non-NULL and exclusively borrowed.
        unsafe { (*opts).0.truncation = Override::InheritConfig };
        HFTOK_OK
    })
}

/// Disables truncation for calls using these options.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hftok_encode_options_set_truncation_off(
    opts: *mut HftokEncodeOptions,
) -> HftokStatus {
    ffi_status(|| {
        if opts.is_null() {
            return HFTOK_ERR_INVALID_ARG;
        }
        // SAFETY: `opts` is non-NULL and exclusively borrowed.
        unsafe { (*opts).0.truncation = Override::Off };
        HFTOK_OK
    })
}

/// Overrides truncation with explicit parameters (`max_length` includes special tokens).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hftok_encode_options_set_truncation(
    opts: *mut HftokEncodeOptions,
    max_length: usize,
    strategy: HftokTruncationStrategy,
    direction: HftokDirection,
) -> HftokStatus {
    ffi_status(|| {
        if opts.is_null() {
            return HFTOK_ERR_INVALID_ARG;
        }
        let strategy = match strategy {
            HFTOK_TRUNCATION_LONGEST_FIRST => TruncationStrategy::LongestFirst,
            HFTOK_TRUNCATION_ONLY_FIRST => TruncationStrategy::OnlyFirst,
            HFTOK_TRUNCATION_ONLY_SECOND => TruncationStrategy::OnlySecond,
            _ => return HFTOK_ERR_INVALID_ARG,
        };
        let direction = match direction {
            HFTOK_DIRECTION_RIGHT => TruncationDirection::Right,
            HFTOK_DIRECTION_LEFT => TruncationDirection::Left,
            _ => return HFTOK_ERR_INVALID_ARG,
        };
        let mut params = TruncationParams::default();
        params.max_length = max_length;
        params.strategy = strategy;
        params.direction = direction;
        params.stride = 0;
        // SAFETY: `opts` is non-NULL and exclusively borrowed.
        unsafe { (*opts).0.truncation = Override::With(params) };
        HFTOK_OK
    })
}

/// Frees an encode options handle. Passing `NULL` is a safe no-op.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hftok_encode_options_free(opts: *mut HftokEncodeOptions) {
    if opts.is_null() {
        return;
    }
    // SAFETY: `opts` was allocated by `hftok_encode_options_new`.
    drop(unsafe { Box::from_raw(opts) });
}
