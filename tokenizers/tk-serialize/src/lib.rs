#![cfg_attr(docsrs, feature(doc_cfg))]
#![warn(clippy::all)]
#![allow(clippy::upper_case_acronyms)]
#![doc(html_favicon_url = "https://huggingface.co/favicon.ico")]
#![doc(html_logo_url = "https://huggingface.co/landing/assets/huggingface_logo.svg")]
#![doc = include_str!("../SPEC.md")]

pub mod json;
// Public for the Python bindings, which generate their component classes from these lists.
#[doc(hidden)]
pub mod schemas;
mod vendored;

/// Standard alphabet, padded on the way out and padding-*indifferent* on the way in, as `base64`
/// 0.13 was under `spm_precompiled`'s serde.
// Public for the Python bindings, which encode `precompiled_charsmap` with it.
#[cfg(feature = "normalizers")]
#[doc(hidden)]
pub const BASE64: base64::engine::GeneralPurpose = base64::engine::GeneralPurpose::new(
    &base64::alphabet::STANDARD,
    base64::engine::GeneralPurposeConfig::new()
        .with_decode_padding_mode(base64::engine::DecodePaddingMode::Indifferent),
);

#[cfg(feature = "deserialize")]
mod from_json;

#[cfg(feature = "deserialize")]
pub use from_json::{
    LoadLimits, from_json, from_json_file, from_json_with_limits, padding_from_json,
    post_processor_from_json, truncation_from_json,
};

#[cfg(any(feature = "serialize", all(test, feature = "deserialize")))]
mod to_json;

#[cfg(feature = "serialize")]
pub use to_json::{
    padding_to_json, piece_normalizer_to_json, post_processor_to_json, to_json, truncation_to_json,
};
// Public for the Python bindings, which write JSON strings in their reprs.
#[cfg(feature = "serialize")]
#[doc(hidden)]
pub use to_json::str_to_json;
