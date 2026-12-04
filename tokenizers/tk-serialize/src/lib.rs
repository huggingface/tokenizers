#![cfg_attr(docsrs, feature(doc_cfg))]
#![warn(clippy::all)]
#![allow(clippy::upper_case_acronyms)]
#![doc(html_favicon_url = "https://huggingface.co/favicon.ico")]
#![doc(html_logo_url = "https://huggingface.co/landing/assets/huggingface_logo.svg")]
#![doc = include_str!("../SPEC.md")]

pub mod json;
pub mod schemas;
mod vendored;

#[cfg(feature = "deserialize")]
mod from_json;

#[cfg(feature = "deserialize")]
pub use from_json::{
    from_json, from_json_file, padding_from_json, post_processor_from_json, truncation_from_json,
};

#[cfg(any(feature = "serialize", all(test, feature = "deserialize")))]
mod to_json;

#[cfg(feature = "serialize")]
pub use to_json::{
    padding_to_json, post_processor_to_json, str_to_json, to_json, truncation_to_json,
};
