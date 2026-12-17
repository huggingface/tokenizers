//! Process-wide parallelism controls for batch and large-input encoding.

use napi::bindgen_prelude::*;
use napi_derive::napi;

/// Returns the maximum number of threads a single encode call uses, the calling thread included.
///
/// `1` means serial encoding. Defaults to the number of available CPU cores, or the value set
/// with `setMaxThreads`.
///
/// A child process forked after the worker pool has already been created encodes serially
/// regardless of this setting.
#[napi]
pub fn get_max_threads() -> u32 {
  u32::try_from(tokenizers::parallelism::max_threads()).unwrap_or(u32::MAX)
}

/// Sets the maximum number of threads a single encode call uses, for the whole process.
///
/// The count includes the calling thread, so `1` disables the worker pool and encodes serially.
/// Pass `null` or `undefined` (or omit the argument) to restore the default (every available CPU
/// core). Setting the value already in effect keeps the existing worker pool without restarting
/// its threads.
#[napi]
pub fn set_max_threads(max_threads: Option<f64>) -> Result<()> {
  let n = match max_threads {
    None => 0,
    Some(value) => {
      if !value.is_finite() || value.fract() != 0.0 || value < 1.0 || value > u32::MAX as f64 {
        return Err(Error::from_reason(
          "maxThreads must be a positive integer, or null/undefined to restore the default",
        ));
      }
      value as u32 as usize
    }
  };
  tokenizers::parallelism::set_max_threads(n);
  Ok(())
}
