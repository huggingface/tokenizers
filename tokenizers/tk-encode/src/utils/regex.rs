//! The regex engine that runs a regex pattern.
//!
//! The engine is optional. Only a regex pattern that bitcannon does not cover needs it.
//! With the `fancy-regex` feature off, a stub compiles and those patterns fail at load.

#[cfg(feature = "fancy-regex")]
mod fancy_regex;
#[cfg(feature = "fancy-regex")]
pub use self::fancy_regex::SysRegex;
#[cfg(not(feature = "fancy-regex"))]
mod no_regex;
#[cfg(not(feature = "fancy-regex"))]
pub use no_regex::SysRegex;
