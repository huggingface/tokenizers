//! One module per pre-tokenization **regex**, each unrolled against the primitives in
//! [`crate`]. Models that ship the same regex share a module — o200k covers Llama-4, gpt-oss and
//! MiniMax-M2; cl100k covers Llama-3, GLM-4.6 and (at digit cap 1) Qwen.
//!
//! o200k, tekken and kimi are one parameterized grammar ([`family_o200k`]); deepseek, cl100k and
//! gpt2 stay separate because their grammars genuinely diverge.

pub(crate) mod cl100k;
pub(crate) mod deepseek;
mod family_gpt;
pub(crate) mod family_o200k;
pub(crate) mod gpt2;
