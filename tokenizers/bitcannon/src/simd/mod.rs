//! Pure safe Rust SIMD-friendly 64-byte kernels (auto-vectorizes across aarch64 NEON,
//! x86_64 SSE2/AVX2/AVX-512, wasm32 SIMD128, and riscv64 RVV).
pub(crate) mod safe;
