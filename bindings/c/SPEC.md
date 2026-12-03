# Tokenizers v1 C Bindings Specification

This document specifies the C ABI for `libtokenizers` (`bindings/c` → `include/tokenizers.h`).

## Scope & Goals

- **Lean inference surface**: Built directly on the stabilized, read-only Tokenizers v1 pipeline (`tk-encode`, `tk-serialize`, and optionally `tk-convert`). Exposes loading (`from_json`, `from_file`, `from_pretrained`), encoding (`encode`, `encode_batch`), decoding (`decode`, `hftok_decode_stream_t`), vocabulary & special-token role queries, and thread-pool configuration.
- **Systems & multi-language friendly**: Pure C99/C11 header generated via `cbindgen`, consumable directly from C, C++, Zig (`@cImport` / `translate-c`), Go (`cgo`), Swift, and Python `ctypes`. Produces both static (`libtokenizers.a`) and shared (`libtokenizers.{so,dylib}` / `tokenizers.dll`) libraries.
- **Forward-compatible `1.x` ABI**: Every extensible type (`hftok_tokenizer_t`, `hftok_encoding_t`, `hftok_encoding_batch_t`, `hftok_decode_stream_t`, `hftok_error_t`, `hftok_encode_options_t`, `hftok_pretrained_options_t`) is an opaque handle. Only minimal frozen value types (`hftok_str_t`, `hftok_string_t`, `hftok_input_t`) are exposed by layout.
- **Feature-invariant C ABI**: `tokenizers.h` and all exported symbols are identical regardless of which Cargo features are compiled in. Calling a function or loading a model whose Cargo feature is compiled out returns `HFTOK_ERR_UNSUPPORTED` with an actionable error message.
- **Library-owned outputs only**: No mutable caller-owned output buffers cross the FFI boundary. `hftok_encoding_*` getters return zero-copy borrowed views into Rust memory.

## ABI Stability & Extension Rules

1. **Runtime & compile-time ABI version**:
   - `#define HFTOK_ABI_VERSION 1` and `uint32_t hftok_abi_version(void)`. Dynamic loaders can verify `hftok_abi_version() == HFTOK_ABI_VERSION` at startup.
2. **Frozen value types (fixed layout for all `1.x`)**:
   - `hftok_str_t { const char *data; size_t len; }` (borrowed UTF-8 slice)
   - `hftok_string_t { const char *data; size_t len; }` (owned, NUL-terminated UTF-8 buffer)
   - `hftok_input_t { hftok_str_t first; hftok_str_t second; }` (single or pair input)
3. **Fixed-width, UB-safe enums (`int32_t`)**:
   - Every enum type (`hftok_status_t`, `hftok_direction_t`, `hftok_padding_strategy_t`, `hftok_truncation_strategy_t`) is a `typedef int32_t` paired with named constants (`#[repr(transparent)]` `i32` in Rust), so unknown integers passed from C never cause Undefined Behavior and are cleanly rejected with `HFTOK_ERR_INVALID_ARG`.
   - New enum values may only be appended with new numeric values; existing values never change.
4. **Extending `1.x` without breaking ABI**:
   - New encode or pretrained options → add a setter on `hftok_encode_options_t` / `hftok_pretrained_options_t`.
   - New `Encoding` fields (e.g. offsets, word IDs) → add a zero-copy getter on `hftok_encoding_t`.
   - New `Tokenizer` capabilities (e.g. serialization, builder APIs) → add new functions / opaque handles.
   - Breaking changes → bump `HFTOK_ABI_VERSION`, major version (`2.0`), and shared library SONAME.

## Safety & Error-Handling Contract

- **Error model**: Fallible functions return `hftok_status_t` (`HFTOK_OK == 0`) and accept an optional `hftok_error_t **out_err` (pass `NULL` to ignore diagnostic details — zero allocation and zero leak risk).
- **Defensive out-parameter initialization**: Every fallible function zeroes `*out_*` (`NULL` or `{NULL, 0}`) on entry before any work that can fail, so C `goto cleanup;` and Zig `defer` can free unconditionally.
- **NULL-safe destructors**: Every `*_free` function is a no-op when passed `NULL`. `hftok_string_free` resets `{data, len}` to `{NULL, 0}` after freeing.
- **Empty slices**: `{NULL, 0}` is accepted everywhere a `hftok_str_t` or `(ptr, len)` slice is taken; `ptr == NULL` with `len > 0` returns `HFTOK_ERR_INVALID_ARG`.
- **Panic isolation**: Every `extern "C"` entry point runs inside `std::panic::catch_unwind`, converting unexpected Rust panics into `HFTOK_ERR_INTERNAL` under `panic = "unwind"` (under `minsize` builds with `panic = "abort"`, panics safely abort without unwinding across FFI).
- **Booleans**: Functions accept C99 `bool` (`<stdbool.h>`); non-C callers must pass `0` (`false`) or `1` (`true`).

## Ownership, Lifetime & Thread-Safety Matrix

| Type | Ownership | Destructor | Thread Safety |
|---|---|---|---|
| `hftok_tokenizer_t*` | Caller-owned (refcounted `Arc`) | `hftok_tokenizer_free` | **Thread-safe** (`Send + Sync`); concurrent `encode`/`decode`/vocab calls require no locking. |
| `hftok_encode_options_t*` | Caller-owned | `hftok_encode_options_free` | Safe for concurrent reads (`const *`) once configured; do not mutate concurrently. |
| `hftok_pretrained_options_t*` | Caller-owned | `hftok_pretrained_options_free` | Safe for concurrent reads (`const *`) once configured; do not mutate concurrently. |
| `hftok_encoding_t*` (from `encode`) | Caller-owned | `hftok_encoding_free` | Immutable after creation; safe for concurrent reads. |
| `const hftok_encoding_t*` (from `batch_get`) | Borrowed from `hftok_encoding_batch_t` | *(owned by batch)* | Valid until `hftok_encoding_batch_free`. |
| `hftok_encoding_batch_t*` | Caller-owned | `hftok_encoding_batch_free` | Immutable after creation; safe for concurrent reads. |
| `hftok_decode_stream_t*` | Caller-owned | `hftok_decode_stream_free` | **Not thread-safe**; use one per generation stream or synchronize externally. |
| `hftok_string_t` | Caller-owned (NUL-terminated) | `hftok_string_free(&s)` | Value type; `hftok_string_free` zeroes struct. |
| `hftok_str_t` | Borrowed slice | *(none)* | Valid for lifetime of source (`tok` for `token_for_role`, caller buffer for inputs). |
| `hftok_error_t*` | Caller-owned | `hftok_error_free` | Immutable after creation. |

`hftok_set_num_threads` configures the process-wide rayon thread pool (thread-safe and Unix fork-safe via `pthread_atfork` in `tk-encode`). Pass `1` (or build without the `parallelism` feature) to run strictly on caller threads.

## Cargo Features

| Feature | Default | Effect |
|---|---|---|
| `bpe` | yes | BPE model |
| `unigram` | yes | Unigram model |
| `wordpiece` | yes | WordPiece model |
| `wordlevel` | yes | WordLevel model |
| `normalizers` | yes | Unicode table-backed normalizers (NFC/NFD/NFKC/NFKD, Nmt, Bert, Precompiled, StripAccents) |
| `unicode-scripts` | yes | `UnicodeScripts` pre-tokenizer |
| `parallelism` | yes | Rayon-backed parallel batch encoding |
| `regex` | yes | `fancy-regex` fallback for `Split` / `Replace` patterns outside `bitcannon` |
| `convert` | yes | Transparent legacy `1.0` → canonical `2.0` upgrade via `tk-convert` (links `serde_json`) |
| `http` | yes | `hftok_tokenizer_from_pretrained` via `hf-hub` (`rustls-tls`, no system OpenSSL) |

Slim builds (e.g., BPE-only, zero-serde, zero-HTTP, zero-rayon):

```bash
cargo build --release --no-default-features --features bpe,normalizers
```
