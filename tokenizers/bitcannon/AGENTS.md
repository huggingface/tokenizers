# `bitcannon` Agent & Contributor Guide

This crate implements pure-safe-Rust (plus a tiny `x86_64` `#[target_feature]` runtime-dispatch shim) bit-parallel pre-tokenization. Follow these naming and codegen conventions on every edit.

## Canonical Naming Glossary

Use descriptive, consistent names across all modules — never single-letter or cryptic abbreviations (`p0..p3`, `st`, `bk`, `fw`, `nx`, `pv`, `cy`, `anl`, `osf`, `m`, `n`, `u`, `l`, `c`, `w`, `k`).

### Tag Bit-Planes (`TagPlanes`)
Every codepoint is classified into an 8-bit `Tag(u8)` (`0 | HAN | WORD | NUMERIC | code_nibble`). When extracted into 64-bit bit-planes (`TagPlanes`), use:
- `is_cont`: UTF-8 continuation bytes (`Tag::CONT`)
- `code_bit0`, `code_bit1`, `code_bit2`, `code_bit3`: the 4 binary-encoded bits of `Tag::code_nibble()`
- `is_numeric`: `FLAG_NUMERIC` plane (`char::is_numeric()`)
- `is_word`: `FLAG_WORD` plane (`\w`)
- `is_han`: `FLAG_HAN` plane (`Script=Han`)
- `cjk_mask`: DeepSeek Split-2 CJK/Kana auxiliary range

### Block Driver & Geometry (`BlockCtx<B>`, `BlockOut`)
- `BlockCtx<B>`: `current`, `next`, `prev_cont`, `block_idx`, `block_start`, `block_len`, `valid_mask`, `is_last_block`, `lead_mask`, `last_byte_mask`, `eof_mask`
- `BlockOut`: `starts`, `prev_block_patch`
- Lengths & indices: `text_len`, `num_blocks`, `block_idx`, `block_len`, `byte_pos`, `bit_idx`, `written`
- Cross-block seeds & carries: `prev_tag`, `prev_cjk`, `carry_state`, `initial_carry`, `prev_edge`, `carry`
- Shifted streams: `prev_*` (`shl1`), `next_*` (`shr1`), `next_first_*` (bit 0 of `ctx.next`)

### Decoded Character-Class Bitmasks (`u64`)
- `letter`, `digit`, `uppercase`, `lowercase`, `caseless`, `mark`
- `whitespace`, `space`, `newline`, `apostrophe`, `slash`, `other`
- `letter_or_mark`, `punct_or_sym`, `caseless_or_mark`, `ascii_alpha`, `gap`, `cjk`
- `starts`, `letter_start`, `other_start`, `whitespace_start`, `other_start_smeared`
- State machines: `digit_run` (`DigitRun`), `trailing_nl` (`TrailingNewline`), `case_insensitive` (`contr_len`)

## Codegen Invariants (`// Why:` Rules)

Never "clean up" these patterns without verifying `--emit=llvm-ir` and `--emit=asm` on `aarch64`, `x86_64` (SSE2/AVX2/AVX-512), `wasm32+simd128`, and `riscv64+v`:

1. **`#[inline(never)]` on 64B bit-packers (`simd.rs`)**: Prevents LLVM SROA from scalarizing stack `[u8; 64]` loads into byte-by-byte scalar extract chains (4×–5.4× instruction blowup).
2. **`pack64` chunk shapes**:
   - `wasm32`: four 16-byte `u16` quarters → native `4× i8x16.bitmask` (9×–13× fewer instructions than 32B halves).
   - `x86_64` / `aarch64` / `riscv64`: two 32-byte `u32` halves → native `vpmovmskb`/`kmovd` (x86_64) and NEON `addp.16b` (aarch64).
3. **`aarch64` `planes4_lo` SWAR**: Packs `code_bit0..code_bit3` in GPRs (`0x0102_0408_1020_4080`), avoiding 16 NEON→GPR `umov.h` domain crossings.
4. **Branchless `&` / `|` on `bool`s**: Inside 64-byte SIMD loops (`nl64_arr`, `ascii_gap64_arr`, `classify_ascii_u8`, `any64_arr`, `is_all_ascii`), always use non-short-circuiting `&`/`|` and arithmetic `select_u8` — never `&&`/`||`.
5. **Unconditional ASCII `nl64_arr` / `eq64_arr(b'\'')` / `ascii_gap64_arr`**: Never `if`-gate these on prose; ~43%–78% hit rates trigger 50/50 branch mispredicts (-12% to -38%).
6. **`x86_kernel!` runtime dispatch**: Zero intrinsics. `#![deny(unsafe_code)]` at crate root, with `#[allow(unsafe_code)]` confined solely to the `is_x86_feature_detected!` dispatch calls in `src/simd.rs`.
7. **Verification gates**: Before every commit, pass `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets --all-features -- -D warnings`, `RUSTDOCFLAGS="-D warnings" cargo doc -p bitcannon --no-deps`, and `cargo test -p bitcannon --release`.
