# Tokenizers C Bindings Examples

Self-contained examples demonstrating `libtokenizers` (`include/tokenizers.h`) across C99, C++17, Zig, Swift, and CMake.

Build the library first from `bindings/c/`:

```bash
cargo build --release
```

Or run every available example automatically against the test fixtures:

```bash
make examples
```

## Overview

| Example | Language / Tool | Demonstrates |
| --- | --- | --- |
| `c/basic.c` | C99 | Load from file or `--pretrained <repo_id>`, encode/decode, vocab lookup, `goto cleanup` error handling |
| `c/batch_and_options.c` | C99 | Reusable `hftok_encode_options_t`, mixed single + pair batching, padding, truncation, `type_ids` & `attention_mask` |
| `c/streaming_decode.c` | C99 | Token-by-token LLM streaming detokenization (`hftok_decode_stream_t`) with multi-byte UTF-8 / emoji buffering |
| `c/multithreaded.c` | C99 (`pthreads`) | Lock-free concurrent encoding across threads with `hftok_tokenizer_clone` and shared `const hftok_encode_options_t*` |
| `cpp/raii.cpp` | C++17 | Zero-overhead `std::unique_ptr` RAII deleters, `std::string_view` slices, batching, and streaming decode |
| `zig/main.zig` + `zig/build.zig` | Zig (`@cImport`) | ZML-style C import, `defer`/`errdefer`, zero-copy slices, status-to-error mapping, streaming decode |
| `swift/main.swift` | Swift | Direct C header import (`-import-objc-header include/tokenizers.h`), encode, streaming decode |
| `cmake/CMakeLists.txt` + `cmake/main.c` | CMake + C99 | Minimal CMake integration finding and linking `libtokenizers` |

## Quick Commands (run from `bindings/c/`)

### C99
```bash
cc -std=c99 -Wall -Wextra -Iinclude examples/c/basic.c \
  -Ltarget/release -Wl,-rpath,"$(pwd)/target/release" -ltokenizers -o basic
./basic data/gpt2.json
# or from the Hugging Face Hub (requires default `http` feature):
./basic --pretrained openai-community/gpt2
```

### C++17
```bash
c++ -std=c++17 -Wall -Wextra -Iinclude examples/cpp/raii.cpp \
  -Ltarget/release -Wl,-rpath,"$(pwd)/target/release" -ltokenizers -o raii
./raii data/gpt2.json
```

### Zig
```bash
cd examples/zig
zig build run -- ../../data/gpt2.json
# Or with a debug build:
zig build run -Dlib_dir=../../target/debug -- ../../data/gpt2.json
```

### Swift (macOS / Linux)
```bash
swiftc -import-objc-header include/tokenizers.h examples/swift/main.swift \
  -Ltarget/release -Xlinker -rpath -Xlinker "$(pwd)/target/release" -ltokenizers -o swift_example
./swift_example data/gpt2.json
```

### CMake
```bash
cmake -S examples/cmake -B examples/cmake/build -DTOKENIZERS_LIB_DIR="$(pwd)/target/release"
cmake --build examples/cmake/build
./examples/cmake/build/tokenizers_cmake_example data/gpt2.json
```
