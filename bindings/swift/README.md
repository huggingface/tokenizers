# Swift bindings for Tokenizers

The `Tokenizers` Swift package wraps the [Tokenizers C API](../c/include/tokenizers.h).
It targets macOS 14, iOS 17, Mac Catalyst 17, tvOS 17, watchOS 10, and visionOS 1
or later.

## Usage

```swift
import Foundation
import Tokenizers

let url = URL(fileURLWithPath: "tokenizer.json")
let tokenizer = try Tokenizer(data: Data(contentsOf: url))

let ids = try tokenizer.encode("hello world")
print(ids)
print(try tokenizer.decode(ids))
```

## Build and test

Use Swift 6 and stable Rust with Cargo on macOS 14 or later. The
[package manifest](../../Package.swift) lives at the repository root.
SwiftPM imports the header from `bindings/c/include` through the
[module map](Sources/CTokenizers/module.modulemap). Cargo builds the
[C library](../c) separately. Run both commands from the repository root.

```sh
cargo build --manifest-path bindings/c/Cargo.toml --release --locked \
    --no-default-features \
    --features bpe,unigram,wordpiece,wordlevel,normalizers,unicode-scripts,regex,convert
swift test -Xlinker "$PWD/bindings/c/target/release/libtokenizers.a"
```

For other Apple platforms, link a `libtokenizers.a` built for the matching
device or simulator and architecture. For watchOS 10 devices, build the
`arm64_32-apple-watchos` target with nightly Rust and `-Z build-std`.
The `aarch64-apple-watchos` device target requires watchOS 26 or later.
