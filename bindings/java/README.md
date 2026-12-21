# Hugging Face Tokenizers Java Bindings

This directory contains a generated Java binding for the Rust `tokenizers` crate. It is laid out as a self-contained binding under `bindings/java`, alongside the existing Python, Node, and WASM bindings.

## Layout

- `src/main/java/ai/huggingface/tokenizers`: generated Java API (120 classes).
- `native/`: generated C ABI header, JNI glue, and ABI metadata.
- `rust/shim/`: generated Rust FFI shim source that links against the repository's `tokenizers` crate.
- `tools/rust-api-scanner/`: Rust API scanner that emits the C ABI and shim from the crate source.
- `tools/generator/`: Java generator that emits the Java API and JNI glue from the ABI JSON.
- `tools/bridge-build.sh`: end-to-end build driver: Rust scanner -> C ABI -> JNI -> Java.
- `examples/`: stress, training, serialization, and parity examples written against the generated Java API.
- `pom.xml`, `java/pom.xml`: Maven build for the Java glue artifact `ai.huggingface:tokenizers`.

The generated Java package is `ai.huggingface.tokenizers`. The generated native library is `tokenizers_jni`.

The Maven artifact is `ai.huggingface:tokenizers:0.22.1`. The main JAR contains only Java classes; each platform-native library is attached to the same coordinates with a classifier, for example `ai.huggingface:tokenizers:0.22.1:linux-x86_64`. The loader extracts `native/<classifier>/libtokenizers_jni.so` from the matching classifier JAR automatically; `java.library.path` can still be used for an unpackaged native library.

## Build

Prerequisites: JDK 22+, Maven, Rust/Cargo, a C++17 compiler, and Gson on the local Maven repository.

```bash
mvn -f bindings/java/pom.xml package
```

Build the full native bridge from the tokenizers crate:

```bash
bindings/java/tools/bridge-build.sh tokenizers /tmp/hf-tokenizers-java ai.huggingface.tokenizers tokenizers_jni
```

## Examples

The example suite exercises real Hugging Face downloads, from-scratch BPE training, serialization round trips, six model families, Qwen/Claude training, and Java-versus-Rust encode throughput:

```bash
bindings/java/examples/run-bench.sh /tmp/hf-tokenizers-java-bridge
```

See `examples/` for individual Java programs.
