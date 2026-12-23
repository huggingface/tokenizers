# Hugging Face Tokenizers Java Bindings

This directory contains a generated Java binding for the Rust `tokenizers` crate. It is laid out as a self-contained binding under `bindings/java`, alongside the existing Python, Node, and WASM bindings.

## Layout

- `src/main/java/ai/huggingface/tokenizers`: generated Java API (120 classes).
- `native/`: generated C ABI header, JNI glue, and ABI metadata.
- `rust/shim/`: generated Rust FFI shim source that links against the repository's `tokenizers` crate.
- `tools/rust-api-scanner/`: Rust API scanner that emits the C ABI and shim from the crate source.
- `tools/generator/`: Java generator that emits the Java API and JNI glue from the ABI JSON.
- `tools/bridge-build.sh`: end-to-end build driver: Rust scanner -> C ABI -> JNI -> Java.
- `tools/build-committed-native.sh`: Linux/macOS compiler for the committed JNI source; verifies the checked-in binding surface.
- `tools/build-committed-native.ps1`: Windows x86_64 compiler for the committed JNI source.
- `tools/build-native-unix.sh`: Linux/macOS full generator-driven bridge build for regenerating the committed sources.
- `tools/build-native-windows.ps1`: Windows x86_64 full generator-driven bridge build.
- `examples/`: stress, training, serialization, and parity examples written against the generated Java API.
- `pom.xml`, `java/pom.xml`: Maven build for the Java glue artifact `ai.huggingface:tokenizers`.

The generated Java package is `ai.huggingface.tokenizers`. The generated native library is `tokenizers_jni`.

## Maven coordinates and platform classifiers

The Maven artifact is `ai.huggingface:tokenizers:0.22.1`. The main JAR contains only Java classes; each platform-native library is attached to the same coordinates with a classifier:

| Platform | Classifier | Native file |
|---|---|---|
| Linux x86_64 | `linux-x86_64` | `libtokenizers_jni.so` |
| macOS x86_64 | `macosx-x86_64` | `libtokenizers_jni.dylib` |
| macOS arm64 | `macosx-arm64` | `libtokenizers_jni.dylib` |
| Windows x86_64 | `windows-x86_64` | `tokenizers_jni.dll` |

For example, the Linux native artifact is `ai.huggingface:tokenizers:0.22.1:linux-x86_64`. The loader extracts `native/<classifier>/<native-file>` from the matching classifier JAR automatically. `java.library.path` and `-Dhuggingface.tokenizers.library.path=...` can still be used for an unpackaged native library.

## Build

Prerequisites: JDK 22+, Maven, Rust/Cargo, a C++17 compiler, and Gson on the local Maven repository. On macOS install Xcode Command Line Tools; on Windows install Visual Studio Build Tools with the C++ workload.

Build and package the Java binding plus the native library for the current host:

```bash
# Linux and macOS: compile the committed JNI source for this host
bindings/java/tools/build-committed-native.sh /tmp/hf-tokenizers-java-bridge
```

```powershell
# Windows x86_64: compile the committed JNI source
bindings/java/tools/build-committed-native.ps1 -OutputDir C:\hf-tokenizers-java-bridge
```

To regenerate every binding source from the Rust crate (development only):

```bash
bindings/java/tools/bridge-build.sh tokenizers /tmp/hf-tokenizers-java-bridge
```

```powershell
bindings/java/tools/build-native-windows.ps1 -Integration tokenizers -OutputDir C:\hf-tokenizers-java-bridge
```

To build only the Java glue JAR with an already staged native library:

```bash
mvn -f bindings/java/pom.xml package \
  -Dtokenizers.native.classifier=macosx-arm64 \
  -Dtokenizers.native.file=libtokenizers_jni.dylib \
  -Dtokenizers.stage.dir=/tmp/hf-tokenizers-java-bridge
```

`java/pom.xml` also auto-selects the classifier from `os.name` / `os.arch`. Build scripts write the detected classifier and filename into `<output-dir>/native-classifier.txt` and `<output-dir>/native-file.txt`, then install both JARs into the local Maven repository.

## Examples

The example suite exercises real Hugging Face downloads, from-scratch BPE training, serialization round trips, six model families, Qwen/Claude training, and Java-versus-Rust encode throughput:

```bash
bindings/java/examples/run-bench.sh /tmp/hf-tokenizers-java-bridge
```

See `examples/` for individual Java programs.
