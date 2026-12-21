#!/usr/bin/env bash
# Compiles the generated JNI bridge for Linux or macOS and stages it for Maven.
#
#   build-native-unix.sh <integration> <output-dir> [java-package] [library-name] [features]
#
# Output:
#   <output-dir>/native-classifier.txt  e.g. linux-x86_64
#   <output-dir>/native-file.txt        e.g. libtokenizers_jni.so
#   <output-dir>/<native-file>          final shared library
set -euo pipefail

INTEGRATION="${1:?usage: build-native-unix.sh <integration> <output-dir> [java-package] [library-name] [features]}"
OUT="${2:?usage: build-native-unix.sh <integration> <output-dir> [java-package] [library-name] [features]}"
PACKAGE="${3:-ai.huggingface.tokenizers}"
LIBRARY="${4:-tokenizers_jni}"
FEATURES="${5:-http}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BINDINGS="$ROOT"

RUST_STATIC="${TOKENIZERS_NATIVE_STATIC:-$BINDINGS/rust/shim/target/release/libnb_tokenizers.a}"

OS="$(uname -s)"
ARCH="$(uname -m)"
case "$OS:$ARCH" in
    Linux:x86_64|Linux:amd64)
        CLASSIFIER="linux-x86_64"
        NATIVE_FILE="lib${LIBRARY}.so"
        JNI_OS_DIR="linux"
        SHARED_FLAGS=(-fPIC -shared -Wl,--whole-archive "$RUST_STATIC" -Wl,--no-whole-archive -lpthread -ldl -lm)
        ;;
    Darwin:x86_64)
        CLASSIFIER="macosx-x86_64"
        NATIVE_FILE="lib${LIBRARY}.dylib"
        JNI_OS_DIR="darwin"
        SHARED_FLAGS=(-fPIC -dynamiclib -Wl,-all_load "$RUST_STATIC" -lpthread -ldl -lm)
        ;;
    Darwin:arm64)
        CLASSIFIER="macosx-arm64"
        NATIVE_FILE="lib${LIBRARY}.dylib"
        JNI_OS_DIR="darwin"
        SHARED_FLAGS=(-fPIC -dynamiclib -Wl,-all_load "$RUST_STATIC" -lpthread -ldl -lm)
        ;;
    *)
        echo "Unsupported Unix platform: $OS/$ARCH" >&2
        exit 1
        ;;
esac

# Resolve JAVA_HOME without relying on GNU-only readlink -f.
JAVAC_PATH="$(command -v javac || true)"
if [[ -z "$JAVAC_PATH" ]]; then
    echo "javac not found; set JAVA_HOME and add javac to PATH." >&2
    exit 1
fi
JAVAC_DIR="$(cd "$(dirname "$JAVAC_PATH")" && pwd -P)"
JAVA_HOME_DIR="${JAVA_HOME:-$(cd "$JAVAC_DIR/.." && pwd -P)}"
if [[ ! -d "$JAVA_HOME_DIR/include" ]]; then
    echo "Invalid JAVA_HOME: $JAVA_HOME_DIR" >&2
    exit 1
fi

CXX="${CXX:-$(command -v clang++ || command -v g++ || true)}"
if [[ -z "$CXX" ]]; then
    echo "clang++ or g++ is required." >&2
    exit 1
fi

if [[ ! -f "$RUST_STATIC" ]]; then
    echo "Missing $RUST_STATIC; run cargo build --release in rust/shim first." >&2
    exit 1
fi

JNI_SOURCE="$OUT/gen/cpp/${LIBRARY}.cpp"
if [[ ! -f "$JNI_SOURCE" ]]; then
    echo "Missing $JNI_SOURCE; run the generator first." >&2
    exit 1
fi

mkdir -p "$OUT/native/$CLASSIFIER"
echo "==> build $NATIVE_FILE for $CLASSIFIER using $CXX"
"$CXX" -std=c++17 -O2 -fPIC -shared \
  -I"$JAVA_HOME_DIR/include" -I"$JAVA_HOME_DIR/include/$JNI_OS_DIR" -I"$OUT/include" \
  "$JNI_SOURCE" \
  "${SHARED_FLAGS[@]}" \
  -o "$OUT/native/$CLASSIFIER/$NATIVE_FILE"

cp "$OUT/native/$CLASSIFIER/$NATIVE_FILE" "$OUT/$NATIVE_FILE"
printf '%s' "$CLASSIFIER" > "$OUT/native-classifier.txt"
printf '%s' "$NATIVE_FILE" > "$OUT/native-file.txt"

echo "==> staged $OUT/native/$CLASSIFIER/$NATIVE_FILE"
echo "==> classifier=$CLASSIFIER"
