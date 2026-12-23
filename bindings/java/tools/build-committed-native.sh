#!/usr/bin/env bash
# Compiles the committed JNI source for the current Unix host and stages it for Maven.
#
#   build-committed-native.sh <output-dir> [library-name]
#
# Output:
#   <output-dir>/native-classifier.txt  e.g. linux-x86_64
#   <output-dir>/native-file.txt        e.g. libtokenizers_jni.so
#   <output-dir>/<native-file>          final shared library
set -euo pipefail

OUT="${1:?usage: build-committed-native.sh <output-dir> [library-name]}"
LIBRARY="${2:-tokenizers_jni}"
BINDINGS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

OS="$(uname -s)"
ARCH="$(uname -m)"
case "$OS:$ARCH" in
    Linux:x86_64|Linux:amd64)
        CLASSIFIER="linux-x86_64"
        NATIVE_FILE="lib${LIBRARY}.so"
        JNI_OS_DIR="linux"
        SHARED_FLAGS=(-fPIC -shared -lpthread -ldl -lm)
        ;;
    Darwin:x86_64)
        CLASSIFIER="macosx-x86_64"
        NATIVE_FILE="lib${LIBRARY}.dylib"
        JNI_OS_DIR="darwin"
        SHARED_FLAGS=(-fPIC -dynamiclib -lpthread -ldl -lm)
        ;;
    Darwin:arm64)
        CLASSIFIER="macosx-arm64"
        NATIVE_FILE="lib${LIBRARY}.dylib"
        JNI_OS_DIR="darwin"
        SHARED_FLAGS=(-fPIC -dynamiclib -lpthread -ldl -lm)
        ;;
    *)
        echo "Unsupported Unix platform: $OS/$ARCH" >&2
        exit 1
        ;;
esac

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

JNI_SOURCE="$BINDINGS/native/gen/cpp/${LIBRARY}.cpp"
HEADER_SOURCE="$BINDINGS/native/include/tokenizers.h"
HEADER="$BINDINGS/native/include/${LIBRARY}.h"
if [[ ! -f "$HEADER" ]]; then cp "$HEADER_SOURCE" "$HEADER"; fi
if [[ ! -f "$JNI_SOURCE" || ! -f "$HEADER" ]]; then
    echo "Missing committed JNI source or header under $BINDINGS/native" >&2
    exit 1
fi

mkdir -p "$OUT/native/$CLASSIFIER"
echo "==> build $NATIVE_FILE for $CLASSIFIER using $CXX"
"$CXX" -std=c++17 -O2 \
  -I"$JAVA_HOME_DIR/include" -I"$JAVA_HOME_DIR/include/$JNI_OS_DIR" \
  -I"$(dirname "$HEADER")" \
  "$JNI_SOURCE" "${TOKENIZERS_NATIVE_STATIC:-$(dirname "$HEADER")/../lib/${LIBRARY}.a}" "${SHARED_FLAGS[@]}" \
  -o "$OUT/native/$CLASSIFIER/$NATIVE_FILE"

cp "$OUT/native/$CLASSIFIER/$NATIVE_FILE" "$OUT/$NATIVE_FILE"
printf '%s' "$CLASSIFIER" > "$OUT/native-classifier.txt"
printf '%s' "$NATIVE_FILE" > "$OUT/native-file.txt"

echo "==> staged $OUT/native/$CLASSIFIER/$NATIVE_FILE"
echo "==> classifier=$CLASSIFIER"
