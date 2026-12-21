#!/usr/bin/env bash
# End-to-end stress test: build the bridge, fetch real tokenizers, run inference.
#
#   run-bench.sh [output-dir] [hf-cache] [production-root] [corpus] [multi-root]
#
# Everything is generated; nothing under the output directory is hand written.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH="$HERE"
BINDINGS="$(cd "$HERE/.." && pwd)"
ROOT="$(cd "$BINDINGS/../.." && pwd)"
OUT="${1:-/tmp/nb-tok}"
CACHE="${2:-/tmp/hf-tokenizers}"
PACKAGE="ai.huggingface.tokenizers"
LIBRARY="tokenizers_jni"

echo "==> build bridge"
"$BINDINGS/tools/bridge-build.sh" tokenizers "$OUT" "$PACKAGE" "$LIBRARY"

echo
echo "==> fetch real tokenizers from Hugging Face"
HF_CACHE="$CACHE" "$HERE/fetch-models.sh"

echo
echo "==> compile + run the stress test"
BENCH_CLASSES="$OUT/bench-classes"
mkdir -p "$BENCH_CLASSES"
javac -cp "$OUT/classes" -d "$BENCH_CLASSES" "$HERE/TokenizerBench.java"
java -cp "$OUT/classes:$BENCH_CLASSES" \
  -Dhuggingface.tokenizers.library.path="$OUT/lib$LIBRARY.so" \
  TokenizerBench "$CACHE" "$CACHE/corpus.txt"

# Six-family from-scratch training and serialization stress test.
javac -cp "$OUT/classes" -d "$BENCH_CLASSES" "$BENCH/MultiFamilyTrainStress.java" && java -Djava.library.path="$OUT" -cp "$OUT/classes:$BENCH_CLASSES" MultiFamilyTrainStress "$CACHE/corpus.txt" "${4:-/tmp/multi-family-tokenizers}"


# Commercial pre-training / LoRA / post-training lifecycle stress suite.
javac -cp "$OUT/classes" -d "$BENCH_CLASSES" "$BENCH/ProductionLifecycleStress.java"
java -Djava.library.path="$OUT" -cp "$OUT/classes:$BENCH_CLASSES" ProductionLifecycleStress "${3:-/tmp/production-tokenizer-stress}"

# Same-input Rust parity benchmark (release profile, 5 rounds, best result).
export PATH="$HOME/.cargo/bin:$PATH"
cargo build --release --manifest-path "$ROOT/tokenizers/Cargo.toml" \
  --example production_parity_bench --features http
for model in glm kimi claude gpt grok llama; do
  printf '%-6s ' "$model"
  "$ROOT/tokenizers/target/release/examples/production_parity_bench" \
    "${3:-/tmp/production-tokenizer-stress}/pretrain/$model/pretrain-tokenizer.json"
done

# Enterprise Claude from-scratch training + Qwen5 large-corpus training.
GSON="$(find "$HOME/.m2/repository/com/google/code/gson/gson" -name 'gson-*.jar' | head -1)"
javac -cp "$OUT/classes:$GSON" -d "$BENCH_CLASSES" "$BENCH/ClaudeEnterpriseTrainStress.java" \
  && java -Djava.library.path="$OUT" -cp "$OUT/classes:$BENCH_CLASSES:$GSON" \
     ClaudeEnterpriseTrainStress "${4:-/tmp/claude-enterprise-tokenizer}"
javac -cp "$OUT/classes" -d "$BENCH_CLASSES" "$BENCH/Qwen5TrainStress.java" \
  && java -Djava.library.path="$OUT" -cp "$OUT/classes:$BENCH_CLASSES" \
     Qwen5TrainStress "$CACHE/corpus.txt" "${5:-/tmp/qwen5-tokenizer}"

# Single-call Java/Rust parity on the same trained models and inputs.
javac -cp "$OUT/classes" -d "$BENCH_CLASSES" "$BENCH/JavaParityBench.java"
for model in glm kimi claude gpt grok llama; do
  printf 'java %-6s ' "$model"
  java -Djava.library.path="$OUT" -cp "$OUT/classes:$BENCH_CLASSES" \
    JavaParityBench "${3:-/tmp/production-tokenizer-stress}/pretrain/$model/pretrain-tokenizer.json" native
done
