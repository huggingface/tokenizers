#!/usr/bin/env bash
# Downloads real tokenizers from the Hugging Face Hub for the stress test.
#
# Each model contributes its `tokenizer.json` (the single file the Rust
# `tokenizers` crate loads) plus a text corpus. Files are cached under
# $HF_CACHE so reruns are offline.
set -euo pipefail

CACHE="${HF_CACHE:-/tmp/hf-tokenizers}"
PROXY="${HF_PROXY:-http://127.0.0.1:7890}"
mkdir -p "$CACHE"

# Real tokenizers covering the main model families the Rust crate implements:
# BPE, WordPiece, Unigram and WordLevel, with different normalizers,
# pre-tokenizers and post-processors.
MODELS=(
  "bert-base-uncased"       # WordPiece + BertNormalizer
  "gpt2"                   # BPE + ByteLevel
  "roberta-base"           # BPE + ByteLevel, RobertaProcessing
  "distilbert-base-uncased" # WordPiece
  "albert-base-v2"         # Unigram/SentencePiece style
  "t5-small"               # Unigram + SentencePiece metaspace
  "facebook/bart-base"     # BPE + RobertaProcessing
  "microsoft/deberta-v3-small" # Unigram
  "xlnet-base-cased"       # Unigram
  "google/electra-small-discriminator" # WordPiece
  "openai-community/gpt2-medium" # BPE
  "microsoft/CodeGPT-small-java" # BPE, code vocabulary
)

# A small multilingual corpus exercises every code path: ASCII, accents,
# CJK, emoji, combining marks, whitespace runs and byte-fallback.
TEXTS_FILE="$CACHE/corpus.txt"
if [ ! -s "$TEXTS_FILE" ]; then
  cat > "$TEXTS_FILE" <<'CORPUS'
Hello, world!
The quick brown fox jumps over the lazy dog.
Héllo wörld — naïve café, déjà vu.
中文分词器测试：你好，世界！
日本語のトークナイザーのテストです。
한국어 토크나이저 테스트입니다.
Emoji test 🎉🚀👩‍💻 and flags 🇨🇳🇺🇸.
Combining marks: e\u0301 a\u0300 o\u0308.
Whitespace     runs\tand\ttabs\nand newlines.
Numbers 1234567890 and code: fn main() { println!("hi"); }
CORPUS
fi

fetch() {
  local url="$1" out="$2"
  if [ -s "$out" ]; then return 0; fi
  for attempt in 1 2 3; do
    if curl -fsSL --proxy "$PROXY" --max-time 60 "$url" -o "$out.tmp"; then
      mv "$out.tmp" "$out"; return 0
    fi
    sleep 2
  done
  rm -f "$out.tmp"
  return 1
}

ok=0
for model in "${MODELS[@]}"; do
  dir="$CACHE/$model"
  mkdir -p "$dir"
  if fetch "https://huggingface.co/$model/resolve/main/tokenizer.json" "$dir/tokenizer.json"; then
    size=$(stat -c%s "$dir/tokenizer.json")
    echo "  ok   $model (${size} bytes)"
    ok=$((ok + 1))
  else
    echo "  skip $model (download failed)"
  fi
done

echo "downloaded $ok/${#MODELS[@]} tokenizers into $CACHE"
[ "$ok" -gt 0 ]
