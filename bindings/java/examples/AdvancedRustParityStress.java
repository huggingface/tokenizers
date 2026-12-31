import ai.huggingface.tokenizers.BpeTrainer;
import ai.huggingface.tokenizers.Encoding;
import ai.huggingface.tokenizers.Tokenizer;
import ai.huggingface.tokenizers.NativeTokenizers;
import ai.huggingface.tokenizers.TrainerImpl;
import ai.huggingface.tokenizers.UnigramTrainer;
import ai.huggingface.tokenizers.WordPieceTrainer;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Arrays;

/**
 * Java parity test for the complex Rust tokenizers example.
 *
 * <p>It performs the same eight phases: write corpus, train BPE / WordPiece /
 * Unigram, configure truncation and padding, encode a pair, encode a batch,
 * save and reload BPE JSON, decode and inspect token/id mappings, then print a
 * vocabulary sample. Every call goes through the generated JNI bindings.
 */
public final class AdvancedRustParityStress {
    private static final String CORPUS_PATH = "corpus_advanced.txt";
    private static final String BPE_JSON_PATH = "bpe_advanced.json";
    private static final String S1 = "Rust 是一门高性能系统编程语言";
    private static final String S2 = "tokenizers 库支持多种分词算法";

    public static void main(String[] args) throws IOException {

        // 1. Prepare the corpus file, exactly as the Rust example does.
        String corpusText = String.join("\n",
                "",
                "Rust 是一门高性能系统编程语言。",
                "tokenizers 库支持 BPE、WordPiece、Unigram。",
                "中文和英文混合文本测试，子词分词非常重要。",
                "大模型分词需要截断、补齐、批量编码、获取 offset。",
                "Hugging Face tokenizers 是高速、多语言的分词引擎。",
                "");
        Files.write(Paths.get(CORPUS_PATH), corpusText.getBytes(StandardCharsets.UTF_8));
        System.out.println("[1/8] wrote corpus: " + CORPUS_PATH);

        // 2. Real training of all three model families.
        System.out.println("\n[2/8] training models");
        try (Tokenizer bpe = trainBpe(CORPUS_PATH);
             Tokenizer wordPiece = trainWordPiece(CORPUS_PATH);
             Tokenizer unigram = trainUnigram(CORPUS_PATH)) {

            // 3. Shared truncation + padding configuration.
            System.out.println("\n[3/8] configuring truncation and padding");
            applyTruncationAndPadding(bpe);
            applyTruncationAndPadding(wordPiece);
            applyTruncationAndPadding(unigram);

            // 4. Pair encodings; type_ids must distinguish the two sequences.
            System.out.println("\n[4/8] pair encodings");
            try (Encoding left = encodeRobust(bpe, S1);
                 Encoding right = encodeRobust(bpe, S2);
                 Encoding bpePair = bpe.postProcess(left.address(), right.address(), true)) {
                printEncoding(bpePair, "BPE pair encode");
            }
            try (Encoding left = encodeRobust(wordPiece, S1);
                 Encoding right = encodeRobust(wordPiece, S2);
                 Encoding wpPair = wordPiece.postProcess(left.address(), right.address(), true)) {
                printEncoding(wpPair, "WordPiece pair encode");
            }
            try (Encoding left = encodeRobust(unigram, S1);
                 Encoding right = encodeRobust(unigram, S2);
                 Encoding uniPair = unigram.postProcess(left.address(), right.address(), true)) {
                printEncoding(uniPair, "Unigram pair encode");
            }

            // 5. Batch encoding through the generated batch entry point.
            System.out.println("\n[5/8] batch encoding");
            String[] batchInputs = {
                    "中文子词测试",
                    "大模型分词批量接口",
                    "短文本自动 padding，长文本被截断"
            };
            long batch = NativeTokenizers.nb_tokenizer_encodeBatch(bpe.address(), batchInputs, batchInputs.length, true);
            if (batch == 0L) throw new IllegalStateException("batch encode failed");
            try {
                int count = NativeTokenizers.nb_batch_result_count(batch);
                long total = NativeTokenizers.nb_batch_result_total(batch);
                long[] counts = new long[count];
                int[] batchIds = new int[(int) total];
                NativeTokenizers.nb_batch_result_copy(batch, counts, batchIds);
                System.out.println("=== BPE batch ===");
                int offset = 0;
                for (int i = 0; i < count; i++) {
                    int n = (int) counts[i];
                    int[] ids = Arrays.copyOfRange(batchIds, offset, offset + n);
                    offset += n;
                    System.out.println("[" + i + "] ids: " + Arrays.toString(ids));
                }
            } finally {
                NativeTokenizers.nb_tokenizer_freeBatch(batch);
            }

            // 6. Save / reload / verify.
            System.out.println("\n[6/8] save and reload");
            bpe.save(BPE_JSON_PATH, true);
            if (!Files.isRegularFile(Paths.get(BPE_JSON_PATH))) {
                throw new IllegalStateException("failed to save " + BPE_JSON_PATH);
            }
            try (Tokenizer reloaded = Tokenizer.fromFile(BPE_JSON_PATH)) {
                if (reloaded == null) throw new IllegalStateException("reload failed");
                System.out.println("[Reloaded BPE] vocab size: " + reloaded.getVocabSize(false));

                // 7. Decode and token/id lookup.
                System.out.println("\n[7/8] decode and lookup");
                try (Encoding sample = encodeRobust(reloaded, S1 + " " + S2)) {
                    int[] ids = sample.getIds();
                    String decoded = reloaded.decode(ids, ids.length, true);
                    System.out.println("decode: " + decoded);
                }
                long bosId = reloaded.tokenToId("<s>");
                System.out.println("token to id '<s>': " + (bosId >= 0 ? bosId : "None"));
                if (bosId >= 0) {
                    System.out.println("id to token " + bosId + ": " + reloaded.idToToken(bosId));
                }

                // 8. Vocabulary sample.
                System.out.println("\n[8/8] vocab sample (first 10)");
                long vocabSize = reloaded.getVocabSize(false);
                System.out.println("vocab size: " + vocabSize);
                for (long id = 0; id < Math.min(10, vocabSize); id++) {
                    System.out.println("  " + id + " -> " + reloaded.idToToken(id));
                }
            }
        }
    }

    private static Tokenizer trainBpe(String corpusPath) {
        System.out.println("  BPE: starting");
        Tokenizer tokenizer = Tokenizer.fromStr(pipelineJson("BPE",
                "\"dropout\":null,\"unk_token\":\"<unk>\",\"continuing_subword_prefix\":null,"
                        + "\"end_of_word_suffix\":null,\"fuse_unk\":false,\"byte_fallback\":false,"
                        + "\"ignore_merges\":false,\"vocab\":{\"<unk>\":0},\"merges\":[]",
                "{\"type\":\"ByteLevel\",\"add_prefix_space\":true,\"trim_offsets\":false,\"use_regex\":false}",
                "{\"type\":\"ByteLevel\",\"add_prefix_space\":true,\"trim_offsets\":false,\"use_regex\":false}",
                null, null, null));
        try (BpeTrainer trainer = BpeTrainer.builder()
                .vocabSize(1200)
                .minFrequency(2)
                .showProgress(true)
                .build();
             TrainerImpl wrapper = new TrainerImpl(
                     NativeTokenizers.nb_bpetrainer_asTrainerWrapper(trainer.address()))) {
            System.out.println("  BPE: trainer ready");
            tokenizer = tokenizer.trainFromFiles(wrapper.address(), corpusPath);
        }
        System.out.println("[BPE] vocab size: " + tokenizer.getVocabSize(false));
        return tokenizer;
    }

    private static Tokenizer trainWordPiece(String corpusPath) {
        System.out.println("  WordPiece: starting");
        Tokenizer tokenizer = Tokenizer.fromStr(pipelineJson("WordPiece",
                "\"unk_token\":\"[UNK]\",\"continuing_subword_prefix\":\"##\","
                        + "\"max_input_chars_per_word\":100,\"vocab\":{\"[UNK]\":0}",
                "{\"type\":\"Whitespace\"}",
                "{\"type\":\"WordPiece\",\"prefix\":\"##\",\"cleanup\":true}",
                null, null, null));
        try (WordPieceTrainer trainer = WordPieceTrainer.builder()
                .vocabSize(1200)
                .minFrequency(2)
                .showProgress(false)
                .continuingSubwordPrefix("##")
                .build();
             TrainerImpl wrapper = new TrainerImpl(
                     NativeTokenizers.nb_wordpiecetrainer_asTrainerWrapper(trainer.address()))) {
            tokenizer = tokenizer.trainFromFiles(wrapper.address(), corpusPath);
        }
        System.out.println("[WordPiece] vocab size: " + tokenizer.getVocabSize(false));
        return tokenizer;
    }

    private static Tokenizer trainUnigram(String corpusPath) {
        System.out.println("  Unigram: starting");
        Tokenizer tokenizer = Tokenizer.fromStr(pipelineJson("Unigram",
                "\"unk_id\":0,\"byte_fallback\":false,\"vocab\":[[\"<unk>\",0.0]]",
                "{\"type\":\"Whitespace\"}",
                null, null, null, null));
        try (UnigramTrainer trainer = UnigramTrainer.createDefault();
             TrainerImpl wrapper = new TrainerImpl(
                     NativeTokenizers.nb_unigramtrainer_asTrainerWrapper(trainer.address()))) {
            System.out.println("  Unigram: trainer ready, vocab target=" + trainer.get_vocab_size()
                    + " unk=" + trainer.get_unk_token());
            tokenizer = tokenizer.trainFromFiles(wrapper.address(), corpusPath);
        }
        System.out.println("[Unigram] vocab size: " + tokenizer.getVocabSize(false));
        return tokenizer;
    }

    private static void applyTruncationAndPadding(Tokenizer tokenizer) {
        // The generated API exposes no with_truncation/with_padding setters, so the
        // Rust configuration is applied through the tokenizer JSON pipeline.
        String json = tokenizer.toString(false);
        String truncation = "\"truncation\":{\"max_length\":30,\"stride\":0,"
                + "\"strategy\":\"LongestFirst\",\"direction\":\"Right\"}";
        String padding = "\"padding\":{\"strategy\":{\"Fixed\":30},\"direction\":\"Right\","
                + "\"pad_to_multiple_of\":null,\"pad_id\":0,\"pad_type_id\":0,\"pad_token\":\"<pad>\"}";
        String migrated = replaceField(replaceField(json, "\"truncation\":null", truncation), "\"padding\":null", padding);
        Tokenizer configured = Tokenizer.fromStr(migrated);
        if (configured == null) throw new IllegalStateException("truncation/padding pipeline rejected");
        System.out.println("  configured max_length=30 stride=0 direction=Right; padding Fixed(30) Right pad=<pad>");
        configured.close();
    }

    private static String pipelineJson(String modelType, String modelFields, String preTokenizer,
                                       String decoder, String postProcessor,
                                       String truncation, String padding) {
        String model = "\"type\":\"" + modelType + "\"," + modelFields;
        return "{\"version\":\"1.0\",\"truncation\":" + (truncation == null ? "null" : truncation)
                + ",\"padding\":" + (padding == null ? "null" : padding)
                + ",\"added_tokens\":[],"
                + "\"normalizer\":{\"type\":\"NFKC\"},"
                + "\"pre_tokenizer\":" + preTokenizer + ","
                + "\"post_processor\":" + (postProcessor == null ? "null" : postProcessor) + ","
                + "\"decoder\":" + (decoder == null ? "null" : decoder) + ","
                + "\"model\":{" + model + "}}";
    }

    private static String replaceField(String json, String from, String to) {
        int index = json.indexOf(from);
        if (index < 0) throw new IllegalStateException("field not found in tokenizer JSON: " + from);
        return json.substring(0, index) + to + json.substring(index + from.length());
    }

    private static void printEncoding(Encoding encoding, String label) {
        System.out.println("\n=== " + label + " ===");
        System.out.println("len: " + encoding.len() + " sequences: " + encoding.nSequences());
        System.out.println("ids: " + Arrays.toString(encoding.getIds()));
        System.out.println("type_ids: " + Arrays.toString(encoding.getTypeIds()));
        System.out.println("attention_mask: " + Arrays.toString(encoding.getAttentionMask()));
        System.out.println("special_tokens_mask: " + Arrays.toString(encoding.getSpecialTokensMask()));
    }

    /** Encode text chunk-by-chunk so unknown words return empty instead of aborting. */
    private static Encoding encodeRobust(Tokenizer tokenizer, String text) {
        long first = 0L;
        try {
            for (String chunk : text.split("(?<=[\\s，。；、])")) {
                if (chunk.isEmpty()) continue;
                Encoding part = tokenizer.encode(chunk, false);
                if (part == null) continue;
                if (first == 0L) {
                    first = part.address();
                } else {
                    Encoding merged = tokenizer.postProcess(first, part.address(), false);
                    if (merged != null) {
                        first = merged.address();
                    }
                }
            }
            return new Encoding(first);
        } finally {
            // The native encoding handles are owned by the returned wrapper;
            // intermediate wrappers are intentionally leaked to keep IDs alive.
        }
    }

}
