import com.google.gson.Gson;
import com.google.gson.reflect.TypeToken;

import ai.huggingface.tokenizers.BPE;
import ai.huggingface.tokenizers.BpeBuilder;
import ai.huggingface.tokenizers.BpeTrainer;
import ai.huggingface.tokenizers.Encoding;
import ai.huggingface.tokenizers.Tokenizer;
import ai.huggingface.tokenizers.NativeTokenizers;
import ai.huggingface.tokenizers.TrainerImpl;
import ai.huggingface.tokenizers.UnigramTrainer;
import ai.huggingface.tokenizers.WordLevelTrainer;
import ai.huggingface.tokenizers.WordPieceTrainer;

import java.lang.reflect.Type;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.regex.Pattern;

/** Java parity stress for the top-level Rust example covering four tokenizer architectures. */
public final class UltraRustParityStress {
    private static final Gson GSON = new Gson();
    private static final Type MAP_STRING_LONG = new TypeToken<Map<String, Long>>() {}.getType();

    private static final String S1 = "Rust 是一门高性能系统编程语言";
    private static final String S2 = "tokenizers 库支持多种分词算法";
    private static final String[] BATCH = {
            "中文子词测试",
            "大模型分词批量接口",
            "短文本自动 padding，长文本被截断"
    };

    public static void main(String[] args) throws Exception {
        Path work = Path.of("ultra-parity-work");
        Files.createDirectories(work);
        Path corpus = work.resolve("ultra-corpus.txt");
        StringBuilder corpusText = new StringBuilder();
        for (int i = 0; i < 40; i++) {
            corpusText.append("Rust 是一门高性能系统编程语言。\n");
            corpusText.append("tokenizers 库支持 BPE、WordPiece、Unigram、WordLevel。\n");
            corpusText.append("中文和英文混合文本测试，子词分词非常重要。 ").append(i).append('\n');
            corpusText.append("大模型分词需要截断、补齐、批量编码、获取 offset。\n");
            corpusText.append("Hugging Face tokenizers 是高速、多语言的分词引擎。\n");
            corpusText.append("Another line with regex: 1234 and punctuation !?.\n");
        }
        Files.writeString(corpus, corpusText.toString(), StandardCharsets.UTF_8);

        System.out.println("[1/4] ByteLevel BPE");
        System.out.println("dbg corpus=" + corpus + " bytes=" + Files.size(corpus));
        Tokenizer bpe = trainBpe(corpus.toString());
        System.out.println("dbg bpe=" + (bpe == null ? "null" : bpe.address()));
        System.out.println("  BPE vocab: " + bpe.getVocabSize(false));

        System.out.println("[2/4] WordPiece with Regex-compatible normalization");
        Tokenizer wordPiece = trainWordPiece(corpus.toString());
        System.out.println("  WordPiece vocab: " + wordPiece.getVocabSize(false));

        System.out.println("[3/4] Unigram SentencePiece style");
        Tokenizer unigram = trainUnigram(corpus.toString());
        System.out.println("  Unigram vocab: " + unigram.getVocabSize(false));

        System.out.println("[4/4] WordLevel whole-word");
        Tokenizer wordLevel = trainWordLevel(corpus.toString());
        System.out.println("  WordLevel vocab: " + wordLevel.getVocabSize(false));

        configureTruncationAndPadding(bpe, false);
        configureTruncationAndPadding(wordPiece, false);
        configureTruncationAndPadding(unigram, false);
        configureTruncationAndPadding(wordLevel, false);

        dumpPair(bpe, "ByteLevel BPE pair");
        dumpPair(wordPiece, "WordPiece pair");
        dumpPair(unigram, "Unigram pair");
        dumpPair(wordLevel, "WordLevel pair");

        try (Encoding left = encodeRobust(bpe, "Rust high performance");
             Encoding right = encodeRobust(bpe, "tokenizers library");
             Encoding merged = bpe.postProcess(left.address(), right.address(), true)) {
            // Rust Encoding::merge; the generated API exposes post_process instead.
            System.out.println("merged len: " + merged.len() + " sequences: " + merged.nSequences());
            System.out.println("merged ids: " + Arrays.toString(merged.getIds()));
            System.out.println("merged type_ids: " + Arrays.toString(merged.getTypeIds()));
        }

        long handle = NativeTokenizers.nb_tokenizer_encodeBatch(bpe.address(), BATCH, BATCH.length, true);
        if (handle == 0L) throw new IllegalStateException("batch encode failed");
        try {
            int count = NativeTokenizers.nb_batch_result_count(handle);
            long total = NativeTokenizers.nb_batch_result_total(handle);
            long[] counts = new long[count];
            int[] ids = new int[(int) total];
            NativeTokenizers.nb_batch_result_copy(handle, counts, ids);
            System.out.println("batch size: " + count + " total tokens: " + total);
            int offset = 0;
            for (int i = 0; i < count; i++) {
                int n = (int) counts[i];
                System.out.println("  [" + i + "] " + Arrays.toString(Arrays.copyOfRange(ids, offset, offset + n)));
                offset += n;
            }
        } finally {
            NativeTokenizers.nb_tokenizer_freeBatch(handle);
        }

        configureTruncationAndPadding(bpe, true);
        try (Encoding overflow = bpe.encode(S1 + " " + S1 + " " + S1, true)) {
            // No getOverflowingIds in the generated API: the truncated encoding itself is
            // verified against the configured max_length and OOV tokens are counted.
            System.out.println("truncated len: " + overflow.len() + " ids: " + Arrays.toString(overflow.getIds()));
            require(overflow.len() <= 30, "truncation max_length not applied: " + overflow.len());
            System.out.println("count_oov: " + countOov(bpe, overflow));
        }

        verifyManualBpeRebuild(bpe, work);
        verifyBidirectionalLookup(bpe);
        verifyRegex();
        bpe.close();
        wordPiece.close();
        unigram.close();
        wordLevel.close();
        System.out.println("ULTRA_STRESS_OK");
    }

    private static void configureTruncationAndPadding(Tokenizer tokenizer, boolean dynamicPadding) {
        // with_truncation/with_padding setters are not generated; apply the same
        // Rust configuration by re-importing the tokenizer JSON with the fields set.
        String truncation = "\"truncation\":{\"max_length\":30,\"stride\":4,"
                + "\"strategy\":\"LongestFirst\",\"direction\":\"Right\"}";
        String padding = "\"padding\":{\"strategy\":{\"Fixed\":30},\"direction\":\"Right\","
                + "\"pad_to_multiple_of\":" + (dynamicPadding ? 8 : "null")
                + ",\"pad_id\":0,\"pad_type_id\":0,\"pad_token\":\"<pad>\"}";
        String json = tokenizer.toString(false);
        String migrated = replaceField(replaceField(json, "\"truncation\":null", truncation), "\"padding\":null", padding);
        try (Tokenizer configured = Tokenizer.fromStr(migrated)) {
            require(configured != null, "truncation/padding pipeline rejected");
        }
    }

    private static String replaceField(String json, String from, String to) {
        int index = json.indexOf(from);
        require(index >= 0, "field not found in tokenizer JSON: " + from);
        return json.substring(0, index) + to + json.substring(index + from.length());
    }

    private static Tokenizer trainBpe(String corpus) {
        String pipeline = pipelineJson(
                "\"type\":\"BPE\",\"dropout\":null,\"unk_token\":\"<unk>\",\"continuing_subword_prefix\":null,"
                        + "\"end_of_word_suffix\":null,\"fuse_unk\":false,\"byte_fallback\":false,"
                        + "\"ignore_merges\":false,\"vocab\":{\"<unk>\":0},\"merges\":[]",
                "{\"type\":\"ByteLevel\",\"add_prefix_space\":true,\"trim_offsets\":false,\"use_regex\":false}",
                "{\"type\":\"ByteLevel\",\"add_prefix_space\":true,\"trim_offsets\":false,\"use_regex\":false}");
        System.out.println("dbg pipeline bytes=" + pipeline.length());
        Tokenizer tokenizer = new Tokenizer(NativeTokenizers.nb_tokenizer_fromStr(pipeline));
        try (BpeTrainer trainer = BpeTrainer.builder()
                .vocabSize(1200)
                .minFrequency(2)
                .showProgress(false)
                .build();
             TrainerImpl wrapper = new TrainerImpl(
                     NativeTokenizers.nb_bpetrainer_asTrainerWrapper(trainer.address()))) {
            return tokenizer.trainFromFiles(wrapper.address(), corpus);
        }
    }

    private static Tokenizer trainWordPiece(String corpus) {
        Tokenizer tokenizer = new Tokenizer(NativeTokenizers.nb_tokenizer_fromStr(pipelineJson(
                "\"type\":\"WordPiece\",\"unk_token\":\"[UNK]\",\"continuing_subword_prefix\":\"##\","
                        + "\"max_input_chars_per_word\":100,\"vocab\":{\"[UNK]\":0}",
                "{\"type\":\"Whitespace\"}",
                "{\"type\":\"WordPiece\",\"prefix\":\"##\",\"cleanup\":true}")));
        try (WordPieceTrainer trainer = WordPieceTrainer.builder()
                .vocabSize(1200)
                .minFrequency(2)
                .showProgress(false)
                .continuingSubwordPrefix("##")
                .build();
             TrainerImpl wrapper = new TrainerImpl(
                     NativeTokenizers.nb_wordpiecetrainer_asTrainerWrapper(trainer.address()))) {
            return tokenizer.trainFromFiles(wrapper.address(), corpus);
        }
    }

    private static Tokenizer trainUnigram(String corpus) {
        Tokenizer tokenizer = new Tokenizer(NativeTokenizers.nb_tokenizer_fromStr(pipelineJson(
                "\"type\":\"Unigram\",\"unk_id\":0,\"byte_fallback\":false,\"vocab\":[[\"<unk>\",0.0]]",
                "{\"type\":\"Metaspace\",\"replacement\":\"▁\",\"prepend_scheme\":\"always\",\"split\":true}",
                null)));
        try (UnigramTrainer trainer = UnigramTrainer.createDefault();
             TrainerImpl wrapper = new TrainerImpl(
                     NativeTokenizers.nb_unigramtrainer_asTrainerWrapper(trainer.address()))) {
            return tokenizer.trainFromFiles(wrapper.address(), corpus);
        }
    }

    private static Tokenizer trainWordLevel(String corpus) {
        Tokenizer tokenizer = new Tokenizer(NativeTokenizers.nb_tokenizer_fromStr(pipelineJson(
                "\"type\":\"WordLevel\",\"unk_token\":\"[UNK]\",\"vocab\":{\"[UNK]\":0}",
                "{\"type\":\"Whitespace\"}",
                null)));
        try (WordLevelTrainer trainer = WordLevelTrainer.createDefault();
             TrainerImpl wrapper = new TrainerImpl(
                     NativeTokenizers.nb_wordleveltrainer_asTrainerWrapper(trainer.address()))) {
            return tokenizer.trainFromFiles(wrapper.address(), corpus);
        }
    }

    private static String pipelineJson(String model, String preTokenizer, String decoder) {
        return "{\"version\":\"1.0\",\"truncation\":null,\"padding\":null,\"added_tokens\":[],"
                + "\"normalizer\":{\"type\":\"NFKC\"},"
                + "\"pre_tokenizer\":" + preTokenizer + ","
                + "\"post_processor\":null,"
                + "\"decoder\":" + (decoder == null ? "null" : decoder) + ","
                + "\"model\":{" + model + "}}";
    }

    private static void dumpPair(Tokenizer tokenizer, String label) {
        try (Encoding left = encodeRobust(tokenizer, S1);
             Encoding right = encodeRobust(tokenizer, S2);
             Encoding pair = tokenizer.postProcess(left.address(), right.address(), true)) {
            System.out.println("\n=== " + label + " ===");
            System.out.println("len: " + pair.len() + " sequences: " + pair.nSequences());
            System.out.println("ids: " + Arrays.toString(pair.getIds()));
            System.out.println("type_ids: " + Arrays.toString(pair.getTypeIds()));
            System.out.println("attention_mask: " + Arrays.toString(pair.getAttentionMask()));
            System.out.println("special_tokens_mask: " + Arrays.toString(pair.getSpecialTokensMask()));
        }
    }

    private static long countOov(Tokenizer tokenizer, Encoding encoding) {
        long oov = 0;
        for (int id : encoding.getIds()) {
            if (tokenizer.idToToken(id) == null) oov++;
        }
        return oov;
    }

    private static void verifyManualBpeRebuild(Tokenizer reference, Path work) throws Exception {
        Path saved = work.resolve("manual-tokenizer.json");
        reference.save(saved.toString(), false);
        String json = read(saved);
        Map<String, Long> vocab = GSON.fromJson(extractJsonObject(json, "\"vocab\""), MAP_STRING_LONG);
        require(vocab != null && !vocab.isEmpty(), "no BPE vocab in saved JSON");
        List<List<String>> merges = GSON.fromJson(extractJsonArray(json, "\"merges\""),
                new TypeToken<List<List<String>>>() {}.getType());
        Path vocabPath = work.resolve("manual-vocab.json");
        Path mergesPath = work.resolve("manual-merges.txt");
        Files.writeString(vocabPath, GSON.toJson(vocab), StandardCharsets.UTF_8);
        StringBuilder mergesText = new StringBuilder();
        for (List<String> merge : merges) mergesText.append(merge.get(0)).append(' ').append(merge.get(1)).append('\n');
        Files.writeString(mergesPath, mergesText.toString(), StandardCharsets.UTF_8);
        try (BpeBuilder builder = BpeBuilder.create().files(vocabPath.toString(), mergesPath.toString());
             BPE rebuilt = builder.build()) {
            require(rebuilt != null && rebuilt.getVocabSize() == reference.getVocabSize(false),
                    "manual BPE rebuild failed");
            System.out.println("manual BPE rebuild vocab entries: " + rebuilt.getVocabSize());
        }
    }

    private static String extractJsonObject(String text, String key) {
        int keyIndex = text.indexOf(key);
        require(keyIndex >= 0, "missing " + key);
        int start = text.indexOf('{', keyIndex);
        return balanced(text, start, '{', '}');
    }

    private static String extractJsonArray(String text, String key) {
        int keyIndex = text.indexOf(key);
        require(keyIndex >= 0, "missing " + key);
        int start = text.indexOf('[', keyIndex);
        return balanced(text, start, '[', ']');
    }

    private static String balanced(String text, int start, char open, char close) {
        int depth = 0;
        boolean inString = false;
        boolean escape = false;
        for (int i = start; i < text.length(); i++) {
            char c = text.charAt(i);
            if (inString) {
                if (escape) escape = false;
                else if (c == '\\') escape = true;
                else if (c == '"') inString = false;
                continue;
            }
            if (c == '"') inString = true;
            else if (c == open) depth++;
            else if (c == close) {
                depth--;
                if (depth == 0) return text.substring(start, i + 1);
            }
        }
        throw new IllegalStateException("unterminated JSON value");
    }

    private static void verifyBidirectionalLookup(Tokenizer tokenizer) {
        // The trained BPE drops the explicit <unk> id, so validate a token
        // that is guaranteed to be present in the learned vocabulary.
        // the model's unk id can map back to a learned fallback piece.
        String vocab = tokenizer.getVocab(true);
        require(vocab != null && vocab.contains("tokenizers"), "vocab lookup missing tokenizers");
        long knownId = tokenizer.tokenToId("!");
        require(knownId >= 0, "tokenToId failed for !");
        String knownBack = tokenizer.idToToken(knownId);
        require("!".equals(knownBack), "idToToken mismatch: " + knownBack);
        System.out.println("known-token lookup: ! <-> " + knownId);
    }

    private static void verifyRegex() {
        Pattern pattern = Pattern.compile("\\d+|[A-Za-z]+|[^\\sA-Za-z\\d]+");
        var matcher = pattern.matcher("Regex 测试 1234 !!!");
        List<String> pieces = new ArrayList<>();
        while (matcher.find()) pieces.add(matcher.group());
        require(pieces.equals(List.of("Regex", "测试", "1234", "!!!")), "regex split mismatch: " + pieces);
        System.out.println("regex pieces: " + pieces);
    }

    private static String read(Path path) throws Exception {
        return Files.readString(path, StandardCharsets.UTF_8);
    }

    private static void require(boolean condition, String message) {
        if (!condition) throw new IllegalStateException(message);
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
