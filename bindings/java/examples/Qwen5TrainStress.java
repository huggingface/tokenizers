import ai.huggingface.tokenizers.*;
import ai.huggingface.tokenizers.Tokenizer;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Locale;

/**
 * Trains a Qwen5-style ByteLevel BPE tokenizer from scratch with the generated
 * Java tokenizers bindings. Nothing is downloaded; the vocabulary and merges
 * are learned from the supplied corpus.
 */
public final class Qwen5TrainStress {
    private static final int VOCAB_SIZE = 4096;
    private static final String BPE_PIPELINE = "{\"version\":\"1.0\",\"truncation\":null,\"padding\":null,\"added_tokens\":[],"
            + "\"normalizer\":{\"type\":\"Strip\",\"strip_left\":true,\"strip_right\":true},"
            + "\"pre_tokenizer\":{\"type\":\"ByteLevel\",\"add_prefix_space\":true,\"trim_offsets\":false,\"use_regex\":false},"
            + "\"post_processor\":null,"
            + "\"decoder\":{\"type\":\"ByteLevel\",\"add_prefix_space\":true,\"trim_offsets\":false,\"use_regex\":false},"
            + "\"model\":{\"type\":\"BPE\",\"dropout\":null,\"unk_token\":\"<unk>\",\"continuing_subword_prefix\":null,"
            + "\"end_of_word_suffix\":null,\"fuse_unk\":false,\"byte_fallback\":false,\"ignore_merges\":false,"
            + "\"vocab\":{},\"merges\":[]}}";
    private static final int ENCODE_ITERATIONS = 1000;
    private static final String SPECIALS =
            "<|begin_of_text|>,<|end_of_text|>,<|im_start|>,<|im_end|>,<|fim_prefix|>,<|fim_middle|>,<|fim_suffix|>,<|repository_marker|>,<think>,</think>,<|user|>,<|assistant|>,<|system|>";

    public static void main(String[] args) throws Exception {
        Path corpus = Path.of(args.length > 0 ? args[0] : "/tmp/qwen5-train-corpus.txt");
        Path dir = Path.of(args.length > 1 ? args[1] : "/tmp/qwen5-tokenizer");
        Files.createDirectories(dir);
        Path saved = dir.resolve("tokenizer.json");

        System.out.println("[1/6] training Qwen5-style ByteLevel BPE from scratch");
        System.out.println("  corpus=" + corpus + " bytes=" + Files.size(corpus));

        // A fresh empty BPE model: all vocabulary and merges come from training.
        try (BpeTrainer trainer = BpeTrainer.builder()
                .vocabSize(VOCAB_SIZE)
                .minFrequency(1)
                .showProgress(false)
                .build()) {



            try (TrainerImpl trainerWrapper = new TrainerImpl(
                         ai.huggingface.tokenizers.NativeTokenizers.nb_bpetrainer_asTrainerWrapper(trainer.address()))) {
                String pipeline = BPE_PIPELINE.replace("\"added_tokens\":[]", "\"added_tokens\":"
                        + specialTokensJson());
                Tokenizer active = Tokenizer.fromStr(pipeline);
                if (active == null) throw new IllegalStateException("BPE pipeline import failed");
                active = active.trainFromFiles(trainerWrapper.address(), corpus.toString());

            long vocabSize = active.getVocabSize(true);
            System.out.println("  trained vocab=" + vocabSize);
            if (vocabSize < 1000) throw new IllegalStateException("training produced too small a vocabulary");

            System.out.println("[2/6] save tokenizer.json");
            active.save(saved.toString(), false);
            System.out.println("  saved=" + saved + " bytes=" + Files.size(saved));
            active.close();
            }
        }


        System.out.println("[3/6] reload from saved tokenizer.json by file and JSON string");
        String exportedJson = Files.readString(saved, StandardCharsets.UTF_8);
        Path exportedText = dir.resolve("tokenizer-export.json");
        Files.writeString(exportedText, exportedJson, StandardCharsets.UTF_8);
        System.out.println("  exported=" + exportedText + " bytes=" + Files.size(exportedText));

        try (Tokenizer tokenizer = Tokenizer.fromFile(saved.toString())) {
            if (tokenizer == null) throw new IllegalStateException("from_file returned null");
            verifyToken(tokenizer, "<|begin_of_text|>");
            verifyToken(tokenizer, "<|im_start|>");
            verifyToken(tokenizer, "<|im_end|>");
            verifyToken(tokenizer, "<think>");
            long vocabSize = tokenizer.getVocabSize(true);
            System.out.println("  reloaded vocab=" + vocabSize);
            if (vocabSize < 1000) throw new IllegalStateException("reloaded vocabulary too small");

            List<String> samples = List.of(
                    "<|im_start|>user user user.<|im_end|>",
                    "<|begin_of_text|>system trained trained<|end_of_text|>",
                    "<|im_start|>assistant <think>trained tokenizer works</think><|im_end|>"
            );

            System.out.println("[4/6] encode / decode round-trip");
            for (String sample : samples) {
                try (Encoding encoding = tokenizer.encode(sample, true)) {
                    if (encoding == null || encoding.len() == 0) throw new IllegalStateException("encode failed");
                    int[] ids = encoding.getIds();
                    String decoded = tokenizer.decode(ids, ids.length, true);
                    System.out.printf(Locale.ROOT, "  tokens=%d decoded=%s%n", encoding.len(), abbreviate(decoded));
                }
            }

            System.out.println("[5/6] pair encode + batch encode");
            try (Encoding pair = tokenizer.encode(samples.get(0) + " " + samples.get(1), true)) {
                if (pair == null || pair.len() == 0) throw new IllegalStateException("pair encode failed");
                System.out.println("  pair tokens=" + pair.len());
            }
            long batch = ai.huggingface.tokenizers.NativeTokenizers.nb_tokenizer_encodeBatch(tokenizer.address(), samples.toArray(new String[0]), samples.size(), true);
            int batchCount = ai.huggingface.tokenizers.NativeTokenizers.nb_batch_result_count(batch);
            if (batchCount != samples.size()) throw new IllegalStateException("batch size mismatch");
            System.out.println("  batch size=" + batchCount);
            ai.huggingface.tokenizers.NativeTokenizers.nb_tokenizer_freeBatch(batch);

            System.out.println("[6/6] throughput stress");
            long start = System.nanoTime();
            long total = 0;
            for (int i = 0; i < ENCODE_ITERATIONS; i++) {
                try (Encoding encoding = tokenizer.encode(samples.get(i % samples.size()), true)) {
                    if (encoding == null || encoding.len() == 0) throw new IllegalStateException("stress encode failed");
                    total += encoding.len();
                }
            }
            double seconds = (System.nanoTime() - start) / 1e9;
            System.out.printf(Locale.ROOT, "  %d encodes in %.3fs = %.1f encodes/s; tokens=%,d%n",
                    ENCODE_ITERATIONS, seconds, ENCODE_ITERATIONS / seconds, total);
            System.out.println("  vocab json bytes=" + tokenizer.toString(true).length());
        }

        System.out.println("[7/6] import from JSON string and re-save");
        try (Tokenizer imported = Tokenizer.fromStr(exportedJson)) {
            if (imported == null) throw new IllegalStateException("from_str returned null");
            long vocabSize = imported.getVocabSize(true);
            if (vocabSize < 1000) throw new IllegalStateException("imported vocabulary too small");
            Path reexported = dir.resolve("tokenizer-reexport.json");
            imported.save(reexported.toString(), false);
            System.out.println("  imported vocab=" + vocabSize + " re-exported=" + reexported);
            try (Encoding encoding = imported.encode("reimported tokenizer works", true)) {
                if (encoding == null || encoding.len() == 0) throw new IllegalStateException("imported tokenizer encode failed");
                System.out.println("  imported encode tokens=" + encoding.len());
            }
        }
        System.out.println("QWEN5_TRAIN_STRESS_OK");
    }

    private static String specialTokensJson() {
        StringBuilder out = new StringBuilder("[");
        boolean first = true;
        int i = 0;
        for (String token : SPECIALS.split(",")) {
            if (!first) out.append(',');
            first = false;
            out.append("{\"id\":").append(i++).append(",\"special\":true,\"normalized\":false,\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"content\":\"").append(token).append("\"}");
        }
        return out.append(']').toString();
    }

    private static void verifyToken(Tokenizer tokenizer, String token) {
        long id = tokenizer.tokenToId(token);
        if (id < 0) throw new IllegalStateException("special token missing: " + token);
        String back = tokenizer.idToToken(id);
        if (!token.equals(back)) throw new IllegalStateException("special token reverse lookup failed: " + token + " -> " + id + " -> " + back);
        System.out.println("  special=" + token + " id=" + id);
    }

    private static String abbreviate(String text) {
        if (text == null) return "null";
        return text.length() <= 110 ? text.replace("\n", "\\n") : text.substring(0, 110).replace("\n", "\\n") + "...";
    }

    private Qwen5TrainStress() {
    }
}
