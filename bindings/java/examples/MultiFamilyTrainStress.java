import ai.huggingface.tokenizers.*;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * Trains six model-family-style tokenizers from scratch with the Java bindings:
 * GLM, Kimi, Claude, GPT, Grok and Llama. No pretrained tokenizer is downloaded.
 * Each tokenizer is trained on a real corpus, saved, loaded from disk, imported
 * from a JSON string, re-exported, and exercised with encode/decode/pair/batch.
 */
public final class MultiFamilyTrainStress {
    private static final int VOCAB_SIZE = 2048;
    private static final int ENCODE_ITERATIONS = 500;

    private record Family(String name, String marker, String specials, String template) {}

    private static final List<Family> FAMILIES = List.of(
            new Family("GLM", "<|endoftext|>",
                    "<|endoftext|>,<|startoftext|>,<|im_start|>,<|im_end|>,<\uFF5Cthink\uFF5C>,<\uFF5C/think\uFF5C>",
                    "<|startoftext|>$A<|endoftext|>"),
            new Family("Kimi", "<|endoftext|>",
                    "<|endoftext|>,<|im_start|>,<|im_end|>,<|assistant|>,<|user|>,<|system|>,<\uFF5Cthink\uFF5C>",
                    "<|im_start|>$A<|im_end|>"),
            new Family("Claude", "<|end_of_text|>",
                    "<|end_of_text|>,<|start_of_turn|>,<|end_of_turn|>,<|user|>,<|assistant|>,<|system|>",
                    "<|start_of_turn|>$A<|end_of_turn|>"),
            new Family("GPT", "<|endoftext|>",
                    "<|endoftext|>,<|fim_prefix|>,<|fim_middle|>,<|fim_suffix|>,<|endofprompt|>",
                    "<|endoftext|>$A"),
            new Family("Grok", "<|end_of_text|>",
                    "<|end_of_text|>,<|start_header_id|>,<|end_header_id|>,<|eot_id|>,<|begin_of_text|>",
                    "<|begin_of_text|>$A<|end_of_text|>"),
            new Family("Llama", "<|end_of_text|>",
                    "<|begin_of_text|>,<|end_of_text|>,<|start_header_id|>,<|end_header_id|>,<|eot_id|>,<|finetune_right_pad_id|>",
                    "<|begin_of_text|>$A<|end_of_text|>")
    );

    public static void main(String[] args) throws Exception {
        Path corpus = Path.of(args.length > 0 ? args[0] : "/tmp/qwen5-train-corpus.txt");
        Path root = Path.of(args.length > 1 ? args[1] : "/tmp/multi-family-tokenizers");
        Files.createDirectories(root);

        String corpusText = Files.readString(corpus, StandardCharsets.UTF_8);
        Map<String, String> results = new LinkedHashMap<>();
        List<String> failures = new ArrayList<>();

        for (Family family : FAMILIES) {
            System.out.println("\n=== " + family.name() + " tokenizer training ===");
            try {
                trainFamily(family, corpusText, root);
                results.put(family.name(), "OK");
            } catch (Throwable error) {
                results.put(family.name(), "FAIL: " + error);
                failures.add(family.name() + ": " + error);
                error.printStackTrace(System.out);
            }
        }

        System.out.println("\n=== summary ===");
        results.forEach((name, status) -> System.out.printf(Locale.ROOT, "%-8s %s%n", name, status));
        if (!failures.isEmpty()) throw new IllegalStateException("failed families: " + failures);
        System.out.println("MULTI_FAMILY_TRAIN_STRESS_OK");
    }

    private static void trainFamily(Family family, String corpusText, Path root) throws Exception {
        Path dir = root.resolve(family.name().toLowerCase(Locale.ROOT));
        Files.createDirectories(dir);
        Path corpus = dir.resolve("corpus.txt");
        Path saved = dir.resolve("tokenizer.json");
        Path exported = dir.resolve("tokenizer-export.json");
        Path reexported = dir.resolve("tokenizer-reexport.json");
        StringBuilder corpusBuilder = new StringBuilder();
        for (String token : family.specials().split(",")) corpusBuilder.append(token).append(' ');
        for (int i = 0; i < 50; i++) {
            corpusBuilder.append(family.name()).append(' ').append(family.marker()).append(' ')
                    .append(family.template().replace("$A", corpusText)).append('\n');
        }
        Files.writeString(corpus, corpusBuilder.toString(), StandardCharsets.UTF_8);

        System.out.println("[1/5] train from scratch");
        Tokenizer tokenizer = Tokenizer.fromStr(bpePipelineJson());
        try {
            if (tokenizer == null) throw new IllegalStateException("pipeline import failed");
            try (BpeTrainer trainer = BpeTrainer.builder()
                    .vocabSize(VOCAB_SIZE)
                    .minFrequency(1)
                    .showProgress(false)
                    .build();
                 TrainerImpl wrapper = new TrainerImpl(
                         NativeTokenizers.nb_bpetrainer_asTrainerWrapper(trainer.address()))) {
                tokenizer = tokenizer.trainFromFiles(wrapper.address(), corpus.toString());
            }
            long vocab = tokenizer.getVocabSize(true);
            if (vocab < 100) throw new IllegalStateException("vocab too small: " + vocab);
            System.out.println("  vocab=" + vocab + " specials=" + family.specials().split(",").length);
            tokenizer.save(saved.toString(), false);
            if (!Files.isRegularFile(saved)) throw new IllegalStateException("save failed");
        } finally {
            if (tokenizer != null) tokenizer.close();
        }

        System.out.println("[2/5] save/export");
        String json = Files.readString(saved, StandardCharsets.UTF_8);
        Files.writeString(exported, json, StandardCharsets.UTF_8);
        System.out.println("  files=" + Files.size(saved) + "/" + Files.size(exported));

        System.out.println("[3/5] load from file + import from string + re-export");
        try (Tokenizer loaded = Tokenizer.fromFile(saved.toString());
             Tokenizer imported = Tokenizer.fromStr(json)) {
            if (loaded == null || imported == null) throw new IllegalStateException("load/import returned null");
            if (loaded.getVocabSize(true) != imported.getVocabSize(true)) throw new IllegalStateException("vocab mismatch");
            imported.save(reexported.toString(), false);
            System.out.println("  vocab=" + loaded.getVocabSize(true) + " re-exported=" + Files.size(reexported));
            exercise(loaded, family);
        }
    }

    private static void exercise(Tokenizer tokenizer, Family family) {
        List<String> samples = List.of(
                family.marker() + " " + family.name() + " user " + family.name(),
                family.template().replace("$A", family.marker() + " assistant trained tokenizer works"),
                family.specials().split(",")[0]
        );

        System.out.println("[4/5] encode/decode/pair/batch");
        for (String sample : samples) {
            try (Encoding encoding = tokenizer.encode(sample, true)) {
                if (encoding == null || encoding.len() == 0) throw new IllegalStateException("encode failed");
                int[] ids = encoding.getIds();
                String decoded = tokenizer.decode(ids, ids.length, true);
                if (decoded == null || decoded.isEmpty()) throw new IllegalStateException("decode failed");
            }
        }
        try (Encoding left = tokenizer.encode(samples.get(0), true);
             Encoding right = tokenizer.encode(samples.get(1), true);
             Encoding pair = tokenizer.postProcess(left.address(), right.address(), true)) {
            if (pair == null || pair.len() == 0) throw new IllegalStateException("pair failed");
        }
        String[] inputs = samples.toArray(new String[0]);
        long handle = NativeTokenizers.nb_tokenizer_encodeBatch(tokenizer.address(), inputs, inputs.length, true);
        if (handle == 0L) throw new IllegalStateException("batch failed");
        try {
            if (NativeTokenizers.nb_batch_result_count(handle) != samples.size())
                throw new IllegalStateException("batch size mismatch");
            if (NativeTokenizers.nb_batch_result_total(handle) <= 0)
                throw new IllegalStateException("batch returned no tokens");
        } finally {
            NativeTokenizers.nb_tokenizer_freeBatch(handle);
        }
        System.out.println("  encode/decode/pair/batch ok");

        System.out.println("[5/5] throughput");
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
    }

    /** Empty ByteLevel BPE pipeline; the vocabulary and merges are learned from the corpus. */
    private static String bpePipelineJson() {
        return "{\"version\":\"1.0\",\"truncation\":null,\"padding\":null,\"added_tokens\":[],"
                + "\"normalizer\":{\"type\":\"Strip\",\"strip_left\":true,\"strip_right\":true},"
                + "\"pre_tokenizer\":{\"type\":\"ByteLevel\",\"add_prefix_space\":true,\"trim_offsets\":false,\"use_regex\":false},"
                + "\"post_processor\":null,"
                + "\"decoder\":{\"type\":\"ByteLevel\",\"add_prefix_space\":true,\"trim_offsets\":false,\"use_regex\":false},"
                + "\"model\":{\"type\":\"BPE\",\"dropout\":null,\"unk_token\":\"<unk>\",\"continuing_subword_prefix\":null,"
                + "\"end_of_word_suffix\":null,\"fuse_unk\":false,\"byte_fallback\":false,\"ignore_merges\":false,"
                + "\"vocab\":{},\"merges\":[]}}";
    }

    private MultiFamilyTrainStress() {
    }
}
