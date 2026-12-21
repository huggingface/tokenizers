import ai.huggingface.tokenizers.Encoding;
import ai.huggingface.tokenizers.FromPretrainedParameters;
import ai.huggingface.tokenizers.Tokenizer;
import ai.huggingface.tokenizers.NativeTokenizers;

import java.util.List;
import java.util.Locale;
import java.nio.file.Files;
import java.nio.file.Path;

/** Real Hugging Face tokenizer stress test using the generated Rust binding. */
public final class FromPretrainedStress {
    private static final int ENCODE_ITERATIONS = 300;
    private static final List<String> SAMPLES = List.of(
            "Qwen4 tokenizer direct load test.",
            "Rust 是一门高性能系统编程语言，tokenizers 支持真实词表。",
            "Write a Python function to merge two sorted linked lists.",
            "中文、English、数字 12345 和符号 !? 混合输入。",
            "Hugging Face tokenizer.json loaded through Java JNI bindings."
    );

    public static void main(String[] args) throws Exception {
        String identifier = args.length > 0 ? args[0] : "gpt2";
        System.out.println("[1/5] Tokenizer::from_pretrained " + identifier);
        FromPretrainedParameters params = FromPretrainedParameters.createDefault();
        try (Tokenizer tokenizer = Tokenizer.fromPretrained(identifier, params.address())) {
            long vocabSize = tokenizer.getVocabSize(true);
            System.out.println("  vocab size: " + vocabSize);
            if (vocabSize < 10_000) throw new IllegalStateException("unexpected vocab size: " + vocabSize);

            System.out.println("[2/5] token/id lookup + single + batch encode");
            long imStart = tokenizer.tokenToId("<|im_start|>");
            if (imStart >= 0) System.out.println("  <|im_start|> id=" + imStart);

            for (String sample : SAMPLES) {
                try (Encoding e = tokenizer.encode(sample, true)) {
                    if (e == null || e.len() == 0) throw new IllegalStateException("encode returned empty");
                    System.out.printf(Locale.ROOT, "  encode len=%d sample=%s%n", e.len(), abbreviate(sample));
                }
            }
            long batchHandle = batchEncode(tokenizer, SAMPLES);
            int batchSize = NativeTokenizers.nb_batch_result_count(batchHandle);
            if (batchSize != SAMPLES.size()) throw new IllegalStateException("batch size mismatch");
            System.out.println("  batch size=" + batchSize);
            NativeTokenizers.nb_tokenizer_freeBatch(batchHandle);

            System.out.println("[3/5] decode round-trip + throughput stress");
            long totalTokens = 0;
            for (String sample : SAMPLES) {
                try (Encoding e = tokenizer.encode(sample, true)) {
                    int[] ids = e.getIds();
                    String decoded = tokenizer.decode(ids, ids.length, true);
                    if (decoded == null || decoded.isEmpty()) throw new IllegalStateException("decode failed");
                    totalTokens += e.len();
                }
            }
            long start = System.nanoTime();
            for (int i = 0; i < ENCODE_ITERATIONS; i++) {
                try (Encoding e = tokenizer.encode(SAMPLES.get(i % SAMPLES.size()), true)) {
                    if (e == null || e.len() == 0) throw new IllegalStateException("stress encode failed");
                    totalTokens += e.len();
                }
            }
            double seconds = (System.nanoTime() - start) / 1e9;
            System.out.printf(Locale.ROOT, "  %d encodes in %.3fs = %.1f encodes/s; total tokens=%,d%n",
                    ENCODE_ITERATIONS, seconds, ENCODE_ITERATIONS / seconds, totalTokens);

            System.out.println("[4/5] JSON export/reload round-trip");
            String json = tokenizer.toString(false);
            if (json == null || json.isEmpty()) throw new IllegalStateException("JSON export failed");
            Path saved = Files.createTempFile("hf-reloaded-", "-tokenizer.json");
            Files.writeString(saved, json);
            try (Tokenizer reloaded = Tokenizer.fromFile(saved.toString())) {
                if (reloaded.getVocabSize(true) != vocabSize) throw new IllegalStateException("reload vocab mismatch");
                System.out.println("  reloaded vocab size: " + reloaded.getVocabSize(true));
            }
        }
        System.out.println("FROM_PRETRAINED_STRESS_OK");
    }

    private static long batchEncode(Tokenizer tokenizer, List<String> samples) {
        String[] inputs = samples.toArray(new String[0]);
        long handle = NativeTokenizers.nb_tokenizer_encodeBatch(tokenizer.address(), inputs, inputs.length, true);
        if (handle == 0L) throw new IllegalStateException("batch encode failed");
        return handle;
    }

    private static String abbreviate(String text) {
        return text.length() <= 90 ? text : text.substring(0, 90) + "...";
    }
}
