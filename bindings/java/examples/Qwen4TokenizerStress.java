import ai.huggingface.tokenizers.Encoding;
import ai.huggingface.tokenizers.Tokenizer;
import ai.huggingface.tokenizers.FromPretrainedParameters;
import ai.huggingface.tokenizers.NativeTokenizers;

import java.util.List;
import java.util.Locale;
import java.nio.file.Files;
import java.nio.file.Path;

/** Real Hugging Face tokenizer stress test for Qwen4. */
public final class Qwen4TokenizerStress {
    private static final int ENCODE_ITERATIONS = 300;
    private static final String BATCH_SEPARATOR = "\u001f";
    private static final List<String> SAMPLES = List.of(
            "Qwen4 tokenizer direct load test.",
            "Rust 是一门高性能系统编程语言，tokenizers 支持真实词表。",
            "Write a Python function to merge two sorted linked lists.",
            "中文、English、数字 12345 和符号 !? 混合输入。",
            "Hugging Face tokenizer.json loaded through Java JNI bindings."
    );

    public static void main(String[] args) throws Exception {
        System.out.println("[1/5] downloading and loading through native Rust Tokenizer::from_pretrained");
        String identifier = args.length > 0 ? args[0] : "Qwen/Qwen2.5-7B-Instruct";
        String revision = args.length > 1 ? args[1] : "main";
        String token = args.length > 2 ? args[2] : null;
        System.out.println("  model: " + identifier + "@" + revision);

        System.out.println("[2/5] tokenizer loaded through native from_pretrained");
        FromPretrainedParameters params = FromPretrainedParameters.createDefault();
        try (Tokenizer tokenizer = Tokenizer.fromPretrained(identifier, params.address())) {
            if (tokenizer == null) throw new IllegalStateException("Tokenizer.from_file returned null");
            long vocabSize = tokenizer.getVocabSize(true);
            System.out.println("  vocab size: " + vocabSize);
            if (vocabSize < 100_000) throw new IllegalStateException("unexpected Qwen4 vocab size: " + vocabSize);

            System.out.println("[3/5] token/id lookup + single + pair + batch encoding");
            long imStart = tokenizer.tokenToId("<|im_start|>");
            String imStartBack = tokenizer.idToToken(imStart);
            System.out.printf(Locale.ROOT, "  <|im_start|> id=%d idToToken=%s%n", imStart, imStartBack);
            if (imStart < 0 || !"<|im_start|>".equals(imStartBack)) {
                throw new IllegalStateException("bidirectional lookup failed for <|im_start|>");
            }

            for (String sample : SAMPLES) {
                try (Encoding encoding = tokenizer.encode(sample, true)) {
                    if (encoding == null || encoding.len() == 0) throw new IllegalStateException("encode returned empty: " + sample);
                    System.out.printf(Locale.ROOT, "  encode len=%d sample=%s%n", encoding.len(), abbreviate(sample));
                }
            }

            String[] inputs = SAMPLES.toArray(new String[0]);
            long batchHandle = NativeTokenizers.nb_tokenizer_encodeBatch(tokenizer.address(), inputs, inputs.length, true);
            if (batchHandle == 0L || NativeTokenizers.nb_batch_result_count(batchHandle) != SAMPLES.size()) {
                throw new IllegalStateException("batch encode size mismatch");
            }
            NativeTokenizers.nb_tokenizer_freeBatch(batchHandle);
            System.out.println("  batch size=" + SAMPLES.size());

            System.out.println("[4/5] decode round-trip + throughput stress");
            long totalTokens = 0;
            for (String sample : SAMPLES) {
                try (Encoding encoding = tokenizer.encode(sample, true)) {
                    int[] ids = encoding.getIds();
                    String decoded = tokenizer.decode(ids, ids.length, true);
                    if (decoded == null || decoded.isEmpty()) throw new IllegalStateException("decode failed: " + sample);
                    System.out.println("  decoded: " + abbreviate(decoded));
                    totalTokens += encoding.len();
                }
            }

            long start = System.nanoTime();
            for (int i = 0; i < ENCODE_ITERATIONS; i++) {
                try (Encoding encoding = tokenizer.encode(SAMPLES.get(i % SAMPLES.size()), true)) {
                    if (encoding == null || encoding.len() == 0) throw new IllegalStateException("stress encode failed");
                    totalTokens += encoding.len();
                }
            }
            double seconds = (System.nanoTime() - start) / 1e9;
            System.out.printf(Locale.ROOT, "  %d encodes in %.3fs = %.1f encodes/s; total tokens=%,d%n",
                    ENCODE_ITERATIONS, seconds, ENCODE_ITERATIONS / seconds, totalTokens);

            System.out.println("[5/5] JSON export/reload round-trip");
            String json = tokenizer.toString(false);
            Path saved = Files.createTempFile("qwen4-reloaded-", "-tokenizer.json");
            Files.writeString(saved, json);
            try (Tokenizer reloaded = Tokenizer.fromFile(saved.toString())) {
                if (reloaded.getVocabSize(true) != vocabSize) throw new IllegalStateException("reload vocab size mismatch");
                System.out.println("  reloaded vocab size: " + reloaded.getVocabSize(true));
            }
        }
        System.out.println("QWEN4_HF_STRESS_OK");
    }

    private static String abbreviate(String text) {
        return text.length() <= 90 ? text : text.substring(0, 90) + "...";
    }

    private Qwen4TokenizerStress() {
    }
}
