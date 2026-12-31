import ai.huggingface.tokenizers.Encoding;
import ai.huggingface.tokenizers.Tokenizer;

import java.util.Arrays;

/**
 * Steady-state Java/JNI parity benchmark matching Rust production_parity_bench:
 * identical 2,000 inputs, 4 full warm-up passes, then 12 measured rounds.
 */
public final class JavaParitySteady {
    public static void main(String[] args) throws Exception {
        String path = args.length > 0 ? args[0] : "/tmp/hf-tokenizers/gpt2/tokenizer.json";
        String staticText = "<|begin_of_text|> pretraining corpus document with numbers 12345 and unicode 中文";
        int n = 2000;
        String[] texts = new String[n];
        for (int i = 0; i < n; i++) texts[i] = staticText + " " + i;

        try (Tokenizer tokenizer = Tokenizer.fromFile(path)) {
            // Four complete warm-up passes remove JIT and native-lazy-init effects.
            for (int w = 0; w < 4; w++) {
                for (String text : texts) {
                    try (Encoding encoding = tokenizer.encode(text, true)) {
                        if (encoding == null) throw new IllegalStateException("encode returned null");
                    }
                }
            }

            double[] rates = new double[12];
            long[] tokenRates = new long[12];
            for (int round = 0; round < 12; round++) {
                long start = System.nanoTime();
                long tokens = 0;
                for (String text : texts) {
                    try (Encoding encoding = tokenizer.encode(text, true)) {
                        tokens += encoding.len();
                        sinkArray[0] = tokens;
                    }
                }
                double seconds = (System.nanoTime() - start) / 1e9;
                rates[round] = n / seconds;
                tokenRates[round] = (long) (tokens / seconds);
            }

            Arrays.sort(rates);
            System.out.printf(
                    "JAVA_STEADY best=%.0f median=%.0f p90=%.0f enc/s tokens=%.0f%n",
                    rates[11], rates[6], rates[10], (double) tokenRates[6]);
        }
    }

    private static long[] sinkArray = new long[1];

    private JavaParitySteady() {
    }
}
