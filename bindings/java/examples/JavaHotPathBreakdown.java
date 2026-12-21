import ai.huggingface.tokenizers.Encoding;
import ai.huggingface.tokenizers.Tokenizer;
import ai.huggingface.tokenizers.NativeTokenizers;
import java.util.Arrays;

public final class JavaHotPathBreakdown {
    private static final int N = 4000;
    private static final int WARMUP = 2;
    private static final int ROUNDS = 8;

    public static void main(String[] args) throws Exception {
        String path = args.length > 0 ? args[0] : "/tmp/hf-tokenizers/gpt2/tokenizer.json";
        String text = "<|begin_of_text|> pretraining corpus document with numbers 12345 and unicode 中文";
        try (Tokenizer tokenizer = Tokenizer.fromFile(path)) {
            long address = tokenizer.address();
            Encoding warm = tokenizer.encode(text, true);
            long[] sink = new long[1];
            sink[0] = warm.address();

            for (int w = 0; w < WARMUP; w++) {
                bench("utf8_get_release", () -> { sink[0] += NativeTokenizers.nb_bench_utf8(text); });
                bench("string_len_jni", () -> { sink[0] += NativeTokenizers.nb_bench_string_len(text); });
                bench("encode_core", () -> { sink[0] += NativeTokenizers.nb_bench_encode_core(address, text); });
                bench("encode_native_delete", () -> {
                    long e = NativeTokenizers.nb_tokenizer_encode(address, text, true);
                    NativeTokenizers.nb_encoding_delete(e);
                    sink[0] += e;
                });
                bench("encode_java_try", () -> {
                    try (Encoding e = tokenizer.encode(text, true)) { sink[0] += e.address(); }
                });
                bench("encode_java_len", () -> {
                    try (Encoding e = tokenizer.encode(text, true)) { sink[0] += e.len(); }
                });
            }

            bench("utf8_get_release", () -> { sink[0] += NativeTokenizers.nb_bench_utf8(text); });
            bench("encode_native_delete", () -> {
                long e = NativeTokenizers.nb_tokenizer_encode(address, text, true);
                NativeTokenizers.nb_encoding_delete(e);
                sink[0] += e;
            });
            bench("encode_java_try", () -> {
                try (Encoding e = tokenizer.encode(text, true)) { sink[0] += e.address(); }
            });
            bench("encode_java_len", () -> {
                try (Encoding e = tokenizer.encode(text, true)) { sink[0] += e.len(); }
            });
            if (sink[0] == Long.MIN_VALUE) throw new AssertionError();
        }
    }

    private static void bench(String name, Runnable action) {
        for (int i = 0; i < N; i++) action.run();
        double[] rates = new double[ROUNDS];
        for (int r = 0; r < ROUNDS; r++) {
            long start = System.nanoTime();
            for (int i = 0; i < N; i++) action.run();
            rates[r] = N / ((System.nanoTime() - start) / 1e9);
        }
        Arrays.sort(rates);
        System.out.printf("%-24s best=%9.0f median=%9.0f ns/op(median)=%8.1f%n",
                name, rates[ROUNDS - 1], rates[ROUNDS / 2], 1e9 / rates[ROUNDS / 2]);
    }
}
