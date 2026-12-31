import ai.huggingface.tokenizers.Tokenizer;
import ai.huggingface.tokenizers.NativeTokenizers;
import java.io.ByteArrayOutputStream;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;

public final class JavaPackedEncode {
    private static final int N = 2000;
    public static void main(String[] args) throws Exception {
        String path = args.length > 0 ? args[0] : "/tmp/hf-tokenizers/gpt2/tokenizer.json";
        String staticText = "<|begin_of_text|> pretraining corpus document with numbers 12345 and unicode 中文";
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        for (int i = 0; i < N; i++) {
            out.write((staticText + " " + i).getBytes(StandardCharsets.UTF_8));
            out.write(0);
        }
        byte[] packed = out.toByteArray();
        try (Tokenizer tokenizer = Tokenizer.fromFile(path)) {
            long h = tokenizer.address();
            for (int w = 0; w < 4; w++) {
                NativeTokenizers.nb_tokenizer_freeBatch(NativeTokenizers.nb_tokenizer_encodePacked(h, packed, N));
            }
            double[] rates = new double[12];
            for (int r = 0; r < 12; r++) {
                long start = System.nanoTime();
                long b = NativeTokenizers.nb_tokenizer_encodePacked(h, packed, N);
                long tokens = NativeTokenizers.nb_batch_result_total(b);
                NativeTokenizers.nb_tokenizer_freeBatch(b);
                rates[r] = N / ((System.nanoTime() - start) / 1e9);
                if (tokens == Long.MIN_VALUE) throw new AssertionError();
            }
            Arrays.sort(rates);
            System.out.printf("JAVA_PACKED best=%.0f median=%.0f p90=%.0f enc/s%n", rates[11], rates[6], rates[10]);
        }
    }
}
