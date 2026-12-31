import ai.huggingface.tokenizers.Tokenizer;
import ai.huggingface.tokenizers.NativeTokenizers;
import java.util.Arrays;

public final class JavaBatchEncode {
    private static final int N = 2000;
    public static void main(String[] args) throws Exception {
        String path = args.length > 0 ? args[0] : "/tmp/hf-tokenizers/gpt2/tokenizer.json";
        String staticText = "<|begin_of_text|> pretraining corpus document with numbers 12345 and unicode 中文";
        String[] texts;
        int batchSize = args.length > 1 ? Integer.parseInt(args[1]) : N;
        texts = new String[batchSize];
        for (int i = 0; i < batchSize; i++) texts[i] = staticText + " " + i;
        try (Tokenizer tokenizer = Tokenizer.fromFile(path)) {
            long h = tokenizer.address();
            for (int w = 0; w < 4; w++) {
                long b = NativeTokenizers.nb_tokenizer_encodeBatch(h, texts, texts.length, true);
                NativeTokenizers.nb_tokenizer_freeBatch(b);
            }
            double[] rates = new double[12];
            for (int r = 0; r < 12; r++) {
                long start = System.nanoTime();
                long b = NativeTokenizers.nb_tokenizer_encodeBatch(h, texts, texts.length, true);
                long tokens = NativeTokenizers.nb_batch_result_total(b);
                NativeTokenizers.nb_tokenizer_freeBatch(b);
                rates[r] = texts.length / ((System.nanoTime() - start) / 1e9);
                if (tokens == Long.MIN_VALUE) throw new AssertionError();
            }
            Arrays.sort(rates);
            System.out.printf("JAVA_BATCH best=%.0f median=%.0f p90=%.0f enc/s%n", rates[11], rates[6], rates[10]);
        }
    }
}
