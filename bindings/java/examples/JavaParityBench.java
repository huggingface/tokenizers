import java.nio.file.Files;
import java.nio.file.Path;
import ai.huggingface.tokenizers.Tokenizer;
import ai.huggingface.tokenizers.Encoding;
import ai.huggingface.tokenizers.NativeTokenizers;

public final class JavaParityBench {
    public static void main(String[] args) throws Exception {
        String path = args.length > 0 ? args[0] : "/tmp/production-tokenizer-stress/pretrain/glm/pretrain-tokenizer.json";
        String mode = args.length > 1 ? args[1] : "all";
        if (args.length == 0) {
            runMode(path, "load");
            runMode(path, "native");
            runMode(path, "wrapper");
            runMode(path, "batch");
            return;
        }
        runMode(path, mode);
    }

    private static void runMode(String path, String mode) throws Exception {
        String canonical = "numbers 12345 中文";
        String[] texts = new String[2000];
        for (int i = 0; i < texts.length; i++) texts[i] = canonical + " " + i;
        if (mode.equals("load")) {
            long start = System.nanoTime();
            long tokenizer = NativeTokenizers.nb_tokenizer_fromFile(path);
            if (tokenizer == 0) throw new IllegalStateException("load failed");
            System.out.printf("JAVA_LOAD %.3f ms%n", (System.nanoTime() - start) / 1e6);
            NativeTokenizers.nb_tokenizer_delete(tokenizer);
            return;
        }
        long tokenizer = NativeTokenizers.nb_tokenizer_fromFile(path);
        if (tokenizer == 0) throw new IllegalStateException("load failed");
        if (mode.equals("batch") || mode.equals("packed")) {
            double best = Double.MAX_VALUE;
            for (int r = 0; r < 5; r++) {
                long start = System.nanoTime();
                long handle;
                if (mode.equals("batch")) {
                    handle = NativeTokenizers.nb_tokenizer_encodeBatch(tokenizer, texts, texts.length, true);
                } else {
                    byte[] packed = String.join("\u001f", texts).getBytes(java.nio.charset.StandardCharsets.UTF_8);
                    handle = NativeTokenizers.nb_tokenizer_encodePacked(tokenizer, packed, texts.length);
                }
                if (handle == 0L) throw new IllegalStateException("batch encode failed");
                NativeTokenizers.nb_tokenizer_freeBatch(handle);
                double seconds = (System.nanoTime() - start) / 1e9;
                if (seconds < best) best = seconds;
            }
            System.out.printf("JAVA_%s 2000 encodes in %.3fs = %.0f enc/s%n",
                    mode.toUpperCase(), best, 2000 / best);
            NativeTokenizers.nb_tokenizer_delete(tokenizer);
            return;
        }
        if (mode.equals("wrapper")) {
            ai.huggingface.tokenizers.Tokenizer wrapped = new ai.huggingface.tokenizers.Tokenizer(tokenizer);
            for (int i = 0; i < 200; i++) wrapped.encode(texts[i], true).close();
            double best = Double.MAX_VALUE;
            long bestTokens = 0;
            for (int r = 0; r < 5; r++) {
                long start = System.nanoTime();
                long tokens = 0;
                for (String text : texts) {
                    try (ai.huggingface.tokenizers.Encoding encoding = wrapped.encode(text, true)) {
                        if (encoding == null || encoding.len() == 0) throw new IllegalStateException("encode failed");
                        tokens += encoding.len();
                    }
                }
                double seconds = (System.nanoTime() - start) / 1e9;
                if (seconds < best) { best = seconds; bestTokens = tokens; }
            }
            System.out.printf("JAVA_WRAPPER 2000 encodes in %.3fs = %.0f enc/s, %.0f tok/s%n",
                    best, 2000 / best, bestTokens / best);
            return;
        }
        for (int i = 0; i < 200; i++) {
            NativeTokenizers.nb_encoding_delete(NativeTokenizers.nb_tokenizer_encode(tokenizer, texts[i], true));
        }
        double best = Double.MAX_VALUE;
        long bestTokens = 0;
        for (int r = 0; r < 5; r++) {
            long start = System.nanoTime();
            long tokens = 0;
            for (String text : texts) {
                long encoding = NativeTokenizers.nb_tokenizer_encode(tokenizer, text, true);
                if (encoding == 0) throw new IllegalStateException("encode failed");
                tokens += NativeTokenizers.nb_encoding_len(encoding);
                NativeTokenizers.nb_encoding_delete(encoding);
            }
            double seconds = (System.nanoTime() - start) / 1e9;
            if (seconds < best) { best = seconds; bestTokens = tokens; }
        }
        System.out.printf("JAVA_RAW 2000 encodes in %.3fs = %.0f enc/s, %.0f tok/s%n",
                best, 2000 / best, bestTokens / best);
    }
}
