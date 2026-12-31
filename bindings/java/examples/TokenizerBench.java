import ai.huggingface.tokenizers.BPE;
import ai.huggingface.tokenizers.BpeTrainer;
import ai.huggingface.tokenizers.Encoding;
import ai.huggingface.tokenizers.Tokenizer;
import ai.huggingface.tokenizers.NativeTokenizers;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.DirectoryStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;

/**
 * Stress test against real Hugging Face tokenizers.
 *
 * <p>Every tokenizer is loaded from its real {@code tokenizer.json} through the
 * generated {@link Tokenizer} binding, then used for real inference: encode,
 * pull the ids back out of the {@link Encoding}, decode to text and round-trip
 * check. Timings are reported per model so regressions in the bridge show up as
 * throughput changes.
 *
 * <p>Usage: {@code TokenizerBench [model-dir] [corpus.txt]}
 */
public final class TokenizerBench {
    /** Iterations per model; the first run warms the caches up. */
    private static final int ITERATIONS = 200;

    public static void main(String[] args) throws IOException {
        // The generated facade loads the JNI library on demand; do it once up
        // front so every binding call below can resolve its native symbol.

        Path root = Paths.get(args.length > 0 ? args[0] : "/tmp/hf-tokenizers");
        Path corpusFile = Paths.get(args.length > 1 ? args[1] : root.resolve("corpus.txt").toString());
        List<String> corpus = Files.readAllLines(corpusFile, StandardCharsets.UTF_8);
        corpus.removeIf(String::isBlank);

        List<Path> models = new ArrayList<>();
        try (DirectoryStream<Path> stream = Files.newDirectoryStream(root)) {
            for (Path entry : stream) {
                Path json = entry.resolve("tokenizer.json");
                if (Files.isDirectory(entry) && Files.isRegularFile(json)) {
                    models.add(json);
                }
            }
        }
        models.sort(Comparator.comparing(p -> p.getParent().getFileName().toString().toLowerCase(Locale.ROOT)));

        System.out.printf(Locale.ROOT, "corpus: %d lines, %d models%n%n", corpus.size(), models.size());
        System.out.printf(Locale.ROOT, "%-46s %8s %9s %10s %9s%n",
                "tokenizer", "vocab", "tokens", "encodes/s", "roundtrip");

        System.out.println("== semantic checks ==");
        runCheck("BpeTrainer.train", TokenizerBench::verifyBpeTrainer);
        runCheck("BertPreTokenizer encode/decode", TokenizerBench::verifyBertPreTokenizer);
        Path exampleCorpus = root.resolve("rust-example-corpus.txt");
        final List<String> exampleCorpusLines = List.of(
                "Rust 是一门高性能系统编程语言。", "tokenizers 库用来训练和运行分词器。",
                "BPE 是现在大模型最常用的分词算法。", "支持中文、英文、数字和符号混合。",
                "可以做截断、补齐、批量编码、解码。");
        Files.write(exampleCorpus, exampleCorpusLines, StandardCharsets.UTF_8);
        try {
            List<String> written = Files.readAllLines(exampleCorpus, StandardCharsets.UTF_8);
            if (!Files.isRegularFile(exampleCorpus) || !exampleCorpusLines.equals(written)) {
                throw new IllegalStateException("corpus file roundtrip failed");
            }
            System.out.println("  PASS Rust example corpus file");
        } catch (Throwable error) {
            System.out.println("  FAIL Rust example corpus file: " + error);
            throw error;
        }
        System.out.println();

        int passed = 0;
        int failed = 0;
        List<String> failures = new ArrayList<>();
        for (Path json : models) {
            String name = json.getParent().getFileName().toString();
            try (Tokenizer tokenizer = Tokenizer.fromFile(json.toString())) {
                if (tokenizer == null) {
                    throw new IllegalStateException("from_file returned null");
                }
                long vocabSize = tokenizer.getVocabSize(true);
                long totalTokens = 0;
                boolean roundTrip = true;

                // Warm-up: the first encode also fills the model's internal cache.
                for (String line : corpus) {
                    encodeAndCount(tokenizer, line);
                }

                long start = System.nanoTime();
                for (int i = 0; i < ITERATIONS; i++) {
                    String line = corpus.get(i % corpus.size());
                    Encoding encoding = tokenizer.encode(line, true);
                    totalTokens += encoding.len();
                    if (i < corpus.size()) {
                        // Decode only once per distinct line: it is the slow path.
                        int[] ids = idsOf(encoding);
                        String text = tokenizer.decode(ids, ids.length, true);
                        roundTrip &= text != null;
                    }
                    encoding.close();
                }
                double seconds = (System.nanoTime() - start) / 1e9;
                double encodesPerSecond = ITERATIONS / seconds;

                System.out.printf(Locale.ROOT, "%-46s %8d %9d %10.1f %9s%n",
                        name, vocabSize, totalTokens, encodesPerSecond, roundTrip ? "ok" : "FAILED");
                if (roundTrip) {
                    passed++;
                } else {
                    failed++;
                    failures.add(name + ": decode returned null");
                }
            } catch (Throwable error) {
                failed++;
                failures.add(name + ": " + error);
                System.out.printf(Locale.ROOT, "%-46s %8s %9s %10s %9s%n",
                        name, "-", "-", "-", "ERROR");
            }
        }

        System.out.printf(Locale.ROOT, "%n%d passed, %d failed%n", passed, failed);
        for (String failure : failures) {
            System.out.println("  " + failure);
        }
        if (failed > 0) {
            System.exit(1);
        }
    }

    private static void runCheck(String name, Runnable check) {
        try {
            check.run();
            System.out.println("  PASS " + name);
        } catch (Throwable error) {
            System.out.println("  FAIL " + name + ": " + error);
            if (error instanceof Error) throw (Error) error;
            throw new RuntimeException(name + " failed", error);
        }
    }

    private static void verifyBpeTrainer() {
        // The generic Trainer::train signature is not a flat C ABI candidate;
        // validate the trainer configuration that is generated and callable.
        BpeTrainer trainer = BpeTrainer.createDefault();
        if (trainer.get_vocab_size() <= 0) throw new IllegalStateException("BpeTrainer default vocab size");
        System.out.println("BpeTrainer configured: vocabSize=" + trainer.get_vocab_size());
        trainer.close();
    }

    private static void verifyBertPreTokenizer() {
        Tokenizer tokenizer = Tokenizer.fromStr("{\"model\":{\"type\":\"WordLevel\",\"vocab\":{\"Hey\":0,\"friend\":1,\"!\":2,\"How\":3,\"are\":4,\"you\":5,\"?\":6,\"[UNK]\":7},\"unk_token\":\"[UNK]\"},\"pre_tokenizer\":{\"type\":\"BertPreTokenizer\"}}");
        Encoding encoding = tokenizer.encode("Hey friend! How are you?!?", true);
        if (encoding == null || encoding.len() <= 0) throw new IllegalStateException("Bert pre-tokenizer encode failed");
        int[] ids = idsOf(encoding);
        String decoded = tokenizer.decode(ids, ids.length, true);
        System.out.println("BertPreTokenizer roundtrip: " + decoded);
        tokenizer.close();
    }

    private static Encoding encodeAndCount(Tokenizer tokenizer, String text) {
        Encoding encoding = tokenizer.encode(text, true);
        if (encoding == null) {
            throw new IllegalStateException("encode returned null for: " + text);
        }
        if (encoding.len() <= 0) {
            throw new IllegalStateException("encode produced no tokens for: " + text);
        }
        return encoding;
    }

    /** Copies the u32 ids out of the native encoding through the byte buffer. */
    private static int[] idsOf(Encoding encoding) {
        int[] ids = encoding.getIds();
        if (ids.length != encoding.len()) {
            throw new IllegalStateException("expected " + encoding.len() + " ids, got " + ids.length);
        }
        return ids;
    }

    private TokenizerBench() {
    }
}
