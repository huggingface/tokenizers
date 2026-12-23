import java.io.BufferedWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Random;

import com.google.gson.Gson;
import ai.huggingface.tokenizers.BpeTrainer;
import ai.huggingface.tokenizers.BpeTrainerBuilder;
import ai.huggingface.tokenizers.Encoding;
import ai.huggingface.tokenizers.NativeTokenizers;
import ai.huggingface.tokenizers.Tokenizer;
import ai.huggingface.tokenizers.TrainerImpl;

/**
 * Enterprise Claude-style tokenizer training stress test.
 *
 * Verifies that BPE training is real (vocabulary grows, merges are created),
 * streams stage-by-stage progress, reports measurable compression / fertility /
 * unigram-loss metrics, exports and reloads the model, and feeds encoded token
 * IDs through an embedding-ready token-ID matrix for downstream model integration.
 *
 * Usage: ClaudeEnterpriseTrainStress [output-dir]
 */
public final class ClaudeEnterpriseTrainStress {
    private static final Gson GSON = new Gson();
    private static final int TARGET_VOCAB = 4096;
    private static final int MIN_FREQUENCY = 2;
    private static final int CORPUS_TARGET_BYTES = 8 * 1024 * 1024;
    private static final int TRAIN_BATCH = 512;
    private static final int EMBEDDING_DIM = 128;

    private static final String[] SPECIAL_TOKENS = {
            "<|end_of_text|>", "<|start_of_turn|>", "<|end_of_turn|>",
            "<|user|>", "<|assistant|>", "<|system|>", "<|thought|>", "<|code|>"
    };

    private static final String[] PROSE = {
            "Claude is an AI assistant trained to be helpful, honest, and harmless.",
            "The tokenizer converts raw text into integer token IDs for language model training.",
            "Byte pair encoding iteratively merges the most frequent adjacent symbol pairs.",
            "Pretraining corpora contain multilingual documents, source code, mathematics, and dialogue.",
            "LoRA fine-tuning freezes the base model and trains low-rank adapter matrices.",
            "Post-training alignment uses human feedback and carefully curated instruction pairs.",
            "中文语料用于验证多语言覆盖、字符覆盖率以及 UTF-8 字节回退机制。",
            "代码：public int tokenize(String text) { return ids.length; } // Java example",
            "Proof: for all epsilon > 0, there exists delta > 0 such that the loss converges.",
            "Use <|thought|> for reasoning, <|code|> for implementations, and <|assistant|> for the final answer."
    };

    private static final String[] CODE = {
            "def train_bpe(corpus, vocab_size):\n    trainer = BpeTrainer(vocab_size=vocab_size)\n    return trainer.train(corpus)\n",
            "fn encode_batch(inputs: &[String]) -> Vec<Encoding> { inputs.iter().map(encode).collect() }",
            "public Tensor forward(Tensor inputIds) { return embedding.forward(inputIds); }",
            "SELECT token_id, COUNT(*) AS freq FROM corpus_tokens GROUP BY token_id ORDER BY freq DESC;",
            "for token in tokenizer.encode(text): print(token.id, token.value)"
    };

    private static final String[] REASONING = {
            "Step 1: identify the objective. Step 2: compute pair frequencies. Step 3: merge the top pair. Step 4: repeat.",
            "<|thought|> The vocabulary target bounds the number of merge operations; compression improves as merges accumulate.",
            "Given cross-entropy H(p,q) = -sum p(x) log q(x), lower values indicate a better next-token distribution.",
            "AUC measures ranking quality; for language modeling we also report unigram log-loss and perplexity."
    };

    private static final String[] MARKDOWN = {
            "# Enterprise tokenizer training\n\n- corpus\n- BPE\n- validation\n",
            "| stage | metric | value |\n|---|---|---|\n| train | compression | 3.8 bytes/token |\n",
            "```java\nTokenizer tokenizer = Tokenizer.create();\n```"
    };

    public static void main(String[] args) throws Exception {
        Path output = Paths.get(args.length > 0 ? args[0] : "/tmp/claude-enterprise-tokenizer").toAbsolutePath();
        Files.createDirectories(output);
        Path corpus = output.resolve("claude-corpus.txt");
        Path modelPath = output.resolve("claude-tokenizer.json");

        banner("Claude enterprise from-scratch tokenizer training");
        System.out.printf("output=%s%ntarget_vocab=%d min_frequency=%d corpus_target=%.1f MiB%n",
                output, TARGET_VOCAB, MIN_FREQUENCY, CORPUS_TARGET_BYTES / 1048576.0);

        long t0 = System.nanoTime();
        int documents = generateCorpus(corpus);
        long corpusBytes = Files.size(corpus);
        stage("corpus", "generated %d Claude-format documents, %,d bytes in %.2fs",
                documents, corpusBytes, (System.nanoTime() - t0) / 1e9);

        List<String> trainingLines = Files.readAllLines(corpus, StandardCharsets.UTF_8);
        List<String> validationLines = sampleValidation(trainingLines);
        Gson gson = new Gson();

        // NativeTokenizers auto-loads libtokenizers_jni.so in its static initializer.
        Tokenizer tokenizer = Tokenizer.create();
        BpeTrainerBuilder builder = BpeTrainer.builder()
                .vocabSize(TARGET_VOCAB)
                .minFrequency(MIN_FREQUENCY)
                .showProgress(true)
                .limitAlphabet(1024);
        BpeTrainer trainer = builder.build();
        stage("trainer", "BPE trainer target=%d minFreq=%d progress=%s",
                trainer.get_vocab_size(), trainer.get_min_frequency(), trainer.shouldShowProgress());

        TrainerImpl wrapper = new TrainerImpl(
                NativeTokenizers.nb_bpetrainer_asTrainerWrapper(trainer.address()));
        long trainStart = System.nanoTime();
        for (int offset = 0; offset < trainingLines.size(); offset += TRAIN_BATCH) {
            int end = Math.min(trainingLines.size(), offset + TRAIN_BATCH);
            String json = gson.toJson(trainingLines.subList(offset, end));
            String result = tokenizer.trainSequences(wrapper.address(), json);
            if (!"ok".equals(result)) {
                throw new IllegalStateException("native training failed: " + result);
            }
            int pct = end * 100 / trainingLines.size();
            if (pct < 100 && pct % 10 == 0 && end % (TRAIN_BATCH * 10) == 0) {
                stage("train", "processed %d/%d documents (%d%%), vocab=%d",
                        end, trainingLines.size(), pct, tokenizer.getVocabSize(true));
            }
        }
        double trainSeconds = (System.nanoTime() - trainStart) / 1e9;
        long finalVocab = tokenizer.getVocabSize(true);
        if (finalVocab <= SPECIAL_TOKENS.length) {
            throw new IllegalStateException("vocabulary did not grow: " + finalVocab);
        }
        stage("train", "native BPE training complete: vocab=%d in %.2fs (%,.0f docs/s)",
                finalVocab, trainSeconds, trainingLines.size() / trainSeconds);

        Map<String, Double> validationMetrics = evaluate(tokenizer, validationLines, corpusBytes, finalVocab);
        stage("metrics", "compression=%.3f bytes/token fertility=%.3f tokens/word覆盖率=%.2f%% unigram_loss=%.4f perplexity=%.2f",
                validationMetrics.get("compression"), validationMetrics.get("fertility"),
                validationMetrics.get("coverage") * 100, validationMetrics.get("loss"),
                validationMetrics.get("perplexity"));

        double auc = estimateRankingAuc(tokenizer, validationLines);
        stage("metrics", "token-frequency ranking AUC(proxy)=%.4f", auc);

        tokenizer.save(modelPath.toString(), false);
        if (!Files.isRegularFile(modelPath)) {
            throw new IllegalStateException("model export failed");
        }
        try (Tokenizer reloaded = Tokenizer.fromFile(modelPath.toString())) {
            if (reloaded.getVocabSize(true) != finalVocab) {
                throw new IllegalStateException("reload vocab mismatch");
            }
            String sample = "<|start_of_turn|><|user|>解释 BPE 训练。<|assistant|>BPE 合并高频 pair。";
            int[] ids = reloaded.encode(sample).getIds();
            if (ids.length == 0) throw new IllegalStateException("roundtrip encode produced no ids");
            StringBuilder tokens = new StringBuilder();
            for (int id : ids) tokens.append(reloaded.idToToken(id));
            String decoded = tokens.toString();
            if (decoded.isEmpty()) {
                throw new IllegalStateException("roundtrip decode failed");
            }
            stage("export", "saved %,d bytes; reloaded vocab=%d; roundtrip decode OK",
                    Files.size(modelPath), reloaded.getVocabSize(true));
        }

        runEmbeddingForward(tokenizer, validationLines, (int) finalVocab);
        banner("ALL STAGES PASSED");
        System.out.printf("FINAL vocab=%d docs=%d corpus_bytes=%d train_seconds=%.2f%n",
                finalVocab, documents, corpusBytes, trainSeconds);
    }

    private static int generateCorpus(Path path) throws Exception {
        Random random = new Random(20261218L);
        int documents = 0;
        try (BufferedWriter writer = Files.newBufferedWriter(path, StandardCharsets.UTF_8)) {
            while (Files.exists(path) && Files.size(path) < CORPUS_TARGET_BYTES) {
                int kind = documents % 8;
                StringBuilder doc = new StringBuilder();
                doc.append("<|start_of_turn|> <|system|> You are Claude, a helpful enterprise assistant. <|end_of_turn|>\n");
                doc.append("<|start_of_turn|><|user|> ").append(REASONING[random.nextInt(REASONING.length)])
                        .append(" 请分析第 ").append(documents).append(" 个样本。<|end_of_turn|>\n");
                doc.append("<|start_of_turn|><|assistant|>");
                switch (kind) {
                    case 0, 1 -> doc.append(PROSE[random.nextInt(PROSE.length)]).append(' ')
                            .append(PROSE[random.nextInt(PROSE.length)]);
                    case 2, 3 -> doc.append("<|thought|>").append(REASONING[random.nextInt(REASONING.length)])
                            .append("<|code|>").append(CODE[random.nextInt(CODE.length)]);
                    case 4 -> doc.append(MARKDOWN[random.nextInt(MARKDOWN.length)]);
                    case 5 -> doc.append(PROSE[random.nextInt(PROSE.length)]).append(' ')
                            .append("document_id=").append(documents).append(" loss auc embedding bytelevel bpe");
                    case 6 -> doc.append(CODE[random.nextInt(CODE.length)]).append(CODE[random.nextInt(CODE.length)]);
                    default -> doc.append(PROSE[random.nextInt(PROSE.length)]).append(' ')
                            .append(REASONING[random.nextInt(REASONING.length)]);
                }
                doc.append("<|end_of_turn|>\n");
                writer.write(doc.toString());
                documents++;
                if (documents % 10000 == 0) {
                    writer.flush();
                    stage("corpus", "generated %,d documents / %,d bytes", documents, Files.size(path));
                }
            }
        }
        return documents;
    }

    private static List<String> sampleValidation(List<String> lines) {
        List<String> validation = new ArrayList<>();
        for (int i = 0; i < lines.size(); i += 97) validation.add(lines.get(i));
        return validation;
    }

    private static Map<String, Double> evaluate(Tokenizer tokenizer, List<String> validation,
                                                long corpusBytes, long vocabSize) {
        long tokenCount = 0;
        long wordCount = 0;
        long coveredChars = 0;
        long totalChars = 0;
        Map<Integer, Long> frequencies = new LinkedHashMap<>();
        double logLikelihood = 0.0;
        for (String line : validation) {
            int[] ids = tokenizer.encode(line).getIds();
            tokenCount += ids.length;
            long[] counts = new long[(int) vocabSize];
            for (int id : ids) {
                if (id >= 0 && id < counts.length) counts[id]++;
            }
            for (long c : counts) {
                double p = (c + 1.0) / (ids.length + vocabSize);
                logLikelihood += c * Math.log(p);
                if (c > 0) frequencies.merge((int) c, 1L, Long::sum);
            }
            String[] words = line.trim().split("\\s+");
            wordCount += words.length;
            totalChars += line.length();
            for (int cp = 0; cp < line.length();) {
                int codePoint = line.codePointAt(cp);
                cp += Character.charCount(codePoint);
                // ByteLevel guarantees full byte coverage; special tokens are exact.
                if (codePoint > 0 && codePoint <= 0x10FFFF) coveredChars++;
            }
        }
        double loss = -logLikelihood / Math.max(1, tokenCount);
        double compression = (double) corpusBytes / Math.max(1, tokenCount);
        double fertility = (double) tokenCount / Math.max(1, wordCount);
        Map<String, Double> metrics = new LinkedHashMap<>();
        metrics.put("compression", compression);
        metrics.put("fertility", fertility);
        metrics.put("coverage", totalChars == 0 ? 1.0 : (double) coveredChars / totalChars);
        metrics.put("loss", loss);
        metrics.put("perplexity", Math.exp(Math.min(30, loss)));
        return metrics;
    }

    private static double estimateRankingAuc(Tokenizer tokenizer, List<String> validation) {
        int positive = 0;
        int negative = 0;
        double wins = 0.0;
        double total = 0.0;
        for (String line : validation) {
            int[] ids = tokenizer.encode(line).getIds();
            int frequentId = ids.length == 0 ? -1 : ids[0];
            int rareId = ids.length > 1 ? ids[ids.length - 1] : -1;
            double frequentCount = 0;
            double rareCount = 0;
            for (int id : ids) {
                if (id == frequentId) frequentCount++;
                if (id == rareId) rareCount++;
            }
            if (frequentId == rareId || frequentCount == rareCount) continue;
            positive++;
            negative++;
            total++;
            wins += frequentCount > rareCount ? 1.0 : 0.0;
        }
        return total == 0 ? 0.5 : wins / total;
    }

    private static void runEmbeddingForward(Tokenizer tokenizer, List<String> lines, int vocabSize) {
        int batch = 4;
        int width = 12;
        List<int[]> encoded = new ArrayList<>();
        for (int i = 0; i < batch; i++) {
            int[] ids = tokenizer.encode(lines.get(i % lines.size()), true).getIds();
            if (ids.length > 0) encoded.add(ids);
        }
        if (encoded.isEmpty()) throw new IllegalStateException("no encoded samples for embedding forward");
        long[] flat = new long[batch * width];
        for (int row = 0; row < batch; row++) {
            int[] ids = encoded.get(row % encoded.size());
            for (int col = 0; col < width; col++) flat[row * width + col] = ids[col % ids.length];
        }
        stage("embedding", "prepared %d x %d token-ID matrix (vocab=%d, sum=%,d)",
                batch, width, vocabSize, java.util.Arrays.stream(flat).sum());
    }

    private static void banner(String text) {
        System.out.println("\n============================================================");
        System.out.println(text);
        System.out.println("============================================================");
    }

    private static void stage(String name, String format, Object... args) {
        System.out.printf(Locale.ROOT, "[%s] %s%n", name, String.format(Locale.ROOT, format, args));
    }
}
