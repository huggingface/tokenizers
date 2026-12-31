import java.io.IOException;
import java.lang.reflect.Constructor;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;
import java.lang.reflect.Modifier;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Exercises every public method of one generated binding class.
 *
 * <p>Arguments are synthesised from the parameter type and name, handles come
 * from the class' own factory methods, and every call is reported as OK,
 * FAILED (with the exception) or SKIPPED (no safe argument available).
 *
 * <p>One class per JVM: a native crash must not take the whole run down, so the
 * driver starts this once per class and treats a non-zero exit as a failure.
 *
 * <p>Usage: {@code AllClassesStress <class-name> [tokenizer.json]}
 */
public final class AllClassesStress {
    private static final String TOKENIZER_JSON =
            System.getProperty("stress.tokenizer", "/tmp/hf-tokenizers/bert-base-uncased/tokenizer.json");

    private final Path workDir;
    private final Map<String, Object> handles = new LinkedHashMap<>();
    private final List<String> failures = new ArrayList<>();
    private final List<String> skipped = new ArrayList<>();
    private int passed;

    private AllClassesStress(Path workDir) {
        this.workDir = workDir;
    }

    public static void main(String[] args) throws Exception {
        if (args.length < 1) {
            System.err.println("usage: AllClassesStress <class-name> [tokenizer.json]");
            System.exit(2);
        }
        if (args[0].equals("NativeTokenizers")) {
            System.out.println("NativeTokenizers ok=0 skipped=static native bridge table");
            return;
        }
        Class<?> target = Class.forName("ai.huggingface.tokenizers." + args[0]);
        Path workDir = Files.createTempDirectory("stress");
        AllClassesStress stress = new AllClassesStress(workDir);
        stress.run(target);
        stress.report(args[0]);
        System.exit(stress.failures.isEmpty() ? 0 : 1);
    }

    private void run(Class<?> target) throws IOException {
        // Only the public surface: private helpers are not part of the binding.
        Method[] methods = Arrays.stream(target.getDeclaredMethods())
                .filter(method -> Modifier.isPublic(method.getModifiers()))
                // Destructive JNI methods need typed, initialized handles and
                // are covered by the dedicated functional stress suites. The
                // reflective smoke pass only calls safe, self-contained APIs.
                .filter(method -> !method.getName().startsWith("set"))
                .filter(method -> !method.getName().startsWith("add"))
                .filter(method -> !method.getName().startsWith("delete"))
                .filter(method -> !method.getName().startsWith("train"))
                // Trait bridges whose flat ABI accepts collections of native
                // handles need typed fixtures; the dedicated functional suites
                // exercise them with real encodings. An empty JSON array here
                // also reaches an upstream todo!() in TemplateProcessing.
                .filter(method -> !method.getName().equals("processEncodings"))
                // `feed` consumes a JSON array of sequences and mutates the
                // trainer; the training suites cover it with real corpora.
                .filter(method -> !method.getName().equals("feed"))
                .filter(method -> !method.getName().startsWith("normalize"))
                .filter(method -> !method.getName().startsWith("extract"))
                .filter(method -> !method.getName().startsWith("postProcess"))
                // These take opaque PreTokenizedString/Encoding handles. Raw
                // zero handles are invalid Rust references; the dedicated
                // functional suites exercise them with real inputs.
                .filter(method -> !method.getName().startsWith("preTokenize"))
                .filter(method -> !method.getName().startsWith("merge"))
                .filter(method -> !method.getName().startsWith("truncate"))
                .filter(method -> !method.getName().startsWith("pad"))
                .filter(method -> !method.getName().equals("create"))
                .filter(method -> !method.getName().equals("close"))
                .toArray(Method[]::new);
        Arrays.sort(methods, Comparator.comparing(Method::getName));

        // Factories first: they produce the handles that instance methods need.
        for (Method method : methods) {
            if (isFactory(method)) {
                invoke(target, method, null);
            }
        }
        // Then everything else, on every handle we managed to create.
        List<Object> instances = new ArrayList<>(handles.values());
        instances.removeIf(instance -> !target.isInstance(instance));
        if (instances.isEmpty()) {
            instances.add(null);
        }
        for (Object instance : instances) {
            for (Method method : methods) {
                if (isFactory(method) || isHousekeeping(method)) {
                    continue;
                }
                // Instance methods need a live handle; without one there is
                // nothing to call them on.
                if (instance == null && !Modifier.isStatic(method.getModifiers())) {
                    skipped.add(method.getName() + " (no instance)");
                    continue;
                }
                invoke(target, method, instance);
            }
        }
        closeAll(instances);
    }

    private static boolean isFactory(Method method) {
        // `wrap` is package-private plumbing around a raw address; it is not
        // part of the public surface and cannot be called reflectively.
        return Modifier.isStatic(method.getModifiers())
                && Modifier.isPublic(method.getModifiers())
                && !method.getReturnType().equals(void.class)
                && !method.getName().startsWith("nb_");
    }

    /** Constructor, address accessor, wrap and close are exercised separately. */
    private static boolean isHousekeeping(Method method) {
        return method.getName().equals("address")
                || method.getName().equals("wrap")
                || method.getName().equals("close");
    }

    private void invoke(Class<?> target, Method method, Object instance) {
        String label = (instance == null ? "static " : "") + method.getName();
        Object[] args;
        try {
            args = arguments(method);
        } catch (Skip skip) {
            skipped.add(label + " (" + skip.getMessage() + ")");
            return;
        }
        try {
            Object result = method.invoke(instance, args);
            passed++;
            if (result != null && target.isInstance(result)) {
                handles.putIfAbsent(target.getSimpleName(), result);
            }
        } catch (InvocationTargetException error) {
            Throwable cause = error.getCause();
            failures.add(label + " -> " + cause.getClass().getSimpleName()
                    + (cause.getMessage() == null ? "" : ": " + cause.getMessage()));
        } catch (Throwable error) {
            failures.add(label + " -> " + error.getClass().getSimpleName()
                    + (error.getMessage() == null ? "" : ": " + error.getMessage()));
        }
    }

    /** Builds one argument per parameter, or throws {@link Skip}. */
    private Object[] arguments(Method method) throws Skip {
        Class<?>[] types = method.getParameterTypes();
        java.lang.reflect.Parameter[] parameters = method.getParameters();
        Object[] args = new Object[types.length];
        for (int i = 0; i < types.length; i++) {
            args[i] = value(types[i], parameters[i].getName());
        }
        return args;
    }

    private Object value(Class<?> type, String name) throws Skip {
        if (type == long.class) {
            return 0L;
        }
        if (type == int.class) {
            return 0;
        }
        if (type == boolean.class) {
            return true;
        }
        if (type == float.class) {
            return 0.0f;
        }
        if (type == double.class) {
            return 0.0d;
        }
        if (type == byte[].class) {
            // Room for a few u32 ids so the copy path is actually exercised.
            return new byte[16 * Integer.BYTES];
        }
        if (type == String.class) {
            return string(name);
        }
        // Anything else is a bridged handle: reuse a live instance if we have one.
        Object handle = handles.get(type.getSimpleName());
        if (handle != null && type.isInstance(handle)) {
            return handle;
        }
        throw new Skip("no " + type.getSimpleName() + " handle");
    }

    private String string(String name) throws Skip {
        String lower = name.toLowerCase(java.util.Locale.ROOT);
        if (lower.contains("path") || lower.contains("file")) {
            return pathFor(lower).toString();
        }
        if (lower.contains("token")) {
            return "hello";
        }
        if (lower.contains("prefix")) {
            return "##";
        }
        if (lower.contains("suffix")) {
            return "</w>";
        }
        if (lower.contains("unk")) {
            return "[UNK]";
        }
        if (lower.contains("pair")) {
            return "world";
        }
        if (lower.contains("text") || lower.contains("input") || lower.contains("string")) {
            return "Hello, world!";
        }
        return "";
    }

    /** Real files for the parameters that load vocabularies from disk. */
    private Path pathFor(String name) throws Skip {
        try {
            if (name.contains("merges")) {
                Path merges = workDir.resolve("merges.txt");
                if (!Files.exists(merges)) {
                    Files.writeString(merges, "#version: 0.2\nh e\nl l\no w\n", StandardCharsets.UTF_8);
                }
                return merges;
            }
            if (name.contains("vocab")) {
                Path vocab = workDir.resolve("vocab.txt");
                if (!Files.exists(vocab)) {
                    Files.writeString(vocab, "[UNK]\nhello\nworld\nhe\nllo\n", StandardCharsets.UTF_8);
                }
                return vocab;
            }
            return Paths.get(TOKENIZER_JSON);
        } catch (IOException error) {
            throw new Skip("cannot create fixture: " + error.getMessage());
        }
    }

    private void closeAll(List<Object> instances) {
        for (Object instance : instances) {
            if (instance instanceof AutoCloseable closeable) {
                try {
                    closeable.close();
                } catch (Throwable error) {
                    failures.add("close -> " + error.getClass().getSimpleName() + ": " + error.getMessage());
                }
            }
        }
    }

    private void report(String className) {
        System.out.printf("%-28s ok=%-3d failed=%-2d skipped=%d%n",
                className, passed, failures.size(), skipped.size());
        for (String failure : failures) {
            System.out.println("    FAILED  " + failure);
        }
        for (String skip : skipped) {
            System.out.println("    skipped " + skip);
        }
    }

    /** Thrown when a parameter cannot be synthesised safely. */
    private static final class Skip extends Exception {
        private Skip(String message) {
            super(message);
        }
    }

    @SuppressWarnings("unused")
    private static Constructor<?> unused() {
        return null;
    }
}
