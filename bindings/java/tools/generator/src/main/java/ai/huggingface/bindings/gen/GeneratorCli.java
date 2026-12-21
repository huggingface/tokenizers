package ai.huggingface.bindings.gen;

import java.nio.file.Files;
import java.nio.file.Path;

import ai.huggingface.bindings.gen.header.HeaderScanner;

public final class GeneratorCli {
    private GeneratorCli() {}

    public static void main(String[] args) throws Exception {
        if (args.length < 2) {
            System.err.println("Usage:");
            System.err.println("  GeneratorCli <abi.json> <output-dir>");
            System.err.println("  GeneratorCli --header <header.h> <abi.json> <output-dir> [library] [javaPackage] [nativeLibrary]");
            System.exit(2);
        }
        AbiModel model;
        Path output;
        if (args[0].equals("--header")) {
            if (args.length < 4) {
                System.err.println("Missing header, ABI output or generated source output.");
                System.exit(2);
            }
            Path header = Path.of(args[1]);
            String library = args.length > 4 ? args[4] : trimExtension(header.getFileName().toString());
            String javaPackage = args.length > 5 ? args[5] : "example.generated";
            String nativeLibrary = args.length > 6 ? args[6] : library;
            model = new HeaderScanner().scan(header, library, javaPackage, nativeLibrary);
            // The scanner ABI carries richer method metadata (traits, visibility,
            // consuming receivers) than the flat C header. Preserve it when both
            // header and ABI paths are provided; use the header only for its
            // canonical C declarations/symbol spellings.
            Path abiInput = Path.of(args[2]);
            if (Files.exists(abiInput) && abiInput.toString().endsWith(".json")) {
                AbiModel scanned = AbiModel.read(abiInput);
                java.util.List<ai.huggingface.bindings.gen.AbiModel.FunctionDef> functions = new java.util.ArrayList<>(scanned.functions());
                java.util.Set<String> scannedNames = new java.util.HashSet<>();
                for (var function : functions) scannedNames.add(function.cName());
                java.util.Set<String> headerNames = new java.util.HashSet<>();
                for (var function : model.functions()) headerNames.add(function.cName());
                functions.removeIf(function -> !headerNames.contains(function.cName()));
                for (var function : model.functions()) {
                    if (!scannedNames.contains(function.cName())) functions.add(function);
                }
                model = new AbiModel(scanned.schemaVersion(), library, javaPackage, nativeLibrary,
                        scanned.types(), functions);
            } else {
                Path abiOutput = abiInput;
                new HeaderScanner().writeJson(model, abiOutput);
            }
            output = Path.of(args[3]);
        } else {
            model = AbiModel.read(Path.of(args[0]));
            output = Path.of(args[1]);
        }
        new BindingGenerator().generate(model, output);
        System.out.println("Generated bindings for " + model.library());
    }

    private static String trimExtension(String name) {
        int dot = name.lastIndexOf('.');
        return dot > 0 ? name.substring(0, dot) : name;
    }
}
