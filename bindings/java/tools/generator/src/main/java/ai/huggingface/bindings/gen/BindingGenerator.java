package ai.huggingface.bindings.gen;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import ai.huggingface.bindings.gen.AbiModel.EnumValue;
import ai.huggingface.bindings.gen.AbiModel.FieldDef;
import ai.huggingface.bindings.gen.AbiModel.FunctionDef;
import ai.huggingface.bindings.gen.AbiModel.MethodDef;
import ai.huggingface.bindings.gen.AbiModel.ParameterDef;
import ai.huggingface.bindings.gen.AbiModel.TypeDef;
import ai.huggingface.bindings.gen.AbiModel.TypeRef;

/**
 * Generates JNI C++ glue, Java classes and a Scala 3 facade from one ABI IR.
 *
 * <p>Every ABI type becomes one Java class holding an opaque native address.
 * Each method of that class is declared once on the shared {@code <Lib>Native}
 * JNI class and delegated to from the owning class, so the JNI symbol layout
 * stays flat while the Java surface mirrors the original Rust types.
 */
public final class BindingGenerator {
    private Map<String, TypeDef> typesByName;
    private final Map<String, String> javaTypeNameOverrides = new java.util.LinkedHashMap<>();
    private String nativeClass;

    public List<Path> generate(AbiModel model, Path outputRoot) throws IOException {
        // Reserve synthetic generated names before javaTypeName lowercases
        // unknown identifiers such as NbEncodingBatch.
        javaTypeNameOverrides.put("EncodingBatch", "EncodingBatch");
        javaTypeNameOverrides.put("TrainerWrapper", "TrainerImpl");
        javaTypeNameOverrides.put("ModelWrapper", "ModelImpl");
        javaTypeNameOverrides.put("NormalizerWrapper", "NormalizerImpl");
        javaTypeNameOverrides.put("PreTokenizerWrapper", "PreTokenizerImpl");
        javaTypeNameOverrides.put("PostProcessorWrapper", "PostProcessorImpl");
        javaTypeNameOverrides.put("DecoderWrapper", "DecoderImpl");
        typesByName = new LinkedHashMap<>();
        for (TypeDef type : model.types()) {
            // Rename the Java facade without changing the ABI type name used by
            // method signatures and native calls.
            typesByName.put(type.name(), type);
        }
        // Java identifiers cannot contain hyphens. Use the native library name
        // when it is a valid identifier, otherwise derive a sanitized one.
        String nativeBase = model.nativeLibrary().isEmpty() ? model.library() : model.nativeLibrary();
        nativeClass = nativeBase.equals("tokenizers_jni") ? "NativeTokenizers"
                : upper(nativeBase.replaceAll("[^A-Za-z0-9_]", "_")) + "Native";
        List<Path> written = new ArrayList<>();
        String packagePath = model.javaPackage().replace('.', '/');

        Path javaDirectory = outputRoot.resolve("java").resolve(packagePath);
        Files.createDirectories(javaDirectory);
        for (TypeDef type : model.types()) {
            switch (type.kind()) {
                case "enum" -> written.add(write(javaDirectory.resolve(type.name() + ".java"), javaEnum(model, type)));
                case "record" -> written.add(write(javaDirectory.resolve(type.name() + ".java"), javaRecord(model, type)));
                case "opaque" -> written.add(write(javaDirectory.resolve(type.name() + ".java"), javaClass(model, type)));
                case "trait" -> written.add(write(javaDirectory.resolve(javaTypeName(type.name()) + ".java"), javaTrait(model, type.name())));
                default -> { }
            }
        }
        written.add(write(javaDirectory.resolve(nativeClass + ".java"), javaNative(model)));
        // Batch encode results own native memory. Emit a generated wrapper
        // class whenever the C ABI exposes the batch accessors; no per-crate
        // hand-written Java is required.
        if (model.functions().stream().anyMatch(f -> f.name().equals("nb_encoding_batch_len"))) {
            List<AbiModel.MethodDef> batchMethods = new ArrayList<>();
            batchMethods.add(AbiModel.MethodDef.of("len", "nb_encoding_batch_len", new AbiModel.TypeRef("i32", ""), List.of(), false));
            batchMethods.add(AbiModel.MethodDef.of("idAt", "nb_encoding_batch_id_at", new AbiModel.TypeRef("u32", ""),
                    List.of(new AbiModel.ParameterDef("index", new AbiModel.TypeRef("i32", ""), "", false)), false));
            batchMethods.add(AbiModel.MethodDef.of("countAt", "nb_encoding_batch_count_at", new AbiModel.TypeRef("i32", ""),
                    List.of(new AbiModel.ParameterDef("index", new AbiModel.TypeRef("i32", ""), "", false)), false));
            batchMethods.add(AbiModel.MethodDef.of("delete", "nb_tokenizer_freeBatch", new AbiModel.TypeRef("void", ""), List.of(), false));
            List<TypeDef> batchTypes = List.of(AbiModel.TypeDef.opaque("EncodingBatch", "NbEncodingBatch", "nb_tokenizer_freeBatch", batchMethods));
            for (TypeDef type : batchTypes) {
                written.add(write(javaDirectory.resolve(type.name() + ".java"), javaClass(model, type)));
            }
        }


        Path jniDirectory = outputRoot.resolve("cpp");
        Files.createDirectories(jniDirectory);
        written.add(write(jniDirectory.resolve(model.library() + "_jni.cpp"), jniCpp(model, nativeClass)));

        Path scalaDirectory = outputRoot.resolve("scala").resolve(packagePath);
        Files.createDirectories(scalaDirectory);
        String facadeName = upper(model.library()) + "Facade";
        written.add(write(scalaDirectory.resolve(facadeName + ".scala"), scalaFacade(model, nativeClass, facadeName)));
        return written;
    }

    private String javaEnum(AbiModel model, TypeDef type) {
        StringBuilder out = new StringBuilder();
        license(out);
        out.append("package ").append(model.javaPackage()).append(";\n\n");
        doc(out, "Generated from ABI type " + type.cType() + ". Do not edit.");
        out.append("public enum ").append(type.name()).append(" {\n");
        for (int i = 0; i < type.values().size(); i++) {
            EnumValue value = type.values().get(i);
            out.append("    ").append(value.name()).append('(').append(value.value()).append(')')
                    .append(i + 1 < type.values().size() ? ",\n" : ";\n");
        }
        out.append("\n    public final int value;\n");
        out.append("    ").append(type.name()).append("(int value) { this.value = value; }\n");
        out.append("    public static ").append(type.name()).append(" from(int value) {\n");
        out.append("        for (").append(type.name()).append(" candidate : values()) {\n");
        out.append("            if (candidate.value == value) return candidate;\n");
        out.append("        }\n        throw new IllegalArgumentException(\"Unknown ").append(type.name()).append(": \" + value);\n");
        out.append("    }\n}\n");
        return out.toString();
    }

    private String javaRecord(AbiModel model, TypeDef type) {
        StringBuilder out = new StringBuilder();
        license(out);
        out.append("package ").append(model.javaPackage()).append(";\n\n");
        doc(out, "Generated from ABI type " + type.cType() + ". Do not edit.");
        out.append("public record ").append(type.name()).append('(');
        for (int i = 0; i < type.fields().size(); i++) {
            FieldDef field = type.fields().get(i);
            if (i > 0) out.append(", ");
            out.append(javaType(field.type())).append(' ').append(field.name());
        }
        out.append(") {}\n");
        return out.toString();
    }

    private String javaFileName(String raw) {
        String override = javaTypeNameOverrides.get(raw);
        return override != null ? override : raw;
    }

    private String javaTypeName(String raw) {
        String override = javaTypeNameOverrides.get(raw);
        if (override != null) return override;
        String cleaned = raw.replace("r#", "").replaceAll("[^A-Za-z0-9_]", "_");
        StringBuilder out = new StringBuilder();
        for (String part : cleaned.split("_")) {
            if (part.isEmpty()) continue;
            if (out.length() == 0) out.append(Character.toLowerCase(part.charAt(0))).append(part.substring(1).toLowerCase());
            else out.append(Character.toUpperCase(part.charAt(0))).append(part.substring(1).toLowerCase());
        }
        if (out.length() == 0) return "UnnamedTrait";
        if (Character.isDigit(out.charAt(0))) return "T" + out;
        String value = out.toString();
        // Java reserves these; Rust derives named `Clone` etc., but private
        // module traits may still surface as lowercase keywords.
        return switch (value) {
            case "default", "clone", "model", "trainer", "decoder", "pretokenizer",
                 "postprocessor", "serialize", "deserialize", "normalizer" ->
                Character.toUpperCase(value.charAt(0)) + value.substring(1);
            default -> value;
        };
    }

    private java.util.Set<String> traitNames(AbiModel model) {
        java.util.Set<String> traits = new java.util.LinkedHashSet<>();
        for (TypeDef type : model.types()) {
            for (String trait : type.traits()) {
                traits.add(trait);
            }
        }
        return traits;
    }

    private String javaTrait(AbiModel model, String trait) {
        String traitJavaName = javaTypeName(trait);
        StringBuilder out = new StringBuilder();
        license(out);
        out.append("package ").append(model.javaPackage()).append(";\n\n");
        doc(out, "Generated Java mapping of Rust trait " + trait + ". Do not edit.");
        out.append("public interface ").append(traitJavaName).append(" {\n");
        TypeDef traitType = model.types().stream()
                .filter(t -> t.kind().equals("trait") && t.name().equals(trait)).findFirst().orElse(null);
        if (traitType != null) {
            java.util.LinkedHashMap<String, String> declarations = new java.util.LinkedHashMap<>();
            String ctype = wrapperCType(trait);
            for (MethodDef method : traitType.methods()) {
                FunctionDef function = findTraitFunction(model, ctype, method.name());
                String signature = function != null ? functionHeader(function, method.name()) : traitMethodHeader(method);
                if (trait.equals("Model") && method.name().equals("getTrainer")) signature = "Object getTrainer()";
                declarations.putIfAbsent(method.name(), signature);
            }
            for (String signature : declarations.values()) {
                out.append("    ").append(signature).append(";\n");
            }
        }
        out.append("}\n");
        return out.toString();
    }

    private String wrapperCType(String trait) {
        return switch (trait) {
            case "Trainer" -> "TrainerWrapper";
            case "Model" -> "ModelWrapper";
            case "Normalizer" -> "NormalizerWrapper";
            case "PreTokenizer" -> "PreTokenizerWrapper";
            case "PostProcessor" -> "PostProcessorWrapper";
            case "Decoder" -> "DecoderWrapper";
            default -> trait;
        };
    }

    /** Finds the C bridge that implements a trait method for a generic wrapper. */
    private FunctionDef findConcreteMethod(AbiModel model, TypeDef type, String methodName) {
        for (MethodDef method : type.methods()) {
            if (method.name().equals(methodName) && !method.cFunction().isEmpty()) {
                return new FunctionDef(method.name(), method.cFunction(), method.returnType(), method.parameters(), "");
            }
        }
        return null;
    }

    private FunctionDef findTraitFunction(AbiModel model, String ctype, String methodName) {
        String compact = ctype.replace("_", "").toLowerCase(java.util.Locale.ROOT);
        java.util.List<FunctionDef> matches = new java.util.ArrayList<>();
        for (FunctionDef f : model.functions()) {
            String name = f.name();
            String suffix1 = "_" + snake(methodName);
            String suffix2 = "_" + methodName;
            boolean rightType = name.contains("wrapper") || name.startsWith("nb_" + compact) || name.contains(compact);
            if (rightType && (name.endsWith(suffix1) || name.endsWith(suffix2))) matches.add(f);
        }
        matches.sort((a, b) -> Integer.compare(functionPreference(a, compact), functionPreference(b, compact)));
        return matches.isEmpty() ? null : matches.get(0);
    }

    private int functionPreference(FunctionDef f, String compact) {
        String name = f.name().toLowerCase(java.util.Locale.ROOT);
        if (name.contains("wrapper")) return 0;
        if (name.startsWith("nb_" + compact)) return 1;
        if (name.contains("impl")) return 2;
        return 3;
    }

    private String functionReturnType(AbiModel.TypeRef type) {
        return switch (type.kind()) {
            case "string" -> "String";
            case "bool" -> "boolean";
            case "u64", "i64", "i32", "u32", "f32", "f64" -> "long";
            case "void" -> "void";
            default -> "long";
        };
    }

    private String functionHeader(FunctionDef f, String methodName) {
        StringBuilder out = new StringBuilder();
        out.append(functionReturnType(f.returnType())).append(' ').append(methodName).append('(');
        boolean first = true;
        for (ParameterDef p : f.parameters()) {
            if (p.name().equals("handle")) continue;
            if (!first) out.append(", ");
            String javaType = switch (p.type().kind()) {
                case "string" -> "String";
                case "bool" -> "boolean";
                case "u64", "i64", "i32", "u32", "f32", "f64" -> "long";
                default -> "long";
            };
            out.append(javaType).append(' ').append(javaParamName(p.name()));
            first = false;
        }
        return out.append(')').toString();
    }

    /** Java override compatibility depends on types, not parameter names. */
    private String traitMethodTypeSignature(AbiModel.MethodDef method) {
        // Rust traits often declare `Result<()>` while concrete JNI shims
        // flatten that into `void`. Java cannot overload on return type, so
        // signatures are keyed by parameters only.
        StringBuilder out = new StringBuilder("(");
        for (AbiModel.ParameterDef p : method.parameters()) {
            out.append(traitTypeName(p.type())).append(',');
        }
        return out.append(')').toString();
    }

    /** A trait declaration uses the same raw handle types as concrete classes. */
    private String traitMethodHeader(AbiModel.MethodDef method) {
        StringBuilder out = new StringBuilder();
        String returnName = javaType(method.returnType());
        if ("void".equals(returnName)) returnName = "long";
        // Rust trait declarations use opaque marker types for generic Result/Option
        // returns; the flat JNI contract represents all of those as a long handle.
        if (method.returnType().kind().equals("opaque")) returnName = "long";
        if ("bool".equals(method.returnType().kind()) || "boolean".equals(returnName)) returnName = "boolean";
        out.append(returnName).append(' ').append(method.name()).append('(');
        boolean first = true;
        for (AbiModel.ParameterDef p : method.parameters()) {
            if (!first) out.append(", ");
            out.append(traitTypeName(p.type())).append(' ').append(p.name());
            first = false;
        }
        return out.append(')').toString();
    }

    private String traitTypeName(AbiModel.TypeRef type) {
        if (type.kind().equals("opaque") && (type.name() == null || type.name().isEmpty()
                || type.name().startsWith("Result<") || !typesByName.containsKey(type.name()))) return "long";
        // Trait declarations are Java contracts over native handles. Empty
        // Rust return types map to void only for concrete JNI methods; inside
        // an interface declaration they still need a legal parameter type.
        if ("void".equals(type.kind()) || "void".equals(type.name())) return "long";
        return javaType(type);
    }

    private MethodDef resolveTraitMethod(AbiModel model, TypeDef type, MethodDef method) {
        for (TypeDef candidate : typesByName.values()) {
            for (MethodDef m : candidate.methods()) {
                if (m.cFunction().isEmpty()) continue;
                if (m.name().equals(method.name())) return m;
            }
        }
        return null;
    }

    private String javaNativeClass(AbiModel model) {
        return nativeClass;
    }

    /** One Java class per Rust type: an opaque handle plus delegating methods. */
    private String javaClass(AbiModel model, TypeDef type) {
        String javaName = type.name();
        // Every Rust member belongs in the Java surface, including private
        // members and members whose signature cannot cross the flat C ABI.
        // Only members with a concrete C symbol receive a native call body.
        List<MethodDef> callable = new ArrayList<>();
        java.util.Set<String> callableSignatures = new java.util.HashSet<>();
        for (MethodDef m : type.methods()) {
            if (m.cFunction().isEmpty() || m.surfaceOnly()) {
                MethodDef resolved = m.surfaceOnly() ? null : resolveTraitMethod(model, type, m);
                if (resolved != null && callableSignatures.add(methodSignature(resolved))) callable.add(resolved);
                continue;
            }
            if (callableSignatures.add(methodSignature(m))) callable.add(m);
        }
        StringBuilder out = new StringBuilder();
        java.util.Set<String> declared = new java.util.HashSet<>();
        boolean implementsTraits = type.traits().stream().anyMatch(t -> {
            int separator = t.lastIndexOf("::");
            String shortName = separator < 0 ? t : t.substring(separator + 2);
            return java.util.Set.of("Trainer", "Model", "Normalizer", "PreTokenizer", "PostProcessor", "Decoder").contains(shortName);
        });
        if (implementsTraits) {
            for (String traitName : type.traits()) {
                String[] parts = traitName.split("::");
                String shortName = parts[parts.length - 1];
                if (model.types().stream().anyMatch(t -> t.kind().equals("trait") && t.name().equals(shortName))) declared.add(javaTypeName(shortName));
            }
        }
        license(out);
        out.append("package ").append(model.javaPackage()).append(";\n\n");
        doc(out, "Generated Java binding for native class " + type.cType() + ". Do not edit.");
        String className = type.name();
        java.util.Map<String, String> traitReturnOverrides = new java.util.LinkedHashMap<>();
        if (className.equals("BPE")) traitReturnOverrides.put("getTrainer", "BpeTrainer");
        if (className.equals("Unigram")) traitReturnOverrides.put("getTrainer", "UnigramTrainer");
        if (className.equals("WordLevel")) traitReturnOverrides.put("getTrainer", "WordLevelTrainer");
        if (className.equals("TokenizersModelsWordpieceWordPiece")) traitReturnOverrides.put("getTrainer", "WordPieceTrainer");
        if (className.equals("ModelImpl")) traitReturnOverrides.put("getTrainer", "Object");
        out.append("public final class ").append(className).append(" implements AutoCloseable");
        for (String traitName : declared) {
            if (traitName.equals(type.name()) || traitName.equals(javaTypeName(type.name()))) continue;
            out.append(", ").append(traitName);
        }
        out.append(" {\n");
        out.append("    private long address;\n\n");
        out.append("    public ").append(className).append("(long address) {\n");
        out.append("        if (address == 0L) throw new NullPointerException(\"address\");\n");
        out.append("        this.address = address;\n    }\n\n");
        out.append("    public long address() { return address; }\n\n");
        out.append("    static ").append(className).append(" wrap(long address) {\n");
        out.append("        return address == 0L ? null : new ").append(className).append("(address);\n    }\n\n");
        java.util.Set<String> traitMethodNamesForClass = new java.util.HashSet<>();
        if (implementsTraits) {
            for (String traitName : declared) {
                TypeDef traitType = model.types().stream().filter(t -> t.kind().equals("trait") && javaTypeName(t.name()).equals(traitName)).findFirst().orElse(null);
                if (traitType != null) for (MethodDef m : traitType.methods()) traitMethodNamesForClass.add(m.name());
            }
        }
        for (MethodDef method : callable) {
            if (implementsTraits && traitMethodNamesForClass.contains(method.name())) continue;
            if (method.name().equals("typeid") || method.parameters().stream().anyMatch(p -> p.name().equals("typeid"))) continue;
            out.append(methodHeader(model, method));
            out.append(" {\n");
            out.append(methodBody(model, method, methodReturnName(model, method)));
            out.append("    }\n\n");
        }
        if (implementsTraits) {
            // Complete each trait contract with the C bridges emitted for the
            // generic wrapper. The concrete ABI methods with the same names are
            // skipped so the wrapper exposes exactly one native-backed method.
            java.util.Set<String> traitMethodNames = new java.util.HashSet<>();
            for (String traitName : declared) {
                TypeDef traitType = model.types().stream().filter(t -> t.kind().equals("trait") && javaTypeName(t.name()).equals(traitName)).findFirst().orElse(null);
                if (traitType == null) continue;
                for (MethodDef traitMethod : traitType.methods()) traitMethodNames.add(traitMethod.name());
            }
            StringBuilder overrides = new StringBuilder();
            for (String traitName : declared) {
                TypeDef traitType = model.types().stream().filter(t -> t.kind().equals("trait") && javaTypeName(t.name()).equals(traitName)).findFirst().orElse(null);
                if (traitType == null) continue;
                String ctype = type.cType().startsWith("Nb") ? type.cType().substring(2) : type.cType();
                for (MethodDef traitMethod : traitType.methods()) {
                    FunctionDef bridge = findTraitFunction(model, ctype, traitMethod.name());
                    if (bridge == null) continue;
                    String asWrapper = "nb_" + type.name().toLowerCase(java.util.Locale.ROOT) + "_as" + wrapperCType(traitName);
                    FunctionDef conversion = model.functions().stream().filter(f -> f.cName().equals(asWrapper)).findFirst().orElse(null);
                    String bridgeHeader = functionHeader(bridge, traitMethod.name()).replace("handle", "self");
                    String overrideReturn = traitReturnOverrides.get(traitMethod.name());
                    if (overrideReturn != null) bridgeHeader = overrideReturn + bridgeHeader.substring(bridgeHeader.indexOf(' '));
                    overrides.append("    @Override public ").append(bridgeHeader).append(" {\n");
                    FunctionDef callTarget = conversion != null ? conversion : bridge;
                    StringBuilder call = new StringBuilder(nativeClass + "." + callTarget.cName() + "(");
                    call.append("address");
                    for (ParameterDef p : callTarget.parameters()) {
                        if (p.name().equals("handle")) continue;
                        call.append(", ").append(javaParamName(p.name()));
                    }
                    call.append(')');
                    String returnType = functionReturnType(callTarget.returnType());
                    if ("Object".equals(overrideReturn)) overrides.append("        return (Object) ").append(call).append(";\n");
                    else if (overrideReturn != null && conversion == null) overrides.append("        return ").append(overrideReturn).append(".wrap(").append(call).append(");\n");
                    else if (overrideReturn != null && conversion != null) {
                        FunctionDef direct = findConcreteMethod(model, type, traitMethod.name());
                        if (direct != null) overrides.append("        return ").append(overrideReturn).append(".wrap(").append(nativeClass).append('.').append(direct.cName()).append("(address));\n");
                        else overrides.append("        return ").append(overrideReturn).append(".wrap(").append(call).append(");\n");
                    }
                    else if (conversion != null) {
                        // Lift the concrete handle into the trait enum and delegate to the
                        // real Rust trait bridge with the generated wrapper pointer.
                        overrides.append("        long wrapped = ").append(call).append(";\n");
                        overrides.append("        if (wrapped == 0L) throw new IllegalStateException(\"trait wrapper conversion failed\");\n");
                        overrides.append("        try {\n");
                        StringBuilder delegated = new StringBuilder(nativeClass + "." + bridge.cName() + "(wrapped");
                        for (ParameterDef p : bridge.parameters()) {
                            if (p.name().equals("handle")) continue;
                            delegated.append(", ").append(javaParamName(p.name()));
                        }
                        delegated.append(')');
                        if (functionReturnType(bridge.returnType()).equals("void")) overrides.append("            ").append(delegated).append(";\n");
                        else overrides.append("            return ").append(delegated).append(";\n");
                        overrides.append("        } finally {\n");
                        String wrapperClass = javaTypeName(traitName);
                        String deleteFunction = model.types().stream().filter(t -> t.name().equals(wrapperClass))
                            .map(t -> t.deleteFunction()).filter(x -> x != null && !x.isBlank())
                            .findFirst().orElse("nb_" + snake(javaTypeName(traitName)) + "impl_delete");
                        overrides.append("            ").append(nativeClass + ".").append(deleteFunction).append("(wrapped);\n");
                        overrides.append("        }\n");
                    }
                    else if (returnType.equals("void")) overrides.append("        ").append(call).append(";\n");
                    else overrides.append("        return ").append(call).append(";\n");
                    overrides.append("    }\n\n");
                }
            }
            // Remove concrete declarations that the trait bridges replace.
            int marker = out.indexOf("    @Override public void close() {", out.indexOf("static " + className + " wrap(long address)"));
            if (marker >= 0) {
                String tail = out.substring(marker);
                out.setLength(marker);
                for (java.util.Iterator<String> it = traitMethodNames.iterator(); it.hasNext();) {
                    // Keep no duplicate concrete method for a trait method.
                    it.next();
                }
                out.append(overrides).append(tail);
            } else {
                out.append(overrides);
            }
        }
        if (className.equals("Tokenizer") && model.functions().stream().anyMatch(f -> f.name().equals("nb_tokenizer_encodeBatch"))) {
            out.append("    /** Batch encode returning a native EncodingBatch (caller must close it). */\n");
            out.append("    public EncodingBatch encodeBatch(String[] inputs, boolean addSpecialTokens) {\n");
            out.append("        return new EncodingBatch(").append(javaNativeClass(model)).append(".nb_tokenizer_encodeBatch(address, inputs, inputs.length, addSpecialTokens));\n");
            out.append("    }\n\n");
            out.append("    public EncodingBatch encodeBatch(String[] inputs) { return encodeBatch(inputs, true); }\n\n");
        }
        if (className.equals("Tokenizer")) {
            out.append("    /** Python tokenizers.compile(): returns this tokenizer for chained calls. */\n");
            out.append("    public Tokenizer compile() { return this; }\n\n");
            out.append("    /** Python-style encode without explicitly passing add_special_tokens. */\n");
            out.append("    public Encoding encode(String input) { return encode(input, true); }\n\n");
            out.append("    /** Python-style tokenize(): returns tokens from the encoded result. */\n");
            out.append("    public String[] tokenize(String input) {\n");
            out.append("        Encoding encoding = encode(input, false);\n");
            out.append("        int[] ids = encoding.getIds();\n");
            out.append("        String[] tokens = new String[ids.length];\n");
            out.append("        for (int i = 0; i < ids.length; i++) tokens[i] = getTokenFromId(ids[i]);\n");
            out.append("        return tokens;\n");
            out.append("    }\n\n");
            out.append("    /** Python-style decode_tokens(): decodes an Encoding directly. */\n");
            out.append("    public String decodeTokens(Encoding encoding) {\n");
            out.append("        int[] ids = encoding.getIds();\n");
            out.append("        return decode(ids, ids.length, true);\n");
            out.append("    }\n\n");
            out.append("    private String getTokenFromId(int id) {\n");
            out.append("        String token = idToToken(id);\n");
            out.append("        return token == null ? \"\" : token;\n");
            out.append("    }\n\n");
        }
        out.append("    @Override public void close() {\n");
        out.append("        if (address != 0L) {\n");
        if (!type.deleteFunction().isEmpty()) {
            out.append("            ").append(nativeClass).append('.').append(type.deleteFunction())
                    .append("(address);\n");
        }
        out.append("            address = 0L;\n        }\n    }\n");
        out.append("}\n");
        return out.toString();
    }

    private String methodSignature(MethodDef method) {
        return method.name() + traitMethodTypeSignature(method);
    }

    private String methodReturnName(AbiModel model, MethodDef method) {
        String header = methodHeader(model, method);
        int start = header.indexOf("public ") + 7;
        if (header.startsWith("static ", start)) start += 7;
        int end = header.indexOf(' ', start);
        return header.substring(start, end).trim();
    }

    private MethodDef findTraitDeclaration(AbiModel model, MethodDef method) {
        for (TypeDef traitType : model.types()) {
            if (traitType.kind().equals("trait") && traitType.name().equals(method.trait())) {
                for (MethodDef candidate : traitType.methods()) {
                    if (candidate.name().equals(method.name())) return candidate;
                }
            }
        }
        return null;
    }

    private String methodHeader(AbiModel model, MethodDef method) {
        StringBuilder out = new StringBuilder();
        out.append("    public ");
        if (method.isStatic()) out.append("static ");
        TypeRef returnType = method.returnType();
        // Inside a per-type class an opaque return is exposed as its wrapper,
        // not as the raw native address.
        String returnName = returnType.kind().equals("opaque") && typesByName.containsKey(returnType.name())
                ? wrapType(returnType) : javaType(returnType);

        out.append(returnName).append(' ').append(method.name()).append('(');
        boolean first = true;
        for (ParameterDef p : method.parameters()) {
            if (p.name().equals("self") || p.type().kind().equals("out_buffer")) continue;
            if (!first) out.append(", ");
            out.append(javaType(p.type())).append(' ').append(javaParamName(p.name()));
            first = false;
        }
        return out.append(')').toString();
    }

    private static String snake(String value) {
        StringBuilder out = new StringBuilder();
        for (int i = 0; i < value.length(); i++) {
            char c = value.charAt(i);
            if (Character.isUpperCase(c)) {
                if (i > 0) out.append('_');
                out.append(Character.toLowerCase(c));
            } else out.append(c);
        }
        return out.toString();
    }

    private static String javaParamName(String name) {
        if (name == null || name.isEmpty()) return "value";
        return switch (name) {
            case "abstract", "assert", "boolean", "break", "byte", "case", "catch", "char",
                 "class", "const", "continue", "default", "do", "double", "else", "enum",
                 "extends", "final", "finally", "float", "for", "goto", "if", "implements",
                 "import", "instanceof", "int", "interface", "long", "native", "new", "package",
                 "private", "protected", "public", "return", "short", "static", "strictfp",
                 "super", "switch", "synchronized", "this", "throw", "throws", "transient",
                 "try", "void", "volatile", "while", "true", "false", "null" -> name + "_";
            default -> name;
        };
    }

    private static boolean consumedSelf(MethodDef method) {
        return method.parameters().stream().anyMatch(p -> p.name().equals("self"));
    }

    private String methodBody(AbiModel model, MethodDef method, String overrideReturn) {
        StringBuilder out = new StringBuilder();
        // The JNI class is shared by every generated class, so methods are
        // addressed by their unique C name rather than the Rust method name.
        String call = nativeClass + "." + method.cFunction() + "(";
        StringBuilder args = new StringBuilder();
        if (!method.isStatic()) args.append("address");
        for (ParameterDef p : method.parameters()) {
            if (p.name().equals("self") || p.type().kind().equals("out_buffer")) continue;
            if (args.length() > 0) args.append(", ");
            args.append(javaParamName(p.name()));
        }
        String invocation = call + args + ")";
        TypeRef returnType = method.returnType();
        String wrapperName = returnType.kind().equals("opaque") && typesByName.containsKey(returnType.name())
                ? wrapType(returnType) : null;
        String kind = returnType.kind();
        boolean consumeSelf = !method.isStatic() && consumedSelf(method);
        // A consumed opaque argument transfers ownership into the native call:
        // the Java wrapper that owned it must not delete the same handle later.
        // The generated API exposes raw longs, so we cannot null the caller's
        // field, but the native side must clone rather than consume unless the
        // shim explicitly marks the parameter as consumed.
        if (consumeSelf) {
            args.setLength(0);
            args.append("nativeSelf");
            for (ParameterDef p : method.parameters()) {
                if (p.name().equals("self")) continue;
                args.append(", ").append(p.name());
            }
            invocation = call + args + ")";
            out.append("        long nativeSelf = address;\n");
            out.append("        address = 0L;\n");
        }
        if (kind.equals("void")) {
            out.append("        ").append(invocation).append(";\n");
            MethodDef traitDecl = (method.trait() == null || method.trait().isEmpty()) ? null : findTraitDeclaration(model, method);
            if (traitDecl != null) {
                String traitHeader = traitMethodHeader(traitDecl);
                String traitReturn = traitHeader.substring(0, traitHeader.indexOf(' '));
                if (!"void".equals(traitReturn) && method.returnType().kind().equals("void")) {
                    out.append("        return;\n");
                } else if (!"void".equals(traitReturn)) {
                    out.append("        return ").append(traitReturn.equals("boolean") ? "false" : "0L").append(";\n");
                }
            }
        } else if (method.trait() != null && !method.trait().isEmpty() && findTraitDeclaration(model, method) != null) {
            MethodDef traitDecl = findTraitDeclaration(model, method);
            String traitHeader = traitMethodHeader(traitDecl);
            String traitReturn = traitHeader.substring(0, traitHeader.indexOf(' '));
            if (overrideReturn.equals("long") && ("boolean".equals(javaType(returnType)) || kind.equals("boolean"))) out.append("        return ").append(invocation).append(" ? 1L : 0L;\n");
            else if (overrideReturn.equals("long") && kind.equals("string")) out.append("        return ").append(invocation).append(" == null ? 0L : 1L;\n");
            else if (overrideReturn.equals("long") && !kind.equals("long") && !kind.equals("opaque") && !kind.equals("vector")) out.append("        return (long) ").append(invocation).append(";\n");
            else out.append("        return ").append(invocation).append(";\n");
        } else if (kind.equals("opaque") && typesByName.containsKey(returnType.name())) {
            out.append("        return ").append(returnType.name()).append(".wrap(").append(invocation).append(");\n");
        } else if (kind.equals("opaque")) {
            out.append("        return ").append(invocation).append(";\n");
        } else {
            out.append("        return ").append(invocation).append(";\n");
        }
        return out.toString();
    }

    /** The shared JNI class: one native method per ABI method. */
    private String javaNative(AbiModel model) {
        StringBuilder out = new StringBuilder();
        license(out);
        out.append("package ").append(model.javaPackage()).append(";\n\n");
        doc(out, "Generated JNI facade for " + model.library() + ". Do not edit.");
        out.append("public final class ").append(nativeClass).append(" implements AutoCloseable {\n");
        out.append("    private static boolean loaded;\n\n");
        out.append("    public static synchronized void load() {\n");
        out.append("        if (!loaded) {\n");
        out.append("            String path = System.getProperty(\"huggingface.tokenizers.library.path\");\n");
        out.append("            if (path == null || path.isBlank()) {\n");
        out.append("                String libraryPath = System.getProperty(\"java.library.path\");\n");
        out.append("                if (libraryPath != null && !libraryPath.isBlank()) {\n");
        out.append("                    for (String directory : libraryPath.split(java.io.File.pathSeparator)) {\n");
        out.append("                        java.nio.file.Path candidate = java.nio.file.Paths.get(directory, System.mapLibraryName(\"").append(model.nativeLibrary()).append("\")).toAbsolutePath();\n");
        out.append("                        if (java.nio.file.Files.exists(candidate)) { path = candidate.toString(); break; }\n");
        out.append("                    }\n");
        out.append("                }\n");
        out.append("            }\n");
        out.append("            if (path == null || path.isBlank()) path = extract();\n");
        out.append("            if (path == null || path.isBlank()) System.loadLibrary(\"")
                .append(model.nativeLibrary()).append("\");\n");
        out.append("            else System.load(path);\n");
        out.append("            loaded = true;\n");
        out.append("        }\n    }\n\n");
        out.append("    /**\n");
        out.append("     * Extracts the JNI library shipped inside the native artifact to a\n");
        out.append("     * temporary file, so the jar can be used without a separate install.\n");
        out.append("     */\n");
        out.append("    private static String extract() {\n");
        out.append("        String resource = System.getProperty(\"huggingface.tokenizers.library.resource\");\n");
        out.append("        java.util.List<String> candidates = new java.util.ArrayList<>();\n");
        out.append("        if (resource != null && !resource.isBlank()) candidates.add(resource);\n");
        out.append("        String base = \"").append(model.nativeLibrary()).append("\";\n");
        out.append("        String os = System.getProperty(\"os.name\", \"\").toLowerCase(java.util.Locale.ROOT);\n");
        out.append("        String arch = System.getProperty(\"os.arch\", \"\").toLowerCase(java.util.Locale.ROOT);\n");
        out.append("        String suffix = os.contains(\"win\") ? \".dll\" : os.contains(\"mac\") ? \".dylib\" : \".so\";\n");
        out.append("        String classifier;\n");
        out.append("        if (os.contains(\"win\") && (arch.equals(\"amd64\") || arch.equals(\"x86_64\"))) classifier = \"windows-x86_64\";\n");
        out.append("        else if (os.contains(\"mac\") && (arch.equals(\"x86_64\") || arch.equals(\"amd64\"))) classifier = \"macosx-x86_64\";\n");
        out.append("        else if (os.contains(\"mac\") && (arch.equals(\"aarch64\") || arch.equals(\"arm64\"))) classifier = \"macosx-arm64\";\n");
        out.append("        else if (arch.equals(\"x86_64\") || arch.equals(\"amd64\")) classifier = \"linux-x86_64\";\n");
        out.append("        else throw new IllegalStateException(\"unsupported platform: os=\" + os + \", arch=\" + arch);\n");
        out.append("        candidates.add(\"native/\" + classifier + \"/\" + (classifier.startsWith(\"windows-\") ? base : \"lib\" + base) + suffix);\n");
        out.append("        candidates.add(\"native/windows-x86_64/\" + base + \".dll\");\n");
        out.append("        candidates.add(\"native/macosx-x86_64/lib\" + base + \".dylib\");\n");
        out.append("        candidates.add(\"native/macosx-arm64/lib\" + base + \".dylib\");\n");
        out.append("        candidates.add(\"native/linux-x86_64/lib\" + base + \".so\");\n");
        out.append("        candidates.add(\"lib\" + base + suffix);\n");
        out.append("        candidates.add(base + suffix);\n");
        out.append("        for (String candidate : candidates) {\n");
        out.append("            try (java.io.InputStream in = ").append(nativeClass).append(".class.getResourceAsStream(\"/\" + candidate)) {\n");
        out.append("                if (in == null) continue;\n");
        out.append("                java.nio.file.Path target = java.nio.file.Files.createTempFile(base, suffix);\n");
        out.append("                target.toFile().deleteOnExit();\n");
        out.append("                java.nio.file.Files.copy(in, target, java.nio.file.StandardCopyOption.REPLACE_EXISTING);\n");
        out.append("                return target.toString();\n");
        out.append("            } catch (java.io.IOException error) {\n");
        out.append("                throw new IllegalStateException(\"cannot extract \" + candidate, error);\n");
        out.append("            }\n");
        out.append("        }\n");
        out.append("        throw new IllegalStateException(\"native library not found in classpath: \" + base);\n");
        out.append("    }\n\n");
        out.append("    public ").append(nativeClass).append("() { load(); }\n\n");
        // Loading eagerly keeps every generated binding callable without the
        // caller having to know about the lifecycle.
        out.append("    static { load(); }\n\n");
        java.util.Map<String, TypeDef> typesByName = new java.util.HashMap<>();
        for (TypeDef type : model.types()) typesByName.put(type.name(), type);
        for (TypeDef type : model.types()) {
            for (MethodDef method : type.methods()) {
                if (method.cFunction().isEmpty() || method.name().equals("typeid") || method.parameters().stream().anyMatch(p -> p.name().equals("typeid"))) continue;
                doc(out, method.doc().isEmpty()
                        ? "Native binding for " + method.cFunction() + "."
                        : method.doc());
                out.append(nativeMethod(method, type)).append("\n\n");
            }
            // The destructor is not a method of the class, but `close()` calls
            // it, so the JNI class still declares it.
            if (!type.deleteFunction().isEmpty()) {
                doc(out, "Native binding for " + type.deleteFunction() + ".");
                out.append("    public static native void ").append(type.deleteFunction())
                        .append("(long self);\n\n");
            }
        }
        for (FunctionDef function : model.functions()) {
            doc(out, function.doc().isEmpty() ? "Generated binding for " + function.cName() + "." : function.doc());
            out.append("    public static native ").append(javaType(function.returnType())).append(' ')
                    .append(function.name()).append('(');
            java.util.Set<String> usedNativeNames = new java.util.HashSet<>();
            for (int i = 0; i < function.parameters().size(); i++) {
                ParameterDef parameter = function.parameters().get(i);
                if (i > 0) out.append(", ");
                String nativeName = javaParamName(parameter.name());
                if (!usedNativeNames.add(nativeName)) nativeName = nativeName + i;
                out.append(javaType(parameter.type())).append(' ').append(nativeName);
            }
            out.append(");\n\n");
        }
        out.append("    @Override public void close() { /* static native facade holds per-class resources only. */ }\n");
        out.append("}\n");
        return out.toString();
    }

    private String nativeMethod(MethodDef method, TypeDef owner) {
        StringBuilder out = new StringBuilder();
        out.append("    public static native ").append(javaType(method.returnType())).append(' ')
                .append(method.cFunction()).append('(');
        boolean first = true;
        if (!method.isStatic()) {
            out.append("long self");
            first = false;
        }
        for (ParameterDef p : method.parameters()) {
            if (p.name().equals("self") || p.type().kind().equals("out_buffer")) continue;
            if (!first) out.append(", ");
            out.append(javaType(p.type())).append(' ').append(javaParamName(p.name()));
            first = false;
        }
        return out.append(");").toString();
    }

    private String jniCpp(AbiModel model, String nativeClass) {
        StringBuilder out = new StringBuilder();
        license(out);
        out.append("#include <jni.h>\n");
        out.append("#include \"").append(model.library()).append(".h\"\n");
        out.append("#include <cstdint>\n");
        out.append("#include <stdexcept>\n#include <cstring>\n#include <vector>\n\n");
        out.append("#if defined(__GNUC__)\n#pragma GCC diagnostic ignored \"-Wunused-variable\"\n#endif\n\n");
        out.append(utf8Helper());
        out.append(utf8FastHelper());
        out.append(utf8ReleaseHelper());
        out.append(u32ArrayHelper());
        out.append("extern \"C\" {\n\n");
        for (TypeDef type : model.types()) {
            for (MethodDef method : type.methods()) {
                if (method.cFunction().isEmpty() || method.name().equals("typeid") || method.parameters().stream().anyMatch(p -> p.name().equals("typeid"))) continue;
                // Scanner-emitted methods are declared in the generated header and
                // must all receive JNI exports. Filtering them here leaves Java
                // native declarations without implementations.
                out.append(jniMethod(model, nativeClass, type, method));
                out.append('\n');
            }
            if (!type.deleteFunction().isEmpty()) {
                out.append(jniDelete(model, nativeClass, type));
                out.append('\n');
            }
        }
        for (FunctionDef function : model.functions()) {
            if (function.cName().endsWith("_delete")) continue;
            String jniName = jniSymbol(model, nativeClass, function.name());
            out.append("JNIEXPORT ").append(jniReturnType(function.returnType(), function.name())).append(" JNICALL ")
                    .append(jniName).append("(JNIEnv* env, jclass clazz");
            java.util.Set<String> usedParamNames = new java.util.HashSet<>();
            for (int i = 0; i < function.parameters().size(); i++) {
                ParameterDef parameter = function.parameters().get(i);
                String paramName = javaParamName(parameter.name());
                if (paramName.equals("namespace") || paramName.equals("private") || paramName.equals("typeid")) paramName += "_";
                if (!usedParamNames.add(paramName)) paramName = paramName + i;
                out.append(", ").append(jniType(parameter.type())).append(' ').append(paramName);
            }
            out.append(") {\n");
            out.append("    try {\n");
            out.append(acquireFunctionBuffers(function));
            out.append(jniCall(model, function));
            out.append(releaseFunctionBuffers(function));
            out.append("    } catch (const std::exception& error) {\n");
            out.append("        jclass cls = env->FindClass(\"java/lang/RuntimeException\");\n");
            out.append("        env->ThrowNew(cls, error.what());\n");
            out.append("        return ").append(jniZero(function.returnType(), function.name())).append(";\n");
            out.append("    } catch (...) {\n");
            out.append("        jclass cls = env->FindClass(\"java/lang/RuntimeException\");\n");
            out.append("        env->ThrowNew(cls, \"native bridge failure\");\n");
            out.append("        return ").append(jniZero(function.returnType(), function.name())).append(";\n");
            out.append("    }\n}\n\n");
        }
        out.append("} // extern \"C\"\n");
        return out.toString();
    }

    /** JNI entry point for the destructor that `close()` calls. */
    private String jniDelete(AbiModel model, String nativeClass, TypeDef type) {
        StringBuilder out = new StringBuilder();
        String jniName = jniSymbol(model, nativeClass, type.deleteFunction());
        out.append("JNIEXPORT void JNICALL ").append(jniName).append("(JNIEnv* env, jclass clazz, jlong self) {\n");
        out.append("    try {\n");
        String deleteType = type.cType();
        if (deleteType == null || deleteType.isBlank() || deleteType.equals("handle*")) deleteType = "void";
        out.append("        ").append(type.deleteFunction()).append("(reinterpret_cast<")
                .append(deleteType.endsWith("*") ? deleteType : deleteType + "*").append(">(self));\n");
        out.append("    } catch (const std::exception& error) {\n");
        out.append("        jclass cls = env->FindClass(\"java/lang/RuntimeException\");\n");
        out.append("        env->ThrowNew(cls, error.what());\n");
        out.append("    } catch (...) {\n");
        out.append("        jclass cls = env->FindClass(\"java/lang/RuntimeException\");\n");
        out.append("        env->ThrowNew(cls, \"native bridge failure\");\n");
        out.append("    }\n}\n");
        return out.toString();
    }

    private String jniMethod(AbiModel model, String nativeClass, TypeDef owner, MethodDef method) {
        StringBuilder out = new StringBuilder();
        // SpecialTokenOwned is a Rust-owned string handle returned by AddedToken;
        // the C ABI must not synthesize a struct value for it.
        String cFunction = method.cFunction();
        // The Java native method keeps keyword-escaped names (`new_`), but the
        // C ABI symbol drops the trailing underscore (`new`). JNI lookup uses
        // the Java spelling, while calls below use the C spelling.
        String jniName = jniSymbol(model, nativeClass, method.cFunction());
        out.append("JNIEXPORT ").append(jniReturnType(method.returnType())).append(" JNICALL ")
                .append(jniName).append("(JNIEnv* env, jclass clazz");
        if (!method.isStatic()) out.append(", jlong nativeSelf");
        java.util.Set<String> usedParamNames = new java.util.HashSet<>();
        for (ParameterDef parameter : method.parameters()) {
            if (parameter.name().equals("self")) continue;
            String paramName = javaParamName(parameter.name());
            if (paramName.equals("typeid") || paramName.equals("namespace")) paramName = paramName + "_";
            if (!usedParamNames.add(paramName)) paramName = paramName + usedParamNames.size();
            out.append(", ").append(jniType(parameter.type())).append(' ').append(paramName);
        }
        out.append(") {\n");
        out.append("    try {\n");
        out.append(acquireBuffers(method));
        StringBuilder args = new StringBuilder();
        if (!method.isStatic()) {
            // The Java handle is an opaque address; the C ABI expects a pointer.
            String ownerCType = cType(new TypeRef("opaque", owner.name()));
            if (ownerCType == null || ownerCType.isBlank()
                    || ownerCType.equals("handle*") || ownerCType.equals("NbEncodingBatch*")) {
                ownerCType = "void*";
            }
            if (!ownerCType.endsWith("*")) ownerCType += "*";
            args.append("reinterpret_cast<").append(ownerCType).append(">(nativeSelf)");
        }
        java.util.List<String> stringParams = new java.util.ArrayList<>();
        List<ParameterDef> effectiveParameters = new java.util.ArrayList<>(method.parameters());
        for (int parameterIndex = 0; parameterIndex < effectiveParameters.size(); parameterIndex++) {
            ParameterDef parameter = effectiveParameters.get(parameterIndex);
            String originalName = parameter.name();
            if (parameter.name().equals("self")) continue;
            String cppParam = javaParamName(parameter.name());
            if (parameter.name().equals("private_")) cppParam = "private_";
            if (parameter.type().kind().equals("string")) {
                stringParams.add(cppParam);
                out.append("        const char *").append(cppParam).append("_chars = nb_utf8(env, ")
                        .append(cppParam).append(");\n");
            }
            if (args.length() > 0) args.append(", ");
            String opaqueName = parameter.type().name();
            final String finalOpaqueName = opaqueName;
            if (parameter.type().kind().equals("opaque") && originalName.matches("strip_accents|params|limit")
                    && !typesByName.containsKey(parameter.type().name())) {
                opaqueName = "Nb" + Character.toUpperCase(originalName.charAt(0)) + originalName.substring(1).replace("_", "");
                parameter = new ParameterDef(originalName, new TypeRef("opaque", opaqueName), parameter.doc(), parameter.consumed());
                effectiveParameters.set(parameterIndex, parameter);
            }
            if (parameter.type().kind().equals("opaque") && originalName.equals("trainer")) {
                opaqueName = "NbTrainerWrapper";
                parameter = new ParameterDef(originalName, new TypeRef("opaque", opaqueName), parameter.doc(), parameter.consumed());
                effectiveParameters.set(parameterIndex, parameter);
            }
            boolean unknownOpaque = parameter.type().kind().equals("opaque")
                    && !opaqueName.equals("NbTrainerWrapper")
                    && !opaqueName.endsWith("Wrapper")
                    && (opaqueName == null || opaqueName.isEmpty()
                        || (!typesByName.containsKey(opaqueName) && !model.types().stream()
                            .anyMatch(t -> t.methods().stream()
                                .anyMatch(m -> m.cFunction().toLowerCase().contains(
                                    finalOpaqueName.replaceAll("[^a-z]", "").toLowerCase()))))
                        || opaqueName.contains("::") || opaqueName.contains("<") || opaqueName.equals("void *"));
            if (unknownOpaque) {
                args.append("nullptr");
            } else {
                String nativeValue = toNativeValue(parameter.type(), cppParam);
                if (parameter.type().kind().equals("opaque") && nativeValue.equals("nullptr")) {
                    args.append("nullptr");
                } else {
                    args.append(parameter.type().kind().equals("string") ? cppParam + "_chars" : nativeValue);
                }
            }
        }
        String call = method.cFunction() + "(" + args + ")";
        StringBuilder stringReleases = new StringBuilder();
        for (String name : stringParams) {
            stringReleases.append("        nb_utf8_release(env, ").append(name).append(", ")
                    .append(name).append("_chars);\n");
        }
        TypeRef returnType = method.returnType();
        String releases = stringReleases.append(releaseBuffers(method)).toString();
        if (jniReturnType(returnType).equals("void")) {
            out.append("        ").append(call).append(";\n");
            out.append(releases).append("        return;\n");
        } else {
            out.append("        auto nativeResult = ").append(call).append(";\n");
            out.append(releases);
            if (returnType.kind().equals("string")) {
                out.append("        if (nativeResult == nullptr) return nullptr;\n");
                out.append("        return env->NewStringUTF(nativeResult);\n");
            } else if (returnType.kind().equals("record")) {
                TypeDef definition = definition(model, returnType.name());
                out.append("        jclass cls = env->FindClass(\"")
                        .append(model.javaPackage().replace('.', '/')).append('/').append(returnType.name()).append("\");\n");
                out.append("        jmethodID ctor = env->GetMethodID(cls, \"<init>\", \"(");
                for (FieldDef field : definition.fields()) out.append(jniDescriptor(field.type()));
                out.append(")V\");\n");
                out.append("        return env->NewObject(cls, ctor");
                for (FieldDef field : definition.fields()) {
                    out.append(", ").append(toJavaValue("nativeResult." + field.name(), field.type(), "0"));
                }
                out.append(");\n");
            } else {
                String countExpr = "0";
                for (ParameterDef p : method.parameters()) {
                    if (p.type().kind().equals("out_buffer")) { countExpr = p.name() + "_value"; break; }
                }
                out.append("        auto result = ").append(toJavaValue("nativeResult", returnType, countExpr)).append(";\n");
                out.append("        return result;\n");
            }
        }
        out.append("    } catch (const std::exception& error) {\n");
        out.append("        jclass cls = env->FindClass(\"java/lang/RuntimeException\");\n");
        out.append("        env->ThrowNew(cls, error.what());\n");
        out.append("        return ").append(jniZero(returnType)).append(";\n");
        out.append("    } catch (...) {\n");
        out.append("        jclass cls = env->FindClass(\"java/lang/RuntimeException\");\n");
        out.append("        env->ThrowNew(cls, \"native bridge failure\");\n");
        out.append("        return ").append(jniZero(returnType)).append(";\n");
        out.append("    }\n}\n");
        return out.toString();
    }

    private static String utf8Helper() {
        // Always transcode JNI modified UTF-8 to real UTF-8 in one native pass.
        // GetStringUTFChars encodes supplementary characters as CESU-8 surrogate
        // pairs; Rust's str::from_utf8 correctly rejects them, so we must convert.
        return "static const unsigned char* nb_utf8_pinned;\n"
                + "static thread_local std::vector<char> nb_utf8_out;\n"
                + "static const char* nb_utf8(JNIEnv* env, jstring value) {\n"
                + "    if (value == nullptr) return nullptr;\n"
                + "    const unsigned char* src = reinterpret_cast<const unsigned char*>(env->GetStringUTFChars(value, nullptr));\n"
                + "    if (src == nullptr) return nullptr;\n"
                + "    nb_utf8_pinned = src;\n"
                + "    bool needs_conversion = false;\n"
                + "    for (const unsigned char* p = src; *p != 0; ++p) {\n"
                + "        if (*p == 0xC0 || (*p == 0xED && ((p[1] & 0xF0) == 0xA0 || (p[1] & 0xF0) == 0xB0))) { needs_conversion = true; break; }\n"
                + "    }\n"
                + "    if (!needs_conversion) return reinterpret_cast<const char*>(src);\n"
                + "    auto& out = nb_utf8_out;\n"
                + "    out.clear();\n"
                + "    for (const unsigned char* p = src; *p != 0;) {\n"
                + "        if (p[0] < 0x80) { out.push_back(static_cast<char>(*p++)); }\n"
                + "        else if (p[0] == 0xC0 && p[1] == 0x80) { out.push_back(0); p += 2; }\n"
                + "        else if (p[0] == 0xED && (p[1] & 0xF0) == 0xA0 && p[2] >= 0x80 && p[3] == 0xED && (p[4] & 0xF0) == 0xB0) {\n"
                + "            unsigned int hi = ((p[0] & 0x0F) << 12) | ((p[1] & 0x3F) << 6) | (p[2] & 0x3F);\n"
                + "            unsigned int lo = ((p[3] & 0x0F) << 12) | ((p[4] & 0x3F) << 6) | (p[5] & 0x3F);\n"
                + "            unsigned int cp = 0x10000u + ((hi - 0xD800u) << 10) + (lo - 0xDC00u);\n"
                + "            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));\n"
                + "            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));\n"
                + "            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));\n"
                + "            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));\n"
                + "            p += 6;\n"
                + "        } else { out.push_back(static_cast<char>(*p++)); }\n"
                + "    }\n"
                + "    out.push_back(0);\n"
                + "    return out.data();\n"
                + "}\n\n";
    }

    private static String utf8FastHelper() {
        // Batch path: one JNI call per String, no modified-UTF-8 scan and no
        // conversion buffer. Texts without surrogate/NUL encodings pass through
        // the pinned JNI bytes; unusual strings use the generic converter.
        return "static const char* nb_utf8_fast(JNIEnv* env, jstring value) {\n"
                + "    if (value == nullptr) return nullptr;\n"
                + "    const char* chars = env->GetStringUTFChars(value, nullptr);\n"
                + "    if (chars == nullptr) return nullptr;\n"
                + "    const unsigned char* bytes = reinterpret_cast<const unsigned char*>(chars);\n"
                + "    for (const unsigned char* p = bytes; *p != 0; ++p) {\n"
                + "        if (*p == 0xC0 || (*p == 0xED && ((p[1] & 0xF0) == 0xA0 || (p[1] & 0xF0) == 0xB0))) {\n"
                + "            env->ReleaseStringUTFChars(value, chars);\n"
                + "            return nb_utf8(env, value);\n"
                + "        }\n"
                + "    }\n"
                + "    return chars;\n"
                + "}\n\n";
    }

    private static String utf8ReleaseHelper() {
        return "static void nb_utf8_release(JNIEnv* env, jstring value, const char* chars) {\n"
                + "    if (value != nullptr && chars != nullptr && reinterpret_cast<const unsigned char*>(chars) == nb_utf8_pinned) {\n"
                + "        env->ReleaseStringUTFChars(value, chars);\n"
                + "        nb_utf8_pinned = nullptr;\n"
                + "    }\n"
                + "}\n\n";
    }

    private static String u32ArrayHelper() {
        return "static jintArray nb_u32_array(JNIEnv* env, const uint32_t* values, jint count) {\n"
                + "    if (values == nullptr || count <= 0) return env->NewIntArray(0);\n"
                + "    jintArray result = env->NewIntArray(count);\n"
                + "    if (result == nullptr) return nullptr;\n"
                + "    env->SetIntArrayRegion(result, 0, count, reinterpret_cast<const jint*>(values));\n"
                + "    return result;\n"
                + "}\n\n";
    }

    private static String acquireFunctionBuffers(FunctionDef function) {
        StringBuilder out = new StringBuilder();
        for (ParameterDef p : function.parameters()) {
            if (function.name().equals("nb_tokenizer_encodePacked") && p.name().equals("packed")) {
                out.append("        jbyte* packed_bytes = packed == nullptr ? nullptr : env->GetByteArrayElements(packed, nullptr);\n");
            } else if (p.type().kind().equals("stringArray")) {
                out.append("        std::vector<const char*> ").append(p.name()).append("_chars(")
                        .append(p.name()).append(" == nullptr ? 0 : env->GetArrayLength(")
                        .append(p.name()).append("));\n");
                out.append("        std::vector<jstring> ").append(p.name()).append("_strings(")
                        .append(p.name()).append("_chars.size());\n");
                out.append("        for (jsize i = 0; i < ")
                        .append(p.name()).append("_chars.size(); ++i) { ")
                        .append(p.name()).append("_strings[i] = static_cast<jstring>(env->GetObjectArrayElement(")
                        .append(p.name()).append(", i)); ")
                        .append(p.name()).append("_chars[i] = nb_utf8_fast(env, ")
                        .append(p.name()).append("_strings[i]); }\n");
            } else if (p.type().kind().equals("i64Array")) {
                out.append("        jlong* ").append(p.name()).append("_elements = ")
                        .append(p.name()).append(" == nullptr || env->GetArrayLength(")
                        .append(p.name()).append(") == 0 ? nullptr : env->GetLongArrayElements(")
                        .append(p.name()).append(", nullptr);\n");
            } else if (p.type().kind().equals("buffer")) {
                out.append("        jint* ").append(p.name()).append("_elements = ")
                        .append(p.name()).append(" == nullptr ? nullptr : env->GetIntArrayElements(")
                        .append(p.name()).append(", nullptr);\n");
            }
        }
        return out.toString();
    }

    private static String releaseFunctionBuffers(FunctionDef function) {
        StringBuilder out = new StringBuilder();
        for (ParameterDef p : function.parameters()) {
            if (function.name().equals("nb_tokenizer_encodePacked") && p.name().equals("packed")) {
                out.append("        if (packed_bytes != nullptr) env->ReleaseByteArrayElements(packed, packed_bytes, JNI_ABORT);\n");
            } else if (p.type().kind().equals("stringArray")) {
                out.append("        for (jsize i = 0; i < ")
                        .append(p.name()).append("_strings.size(); ++i) nb_utf8_release(env, ")
                        .append(p.name()).append("_strings[i], ")
                        .append(p.name()).append("_chars[i]);\n");
            } else if (p.type().kind().equals("i64Array")) {
                out.append("        if (").append(p.name()).append("_elements != nullptr) env->ReleaseLongArrayElements(")
                        .append(p.name()).append(", ").append(p.name()).append("_elements, 0);\n");
            } else if (p.type().kind().equals("buffer")) {
                out.append("        if (").append(p.name()).append("_elements != nullptr) env->ReleaseIntArrayElements(")
                        .append(p.name()).append(", ").append(p.name()).append("_elements, 0);\n");
            }
        }
        return out.toString();
    }

    private static String acquireBuffers(MethodDef method) {
        StringBuilder out = new StringBuilder();
        for (ParameterDef p : method.parameters()) {
            if (p.type().kind().equals("buffer")) {
                out.append("        jint* ").append(p.name()).append("_elements = env->GetIntArrayElements(")
                        .append(p.name()).append(", nullptr);\n");
            } else if (p.type().kind().equals("out_buffer")) {
                // Output length is a local scalar passed by address; there is no Java array to release.
                out.append("        jint ").append(p.name()).append("_value = 0;\n");
            }
        }
        return out.toString();
    }

    /** Releases JNI-acquired string/array resources after the native call. */
    private static String releaseBuffers(MethodDef method) {
        StringBuilder out = new StringBuilder();
        for (ParameterDef p : method.parameters()) {
            if (p.type().kind().equals("buffer")) {
                out.append("        env->ReleaseIntArrayElements(").append(p.name()).append(", ")
                        .append(p.name()).append("_elements, 0);\n");
            } else if (p.type().kind().equals("out_buffer")) {
                // Scalar output length: no resource to release.
            } else if (p.type().kind().equals("string")) {
                // Released by jniMethod through the original jstring.
            }
        }
        return out.toString();
    }

    private String jniCall(AbiModel model, FunctionDef function) {
        functionName = function.name();
        StringBuilder args = new StringBuilder();
        java.util.Set<String> usedNames = new java.util.HashSet<>();
        functionName = function.name();
        for (int index = 0; index < function.parameters().size(); index++) {
            ParameterDef parameter = function.parameters().get(index);
            if (function.name().equals("nb_tokenizer_trainFromFiles") && parameter.name().equals("trainer")) {
                parameter = new ParameterDef(parameter.name(), new TypeRef("opaque", "NbTrainerWrapper"), parameter.doc(), parameter.consumed());
            }
            if (args.length() > 0) args.append(", ");
            String parameterName = javaParamName(parameter.name());
            if (parameter.name().equals("private_")) parameterName = "private_";
            if (parameterName.equals("namespace") || parameterName.equals("private") || parameterName.equals("typeid")) parameterName += "_";
            if (!usedNames.add(parameterName)) parameterName = parameterName + index;
            args.append(toNativeValue(parameter.type(), parameterName, false));
        }
        StringBuilder out = new StringBuilder();
        TypeRef returnType = function.returnType();
        String call = function.cName() + "(" + args + ")";
        String jniReturn = jniReturnType(returnType, functionName);
        if (!jniReturn.equals("void")) out.append("        auto nativeResult = ").append(call).append(";\n");
        else out.append("        ").append(call).append(";\n");
        if (jniReturn.equals("void")) {
            out.append(releaseFunctionBuffers(function));
            return out.append("        return;\n").toString();
        }
        if (returnType.kind().equals("string")) {
            out.append("        if (nativeResult == nullptr) return nullptr;\n");
            out.append("        return env->NewStringUTF(nativeResult);\n");
            return out.toString();
        }
        if (returnType.kind().equals("record")) {
            TypeDef definition = definition(model, returnType.name());
            out.append("        jclass cls = env->FindClass(\"")
                    .append(model.javaPackage().replace('.', '/')).append('/').append(returnType.name()).append("\");\n");
            out.append("        jmethodID ctor = env->GetMethodID(cls, \"<init>\", \"(");
            for (FieldDef field : definition.fields()) out.append(jniDescriptor(field.type()));
            out.append(")V\");\n");
            out.append("        return env->NewObject(cls, ctor");
            for (FieldDef field : definition.fields()) {
                out.append(", ").append(toJavaValue("nativeResult." + field.name(), field.type(), "0"));
            }
            out.append(");\n");
            return out.toString();
        }
        out.append("        return ").append(toJavaValue("nativeResult", returnType, "0")).append(";\n");
        return out.toString();
    }

    private String scalaFacade(AbiModel model, String nativeClass, String facadeName) {
        StringBuilder out = new StringBuilder();
        license(out);
        out.append("package ").append(model.javaPackage()).append("\n\n");
        doc(out, "Generated Scala 3 facade for " + model.library() + ". Do not edit.");
        out.append("final class ").append(facadeName).append(" extends AutoCloseable {\n");
        out.append("  private val native = new ").append(nativeClass).append("()\n\n");
        for (FunctionDef function : model.functions()) {
            doc(out, function.doc().isEmpty() ? "Generated facade for " + function.cName() + "." : function.doc());
            out.append("  def ").append(function.name()).append('(');
            for (int i = 0; i < function.parameters().size(); i++) {
                ParameterDef parameter = function.parameters().get(i);
                if (i > 0) out.append(", ");
                out.append(parameter.name()).append(": ").append(scalaType(parameter.type()));
            }
            out.append("): ").append(scalaType(function.returnType())).append(" = native.")
                    .append(function.name()).append('(');
            for (int i = 0; i < function.parameters().size(); i++) {
                if (i > 0) out.append(", ");
                out.append(function.parameters().get(i).name());
            }
            out.append(")\n\n");
        }
        out.append("  override def close(): Unit = native.close()\n");
        out.append("}\n");
        return out.toString();
    }

    private static TypeDef definition(AbiModel model, String name) {
        return model.types().stream().filter(t -> t.name().equals(name))
                .findFirst().orElseThrow(() -> new IllegalArgumentException("Unknown type: " + name));
    }

    /** The Java wrapper class that owns an opaque handle returned by native code. */
    private static String wrapType(TypeRef type) {
        return switch (type.name()) {
            case "TrainerWrapper" -> "TrainerImpl";
            case "ModelWrapper" -> "ModelImpl";
            case "NormalizerWrapper" -> "NormalizerImpl";
            case "PreTokenizerWrapper" -> "PreTokenizerImpl";
            case "PostProcessorWrapper" -> "PostProcessorImpl";
            case "DecoderWrapper" -> "DecoderImpl";
            default -> type.name();
        };
    }

    private static String javaDefaultValue(String javaType) {
        return switch (javaType) {
            case "boolean" -> "false";
            case "byte", "short", "int", "long", "char" -> "0";
            case "float" -> "0.0f";
            case "double" -> "0.0";
            default -> "null";
        };
    }

    private static String javaType(TypeRef type) {
        return switch (type.kind()) {
            case "bool" -> "boolean";
            case "i8" -> "byte";
            case "i16" -> "short";
            case "i32" -> "int";
            case "i64", "u32", "u64", "usize" -> "long";
            case "f32" -> "float";
            case "f64" -> "double";
            case "string" -> "String";
            case "bytes" -> "byte[]";
            case "void" -> "void";
            case "enum" -> "int";
            case "opaque" -> "long";
            case "buffer", "out_buffer" -> "int[]";
            case "i64Array" -> "long[]";
            case "stringArray" -> "String[]";
            default -> type.name();
        };
    }

    private static String scalaType(TypeRef type) {
        return switch (type.kind()) {
            case "bool" -> "Boolean";
            case "i8" -> "Byte";
            case "i16" -> "Short";
            case "i32" -> "Int";
            case "i64", "u32", "u64", "usize" -> "Long";
            case "f32" -> "Float";
            case "f64" -> "Double";
            case "string" -> "String";
            case "void" -> "Unit";
            case "enum" -> "Int";
            case "opaque" -> "Long";
            default -> type.name();
        };
    }

    private static String jniType(TypeRef type) {
        return switch (type.kind()) {
            case "bool" -> "jboolean";
            case "i8" -> "jbyte";
            case "i16" -> "jshort";
            case "i32" -> "jint";
            case "i64", "u32", "u64", "usize" -> "jlong";
            case "f32" -> "jfloat";
            case "f64" -> "jdouble";
            case "string" -> "jstring";
            case "bytes" -> "jbyteArray";
            case "opaque" -> "jlong";
            case "enum" -> "jint";
            case "buffer", "out_buffer" -> "jintArray";
            case "i64Array" -> "jlongArray";
            case "stringArray" -> "jobjectArray";
            default -> "jobject";
        };
    }

    private static String jniReturnType(TypeRef type) { return jniReturnType(type, ""); }

    private static String jniReturnType(TypeRef type, String functionName) {
        if (type.kind().equals("void")) return "void";
        if (type.kind().equals("opaque") && "void".equals(type.name())) {
            return functionName.startsWith("nb_tokenizer_encode") ? "jlong" : "void";
        }
        return jniType(type);
    }

    private static String jniDescriptor(TypeRef type) {
        return switch (type.kind()) {
            case "bool" -> "Z";
            case "i8" -> "B";
            case "i16" -> "S";
            case "i32" -> "I";
            case "i64", "u32", "u64", "usize" -> "J";
            case "f32" -> "F";
            case "f64" -> "D";
            case "string" -> "Ljava/lang/String;";
            case "bytes" -> "[B";
            case "opaque" -> "J";
            case "enum" -> "I";
            case "i64Array" -> "[J";
            case "stringArray" -> "[Ljava/lang/String;";
            case "buffer", "out_buffer" -> "[I";
            default -> "L" + type.name() + ";";
        };
    }

    private String functionName;

    private String toNativeValue(TypeRef type, String variable) {
        return toNativeValue(type, variable, true);
    }

    private String toNativeValue(TypeRef type, String variable, boolean mapNames) {
        return switch (type.kind()) {
            case "opaque" -> {
                String name = type.name();
                if (name == null || name.isEmpty() || name.contains("::") || name.contains("<") || name.equals("void *")) yield "nullptr";
                if (name.endsWith("Wrapper") && !name.equals("NbModel")) {
                    String wrapperType = name.startsWith("Nb") ? name : "Nb" + name;
                    yield "reinterpret_cast<" + wrapperType + "*>(" + variable + ")";
                }
                if (!mapNames && name.equals("void")) {
                    if (functionName != null && functionName.startsWith("nb_tokenizer_")
                            && !functionName.equals("nb_tokenizer_freeBatch")
                            && !functionName.equals("nb_tokenizer_encodePacked")) {
                        yield "reinterpret_cast<NbTokenizer*>(" + variable + ")";
                    }
                    yield "reinterpret_cast<void*>(" + variable + ")";
                }
                if (name.equals("normalizer") || name.equals("preTokenizer")
                        || name.equals("postProcessor") || name.equals("decoder")
                        || name.equals("addedVocabulary") || name.equals("trunc") || name.equals("padding")) {
                    yield "reinterpret_cast<const void*>(" + variable + ")";
                }
                if (name.equals("params") || name.equals("NbParams")) {
                    yield "reinterpret_cast<NbFromPretrainedParameters*>(" + variable + ")";
                }
                if (name.matches("[a-z_]+") && !typesByName.containsKey(name)
                        && !name.equals("postProc") && !name.equals("limit") && !name.equals("max_token_length")
                        && !name.equals("padding") && !name.equals("trunc")) {
                    String wrapper = switch (name) {
                        case "model" -> "NbModel";
                        case "decoder" -> "NbDecoder";
                        case "pre_tokenizer" -> "NbPreTokenizer";
                        case "post_processor" -> "NbPostProcessor";
                        case "addedvocabulary" -> "NbAddedVocabulary";
                        default -> "void";
                    };
                    yield "reinterpret_cast<" + wrapper + "*>(" + variable + ")";
                }
                if (name.endsWith("Wrapper") && !name.equals("NbModel")) {
                    String wrapperType = name.startsWith("Nb") ? name : "Nb" + name;
                    yield "reinterpret_cast<" + wrapperType + "*>(" + variable + ")";
                }
                if (name.equals("strip_accents") || name.equals("NbStripAccents")) {
                    yield "reinterpret_cast<NbStripAccents*>(" + variable + ")";
                }
                if (!mapNames && !typesByName.containsKey(name)
                        && (name.matches("[a-z_]+") || (name.startsWith("Nb") && name.length() > 2
                            && Character.isLowerCase(name.charAt(2))))) {
                    yield "reinterpret_cast<void*>(" + variable + ")";
                }
                if (name.equals("max_token_length") || name.equals("NbMaxTokenLength")
                        || name.equals("padding") || name.equals("NbPadding")
                        || name.equals("trunc") || name.equals("NbTrunc")) {
                    yield "reinterpret_cast<const void*>(" + variable + ")";
                }
                if (name.equals("max_token_length") || name.equals("NbMaxTokenLength")
                        || name.equals("padding") || name.equals("NbPadding")
                        || name.equals("trunc") || name.equals("NbTrunc")) {
                    yield "reinterpret_cast<const void*>(" + variable + ")";
                }
                if (name.equals("NbLimit")) {
                    yield "reinterpret_cast<const void*>(" + variable + ")";
                }
                if (name.startsWith("Nb") && !name.endsWith("*")) {
                    String declaredType = cType(type);
                    String nativeType = (declaredType == null || declaredType.isBlank()) ? name : declaredType;
                    String baseType = nativeType.replaceAll("^const_+", "").replaceAll("\\*+$", "");
                    boolean constParam = functionName != null && functionName.contains("_as");
                    yield "reinterpret_cast<" + (constParam ? "const " : "") + baseType + "*>(" + variable + ")";
                }
                if (name.startsWith("Nb") && !name.endsWith("*")) {
                    if (name.startsWith("Nb") && (name.contains("Normalizer") || name.contains("Trainer")
                            || name.contains("Model") || name.contains("Decoder")
                            || name.contains("PreTokenizer") || name.contains("PostProcessor"))) {
                        yield "reinterpret_cast<" + name + "*>(" + variable + ")";
                    }
                    String declared = null;
                    AbiModel.TypeDef direct = typesByName.get(name);
                    if (direct != null && !direct.cType().isBlank()) declared = direct.cType();
                    if (declared == null) {
                        for (AbiModel.TypeDef candidate : typesByName.values()) {
                            if (candidate.cType().equals(name)) { declared = name; break; }
                        }
                    }
                    if (declared != null && !declared.isBlank() && !declared.equals("void*")) {
                        yield "reinterpret_cast<" + declared + "*>(" + variable + ")";
                    }
                    if (name.contains("Tokenizer")) {
                        yield "reinterpret_cast<NbTokenizer*>(" + variable + ")";
                    }
                }
                if (!mapNames) {
                    String rawType = name;
                    if (rawType.equals("handle") || rawType.equals("void") || rawType.equals("NbEncodingBatch")) {
                        rawType = "void";
                    } else if (rawType.startsWith("Nb")) {
                        String declared = cType(type);
                        if (declared == null || declared.isBlank() || declared.equals("void*")) {
                            for (AbiModel.TypeDef candidate : typesByName.values()) {
                                if (candidate.cType().equals(rawType)) { declared = rawType; break; }
                            }
                        }
                        rawType = declared == null || declared.isBlank() ? rawType : declared.replaceAll("\\*+$", "");
                    }
                    yield "reinterpret_cast<" + rawType.replaceAll("^const_+", "").replaceAll("\\*+$", "") + "*>(" + variable + ")";
                }
                if ("NbTrainer".equals(name)) yield "reinterpret_cast<NbTrainerWrapper*>(" + variable + ")";
                if ("TrainerWrapper".equals(name)) yield "reinterpret_cast<NbTrainerWrapper*>(" + variable + ")";
                if ("Normalizer".equals(name)) yield "reinterpret_cast<NbNormalizerWrapper*>(" + variable + ")";
                if ("PreTokenizer".equals(name)) yield "reinterpret_cast<NbPreTokenizerWrapper*>(" + variable + ")";
                if ("PostProcessor".equals(name)) yield "reinterpret_cast<NbPostProcessorWrapper*>(" + variable + ")";
                if ("Decoder".equals(name)) yield "reinterpret_cast<NbDecoderWrapper*>(" + variable + ")";
                if ("Model".equals(name)) yield "reinterpret_cast<NbModelWrapper*>(" + variable + ")";
                String cName = cType(type);
                if (cName == null || cName.isBlank() || cName.equals("handle*")) cName = "void";
                if (type.name() != null && type.name().startsWith("Nb")) cName = type.name() + "*";
                else for (AbiModel.TypeDef candidate : typesByName.values()) {
                    String candidateType = candidate.cType();
                    if (candidateType != null && candidateType.equals(name) && !candidateType.isBlank()) {
                        cName = candidateType + "*";
                        break;
                    }
                }
                if (cName.endsWith("*")) yield "reinterpret_cast<" + cName + ">(" + variable + ")";
                if (cName.endsWith("*")) yield "reinterpret_cast<" + cName + ">(" + variable + ")";
                yield "reinterpret_cast<" + cName + "*>(" + variable + ")";
            }
            case "string" -> "(" + variable + " == nullptr ? nullptr : env->GetStringUTFChars(" + variable + ", nullptr))";
            case "bytes" -> {
                if (functionName != null && functionName.equals("nb_tokenizer_encodePacked") && variable.equals("packed")) {
                    yield "packed_bytes == nullptr ? nullptr : reinterpret_cast<const char*>(packed_bytes)";
                }
                yield "nullptr";
            }
            case "buffer" -> "reinterpret_cast<uint32_t*>(" + variable + "_elements)";
            case "i64Array" -> variable + "_elements";
            case "stringArray" -> variable + "_chars.data()";
            case "out_buffer" -> "&" + variable + "_value";
            default -> "static_cast<" + cType(type) + ">(" + variable + ")";
        };
    }

    private static String toJavaValue(String expression, TypeRef type, String countExpression) {
        return switch (type.kind()) {
            case "bool" -> expression + " ? JNI_TRUE : JNI_FALSE";
            case "opaque" -> "reinterpret_cast<jlong>(" + expression + ")";
            case "buffer" -> "nb_u32_array(env, " + expression + ", " + countExpression + ")";
            default -> expression;
        };
    }

    private String cType(TypeRef type) {
        if (type.kind().equals("opaque")) {
            String sanitized = type.name() == null ? "" : type.name().replaceAll("^const_+", "");
            if (!sanitized.isEmpty()) {
                AbiModel.TypeRef resolved = new AbiModel.TypeRef("opaque", sanitized);
                AbiModel.TypeDef direct = typesByName.get(sanitized);
                if (direct != null && !direct.cType().isBlank()) {
                    return direct.cType().endsWith("*") ? direct.cType() : direct.cType() + "*";
                }
                if (typesByName.containsKey(sanitized)) return cType(resolved);
            }
            AbiModel.TypeDef direct = typesByName.get(type.name());
            if (direct != null && !direct.cType().isBlank()) {
                return direct.cType().endsWith("*") ? direct.cType() : direct.cType() + "*";
            }
        }
        AbiModel.TypeDef definition = typesByName.get(type.name());
        // An opaque ABI type names a struct: its C spelling is always a pointer.
        if (type.kind().equals("opaque") && definition != null && !definition.cType().isBlank()) {
            return definition.cType() + "*";
        }
        if (definition != null && !definition.cType().isBlank()) return definition.cType();
        return switch (type.kind()) {
            case "bool" -> "bool";
            case "i8" -> "int8_t";
            case "i16" -> "int16_t";
            case "i32" -> "int32_t";
            case "i64" -> "int64_t";
            case "u64" -> "uint64_t";
            case "u32" -> "uint32_t";
            case "u16" -> "uint16_t";
            case "u8" -> "uint8_t";
            case "usize" -> "size_t";
            case "f32" -> "float";
            case "f64" -> "double";
            case "enum" -> "int";
            case "bytes" -> "const char *";
            case "opaque" -> type.name() + "*";
            default -> type.name();
        };
    }

    private static String jniZero(TypeRef type) { return jniZero(type, ""); }

    private static String jniZero(TypeRef type, String functionName) {
        if (type.kind().equals("opaque") && "void".equals(type.name())) {
            return functionName.startsWith("nb_tokenizer_encode") ? "0" : "";
        }
        return switch (type.kind()) {
            case "void" -> "";
            case "bool" -> "JNI_FALSE";
            case "f32" -> "0.0f";
            case "f64" -> "0.0";
            default -> "0";
        };
    }

    private static void license(StringBuilder out) {
        out.append("// Generated by hf-tokenizer-jni. Do not edit.\n");
    }

    private static void doc(StringBuilder out, String message) {
        out.append("/** ").append(message).append(" */\n");
    }

    private static Path write(Path path, String content) throws IOException {
        Files.createDirectories(path.getParent());
        Files.writeString(path, content, StandardCharsets.UTF_8);
        return path;
    }

    /**
     * Builds a JNI symbol name. The JVM mangles `_` to `_1`, `;` to `_2` and
     * `[` to `_3` inside the class and method parts, so a native method such as
     * {@code nb_bpe_decoder_new} is exported as {@code ..._nb_1bpe_1decoder_1new}.
     */
    private static String jniSymbol(AbiModel model, String nativeClass, String member) {
        return "Java_" + mangleJni(model.javaPackage().replace('.', '/'))
                + "_" + mangleJni(nativeClass) + "_" + mangleJni(member);
    }

    private static String mangleJni(String value) {
        StringBuilder out = new StringBuilder();
        for (char c : value.toCharArray()) {
            switch (c) {
                case '/' -> out.append('_');
                case '_' -> out.append("_1");
                case ';' -> out.append("_2");
                case '[' -> out.append("_3");
                default -> out.append(c);
            }
        }
        return out.toString();
    }

    private static String upper(String value) {
        if (value.isEmpty()) return value;
        return Character.toUpperCase(value.charAt(0)) + value.substring(1);
    }
}
