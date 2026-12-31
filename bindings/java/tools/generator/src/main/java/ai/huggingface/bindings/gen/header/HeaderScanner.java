package ai.huggingface.bindings.gen.header;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import com.google.gson.GsonBuilder;
import com.google.gson.JsonArray;
import com.google.gson.JsonObject;

import ai.huggingface.bindings.gen.AbiModel;

/** Lightweight C ABI scanner for constrained headers emitted by C, Go and Rust builds. */
public final class HeaderScanner {
    private static final Pattern ENUM = Pattern.compile(
            "typedef\\s+enum\\s*(?:\\w+\\s*)?\\{([^}]*)\\}\\s*(\\w+)\\s*;", Pattern.DOTALL);
    private static final Pattern ENUM_VALUE = Pattern.compile("(\\w+)\\s*(?:=\\s*(-?\\d+))?");
    private static final Pattern STRUCT_NAMED = Pattern.compile(
            "typedef\\s+struct\\s+(\\w+)\\s*\\{([^}]*)\\}\\s*(\\w+)\\s*;", Pattern.DOTALL);
    private static final Pattern STRUCT_ANON = Pattern.compile(
            "typedef\\s+struct\\s*\\{([^}]*)\\}\\s*(\\w+)\\s*;", Pattern.DOTALL);
    private static final Pattern OPAQUE1 = Pattern.compile("typedef\\s+struct\\s+(\\w+)\\s*;");
    private static final Pattern OPAQUE2 = Pattern.compile("typedef\\s+struct\\s+(\\w+)\\s+(\\w+)\\s*;");
    private static final Pattern FUNCTION = Pattern.compile(
            "^\\s*([\\w\\s*]*?)\\s*(\\w+)\\s*\\(([^;{}]*)\\)\\s*;", Pattern.MULTILINE);

    public AbiModel scan(Path header, String library, String javaPackage, String nativeLibrary) throws IOException {
        String source = stripComments(Files.readString(header, StandardCharsets.UTF_8));
        List<AbiModel.TypeDef> types = new ArrayList<>();
        Map<String, AbiModel.TypeDef> byCType = new LinkedHashMap<>();

        Matcher enums = ENUM.matcher(source);
        while (enums.find()) {
            List<AbiModel.EnumValue> values = new ArrayList<>();
            Matcher valueMatcher = ENUM_VALUE.matcher(enums.group(1));
            int fallback = 0;
            while (valueMatcher.find()) {
                String value = valueMatcher.group(2);
                values.add(new AbiModel.EnumValue(valueMatcher.group(1),
                        value == null ? fallback++ : Integer.parseInt(value)));
            }
            String cType = enums.group(2);
            AbiModel.TypeDef type = AbiModel.TypeDef.enumType(typeName(cType), cType, values);
            addType(types, byCType, type, cType);
        }

        Matcher namedStructs = STRUCT_NAMED.matcher(source);
        while (namedStructs.find()) {
            AbiModel.TypeDef type = record(typeName(namedStructs.group(3)), namedStructs.group(3), namedStructs.group(2));
            addType(types, byCType, type, namedStructs.group(3));
        }
        Matcher anonStructs = STRUCT_ANON.matcher(source);
        while (anonStructs.find()) {
            AbiModel.TypeDef type = record(typeName(anonStructs.group(2)), anonStructs.group(2), anonStructs.group(1));
            addType(types, byCType, type, anonStructs.group(2));
        }
        Matcher opaque1 = OPAQUE1.matcher(source);
        while (opaque1.find()) {
            String cType = opaque1.group(1);
            addType(types, byCType, AbiModel.TypeDef.opaque(typeName(cType), cType + "*"), cType);
            byCType.put(cType + "*", byCType.get(cType));
        }
        Matcher opaque2 = OPAQUE2.matcher(source);
        while (opaque2.find()) {
            String cType = opaque2.group(2);
            addType(types, byCType, AbiModel.TypeDef.opaque(typeName(cType), cType + "*"), cType);
            byCType.put(cType + "*", byCType.get(cType));
        }

        List<AbiModel.FunctionDef> functions = new ArrayList<>();
        Matcher functionMatcher = FUNCTION.matcher(source);
        while (functionMatcher.find()) {
            String rawType = functionMatcher.group(1).replaceAll("\\s+", " ").trim();
            if (rawType.isEmpty()) rawType = "void";
            String cName = functionMatcher.group(2);
            List<AbiModel.ParameterDef> params = new ArrayList<>();
            String parameterText = functionMatcher.group(3).trim();
            if (!parameterText.isEmpty() && !parameterText.equals("void")) {
                for (String declaration : parameterText.split(",")) {
                    String trimmed = declaration.trim();
                    int split = Math.max(trimmed.lastIndexOf(' '), trimmed.lastIndexOf('*'));
                    if (split < 1) continue;
                    String parameterName = trimmed.substring(split + 1).trim();
                    String cTypeName = trimmed.substring(0, split + 1).trim();
                    if (cTypeName.equals("const char *") || cTypeName.equals("const char*")) cTypeName = "const char*";
                    while (parameterName.startsWith("*")) {
                        cTypeName += "*";
                        parameterName = parameterName.substring(1).trim();
                    }
                    AbiModel.TypeRef ref = typeRef(cTypeName, byCType, types);
                    params.add(new AbiModel.ParameterDef(snakeToLowerCamel(parameterName), ref, "", false));
                }
            }
            functions.add(new AbiModel.FunctionDef(snakeToLowerCamel(cName), cName,
                    typeRef(rawType, byCType, types), params, ""));
        }
        // Map each generated delete function to its opaque handle for close().
        for (AbiModel.FunctionDef function : functions) {
            if (!function.cName().endsWith("_delete")) continue;
            String cType = function.cName().substring(3, function.cName().length() - 7);
            String name = null;
            for (AbiModel.TypeDef candidate : types) {
                if (candidate.kind().equals("opaque") && candidate.cType().replace(" ", "").equalsIgnoreCase("Nb" + cType + "*")) { name = candidate.name(); break; }
            }
            if (name == null) continue;
            for (AbiModel.TypeDef type : types) {
                if (type.kind().equals("opaque") && type.name().equals(name)) {
                    types.set(types.indexOf(type), AbiModel.TypeDef.opaque(type.name(), type.cType(), function.cName(), List.of()));
                    break;
                }
            }
        }
        return new AbiModel(1, library, javaPackage, nativeLibrary, types, functions);
    }

    private static void addType(List<AbiModel.TypeDef> types, Map<String, AbiModel.TypeDef> byCType,
                                AbiModel.TypeDef type, String cType) {
        if (byCType.containsKey(cType)) return;
        types.add(type);
        byCType.put(cType, type);
    }

    private static AbiModel.TypeDef record(String name, String cType, String body) {
        List<AbiModel.FieldDef> fields = new ArrayList<>();
        for (String declaration : body.split(";")) {
            String trimmed = declaration.trim();
            if (trimmed.isEmpty()) continue;
            String[] tokens = trimmed.split("\\s+");
            if (tokens.length < 2) continue;
            AbiModel.TypeRef type = mapPrimitive(tokens[tokens.length - 2]);
            if (type.kind().equals("unsupported")) continue;
            fields.add(new AbiModel.FieldDef(snakeToLowerCamel(tokens[tokens.length - 1]), type));
        }
        return AbiModel.TypeDef.record(name, cType, fields);
    }

    private static AbiModel.TypeRef typeRef(String cType, Map<String, AbiModel.TypeDef> byCType,
                                            List<AbiModel.TypeDef> types) {
        if (cType == null) return new AbiModel.TypeRef("unsupported", "");
        // Canonicalize pointer spacing before primitive lookup. Without this,
        // `const char *` reaches the opaque fallback and becomes ConstcharHandle.
        String compact = cType.replaceAll("\\s+", " ").replace(" *", "*").trim();
        AbiModel.TypeRef primitive = mapPrimitive(compact);
        if (!primitive.kind().equals("unsupported")) return primitive;
        AbiModel.TypeDef known = byCType.get(cType);
        if (known != null) return new AbiModel.TypeRef(known.kind(), known.name());
        if (cType.startsWith("const ") && cType.trim().endsWith("*")) {
            String base = cType.trim().substring("const ".length(), cType.trim().length() - 1).trim();
            AbiModel.TypeDef baseKnown = byCType.get(base);
            if (baseKnown != null && baseKnown.kind().equals("opaque")) {
                return new AbiModel.TypeRef("opaque", baseKnown.name());
            }
        }
        String normalized = cType.replace("const ", "").replaceAll("\\s+", "");
        AbiModel.TypeDef normalizedKnown = byCType.get(normalized);
        if (normalizedKnown != null) return new AbiModel.TypeRef(normalizedKnown.kind(), normalizedKnown.name());
        AbiModel.TypeDef pointerKnown = byCType.get(normalized.endsWith("*") ? normalized : normalized + "*");
        if (pointerKnown != null) return new AbiModel.TypeRef(pointerKnown.kind(), pointerKnown.name());
        if (cType.endsWith("*")) {
            AbiModel.TypeRef trailingPrimitive = mapPrimitive(cType);
            if (!trailingPrimitive.kind().equals("unsupported")) return trailingPrimitive;
            String base = cType.substring(0, cType.length() - 1).trim();
            String handleName = typeName(base) + "Handle";
            String pointerCType = base + "*";
            AbiModel.TypeDef existing = byCType.get(pointerCType);
            if (existing == null) {
                existing = AbiModel.TypeDef.opaque(handleName, pointerCType);
                addType(types, byCType, existing, pointerCType);
            }
            return new AbiModel.TypeRef("opaque", existing.name());
        }
        AbiModel.TypeRef finalPrimitive = mapPrimitive(cType);
        if (!finalPrimitive.kind().equals("unsupported")) return finalPrimitive;
        return new AbiModel.TypeRef("record", typeName(cType));
    }

    public void writeJson(AbiModel model, Path output) throws IOException {
        JsonObject root = new JsonObject();
        root.addProperty("schemaVersion", model.schemaVersion());
        root.addProperty("library", model.library());
        root.addProperty("javaPackage", model.javaPackage());
        root.addProperty("nativeLibrary", model.nativeLibrary());
        JsonArray types = new JsonArray();
        for (AbiModel.TypeDef type : model.types()) {
            JsonObject item = new JsonObject();
            item.addProperty("kind", type.kind());
            item.addProperty("name", type.name());
            item.addProperty("cType", type.cType());
            if (type.kind().equals("enum")) {
                JsonArray values = new JsonArray();
                for (AbiModel.EnumValue value : type.values()) {
                    JsonObject entry = new JsonObject();
                    entry.addProperty("name", value.name());
                    entry.addProperty("value", value.value());
                    values.add(entry);
                }
                item.add("values", values);
            }
            if (type.kind().equals("record")) {
                JsonArray fields = new JsonArray();
                for (AbiModel.FieldDef field : type.fields()) {
                    JsonObject entry = typeRefJson(field.type()).deepCopy();
                    entry.addProperty("name", field.name());
                    fields.add(entry);
                }
                item.add("fields", fields);
            }
            types.add(item);
        }
        root.add("types", types);
        JsonArray functions = new JsonArray();
        for (AbiModel.FunctionDef function : model.functions()) {
            JsonObject item = new JsonObject();
            item.addProperty("name", function.name());
            item.addProperty("cName", function.cName());
            item.add("return", typeRefJson(function.returnType()));
            JsonArray parameters = new JsonArray();
            for (AbiModel.ParameterDef parameter : function.parameters()) {
                JsonObject entry = new JsonObject();
                entry.addProperty("type", parameter.type().kind());
                if (!parameter.type().name().isEmpty() && !parameter.type().kind().equals("opaque")) {
                    entry.addProperty("name", parameter.type().name());
                }
                entry.addProperty("cName", parameter.name());
                parameters.add(entry);
            }
            item.add("parameters", parameters);
            if (!function.doc().isEmpty()) item.addProperty("doc", function.doc());
            functions.add(item);
        }
        root.add("functions", functions);
        Files.createDirectories(output.getParent());
        Files.writeString(output, new GsonBuilder().setPrettyPrinting().create().toJson(root),
                StandardCharsets.UTF_8);
    }

    private static JsonObject typeRefJson(AbiModel.TypeRef type) {
        JsonObject json = new JsonObject();
        json.addProperty("type", type.kind());
        if (!type.name().isEmpty()) json.addProperty("name", type.name());
        return json;
    }

    private static AbiModel.TypeRef mapPrimitive(String cType) {
        return switch (cType) {
            case "void" -> new AbiModel.TypeRef("void", "");
            case "bool" -> new AbiModel.TypeRef("bool", "");
            case "int8_t", "signed char", "uint8_t", "unsigned char" -> new AbiModel.TypeRef("i8", "");
            case "int16_t", "short", "uint16_t", "unsigned short" -> new AbiModel.TypeRef("i16", "");
            case "int32_t", "int", "uint32_t", "unsigned int" -> new AbiModel.TypeRef("i32", "");
            case "int64_t", "long", "long long", "uint64_t", "unsigned long long" -> new AbiModel.TypeRef("i64", "");
            case "float" -> new AbiModel.TypeRef("f32", "");
            case "double" -> new AbiModel.TypeRef("f64", "");
            case "const char*", "char*", "constchar*", "const char",
                 "const void*", "void*" -> new AbiModel.TypeRef("string", "");
            default -> new AbiModel.TypeRef("unsupported", cType);
        };
    }

    private static String stripComments(String source) {
        return source.replaceAll("/\\*.*?\\*/", "").replaceAll("//[^\\n]*", "");
    }

    private static String typeName(String cType) {
        String cleaned = canonical(cType);
        return Character.toUpperCase(cleaned.charAt(0)) + cleaned.substring(1);
    }

    private static String canonical(String value) {
        String cleaned = value.replaceAll("[^A-Za-z0-9_]", "");
        return cleaned.isEmpty() ? "Unknown" : cleaned;
    }

    private static String snakeToLowerCamel(String value) {
        String canonical = canonical(value);
        StringBuilder out = new StringBuilder();
        boolean upperNext = false;
        for (char c : canonical.toCharArray()) {
            if (c == '_') { upperNext = true; continue; }
            if (upperNext) { out.append(Character.toUpperCase(c)); upperNext = false; }
            else out.append(Character.toLowerCase(c));
        }
        return out.toString();
    }
}
