package ai.huggingface.bindings.gen;

import java.io.IOException;
import java.io.Reader;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import com.google.gson.Gson;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;

/** JavaCPP-style IR: one ABI description feeds Java, Scala and native glue generators. */
public final class AbiModel {
    private final int schemaVersion;
    private final String library;
    private final String javaPackage;
    private final String nativeLibrary;
    private final List<TypeDef> types;
    private final List<FunctionDef> functions;

    public AbiModel(int schemaVersion, String library, String javaPackage, String nativeLibrary,
                    List<TypeDef> types, List<FunctionDef> functions) {
        this.schemaVersion = schemaVersion;
        this.library = library;
        this.javaPackage = javaPackage;
        this.nativeLibrary = nativeLibrary;
        this.types = List.copyOf(types);
        this.functions = List.copyOf(functions);
    }

    public int schemaVersion() { return schemaVersion; }
    public String library() { return library; }
    public String javaPackage() { return javaPackage; }
    public String nativeLibrary() { return nativeLibrary; }
    public List<TypeDef> types() { return types; }
    public List<FunctionDef> functions() { return functions; }

    public static AbiModel read(Path path) throws IOException {
        try (Reader reader = Files.newBufferedReader(path)) {
            JsonObject root = new Gson().fromJson(reader, JsonObject.class);
            if (root == null) throw new IOException("Empty ABI JSON: " + path);
            int version = root.get("schemaVersion").getAsInt();
            if (version != 1) throw new IOException("Unsupported schemaVersion: " + version);
            String library = text(root, "library");
            String javaPackage = text(root, "javaPackage");
            String nativeLibrary = root.has("nativeLibrary") ? text(root, "nativeLibrary") : library;
            List<TypeDef> types = new ArrayList<>();
            JsonElement typesElement = root.get("types");
            if (typesElement != null && typesElement.isJsonArray()) {
                for (JsonElement element : typesElement.getAsJsonArray()) {
                    JsonObject type = element.getAsJsonObject();
                    String kind = text(type, "kind");
                    switch (kind) {
                        case "opaque" -> {
                            String deleteFunction = type.has("delete") ? text(type, "delete") : "";
                            List<MethodDef> methods = new ArrayList<>();
                            if (type.has("methods")) {
                                for (JsonElement me : type.getAsJsonArray("methods")) {
                                    JsonObject m = me.getAsJsonObject();
                                    List<ParameterDef> mps = new ArrayList<>();
                                    java.util.Set<String> consumedTypes = new java.util.HashSet<>();
                                    if (m.has("consumedParams")) for (JsonElement ce : m.getAsJsonArray("consumedParams")) if (!ce.getAsString().equals("self")) consumedTypes.add(ce.getAsString());
                                    if (m.has("parameters")) {
                                        for (JsonElement pe : m.getAsJsonArray("parameters")) {
                                            JsonObject p = pe.getAsJsonObject();
                                            JsonObject pType = p.has("type") && p.get("type").isJsonObject()
                                                    ? p.getAsJsonObject("type") : p;
                                            TypeRef paramType = TypeRef.parse(pType);
                                            String abiName = text(p, "name");
                                            String javaName = p.has("cName") ? text(p, "cName") : abiName;
                                            boolean consumed = (p.has("consumed") && p.get("consumed").getAsBoolean())
                                                    || (paramType.kind().equals("opaque") && (consumedTypes.contains(javaName) || consumedTypes.contains(paramType.name()) || consumedTypes.contains(abiName) || (consumedTypes.size() == 1 && mps.isEmpty())))
                                                    || consumedTypes.contains("self");
                                            mps.add(new ParameterDef(javaName, paramType, p.has("doc") ? text(p, "doc") : "", consumed));
                                        }
                                    }
                                    JsonObject ret = m.has("return") ? m.getAsJsonObject("return") : new JsonObject();
                                    if (!ret.has("type")) ret.addProperty("type", "void");
                                    if (m.has("consumedParams")) for (JsonElement ce : m.getAsJsonArray("consumedParams")) if (ce.getAsString().equals("self")) mps.add(new ParameterDef("self", TypeRef.selfHandle(text(m, "name")), "", true));
                                    methods.add(new MethodDef(text(m, "name"), text(m, "cFunction"),
                                            TypeRef.parse(ret), mps,
                                            m.has("static") && m.get("static").getAsBoolean(),
                                            m.has("buffer") ? text(m, "buffer") : "",
                                            m.has("doc") ? text(m, "doc") : "",
                                            m.has("trait") ? text(m, "trait") : "",
                                            m.has("visibility") ? text(m, "visibility") : "public",
                                            m.has("surfaceOnly") && m.get("surfaceOnly").getAsBoolean()));
                                }
                            }
                            List<String> traits = new ArrayList<>();
                            if (type.has("traits") && type.getAsJsonArray("traits") != null) {
                                for (JsonElement te : type.getAsJsonArray("traits")) traits.add(te.getAsString());
                            }
                            String superClass = type.has("superClass") ? text(type, "superClass") : "";
                            types.add(TypeDef.opaque(text(type, "name"), text(type, "cType"), deleteFunction, methods, traits, superClass));
                        }
                        case "enum" -> {
                            List<EnumValue> values = new ArrayList<>();
                            for (JsonElement ve : type.getAsJsonArray("values")) {
                                JsonObject value = ve.getAsJsonObject();
                                values.add(new EnumValue(text(value, "name"), value.get("value").getAsInt()));
                            }
                            types.add(TypeDef.enumType(text(type, "name"), text(type, "cType"), values));
                        }
                        case "trait" -> {
                            List<MethodDef> traitMethods = new ArrayList<>();
                            if (type.has("methods")) {
                                for (JsonElement me : type.getAsJsonArray("methods")) {
                                    JsonObject m = me.getAsJsonObject();
                                    List<ParameterDef> traitParams = new ArrayList<>();
                                    JsonElement parameterElements = m.get("parameters");
                                    if (parameterElements != null && parameterElements.isJsonArray()) {
                                        for (JsonElement pe : parameterElements.getAsJsonArray()) {
                                            JsonObject p = pe.getAsJsonObject();
                                            String parameterName = p.has("cName") ? text(p, "cName") : text(p, "name");
                                            JsonObject typeObject = p.has("type") && p.get("type").isJsonObject()
                                                    ? p.getAsJsonObject("type") : p;
                                            traitParams.add(new ParameterDef(parameterName, TypeRef.parse(typeObject),
                                                    p.has("doc") ? text(p, "doc") : "", false));
                                        }
                                    }
                                    JsonObject traitReturn = m.has("return") ? m.getAsJsonObject("return") : new JsonObject();
                                    if (!traitReturn.has("type")) traitReturn.addProperty("type", "void");
                                    traitMethods.add(new MethodDef(text(m, "name"), text(m, "cFunction"),
                                            TypeRef.parse(traitReturn), traitParams, false, "", "",
                                            text(m, "trait"), "public", false));
                                }
                            }
                            types.add(TypeDef.trait(text(type, "name"), text(type, "cType"), traitMethods));
                        }
                        case "record" -> {
                            List<FieldDef> fields = new ArrayList<>();
                            for (JsonElement fe : type.getAsJsonArray("fields")) {
                                JsonObject field = fe.getAsJsonObject();
                                fields.add(new FieldDef(text(field, "name"), TypeRef.parse(field)));
                            }
                            types.add(TypeDef.record(text(type, "name"), text(type, "cType"), fields));
                        }
                        default -> throw new IOException("Unsupported type kind: " + kind);
                    }
                }
            }
            List<FunctionDef> functions = new ArrayList<>();
            for (JsonElement element : root.getAsJsonArray("functions")) {
                JsonObject fn = element.getAsJsonObject();
                List<ParameterDef> parameters = new ArrayList<>();
                JsonElement parametersElement = fn.get("parameters");
                if (parametersElement != null && parametersElement.isJsonArray()) {
                    for (JsonElement pe : parametersElement.getAsJsonArray()) {
                        JsonObject parameter = pe.getAsJsonObject();
                        String parameterName = parameter.has("cName") ? text(parameter, "cName") : text(parameter, "name");
                        JsonElement typeElement = parameter.get("type");
                        JsonObject parameterType;
                        if (typeElement != null && typeElement.isJsonObject()) {
                            parameterType = typeElement.getAsJsonObject();
                        } else {
                            parameterType = new JsonObject();
                            if (typeElement != null) parameterType.add("type", typeElement);
                        }
                        TypeRef parameterRef = TypeRef.parse(parameterType);
                        if (parameter.has("nameType") && parameterRef.name().isEmpty()) {
                            parameterRef = new TypeRef(parameterRef.kind(), text(parameter, "nameType"));
                        }
                        if (parameterRef.kind().equals("opaque") && parameterRef.name().isEmpty()) {
                            parameterRef = new TypeRef("opaque", parameterName);
                        }
                        parameters.add(new ParameterDef(
                                parameterName,
                                parameterRef,
                                parameter.has("doc") ? text(parameter, "doc") : "", false));
                    }
                }
                JsonObject returnObject = fn.has("return") ? fn.getAsJsonObject("return") : new JsonObject();
                if (!returnObject.has("type")) returnObject.addProperty("type", "void");
                functions.add(new FunctionDef(
                        text(fn, "name"),
                        text(fn, "cName"),
                        TypeRef.parse(returnObject),
                        parameters,
                        fn.has("doc") ? text(fn, "doc") : ""));
            }
            return new AbiModel(version, library, javaPackage, nativeLibrary, types, functions);
        }
    }

    private static String text(JsonObject object, String key) throws IOException {
        JsonElement value = object.get(key);
        if (value == null || !value.isJsonPrimitive()) throw new IOException("Missing or invalid string field: " + key);
        return value.getAsString();
    }

    public record TypeDef(String kind, String name, String cType, List<EnumValue> values, List<FieldDef> fields,
                          String deleteFunction, List<MethodDef> methods, List<String> traits, String superClass) {
        public static TypeDef opaque(String name, String cType) {
            return new TypeDef("opaque", name, cType, List.of(), List.of(), "", List.of(), List.of(), "");
        }
        public static TypeDef opaque(String name, String cType, String deleteFunction, List<MethodDef> methods) {
            return new TypeDef("opaque", name, cType, List.of(), List.of(), deleteFunction, List.copyOf(methods), List.of(), "");
        }
        public static TypeDef opaque(String name, String cType, String deleteFunction, List<MethodDef> methods,
                                     List<String> traits, String superClass) {
            return new TypeDef("opaque", name, cType, List.of(), List.of(), deleteFunction,
                    List.copyOf(methods), List.copyOf(traits), superClass == null ? "" : superClass);
        }
        public static TypeDef enumType(String name, String cType, List<EnumValue> values) {
            return new TypeDef("enum", name, cType, List.copyOf(values), List.of(), "", List.of(), List.of(), "");
        }
        public static TypeDef trait(String name, String cType, List<MethodDef> methods) {
            return new TypeDef("trait", name, cType, List.of(), List.of(), "", List.copyOf(methods), List.of(), "");
        }
        public static TypeDef record(String name, String cType, List<FieldDef> fields) {
            return new TypeDef("record", name, cType, List.of(), List.copyOf(fields), "", List.of(), List.of(), "");
        }
    }

    public record EnumValue(String name, int value) {}
    public record FieldDef(String name, TypeRef type) {}
    public record ParameterDef(String name, TypeRef type, String doc, boolean consumed) {}

    /** One method on a generated Java class. Static methods are factories, instance methods take the handle. */
    public record MethodDef(String name, String cFunction, TypeRef returnType, List<ParameterDef> parameters,
                            boolean isStatic, String buffer, String doc, String trait, String visibility,
                            boolean surfaceOnly) {
        public static MethodDef of(String name, String cFunction, TypeRef returnType,
                                   List<ParameterDef> parameters, boolean isStatic) {
            return new MethodDef(name, cFunction, returnType, List.copyOf(parameters), isStatic, "", "", "", "public", false);
        }
    }

    public record FunctionDef(String name, String cName, TypeRef returnType,
                              List<ParameterDef> parameters, String doc) {}

    public record TypeRef(String kind, String name) {
        /** A synthetic opaque reference to an ABI type, used for `self` handles. */
        public static TypeRef selfHandle(String typeName) {
            return new TypeRef("opaque", typeName);
        }

        public static TypeRef parse(JsonObject object) throws IOException {
            if (object.has("type") && object.get("type").isJsonObject()) object = object.getAsJsonObject("type");
            String kind = text(object, "type");
            String name = "";
            if (kind.equals("opaque") || kind.equals("enum") || kind.equals("record")) {
                // Header-derived ABI entries only carry cName on opaque handles.
                if (object.has("name") && object.get("name").isJsonPrimitive()) name = text(object, "name");
                else if (object.has("cName") && object.get("cName").isJsonPrimitive()) name = text(object, "cName");
            }
            if (name == null) name = "";
            return new TypeRef(kind, name);
        }
    }
}
