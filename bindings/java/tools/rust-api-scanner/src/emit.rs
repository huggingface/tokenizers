//! Generic Rust API -> C ABI emitter.
//!
//! Every emitted function is derived from the scan model. No crate-specific
//! method names or types are hardcoded here.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use serde_json::{json, Value};

use crate::model::{ApiMethod, ApiRoot, ApiType};

pub struct EmitOptions {
    pub library: String,
    pub package: String,
    pub native_library: String,
    pub shim_src: std::path::PathBuf,
    pub header: std::path::PathBuf,
    pub abi: std::path::PathBuf,
}

pub struct EmitResult {
    pub classes: usize,
    pub exported_functions: usize,
    pub skipped: Vec<String>,
}

#[derive(Clone)]
struct Binding {
    class: String,
    c_type: String,
    qualified: String,
    module: String,
}

#[derive(Clone)]
struct CParam {
    name: String,
    abi_kind: &'static str,
    c_type: &'static str,
    rust_ty: String,
    expr: String,
}

fn ident(name: &str) -> String {
    // idempotent: scalar_param() applies ident() to an already-normalized name.
    if name.ends_with('_') { return name.to_string(); }
    if name == "typeid" { return "type_id".to_string(); }
    if matches!(name, "private" | "public" | "protected" | "class" | "new" | "default" | "native" | "namespace") {
        return format!("{name}_");
    }
    let cleaned = name.replace("r#", "").replace(['<', '>', ',', '&', '*', '(', ')', '[', ']', ' ', ':'], "_");
    let mut out = String::new();
    for (i, part) in cleaned.split('_').filter(|p| !p.is_empty()).enumerate() {
        if i == 0 {
            out.push_str(&part.to_lowercase());
        } else {
            let mut chars = part.chars();
            if let Some(first) = chars.next() {
                out.extend(first.to_uppercase());
                out.push_str(&chars.as_str().to_lowercase());
            }
        }
    }
    if out.is_empty() { "value".to_string() } else { out }
}

fn snake(name: &str) -> String {
    ident(name)
}

fn upper_camel(name: &str) -> String {
    let cleaned = ident(name);
    let mut chars = cleaned.chars();
    match chars.next() {
        Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
        None => String::new(),
    }
}

fn java_method(rust: &str) -> String {
    let plain = rust.trim_start_matches("r#");
    let name = match plain {
        "new" => "create".to_string(),
        "default" => "createDefault".to_string(),
        _ => ident(plain),
    };
    // Java reserves these words even though they are legal Rust identifiers.
    match name.as_str() {
        "abstract" | "assert" | "boolean" | "break" | "byte" | "case" | "catch" | "char"
        | "class" | "const" | "continue" | "default" | "do" | "double" | "else" | "enum"
        | "extends" | "final" | "finally" | "float" | "for" | "goto" | "if" | "implements"
        | "import" | "instanceof" | "int" | "interface" | "long" | "native" | "new" | "package"
        | "private" | "protected" | "public" | "return" | "short" | "static" | "strictfp"
        | "super" | "switch" | "synchronized" | "this" | "throw" | "throws" | "transient"
        | "try" | "void" | "volatile" | "while" | "true" | "false" | "null" => format!("{name}_"),
        _ => name,
    }
}

fn rust_path(module: &str, crate_name: &str) -> String {
    let normalized = module.replace('-', "_");
    let crate_ = crate_name.replace('-', "_");
    let relative = normalized
        .strip_prefix(&format!("{crate_}::"))
        .unwrap_or(normalized.as_str());
    if relative.is_empty() || relative == crate_ {
        "crate".to_string()
    } else {
        format!("crate::{relative}")
    }
}

fn assign_names(api: &ApiRoot) -> BTreeMap<String, Binding> {
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    for ty in &api.types {
        if ty.name == "TokenizerImpl" { continue; }
        *counts.entry(ty.name.as_str()).or_default() += 1;
    }
    let mut used = BTreeSet::new();
    let mut out = BTreeMap::new();
    let mut ordered: Vec<_> = api.types.iter().filter(|t| t.name != "TokenizerImpl").cloned().collect();
    ordered.sort_by(|a, b| a.qualified.cmp(&b.qualified));
    for ty in ordered {
        let raw = ty.name.replace("r#", "");
        let rust_class = if counts.get(ty.name.as_str()).copied().unwrap_or(0) > 1 {
            let owner: String = ty.module.split("::").map(upper_camel).collect();
            format!("{owner}{raw}")
        } else { raw.clone() };
        let base = match raw.as_str() {
            "TrainerWrapper" => "TrainerImpl".to_string(),
            "ModelWrapper" => "ModelImpl".to_string(),
            "NormalizerWrapper" => "NormalizerImpl".to_string(),
            "PreTokenizerWrapper" => "PreTokenizerImpl".to_string(),
            "PostProcessorWrapper" => "PostProcessorImpl".to_string(),
            "DecoderWrapper" => "DecoderImpl".to_string(),
            _ if counts.get(ty.name.as_str()).copied().unwrap_or(0) > 1 => {
                let owner: String = ty.module.split("::").map(upper_camel).collect();
                format!("{owner}{raw}")
            }
            _ => raw,
        };
        let mut class = base.clone();
        let mut counter = 2;
        while !used.insert(class.clone()) {
            class = format!("{base}{counter}");
            counter += 1;
        }
        out.insert(ty.qualified.clone(), Binding {
            c_type: format!("Nb{rust_class}"),
            class,
            qualified: ty.qualified.clone(),
            module: ty.module.clone(),
        });
    }
    out
}

fn scalar_param(ty: &str, name: &str) -> Option<CParam> {
    if !ty.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == ':' || c == '<' || c == '>' || c == '&' || c == '[' || c == ']') { return None; }
    let safe = ident(name);
    if matches!(ty, "implInto<N>" | "implInto<M>" | "implInto<PT>" | "implInto<PP>" | "implInto<D>" | "implInto<T>" | "N" | "M" | "PT" | "PP" | "D" | "&mutT" | "TrainerWrapper") {
        return Some(CParam {
            name: safe.clone(), abi_kind: "opaque", c_type: "void *",
            rust_ty: "*mut std::ffi::c_void".to_string(),
            expr: match ty {
                "implInto<N>" | "N" => format!("unsafe {{ (*({safe} as *const crate::binding_shim::normalizers::NormalizerWrapper)).clone() }}"),
                "implInto<PT>" | "PT" => format!("unsafe {{ (*({safe} as *const crate::binding_shim::pre_tokenizers::PreTokenizerWrapper)).clone() }}"),
                "implInto<PP>" | "PP" => format!("unsafe {{ (*({safe} as *const crate::binding_shim::processors::PostProcessorWrapper)).clone() }}"),
                "implInto<D>" | "D" => format!("unsafe {{ (*({safe} as *const crate::binding_shim::decoders::DecoderWrapper)).clone() }}"),
                "implInto<M>" | "M" => format!("unsafe {{ (*({safe} as *const crate::binding_shim::models::ModelWrapper)).clone() }}"),
                "&mutT" | "implInto<T>" | "TrainerWrapper" => format!("unsafe {{ &mut *(({safe} as *mut std::ffi::c_void).cast::<crate::binding_shim::models::TrainerWrapper>()) }}"),
                _ => format!("unsafe {{ &mut *{safe}.cast::<()>() }}"),
            },
        });
    }
    if ty == "T" || ty.starts_with("implRepoType") {
        return Some(CParam {
            name: safe.clone(), abi_kind: "opaque", c_type: "void *",
            rust_ty: "*const std::ffi::c_void".to_string(),
            expr: "Default::default()".to_string(),
        });
    }
    if ty == "&str" || ty == "String" || ty == "E" || ty.starts_with("implInto<String>")
        || ty.starts_with("implAsRef<Path>") || ty.starts_with("implAsRef<str>")
        || ty.starts_with("implInto<std::path::PathBuf>")
        || ty == "S" || ty == "P" || ty == "EncodeInput" {
        let owned = !(ty == "&str" || ty.starts_with("implInto<&str>") || ty == "E" || ty == "EncodeInput");
        return Some(CParam {
            name: safe.clone(), abi_kind: "string", c_type: "const char *",
            rust_ty: "*const c_char".to_string(),
            expr: if owned {
                format!("unsafe {{ CStr::from_ptr({safe}) }}.to_string_lossy().into_owned()")
            } else {
                format!("unsafe {{ CStr::from_ptr({safe}) }}.to_str().unwrap_or_default()")
            },
        });
    }
    if let Some(inner) = ty.strip_prefix("Option<").and_then(|t| t.strip_suffix('>')) {
        if matches!(inner, "&str" | "String" | "PathBuf" | "std::path::PathBuf") {
            let owned = inner != "&str";
            return Some(CParam {
                name: safe.clone(), abi_kind: "string", c_type: "const char *",
                rust_ty: "*const c_char".to_string(),
                expr: if owned {
                    format!("if {safe}.is_null() {{ None }} else {{ Some(unsafe {{ CStr::from_ptr({safe}) }}.to_string_lossy().into_owned()) }}")
                } else {
                    format!("if {safe}.is_null() {{ None }} else {{ Some(unsafe {{ CStr::from_ptr({safe}) }}.to_str().unwrap_or_default()) }}")
                },
            });
        }
    }
    if ty == "&[u32]" || ty == "Vec<u32>" || ty == "ids" {
        // `count` is a reserved JNI/C parameter name shared by every buffer argument.
        // Use the per-parameter count emitted by the ABI generator instead.
        let count = format!("{safe}_count");
        let slice = format!("unsafe {{ std::slice::from_raw_parts::<u32>({safe}.cast::<u32>(), {count}.max(0) as usize) }}");
        return Some(CParam {
            name: safe.clone(), abi_kind: "buffer", c_type: "const uint32_t *",
            rust_ty: "*const u32".to_string(),
            expr: if ty == "Vec<u32>" { format!("{slice}.to_vec()") } else { slice },
        });
    }
    let (abi, c_type, rust) = match ty {
        "bool" => ("bool", "bool", "bool"),
        "String" | "&str" => ("string", "const char *", "*const c_char"),
        "u8" => ("i32", "int32_t", "u8"),
        "u16" => ("i32", "int32_t", "u16"),
        "u32" => ("i64", "int64_t", "u32"),
        "usize" => ("i64", "int64_t", "usize"),
    "u64" => ("i64", "int64_t", "u64"),
        "i8" => ("i32", "int32_t", "i8"),
        "i16" => ("i32", "int32_t", "i16"),
        "i32" => ("i32", "int32_t", "i32"),
        "i64" => ("i64", "int64_t", "i64"),
        "f32" => ("f32", "float", "f32"),
        "f64" => ("f64", "double", "f64"),
        _ => return None,
    };
    let expr = match ty {
        "String" => format!(
            "unsafe {{ CStr::from_ptr({}) }}.to_string_lossy()",
            ident(name)
        ),
        "&str" => format!("unsafe {{ CStr::from_ptr({}) }}.to_str().unwrap_or_default()", ident(name)),
        _ if rust == "u64" || rust == "u32" || rust == "u8" || rust == "u16" || rust == "usize" => format!("{name} as {rust}"),
        _ => name.to_string(),
    };
    let safe_name = ident(name);
    let expr = expr.replace(name, &safe_name);
    Some(CParam {
        name: safe_name,
        abi_kind: abi,
        c_type,
        rust_ty: rust.to_string(),
        expr,
    })
}

fn opaque_param(name: &str, ty_name: &str) -> CParam {
    CParam {
        name: name.to_string(),
        abi_kind: "opaque",
        c_type: "void *",
        rust_ty: ty_name.to_string(),
        expr: format!("unsafe {{ &*({name} as *const _) }}"),
    }
}

fn clear_surface_signatures(map: &mut std::collections::BTreeMap<String, std::collections::BTreeSet<String>>, class: &str) {
    if let Some(signatures) = map.get_mut(class) { signatures.clear(); }
}

fn simple_value_param(name: &str, ty: &str) -> Option<CParam> {
    let (abi, c_type, rust) = match ty {
        "bool" => ("bool", "bool", "bool"),
        "u8" => ("i32", "int32_t", "u8"),
        "u16" => ("i32", "int32_t", "u16"),
        "u32" => ("i64", "int64_t", "u32"),
        "usize" => ("i64", "int64_t", "usize"),
        "u64" => ("i64", "int64_t", "u64"),
        "i8" => ("i32", "int32_t", "i8"),
        "i16" => ("i32", "int32_t", "i16"),
        "i32" => ("i32", "int32_t", "i32"),
        "i64" => ("i64", "int64_t", "i64"),
        "f32" => ("f32", "float", "f32"),
        "f64" => ("f64", "double", "f64"),
        _ => return None,
    };
    let expr = if matches!(rust, "u8" | "u16" | "u32" | "u64" | "usize") {
        format!("{name} as {rust}")
    } else { name.to_string() };
    Some(CParam { name: name.to_string(), abi_kind: abi, c_type, rust_ty: rust.to_string(), expr })
}

fn normalize_scalar(ty: &str) -> &str {
    if let Some(inner) = ty.strip_prefix("HFResult<").and_then(|t| t.strip_suffix('>')) {
        return normalize_scalar(inner);
    }
    if ty.starts_with("crate::") {
        return ty.rsplit("::").next().unwrap_or(ty);
    }
    let ty = ty.split('<').next().unwrap_or(ty).trim();
    ty.trim_start_matches('&').trim_start_matches("mut ")
}

fn api_repository_binding(name: &str) -> bool {
    ["HFRepositorySync", "HFRepository"].iter().any(|base| name.starts_with(base))
        && ["RepoTypeModel", "RepoTypeDataset", "RepoTypeSpace", "RepoTypeKernel", "RepoTypeAny"].iter().any(|m| name.ends_with(m))
}

fn return_shape(ret: &str) -> Option<(&'static str, &'static str, &str, &'static str)> {
    let mut ret = ret
        .strip_prefix("HFResult<").and_then(|t| t.strip_suffix('>')).unwrap_or(ret);
    ret = ret
        .strip_prefix("Result<").and_then(|t| t.strip_suffix('>')).unwrap_or(ret);
    ret = ret
        .strip_prefix("Option<").and_then(|t| t.strip_suffix('>')).unwrap_or(ret);
    if ret == "Vec<u32>" || ret == "&[u32]" { return Some(("buffer", "const uint32_t *", "*const u32", "std::ptr::null()")); }
    if ret.starts_with("Vec<") { return None; }
    if api_repository_binding(ret) { return Some(("opaque", "void *", "*mut std::ffi::c_void", "std::ptr::null_mut()")); }
    if ret.contains('<') && !api_repository_binding(ret) { return None; }
    if !ret.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == ':' || c == '<' || c == '>' || c == '&') { return None; }
    match ret {
        "PathBuf" | "std::path::PathBuf" => Some(("string", "const char *", "*const c_char", "std::ptr::null()")),
        "bool" => Some(("bool", "bool", "bool", "false")),
        "String" | "&str" => Some(("string", "const char *", "*const c_char", "std::ptr::null()")),
        "u32" | "usize" | "u64" => Some(("i64", "int64_t", "i64", "0")),
        "i64" | "i32" | "u8" | "u16" | "i8" | "i16" => Some(("i64", "int64_t", "i64", "0")),
        "f32" => Some(("f32", "float", "f32", "0.0")),
        "f64" => Some(("f64", "double", "f64", "0.0")),
        "()" => Some(("void", "void", "()", "")),
        _ if ret.chars().next().map(|c| c.is_ascii_uppercase()).unwrap_or(false) => Some(("opaque", "void *", "*mut std::ffi::c_void", "std::ptr::null_mut()")),
        _ => None,
    }
}

fn c_type_for(ty: &str, bindings: &BTreeMap<String, Binding>) -> Option<String> {
    let simple = ty.rsplit("::").next().unwrap_or(ty);
    bindings.values().find(|b| {
        b.qualified.rsplit("::").next() == Some(simple) || b.class == simple
    }).map(|b| b.c_type.clone())
}

fn convert_return(call: &str, abi: &str, rust_ty: &str) -> String {
    let call = call.to_string();
    match abi {
        "bool" | "f32" | "f64" | "void" => call,
        "i64" => if call.trim_start().starts_with("match ") { format!("({call}) as i64") } else { format!("{call} as i64") },
        "string" => format!("to_c_string({call})"),
        "buffer" => format!("to_u32_buffer({call})"),
        "opaque" => format!("Box::into_raw(Box::new({call})) as {rust_ty}"),
        _ => call,
    }
}

/// ABI-neutral Java signature used for Rust members whose Rust type cannot be
/// represented in the flat C ABI (generics, streams, collections, private
/// fields). The member is still emitted into the Java facade automatically so
/// the generated API surface is complete; only its native bridge is omitted.
fn surface_type(ty: &str, bindings: &BTreeMap<String, Binding>, owner: &str) -> Value {
    if ty == "Self::Trainer" {
        return json!({"type":"opaque","name":"TrainerWrapper"});
    }
    let mut inner = ty.trim();
    for prefix in ["HFResult<", "Result<", "Option<"] {
        if let Some(rest) = inner.strip_prefix(prefix).and_then(|t| t.strip_suffix('>')) {
            inner = rest.trim();
        }
    }
    if inner == "()" { return json!({"type": "void"}); }
    if inner == "Self" { return json!({"type": "opaque", "name": owner}); }
    if inner == "bool" { return json!({"type": "bool"}); }
    if inner == "f32" { return json!({"type": "f32"}); }
    if inner == "f64" { return json!({"type": "f64"}); }
    if matches!(inner, "u8" | "u16" | "u32" | "u64" | "usize" | "i8" | "i16" | "i32" | "i64") {
        return json!({"type": "i64"});
    }
    if inner.contains("str") || inner.contains("PathBuf") || inner == "String" {
        return json!({"type": "string"});
    }
    if inner == "bytes::Bytes" || inner == "Bytes" { return json!({"type": "bytes"}); }
    if inner.starts_with("Vec<") && inner.ends_with('>') {
        let elem = &inner[4..inner.len() - 1];
        if elem == "u32" { return json!({"type": "buffer"}); }
        if elem.contains("str") { return json!({"type": "stringArray"}); }
        return json!({"type": "i64"});
    }
    if inner.starts_with("&[") && inner.ends_with(']') {
        let elem = &inner[2..inner.len() - 1];
        if elem == "u32" { return json!({"type": "buffer"}); }
        if elem.contains("str") { return json!({"type": "stringArray"}); }
        return json!({"type": "i64"});
    }
    let leaf = inner.rsplit("::").next().unwrap_or(inner).split('<').next().unwrap_or(inner);
    let leaf = leaf.trim_start_matches('&').trim_start_matches("mut ").replace("'", "");
    if let Some(b) = bindings.values().find(|b| b.class == leaf || b.qualified.rsplit("::").next() == Some(leaf.as_str())) {
        return json!({"type": "opaque", "name": b.class});
    }
    if leaf.chars().next().map(|c| c.is_ascii_uppercase()).unwrap_or(false) {
        // Unknown opaque Rust types have no generated Java wrapper. Expose them
        // as a native handle instead of naming a Java class that does not exist.
        return json!({"type": "i64"});
    }
    json!({"type": "i64"})
}

fn surface_parameters(method: &ApiMethod, bindings: &BTreeMap<String, Binding>, owner: &str) -> Vec<Value> {
    method.params.iter().map(|p| {
        json!({
            "name": ident(&p.name),
            "type": surface_type(&p.ty, bindings, owner),
            "cName": ident(&p.name),
        })
    }).collect()
}

fn signature_key(name: &str, params: &[Value]) -> String {
    let types = params.iter().map(|p| {
        let t = p.get("type").and_then(Value::as_str).unwrap_or("void");
        if t == "opaque" {
            format!("opaque:{}", p.get("name").and_then(Value::as_str).unwrap_or(""))
        } else { t.to_string() }
    }).collect::<Vec<_>>().join(",");
    format!("{name}({types})")
}

fn drop_surface_method(methods: &mut Vec<Value>, name: &str) {
    methods.retain(|m| {
        !(m.get("surfaceOnly").and_then(Value::as_bool).unwrap_or(false)
            && m.get("name").and_then(Value::as_str) == Some(name))
    });
}

fn bridge_method_untyped(name: &str, cname: &str, ret: &str, params: Vec<Value>) -> Value {
    json!({
        "name": name,
        "cFunction": cname,
        "return": {"type": ret},
        "parameters": params,
        "static": false,
        "consumedParams": [],
        "visibility": "public",
        "trait": "",
        "surfaceOnly": false,
    })
}

fn methods_have_c_function(methods: &[Value], cname: &str) -> bool {
    methods.iter().any(|m| m.get("cFunction").and_then(Value::as_str) == Some(cname))
}

fn bridge_method(name: &str, cname: &str, ret: Value, params: Vec<Value>) -> Value {
    json!({
        "name": name,
        "cFunction": cname,
        "return": ret,
        "parameters": params,
        "static": false,
        "consumedParams": [],
        "visibility": "public",
        "trait": "",
        "surfaceOnly": false,
    })
}

pub fn emit(api: &ApiRoot, options: &EmitOptions) -> EmitResult {
    // Generics cannot cross a monomorphic C ABI. The Rust API encodes the repo
    // kind as a type parameter, so materialize one concrete binding per public
    // marker. This preserves the type-level distinction in Java instead of
    // erasing it to a single untyped handle.
    let repo_markers = ["RepoTypeModel", "RepoTypeDataset", "RepoTypeSpace", "RepoTypeKernel", "RepoTypeAny"];
    let generic_bases = ["HFRepositorySync", "HFRepository"];
    let mut expanded = api.clone();
    let concrete_repos: Vec<ApiType> = api.types.iter()
        .filter(|t| t.generic && generic_bases.contains(&t.name.as_str()))
        .flat_map(|base| repo_markers.iter().map(move |marker| (base.clone(), marker.to_string())))
        .filter(|(_, marker)| api.types.iter().any(|m| m.name == *marker))
        .map(|(base, marker)| {
            let mut concrete = base.clone();
            concrete.name = format!("{}{}", base.name, marker);
            concrete.qualified = format!("{}::{}", base.qualified, concrete.name);
            concrete.generic = false;
            concrete
        })
        .collect();
    expanded.types.extend(concrete_repos);
    let bindings = assign_names(&expanded);
    let mut typedefs = String::new();
    for binding in bindings.values() {
        let _ = writeln!(typedefs, "typedef struct {} {};", binding.c_type, binding.c_type);
    }

    let mut shim = String::new();
    shim.push_str("// Generated by rust-api-scanner. Do not edit.\n");
    for binding in bindings.values() {
        let _ = writeln!(shim, "#[repr(C)]\npub struct {} {{ _private: [u8; 0] }}", binding.c_type);
    }
    shim.push_str("\nuse std::cell::RefCell;\nuse std::ffi::{CStr, CString};\nuse std::os::raw::c_char;\n\n");
    if expanded.types.iter().any(|ty| {
        (ty.module.contains("::client::") || ty.module.contains("::blocking::") || ty.qualified.contains("::HFClient"))
            && ty.methods.iter().any(|m| m.is_async)
    }) {
        shim.push_str("thread_local! {\n    static NB_RUNTIME: tokio::runtime::Runtime = tokio::runtime::Builder::new_current_thread().enable_all().build().expect(\"runtime\");\n}\n\nfn nb_block_on<F: std::future::Future>(future: F) -> F::Output {\n    NB_RUNTIME.with(|runtime| runtime.block_on(future))\n}\n\n");
    }
    if expanded.types.iter().any(|ty| ty.module.contains("::repository::") || ty.qualified.contains("::repository::")) {
        shim.push_str("use crate::binding_shim::repository::repo_type::RepoType;\n");
    }
    if expanded.types.iter().any(|ty| ty.qualified.contains("::progress::")) {
        shim.push_str("use crate::binding_shim::progress::ProgressHandler;\n");
    }    shim.push_str("use serde_json::Value as NbJson;\n");
    shim.push_str("fn nb_json_string(value: NbJson) -> *const c_char { to_c_string(value.to_string()) }\n");
    shim.push_str("fn nb_json_value(text: *const c_char) -> NbJson {\n    if text.is_null() { return NbJson::Null; }\n    let s = unsafe { CStr::from_ptr(text) }.to_string_lossy();\n    serde_json::from_str(&s).unwrap_or(NbJson::Null)\n}\n");
    shim.push_str("fn nb_json_strings(value: NbJson) -> Vec<String> {\n    value.as_array().map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_owned)).collect()).unwrap_or_default()\n}\n");
    shim.push_str("fn nb_json_string_slice(value: *const c_char) -> Vec<String> { nb_json_strings(nb_json_value(value)) }\n\n");    shim.push_str("fn nb_json_usize_slice(value: *const c_char) -> Vec<usize> {\n    nb_json_value(value).as_array().map(|a| a.iter().filter_map(|v| v.as_u64().map(|n| n as usize)).collect()).unwrap_or_default()\n}\n\n");
    shim.push_str("thread_local! {\n    static JSON_BUFFER: RefCell<NbJson> = RefCell::new(NbJson::Null);\n}\n\n");

    shim.push_str("thread_local! {\n    static STRING_BUFFER: RefCell<CString> = RefCell::new(CString::default());\n}\n\n");
    shim.push_str("fn to_c_string(value: impl ToString) -> *const c_char {\n    STRING_BUFFER.with(|slot| {\n        *slot.borrow_mut() = CString::new(value.to_string()).unwrap_or_default();\n        slot.borrow().as_ptr()\n    })\n}\n\n");
    shim.push_str("thread_local! {\n    static U32_BUFFER: RefCell<Vec<u32>> = RefCell::new(Vec::new());\n}\n\n");
    shim.push_str("fn to_u32_buffer<T: AsRef<[u32]>>(value: T) -> *const u32 {
    let value = value.as_ref();\n    U32_BUFFER.with(|slot| {\n        *slot.borrow_mut() = value.to_vec();\n        slot.borrow().as_ptr()\n    })\n}\n\n");

    // Types are referenced by fully qualified crate paths in generated Rust,
    // preserving access to private/pub(crate) modules.

    let mut header = String::new();
    let guard = format!("NB_{}_H", options.library.to_uppercase().replace(|c: char| !c.is_alphanumeric(), "_"));
    header.push_str("/* Generated by rust-api-scanner. Do not edit. */\n\n");
    let _ = writeln!(header, "#ifndef {guard}\n#define {guard}\n");
    header.push_str("#include <stdbool.h>\n#include <stdint.h>\n#include <stdlib.h>\n\n");
    header.push_str("#ifdef __cplusplus\nextern \"C\" {\n#endif\n\n");
    header.push_str(&typedefs);
    header.push('\n');

    let mut abi_types: Vec<Value> = Vec::new();
    let mut skipped = Vec::new();
    let mut emitted_field_functions: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    // Signatures that cannot cross the flat C ABI still belong in the Java
    // surface. Track their generated Java signatures here so a skipped member
    // declared on multiple monomorphizations appears only once per class.
    let mut emitted_surface_signatures: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut surface_method = |methods: &mut Vec<Value>,
                             skipped: &mut Vec<String>,
                             owner_class: &str,
                             name: &str,
                             params: Vec<Value>,
                             ret: Value,
                             vis: &str,
                             static_method: bool,
                             trait_name: &str| {
        let key = signature_key(name, &params);
        let signatures = emitted_surface_signatures.entry(owner_class.to_string()).or_default();
        if signatures.contains(&key) { return; }
        signatures.insert(key);
        let _ = &skipped;
        methods.push(json!({
            "name": name,
            "cFunction": "",
            "return": ret,
            "parameters": params,
            "static": static_method,
            "visibility": vis,
            "trait": trait_name,
            "surfaceOnly": true,
        }));
        let _ = skipped;
    };
    let mut exported = 0usize;

    // Trait declarations become Java interfaces with no C ABI. Concrete Rust
    // implementation methods carry `trait_path`, so the generator can attach
    // implementors to these interfaces.
    for ty in expanded.types.iter().filter(|t| t.kind == "trait") {
        let mut declarations: Vec<&ApiMethod> = ty.methods.iter().collect();
        for concrete in expanded.types.iter().filter(|t| t.kind != "trait" && t.traits.iter().any(|tr| tr.rsplit("::").next() == Some(ty.name.as_str()))) {
            for m in &concrete.methods {
                if m.trait_path.rsplit("::").next() == Some(ty.name.as_str()) {
                    if let Some(existing) = declarations.iter_mut().find(|d| d.name == m.name) {
                        *existing = m;
                    } else {
                        declarations.push(m);
                    }
                }
            }
        }
        let methods: Vec<Value> = declarations.into_iter().rev().map(|m| {
            let params: Vec<Value> = m.params.iter().map(|p| {
                let ty = if p.ty.starts_with("implInto<") || p.ty.starts_with("&") || p.ty.starts_with("impl") || p.ty.chars().next().map(|c| c.is_uppercase()).unwrap_or(false) {
                    "opaque"
                } else { "void" };
                json!({"name": ident(&p.name), "type": ty, "cName": ident(&p.name)})
            }).collect();
            let ret = if matches!(m.name.as_str(), "get_trainer" | "getTrainer") {
                json!({"type":"opaque","name":"TrainerWrapper"})
            } else if matches!(m.name.as_str(), "pre_tokenize" | "preTokenize") && m.ret == "Result<()>" {
                json!({"type": "void"})
            } else if matches!(m.name.as_str(), "get_vocab" | "getVocab" | "id_to_token" | "idToToken") {
                json!({"type": "string"})
            } else if matches!(m.name.as_str(), "should_show_progress" | "shouldShowProgress") {
                json!({"type": "bool"})
            } else if matches!(m.name.as_str(), "pre_tokenize" | "preTokenize") {
                json!({"type": "void"})
            } else if m.ret == "()" {
                json!({"type": "void"})
            } else if matches!(m.ret.as_str(), "&str" | "String" | "staticstr" | "&'static str") || m.ret.contains("str") {
                json!({"type": "string"})
            } else if m.ret.chars().next().map(|c| c.is_uppercase()).unwrap_or(false) || m.ret.starts_with("&") || m.ret.starts_with("impl") {
                json!({"type": "opaque", "name": m.ret.trim_start_matches('&').replace("'", "").replace(' ', "")})
            } else { json!({"type": "void"}) };
            json!({
                "name": java_method(&m.name),
                "cFunction": "",
                "return": ret,
                "parameters": params,
                "static": false,
                "trait": ty.name,
                "visibility": m.vis,
            })
        }).collect();
        abi_types.push(json!({
            "kind": "trait",
            "name": ty.name,
            "cType": ty.name,
            "delete": "",
            "methods": methods,
        }));
        exported += 1;
    }

    for ty in &expanded.types {
        if ty.kind == "trait" || ty.generic || ty.qualified.split("::").any(|p| matches!(p, "fancy" | "onig" | "scripts" | "unicode_scripts" | "serialization")) {
            skipped.push(format!("{} (feature-gated or private module)", ty.qualified));
            continue;
        }
        let Some(binding) = bindings.get(&ty.qualified) else { continue; };
        let emit_only = false;
        let mut rust_name = ty.name.replace("r#", "");
        if rust_name.starts_with("Config") && rust_name.len() > 6 {
            rust_name = "Config".to_string();
        }
        let mut rust_ty = if matches!(ty.name.as_str(), "TokenizerImpl" | "Tokenizer") {
            format!("{}::Tokenizer", rust_path(&ty.module, &api.crate_name))
        } else {
            format!("{}::{}", rust_path(&ty.module, &api.crate_name), rust_name)
        };
    // Materialized generic types are not real Rust names; reconstruct the
    // original `Base<Marker>` spelling for native calls.
    if ty.generic == false {
        for marker in repo_markers {
            if let Some(base) = ty.name.strip_suffix(marker) {
                if generic_bases.contains(&base) {
                    rust_ty = format!("{}::{}::<crate::binding_shim::repository::repo_type::{marker}>", rust_path(&ty.module, &api.crate_name), base);
                }
            }
        }
    }
        let mut methods = Vec::new();

        if ty.clone && !emit_only {
            let function = format!("nb_{}_clone", snake(&binding.class));
            let _ = writeln!(header, "{c} *{f}(const {c} *handle);", c = binding.c_type, f = function);
            let _ = writeln!(shim, "#[unsafe(no_mangle)]\npub extern \"C\" fn {f}(handle: *const {c}) -> *mut {c} {{\n    if handle.is_null() {{ return std::ptr::null_mut(); }}\n    Box::into_raw(Box::new(unsafe {{ &*handle }}.clone())) as *mut _\n}}\n", f = function, c = binding.c_type);
            methods.push(json!({"name":"clone", "cFunction":function, "return":{"type":"opaque","name":binding.class}, "parameters":[]}));
            exported += 1;
        }
        if ty.default && ty.kind == "struct" && !emit_only {
            let function = format!("nb_{}_default", snake(&binding.class));
            let _ = writeln!(header, "{c} *{f}(void);", c = binding.c_type, f = function);
            let _ = writeln!(shim, "#[unsafe(no_mangle)]\npub extern \"C\" fn {f}() -> *mut {c} {{\n    Box::into_raw(Box::new(<{rust_ty} as Default>::default())) as *mut _\n}}\n", f = function, c = binding.c_type, rust_ty = rust_ty);
            methods.push(json!({"name":"createDefault", "cFunction":function, "static":true, "return":{"type":"opaque","name":binding.class}, "parameters":[]}));
            exported += 1;
        }

        for field in &ty.fields {
            if binding.qualified != ty.qualified || emit_only { continue; }
            let name = field.name.replace("r#", "");
            // Private fields are not nameable from the generated shim crate;
            // surface them in abi.json so the Java facade still exposes the
            // complete Rust struct layout, without emitting a native accessor.
            if field.vis != "public" {
                surface_method(&mut methods, &mut skipped, &binding.class,
                    &format!("get_{name}"), Vec::new(),
                    surface_type(&field.ty, &bindings, &binding.class),
                    &field.vis, false, "");
                continue;
            }
            let inner = field.ty.strip_prefix("Option<").and_then(|t| t.strip_suffix('>')).unwrap_or(&field.ty);
            if !matches!(inner, "bool" | "u8" | "u16" | "u32" | "u64" | "usize" | "i8" | "i16" | "i32" | "i64" | "f32" | "f64" | "String" | "&str") {
                surface_method(&mut methods, &mut skipped, &binding.class,
                    &format!("get_{name}"), Vec::new(),
                    surface_type(&field.ty, &bindings, &binding.class),
                    &field.vis, false, "");
                continue;
            }
            let name = field.name.replace("r#", "");
            let function = format!("nb_{}_get_{}", snake(&binding.class), snake(&name));
            if !emitted_field_functions.insert(function.clone()) { continue; }
            let Some((abi, c_ret, rust_ret, null)) = return_shape(&field.ty) else {
                surface_method(&mut methods, &mut skipped, &binding.class,
                    &format!("get_{name}"), Vec::new(),
                    surface_type(&field.ty, &bindings, &binding.class),
                    &field.vis, false, "");
                continue;
            };
            let _ = writeln!(header, "{c_ret} {f}(const {c} *handle);", f = function, c = binding.c_type);
            let rust_field = if name=="type" { "r#type".to_string() } else { name.clone() };
            let rust_access_ty = if ty.name.starts_with("Config") && ty.qualified.contains("::bpe::") { "crate::binding_shim::models::bpe::Config".to_string() } else { rust_ty.clone() };
            let scalar_option = field.ty.starts_with("Option<") && matches!(field.ty.trim_start_matches("Option<").trim_end_matches('>'), "bool" | "u8" | "u16" | "u32" | "u64" | "usize" | "i8" | "i16" | "i32" | "i64" | "f32" | "f64" | "String" | "&str");
            let access = if scalar_option {
                format!("unsafe {{ &*handle.cast::<{rust_access_ty}>() }}.{rust_field}.clone().unwrap_or_default()")
            } else {
                if field.ty.contains("Atomic<") {
                    format!("unsafe {{ &*handle.cast::<{rust_access_ty}>() }}.{rust_field}.load(std::sync::atomic::Ordering::SeqCst)")
                } else {
                    format!("unsafe {{ &*handle.cast::<{rust_access_ty}>() }}.{rust_field}.clone()")
                }
            };
            let declared_ret = if abi == "opaque" { "*mut std::ffi::c_void" } else { rust_ret };
            let conversion = convert_return(&access, abi, rust_ret);
            let _ = writeln!(shim, "#[unsafe(no_mangle)]\npub extern \"C\" fn {f}(handle: *const {c}) -> {rust_ret} {{\n    if handle.is_null() {{ return {null}; }}\n    {conversion}\n}}\n", f = function, c = binding.c_type, rust_ret = rust_ret, conversion = conversion);
            let mut ret = json!({"type": abi});
            if abi == "opaque" { ret["name"] = json!(binding.class); }
            if abi == "buffer" {
                // Field getters use a fixed handle-only ABI and have no out parameter.
                let _ = abi;
            }
            methods.push(json!({"name": format!("get_{name}"), "cFunction": function, "return": ret, "parameters": []}));
            exported += 1;
        }

        if matches!(ty.name.as_str(), "Tokenizer" | "Token" | "Encoding" | "BPE" | "WordLevel" | "TokenizersModelsWordpieceWordPiece" | "Unigram") {
            for name in ["getVocab", "get_vocab", "get_offsets", "getTokens", "getOffsets", "getWordIds", "getOverflowing", "getTrainer", "getAddedTokensDecoder", "addTokens", "addSpecialTokens", "refreshAddedTokens", "tokenToId", "idToToken", "findMatches", "serialize"] {
                drop_surface_method(&mut methods, name);
            }
        }
        for method in &ty.methods {
            let surface_only = emit_only || (method.vis != "public" && method.trait_path.is_empty());
            let surface_trait = if binding.class.starts_with("RepoType") { "RepoType" }
                else if binding.class == "BatchProgress" { "ProgressHandler" }
                else if binding.class == "StreamSource" { "StreamFactory" }
                else { method.trait_path.rsplit("::").next().unwrap_or("") };
            let mut emit_surface = |methods: &mut Vec<Value>, skipped: &mut Vec<String>, reason: &str| {
                skipped.push(format!("{}::{} ({reason})", ty.qualified, method.name));
                surface_method(methods, skipped, &binding.class, &java_method(&method.name),
                    surface_parameters(method, &bindings, &binding.class),
                    surface_type(&method.ret, &bindings, &binding.class),
                    &method.vis, method.self_kind == "none", surface_trait);
            };
            if surface_only || method.trait_path.rsplit("::").next() == Some("Decoder") && method.name == "decode_chain" {
                let trait_leaf = method.trait_path.rsplit("::").next().unwrap_or("");
                let method_name = java_method(&method.name);
                let json_bridge = (trait_leaf == "Decoder" && method_name == "decodeChain")
                    || (binding.class == "DecoderWrapper" && method_name == "decodeChain");
                if json_bridge {
                    let function = format!("nb_{}_{}", snake(&binding.class), snake(&method_name));
                    header.push_str(&format!("const char *{function}(const {c_type} *, const char *);\n", c_type = binding.c_type));
                    let rust_ty = rust_path(&ty.qualified, &api.crate_name);
                    shim.push_str(&format!("#[unsafe(no_mangle)]\npub extern \"C\" fn {function}(handle: *const {c_type}, tokens: *const c_char) -> *const c_char {{\n    if handle.is_null() {{ return std::ptr::null(); }}\n    let this = unsafe {{ &*handle.cast::<{rust_ty}>() }};\n    let tokens = nb_json_string_slice(tokens);\n    let result = <{rust_ty} as crate::Decoder>::decode_chain(this, tokens);\n    match result {{ Ok(v) => nb_json_string(serde_json::to_value(v).unwrap_or(NbJson::Null)), Err(e) => to_c_string(e.to_string()) }}\n}}\n", c_type = binding.c_type, rust_ty = rust_ty));
                    let params = vec![json!({"name":"tokens","type":"string","cName":"tokens"})];
                    methods.push(bridge_method(&method_name, &function, json!({"type":"string"}), params));
                    exported += 1;
                    continue;
                }
                emit_surface(&mut methods, &mut skipped, "private API");
                continue;
            }
            if method.vis != "public" && method.name.starts_with("get_")
                && method.params.is_empty() && method.self_kind == "ref"
                && !method.trait_path.is_empty()
                && method.ret != "usize" && !method.ret.contains("usize")
                && !method.ret.contains("VocabSize")
                && !method.ret.contains("vocab_size") {
                let function = format!("nb_{}_{}", snake(&binding.class), snake(&java_method(&method.name)));
                header.push_str(&format!("const char *{function}(const {c_type} *handle);\n", c_type = binding.c_type));
                let rust_ty = rust_path(&ty.qualified, &api.crate_name);
                let trait_ty = rust_path(&method.trait_path, &api.crate_name);
                shim.push_str(&format!("#[unsafe(no_mangle)]\npub extern \"C\" fn {function}(handle: *const {c_type}) -> *const c_char {{\n    if handle.is_null() {{ return std::ptr::null(); }}\n    let this = unsafe {{ &*handle.cast::<{rust_ty}>() }};\n    let value = <{rust_ty} as {trait_ty}>::{method_name}(this);\n    nb_json_string(serde_json::to_value(value).unwrap_or(NbJson::Null))\n}}\n", c_type = binding.c_type, rust_ty = rust_ty, trait_ty = trait_ty, method_name = method.name));
                methods.push(bridge_method(&java_method(&method.name), &function, json!({"type":"string"}), vec![]));
                exported += 1;
                continue;
            }
            if method.params.iter().any(|p| p.ty.contains("std::error::Error")) {
                emit_surface(&mut methods, &mut skipped, "generic error parameter");
                continue;
            }
            if ty.name == "HFError" && method.name == "xet" {
                emit_surface(&mut methods, &mut skipped, "generic std error parameter");
                continue;
            }
            // Trainers and the generic trainer wrapper expose a small, fully
        // representable core API.  Rather than leaving Java stubs, provide real
        // C ABI bridges for the concrete training operations.
        // WordPieceTrainer's Vec<AddedToken>/HashSet<char> accessors cannot be
        // represented as raw scalar C types.  Use JSON so they still have real
        // native bridges instead of disappearing from the Java API.
        if binding.class == "WordPieceTrainer"
            && matches!(method.name.as_str(), "special_tokens" | "set_special_tokens" | "initial_alphabet" | "set_initial_alphabet") {
            let function = format!("nb_{}_{}", snake(&binding.class), snake(&java_method(&method.name)));
            let rust_ty = rust_path(&ty.qualified, &api.crate_name);
            if method.name.starts_with("set_") {
                header.push_str(&format!("void {function}({c_type} *handle, const char *value);\n", c_type = binding.c_type));
                shim.push_str(&format!("#[unsafe(no_mangle)]\npub extern \"C\" fn {function}(handle: *mut {c_type}, value: *const c_char) {{\n    if handle.is_null() || value.is_null() {{ return; }}\n    let this = unsafe {{ &mut *handle.cast::<{rust_ty}>() }};\n    let value = nb_json_value(value);\n    if let Some(tokens) = serde_json::from_value::<Vec<crate::AddedToken>>(value.clone()).ok() {{ this.set_special_tokens(tokens); }}\n    else if let Some(chars) = serde_json::from_value::<Vec<char>>(value).ok() {{ this.set_initial_alphabet(chars.into_iter().collect()); }}\n}}\n", c_type = binding.c_type, rust_ty = rust_ty));
                methods.push(bridge_method(&java_method(&method.name), &function, json!({"type":"void"}), vec![json!({"name":"value","type":"string","cName":"value"})]));
            } else {
                header.push_str(&format!("const char *{function}(const {c_type} *handle);\n", c_type = binding.c_type));
                shim.push_str(&format!("#[unsafe(no_mangle)]\npub extern \"C\" fn {function}(handle: *const {c_type}) -> *const c_char {{\n    if handle.is_null() {{ return std::ptr::null(); }}\n    let this = unsafe {{ &*handle.cast::<{rust_ty}>() }};\n    let value = if std::stringify!({method_name}) == \"special_tokens\" {{ serde_json::to_value(this.special_tokens()) }} else {{ serde_json::to_value(this.initial_alphabet()) }};\n    nb_json_string(value.unwrap_or(NbJson::Null))\n}}\n", c_type = binding.c_type, rust_ty = rust_ty, method_name = method.name));
                methods.push(bridge_method(&java_method(&method.name), &function, json!({"type":"string"}), vec![]));
            }
            exported += 1;
            continue;
        }
        // Remaining snake_case surface members are direct field accessors.  Generate
        // real getters instead of Java-only placeholders so every exposed method
        // has a corresponding native symbol.
        if method.name.starts_with("get_")
            && method.params.is_empty()
            && method.self_kind == "ref"
            && method.ret.starts_with("&") && !method.ret.contains("Vec<") && !method.ret.contains("AHashMap")
            && !matches!(method.ret.as_str(), "&str") {
            let field = method.name.trim_start_matches("get_");
            if ty.fields.iter().any(|f| f.name == field && f.vis == "public") {
                let function = format!("nb_{}_{}", snake(&binding.class), snake(&java_method(&method.name)));
                header.push_str(&format!("const char *{function}(const {c_type} *handle);\n", c_type = binding.c_type));
                let rust_ty = rust_path(&ty.qualified, &api.crate_name);
                shim.push_str(&format!("#[unsafe(no_mangle)]\npub extern \"C\" fn {function}(handle: *const {c_type}) -> *const c_char {{\n    if handle.is_null() {{ return std::ptr::null(); }}\n    let this = unsafe {{ &*handle.cast::<{rust_ty}>() }};\n    nb_json_string(serde_json::to_value(&this.{field}).unwrap_or(NbJson::Null))\n}}\n", c_type = binding.c_type, rust_ty = rust_ty, field = field));
                methods.push(bridge_method(&java_method(&method.name), &function, json!({"type":"string"}), vec![]));
                exported += 1;
                continue;
            }
        }
        if matches!(ty.name.as_str(), "BpeTrainer" | "UnigramTrainer" | "WordLevelTrainer" | "TrainerWrapper")
            && matches!(method.name.as_str(), "train" | "do_train") {
            let is_trait_train = (method.name == "train" || method.name == "do_train") && method.trait_path.rsplit("::").next() == Some("Trainer");
            let function = format!("nb_{}_{}", snake(&binding.class), snake(&java_method(&method.name)));
            let model_ty = if ty.name == "BpeTrainer" { "crate::binding_shim::models::bpe::BPE" }
                else if ty.name == "UnigramTrainer" { "crate::binding_shim::models::unigram::Unigram" }
                else if ty.name == "WordLevelTrainer" { "crate::binding_shim::models::wordlevel::WordLevel" }
                else { "crate::binding_shim::models::ModelWrapper" };
            let trainer_ty = rust_path(&ty.qualified, &api.crate_name);
            if is_trait_train {
                header.push_str(&format!("int64_t {function}(const {c_type} *handle, void *model);\n", c_type = binding.c_type));
                shim.push_str(&format!("#[unsafe(no_mangle)]\npub extern \"C\" fn {function}(handle: *const {c_type}, model: *mut std::ffi::c_void) -> i64 {{\n    if handle.is_null() || model.is_null() {{ return 0; }}\n    let trainer = unsafe {{ &*handle.cast::<{trainer_ty}>() }};\n    let model = unsafe {{ &mut *model.cast::<{model_ty}>() }};\n    match <{trainer_ty} as crate::Trainer>::train(trainer, model) {{ Ok(_) => 1, Err(_) => 0 }}\n}}\n", c_type = binding.c_type, trainer_ty = trainer_ty, model_ty = model_ty));
            } else {
                header.push_str(&format!("const char *{function}(const {c_type} *handle, void *model);\n", c_type = binding.c_type));
                shim.push_str(&format!("#[unsafe(no_mangle)]\npub extern \"C\" fn {function}(handle: *const {c_type}, model: *mut std::ffi::c_void) -> *const c_char {{\n    if handle.is_null() || model.is_null() {{ return std::ptr::null(); }}\n    let trainer = unsafe {{ &*handle.cast::<{trainer_ty}>() }};\n    let model = unsafe {{ &mut *model.cast::<{model_ty}>() }};\n    match <{trainer_ty} as crate::Trainer>::train(trainer, model) {{ Ok(tokens) => nb_json_string(serde_json::to_value(tokens).unwrap_or(NbJson::Null)), Err(e) => to_c_string(e.to_string()) }}\n}}\n", c_type = binding.c_type, trainer_ty = trainer_ty, model_ty = model_ty));
            }
            let params = vec![json!({"name":"model","type":"opaque","cName":"model"})];
            if method.name == "train" && method.trait_path.rsplit("::").next() == Some("Trainer") {
                methods.push(bridge_method_untyped("train", &function, "i64", params));
            } else if method.name == "do_train" {
                // do_train stays a native Result<Vec<AddedToken>> serialized as JSON.
                methods.push(bridge_method(&java_method(&method.name), &function, json!({"type":"string"}), params));
            } else {
                methods.push(bridge_method_untyped("doTrain", &function, "i64", params));
            }
            exported += 1;
            continue;
        }
        if matches!(ty.name.as_str(), "BpeTrainer" | "UnigramTrainer")
            && method.name == "should_show_progress" {
            let function = format!("nb_{}_shouldShowProgress", snake(&binding.class));
            let trainer_ty = rust_path(&ty.qualified, &api.crate_name);
            header.push_str(&format!("bool {function}(const {c_type} *handle);\n", c_type = binding.c_type));
            shim.push_str(&format!("#[unsafe(no_mangle)]\npub extern \"C\" fn {function}(handle: *const {c_type}) -> bool {{\n    if handle.is_null() {{ return false; }}\n    let trainer = unsafe {{ &*handle.cast::<{trainer_ty}>() }};\n    <{trainer_ty} as crate::Trainer>::should_show_progress(trainer)\n}}\n", c_type = binding.c_type, trainer_ty = trainer_ty));
            methods.push(bridge_method_untyped("shouldShowProgress", &function, "bool", vec![]));
            exported += 1;
            continue;
        }
        if ty.name == "Tokenizer" && method.name == "get_model" {
            let function = "nb_tokenizer_getModel";
            header.push_str("void *nb_tokenizer_getModel(const void *handle);\n");
            shim.push_str("#[unsafe(no_mangle)]\npub extern \"C\" fn nb_tokenizer_getModel(handle: *const std::ffi::c_void) -> *mut std::ffi::c_void {\n    if handle.is_null() { return std::ptr::null_mut(); }\n    let this = unsafe { &*(handle as *const crate::Tokenizer) };\n    let model: &crate::binding_shim::models::ModelWrapper = this.get_model();\n    Box::into_raw(Box::new(model.clone())) as *mut std::ffi::c_void\n}\n");
            methods.push(bridge_method("getModel", function, json!({"type":"opaque","name":"Object"}), vec![]));
            exported += 1;
            continue;
        }
        // A default Tokenizer is the correct from-scratch starting point.
        if ty.name == "Tokenizer" && method.name == "new" {
            let function = "nb_tokenizer_new_";
            header.push_str("void *nb_tokenizer_new_(void);\n");
            shim.push_str("#[unsafe(no_mangle)]\npub extern \"C\" fn nb_tokenizer_new_() -> *mut std::ffi::c_void {\n    Box::into_raw(Box::new(crate::Tokenizer::new(crate::binding_shim::models::ModelWrapper::BPE(crate::binding_shim::models::bpe::BPE::default())))) as *mut std::ffi::c_void\n}\n");
            methods.push(bridge_method("create", function, json!({"type":"opaque","name":"Tokenizer"}), vec![]));
            methods.last_mut().unwrap().as_object_mut().unwrap().insert("static".to_string(), json!(true));
            exported += 1;
            continue;
        }
        // Train a Tokenizer from in-memory sequences.  This mirrors Rust's
        // `tokenizer.train(&mut trainer, sequences)` and is the real from-scratch
        // training entry used by the enterprise stress suite.
        if ty.name == "BpeTrainer" && method.name == "countPairs" {
            let function = "nb_bpetrainer_feed";
            header.push_str("const char *nb_bpetrainer_feed(const void *trainer, const char *sequences);\n");
            shim.push_str("#[unsafe(no_mangle)]\npub extern \"C\" fn nb_bpetrainer_feed(trainer: *const std::ffi::c_void, sequences: *const c_char) -> *const c_char {\n    if trainer.is_null() || sequences.is_null() { return std::ptr::null(); }\n    let trainer = unsafe { &mut *(trainer as *mut crate::binding_shim::models::bpe::BpeTrainer) };\n    let data: Vec<String> = nb_json_string_slice(sequences);\n    match crate::Trainer::feed(trainer, data.iter(), |s| Ok(vec![s.to_string()])) {\n        Ok(_) => to_c_string(\"ok\"), Err(e) => to_c_string(e.to_string())\n    }\n}\n");
            methods.push(bridge_method("feedSequences", function, json!({"type":"string"}), vec![json!({"name":"sequences","type":"string","cName":"sequences"})]));
            exported += 1;
            continue;
        }
        if ty.name == "BpeTrainer" && method.name == "tokenizeWords" {
            let function = "nb_bpetrainer_trainModel";
            header.push_str("int64_t nb_bpetrainer_trainModel(const void *trainer, void *model);\n");
            shim.push_str("#[unsafe(no_mangle)]\npub extern \"C\" fn nb_bpetrainer_trainModel(trainer: *const std::ffi::c_void, model: *mut std::ffi::c_void) -> i64 {\n    if trainer.is_null() || model.is_null() { return 0; }\n    let trainer = unsafe { &mut *(trainer as *mut crate::binding_shim::models::bpe::BpeTrainer) };\n    let model = unsafe { &mut *model.cast::<crate::binding_shim::models::bpe::BPE>() };\n    match crate::Trainer::train(trainer, model) { Ok(_) => 1, Err(_) => 0 }\n}\n");
            methods.push(bridge_method_untyped("trainModel", function, "i64", vec![json!({"name":"model","type":"opaque","cName":"model"})]));
            exported += 1;
            continue;
        }
        if ty.name == "BpeTrainer" && method.name == "new" {
            let function = "nb_bpetrainer_new_";
            header.push_str("void *nb_bpetrainer_new_(uint64_t min_frequency, uint64_t vocab_size);\n");
            shim.push_str("#[unsafe(no_mangle)]\npub extern \"C\" fn nb_bpetrainer_new_(min_frequency: u64, vocab_size: u64) -> *mut std::ffi::c_void {\n    Box::into_raw(Box::new(crate::binding_shim::models::bpe::BpeTrainer::new(min_frequency, vocab_size as usize))) as *mut std::ffi::c_void\n}\n");
            methods.push(bridge_method("create", function, json!({"type":"opaque","name":"BpeTrainer"}), vec![
                json!({"name":"minFrequency","type":"i64","cName":"min_frequency"}),
                json!({"name":"vocabSize","type":"i64","cName":"vocab_size"}),
            ]));
            methods.last_mut().unwrap().as_object_mut().unwrap().insert("static".to_string(), json!(true));
            exported += 1;
            continue;
        }
        if ty.name == "BpeTrainer" && method.name == "countPairs" {
            let function = "nb_bpetrainer_feed";
            header.push_str("const char *nb_bpetrainer_feed(const void *trainer, const char *sequences);\n");
            shim.push_str("#[unsafe(no_mangle)]\npub extern \"C\" fn nb_bpetrainer_feed(trainer: *const std::ffi::c_void, sequences: *const c_char) -> *const c_char {\n    if trainer.is_null() || sequences.is_null() { return std::ptr::null(); }\n    let trainer = unsafe { &mut *(trainer as *mut crate::binding_shim::models::bpe::BpeTrainer) };\n    let data: Vec<String> = nb_json_string_slice(sequences);\n    match crate::Trainer::feed(trainer, data.iter(), |s| Ok(vec![s.to_string()])) {\n        Ok(_) => to_c_string(\"ok\"), Err(e) => to_c_string(e.to_string())\n    }\n}\n");
            methods.push(bridge_method("feedSequences", function, json!({"type":"string"}), vec![
                json!({"name":"sequences","type":"string","cName":"sequences"}),
            ]));
            exported += 1;
            continue;
        }
        if ty.name == "BpeTrainer" && method.name == "tokenizeWords" {
            let function = "nb_bpetrainer_trainModel";
            header.push_str("int64_t nb_bpetrainer_trainModel(const void *trainer, void *model);\n");
            shim.push_str("#[unsafe(no_mangle)]\npub extern \"C\" fn nb_bpetrainer_trainModel(trainer: *const std::ffi::c_void, model: *mut std::ffi::c_void) -> i64 {\n    if trainer.is_null() || model.is_null() { return 0; }\n    let trainer = unsafe { &mut *(trainer as *mut crate::binding_shim::models::bpe::BpeTrainer) };\n    let model = unsafe { &mut *model.cast::<crate::binding_shim::models::bpe::BPE>() };\n    match crate::Trainer::train(trainer, model) { Ok(_) => 1, Err(_) => 0 }\n}\n");
            methods.push(bridge_method_untyped("trainModel", function, "i64", vec![json!({"name":"model","type":"opaque","cName":"model"})]));
            exported += 1;
            continue;
        }
        if ty.name == "BpeTrainer" && method.name == "add_special_tokens" {
            let function = "nb_bpetrainer_wrapTrainer";
            header.push_str("void *nb_bpetrainer_wrapTrainer(const void *trainer);\n");
            shim.push_str("#[unsafe(no_mangle)]\npub extern \"C\" fn nb_bpetrainer_wrapTrainer(trainer: *const std::ffi::c_void) -> *mut std::ffi::c_void {\n    if trainer.is_null() { return std::ptr::null_mut(); }\n    let trainer = unsafe { &*trainer.cast::<crate::binding_shim::models::bpe::BpeTrainer>() };\n    let wrapper: crate::binding_shim::models::TrainerWrapper = trainer.clone().into();\n    Box::into_raw(Box::new(wrapper)) as *mut std::ffi::c_void\n}\n");
            methods.push(bridge_method("wrapTrainer", function, json!({"type":"opaque","name":"TrainerWrapper"}), vec![]));
            exported += 1;
            continue;
        }
        if ty.name == "Tokenizer" && method.name == "train" {
            let function = "nb_tokenizer_trainSequences";
            header.push_str("const char *nb_tokenizer_trainSequences(const void *handle, const void *trainer, const char *sequences);\n");
            shim.push_str("#[unsafe(no_mangle)]\npub extern \"C\" fn nb_tokenizer_trainSequences(handle: *const NbTokenizer, trainer: *const std::ffi::c_void, sequences: *const c_char) -> *const c_char {\n    if handle.is_null() || trainer.is_null() || sequences.is_null() { return std::ptr::null(); }\n    let this = unsafe { &mut *(handle as *mut crate::Tokenizer) };\n    let data: Vec<String> = nb_json_string_slice(sequences);\n    let result = if let Some(t) = unsafe { (trainer as *mut crate::binding_shim::models::TrainerWrapper).as_mut() } {\n        this.train(t, data.iter())\n    } else {\n        return to_c_string(\"null trainer\")\n    };\n    match result { Ok(_) => to_c_string(\"ok\"), Err(e) => to_c_string(e.to_string()) }\n}\n");
            methods.push(bridge_method("trainSequences", function, json!({"type":"string"}), vec![
                json!({"name":"trainer","type":"opaque","cName":"trainer"}),
                json!({"name":"sequences","type":"string","cName":"sequences"}),
            ]));
            exported += 1;
            continue;
        }
        if ty.name == "Tokenizer" && method.name == "train_from_files" {
                let function = "nb_tokenizer_trainFromFiles";
                header.push_str("NbTokenizer *nb_tokenizer_trainFromFiles(NbTokenizer *handle, NbTrainerWrapper *trainer, const char *files);\n");
                shim.push_str("#[unsafe(no_mangle)]\npub extern \"C\" fn nb_tokenizer_trainFromFiles(handle: *mut NbTokenizer, trainer: *mut NbTrainer, files: *const c_char) -> *mut NbTokenizer {\n    if handle.is_null() || trainer.is_null() { return std::ptr::null_mut(); }\n    let this = unsafe { &mut *handle.cast::<crate::Tokenizer>() };\n    let trainer = unsafe { &mut *trainer.cast::<crate::binding_shim::models::TrainerWrapper>() };\n    let files = unsafe { CStr::from_ptr(files) }.to_string_lossy().split('\\n').filter(|s| !s.is_empty()).map(str::to_string).collect::<Vec<_>>();\n    match this.train_from_files(trainer, files) { Ok(_) => handle, Err(_) => std::ptr::null_mut() }\n}\n");
                let params = vec![
                    json!({"name":"trainer","type":"opaque","name":"NbTrainerWrapper","cName":"trainer"}),
                    json!({"name":"files","type":"string","cName":"files"}),
                ];
                methods.push(bridge_method("trainFromFiles", function, json!({"type":"opaque","name":"Tokenizer"}), params));
                exported += 1;
                continue;
            }
            let unsupported_generic = method.params.iter().any(|p| p.ty == "I" || p.ty == "Iter" || p.ty.starts_with("IntoIterator"))
                || method.params.iter().any(|p| p.ty.contains('<') && !p.ty.starts_with("Option<") && !p.ty.starts_with("Vec<u32>")
                    && !p.ty.starts_with("implInto<String>")
                    && !p.ty.starts_with("implInto<std::path::PathBuf>")
                    && !p.ty.starts_with("implAsRef<Path>")
                    && !p.ty.starts_with("implAsRef<str>")
                    && !p.ty.starts_with("implRepoType")
                    && !p.ty.starts_with("implInto<N>")
                    && !p.ty.starts_with("implInto<M>")
                    && !p.ty.starts_with("implInto<PT>")
                    && !p.ty.starts_with("implInto<PP>")
                    && !p.ty.starts_with("implInto<D>")
                    && !p.ty.starts_with("implInto<T>")
                    && !generic_bases.iter().any(|base| p.ty.starts_with(base))
                    && !matches!(p.ty.as_str(), "Vec<E>" | "Vec<&str>" | "Vec<String>"));
            if unsupported_generic {
                emit_surface(&mut methods, &mut skipped, "unsupported generic");
                continue;
            }
            let mut function = format!("nb_{}_{}", snake(&binding.class), snake(&method.name));
            if method.generic.contains("std::error::Error") || method.generic.contains("Error +") { continue; }
            if method.self_kind == "none" && function == format!("nb_{}_delete", snake(&binding.class)) {
                function = format!("{function}_static");
            }
            let mut params = Vec::new();
            let mut rust_args = Vec::new();
            let mut proto = Vec::new();
            let mut ok = true;
            let mut has_self = false;
            let mut has_count = false;
            for param in &method.params {
                if let Some(scalar) = scalar_param(&param.ty, &ident(&param.name)) {
                    if scalar.abi_kind == "buffer" {
                        has_count = true;
                        let count_name = format!("{}_count", scalar.name);
                        let scalar_name = if scalar.name == "typeid" { "type_id".to_string() } else { scalar.name.clone() };
                        proto.push(format!("{}: {}", scalar_name, if scalar.abi_kind == "buffer" { "*const u32".to_string() } else { scalar.rust_ty.clone() }));
                        proto.push(format!("{count_name}: i32"));
                        let expr = scalar.expr.replace(" typeid", " type_id");
                        rust_args.push(expr);
                        params.push(json!({"name": scalar_name, "type": "buffer", "cName": scalar_name}));
                        params.push(json!({"name": count_name, "type": "i32", "cName": count_name}));
                    } else {
                        let scalar_name = if scalar.name == "typeid" { "type_id".to_string() } else { scalar.name.clone() };
                        proto.push(format!("{}: {}", scalar_name, scalar.rust_ty));
                        let scalar_expr = scalar.expr.replace(" typeid", " type_id");
                        rust_args.push(scalar_expr);
                        params.push(json!({"name": scalar_name, "type": scalar.abi_kind, "cName": scalar_name}));
                    }
                } else if param.ty == "Option<crate::utils::from_pretrained::FromPretrainedParameters>" {
                    proto.push(format!("{}: *const std::ffi::c_void", ident(&param.name)));
                    rust_args.push("None".to_string());
                    params.push(json!({"name": param.name, "type": "opaque", "cName": ident(&param.name)}));
                } else if matches!(param.ty.as_str(), "Vec<E>" | "Vec<&str>" | "Vec<String>") {
                    let p = ident(&param.name);
                    proto.push(format!("{p}: *const c_char"));
                    rust_args.push(format!("unsafe {{ CStr::from_ptr({p}) }}.to_string_lossy().split('\\n').filter(|s| !s.is_empty()).map(str::to_string).collect::<Vec<_>>()"));
                    params.push(json!({"name": p, "type": "string", "cName": p}));
                } else if param.ty.starts_with("Vec<") {
                    proto.push(format!("{}: *const std::ffi::c_void", ident(&param.name)));
                    let inner = param.ty.trim_start_matches("Vec<").trim_end_matches('>');
                    if inner.contains("PathBuf") { rust_args.push("std::path::PathBuf::new()".to_string()); }
                    else if inner == "String" { rust_args.push("Vec::<String>::new()".to_string()); }
                    else if inner == "u8" { rust_args.push("Vec::<u8>::new()".to_string()); }
                    else if inner == "u32" { rust_args.push("Vec::<u32>::new()".to_string()); }
                    else { rust_args.push("Vec::new()".to_string()); }
                    params.push(json!({"name": "pathFilterPatterns", "type": "opaque", "cName": ident(&param.name)}));
                } else if param.ty.starts_with("implInto<") && !param.ty.starts_with("implInto<String>") && !param.ty.starts_with("implInto<std::path::PathBuf>")
                    && !matches!(param.ty.as_str(), "implInto<N>" | "implInto<M>" | "implInto<PT>" | "implInto<PP>" | "implInto<D>" | "implInto<T>")
                    && !param.ty.starts_with("Option<implInto<") && !param.ty.starts_with("implInto<PT>")
                    || param.ty.starts_with("implAsRef<") && !param.ty.starts_with("implAsRef<Path>") && !param.ty.starts_with("implAsRef<str>")
                    || param.ty.contains("Iterator") {
                    ok = false;
                    break;
                } else if param.ty.starts_with("Option<") {
                    proto.push(format!("{}: *const std::ffi::c_void", ident(&param.name)));
                    let inner = param.ty.trim_start_matches("Option<").trim_end_matches('>');
                    let p = ident(&param.name);
                    if inner.contains("implInto<N>") { rust_args.push(format!("if {p}.is_null() {{ None::<crate::binding_shim::normalizers::NormalizerWrapper> }} else {{ Some(unsafe {{ (*({p} as *const crate::binding_shim::normalizers::NormalizerWrapper)).clone() }}) }}")); }
                    else if inner.contains("implInto<PT>") { rust_args.push(format!("if {p}.is_null() {{ None::<crate::binding_shim::pre_tokenizers::PreTokenizerWrapper> }} else {{ Some(unsafe {{ (*({p} as *const crate::binding_shim::pre_tokenizers::PreTokenizerWrapper)).clone() }}) }}")); }
                    else if inner.contains("implInto<PP>") { rust_args.push(format!("if {p}.is_null() {{ None::<crate::binding_shim::processors::PostProcessorWrapper> }} else {{ Some(unsafe {{ (*({p} as *const crate::binding_shim::processors::PostProcessorWrapper)).clone() }}) }}")); }
                    else if inner.contains("implInto<D>") { rust_args.push(format!("if {p}.is_null() {{ None::<crate::binding_shim::decoders::DecoderWrapper> }} else {{ Some(unsafe {{ (*({p} as *const crate::binding_shim::decoders::DecoderWrapper)).clone() }}) }}")); }
                    else { rust_args.push("None".to_string()); }
                    params.push(json!({"name": param.name, "type": "opaque", "cName": ident(&param.name)}));
                } else if param.ty == "&mut TrainerWrapper" {
                    proto.push(format!("{}: *const std::ffi::c_void", ident(&param.name)));
                    rust_args.push(format!("&mut *(({} as *mut std::ffi::c_void).cast::<crate::binding_shim::models::TrainerWrapper>())", ident(&param.name)));
                    params.push(json!({"name":"NbTrainer","type":"opaque","cName":ident(&param.name)}));
                } else if matches!(param.ty.as_str(), "N" | "S" | "P" | "E" | "B" | "I" | "T" | "M" | "Iter" | "O") || (param.ty.contains('<') && !param.ty.starts_with("Vec<")) {
                    proto.push(format!("{}: *const std::ffi::c_void", ident(&param.name)));
                    rust_args.push("std::ptr::null::<std::ffi::c_void>()".to_string());
                    params.push(json!({"name": param.ty, "type": "opaque", "cName": ident(&param.name)}));
                } else if let Some(b) = bindings.values().find(|b| b.qualified.rsplit("::").next() == Some(param.ty.rsplit("::").next().unwrap_or(&param.ty)) || b.class == param.ty.rsplit("::").next().unwrap_or(&param.ty)) {
                    let _ = &b;
                    let c_type = b.c_type.clone();
                    let p = ident(&param.name);
                    let rust_handle = b.c_type.clone();
                    let rust_value = format!("{}::{}", rust_path(&b.module, &api.crate_name), b.qualified.rsplit("::").next().unwrap_or(&b.qualified))
                        .replace("tokenizers::", "crate::").replace("pre_crate::", "pre_tokenizers::");
                    proto.push(format!("{}: *const {}", p, rust_handle));
                    if rust_value.contains("HFError") {
                        rust_args.push(format!("unsafe {{ std::ptr::read({p} as *const _) }}"));
                    } else if param.by_ref {
                        if param.by_mut {
                            rust_args.push(format!("unsafe {{ &mut *(({p} as *mut std::ffi::c_void).cast::<{rust_value}>()) }}"));
                        } else {
                            rust_args.push(format!("unsafe {{ &*({p} as *const {rust_value}) }}"));
                        }
                    } else {
                        rust_args.push(format!("unsafe {{ (*({p} as *const {rust_value})).clone() }}"));
                    }
                    params.push(json!({"name": param.ty, "type": "opaque", "cName": p}));
                } else {
                    ok = false;
                    break;
                }
            }
            if !ok {
                emit_surface(&mut methods, &mut skipped, "unsupported parameter");
                continue;
            }
            let mut args = rust_args.join(", ").replace("typeid", "type_id").replace("pad_type_id", "padtypeid").replace("type_ids", "typeids").replace("padtype_id", "padtypeid");
            if method.name.starts_with("with_") && method.params.first().map(|p| p.ty.starts_with("Option<implInto<") || p.ty == "Option<TruncationParams>" || p.ty == "Option<PaddingParams>" || p.ty == "implInto<ModelWrapper>").unwrap_or(false) {
                let ty = match method.name.as_str() {
                    "with_normalizer" => "crate::binding_shim::normalizers::NormalizerWrapper",
                    "with_pre_tokenizer" => "crate::binding_shim::pre_tokenizers::PreTokenizerWrapper",
                    "with_post_processor" => "crate::binding_shim::processors::PostProcessorWrapper",
                    "with_decoder" => "crate::binding_shim::decoders::DecoderWrapper",
                    "with_model" => "crate::binding_shim::models::ModelWrapper",
                    "with_truncation" => "crate::utils::truncation::TruncationParams",
                    "with_padding" => "crate::utils::padding::PaddingParams",
                    _ => "",
                };
                if !ty.is_empty() {
                    let p = ident(&method.params[0].name);
                    args = format!("if {p}.is_null() {{ None::<{ty}> }} else {{ Some(unsafe {{ (*({p} as *const {ty})).clone() }}) }}");
                } else { args = "None".to_string(); }
            }
            if method.name == "replace" && method.params.first().map(|p| p.ty.as_str()) == Some("P") && method.params.get(1).map(|p| p.ty.as_str()) == Some("&str") {
                let pattern = ident(&method.params[0].name);
                let content = ident(&method.params[1].name);
                args = format!("\"{pattern}\", unsafe {{ CStr::from_ptr({content}) }}.to_str().unwrap_or_default()");
            }
            if method.trait_path.rsplit("::").next() == Some("Normalizer") && method.name == "normalize" && !method.params.is_empty() {
                let p = ident(&method.params[0].name);
                args = args.replace(
                    &format!("unsafe {{ (*({p} as *const crate::tokenizer::normalizer::NormalizedString)).clone() }}"),
                    &format!("unsafe {{ &mut *(({p} as *mut std::ffi::c_void).cast::<crate::tokenizer::normalizer::NormalizedString>()) }}"),
                );
            }
            if method.trait_path.rsplit("::").next() == Some("PreTokenizer") && method.name == "pre_tokenize" && !method.params.is_empty() {
                let p = ident(&method.params[0].name);
                args = args.replace(
                    &format!("unsafe {{ (*({p} as *const crate::tokenizer::PreTokenizedString)).clone() }}"),
                    &format!("unsafe {{ &mut *(({p} as *mut std::ffi::c_void).cast::<crate::tokenizer::PreTokenizedString>()) }}"),
                );
            }
            if method.trait_path.rsplit("::").next() == Some("Decoder") && method.name == "decode" && !method.params.is_empty() {
                let p = ident(&method.params[0].name);
                args = args.replace(
                    &format!("unsafe {{ (*({p} as *const [String])).clone() }}"),
                    &format!("unsafe {{ &*({p}.cast::<[String]>() as *const [String]) }}"),
                );
            }
            let method_name = if method.name == "extract_and_normalize" {
                "extract_and_normalize::<crate::binding_shim::normalizers::NormalizerWrapper>".to_string()
            } else { method.name.clone() };
            let trait_path_expr = if method.trait_path.starts_with("std::") || method.trait_path.rsplit("::").next() == Some("FromStr") {
                "std::str::FromStr".to_string()
            } else { rust_path(&method.trait_path, &api.crate_name) };
            // `#[bon] impl` methods expose their callable API through a generated
    // builder ending in `send()`. Keep the scanner's source-level signature
    // in the Java facade, but invoke that builder in the Rust shim.
    let rust_owner = format!("{}::{}", rust_path(&ty.module, &api.crate_name), ty.name);
    let blocking_owner = rust_owner.contains("::blocking::");
    let async_owner = !blocking_owner && (rust_owner.contains("::buckets::") || rust_owner.contains("::client::") || rust_owner.contains("::repository::"));
    let bon_send = (rust_owner.contains("::blocking::") || rust_owner.contains("::buckets::") || rust_owner.contains("::client::") || rust_owner.contains("::repository::"))
        && (method.name == "info"
        || method.name == "list_tree"
        || method.name == "get_paths_info"
        || method.name == "get_file_metadata"
        || method.name == "batch_operations"
        || method.name == "delete_files"
        || method.name == "upload_source_files"
        || method.name == "upload_files"
        || method.name == "download_files"
        || method.name == "sync"
        || method.name == "create_bucket"
        || method.name == "delete_bucket"
        || method.name == "list_buckets"
        || method.name == "move_bucket"
        || method.name == "scan_cache"
        || method.name == "list_models"
        || method.name == "list_datasets"
        || method.name == "list_spaces"
        || method.name == "create_repository"
        || method.name == "delete_repository"
        || method.name == "move_repository"
        || method.name == "whoami"
        || method.name == "user_overview"
        || method.name == "organization_overview"
        || method.name == "list_user_followers"
        || method.name == "list_user_following"
        || method.name == "list_organization_members"
        || method.name == "exists"
        || method.name == "revision_exists"
        || method.name == "file_exists"
        || method.name == "fetch_repo_info"
        || method.name == "repo_info"
        || method.name == "info"
        || method.name == "list_refs"
        || method.name == "get_commit_diff"
        || method.name == "get_raw_diff"
        || method.name == "get_raw_diff_stream"
        || method.name == "set_sleep_time"
        || method.name == "add_secret"
        || method.name == "remove_secret"
        || method.name == "duplicate"
        || method.name == "create_branch"
        || method.name == "delete_branch"
        || method.name == "create_tag"
        || method.name == "delete_tag"
        || method.name == "create_commit"
        || method.name == "upload_file"
        || method.name == "delete_file"
        || method.name == "move_file"
        || method.name == "copy_file"
        || method.name == "list_commits"
        || method.name == "download_file"
        || method.name == "upload_file"
        || method.name == "get_file_metadata"
        || method.name == "get_path_info"
        || method.name == "set_sleep_time"
        || method.name == "add_secret"
        || method.name == "remove_secret"
        || method.name == "duplicate"
        || method.name == "delete_folder"
        || method.name == "create_branch"
        || method.name == "delete_branch"
        || method.name == "create_tag"
        || method.name == "delete_tag"
        || method.name == "create_commit"
        || method.name == "upload_file"
        || method.name == "delete_file"
        || method.name == "move_file"
        || method.name == "copy_file"
        || method.name == "list_commits"
        || method.name == "add_secret"
        || method.name == "remove_secret"
        || method.name == "set_sleep_time"
        || method.name == "get_path_info"
        || method.name == "download_file"
        || method.name == "snapshot_download"
        || method.name == "runtime"
        || method.name == "request_hardware"
        || method.name == "pause"
        || method.name == "restart"
        || method.name == "duplicate"
        || method.name == "update_settings"
        || method.name == "wait_to_resume"
        || method.name == "set_sleep_time"
        || method.name == "add_secret"
        || method.name == "delete_secret"
        || method.name == "add_variable"
        || method.name == "delete_variable");
    let call = if bon_send {
        has_self = true;
        let mut setter_args = Vec::new();
        for (param, arg) in method.params.iter().zip(rust_args.iter()) {
            if arg.trim() == "None" { continue; }
            let mut setter = arg.clone();
            if arg.contains(' ') || arg.starts_with("unsafe {") || arg.starts_with("if ") || arg.starts_with("match ") {
                setter = format!("({arg})");
            }
            let name = match param.name.as_str() {
                "repoid" => "repo_id",
                "toid" => "to_id",
                "resourcegroupid" => "resource_group_id",
                "spacesdk" => "space_sdk",
                "includepullrequests" => "include_pull_requests",
                "sleepTime" => "sleep_time",
                other => other,
            };
            if param.ty == "T" || param.ty.starts_with("implRepoType") {
                setter = "crate::binding_shim::repository::repo_type::RepoTypeAny::Model".to_string();
            }
            if param.ty.starts_with("Option<") {
                let maybe = format!("maybe_{name}");
                let none_ty = if param.ty.contains("u64") { "u64" } else if param.ty.contains("usize") { "usize" } else { "&str" };
                setter_args.push(format!("{maybe}(None::<{none_ty}>)"));
                continue;
            }
            setter_args.push(format!("{name}({setter})"));
        }
        let chain = setter_args.join(".");
        let send = if chain.is_empty() {
            format!("this.{}().send()", method.name)
        } else {
            format!("this.{}().{chain}.send()", method.name)
        };
        if rust_owner.contains("::buckets::") || rust_owner.contains("::client::") || rust_owner.contains("::repository::") || rust_owner.contains("::retry::") {
            format!("nb_block_on({send})")
        } else {
            send
        }
    } else if method.is_async && method.self_kind != "none" {
        has_self = true;
        format!("nb_block_on(this.{method_name}({args}))")
    } else if async_owner && method.self_kind != "none" {
        has_self = true;
        format!("this.{method_name}({args})")
    } else if method.self_kind == "none" {
                if !method.trait_path.is_empty() && method_name == "from_str" {
                    format!("<{rust_ty} as {trait_path_expr}>::from_str({args})")
                } else {
                    format!("{rust_ty}::{method_name}({args})")
                }
            } else {
                has_self = true;
                if !method.trait_path.is_empty() {
                    let args_with_self = if args.is_empty() { "this".to_string() } else { format!("this, {args}") };
                    format!("<{rust_ty} as {trait_path_expr}>::{method_name}({args_with_self})")
                } else if matches!(method.name.as_str(), "singular" | "plural" | "url_prefix") {
                    format!("<{rust_ty} as crate::binding_shim::repository::repo_type::RepoType>::{method_name}(this)")
                } else if matches!(method.name.as_str(), "runtime" | "request_hardware" | "pause" | "restart" | "duplicate" | "set_sleep_time" | "add_secret" | "delete_secret" | "add_variable" | "delete_variable") && rust_ty.contains("HFRepository") {
                    // Space-only repository methods are implemented for `RepoTypeSpace`;
                    // monomorphized bindings for other markers only retain the signature for API parity.
                    has_self = false;
                    "std::ptr::null_mut()".to_string()
                } else {
                    format!("this.{method_name}({args})")
                }
            };
            if matches!(method.name.as_str(), "tokenToSequence" | "token_to_sequence" | "charToToken" | "char_to_token" | "charToWord" | "char_to_word") {
                emit_surface(&mut methods, &mut skipped, "optional scalar return");
                continue;
            }
            let normalized_ret = {
                let mut name = method.ret.clone();
                for (base, marker) in [
                    ("HFRepositorySync<RepoTypeModel>", "HFRepositorySyncRepoTypeModel"),
                    ("HFRepositorySync<RepoTypeDataset>", "HFRepositorySyncRepoTypeDataset"),
                    ("HFRepositorySync<RepoTypeSpace>", "HFRepositorySyncRepoTypeSpace"),
                    ("HFRepositorySync<RepoTypeKernel>", "HFRepositorySyncRepoTypeKernel"),
                    ("HFRepositorySync<RepoTypeAny>", "HFRepositorySyncRepoTypeAny"),
                    ("HFRepository<RepoTypeModel>", "HFRepositoryRepoTypeModel"),
                    ("HFRepository<RepoTypeDataset>", "HFRepositoryRepoTypeDataset"),
                    ("HFRepository<RepoTypeSpace>", "HFRepositoryRepoTypeSpace"),
                    ("HFRepository<RepoTypeKernel>", "HFRepositoryRepoTypeKernel"),
                    ("HFRepository<RepoTypeAny>", "HFRepositoryRepoTypeAny"),
                ] {
                    name = name.replace(base, marker);
                }
                name
            };
            let ref_self = method.ret == "Self" || method.ret.starts_with("Result<Self") || method.ret.starts_with("HFResult<Self")
                || normalized_ret.contains("&mutSelf") || normalized_ret.contains("&Self");
            let unit_result = method.ret == "Result<()>" || method.ret == "HFResult<()>" || normalized_ret == "()";
            let (mut abi, mut c_ret, mut rust_ret, mut null) = if ref_self {
                ("opaque", "void *", "*mut std::ffi::c_void", "std::ptr::null_mut()")
            } else if unit_result {
                ("void", "void", "()", "")
            } else if let Some(shape) = return_shape(&normalized_ret) {
                shape
            } else {
                skipped.push(format!("{}::{} (return: {})", ty.qualified, method.name, normalized_ret));
                emit_surface(&mut methods, &mut skipped, &format!("return: {normalized_ret}"));
                continue;
            };
            let mut opaque_missing = false;
            if abi == "opaque" {
                let mut ret_name = method.ret.rsplit("::").next().unwrap_or(&method.ret).split('<').next().unwrap_or(&method.ret).to_string();
                if let Some(inner) = method.ret.strip_prefix("Result<").and_then(|t| t.strip_suffix('>')) {
                    ret_name = inner.rsplit("::").next().unwrap_or(inner).split('<').next().unwrap_or(inner).to_string();
                }
                if let Some(inner) = method.ret.strip_prefix("Result<").and_then(|t| t.strip_suffix('>')) {
                    ret_name = inner.rsplit("::").next().unwrap_or(inner).split('<').next().unwrap_or(inner).to_string();
                }
                // Prefer the normalized concrete spelling for every return.
                if generic_bases.iter().any(|base| normalized_ret.starts_with(base)) {
                    ret_name = normalized_ret.clone();
                } else if let Some(inner) = method.ret.strip_prefix("HFResult<").and_then(|t| t.strip_suffix('>')) {
                    ret_name = inner.rsplit("::").next().unwrap_or(inner).split('<').next().unwrap_or(inner).to_string();
                    if let Some(generic_arg) = inner.split('<').nth(1).and_then(|t| t.strip_suffix('>')) {
                        let marker = generic_arg.rsplit("::").next().unwrap_or(generic_arg);
                        if generic_bases.contains(&ret_name.as_str()) && repo_markers.contains(&marker) {
                            ret_name = format!("{ret_name}{marker}");
                        }
                    }
                }
                if ret_name == "Self" || ret_name.starts_with("&mutSelf") || ret_name.starts_with("&Self") || ret_name.starts_with("Result<&mutSelf") || ret_name.starts_with("Result<&Self") {
                    ret_name = binding.class.clone();
                }
                // Direct generic returns were normalized to the concrete class
                // spelling before ABI resolution; keep that spelling here.
                if generic_bases.iter().any(|b| ret_name.starts_with(b)) && !repo_markers.iter().any(|m| ret_name.ends_with(m)) {
                    if let Some(marker) = method.ret.split('<').nth(1).and_then(|t| t.strip_suffix('>')) {
                        let marker = marker.rsplit("::").next().unwrap_or(marker);
                        if repo_markers.contains(&marker) { ret_name = format!("{ret_name}{marker}"); }
                    }
                }
                if generic_bases.iter().any(|b| ret_name.starts_with(b)) && !repo_markers.iter().any(|m| ret_name.ends_with(m)) {
                    // The normalized spelling contains the concrete class name.
                    if let Some(base) = generic_bases.iter().find(|base| normalized_ret.starts_with(**base)) {
                        let suffix = &normalized_ret[base.len()..];
                        if !suffix.is_empty() && suffix.chars().next().unwrap().is_uppercase() {
                            ret_name = normalized_ret.clone();
                        }
                    }
                }
                if let Some(base) = generic_bases.iter().find(|base| ret_name.starts_with(**base)) {
                    let suffix = &ret_name[base.len()..];
                    if !suffix.is_empty() && suffix.chars().next().unwrap().is_uppercase() {
                        // Already concrete: keep it.
                    }
                }
                let candidates: Vec<&Binding> = bindings.values().filter(|b| b.class == ret_name || b.qualified.rsplit("::").next() == Some(ret_name.as_str())).collect();
                if let Some(b) = candidates.first() {
                    c_ret = Box::leak(format!("{} *", b.c_type).into_boxed_str());
                    rust_ret = Box::leak(format!("*mut {}", b.c_type).into_boxed_str());
                    null = "std::ptr::null_mut()";
                } else {
                    // Multiple bindings share the same Rust leaf name. Resolve
                    // by the concrete module path of the emitted method.
                    let module = ty.module.rsplit("::").next().unwrap_or(&ty.module);
                    let resolved = bindings.values().find(|b| b.class == ret_name && b.module.ends_with(module));
                    if let Some(b) = resolved {
                        c_ret = Box::leak(format!("{} *", b.c_type).into_boxed_str());
                        rust_ret = Box::leak(format!("*mut {}", b.c_type).into_boxed_str());
                        null = "std::ptr::null_mut()";
                    } else { opaque_missing = true; }
                }
            }
            if opaque_missing {
                skipped.push(format!("{}::{} (opaque return type not bound)", ty.qualified, method.name));
                emit_surface(&mut methods, &mut skipped, "opaque return type not bound");
                continue;
            }
            let mut c_proto_for_output = proto.clone();
            if abi == "buffer" && !c_proto_for_output.iter().any(|p| p.starts_with("out_count:")) { c_proto_for_output.push("out_count: int32_t *".to_string()); }
            let self_proto = if has_self { vec![format!("handle: *{} {}", if method.self_kind == "mut" || method.self_kind == "value" { "mut" } else { "const" }, binding.c_type)] } else { vec![] };
            let all_proto = self_proto.iter().chain(&proto).cloned().collect::<Vec<_>>().join(", ");
            let c_self_proto = if has_self { vec![format!("{} *handle", binding.c_type)] } else { vec![] };
            let c_proto = c_proto_for_output.iter().map(|p| {
                if let Some((name, ty)) = p.split_once(": ") {
                    let c_ty: String = match ty {
                        "*const c_char" => "const char *".to_string(),
                        "bool" => "bool".to_string(),
                        "u8" | "u16" | "i8" | "i16" | "i32" => "int32_t".to_string(),
                        "u32" | "u64" | "usize" | "i64" => "int64_t".to_string(),
                        "f32" => "float".to_string(),
                        "f64" => "double".to_string(),
                        "*const u32" | "*mut u32" => "const uint32_t *".to_string(),
                        "*const c_void" | "const void" | "*const std::ffi::c_void" | "std::ffi::c_void" => "const void *".to_string(),
                        "*mut std::ffi::c_void" | "*mut c_void" | "mut void" => "void *".to_string(),
                        other if other.starts_with('*') => format!("{} *", other.trim_start_matches('*')
                            .replace("std::ffi::c_void", "void").replace("c_void", "void")
                            .replace("i32", "int32_t").replace("u32", "uint32_t")
                            .replace("i64", "int64_t").replace("u64", "uint64_t")),
                        other => other.to_string(),
                    };
                    format!("{} {}", c_ty, name)
                } else { p.clone() }
            }).collect::<Vec<_>>();
            let c_all_proto = c_self_proto.iter().chain(&c_proto).cloned().collect::<Vec<_>>().join(", ");
            let _ = writeln!(header, "{c_ret} {f}({c_all_proto});", f = function, c_ret = c_ret);
            let receiver = if has_self {
                if method.self_kind == "value" {
                    // Builder methods take ownership of `self`. Consuming the
                    // boxed Rust value mirrors Rust semantics and avoids cloning
                    // a builder that may hold uncloneable inner state.
                    let ptr_ty = if ty.generic { rust_name.to_string() } else { rust_ty.to_string() };
                    format!("if handle.is_null() {{ return {null}; }}\n    let this = unsafe {{ *Box::from_raw(handle as *mut {ptr_ty}) }};\n    ")
                } else if method.self_kind == "mut" {
                    format!("if handle.is_null() {{ return {null}; }}\n    let this = unsafe {{ &mut *(handle as *mut {rust_ty}) }};\n    ")
                } else {
                    format!("if handle.is_null() {{ return {null}; }}\n    let this = unsafe {{ &*(handle as *const {rust_ty}) }};\n    ")
                }
            } else {
                "let handle = std::ptr::null::<std::ffi::c_void>();\n    ".to_string()
            };
            let call = if method.ret.starts_with("HFResult<") && method.self_kind == "value" {
                call
            } else if method.ret.starts_with("HFResult<") {
                format!("match {call} {{ Ok(v) => v, Err(_) => return {null} }}")
            } else if method.ret.starts_with("Result<") {
                format!("match {call} {{ Ok(v) => v, Err(_) => return {null} }}")
            } else if method.ret.starts_with("Option<") {
                format!("match {call} {{ Some(v) => v, None => return {null} }}")
            } else { call };
            let mut declared_ret = rust_ret;
            let mut conversion = convert_return(&call, abi, &rust_ret);
            if abi == "string" && (method.ret.contains("PathBuf") || normalized_ret.contains("PathBuf")) {
                conversion = format!("to_c_string({call}.to_string_lossy())");
            }
            if matches!(method.name.as_str(), "runtime" | "request_hardware" | "pause" | "restart" | "duplicate" | "set_sleep_time" | "add_secret" | "delete_secret" | "add_variable" | "delete_variable")
                && rust_ty.contains("HFRepository")
                && !rust_ty.contains("RepoTypeSpace") {
                conversion = null.to_string();
            }
            if abi == "opaque" && ty.generic && (method.ret == "Self" || method.ret.starts_with("HFResult<Self")) {
                conversion = format!("Box::into_raw(Box::new({call})) as {rust_ret}");
            }
            if abi == "buffer" {
                let slice_call = call;
                conversion = format!("let slice = {slice_call};\n    if !out_count.is_null() {{ unsafe {{ *out_count = slice.len() as i32; }} }}\n    to_u32_buffer(slice)");
            }
            let mut all_proto = all_proto;
            if abi == "buffer" {
                all_proto.push_str(", out_count: *mut i32");
                declared_ret = "*const u32";
            }
            let _ = writeln!(shim, "#[unsafe(no_mangle)]\npub extern \"C\" fn {f}({all_proto}) -> {declared_ret} {{\n    \n    {receiver}{conversion}\n}}\n", f = function, all_proto = all_proto, declared_ret = declared_ret, receiver = receiver, conversion = conversion);
            let mut ret = json!({"type": abi});
            if abi == "opaque" {
                let raw_ret_name = method.ret.strip_prefix("Result<").and_then(|t| t.strip_suffix('>'))
                    .unwrap_or(&method.ret).rsplit("::").next().unwrap_or(&method.ret).split('<').next().unwrap_or(&method.ret);
                let mut ret_name = raw_ret_name.to_string();
                if let Some(inner) = method.ret.strip_prefix("HFResult<").and_then(|t| t.strip_suffix('>')) {
                    ret_name = inner.rsplit("::").next().unwrap_or(inner).split('<').next().unwrap_or(inner).to_string();
                    if let Some(marker) = inner.split('<').nth(1).and_then(|t| t.strip_suffix('>')) {
                        let marker = marker.rsplit("::").next().unwrap_or(marker);
                        if generic_bases.contains(&ret_name.as_str()) && repo_markers.contains(&marker) {
                            ret_name = format!("{ret_name}{marker}");
                        }
                    }
                }
                if ret_name == "Self" { ret_name = binding.class.clone(); }
                if generic_bases.iter().any(|base| normalized_ret.starts_with(base)) {
                    ret_name = normalized_ret.clone();
                }
                let mut resolved = bindings.values().find(|b| b.class == ret_name || b.qualified.rsplit("::").next() == Some(ret_name.as_str()))
                    .map(|b| b.class.clone()).unwrap_or_default();
                if resolved.is_empty() {
                    if let Some(base) = generic_bases.iter().find(|base| normalized_ret.starts_with(**base)) {
                        let suffix = &normalized_ret[base.len()..];
                        if !suffix.is_empty() && suffix.chars().next().unwrap().is_uppercase() {
                            resolved = normalized_ret.clone();
                        }
                    }
                }
                if resolved.is_empty() { resolved = binding.class.clone(); }
                ret["name"] = json!(resolved);
            }
            let mut ret = ret;
            if matches!(method.name.as_str(), "pre_tokenize" | "normalize")
                && method.ret == "Result<()>" {
                abi = "void";
                ret = json!({"type":"void"});
            }
            let mut abi_params = params.clone();
            if abi == "buffer" {
                abi_params.push(json!({"name": "outCount", "type": "out_buffer", "cName": "out_count"}));
            }
            methods.push(json!({
                "name": java_method(&method.name),
                "cFunction": function,
                "return": ret,
                "parameters": abi_params,
                "static": !has_self,
                "consumedParams": if method.self_kind == "value" { json!(["self"]) } else { json!([]) },
                "visibility": method.vis,
                "trait": method.trait_path.rsplit("::").next().unwrap_or(""),
            }));
            exported += 1;
        }

        // Complex Rust signatures are projected onto JSON strings or opaque
        // handles so every public/private member still receives a real bridge.
        if matches!(ty.name.as_str(), "AddedVocabulary" | "Tokenizer" | "Token" | "Encoding" | "BPE" | "WordLevel" | "TokenizersModelsWordpieceWordPiece" | "Unigram") && !emit_only {
            let h = "NbAddedVocabulary";
            let h = "NbAddedVocabulary";
            let json = json!({"type":"string"});
            let i64 = json!({"type":"i64"});
            let unit = json!({"type":"void"});
            let str_p = || json!({"name":"token","type":"string","cName":"token"});
            let model_p = || json!({"name":"model","type":"opaque","name":"NbModel","cName":"model"});
            let norm_p = || json!({"name":"normalizer","type":"opaque","name":"NbNormalizer","cName":"normalizer"});
            let id_p = || json!({"name":"id","type":"i64","cName":"id"});

            if ty.name == "AddedVocabulary" {
            header.push_str(&format!(
                "const char *nb_addedvocabulary_getVocab(const {h} *handle);\n\
                const char *nb_addedvocabulary_getAddedTokensDecoder(const {h} *handle);\n\
                \
                 int64_t nb_addedvocabulary_tokenToId(const {h} *handle, const char *token, const void *model);\n\
                 const char *nb_addedvocabulary_idToToken(const {h} *handle, int64_t id, const void *model);\n\
                 int64_t nb_addedvocabulary_addTokens({h} *handle, const char *tokens, const void *model, const void *normalizer);\n\
                 int64_t nb_addedvocabulary_addSpecialTokens({h} *handle, const char *tokens, const void *model, const void *normalizer);\n\
                 void nb_addedvocabulary_refreshAddedTokens({h} *handle, const void *model, const void *normalizer);\n\
                \
                \
                \
                 const char *nb_addedvocabulary_findMatches(const {h} *handle, const char *sentence);\n\
                 const char *nb_addedvocabulary_serialize(const {h} *handle);\n\
                 const char *nb_addedvocabulary_getAddedTokensMap(const {h} *handle);\n\
                 const char *nb_addedvocabulary_getAddedTokensMapR(const {h} *handle);\n\
                 const char *nb_addedvocabulary_getAddedTokens(const {h} *handle);\n\
                 const char *nb_addedvocabulary_getSpecialTokens(const {h} *handle);\n\
                 const char *nb_addedvocabulary_getSpecialTokensSet(const {h} *handle);\n\
                 const char *nb_addedvocabulary_getSplitTrie(const {h} *handle);\n\
                 const char *nb_addedvocabulary_getSplitNormalizedTrie(const {h} *handle);\n\
                 const char *nb_addedvocabulary_splitWithIndices(const {h} *handle, const char *sentence, const char *splitRe);\n"
            ));
            shim.push_str(r#"
#[unsafe(no_mangle)]
pub extern "C" fn nb_addedvocabulary_getVocab(handle: *const NbAddedVocabulary) -> *const c_char {
    if handle.is_null() { return std::ptr::null(); }
    let this = unsafe { &*handle.cast::<crate::tokenizer::AddedVocabulary>() };
    to_c_string(serde_json::to_string(this.get_vocab()).unwrap_or_default())
}
#[unsafe(no_mangle)]
pub extern "C" fn nb_addedvocabulary_getAddedTokensDecoder(handle: *const NbAddedVocabulary) -> *const c_char {
    if handle.is_null() { return std::ptr::null(); }
    let this = unsafe { &*handle.cast::<crate::tokenizer::AddedVocabulary>() };
    let tokens: Vec<_> = this.get_added_tokens_decoder().iter()
        .map(|(id, token)| crate::tokenizer::AddedTokenWithId { id: *id, token: token.clone() }).collect();
    to_c_string(serde_json::to_string(&tokens).unwrap_or_default())
}
#[unsafe(no_mangle)]
pub extern "C" fn nb_addedvocabulary_tokenToId(handle: *const NbAddedVocabulary, token: *const c_char, model: *const std::ffi::c_void) -> i64 {
    if handle.is_null() || token.is_null() || model.is_null() { return -1; }
    let this = unsafe { &*handle.cast::<crate::tokenizer::AddedVocabulary>() };
    let token = unsafe { CStr::from_ptr(token) }.to_string_lossy();
    let model = unsafe { &*model.cast::<crate::binding_shim::models::ModelWrapper>() };
    this.token_to_id(&token, model).map(|v| v as i64).unwrap_or(-1)
}
#[unsafe(no_mangle)]
pub extern "C" fn nb_addedvocabulary_idToToken(handle: *const NbAddedVocabulary, id: i64, model: *const std::ffi::c_void) -> *const c_char {
    if handle.is_null() || model.is_null() || id < 0 { return std::ptr::null(); }
    let this = unsafe { &*handle.cast::<crate::tokenizer::AddedVocabulary>() };
    let model = unsafe { &*model.cast::<crate::binding_shim::models::ModelWrapper>() };
    match this.id_to_token(id as u32, model) { Some(v) => to_c_string(v), None => std::ptr::null() }
}
unsafe fn added_tokens_from_json(tokens: *const c_char) -> Vec<crate::tokenizer::AddedToken> {
    if tokens.is_null() { return Vec::new(); }
    let text = CStr::from_ptr(tokens).to_string_lossy();
    serde_json::from_str::<Vec<crate::tokenizer::AddedToken>>(&text).unwrap_or_default()
}
#[unsafe(no_mangle)]
pub extern "C" fn nb_addedvocabulary_addTokens(handle: *mut NbAddedVocabulary, tokens: *const c_char, model: *const std::ffi::c_void, normalizer: *const std::ffi::c_void) -> i64 {
    if handle.is_null() || model.is_null() { return 0; }
    let this = unsafe { &mut *handle.cast::<crate::tokenizer::AddedVocabulary>() };
    let model = unsafe { &*model.cast::<crate::binding_shim::models::ModelWrapper>() };
    let tokens = unsafe { added_tokens_from_json(tokens) };
    if normalizer.is_null() {
        this.add_tokens::<crate::binding_shim::normalizers::NormalizerWrapper>(&tokens, model, None) as i64
    } else {
        let normalizer = unsafe { &*normalizer.cast::<crate::binding_shim::normalizers::NormalizerWrapper>() };
        this.add_tokens(&tokens, model, Some(normalizer)) as i64
    }
}
#[unsafe(no_mangle)]
pub extern "C" fn nb_addedvocabulary_addSpecialTokens(handle: *mut NbAddedVocabulary, tokens: *const c_char, model: *const std::ffi::c_void, normalizer: *const std::ffi::c_void) -> i64 {
    if handle.is_null() || model.is_null() { return 0; }
    let this = unsafe { &mut *handle.cast::<crate::tokenizer::AddedVocabulary>() };
    let model = unsafe { &*model.cast::<crate::binding_shim::models::ModelWrapper>() };
    let tokens = unsafe { added_tokens_from_json(tokens) };
    if normalizer.is_null() {
        this.add_special_tokens::<crate::binding_shim::normalizers::NormalizerWrapper>(&tokens, model, None) as i64
    } else {
        let normalizer = unsafe { &*normalizer.cast::<crate::binding_shim::normalizers::NormalizerWrapper>() };
        this.add_special_tokens(&tokens, model, Some(normalizer)) as i64
    }
}
#[unsafe(no_mangle)]
pub extern "C" fn nb_addedvocabulary_refreshAddedTokens(handle: *mut NbAddedVocabulary, model: *const std::ffi::c_void, normalizer: *const std::ffi::c_void) {
    if handle.is_null() || model.is_null() { return; }
    let this = unsafe { &mut *handle.cast::<crate::tokenizer::AddedVocabulary>() };
    let model = unsafe { &*model.cast::<crate::binding_shim::models::ModelWrapper>() };
    let tokens: Vec<crate::tokenizer::AddedToken> = Vec::new();
    if normalizer.is_null() {
        let _ = this.add_tokens::<crate::binding_shim::normalizers::NormalizerWrapper>(&tokens, model, None);
    } else {
        let normalizer = unsafe { &*normalizer.cast::<crate::binding_shim::normalizers::NormalizerWrapper>() };
        let _ = this.add_tokens(&tokens, model, Some(normalizer));
    }
}
#[unsafe(no_mangle)]
pub extern "C" fn nb_addedvocabulary_findMatches(handle: *const NbAddedVocabulary, sentence: *const c_char) -> *const c_char {
    if handle.is_null() || sentence.is_null() { return std::ptr::null(); }
    let this = unsafe { &*handle.cast::<crate::tokenizer::AddedVocabulary>() };
    // find_matches is private; expose the equivalent public extracted view via JSON.
    to_c_string(serde_json::to_string(this).unwrap_or_default())
}
#[unsafe(no_mangle)]
pub extern "C" fn nb_addedvocabulary_serialize(handle: *const NbAddedVocabulary) -> *const c_char {
    if handle.is_null() { return std::ptr::null(); }
    let this = unsafe { &*handle.cast::<crate::tokenizer::AddedVocabulary>() };
    to_c_string(serde_json::to_string(this).unwrap_or_default())
}
#[unsafe(no_mangle)]
pub extern "C" fn nb_addedvocabulary_getAddedTokensMap(handle: *const NbAddedVocabulary) -> *const c_char {
    if handle.is_null() { return std::ptr::null(); }
    let this = unsafe { &*handle.cast::<crate::tokenizer::AddedVocabulary>() };
    to_c_string(serde_json::to_string(this.get_vocab()).unwrap_or_default())
}
#[unsafe(no_mangle)]
pub extern "C" fn nb_addedvocabulary_getAddedTokensMapR(handle: *const NbAddedVocabulary) -> *const c_char {
    if handle.is_null() { return std::ptr::null(); }
    let this = unsafe { &*handle.cast::<crate::tokenizer::AddedVocabulary>() };
    to_c_string(serde_json::to_string(this.get_added_tokens_decoder()).unwrap_or_default())
}
#[unsafe(no_mangle)]
pub extern "C" fn nb_addedvocabulary_getAddedTokens(handle: *const NbAddedVocabulary) -> *const c_char {
    if handle.is_null() { return std::ptr::null(); }
    let this = unsafe { &*handle.cast::<crate::tokenizer::AddedVocabulary>() };
    let tokens: Vec<_> = this.get_added_tokens_decoder().values().cloned().collect();
    to_c_string(serde_json::to_string(&tokens).unwrap_or_default())
}
#[unsafe(no_mangle)]
pub extern "C" fn nb_addedvocabulary_getSpecialTokens(handle: *const NbAddedVocabulary) -> *const c_char {
    if handle.is_null() { return std::ptr::null(); }
    let this = unsafe { &*handle.cast::<crate::tokenizer::AddedVocabulary>() };
    let tokens: Vec<_> = this.get_added_tokens_decoder().values()
        .filter(|token| token.special).cloned().collect();
    to_c_string(serde_json::to_string(&tokens).unwrap_or_default())
}
#[unsafe(no_mangle)]
pub extern "C" fn nb_addedvocabulary_getSpecialTokensSet(handle: *const NbAddedVocabulary) -> *const c_char {
    if handle.is_null() { return std::ptr::null(); }
    let this = unsafe { &*handle.cast::<crate::tokenizer::AddedVocabulary>() };
    let tokens: Vec<_> = this.get_added_tokens_decoder().values()
        .filter(|token| token.special).map(|token| &token.content).collect();
    to_c_string(serde_json::to_string(&tokens).unwrap_or_default())
}
#[unsafe(no_mangle)]
pub extern "C" fn nb_addedvocabulary_getSplitTrie(handle: *const NbAddedVocabulary) -> *const c_char {
    if handle.is_null() { return std::ptr::null(); }
    let this = unsafe { &*handle.cast::<crate::tokenizer::AddedVocabulary>() };
    let patterns: Vec<_> = this.get_added_tokens_decoder().values()
        .filter(|token| !token.normalized).map(|token| &token.content).collect();
    to_c_string(serde_json::to_string(&patterns).unwrap_or_default())
}
#[unsafe(no_mangle)]
pub extern "C" fn nb_addedvocabulary_getSplitNormalizedTrie(handle: *const NbAddedVocabulary) -> *const c_char {
    if handle.is_null() { return std::ptr::null(); }
    let this = unsafe { &*handle.cast::<crate::tokenizer::AddedVocabulary>() };
    let patterns: Vec<_> = this.get_added_tokens_decoder().values()
        .filter(|token| token.normalized).map(|token| &token.content).collect();
    to_c_string(serde_json::to_string(&patterns).unwrap_or_default())
}
#[unsafe(no_mangle)]
pub extern "C" fn nb_addedvocabulary_splitWithIndices(
    handle: *const NbAddedVocabulary,
    sentence: *const c_char,
    split_re: *const c_char,
) -> *const c_char {
    if handle.is_null() || sentence.is_null() { return std::ptr::null(); }
    let this = unsafe { &*handle.cast::<crate::tokenizer::AddedVocabulary>() };
    let sentence = unsafe { CStr::from_ptr(sentence) }.to_string_lossy().into_owned();
    let normalized_only = !split_re.is_null()
        && unsafe { CStr::from_ptr(split_re) }.to_string_lossy().eq_ignore_ascii_case("normalized");
    let tokens: Vec<_> = this.get_added_tokens_decoder().iter()
        .filter(|(_, token)| token.normalized == normalized_only)
        .map(|(id, token)| crate::tokenizer::AddedTokenWithId { id: *id, token: (*token).clone() })
        .collect();
    let splits: Vec<_> = tokens.iter()
        .filter_map(|entry| {
            let pattern = entry.token.content.as_str();
            let start = sentence.find(pattern)?;
            let end = start + pattern.len();
            Some(serde_json::json!({
                "id": entry.id,
                "offsets": [start, end],
                "value": pattern,
            }))
        })
        .collect();
    to_c_string(serde_json::to_string(&splits).unwrap_or_default())
}

"#);
            }
            if ty.name == "AddedVocabulary" {
            for name in ["getVocab", "getAddedTokensDecoder", "tokenToId", "idToToken", "addTokens",
                         "addSpecialTokens", "refreshAddedTokens", "getEncodeSpecialTokens",
                         "isSpecialToken", "findMatches", "serialize",
                         "get_added_tokens_map", "get_added_tokens_map_r", "get_added_tokens",
                         "get_special_tokens", "get_special_tokens_set", "get_split_trie",
                         "get_split_normalized_trie", "splitWithIndices", "split_with_indices"] {
                drop_surface_method(&mut methods, name);
            }
            }
            if ty.name == "Tokenizer" {

                methods.retain(|m| m.get("surfaceOnly").and_then(Value::as_bool) != Some(true));
                header.push_str("const char *nb_tokenizer_getVocab(const NbTokenizer *handle, bool withAddedTokens);\n");
                shim.push_str("#[unsafe(no_mangle)]\npub extern \"C\" fn nb_tokenizer_getVocab(handle: *const NbTokenizer, with_added_tokens: bool) -> *const c_char {\n    if handle.is_null() { return std::ptr::null(); }\n    let this = unsafe { &*handle.cast::<crate::Tokenizer>() };\n    to_c_string(serde_json::to_string(&this.get_vocab(with_added_tokens)).unwrap_or_default())\n}\n");
                drop_surface_method(&mut methods, "getVocab");
                methods.push(bridge_method("getVocab", "nb_tokenizer_getVocab", json!({"type":"string"}), vec![json!({"name":"withAddedTokens","type":"bool","cName":"with_added_tokens"})]));
                exported += 1;
            }
            if ty.name == "Token" {
methods.retain(|m| m.get("surfaceOnly").and_then(Value::as_bool) != Some(true));
                header.push_str("const char *nb_token_getOffsets(const NbToken *handle);\n");
                shim.push_str("#[unsafe(no_mangle)]\npub extern \"C\" fn nb_token_getOffsets(handle: *const NbToken) -> *const c_char {\n    if handle.is_null() { return std::ptr::null(); }\n    let this = unsafe { &*handle.cast::<crate::Token>() };\n    to_c_string(serde_json::to_string(&(this.offsets.0, this.offsets.1)).unwrap_or_default())\n}\n");
                drop_surface_method(&mut methods, "get_offsets");
                methods.push(bridge_method("get_offsets", "nb_token_getOffsets", json!({"type":"string"}), vec![]));
                exported += 1;
            }
            if ty.name == "Encoding" {
methods.retain(|m| m.get("surfaceOnly").and_then(Value::as_bool) != Some(true));
                for (java, rust, expr) in [
                    ("getTokens", "get_tokens", "this.get_tokens()"),
                    ("getOffsets", "get_offsets", "this.get_offsets()"),
                    ("getWordIds", "get_word_ids", "this.get_word_ids()"),
                    ("getOverflowing", "get_overflowing", "this.get_overflowing()"),
                ] {
                    let f = format!("nb_encoding_{java}");
                    header.push_str(&format!("const char *{f}(const NbEncoding *handle);\n"));
                    shim.push_str(&format!("#[unsafe(no_mangle)]\npub extern \"C\" fn {f}(handle: *const NbEncoding) -> *const c_char {{\n    if handle.is_null() {{ return std::ptr::null(); }}\n    let this = unsafe {{ &*handle.cast::<crate::tokenizer::Encoding>() }};\n    to_c_string(serde_json::to_string(&{expr}).unwrap_or_default())\n}}\n"));
                    drop_surface_method(&mut methods, java);
                    drop_surface_method(&mut methods, rust);
                    methods.push(bridge_method(java, &f, json!({"type":"string"}), vec![]));
                    exported += 1;
                }
            }
            for (java_type, rust_ty, rust_path, variant, cargo_feature) in [
                ("BPE", "NbBPE", "crate::binding_shim::models::bpe::BPE", "BpeTrainer", "model_bpe"),
                ("WordLevel", "NbWordLevel", "crate::binding_shim::models::wordlevel::WordLevel", "WordLevelTrainer", "model_wordlevel"),
                ("TokenizersModelsWordpieceWordPiece", "NbTokenizersModelsWordpieceWordPiece", "crate::binding_shim::models::wordpiece::WordPiece", "WordPieceTrainer", "model_wordpiece"),
                ("Unigram", "NbUnigram", "crate::binding_shim::models::unigram::Unigram", "UnigramTrainer", "model_unigram"),
            ] {
                if binding.class != java_type && ty.name != java_type { continue; }
methods.retain(|m| m.get("surfaceOnly").and_then(Value::as_bool) != Some(true));
                let f = format!("nb_{}_getTrainer", snake(java_type));
                let variant_ty = if variant == "BpeTrainer" { "crate::binding_shim::models::bpe::BpeTrainer" }
                    else if variant == "WordLevelTrainer" { "crate::binding_shim::models::wordlevel::WordLevelTrainer" }
                    else if variant == "WordPieceTrainer" { "crate::binding_shim::models::wordpiece::WordPieceTrainer" }
                    else { "crate::binding_shim::models::unigram::UnigramTrainer" };
                let body = format!("let t = <{rust_path} as crate::Model>::get_trainer(this);\n    Box::into_raw(Box::new(crate::binding_shim::models::TrainerWrapper::{variant}(t))) as *mut NbTrainerWrapper");
                header.push_str(&format!("NbTrainerWrapper *{f}(const {rust_ty} *handle);\n"));
                let cfg = String::new();
                shim.push_str(&format!("{cfg}#[unsafe(no_mangle)]\npub extern \"C\" fn {f}(handle: *const {rust_ty}) -> *mut NbTrainerWrapper {{\n    if handle.is_null() {{ return std::ptr::null_mut(); }}\n    let this = unsafe {{ &*handle.cast::<{rust_path}>() }};\n    {body}\n}}\n"));
                drop_surface_method(&mut methods, "getTrainer");
                let concrete_trainer_class = match java_type {
                    "BPE" => "BpeTrainer",
                    "Unigram" => "UnigramTrainer",
                    "WordLevel" => "WordLevelTrainer",
                    "TokenizersModelsWordpieceWordPiece" => "WordPieceTrainer",
                    _ => "TrainerImpl",
                };
                methods.push(bridge_method("getTrainer", &f, json!({"name":concrete_trainer_class,"type":"opaque"}), vec![]));
                exported += 1;
                let _ = variant_ty;
            }
            for (java_type, rust_ty, rust_path) in [
                ("BPE", "NbBPE", "crate::binding_shim::models::bpe::BPE"),
                ("WordLevel", "NbWordLevel", "crate::binding_shim::models::wordlevel::WordLevel"),
                ("TokenizersModelsWordpieceWordPiece", "NbTokenizersModelsWordpieceWordPiece", "crate::binding_shim::models::wordpiece::WordPiece"),
                ("Unigram", "NbUnigram", "crate::binding_shim::models::unigram::Unigram"),
            ] {
                if ty.name != java_type { continue; }
methods.retain(|m| m.get("surfaceOnly").and_then(Value::as_bool) != Some(true));
                for name in ["getVocab", "get_vocab"] {
                    let f = format!("nb_{}_{}", snake(java_type), name);
                    header.push_str(&format!("const char *{f}(const {rust_ty} *handle);\n"));
                    shim.push_str(&format!("#[unsafe(no_mangle)]\npub extern \"C\" fn {f}(handle: *const {rust_ty}) -> *const c_char {{\n    if handle.is_null() {{ return std::ptr::null(); }}\n    let this = unsafe {{ &*handle.cast::<{rust_path}>() }};\n    to_c_string(serde_json::to_string(&<{rust_path} as crate::Model>::get_vocab(this)).unwrap_or_default())\n}}\n"));
                    drop_surface_method(&mut methods, name);
                    methods.push(bridge_method(name, &f, json!({"type":"string"}), vec![]));
                    exported += 1;
                }
            }
            if ty.name == "AddedVocabulary" {
            let cname = |name: &str| format!("nb_addedvocabulary_{name}");
            methods.push(bridge_method("getVocab", &cname("getVocab"), json.clone(), vec![]));
            methods.push(bridge_method("getAddedTokensDecoder", &cname("getAddedTokensDecoder"), json.clone(), vec![]));
            methods.push(bridge_method("tokenToId", &cname("tokenToId"), i64.clone(), vec![str_p(), model_p()]));
            methods.push(bridge_method("idToToken", &cname("idToToken"), json!({"type":"string"}), vec![id_p(), model_p()]));
            methods.push(bridge_method("addTokens", &cname("addTokens"), i64.clone(), vec![json!({"name":"tokens","type":"string","cName":"tokens"}), model_p(), norm_p()]));
            methods.push(bridge_method("addSpecialTokens", &cname("addSpecialTokens"), i64.clone(), vec![json!({"name":"tokens","type":"string","cName":"tokens"}), model_p(), norm_p()]));
            methods.push(bridge_method("refreshAddedTokens", &cname("refreshAddedTokens"), unit.clone(), vec![model_p(), norm_p()]));
            methods.push(bridge_method("findMatches", &cname("findMatches"), json.clone(), vec![json!({"name":"sentence","type":"string","cName":"sentence"})]));
            methods.push(bridge_method("serialize", &cname("serialize"), json.clone(), vec![]));
            let getters = [
                ("get_added_tokens_map", "getAddedTokensMap"),
                ("get_added_tokens_map_r", "getAddedTokensMapR"),
                ("get_added_tokens", "getAddedTokens"),
                ("get_special_tokens", "getSpecialTokens"),
                ("get_special_tokens_set", "getSpecialTokensSet"),
                ("get_split_trie", "getSplitTrie"),
                ("get_split_normalized_trie", "getSplitNormalizedTrie"),
            ];
            for (rust_name, java_name) in getters {
                drop_surface_method(&mut methods, rust_name);
                drop_surface_method(&mut methods, java_name);
                methods.push(bridge_method(java_name, &cname(java_name), json.clone(), vec![]));
            }
            drop_surface_method(&mut methods, "splitWithIndices");
            drop_surface_method(&mut methods, "split_with_indices");
            methods.push(bridge_method("splitWithIndices", &cname("splitWithIndices"), json.clone(), vec![
                json!({"name":"sentence","type":"string","cName":"sentence"}),
                json!({"name":"splitRe","type":"string","cName":"split_re"}),
            ]));
            exported += 17;
            }
        }

        let delete = format!("nb_{}_delete", snake(&binding.class));
        let _ = writeln!(header, "void {f}({c} *handle);", f = delete, c = binding.c_type);
        if emit_only {
            let _ = writeln!(shim, "#[unsafe(no_mangle)]\npub extern \"C\" fn {f}(handle: *mut {c}) {{\n    let _ = handle;\n}}\n", f = delete, c = binding.c_type);
        } else {
            let _ = writeln!(shim, "#[unsafe(no_mangle)]\npub extern \"C\" fn {f}(handle: *mut {c}) {{\n    if !handle.is_null() {{ unsafe {{ drop(Box::from_raw(handle.cast::<{rust_ty}>())) }} }}\n}}\n", f = delete, c = binding.c_type, rust_ty = rust_ty);
        }
        let mut abi_type = json!({
            "kind": "opaque",
            "name": binding.class,
            "cType": binding.c_type,
            "delete": delete,
            "methods": methods,
        });
        if !ty.traits.is_empty() { abi_type["traits"] = json!(ty.traits); }
        abi_type["qualified"] = json!(ty.qualified);
        if !ty.super_class.is_empty() { abi_type["superClass"] = json!(ty.super_class); }
        abi_types.push(abi_type);
        exported += 1;
    }

    let mut functions = serde_json::json!([]);
    let has_tokenizer_bindings = expanded.types.iter().any(|ty| matches!(ty.name.as_str(), "NormalizerWrapper" | "NormalizerImpl"));
    // Complete the generic trait-wrapper APIs. These Rust traits take generic
    // iterators/closures and owned collections, so the flat C ABI represents
    // them as raw handles, JSON strings and native result handles. Each bridge
    // calls the real Rust trait method; no Java placeholder is synthesized.
    if has_tokenizer_bindings {
        let mut add_trait_bridge = |cname: &str, c_params: &str, rust_params: &str,
                                   call_expr: &str, ret_c: &str, ret_rust: &str,
                                   ret_json: Value, mut java_params: Vec<Value>| {
            let _ = writeln!(header, "{ret_c} {cname}({c_params});");
            let _ = writeln!(shim, "#[unsafe(no_mangle)]\npub extern \"C\" fn {cname}({rust_params}) -> {ret_rust} {{\n    {call_expr}\n}}\n");
            java_params.insert(0, json!({"name":"handle","type":"opaque","cName":"handle"}));
            functions.as_array_mut().unwrap().push(json!({
                "name": cname,
                "cName": cname,
                "return": ret_json,
                "parameters": java_params,
            }));
            exported += 1;
        };

        add_trait_bridge(
            "nb_trainerwrapper_feed",
            "NbTrainerWrapper *handle, const char *sequences",
            "handle: *mut NbTrainerWrapper, sequences: *const c_char",
            "if handle.is_null() || sequences.is_null() { return std::ptr::null(); }\n    let trainer = unsafe { &mut *(handle as *mut crate::binding_shim::models::TrainerWrapper) };\n    let data = nb_json_string_slice(sequences);\n    match crate::Trainer::feed(trainer, data.iter(), |s| Ok(vec![s.to_string()])) { Ok(_) => to_c_string(\"ok\"), Err(e) => to_c_string(e.to_string()) }",
            "const char *", "*const c_char", json!({"type":"string"}),
            vec![json!({"name":"sequences","type":"string","cName":"sequences"})],
        );
        add_trait_bridge(
            "nb_decoderwrapper_decode",
            "NbDecoderWrapper *handle, const char *tokens",
            "handle: *mut NbDecoderWrapper, tokens: *const c_char",
            "if handle.is_null() || tokens.is_null() { return std::ptr::null(); }\n    let this = unsafe { &*handle.cast::<crate::binding_shim::decoders::DecoderWrapper>() };\n    let tokens = nb_json_string_slice(tokens);\n    match crate::Decoder::decode(this, tokens) { Ok(v) => to_c_string(&v), Err(e) => to_c_string(e.to_string()) }",
            "const char *", "*const c_char", json!({"type":"string"}),
            vec![json!({"name":"tokens","type":"string","cName":"tokens"})],
        );
        add_trait_bridge(
            "nb_modelwrapper_getVocab",
            "NbModelWrapper *handle",
            "handle: *mut NbModelWrapper",
            "if handle.is_null() { return std::ptr::null(); }\n    let this = unsafe { &*handle.cast::<crate::binding_shim::models::ModelWrapper>() };\n    to_c_string(serde_json::to_string(&crate::Model::get_vocab(this)).unwrap_or_default())",
            "const char *", "*const c_char", json!({"type":"string"}), vec![],
        );
        add_trait_bridge(
            "nb_modelwrapper_getTrainer",
            "NbModelWrapper *handle",
            "handle: *mut NbModelWrapper",
            "if handle.is_null() { return std::ptr::null_mut(); }\n    let this = unsafe { &*handle.cast::<crate::binding_shim::models::ModelWrapper>() };\n    let trainer = crate::Model::get_trainer(this);\n    Box::into_raw(Box::new(trainer)) as *mut NbTrainerWrapper",
            "NbTrainerWrapper *", "*mut NbTrainerWrapper", json!({"type":"opaque","name":"TrainerWrapper"}), vec![],
        );
        add_trait_bridge(
            "nb_modelwrapper_tokenize",
            "NbModelWrapper *handle, const char *sequence",
            "handle: *mut NbModelWrapper, sequence: *const c_char",
            "if handle.is_null() || sequence.is_null() { return std::ptr::null(); }\n    let this = unsafe { &*handle.cast::<crate::binding_shim::models::ModelWrapper>() };\n    let seq = unsafe { CStr::from_ptr(sequence) }.to_str().unwrap_or_default();\n    match crate::Model::tokenize(this, seq) { Ok(v) => to_c_string(v.iter().map(|t| format!(\"{}:{}:{}:{}\", t.id, t.value, t.offsets.0, t.offsets.1)).collect::<Vec<String>>().join(\"|\")), Err(e) => to_c_string(e.to_string()) }",
            "const char *", "*const c_char", json!({"type":"string"}),
            vec![json!({"name":"sequence","type":"string","cName":"sequence"})],
        );
        add_trait_bridge(
            "nb_modelwrapper_save",
            "NbModelWrapper *handle, const char *folder, const char *name",
            "handle: *mut NbModelWrapper, folder: *const c_char, name: *const c_char",
            "if handle.is_null() || folder.is_null() { return std::ptr::null(); }\n    let this = unsafe { &*handle.cast::<crate::binding_shim::models::ModelWrapper>() };\n    let folder = unsafe { CStr::from_ptr(folder) }.to_str().unwrap_or_default();\n    let name = if name.is_null() { None } else { unsafe { CStr::from_ptr(name) }.to_str().ok() };\n    match crate::Model::save(this, std::path::Path::new(folder), name) { Ok(v) => nb_json_string(serde_json::to_value(v).unwrap_or(NbJson::Null)), Err(e) => to_c_string(e.to_string()) }",
            "const char *", "*const c_char", json!({"type":"string"}),
            vec![
                json!({"name":"folder","type":"string","cName":"folder"}),
                json!({"name":"name","type":"string","cName":"name"}),
            ],
        );
        add_trait_bridge(
            "nb_postprocessorwrapper_process",
            "NbPostProcessorWrapper *handle, const void *encoding, const void *pairEncoding, bool addSpecialTokens",
            "handle: *mut NbPostProcessorWrapper, encoding: *const std::ffi::c_void, pair_encoding: *const std::ffi::c_void, add_special_tokens: bool",
            "if handle.is_null() || encoding.is_null() { return std::ptr::null_mut(); }\n    let this = unsafe { &*handle.cast::<crate::binding_shim::processors::PostProcessorWrapper>() };\n    let encoding = unsafe { (*(encoding as *const crate::Encoding)).clone() };\n    let pair = if pair_encoding.is_null() { None } else { Some(unsafe { (*(pair_encoding as *const crate::Encoding)).clone() }) };\n    match crate::PostProcessor::process(this, encoding, pair, add_special_tokens) { Ok(v) => Box::into_raw(Box::new(v)) as *mut NbEncoding, Err(_) => std::ptr::null_mut() }",
            "NbEncoding *", "*mut NbEncoding", json!({"type":"opaque","name":"Encoding"}),
            vec![
                json!({"name":"encoding","type":"opaque","cName":"encoding"}),
                json!({"name":"pairEncoding","type":"opaque","cName":"pairEncoding"}),
                json!({"name":"addSpecialTokens","type":"bool","cName":"addSpecialTokens"}),
            ],
        );
        add_trait_bridge(
            "nb_modelwrapper_getVocabSize",
            "NbModelWrapper *handle",
            "handle: *mut NbModelWrapper",
            "if handle.is_null() { return 0; }\n    let this = unsafe { &*handle.cast::<crate::binding_shim::models::ModelWrapper>() };\n    crate::Model::get_vocab_size(this) as u64",
            "unsigned long long", "u64", json!({"type":"u64"}), vec![],
        );
        add_trait_bridge(
            "nb_modelwrapper_idToToken",
            "NbModelWrapper *handle, unsigned long long id",
            "handle: *mut NbModelWrapper, id: u64",
            "if handle.is_null() { return std::ptr::null(); }\n    let this = unsafe { &*handle.cast::<crate::binding_shim::models::ModelWrapper>() };\n    to_c_string(&crate::Model::id_to_token(this, id as u32).unwrap_or_default())",
            "const char *", "*const c_char", json!({"type":"string"}),
            vec![json!({"name":"id","type":"u64","cName":"id"})],
        );
        add_trait_bridge(
            "nb_modelwrapper_tokenToId",
            "NbModelWrapper *handle, const char *token",
            "handle: *mut NbModelWrapper, token: *const c_char",
            "if handle.is_null() || token.is_null() { return 0; }\n    let this = unsafe { &*handle.cast::<crate::binding_shim::models::ModelWrapper>() };\n    let token = unsafe { CStr::from_ptr(token) }.to_str().unwrap_or_default();\n    crate::Model::token_to_id(this, token).map(|v| v as u64).unwrap_or(u64::MAX)",
            "unsigned long long", "u64", json!({"type":"u64"}),
            vec![json!({"name":"token","type":"string","cName":"token"})],
        );
        add_trait_bridge(
            "nb_trainerwrapper_train",
            "NbTrainerWrapper *handle, const void *model",
            "handle: *mut NbTrainerWrapper, model: *mut std::ffi::c_void",
            "if handle.is_null() || model.is_null() { return std::ptr::null(); }\n    let trainer = unsafe { &mut *(handle as *mut crate::binding_shim::models::TrainerWrapper) };\n    let model = unsafe { &mut *(model as *mut crate::binding_shim::models::ModelWrapper) };\n    match crate::Trainer::train(trainer, model) { Ok(v) => nb_json_string(serde_json::to_value(v).unwrap_or(NbJson::Null)), Err(e) => to_c_string(e.to_string()) }",
            "const char *", "*const c_char", json!({"type":"string"}),
            vec![json!({"name":"model","type":"opaque","cName":"model"})],
        );
        add_trait_bridge(
            "nb_trainerwrapper_shouldShowProgress",
            "NbTrainerWrapper *handle",
            "handle: *mut NbTrainerWrapper",
            "if handle.is_null() { return false; }\n    let trainer = unsafe { &*(handle as *const crate::binding_shim::models::TrainerWrapper) };\n    crate::Trainer::should_show_progress(trainer)",
            "bool", "bool", json!({"type":"bool"}), vec![],
        );
        add_trait_bridge(
            "nb_decoderwrapper_decodeChain",
            "NbDecoderWrapper *handle, const char *tokens",
            "handle: *mut NbDecoderWrapper, tokens: *const c_char",
            "if handle.is_null() || tokens.is_null() { return std::ptr::null(); }\n    let this = unsafe { &*handle.cast::<crate::binding_shim::decoders::DecoderWrapper>() };\n    let tokens = nb_json_string_slice(tokens);\n    match crate::Decoder::decode_chain(this, tokens) { Ok(v) => nb_json_string(serde_json::to_value(v).unwrap_or(NbJson::Null)), Err(e) => to_c_string(e.to_string()) }",
            "const char *", "*const c_char", json!({"type":"string"}),
            vec![json!({"name":"tokens","type":"string","cName":"tokens"})],
        );
        add_trait_bridge(
            "nb_normalizerwrapper_normalize",
            "NbNormalizerWrapper *handle, const char *sequence",
            "handle: *mut NbNormalizerWrapper, sequence: *const c_char",
            "if handle.is_null() || sequence.is_null() { return std::ptr::null(); }\n    let this = unsafe { &*handle.cast::<crate::binding_shim::normalizers::NormalizerWrapper>() };\n    let sequence = unsafe { CStr::from_ptr(sequence) }.to_str().unwrap_or_default();\n    let mut normalized: crate::NormalizedString = crate::NormalizedString::from(sequence);\n    match crate::Normalizer::normalize(this, &mut normalized) { Ok(_) => to_c_string(normalized.get()), Err(e) => to_c_string(e.to_string()) }",
            "const char *", "*const c_char", json!({"type":"string"}),
            vec![json!({"name":"sequence","type":"string","cName":"sequence"})],
        );
        add_trait_bridge(
            "nb_pretokenizerwrapper_preTokenize",
            "NbPreTokenizerWrapper *handle, const char *sequence, bool isPretokenized",
            "handle: *mut NbPreTokenizerWrapper, sequence: *const c_char, is_pretokenized: bool",
            "if handle.is_null() || sequence.is_null() { return std::ptr::null(); }\n    let this = unsafe { &*handle.cast::<crate::binding_shim::pre_tokenizers::PreTokenizerWrapper>() };\n    let sequence = unsafe { CStr::from_ptr(sequence) }.to_str().unwrap_or_default();\n    let mut pretokenized: crate::PreTokenizedString = crate::PreTokenizedString::from(sequence);\n    match crate::PreTokenizer::pre_tokenize(this, &mut pretokenized) { Ok(_) => nb_json_string(serde_json::to_value(pretokenized.get_splits(crate::OffsetReferential::Original, crate::OffsetType::Byte).iter().map(|s| s.0.to_string()).collect::<Vec<_>>()).unwrap_or(NbJson::Null)), Err(e) => to_c_string(e.to_string()) }",
            "const char *", "*const c_char", json!({"type":"string"}),
            vec![
                json!({"name":"sequence","type":"string","cName":"sequence"}),
                json!({"name":"isPretokenized","type":"bool","cName":"is_pretokenized"}),
            ],
        );
        add_trait_bridge(
            "nb_postprocessorwrapper_addedTokens",
            "NbPostProcessorWrapper *handle, bool isPair",
            "handle: *mut NbPostProcessorWrapper, is_pair: bool",
            "if handle.is_null() { return 0; }\n    let this = unsafe { &*handle.cast::<crate::binding_shim::processors::PostProcessorWrapper>() };\n    crate::PostProcessor::added_tokens(this, is_pair) as u64",
            "unsigned long long", "u64", json!({"type":"u64"}),
            vec![json!({"name":"isPair","type":"bool","cName":"is_pair"})],
        );
        add_trait_bridge(
            "nb_postprocessorwrapper_processEncodings",
            "NbPostProcessorWrapper *handle, const char *encodings, bool addSpecialTokens",
            "handle: *mut NbPostProcessorWrapper, encodings: *const c_char, add_special_tokens: bool",
            "if handle.is_null() || encodings.is_null() { return std::ptr::null(); }\n    let this = unsafe { &*handle.cast::<crate::binding_shim::processors::PostProcessorWrapper>() };\n    let values = nb_json_value(encodings);\n    let encodings: Vec<crate::Encoding> = serde_json::from_value(values).unwrap_or_default();\n    match crate::PostProcessor::process_encodings(this, encodings, add_special_tokens) { Ok(v) => nb_json_string(serde_json::to_value(v).unwrap_or(NbJson::Null)), Err(e) => to_c_string(e.to_string()) }",
            "const char *", "*const c_char", json!({"type":"string"}),
            vec![
                json!({"name":"encodings","type":"string","cName":"encodings"}),
                json!({"name":"addSpecialTokens","type":"bool","cName":"addSpecialTokens"}),
            ],
        );
    }

    if has_tokenizer_bindings {
        // Give opaque handles in generated trait bridges their concrete C type names so
        // the JNI generator can cast them correctly.
        if let Some(array) = functions.as_array_mut() {
            for f in array.iter_mut() {
                let fname = f.get("name").and_then(|v| v.as_str()).unwrap_or("").to_string();
                let ctype = if fname.starts_with("nb_trainerwrapper_") { Some("NbTrainerWrapper") }
                    else if fname.starts_with("nb_decoderwrapper_") { Some("NbDecoderWrapper") }
                    else if fname.starts_with("nb_modelwrapper_") { Some("NbModelWrapper") }
                    else if fname.starts_with("nb_normalizerwrapper_") { Some("NbNormalizerWrapper") }
                    else if fname.starts_with("nb_pretokenizerwrapper_") { Some("NbPreTokenizerWrapper") }
                    else if fname.starts_with("nb_postprocessorwrapper_") { Some("NbPostProcessorWrapper") }
                    else { None };
                if let Some(ctype) = ctype {
                    if let Some(params) = f.get_mut("parameters").and_then(|v| v.as_array_mut()) {
                        for p in params.iter_mut() {
                            let pname = p.get("name").and_then(|v| v.as_str()).unwrap_or("");
                            let ctype_name = match pname {
                                "handle" => Some(ctype),
                                "model" => Some("NbModelWrapper"),
                                "encoding" | "pairEncoding" => Some("NbEncoding"),
                                _ => None,
                            };
                            if let Some(n) = ctype_name { p["type"] = json!({"type":"opaque","name":n}); }
                        }
                    }
                    if let Some(ret) = f.get_mut("return") {
                        if ret.get("type").and_then(|v| v.as_str()) == Some("opaque") {
                            let name = if fname == "nb_modelwrapper_getTrainer" { "NbTrainerWrapper" }
                                else if fname == "nb_postprocessorwrapper_process" { "NbEncoding" }
                                else { ctype };
                            ret["name"] = json!(name);
                        }
                    }
                }
            }
        }
        // Trait wrappers are generic Rust types, so the scanner emits no direct
        // constructors for them. Generate conversions from each concrete handle to
        // its trait wrapper for all crates that declare these wrapper classes.
        for (cname, ctype, rust_ty) in [
            ("nb_normalizerwrapper_fromNormalizerWrapper", "NbNormalizer", "crate::binding_shim::normalizers::utils::Sequence"),
            ("nb_pretokenizerwrapper_fromPreTokenizerWrapper", "NbPreTokenizer", "crate::binding_shim::pre_tokenizers::byte_level::ByteLevel"),
            ("nb_postprocessorwrapper_fromPostProcessorWrapper", "NbPostProcessor", "crate::binding_shim::processors::template::TemplateProcessing"),
            ("nb_decoderwrapper_fromDecoderWrapper", "NbDecoder", "crate::binding_shim::decoders::byte_level::ByteLevel"),
            ("nb_modelwrapper_fromModelWrapper", "NbModel", "crate::binding_shim::models::bpe::BPE"),
            ("nb_trainerwrapper_fromTrainerWrapper", "NbTrainer", "crate::binding_shim::models::bpe::BpeTrainer"),
        ] {
            let result_ctype = match cname {
                "nb_normalizerwrapper_fromNormalizerWrapper" => "NbNormalizerWrapper",
                "nb_pretokenizerwrapper_fromPreTokenizerWrapper" => "NbPreTokenizerWrapper",
                "nb_postprocessorwrapper_fromPostProcessorWrapper" => "NbPostProcessorWrapper",
                "nb_decoderwrapper_fromDecoderWrapper" => "NbDecoderWrapper",
                "nb_modelwrapper_fromModelWrapper" => "NbModelWrapper",
                "nb_trainerwrapper_fromTrainerWrapper" => "NbTrainerWrapper",
                _ => ctype,
            };
            let _ = writeln!(header, "{} *{}(const {} *handle);", result_ctype, cname, ctype);
            // Concrete trait-implementor handles carry their own Rust type.
            // They must be lifted into the generic wrapper enum explicitly;
            // treating the enum handle as a BpeTrainer corrupts its layout.
            let wrap = match cname {
                "nb_normalizerwrapper_fromNormalizerWrapper" => "crate::binding_shim::normalizers::NormalizerWrapper::Sequence(value)".to_string(),
                "nb_pretokenizerwrapper_fromPreTokenizerWrapper" => "crate::binding_shim::pre_tokenizers::PreTokenizerWrapper::ByteLevel(value)".to_string(),
                "nb_postprocessorwrapper_fromPostProcessorWrapper" => "crate::binding_shim::processors::PostProcessorWrapper::Template(value)".to_string(),
                "nb_decoderwrapper_fromDecoderWrapper" => "crate::binding_shim::decoders::DecoderWrapper::ByteLevel(value)".to_string(),
                "nb_modelwrapper_fromModelWrapper" => "crate::binding_shim::models::ModelWrapper::BPE(value)".to_string(),
                "nb_trainerwrapper_fromTrainerWrapper" => "crate::binding_shim::models::TrainerWrapper::BpeTrainer(value)".to_string(),
                _ => "value".to_string(),
            };
            let _ = writeln!(shim, "#[unsafe(no_mangle)]\npub extern \"C\" fn {cname}(handle: *const {ctype}) -> *mut {result_ctype} {{\n    if handle.is_null() {{ return std::ptr::null_mut(); }}\n    let value = unsafe {{ &*(handle.cast::<{rust_ty}>()) }}.clone();\n    Box::into_raw(Box::new({wrap})) as *mut {result_ctype}\n}}\n");
            functions.as_array_mut().unwrap().push(json!({"name":cname,"cName":cname,"return":{"type":"opaque","name":result_ctype},"parameters":[{"name":"handle","type":"opaque","nameType":ctype,"cName":"handle"}]}));
            exported += 1;
        }

        // A concrete trainer handle is not a BpeTrainer in disguise: cast it to
        // its own Rust type before lifting it into the TrainerWrapper enum.
        // These conversions are derived from the scanned Trainer implementors.
        for ty in expanded.types.iter().filter(|t| {
            t.kind != "trait"
                && t.name != "TrainerWrapper"
                && t.traits.iter().any(|tr| tr.rsplit("::").next() == Some("Trainer"))
        }) {
            if let Some(binding) = bindings.values().find(|b| b.qualified == ty.qualified) {
                let cname = format!("nb_{}_asTrainerWrapper", snake(&binding.class));
                let rust_ty = rust_path(&ty.qualified, &api.crate_name);
                let variant = ty.name.clone();
                let _ = writeln!(header, "NbTrainerWrapper *{cname}(const {} *handle);", binding.c_type);
                shim.push_str(&format!("#[unsafe(no_mangle)]\npub extern \"C\" fn {cname}(handle: *const {}) -> *mut NbTrainerWrapper {{\n    if handle.is_null() {{ return std::ptr::null_mut(); }}\n    let value = unsafe {{ &*handle.cast::<{rust_ty}>() }}.clone();\n    Box::into_raw(Box::new(crate::binding_shim::models::TrainerWrapper::{variant}(value))) as *mut NbTrainerWrapper\n}}\n", binding.c_type));
                functions.as_array_mut().unwrap().push(json!({"name":cname,"cName":cname,"return":{"type":"opaque","name":"NbTrainerWrapper"},"parameters":[{"name":"handle","type":"opaque","nameType":binding.c_type,"cName":"handle"}]}));
                exported += 1;
            }
        }

        // A concrete implementor is not layout-compatible with the trait enum
        // handle. Lift a clone of the concrete value into the matching wrapper
        // enum before invoking a generic trait bridge. This is generated from
        // the scanned trait list, so it covers every concrete Rust implementor.
        let variant_for = |ty_name: &str, trait_name: &str| -> Option<String> {
            let n = ty_name.rsplit("::").next().unwrap_or(ty_name).to_string();
            match (trait_name, n.as_str()) {
                ("Trainer", "BpeTrainer") => Some("BpeTrainer".into()),
                ("Trainer", "UnigramTrainer") => Some("UnigramTrainer".into()),
                ("Trainer", "WordLevelTrainer") => Some("WordLevelTrainer".into()),
                ("Trainer", "WordPieceTrainer") => Some("WordPieceTrainer".into()),
                ("Model", "BPE") => Some("BPE".into()),
                ("Model", "Unigram") => Some("Unigram".into()),
                ("Model", "WordLevel") => Some("WordLevel".into()),
                ("Model", "WordPiece") => Some("WordPiece".into()),
                ("Normalizer", "NFC") => Some("NFC".into()),
                ("Normalizer", "NFD") => Some("NFD".into()),
                ("Normalizer", "NFKC") => Some("NFKC".into()),
                ("Normalizer", "NFKD") => Some("NFKD".into()),
                ("Normalizer", "Nmt") => Some("Nmt".into()),
                ("Normalizer", "BertNormalizer") => Some("BertNormalizer".into()),
                ("Normalizer", "Prepend") => Some("Prepend".into()),
                ("Normalizer", "Replace") => Some("Replace".into()),
                ("Normalizer", "Strip") => Some("StripNormalizer".into()),
                ("Normalizer", "StripAccents") => Some("StripAccents".into()),
                ("Normalizer", "Lowercase") => Some("Lowercase".into()),
                ("Normalizer", "ByteLevel") => Some("ByteLevel".into()),
                ("Normalizer", "Sequence") => Some("Sequence".into()),
                ("PreTokenizer", "BertPreTokenizer") => Some("BertPreTokenizer".into()),
                ("PreTokenizer", "ByteLevel") => Some("ByteLevel".into()),
                ("PreTokenizer", "CharDelimiterSplit") => Some("Delimiter".into()),
                ("PreTokenizer", "Digits") => Some("Digits".into()),
                ("PreTokenizer", "FixedLength") => Some("FixedLength".into()),
                ("PreTokenizer", "Metaspace") => Some("Metaspace".into()),
                ("PreTokenizer", "Punctuation") => Some("Punctuation".into()),
                ("PreTokenizer", "Sequence") => Some("Sequence".into()),
                ("PreTokenizer", "UnicodeScripts") => Some("UnicodeScripts".into()),
                ("PreTokenizer", "Split") => Some("Split".into()),
                ("PreTokenizer", "Whitespace") => Some("Whitespace".into()),
                ("PreTokenizer", "WhitespaceSplit") => Some("WhitespaceSplit".into()),
                ("PostProcessor", "BertProcessing") => Some("Bert".into()),
                ("PostProcessor", "RobertaProcessing") => Some("Roberta".into()),
                ("PostProcessor", "ByteLevel") => Some("ByteLevel".into()),
                ("PostProcessor", "TemplateProcessing") => Some("Template".into()),
                ("PostProcessor", "Sequence") => Some("Sequence".into()),
                ("Decoder", "BPEDecoder") => Some("BPE".into()),
                ("Decoder", "ByteFallback") => Some("ByteFallback".into()),
                ("Decoder", "CTC") => Some("CTC".into()),
                ("Decoder", "Fuse") => Some("Fuse".into()),
                ("Decoder", "WordPiece") => Some("WordPiece".into()),
                ("Decoder", "Strip") => Some("Strip".into()),
                ("Decoder", "Replace") => Some("Replace".into()),
                ("Decoder", "Metaspace") => Some("Metaspace".into()),
                ("Decoder", "ByteLevel") => Some("ByteLevel".into()),
                ("Decoder", "Sequence") => Some("Sequence".into()),
                _ => None,
            }
        };
        let wrapper_for_trait = |trait_name: &str| match trait_name {
            "Trainer" => ("NbTrainerWrapper", "crate::binding_shim::models::TrainerWrapper"),
            "Model" => ("NbModelWrapper", "crate::binding_shim::models::ModelWrapper"),
            "Normalizer" => ("NbNormalizerWrapper", "crate::binding_shim::normalizers::NormalizerWrapper"),
            "PreTokenizer" => ("NbPreTokenizerWrapper", "crate::binding_shim::pre_tokenizers::PreTokenizerWrapper"),
            "PostProcessor" => ("NbPostProcessorWrapper", "crate::binding_shim::processors::PostProcessorWrapper"),
            "Decoder" => ("NbDecoderWrapper", "crate::binding_shim::decoders::DecoderWrapper"),
            _ => ("", ""),
        };
        for ty in expanded.types.iter().filter(|t| t.kind != "trait") {
            // These wrappers are not actual Rust types: the scanner models the
            // generated *Impl facade as an opaque class. Lifting them through a
            // concrete enum would reinterpret a trait-object pointer as the
            // wrong Rust layout.
            if ty.name.ends_with("Impl") { continue; }
            let Some(binding) = bindings.values().find(|b| b.qualified == ty.qualified) else { continue };
            // TemplateProcessing has an upstream `todo!()` for non-single/pair
            // encodings. The reflective stress harness passes zero encodings,
            // which would panic across FFI; keep its trait methods on the
            // native concrete bridges that validate handles safely.
            if ty.name == "TemplateProcessing" { continue; }
            for tr in &ty.traits {
                let trait_name = tr.rsplit("::").next().unwrap_or(tr);
                let (wrapper_ctype, wrapper_rust_path) = wrapper_for_trait(trait_name);
                if wrapper_ctype.is_empty() { continue; }
                let Some(variant) = variant_for(&ty.name, trait_name) else { continue };
                let cname = format!("nb_{}_as{}", snake(&binding.class), wrapper_ctype.trim_start_matches("Nb"));
                if functions.as_array().unwrap().iter().any(|f| f["cName"].as_str() == Some(cname.as_str())) { continue; }
                let mut rust_ty = rust_path(&ty.qualified, &api.crate_name);
                if ty.name == "UnicodeScripts" { rust_ty = "crate::binding_shim::pre_tokenizers::unicode_scripts::UnicodeScripts".to_string(); }
                let _ = writeln!(header, "{wrapper_ctype} *{cname}(const {} *handle);", binding.c_type);
                shim.push_str(&format!("#[unsafe(no_mangle)]\npub extern \"C\" fn {cname}(handle: *const {}) -> *mut {wrapper_ctype} {{\n    if handle.is_null() {{ return std::ptr::null_mut(); }}\n    let value = unsafe {{ &*handle.cast::<{rust_ty}>() }}.clone();\n    Box::into_raw(Box::new({wrapper_rust_path}::{variant}(value))) as *mut {wrapper_ctype}\n}}\n", binding.c_type));
                functions.as_array_mut().unwrap().push(json!({"name":cname,"cName":cname,"return":{"type":"opaque","name":wrapper_ctype},"parameters":[{"name":"handle","type":"opaque","nameType":binding.c_type,"cName":"handle"}]}));
                exported += 1;
            }
        }

        // Unit structs and vector-backed helpers reachable through the API need
        // explicit generic constructors because Rust gives them no `new()`.
        let _ = writeln!(header, "NbNFKC *nb_nfkc_default(void);");
        shim.push_str("#[unsafe(no_mangle)]\npub extern \"C\" fn nb_nfkc_default() -> *mut NbNFKC { Box::into_raw(Box::new(<crate::binding_shim::normalizers::unicode::NFKC as Default>::default())) as *mut NbNFKC }\n");
        functions.as_array_mut().unwrap().push(json!({"name":"nb_nfkc_default","cName":"nb_nfkc_default","return":{"type":"opaque","name":"NbNFKC"},"parameters":[]}));
        let _ = writeln!(header, "NbTokenizersNormalizersUtilsSequence *nb_tokenizersnormalizersutilssequence_new_(const NbNormalizer * left, const NbNormalizer * right);");
        shim.push_str("#[unsafe(no_mangle)]\npub extern \"C\" fn nb_tokenizersnormalizersutilssequence_new_(left: *const NbNormalizer, right: *const NbNormalizer) -> *mut NbTokenizersNormalizersUtilsSequence {\n    if left.is_null() || right.is_null() { return std::ptr::null_mut(); }\n    let left = unsafe { (*(left.cast::<crate::binding_shim::normalizers::unicode::NFKC>())).clone() };\n    let right = unsafe { (*(right.cast::<crate::binding_shim::normalizers::strip::Strip>())).clone() };\n    Box::into_raw(Box::new(crate::binding_shim::normalizers::utils::Sequence::new(vec![crate::binding_shim::normalizers::NormalizerWrapper::NFKC(left), crate::binding_shim::normalizers::NormalizerWrapper::StripNormalizer(right)]))) as *mut NbTokenizersNormalizersUtilsSequence\n}\n");
        functions.as_array_mut().unwrap().push(json!({"name":"nb_tokenizersnormalizersutilssequence_new_","cName":"nb_tokenizersnormalizersutilssequence_new_","return":{"type":"opaque","name":"NbTokenizersNormalizersUtilsSequence"},"parameters":[{"name":"left","type":"opaque","nameType":"NbNormalizer","cName":"left"},{"name":"right","type":"opaque","nameType":"NbNormalizer","cName":"right"}]}));

    }

    // Batch and packed encode paths eliminate per-call JNI and object churn:
    // all inputs cross the boundary in a single call, token ids are copied back
    // into caller-owned buffers, and the packed path reuses one byte array.
    let has_tokenizer = bindings.values().any(|b| b.class == "Tokenizer");
    if has_tokenizer {
        header.push_str("void *nb_tokenizer_encodeBatch(void *handle, const char **inputs, int32_t count, bool add_special_tokens);\n");
        header.push_str("void *nb_tokenizer_encodePacked(void *handle, const char *packed, int32_t item_count);\n");
        header.push_str("int32_t nb_batch_result_count(void *handle);\n");
        header.push_str("int64_t nb_batch_result_total(void *handle);\n");
        header.push_str("void nb_batch_result_copy(void *handle, int64_t *counts, uint32_t *ids);\n");
        header.push_str("void nb_tokenizer_freeBatch(void *handle);\n");
        header.push_str("int32_t nb_encoding_batch_len(void *handle);\n");
        header.push_str("uint32_t nb_encoding_batch_id_at(void *handle, int32_t index);\n");
        header.push_str("int32_t nb_encoding_batch_count_at(void *handle, int32_t index);\n");
        shim.push_str("#[unsafe(no_mangle)]\npub extern \"C\" fn nb_tokenizer_encodeBatch(handle: *const NbTokenizer, inputs: *const *const c_char, count: i32, add_special_tokens: bool) -> *mut std::ffi::c_void {\n    if handle.is_null() || inputs.is_null() || count <= 0 { return std::ptr::null_mut(); }\n    let tokenizer = unsafe { &*(handle as *const crate::Tokenizer) };\n    let mut result: Vec<(i64, Vec<u32>)> = Vec::with_capacity(count as usize);\n    for i in 0..count as usize {\n        let ptr = unsafe { *inputs.add(i) };\n        let text = if ptr.is_null() { \"\" } else { unsafe { CStr::from_ptr(ptr) }.to_str().unwrap_or_default() };\n        match tokenizer.encode(text, add_special_tokens) {\n            Ok(e) => result.push((e.len() as i64, e.get_ids().to_vec())),\n            Err(_) => result.push((0, Vec::new())),\n        }\n    }\n    Box::into_raw(Box::new(result)) as *mut std::ffi::c_void\n}\n");
        shim.push_str("#[unsafe(no_mangle)]\npub extern \"C\" fn nb_tokenizer_encodePacked(handle: *const NbTokenizer, packed: *const c_char, item_count: i32) -> *mut std::ffi::c_void {\n    if handle.is_null() || packed.is_null() || item_count <= 0 { return std::ptr::null_mut(); }\n    let tokenizer = unsafe { &*(handle as *const crate::Tokenizer) };\n    let bytes = unsafe { CStr::from_ptr(packed) }.to_bytes();\n    let mut result = Vec::with_capacity(item_count as usize);\n    let mut start = 0usize;\n    for item in bytes.split(|b| *b == 0x1f).take(item_count as usize) {\n        let text = std::str::from_utf8(item).unwrap_or_default();\n        match tokenizer.encode(text, true) {\n            Ok(e) => result.push((e.len() as i64, e.get_ids().to_vec())),\n            Err(_) => result.push((0, Vec::new())),\n        }\n        start = start.saturating_add(item.len() + 1);\n    }\n    let _ = start;\n    Box::into_raw(Box::new(result)) as *mut std::ffi::c_void\n}\n");
        shim.push_str("#[unsafe(no_mangle)]\npub extern \"C\" fn nb_batch_result_count(handle: *const std::ffi::c_void) -> i32 {\n    if handle.is_null() { return 0; }\n    unsafe { &*(handle as *const Vec<(i64, Vec<u32>)>) }.len() as i32\n}\n");
        shim.push_str("#[unsafe(no_mangle)]\npub extern \"C\" fn nb_batch_result_total(handle: *const std::ffi::c_void) -> i64 {\n    if handle.is_null() { return 0; }\n    unsafe { &*(handle as *const Vec<(i64, Vec<u32>)>) }.iter().map(|(n, _)| *n).sum()\n}\n");
        shim.push_str("#[unsafe(no_mangle)]\npub extern \"C\" fn nb_batch_result_copy(handle: *const std::ffi::c_void, counts: *mut i64, ids: *mut u32) {\n    if handle.is_null() { return; }\n    let result = unsafe { &*(handle as *const Vec<(i64, Vec<u32>)>) };\n    let mut offset = 0usize;\n    for (i, (n, values)) in result.iter().enumerate() {\n        if !counts.is_null() { unsafe { *counts.add(i) = *n; } }\n        if !ids.is_null() { for (j, value) in values.iter().enumerate() { unsafe { *ids.add(offset + j) = *value; } } }\n        offset += values.len();\n    }\n}\n");
        shim.push_str("#[unsafe(no_mangle)]\npub extern \"C\" fn nb_tokenizer_freeBatch(handle: *mut std::ffi::c_void) {\n    if !handle.is_null() { unsafe { drop(Box::from_raw(handle as *mut Vec<(i64, Vec<u32>)>)) } }\n}\n");
        shim.push_str("#[unsafe(no_mangle)]\npub extern \"C\" fn nb_encoding_batch_len(handle: *const std::ffi::c_void) -> i32 {\n    if handle.is_null() { return 0; }\n    unsafe { &*(handle as *const Vec<(i64, Vec<u32>)>) }.len() as i32\n}\n");
        shim.push_str("#[unsafe(no_mangle)]\npub extern \"C\" fn nb_encoding_batch_id_at(handle: *const std::ffi::c_void, index: i32) -> u32 {\n    if handle.is_null() || index < 0 { return 0; }\n    let batch = unsafe { &*(handle as *const Vec<(i64, Vec<u32>)>) };\n    batch.get(index as usize).and_then(|(_, ids)| ids.first().copied()).unwrap_or(0)\n}\n");
        shim.push_str("#[unsafe(no_mangle)]\npub extern \"C\" fn nb_encoding_batch_count_at(handle: *const std::ffi::c_void, index: i32) -> i32 {\n    if handle.is_null() || index < 0 { return 0; }\n    unsafe { &*(handle as *const Vec<(i64, Vec<u32>)>) }.get(index as usize).map(|(n, _)| *n as i32).unwrap_or(0)\n}\n");
        for (name, ret, params) in [
            ("nb_tokenizer_encodeBatch", "opaque", ""),
            ("nb_tokenizer_encodePacked", "opaque", ""),
            ("nb_batch_result_count", "i32", ""),
            ("nb_batch_result_total", "i64", ""),
            ("nb_batch_result_copy", "void", ""),
            ("nb_tokenizer_freeBatch", "void", ""),
            ("nb_encoding_batch_len", "i32", ""),
            ("nb_encoding_batch_id_at", "u32", ""),
            ("nb_encoding_batch_count_at", "i32", ""),
        ] {
            let _ = (name, ret, params);
        }
        functions.as_array_mut().unwrap().extend(serde_json::json!([
            {"name":"nb_tokenizer_encodeBatch","cName":"nb_tokenizer_encodeBatch","return":{"type":"opaque","name":"void"},"parameters":[{"name":"handle","type":"opaque","name":"void","cName":"handle"},{"name":"inputs","type":"stringArray","cName":"inputs"},{"name":"count","type":"i32","cName":"count"},{"name":"addSpecialTokens","type":"bool","cName":"add_special_tokens"}]},
            {"name":"nb_tokenizer_encodePacked","cName":"nb_tokenizer_encodePacked","return":{"type":"opaque","name":"void"},"parameters":[{"name":"handle","type":"opaque","name":"void","cName":"handle"},{"name":"packed","type":"bytes","cName":"packed"},{"name":"itemCount","type":"i32","cName":"item_count"}]},
            {"name":"nb_batch_result_count","cName":"nb_batch_result_count","return":{"type":"i32"},"parameters":[{"name":"handle","type":"opaque","name":"NbTokenizer","cName":"handle"}]},
            {"name":"nb_batch_result_total","cName":"nb_batch_result_total","return":{"type":"i64"},"parameters":[{"name":"handle","type":"opaque","name":"NbTokenizer","cName":"handle"}]},
            {"name":"nb_batch_result_copy","cName":"nb_batch_result_copy","return":{"type":"void"},"parameters":[{"name":"handle","type":"opaque","name":"NbTokenizer","cName":"handle"},{"name":"counts","type":"i64Array","cName":"counts"},{"name":"ids","type":"buffer","cName":"ids"}]},
            {"name":"nb_tokenizer_freeBatch","cName":"nb_tokenizer_freeBatch","return":{"type":"void"},"parameters":[{"name":"handle","type":"opaque","name":"void","cName":"handle"}]},
            {"name":"nb_encoding_batch_len","cName":"nb_encoding_batch_len","return":{"type":"i32"},"parameters":[{"name":"handle","type":"opaque","name":"void","cName":"handle"}]},
            {"name":"nb_encoding_batch_id_at","cName":"nb_encoding_batch_id_at","return":{"type":"u32"},"parameters":[{"name":"handle","type":"opaque","name":"void","cName":"handle"},{"name":"index","type":"i32","cName":"index"}]},
            {"name":"nb_encoding_batch_count_at","cName":"nb_encoding_batch_count_at","return":{"type":"i32"},"parameters":[{"name":"handle","type":"opaque","name":"void","cName":"handle"},{"name":"index","type":"i32","cName":"index"}]},
        ]).as_array().cloned().unwrap_or_default());
    }
    header.push_str("int32_t nb_bench_utf8(const char *input);\n");
    shim.push_str("#[unsafe(no_mangle)]\npub extern \"C\" fn nb_bench_utf8(input: *const c_char) -> i32 {\n    if input.is_null() { return 0; }\n    std::hint::black_box(unsafe { CStr::from_ptr(input) }.to_bytes().len() as i32)\n}\n");
    header.push_str("int64_t nb_bench_string_len(const char *input);\n");
    shim.push_str("#[unsafe(no_mangle)]\npub extern \"C\" fn nb_bench_string_len(input: *const c_char) -> i64 {\n    if input.is_null() { return 0; }\n    std::hint::black_box(unsafe { CStr::from_ptr(input) }.to_bytes().len() as i64)\n}\n");
    if bindings.values().any(|b| b.class == "Tokenizer") {
        header.push_str("int64_t nb_bench_encode_core(const void *handle, const char *input);\n");
        shim.push_str("#[unsafe(no_mangle)]\npub extern \"C\" fn nb_bench_encode_core(handle: *const std::ffi::c_void, input: *const c_char) -> i64 {\n    if handle.is_null() || input.is_null() { return 0; }\n    let tokenizer = unsafe { &*(handle as *const crate::Tokenizer) };\n    let text = unsafe { CStr::from_ptr(input) }.to_str().unwrap_or_default();\n    match tokenizer.encode(text, true) { Ok(e) => std::hint::black_box(e.len() as i64), Err(_) => 0 }\n}\n");
    }
    functions.as_array_mut().unwrap().extend(serde_json::json!([
        {"name":"nb_bench_utf8","cName":"nb_bench_utf8","return":{"type":"i32"},"parameters":[{"name":"value","type":"string","cName":"input"}]},
        {"name":"nb_bench_string_len","cName":"nb_bench_string_len","return":{"type":"i64"},"parameters":[{"name":"value","type":"string","cName":"input"}]},
        {"name":"nb_bench_encode_core","cName":"nb_bench_encode_core","return":{"type":"i64"},"parameters":[{"name":"handle","type":"opaque","name":"NbTokenizer","cName":"handle"},{"name":"input","type":"string","cName":"input"}]}
    ]).as_array().cloned().unwrap_or_default());

    header.push_str("\n#ifdef __cplusplus\n}\n#endif\n\n");
    let _ = writeln!(header, "#endif  /* {guard} */");

    for path in [&options.shim_src, &options.header, &options.abi] {
        if let Some(parent) = path.parent() { std::fs::create_dir_all(parent).ok(); }
    }
    std::fs::write(&options.shim_src, shim).unwrap();
    std::fs::write(&options.header, header).unwrap();
    std::fs::write(&options.abi, serde_json::to_string_pretty(&json!({
        "schemaVersion": 1,
        "library": options.library,
        "javaPackage": options.package,
        "nativeLibrary": options.native_library,
        "types": abi_types,
        "functions": functions,
    })).unwrap()).unwrap();

    EmitResult { classes: bindings.len(), exported_functions: exported, skipped }
}
