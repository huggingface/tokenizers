//! Data model shared by the scanner and the emitter.

use serde::{Deserialize, Serialize};

/// Everything the scanner learned about one crate.
#[derive(Serialize, Deserialize, Clone)]
pub struct ApiRoot {
    pub crate_name: String,
    pub reachable_modules: Vec<String>,
    pub types: Vec<ApiType>,
}

/// One publicly reachable Rust type and its inherent methods.
#[derive(Serialize, Deserialize, Clone)]
pub struct ApiType {
    pub name: String,
    pub qualified: String,
    pub module: String,
    pub kind: String,
    pub generic: bool,
    #[serde(default)]
    pub unit_only: bool,
    pub serde: bool,
    pub clone: bool,
    pub default: bool,
    /// `Deref::Target` when the type derefs to another type; its methods are
    /// inherited because Rust auto-derefs on method calls.
    #[serde(default)]
    pub deref_target: String,
    /// Rust visibility of the type: `public`, `restricted`, or `private`.
    #[serde(default = "default_visibility")]
    pub visibility: String,
    pub methods: Vec<ApiMethod>,
    /// Public struct fields, exposed as getter/setter pairs.
    #[serde(default)]
    pub fields: Vec<ApiField>,
    /// Trait implementations, recording the Java inheritance relationship.
    #[serde(default)]
    pub traits: Vec<String>,
    /// Type this value dereferences to, when Rust `Deref` applies.
    #[serde(default)]
    pub super_class: String,
    /// Default method signatures declared by a Rust trait.
    #[serde(default)]
    pub default_trait_methods: Vec<ApiMethod>,
}

/// One public field of a bridged struct.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct ApiField {
    pub name: String,
    /// The Rust spelling of the field type.
    pub ty: String,
    /// `public`, `restricted` or `private`.
    #[serde(default = "default_visibility")]
    pub vis: String,
}

fn default_visibility() -> String {
    "public".to_string()
}

/// One inherent method whose signature can cross a C ABI.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct ApiMethod {
    pub name: String,
    /// `none`, `ref`, `mut` or `value`.
    pub self_kind: String,
    pub params: Vec<ApiParam>,
    pub ret: String,
    pub returns_self: bool,
    /// How the Rust method's lone generic parameter is bridged, if any:
    /// `encode_input`, `path`, `bytes`, `str` or `model`.
    #[serde(default)]
    pub generic: String,
    /// Fully qualified path of the trait providing this method, if it came
    /// from a trait impl. Trait methods are called through it explicitly,
    /// since the concrete type may not have an inherent method of that name.
    #[serde(default)]
    pub trait_path: String,
    /// `Self::Assoc` types named by the trait impl, so a signature such as
    /// `fn train(&self, model: &mut Self::Model)` can be bridged against the
    /// concrete type the impl declares.
    #[serde(default)]
    pub assoc: std::collections::BTreeMap<String, String>,
    /// `public`, `restricted` or `private`.
    #[serde(default = "default_visibility")]
    pub vis: String,
    /// Trait declaration path for methods inherited from a trait default body.
    #[serde(default)]
    pub default_trait: String,
    #[serde(default)]
    pub is_async: bool,
    /// Concrete Rust type the shim must call through for this method.
    #[serde(default)]
    pub concrete_owner: String,
}

impl ApiMethod {
    pub fn trait_name(&self) -> &str {
        self.trait_path.rsplit("::").next().unwrap_or_default()
    }

    /// The Rust expression that invokes this method on `receiver`.
    ///
    /// Inherent methods use method-call syntax, which keeps Rust's auto-deref
    /// working for types that inherit methods through `Deref`. Trait methods
    /// are called through the trait with UFCS, since the concrete type need not
    /// have an inherent method of that name.
    pub fn call(&self, owner: &str, receiver: &str, args: &str) -> String {
        if self.trait_path.is_empty() {
            return match self.self_kind.as_str() {
                "none" => format!("{owner}::{}({args})", self.name),
                _ => format!("{receiver}.{}({args})", self.name),
            };
        }
        let trait_path = if self.trait_path.starts_with("std::") {
            format!("::{}", self.trait_path)
        } else {
            format!("crate::tokenizer::{}", self.trait_name())
        };
        let path = format!("<{owner} as {trait_path}>::{}", self.name);
        let separator = if args.is_empty() { "" } else { ", " };
        match self.self_kind.as_str() {
            "none" => format!("{path}({args})"),
            "ref" => format!("{path}(&{receiver}{separator}{args})"),
            "mut" => format!("{path}(&mut {receiver}{separator}{args})"),
            _ => format!("{path}({receiver}{separator}{args})"),
        }
    }
}

/// One method parameter with its normalized Rust type.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct ApiParam {
    pub name: String,
    pub ty: String,
    /// True when the Rust parameter is a reference such as `&BPE`.
    #[serde(default)]
    pub by_ref: bool,
    /// True when that reference is mutable, as in `&mut BPE`.
    #[serde(default)]
    pub by_mut: bool,
}
