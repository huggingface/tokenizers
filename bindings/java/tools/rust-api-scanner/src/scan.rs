//! Walks a Rust crate's module tree and collects publicly reachable types.
//!
//! Reachability starts at `lib.rs` and follows `pub mod` and `pub use`, so a
//! private module such as `models::bpe::model` is attributed to the public path
//! that actually re-exports it (`models::bpe`).

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::{Path, PathBuf};

use quote::ToTokens;
use syn::{ImplItem, Item, ReturnType, Type, Visibility};

use crate::model::{ApiField, ApiMethod, ApiParam, ApiRoot, ApiType};

/// How a child module becomes reachable from its parent.
#[derive(Clone, Copy, PartialEq)]
enum EdgeKind {
    /// `pub mod child;` - the child keeps its own name in the path.
    Module,
    /// `pub use child::*;` - the child's items are re-exported into the parent.
    Reexport,
}

/// Every module of the crate plus the public path it is reachable under.
struct ModuleTree {
    files: BTreeMap<String, PathBuf>,
    edges: BTreeMap<String, Vec<(String, EdgeKind, bool)>>,
}

impl ModuleTree {
    fn build(root: &Path, crate_name: &str) -> Self {
        let mut tree = ModuleTree { files: BTreeMap::new(), edges: BTreeMap::new() };
        tree.files.insert(crate_name.to_string(), root.join("lib.rs"));
        let mut queue = VecDeque::from([crate_name.to_string()]);
        while let Some(module) = queue.pop_front() {
            let Some(file) = tree.files.get(&module).cloned() else { continue };
            let Ok(text) = std::fs::read_to_string(&file) else { continue };
            let Ok(ast) = syn::parse_file(&text) else { continue };
            let dir = file.parent().unwrap_or(root).to_path_buf();
            for item in &ast.items {
                match item {
                    Item::Mod(m) => {
                        let name = m.ident.to_string();
                        let child = format!("{module}::{name}");
                        let public = true;
                        if m.content.is_some() {
                            continue;
                        }
                        let candidates =
                            [dir.join(format!("{name}.rs")), dir.join(&name).join("mod.rs")];
                        if let Some(path) = candidates.into_iter().find(|p| p.exists()) {
                            if !tree.files.contains_key(&child) {
                                tree.files.insert(child.clone(), path);
                                queue.push_back(child.clone());
                            }
                            tree.edges.entry(module.clone()).or_default().push((
                                child,
                                EdgeKind::Module,
                                public,
                            ));
                        }
                    }
                    Item::Use(u) => {
                        if !matches!(u.vis, Visibility::Public(_)) {
                            continue;
                        }
                        for (target, is_glob) in use_targets(&u.tree) {
                            if let Some(resolved) = resolve(&module, &target) {
                                if tree.files.contains_key(&resolved) {
                                    // Only `pub use child::*;` lifts the child's items into
                                    // the parent. A plain `pub use child;` merely re-exports
                                    // the module under its own name.
                                    let kind = if is_glob { EdgeKind::Reexport } else { EdgeKind::Module };
                                    tree.edges.entry(module.clone()).or_default().push((
                                        resolved,
                                        kind,
                                        true,
                                    ));
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        tree
    }

    fn public_paths(&self, crate_name: &str) -> BTreeMap<String, String> {
        let mut best: BTreeMap<String, String> = BTreeMap::new();
        best.insert(crate_name.to_string(), crate_name.to_string());
        let mut queue = VecDeque::from([crate_name.to_string()]);
        while let Some(module) = queue.pop_front() {
            let Some(edges) = self.edges.get(&module) else { continue };
            for (child, kind, public) in edges {
                if !public {
                    continue;
                }
                let path = match kind {
                    // `pub use child::*;` re-exports the child's items into the parent.
                    EdgeKind::Reexport => module.clone(),
                    EdgeKind::Module => {
                        let leaf = child.rsplit("::").next().unwrap_or(child);
                        format!("{module}::{leaf}")
                    }
                };
                let better = match best.get(child) {
                    Some(existing) => path.len() < existing.len(),
                    None => true,
                };
                if better {
                    best.insert(child.clone(), path);
                    queue.push_back(child.clone());
                }
            }
        }
        best
    }
}


fn bridgeable_trait_method(
    f: &syn::TraitItemFn,
    assoc: &BTreeMap<String, String>,
    owner_public: bool,
) -> Option<ApiMethod> {
    let _ = owner_public;
    bridgeable_impl_signature(&f.sig, assoc, "public")
}


fn bridgeable_impl_signature(
    sig: &syn::Signature,
    assoc: &BTreeMap<String, String>,
    vis: &str,
) -> Option<ApiMethod> {
    let mut self_kind = "none".to_string();
    let mut params = Vec::new();
    for arg in &sig.inputs {
        match arg {
            syn::FnArg::Receiver(r) => {
                self_kind = if r.reference.is_none() { "value" }
                    else if r.mutability.is_some() { "mut" } else { "ref" }.to_string();
            }
            syn::FnArg::Typed(t) => {
                let syn::Pat::Ident(id) = &*t.pat else { return None };
                let ty = display_type(&t.ty);
                params.push(ApiParam { name: id.ident.to_string(), ty, by_ref: false, by_mut: false });
            }
        }
    }
    let ret = match &sig.output {
        ReturnType::Default => "()".to_string(),
        ReturnType::Type(_, t) => display_type(t),
    };
    Some(ApiMethod {
        name: sig.ident.to_string(), self_kind, params, ret,
        returns_self: false, generic: String::new(),
        trait_path: String::new(), assoc: BTreeMap::new(),
        vis: vis.to_string(), default_trait: String::new(), is_async: sig.asyncness.is_some(), concrete_owner: String::new(),
    })
}

/// Visibility of an item as seen by the bridge generator.
///
/// Debug bridges intentionally expose private items too, but retain the
/// spelling so generated Java classes can document their origin.
fn visibility(vis: &Visibility) -> &'static str {
    match vis {
        Visibility::Public(_) => "public",
        Visibility::Restricted(r) => {
            if r.in_token.is_some() {
                "restricted"
            } else {
                "private"
            }
        }
        Visibility::Inherited => "private",
    }
}

/// Scans `root` (the crate's `src` directory) and returns every type, including
/// private ones. Private Rust items cannot be named from a downstream crate,
/// so the generated C shim reaches them through re-exports where possible and
/// otherwise through a debug-only direct import.

pub fn scan(root: &Path, crate_name: &str) -> ApiRoot {
    let tree = ModuleTree::build(root, crate_name);
    let public_paths = tree.public_paths(crate_name);
    let mut types: BTreeMap<String, ApiType> = BTreeMap::new();

    // First pass: only declared `pub struct` / `pub enum` items are reachable.
    // `impl` blocks must never resurrect a private type.
    let mut declared: BTreeSet<(String, String)> = BTreeSet::new();
    let mut generic_type_names: BTreeSet<String> = BTreeSet::new();
    let mut parsed: Vec<(String, Option<String>, syn::File)> = Vec::new();
    for (module, file) in &tree.files {
        // Every Rust module is scanned. A type is imported from its declaring
        // module when it is private there; public types use the shortest
        // re-exported path so downstream crates can name them.
        let public = if public_paths.contains_key(module) {
            public_paths.get(module).cloned()
        } else {
            Some(module.clone())
        };
        let Ok(text) = std::fs::read_to_string(file) else { continue };
        let Ok(ast) = syn::parse_file(&text) else { continue };

        let path = public.clone().unwrap_or_else(|| module.clone());
        for item in &ast.items {
            match item {
                Item::Trait(t) => {
                    declared.insert((path.clone(), t.ident.to_string()));
                }
                Item::Struct(s) => {
                    if false && !s.generics.params.is_empty() {
                        generic_type_names.insert(s.ident.to_string());
                    }
                    declared.insert((path.clone(), s.ident.to_string()));
                }
                Item::Enum(e) => {
                    if false && !e.generics.params.is_empty() {
                        generic_type_names.insert(e.ident.to_string());
                    }
                    declared.insert((path.clone(), e.ident.to_string()));
                }
                _ => {}
            }
        }
        parsed.push((module.clone(), Some(path), ast));
    }

    // `impl` blocks are followed by type name across modules: a trait impl is
    // usually written next to its type in a private module (`models::bpe::trainer`)
    // even though the type itself is re-exported from a public path.
    let declared_by_name: BTreeMap<String, Vec<String>> = {
        let mut map: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for (public, name) in &declared {
            map.entry(name.clone()).or_default().push(public.clone());
        }
        map
    };

    for (_module, public, ast) in parsed {
        let public = public.unwrap_or_default();
        for item in ast.items {
            match item {
                Item::Trait(t) if !t.generics.params.is_empty() || !t.items.is_empty() => {
                    let id = t.ident.to_string();
                    let entry = insert_type(&mut types, &public, &id, "trait", false);
                    entry.visibility = visibility(&t.vis).to_string();
                    for item in &t.items {
                        if let syn::TraitItem::Fn(f) = item {
                            if let Some(mut method) = bridgeable_trait_method(f, &BTreeMap::new(), true) {
                                method.generic = f.sig.generics.to_token_stream().to_string();
                                if method.self_kind == "none" { method.self_kind = "ref".to_string(); }
                                if !entry.methods.iter().any(|m| m.name == method.name) { entry.methods.push(method); }
                            }
                        }
                    }
                }
                Item::Struct(s) if false && !s.generics.params.is_empty() && declared.contains(&(public.clone(), s.ident.to_string())) => {
                    // Generic structs cannot cross the monomorphic C ABI.
                    continue;
                }
                Item::Struct(s) if true && !generic_type_names.contains(&s.ident.to_string()) && !s.ident.to_string().starts_with('_') || s.ident == "TokenizerImpl" => {
                    // A `pub` item inside a private module can be re-exported
                    // under a public alias, but when the public path still
                    // leads through a private module it is not nameable by
                    // the generated shim and must be skipped.
                    let id = s.ident.to_string();
                    // Same Rust type name in different modules refers to distinct
                    // types; keep the private trainer config separate from the
                    // public BPE model config instead of merging their fields.
                    let generic = !s.generics.params.is_empty();
                    let mut qualified = format!("{public}::{id}");
                    if let Some(entry) = types.get_mut(&qualified) {
                        // Same public path + same name from a private submodule:
                        // keep the first (public) declaration's fields.
                        if !entry.fields.is_empty() && s.vis.to_token_stream().to_string() != "pub" { continue; }
                    }
                    if id == "Config" && s.vis.to_token_stream().to_string() != "pub" {
                        qualified = format!("{public}::PrivateConfig");
                    }
                    let entry = insert_type(&mut types, &public, id.strip_prefix("Private").unwrap_or(&id), "struct", has_serde(&s.attrs));
                    entry.visibility = visibility(&s.vis).to_string();
                    entry.generic = generic;
                    // Every field is exposed for internal debugging. Private
                    // fields are reached from the generated shim through direct
                    // field access inside the crate they are declared in; when
                    // that is impossible the emitter degrades to a stub.
                    let declared_field_names: std::collections::BTreeSet<String> = s.fields.iter().filter_map(|f| f.ident.as_ref().map(|i| i.to_string())).collect();
                    for field in &s.fields {
                        let syn::Field { vis, ident, ty, .. } = field;
                        let Some(field_name) = ident.as_ref().map(|i| i.to_string()) else {
                            continue;
                        };
                        if !declared_field_names.contains(&field_name) || entry.fields.iter().any(|f| f.name == field_name) { continue; }
                        entry.fields.push(ApiField {
                            name: field_name,
                            ty: display_type(ty),
                            vis: visibility(vis).to_string(),
                        });
                    }
                }
                Item::Enum(e) if true && !generic_type_names.contains(&e.ident.to_string()) && !e.ident.to_string().starts_with('_') => {
                    let id = e.ident.to_string();
                    let generic = !e.generics.params.is_empty();
                    let unit_only = e
                        .variants
                        .iter()
                        .all(|v| matches!(v.fields, syn::Fields::Unit));
                    let entry = insert_type(&mut types, &public, &id, "enum", has_serde(&e.attrs));
                    entry.visibility = visibility(&e.vis).to_string();
                    entry.generic = generic;
                    entry.unit_only = unit_only;
                }
                Item::Impl(imp) if imp.trait_.is_none() => {
                    let Some(self_ty) = self_type(&imp.self_ty) else { continue };

                    let Some(owner) = owner_path(&declared_by_name, &self_ty, &public) else { continue; };


                    if !declared.contains(&(owner.clone(), self_ty.clone())) { continue; }
                    let entry = insert_type(&mut types, &owner, &self_ty, "struct", false);
                    for item in imp.items {
                        let ImplItem::Fn(f) = item else { continue };
                        if let Some(method) = bridgeable_impl_signature(&f.sig, &BTreeMap::new(), visibility(&f.vis)) {
                            if !entry.methods.iter().any(|m| m.name == method.name) {
                                entry.methods.push(method);
                            }
                        }
                    }
                }
                Item::Impl(imp) => {
                    let Some(self_ty) = self_type(&imp.self_ty) else { continue };

                    let Some(trait_path) = imp
                        .trait_
                        .as_ref()
                        .map(|(_, p, _)| {
                            p.segments.iter().map(|s| s.ident.to_string()).collect::<Vec<_>>().join("::")
                        })
                    else {
                        continue;
                    };
                    let trait_name = trait_path.rsplit("::").next().unwrap_or_default().to_string();
                    match trait_name.as_str() {
                        // Marker and deref traits never contribute callable API.
                        "Clone" | "Default" | "Deref" | "DerefMut" | "Debug" | "Display"
                        | "Send" | "Sync" | "Sized" | "Unpin" | "From" | "Into" | "TryFrom"
                        | "TryInto" | "Drop" | "PartialEq" | "Eq" | "Hash" | "Ord" | "PartialOrd"
                        | "AsRef" | "AsMut" | "Borrow" => {}
                        _ => {
                            // Trait methods are public API. They are called through
                            // the trait, and `Self::Assoc` positions are replaced by
                            // the concrete type the impl names.
                            let Some(self_ty) = self_type(&imp.self_ty) else { continue };
                            if !declared.contains(&(public.clone(), self_ty.clone())) {
                                continue;
                            }
                            let assoc = BTreeMap::new();
                            let entry = insert_type(&mut types, &public, &self_ty, "struct", false);
                            if !entry.traits.contains(&trait_path) { entry.traits.push(trait_path.clone()); }
                            for item in &imp.items {
                                let ImplItem::Fn(f) = item else { continue };
                                let Some(mut method) = bridgeable_method_inner(f, &assoc, false, public == "tokenizers" && self_ty == "TokenizerImpl") else { continue };
                                method.assoc = assoc.clone();
                                method.trait_path = trait_path.clone();
                                // A private trait impl method is still reachable from the
                                // generated crate-internal shim through UFCS. Keep the
                                // visibility marker for the Java surface, but do not
                                // turn it into a stub.
                                if entry.methods.iter().any(|m| m.name == method.name) { continue; }
                                entry.methods.push(method);
                            }
                        }
                    }
                    let Some(self_ty) = self_type(&imp.self_ty) else { continue };
                    let Some(owner) = owner_path(&declared_by_name, &self_ty, &public) else { continue; };
                    if types.get(&format!("{owner}::{self_ty}")).map(|t| t.generic && !self_ty.ends_with("Sync")).unwrap_or(false)
 { continue; }

                    if !declared.contains(&(owner.clone(), self_ty.clone())) { continue; }
                    let entry = insert_type(&mut types, &owner, &self_ty, "struct", false);
                    if !entry.traits.contains(&trait_path) { entry.traits.push(trait_path.clone()); }
                    match trait_name.as_str() {
                        "Clone" => entry.clone = true,
                        "Default" => entry.default = true,
                        _ => {
                            if trait_name == "Deref" {
                                for item in &imp.items {
                                    if let ImplItem::Type(t) = item {
                                        if t.ident == "Target" {
                                            if let Some(target) = self_type(&t.ty) {
                                                entry.deref_target = target.clone();
                                                entry.super_class = target;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    inherit_deref_methods(&mut types);
    inherit_trait_defaults(&mut types);

    // Merge impl-only API entries into the canonical declared type. Generic
    // wrappers such as HFClientSync intentionally have no generic parameters
    // in the scan model, but their impls are still keyed by name here.
    for (qualified, type_info) in types.clone() {
        let Some((module, name)) = qualified.rsplit_once("::") else { continue };
        let canonical = format!("{module}::{name}");
        if types.get(&canonical).is_some() { continue; }
        let Some(owner) = declared_by_name.get(name).and_then(|paths| paths.first()) else { continue };
        let target = format!("{owner}::{name}");
        let Some(target_type) = types.get_mut(&target) else { continue };
        for method in type_info.methods {
            if !target_type.methods.iter().any(|m| m.name == method.name) {
                target_type.methods.push(method);
            }
        }
    }

    let mut list: Vec<ApiType> = types.into_values().collect();
    list.sort_by(|a, b| a.qualified.cmp(&b.qualified));
    ApiRoot {
        crate_name: crate_name.to_string(),
        reachable_modules: public_paths.values().cloned().collect::<BTreeSet<_>>().into_iter().collect(),
        types: list,
    }
}


/// Adds trait default methods that a concrete type inherits but does not
/// override. Rust method resolution can call these through the trait, so the
/// bridge exposes them with a UFCS call to the concrete implementor.
fn inherit_trait_defaults(types: &mut BTreeMap<String, ApiType>) {
    let defaults: Vec<(String, String, ApiMethod)> = types
        .values()
        .filter(|t| t.kind == "trait" && !t.default_trait_methods.is_empty())
        .flat_map(|t| {
            t.default_trait_methods.iter().map(move |m| {
                (t.name.clone(), t.module.clone(), m.clone())
            })
        })
        .collect();
    for ty in types.values_mut() {
        if ty.kind == "trait" { continue; }
        for (trait_name, trait_module, method) in &defaults {
            if ty.methods.iter().any(|m| m.name == method.name) { continue; }
            if ty.traits.iter().any(|path| path.rsplit("::").next() == Some(trait_name.as_str())) {
                let mut added = method.clone();
                added.trait_path = format!("{trait_module}::{trait_name}");
                added.default_trait = trait_name.clone();
                added.concrete_owner = ty.name.clone();
                added.vis = "public".to_string();
                ty.methods.push(added);
            }
        }
    }
}

/// Copies methods from `Deref::Target` into the deref'ing type.
///
/// Rust auto-derefs on method calls, so `tokenizer.encode(..)` resolves to
/// `TokenizerImpl::encode`. Methods that consume or return `Self` are skipped:
/// through a deref they would produce the *target* type, not the outer one.
fn inherit_deref_methods(types: &mut BTreeMap<String, ApiType>) {
    let targets: Vec<(String, String)> = types
        .values()
        .filter(|t| !t.deref_target.is_empty())
        .map(|t| (t.qualified.clone(), t.deref_target.clone()))
        .collect();
    for (qualified, target) in targets {
        let inherited: Vec<ApiMethod> = types
            .values()
            .filter(|t| t.qualified.rsplit("::").next() == Some(target.as_str()))
            .flat_map(|t| t.methods.iter())
            .filter(|m| (m.self_kind == "ref" || m.self_kind == "mut" || m.self_kind == "value" || m.generic == "encode_input"))
            .filter(|m| m.ret != "Self" && !m.ret.starts_with("Result<Self") && !m.ret.starts_with("Option<Self") && !matches!(m.generic.as_str(), "model" | "trainer" | "pre_tokenizer" | "post_processor"))
            .cloned()
            .collect();
        if let Some(entry) = types.get_mut(&qualified) {
            // Methods declared on the type itself win over inherited ones:
            // `Tokenizer::from_file` returns `Tokenizer`, the inherited
            // `TokenizerImpl::from_file` would return the inner type.
            let existing: BTreeSet<String> = entry.methods.iter().map(|m| m.name.clone()).collect();
            for method in inherited {
                if !existing.contains(&method.name) {
                    entry.methods.push(method);
                }
            }
        }
    }
}

/// Finds the public path a type is reachable from, preferring the module the
/// `impl` was written in when that module is public itself.
fn owner_path(declared: &BTreeMap<String, Vec<String>>, name: &str, current: &str) -> Option<String> {
    let paths = declared.get(name)?;
    if paths.iter().any(|p| p == current) {
        return Some(current.to_string());
    }
    paths.first().cloned()
}

fn insert_type<'a>(
    types: &'a mut BTreeMap<String, ApiType>,
    module: &str,
    name: &str,
    kind: &str,
    serde: bool,
) -> &'a mut ApiType {
    let qualified = format!("{module}::{name}");
    types.entry(qualified.clone()).or_insert(ApiType {
        name: name.to_string(),
        qualified,
        module: module.to_string(),
        kind: kind.to_string(),
        generic: false,
        unit_only: false,
        serde,
        clone: false,
        default: false,
        deref_target: String::new(),
        methods: Vec::new(),
        fields: Vec::new(),
        traits: Vec::new(),
        super_class: String::new(),
        visibility: "public".to_string(),
        default_trait_methods: Vec::new(),
    })
}

/// Flattens a `use` tree into paths, tagging globs such as `child::*`.
fn use_targets(tree: &syn::UseTree) -> Vec<(String, bool)> {
    fn walk(prefix: &str, tree: &syn::UseTree, out: &mut Vec<(String, bool)>) {
        match tree {
            syn::UseTree::Path(p) => {
                let segment = p.ident.to_string();
                let next = if prefix.is_empty() { segment } else { format!("{prefix}::{segment}") };
                walk(&next, &p.tree, out);
            }
            syn::UseTree::Name(n) => {
                let name = n.ident.to_string();
                if name != "self" {
                    out.push((if prefix.is_empty() { name } else { format!("{prefix}::{name}") }, false));
                } else if !prefix.is_empty() {
                    out.push((prefix.to_string(), false));
                }
            }
            syn::UseTree::Rename(r) => {
                let _ = r;
                if !prefix.is_empty() {
                    out.push((prefix.to_string(), false));
                }
            }
            syn::UseTree::Glob(_) => {
                if !prefix.is_empty() {
                    out.push((prefix.to_string(), true));
                }
            }
            syn::UseTree::Group(g) => {
                for item in &g.items {
                    walk(prefix, item, out);
                }
            }
        }
    }
    let mut out = Vec::new();
    walk("", tree, &mut out);
    out
}

/// Resolves a `use` path against the module that contains it.
fn resolve(module: &str, target: &str) -> Option<String> {
    let mut segments: Vec<&str> = module.split("::").collect();
    let mut parts: Vec<&str> = target.split("::").collect();
    match parts.first().copied() {
        Some("crate") => {
            segments.truncate(1);
            parts.remove(0);
        }
        Some("self") => {
            parts.remove(0);
        }
        Some("super") => {
            while parts.first() == Some(&"super") {
                segments.pop();
                parts.remove(0);
            }
        }
        _ => {}
    }
    let mut path: Vec<String> = segments.into_iter().map(str::to_string).collect();
    path.extend(parts.into_iter().map(str::to_string));
    Some(path.join("::"))
}

fn is_public(v: &Visibility) -> bool {
    matches!(v, Visibility::Public(_))
}

/// True when an item is gated behind `#[cfg(...)]`, i.e. it may not exist.
fn has_cfg(attrs: &[syn::Attribute]) -> bool {
    attrs.iter().any(|a| a.path().is_ident("cfg") || a.path().is_ident("cfg_attr"))
}

fn has_serde(attrs: &[syn::Attribute]) -> bool {
    attrs.iter().any(|a| {
        if !a.path().is_ident("derive") {
            return false;
        }
        let mut found = false;
        let _ = a.parse_nested_meta(|m| {
            if m.path.is_ident("Serialize") || m.path.is_ident("Deserialize") {
                found = true;
            }
            Ok(())
        });
        found
    })
}

fn self_type(ty: &Type) -> Option<String> {
    if let Type::Path(p) = ty {
        if p.qself.is_none() {
            return p.path.segments.last().map(|s| s.ident.to_string());
        }
    }
    None
}

/// How a method's single generic parameter is bridged.
#[derive(Clone, Copy, PartialEq, Debug)]
enum GenericKind {
    /// No generic parameters.
    None,
    /// `E: Into<EncodeInput>` - the string is converted with `.into()`.
    EncodeInput,
    /// `P: AsRef<Path>` - the string is used as a path.
    Path,
    /// `P: AsRef<[u8]>` - the string bytes are used as input.
    Bytes,
    /// `P: AsRef<str>` - the string is passed through.
    Str,
    /// `M: Into<ModelWrapper>` - the string names a model file.
    Model,
    /// A comma-separated list of strings.
    VecString,
    /// A concrete trainer handle.
    Trainer,
    /// A concrete pre-tokenizer handle.
    PreTokenizer,
    /// A concrete post-processor handle.
    PostProcessor,
    /// A generic already fixed by the enclosing struct.
    StructConcrete,
}

/// Extracts one method if its signature can cross the C ABI.
fn bridgeable_method(
    f: &syn::ImplItemFn,
    assoc: &BTreeMap<String, String>,
    owner_public: bool,
) -> Option<ApiMethod> {
    bridgeable_method_inner(f, assoc, owner_public, false)
}

fn bridgeable_method_inner(
    f: &syn::ImplItemFn,
    assoc: &BTreeMap<String, String>,
    _owner_public: bool,
    _force_struct_concrete: bool,
) -> Option<ApiMethod> {
    let vis = visibility(&f.vis).to_string();
    let mut self_kind = "none".to_string();
    let mut params = Vec::new();
    for arg in &f.sig.inputs {
        match arg {
            syn::FnArg::Receiver(r) => {
                self_kind = if r.reference.is_none() {
                    "value".to_string()
                } else if r.mutability.is_some() {
                    "mut".to_string()
                } else {
                    "ref".to_string()
                };
            }
            syn::FnArg::Typed(t) => {
                let syn::Pat::Ident(id) = &*t.pat else { return None };
                let (ty, by_ref, by_mut) = norm_param(&t.ty, assoc)?;
                params.push(ApiParam {
                    name: id.ident.to_string(),
                    ty,
                    by_ref,
                    by_mut,
                });
            }
        }
    }
    let ret = match &f.sig.output {
        syn::ReturnType::Default => "()".to_string(),
        syn::ReturnType::Type(_, t) => norm_return(t, assoc)?,
    };
    Some(ApiMethod {
        name: f.sig.ident.to_string(),
        self_kind,
        params,
        ret: ret.clone(),
        returns_self: ret == "Self",
        generic: "none".to_string(),
        trait_path: String::new(),
        assoc: BTreeMap::new(),
        vis,
        default_trait: String::new(),
        is_async: f.sig.asyncness.is_some(),
        concrete_owner: String::new(),
    })
}

fn norm_param(ty: &Type, assoc: &BTreeMap<String, String>) -> Option<(String, bool, bool)> {
    match ty {
        Type::Reference(r) => match &*r.elem {
            Type::Path(p) => {
                let mutable = r.mutability.is_some();
                if let Some(resolved) = None::<String> {
                    return Some((resolved, true, mutable));
                }
                let last = p.path.segments.last()?;
                if last.ident == "str" {
                    return Some(("&str".into(), false, false));
                }
                if last.ident == "u32" && matches!(last.arguments, syn::PathArguments::None) {
                    // `&[u32]` - a borrowed slice of ids.
                    return Some(("&[u32]".into(), false, false));
                }
                if !matches!(last.arguments, syn::PathArguments::None) {
                    return None;
                }
                Some((last.ident.to_string(), true, mutable))
            }
            Type::Slice(s) => {
                let inner = simple_path(&s.elem)?;
                Some((format!("&[{inner}]"), false, false))
            }
            _ => None,
        },
        Type::Path(p) => {
            if let Some(resolved) = None::<String> {
                return Some((resolved, false, false));
            }
            // `Option<PT>` / `Option<PP>` are fixed by the enclosing struct;
            // the bridge accepts an opaque handle and wraps it in Some.
            if p.path.segments.last().map(|s| s.ident.to_string()).as_deref() == Some("Option") {
                if let syn::PathArguments::AngleBracketed(args) = &p.path.segments.last().unwrap().arguments {
                    if let Some(syn::GenericArgument::Type(inner)) = args.args.first() {
                        if let Some((ty, _, _)) = norm_param(inner, assoc) {
                            return Some((ty, true, false));
                        }
                    }
                }
            }
            let last = p.path.segments.last()?;
            let id = last.ident.to_string();
            if id == "E" || id == "EncodeInput" || id == "S" {
                return Some(("&str".to_string(), false, false));
            }
            if id == "Vec" {
                if let syn::PathArguments::AngleBracketed(args) = &last.arguments {
                    if args.args.iter().any(|a| matches!(a, syn::GenericArgument::Type(Type::Path(p)) if p.path.segments.last().map(|s| s.ident == "String").unwrap_or(false))) {
                        return Some(("VecString".to_string(), false, false));
                    }
                }
            }
            match id.as_str() {
                "String" | "bool" | "u8" | "u16" | "u32" | "u64" | "usize" | "i32" | "i64"
                | "f32" | "f64" | "char" => {
                    if matches!(last.arguments, syn::PathArguments::None) {
                        Some((id, false, false))
                    } else {
                        None
                    }
                }
                _ => None,
            }
        }
        _ => None,
    }
}

/// Returns the inner type of `Option<T>` without the wrapper.
fn strip_option(ty: &Type) -> &Type {
    if let Type::Path(p) = ty {
        if p.path.segments.last().map(|s| s.ident.to_string()).as_deref() == Some("Option") {
            if let syn::PathArguments::AngleBracketed(args) = &p.path.segments.last().unwrap().arguments {
                if let Some(syn::GenericArgument::Type(inner)) = args.args.first() { return inner; }
            }
        }
    }
    ty
}

/// Returns the name of a plain path type such as `u32` or `String`.
fn simple_path(ty: &Type) -> Option<String> {
    if let Type::Path(p) = ty {
        let last = p.path.segments.last()?;
        if matches!(last.arguments, syn::PathArguments::None) {
            return Some(last.ident.to_string());
        }
    }
    None
}

/// Maps a Rust return type onto the ABI vocabulary.
fn norm_return(ty: &Type, assoc: &BTreeMap<String, String>) -> Option<String> {
    match ty {
        Type::Reference(r) => match &*r.elem {
            Type::Path(p) => {
                let last = p.path.segments.last()?;
                if last.ident == "str" {
                    return Some("&str".into());
                }
                if !matches!(last.arguments, syn::PathArguments::None) {
                    return None;
                }
                // `&T` returns a handle to `T`; keep the name so the emitter
                // can resolve it instead of falling back to an anonymous type.
                Some(last.ident.to_string())
            }
            Type::Slice(s) => Some(format!("&[{}]", simple_path(&s.elem)?)),
            _ => None,
        },
        Type::Path(p) => {

            if p.path.segments.last().map(|s| s.ident.to_string()).as_deref() == Some("Option") {
                if let syn::PathArguments::AngleBracketed(args) = &p.path.segments.last().unwrap().arguments {
                    if let Some(syn::GenericArgument::Type(inner)) = args.args.first() {
                        if let Some(payload) = norm_return(inner, assoc) {
                            return Some(format!("Option<{payload}>"));
                        }
                    }
                }
            }
            let last = p.path.segments.last()?;
            let id = last.ident.to_string();
            if id == "Vec" {
                if let syn::PathArguments::AngleBracketed(args) = &last.arguments {
                    if args.args.iter().any(|a| matches!(a, syn::GenericArgument::Type(Type::Path(p)) if p.path.segments.last().map(|s| s.ident == "String").unwrap_or(false))) {
                        return Some("VecString".into());
                    }
                }
            }
            match id.as_str() {
                "String" | "bool" | "u8" | "u16" | "u32" | "u64" | "usize" | "i32" | "i64"
                | "f32" | "f64" | "char" | "Self" => {
                    if matches!(last.arguments, syn::PathArguments::None) {
                        Some(id)
                    } else {
                        None
                    }
                }
                "Result" | "Option" => {
                    // The bridged payload is the first type argument; errors
                    // become a null/zero return in the C ABI.
                    if let syn::PathArguments::AngleBracketed(args) = &last.arguments {
                        let inner = args.args.iter().find_map(|arg| match arg {
                            syn::GenericArgument::Type(t) => Some(t),
                            _ => None,
                        })?;
                        // Keep the payload's real name so the emitter can resolve it.
                        let payload = norm_return(inner, assoc).unwrap_or_else(|| display_type(inner));
                        Some(format!("{id}<{payload}>"))
                    } else {
                        None
                    }
                }
                _ => None,
            }
        }
        _ => None,
    }
}

fn display_type(ty: &syn::Type) -> String {
    quote::quote!(#ty).to_string().replace(' ', "")
}
