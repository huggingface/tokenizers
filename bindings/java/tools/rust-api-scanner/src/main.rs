//! A generic Rust-to-JNI transpiler.
//!
//! It reads a Rust crate's source tree and produces everything a native bridge
//! needs, without any per-crate configuration:
//!
//! * `scan`  - walks the module tree and records every publicly reachable type
//!             and its inherent methods as JSON.
//! * `emit`  - turns that JSON into a Rust `cdylib` shim exporting a flat C ABI,
//!             a matching C header and the ABI IR used by the Java generator.
//! * `pipeline` - `scan` + `emit` in one step.
//! * `cargo` - writes the `Cargo.toml` of the shim crate.

mod emit;
mod model;
mod scan;

use std::path::{Path, PathBuf};

use model::ApiRoot;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let command = args.get(1).map(String::as_str).unwrap_or("help");
    match command {
        "scan" => {
            let (root, crate_name, out) = scan_args(&args);
            let api = scan::scan(&root, &crate_name);
            write_json(&out, &api);
            println!(
                "scanned {} public modules, {} types ({} with methods) -> {}",
                api.reachable_modules.len(),
                api.types.len(),
                api.types.iter().filter(|t| !t.methods.is_empty()).count(),
                out.display()
            );
        }
        "emit" => {
            let api: ApiRoot = read_json(Path::new(args.get(2).expect("usage: emit <api.json> <options>")));
            let options = emit::EmitOptions {
                library: args.get(3).cloned().unwrap_or_else(|| "Generated".into()),
                package: args.get(4).cloned().unwrap_or_else(|| "ai.huggingface.bindings.generated".into()),
                native_library: args.get(5).cloned().unwrap_or_else(|| "generated_jni".into()),
                shim_src: PathBuf::from(args.get(6).expect("missing shim output path")),
                header: PathBuf::from(args.get(7).expect("missing header output path")),
                abi: PathBuf::from(args.get(8).expect("missing abi output path")),
            };
            let result = emit::emit(&api, &options);
            println!(
                "emitted {} classes, {} C functions ({} methods skipped)",
                result.classes,
                result.exported_functions,
                result.skipped.len()
            );
            for skipped in &result.skipped {
                println!("  skipped {skipped} (signature outside the C ABI subset)");
            }
        }
        "pipeline" => {
            let (root, crate_name, out) = scan_args(&args);
            let api = scan::scan(&root, &crate_name);
            let json_path = out.join("api-scan.json");
            write_json(&json_path, &api);
            let options = emit::EmitOptions {
                library: crate_name.clone(),
                package: args.get(5).cloned().unwrap_or_else(|| format!("ai.huggingface.bindings.{crate_name}")),
                native_library: args.get(6).cloned().unwrap_or_else(|| format!("{crate_name}_jni")),
                shim_src: out.join("shim").join("src").join("lib.rs"),
                header: out.join("include").join(format!("{crate_name}.h")),
                abi: out.join("abi.json"),
            };
            // Private Rust items are only nameable from inside their own
            // crate, so the generated shim is compiled as a module of the
            // upstream crate rather than as a downstream dependency.
            let root = std::fs::canonicalize(&root).unwrap_or(root);
            let crate_root = root.parent().map(|p| p.to_path_buf()).unwrap_or_else(|| root.clone());
            let crate_ident = crate_name.replace('-', "_");
            let upstream_lib = std::fs::canonicalize(crate_root.join("src").join("lib.rs"))
                .unwrap_or_else(|_| crate_root.join("src").join("lib.rs"));
            let shim_src = std::fs::canonicalize(out.join("shim").join("src").join("lib.rs"))
                .unwrap_or_else(|_| out.join("shim").join("src").join("lib.rs"));
            std::fs::create_dir_all(shim_src.parent().unwrap()).ok();
            let marker = "// Generated debug bridge module; do not edit.";
            let existing = std::fs::read_to_string(&upstream_lib).unwrap_or_default();
            // Remove any previous generated declaration before appending the
            // current one; otherwise repeated pipeline runs duplicate `mod`.
            let mut lib_text = existing.split(marker).next().unwrap_or_default().trim_end().to_string();
            let decl = "pub mod nb_bridge;";
            let mut cleaned = Vec::new();
            let mut skip_path = false;
            for line in lib_text.lines() {
                if line.starts_with("#[path =") && line.contains("out/shim/src/lib.rs") {
                    skip_path = true;
                    continue;
                }
                if skip_path {
                    skip_path = false;
                    if line.trim() == decl { continue; }
                }
                if line.trim() == decl { continue; }
                cleaned.push(line);
            }
            lib_text = cleaned.join("\n");
            // `#[path]` is resolved from the directory containing lib.rs, so
            // start one directory above it: from.len()-1 already skips lib.rs,
            // and we need one more level to skip `src`.
            let lib_dir = upstream_lib.parent().unwrap_or(&root);
            // `#[path]` is resolved from the directory of lib.rs (`src/`), and
            // pathdiff_from already skips one component of `from`, so passing
            // `src/` yields the correct ../.. prefix from that directory.
            let rel = pathdiff_from(upstream_lib.parent().unwrap_or(lib_dir), &shim_src);
            lib_text.push_str(&format!("\n\n{marker}\n#[path = \"{rel}\"]\npub mod nb_bridge;\n"));
            std::fs::write(&upstream_lib, lib_text).ok();
            // Optional crate features, needed when the upstream crate has
            // feature-gated code (e.g. tokenizers requires a regex backend).
            let features = args.get(7).cloned().unwrap_or_default();
    let mut features = features;
    if !features.split(',').any(|f| f == "onig" || f == "fancy-regex") {
        if !features.is_empty() { features.push(','); }
        features.push_str("fancy-regex");
    }
            write_cargo(&out.join("shim"), &crate_root, &crate_name, &features);
            // The shim is compiled as a module of the upstream crate, so add a
            // staticlib target to the upstream manifest without hardcoding a
            // particular crate name.
            let cargo_toml = crate_root.join("Cargo.toml");
            if let Ok(text) = std::fs::read_to_string(&cargo_toml) {
                let virtual_manifest = !text.contains("[package]") && text.contains("[workspace]");
                let package_crate_root = crate_root.join("src").join("lib.rs").exists();
                if package_crate_root && !text.contains("crate-type = [\"lib\", \"staticlib\"]") {
                    if let Some(start) = text.find("[lib]") {
                        let end = text[start..].find("\n\n").map(|i| start + i).unwrap_or(text.len());
                        let section = &text[start..end];
                        if !section.contains("crate-type") {
                            let mut updated = text.clone();
                            updated.insert_str(end, "\ncrate-type = [\"lib\", \"staticlib\"]");
                            std::fs::write(&cargo_toml, updated).ok();
                        }
                    } else if !virtual_manifest {
                        let mut updated = text;
                        updated.push_str(&format!("\n[lib]\nname = \"{}\"\npath = \"src/lib.rs\"\ncrate-type = [\"lib\", \"staticlib\"]\n", crate_ident));
                        std::fs::write(&cargo_toml, updated).ok();
                    }
                }
            }
            let result = emit::emit(&api, &options);
            println!(
                "pipeline: {} types scanned, {} classes emitted, {} C functions",
                api.types.len(),
                result.classes,
                result.exported_functions
            );
        }
        "cargo" => {
            let dir = PathBuf::from(args.get(2).expect("usage: cargo <shim-dir> <upstream-dir> <crate> [features]"));
            let upstream = args.get(3).expect("missing upstream crate directory");
            let crate_name = args.get(4).expect("missing upstream crate name");
            let features = args.get(5).cloned().unwrap_or_default();
            // Guard against writing the manifest next to the upstream sources:
            // the shim directory must be the one that holds the generated lib.rs.
            if !dir.join("src").join("lib.rs").is_file() {
                eprintln!("refusing to write: {} has no src/lib.rs (pass the shim directory)", dir.display());
                std::process::exit(2);
            }
            write_cargo(&dir, Path::new(upstream), &crate_name, &features);
            println!("wrote {}", dir.join("Cargo.toml").display());
        }
        _ => {
            eprintln!("usage:");
            eprintln!("  rust-api-scanner scan <src-dir> <crate-name> <api.json>");
            eprintln!("  rust-api-scanner emit <api.json> <library> <java-package> <native-library> <shim.rs> <header.h> <abi.json>");
            eprintln!("  rust-api-scanner pipeline <src-dir> <crate-name> <out-dir> [java-package] [native-library]");
            eprintln!("  rust-api-scanner cargo <shim-dir> <upstream-dir> <crate> [features]");
            std::process::exit(2);
        }
    }
}

fn scan_args(args: &[String]) -> (PathBuf, String, PathBuf) {
    (
        PathBuf::from(args.get(2).expect("missing src dir")),
        args.get(3).cloned().unwrap_or_else(|| "crate".into()),
        PathBuf::from(args.get(4).expect("missing api.json output path")),
    )
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> T {
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("cannot parse {}: {e}", path.display()))
}

fn write_json<T: serde::Serialize>(path: &Path, value: &T) {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).ok();
    }
    std::fs::write(path, serde_json::to_string_pretty(value).unwrap())
        .unwrap_or_else(|e| panic!("cannot write {}: {e}", path.display()));
}

/// Relative path from `from` to `to` for a generated `#[path]` attribute.
fn pathdiff_from(from: &std::path::Path, to: &std::path::Path) -> String {
    let from = from.canonicalize().unwrap_or_else(|_| from.to_path_buf());
    let to = to.canonicalize().unwrap_or_else(|_| to.to_path_buf());
    let from: Vec<_> = from.components().collect();
    let to: Vec<_> = to.components().collect();
    let mut common = 0;
    while common < from.len() && common < to.len() && from[common] == to[common] {
        common += 1;
    }
    let mut out = std::path::PathBuf::new();
    for _ in common..from.len() {
        out.push("..");
    }
    for part in &to[common..] {
        out.push(part.as_os_str());
    }
    out.to_string_lossy().replace('\\', "/")
}

fn write_cargo(dir: &Path, _upstream: &Path, crate_name: &str, features: &str) {
    std::fs::create_dir_all(dir).ok();
    let ident = crate_name.replace('-', "_");
    let shim_name = format!("nb_{ident}");
    let mut manifest = format!(
        "[package]\nname = \"{shim_name}\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n\
         [lib]\nname = \"{shim_name}\"\ncrate-type = [\"cdylib\", \"staticlib\"]\n\n\
         [profile.release]\nopt-level = 2\nlto = false\ncodegen-units = 8\ndebug = false\nstrip = true\n"
    );
    if !features.is_empty() {
        manifest.push_str(&format!("\n[dependencies.{}]\npath = \"{}\"\nfeatures = [\"{}\"]\n", ident, crate_name, features));
        manifest.push_str(&format!("\n[features]\ndefault = [\"enabled\"]\nenabled = [\"{}/{}]\n", ident, features));
    }
    std::fs::write(dir.join("Cargo.toml"), manifest).unwrap();
}
