//! Regenerates `include/tokenizers.h` from the Rust FFI sources using `cbindgen`.
//!
//! Run via: `cargo run --example gen_header` (or `make header`).

use std::path::PathBuf;

fn main() {
    let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let config = cbindgen::Config::from_file(crate_dir.join("cbindgen.toml"))
        .expect("failed to load cbindgen.toml");
    let out_path = crate_dir.join("include").join("tokenizers.h");
    std::fs::create_dir_all(out_path.parent().unwrap()).expect("failed to create include/");

    let changed = cbindgen::Builder::new()
        .with_crate(&crate_dir)
        .with_config(config)
        .generate()
        .expect("cbindgen failed to generate header")
        .write_to_file(&out_path);

    if changed {
        println!("Updated {}", out_path.display());
    } else {
        println!("{} is already up to date", out_path.display());
    }
}
