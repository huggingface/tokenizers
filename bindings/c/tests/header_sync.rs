//! Verifies that the checked-in `include/tokenizers.h` matches `cbindgen` output byte for byte.

use std::path::PathBuf;

#[test]
fn header_is_in_sync_with_cbindgen() {
    let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let config = cbindgen::Config::from_file(crate_dir.join("cbindgen.toml"))
        .expect("failed to load cbindgen.toml");

    let mut generated = Vec::new();
    cbindgen::Builder::new()
        .with_crate(&crate_dir)
        .with_config(config)
        .generate()
        .expect("cbindgen failed to generate header")
        .write(&mut generated);

    let generated = String::from_utf8(generated).expect("header must be valid UTF-8");
    let checked_in = std::fs::read_to_string(crate_dir.join("include").join("tokenizers.h"))
        .expect("failed to read include/tokenizers.h");

    assert_eq!(
        checked_in, generated,
        "include/tokenizers.h is out of sync with Rust sources; run `make header` to regenerate"
    );
}
