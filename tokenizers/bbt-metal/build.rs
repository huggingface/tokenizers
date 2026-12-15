// Compiles the Obj-C++ Metal bridge into a static library with xcrun clang
// and links it. No external crates: the MSL source is embedded by the Rust
// side (include_str!) and compiled on the GPU at init.
fn main() {
    let out_dir = std::env::var("OUT_DIR").unwrap();
    let bridge = "macos/bridge.mm";
    println!("cargo:rerun-if-changed={bridge}");
    println!("cargo:rerun-if-changed=metal/qwen4.metal");

    let status = std::process::Command::new("xcrun")
        .args([
            "clang",
            "-c",
            "-fobjc-arc",
            "-fmodules",
            "-O2",
            "-std=gnu++17",
            "-mmacosx-version-min=11.0",
            bridge,
            "-o",
            &format!("{out_dir}/bridge.o"),
        ])
        .status()
        .expect("xcrun clang failed to run");
    assert!(status.success(), "bridge.mm failed to compile");

    let status = std::process::Command::new("xcrun")
        .args(["ar", "rcs", &format!("{out_dir}/libbbt_metal.a"), &format!("{out_dir}/bridge.o")])
        .status()
        .expect("ar failed");
    assert!(status.success(), "ar failed");

    println!("cargo:rustc-link-search=native={out_dir}");
    println!("cargo:rustc-link-lib=static=bbt_metal");
    println!("cargo:rustc-link-lib=c++");
    // link-lib (not link-arg) so the frameworks propagate to every binary in
    // the dependency graph — the encode-API integration links bbt-metal from
    // downstream crates (bbt-bench, tk-encode consumers).
    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=Foundation");
}