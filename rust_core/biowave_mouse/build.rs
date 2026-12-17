//! With `--features onnx` on macOS, the prebuilt ONNX Runtime (CoreML provider) calls
//! `__isPlatformVersionAtLeast`, which lives in clang's runtime library; rustc does not link
//! it by default, so point the linker at it. Nothing happens for the default build.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let onnx = std::env::var_os("CARGO_FEATURE_ONNX").is_some();
    let macos = std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos");
    if !(onnx && macos) {
        return;
    }
    let out = std::process::Command::new("clang").arg("--print-resource-dir").output();
    match out {
        Ok(o) if o.status.success() => {
            let dir = String::from_utf8_lossy(&o.stdout).trim().to_string();
            println!("cargo:rustc-link-search=native={dir}/lib/darwin");
            println!("cargo:rustc-link-lib=static=clang_rt.osx");
        }
        _ => println!("cargo:warning=clang not found; the ONNX build may fail to link (__isPlatformVersionAtLeast)"),
    }
}
