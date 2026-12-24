use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=csrc/mlx_bridge.h");
    println!("cargo:rerun-if-changed=csrc/mlx_bridge.cpp");
    println!("cargo:rerun-if-env-changed=MLX_DIR");

    let mlx_dir = env::var("MLX_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            // Default developer fallback to local Homebrew or standard prefix
            let hb = PathBuf::from("/opt/homebrew");
            if hb.join("include/mlx/mlx.h").exists() {
                hb
            } else {
                PathBuf::from("/usr/local")
            }
        });

    let inc_dir = mlx_dir.join("include");
    let lib_dir = mlx_dir.join("lib");

    if !inc_dir.join("mlx/mlx.h").exists() {
        panic!(
            "MLX headers not found at {}. Set MLX_DIR to the prefix built by scripts/build-mlx.sh.",
            inc_dir.display()
        );
    }

    let mut build = cc::Build::new();
    build
        .cpp(true)
        .file("csrc/mlx_bridge.cpp")
        .include("csrc")
        .include(&inc_dir)
        .flag("-std=c++20")
        .flag("-O3")
        .flag("-Wno-unused-parameter")
        .flag("-Wno-deprecated-copy");

    if let Ok(target) = env::var("MACOSX_DEPLOYMENT_TARGET") {
        build.flag(format!("-mmacosx-version-min={target}"));
    }

    build.compile("mlx_bridge");

    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=dylib=mlx");
    println!("cargo:rustc-link-lib=c++");
    if env::var("MICROMLX_PORTABLE_RPATH").ok().as_deref() == Some("1") {
        println!("cargo:rustc-link-arg=-Wl,-rpath,@loader_path/../Resources/mlx");
    } else {
        println!("cargo:rustc-link-arg=-Wl,-rpath,@loader_path/../Resources/mlx");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_dir.display());
    }
}
