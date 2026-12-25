mod batch;
mod bpe;
mod dense;
mod experts;
mod generic;
mod kv_cache;
mod memory;
mod mlx;
mod qwen4;
mod safetensors;
mod server;
mod tokenizer;

use server::EngineConfig;
use std::path::PathBuf;

fn usage() -> ! {
    eprintln!(
        "microMLX — minimal Rust MLX inference engine for Mocal\n\
         Usage: micromlx --model-dir <DIR> [--host 127.0.0.1] [--port 18080]\n\
                         [--ssd-cache-dir <DIR>] [--ssd-max-gb 20]\n\
                         [--expert-slots <N>] [--idle-unload-secs 0] [--vision off|lazy]\n\
                or: micromlx batch --model-dir <DIR>   (general MLX models, JSON lines on stdin)"
    );
    std::process::exit(2);
}

#[tokio::main]
async fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("batch") {
        let dir = match args.get(1..3) {
            Some([flag, dir]) if flag == "--model-dir" => PathBuf::from(dir),
            _ => usage(),
        };
        if let Err(e) = batch::run(&dir) {
            eprintln!("microMLX batch error: {e}");
            std::process::exit(1);
        }
        return;
    }
    let mut model_dir: Option<PathBuf> = None;
    let mut host = "127.0.0.1".to_string();
    let mut port: u16 = 18080;
    let mut ssd_cache_dir: Option<PathBuf> = None;
    let mut ssd_max_gb: u64 = 20;
    let mut pinned_expert_slots: Option<usize> = std::env::var("MICROMLX_EXPERT_SLOTS")
        .ok()
        .and_then(|s| s.parse().ok());
    let mut idle_unload_secs: u64 = 0;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model-dir" => {
                i += 1;
                model_dir = args.get(i).map(PathBuf::from);
            }
            "--host" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    host = v.clone();
                }
            }
            "--port" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    port = v.parse().unwrap_or_else(|_| usage());
                }
            }
            "--ssd-cache-dir" => {
                i += 1;
                ssd_cache_dir = args.get(i).map(PathBuf::from);
            }
            "--ssd-max-gb" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    ssd_max_gb = v.parse().unwrap_or(20);
                }
            }
            "--expert-slots" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    pinned_expert_slots = v.parse().ok();
                }
            }
            "--idle-unload-secs" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    idle_unload_secs = v.parse().unwrap_or(0);
                }
            }
            "--vision" => {
                // Accepted for CLI compatibility; text-first engine ignores vision mode.
                i += 1;
            }
            "-h" | "--help" => usage(),
            other => {
                eprintln!("Unknown argument: {other}");
                usage();
            }
        }
        i += 1;
    }

    let model_dir = model_dir.unwrap_or_else(|| usage());
    let model_id = model_dir
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "qwen4".to_string());

    let cfg = EngineConfig {
        model_dir,
        model_id,
        host,
        port,
        ssd_cache_dir,
        ssd_max_gb,
        pinned_expert_slots,
        idle_unload_secs,
    };

    if let Err(e) = server::run_server(cfg).await {
        eprintln!("microMLX error: {e}");
        std::process::exit(1);
    }
}
