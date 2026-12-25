# microMLX

A minimal, standalone Rust inference engine built directly on top of [Apple MLX](https://github.com/ml-explore/mlx) (`libmlx.dylib`) for Apple Silicon Macs — no Python, Homebrew, or external runtime dependencies.

Originally built for [Mocal](https://github.com/YucelPeynirci/Mocal).

## Features

- **Direct MLX C++ FFI (`csrc/mlx_bridge.{h,cpp}`, `src/mlx.rs`):** Thin C ABI wrapping `mlx::core::array`, `quantized_matmul`, `gather_qmm`, `dequantize`, `conv1d`, `fast::rms_norm`, `fast::rope`, `fast::scaled_dot_product_attention`, `fast::gated_delta_update`, in-place unified-memory slot writes, and Metal cache management.
- **`qwen4_moe` Architecture (`src/qwen4.rs`):**
  - 4-stream HyperConnections (`hc_norm`, `h_pre`/`h_post`/`h_res`)
  - Zero-RAM `mmap` / `pread` Per-Layer Embeddings (PLE) n-gram hash table lookups across sharded quantized SafeTensors + causal dilated `conv1d` + sigmoid-gated projection
  - Hybrid layers: GatedDeltaNet linear attention and FullAttention with Query-Shared Attention (QSA) + partial RoPE
  - Routed SwitchMLP + shared expert
- **Experimental General MLX Model Support (`src/generic.rs`, `src/tokenizer.rs`):**
  - Unverified experimental server-mode support for common MLX SafeTensors checkpoints with `tokenizer.json`: `llama`, `mistral`, `qwen2`, `qwen2_moe`, `qwen3`, `qwen3_moe`, `gemma2`, `gemma3`/`gemma3_text`, `lfm2`, `mixtral`, and `phi3` (including SwitchMLP MoE via `gather_qmm`, `text_config` VLM text backbones, and ChatML / Llama 3 / Gemma / Phi-3 / Mistral chat templates). Only `qwen4_moe` is verified as Mocal's default architecture.
- **Bounded MoE Expert Offload (`src/experts.rs`):** Per-layer LRFU slot pool (`32..256` slots) with GPU-side sorted `gather_qmm` prefill and in-place unified-memory slot updates directly from read-only SafeTensors shards.
- **Live Memory & Pressure Adaptation (`src/memory.rs`):** Samples live macOS available headroom (`host_statistics64`), kernel VM pressure (`kern.memorystatus_vm_pressure_level`), and swap usage (`vm.swapusage`) with admission checks, an in-generation relief ladder, idle cache trimming, and hysteresis-gated expert growth.
- **RAM + Bounded SSD Prefix Cache (`src/kv_cache.rs`):** Snapshots attention KV, GatedDeltaNet recurrent, and PLE states at chat turn boundaries in RAM and on disk with LRU eviction (`--ssd-cache-dir`, `--ssd-max-gb`).
- **OpenAI-Compatible Server (`src/server.rs`):** Serves `/v1/chat/completions` (streaming SSE & non-streaming, `usage`, `reasoning_content`, JSON & XML `tool_calls`), `/v1/models`, `/health`, idle model unloading (`--idle-unload-secs`), and per-turn `telemetry.jsonl`.

## Batch mode for small dense models

`micromlx batch --model-dir <DIR>` loads an MLX-quantized `lfm2` (LFM2 / LFM2.5) or `qwen3` model once and reads JSON lines from stdin:

```json
{"chats":[[{"role":"user","content":"Hi"}]],"max_tokens":64,"temp":0.7,"seed":1,"debug":false}
```

and answers `{"texts":[...],"in":[prompt tokens],"out":[generated tokens]}` (`debug` adds `prompt_ids` / `token_ids`). Chats in one request are decoded together (left-padded). Sampling is seeded (`temp <= 0` is greedy). No prompt, prefix or KV cache is kept between requests. This mode does not touch the server, its prefix cache or the Qwen4 path. Thinking is disabled for Qwen3; input is not NFC-normalized.

## Requirements

- Apple Silicon Mac (`arm64`, macOS 14.0+)
- Rust toolchain (`cargo`) and a C++17 compiler (Xcode Command Line Tools)
- Built MLX C++ installation (`include/mlx/...`, `lib/libmlx.dylib`, `lib/mlx.metallib`)

## Build & Test

Point `MLX_DIR` to your MLX install prefix (containing `include/` and `lib/`):

```sh
MLX_DIR=/path/to/mlx-install MACOSX_DEPLOYMENT_TARGET=14.0 \
  cargo build --release --locked

MLX_DIR=/path/to/mlx-install MACOSX_DEPLOYMENT_TARGET=14.0 \
  cargo test --release --locked
```

## Usage

```sh
DYLD_LIBRARY_PATH=/path/to/mlx-install/lib \
  ./target/release/micromlx \
    --model /path/to/qwen4-model \
    --host 127.0.0.1 \
    --port 8080 \
    --ssd-cache-dir /path/to/cache \
    --ssd-max-gb 8
```

Run `./target/release/micromlx --help` for all options (including `--expert-slots`, `--max-context`, `--idle-unload-secs`, and `--telemetry-path`).

## License

MIT License — see [LICENSE](LICENSE).
