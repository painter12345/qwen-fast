# qwen-fast

A small launcher that runs **Qwen3.5-9B** fast on your own computer. It combines the model with a **DFlash2** drafter (speculative decoding) on [llama.cpp](https://github.com/ggml-org/llama.cpp), with settings tuned for an 8 GB graphics card and up to 48K context.

Measured on an RTX 5050 Laptop GPU (8 GB, about 65 W), temperature 0.6, thinking on:

| Task | Tokens per second |
|---|---|
| Math | 220 |
| Reasoning | 209 |
| Code | 195 |
| Extraction | 169 |
| Explanations | 140 |
| Writing | 116 |
| Roleplay | 112 |
| **Average** | **160** |
| Same model without the drafter | 60 |

## What you need

| System | Hardware |
|---|---|
| Linux x86_64 | NVIDIA GPU with 8 GB VRAM and a current driver (580 or newer is best) |
| macOS | Apple Silicon (M1 or newer), 16 GB memory or more recommended |

About 7 GB of free disk space (8 GB while it installs). Intel Macs, AMD GPUs and Windows are not supported.

The speeds above are from Linux. On the Mac it runs on Metal with the same models, the speed there has not been measured yet.

## Install

Linux:

```sh
mkdir -p ~/.local/bin
curl -fL -o ~/.local/bin/qwen-fast https://github.com/painter12345/qwen-fast/releases/latest/download/qwen-fast-linux-x86_64
chmod +x ~/.local/bin/qwen-fast
~/.local/bin/qwen-fast --setup
```

Mac:

```sh
mkdir -p ~/.local/bin
curl -fL -o ~/.local/bin/qwen-fast https://github.com/painter12345/qwen-fast/releases/latest/download/qwen-fast-macos-arm64
chmod +x ~/.local/bin/qwen-fast
~/.local/bin/qwen-fast --setup
```

`--setup` downloads llama.cpp and both models from their original sources and checks every file by sha256. If it gets interrupted, run it again and it continues.

Or build it yourself with Rust: `cargo install --git https://github.com/painter12345/qwen-fast`

## Use

```sh
qwen-fast
```

Then open http://127.0.0.1:8080 for the web UI, or use the OpenAI-compatible API at `http://127.0.0.1:8080/v1`.

| Command | What it does |
|---|---|
| `qwen-fast` | start, only reachable from this computer |
| `qwen-fast --remote` | also reachable from the network, protected by an API key |
| `qwen-fast --show-key` | print the API key |
| `qwen-fast --new-key` | make a new API key |
| `qwen-fast --setup` | download everything that is missing |

Everything else is passed on to `llama-server`.

On Linux the launcher looks at the free VRAM and picks the largest context that fits, from 48K down to 8K. 48K needs about 7.5 GB of free VRAM, 32K about 7.1 GB, 8K about 6.5 GB. You can set it yourself too: `qwen-fast -c 16384`

`--remote` uses plain http. Only use it in a network you trust or through a VPN such as Tailscale.

## Where the files go

- llama.cpp: `~/.local/opt/llama.cpp/llama-b13267`
- Models: `~/.lmstudio/models` (LM Studio finds them there too)

To run from a USB stick, put the folder `llama-b13267` and a folder `models` with both `.gguf` files next to the `qwen-fast` program.

## Credits

This repository only contains the launcher. The models and the engine are made by others:

- Model: [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) (Apache-2.0), quantized by [unsloth](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF) as IQ4_XS
- Drafter: [oneiron-dev/Qwen3.5-9B-DFlash2-GGUF](https://huggingface.co/oneiron-dev/Qwen3.5-9B-DFlash2-GGUF) (Apache-2.0), Q4_K_M
- Engine: [llama.cpp](https://github.com/ggml-org/llama.cpp) b13267 (MIT)

The launcher itself is under the MIT license.
