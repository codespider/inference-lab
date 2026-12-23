# inference-lab

A toolkit for **serving, benchmarking and tuning local LLMs** on your own hardware for everyday tasks such as coding, research and document analysis.

## Target platforms

| Platform | CPU architecture | GPU |
| --- | --- | --- |
| macOS | ARM64 | Apple Silicon |
| Linux | x86-64 (Intel or AMD) | NVIDIA |

## Benchmarking

The project explores how different **inference engines**, **quantization methods** and **runtime settings** affect latency, throughput, memory use and output quality on the same workloads.

## Quick start (Apple Silicon)

```sh
uv sync --extra mlx --extra ui
uv run inference-lab run "Explain Python generators" --model mlx-community/Llama-3.2-3B-Instruct-4bit --download
uv run inference-lab chat --model mlx-community/Llama-3.2-3B-Instruct-4bit
```

See [docs/mlx.md](docs/mlx.md) for details.
