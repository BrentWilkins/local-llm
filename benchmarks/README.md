# Local LLM Benchmarks

Compare local LLM models against Claude via standardized benchmarks using [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness). Supports macOS (MLX) and Linux (llama.cpp/CUDA).

## Hardware auto-detection

Scripts auto-detect hardware and prefix result directories with a tag like `mac-m2ultra--` or `linux-rtx-4090--`. Override with `HW_TAG=custom-name`. Results from different machines can be combined for cross-platform comparison.

## Models

### macOS (MLX)

| Model | Quant | Size | Port | Backend |
| --- | --- | --- | --- | --- |
| Qwen3-Coder 30B | 8-bit | ~32 GB | 8001 | mlx-lm |
| Devstral-Small-2 24B | 4-bit | ~14 GB | 8002 | mlx-lm |
| Llama 3.3 70B | 4-bit | ~40 GB | 8003 | mlx-lm |
| Qwen3-Coder 30B | 4-bit | ~19 GB | 8003 | mlx-lm |
| Claude Opus 4.6 | Cloud | — | 4000 | AWS Bedrock (via litellm proxy) |

All three local models fit simultaneously in 128 GB unified RAM (~86 GB total).

### Linux (llama.cpp / CUDA)

| Model | Quant | Size | Ctx size | Port | Backend |
| --- | --- | --- | --- | --- | --- |
| Qwen3-Coder 30B | Q4_K_M | ~18 GB | 32768 | 8090 | llama-server |
| Qwen3-Coder 30B | Q5_K_M | ~21 GB | 8192 | 8090 | llama-server |
| Devstral 24B | Q4 (as pulled via Ollama) | ~14 GB | 32768 | 8090 | llama-server |
| DeepSeek-R1-Distill-Qwen 32B | Q4_K_M (as pulled via Ollama) | ~19 GB | 8192 | 8090 | llama-server |

All fit individually in 24 GB VRAM (RTX 4090), but only one model is served at a time. Start
`llama-server` manually before running benchmarks.

**Models pulled via Ollama**: the Devstral and R1-Distill entries above reuse GGUF blobs that
Ollama already downloaded (`ollama pull devstral:24b`, `ollama pull r1-distill:8k`) rather than
re-downloading the same weights separately. Point `llama-server` directly at the blob file in
Ollama's internal storage:

```bash
# Devstral 24B (ctx 32768)
llama-server -m /usr/share/ollama/.ollama/models/blobs/sha256-b3a2c9a8fef9be8d2ef951aecca36a36b9ea0b70abe9359eab4315bf4cd9be01 \
    --port 8090 -ngl 99 --ctx-size 32768

# R1-Distill-Qwen 32B, 8k tag (ctx 8192)
llama-server -m /usr/share/ollama/.ollama/models/blobs/sha256-37f465b760d1c68208f1bcc873dff638a60d367844486fabc370bc5a47d7e227 \
    --port 8090 -ngl 99 --ctx-size 8192
```

Only one `llama-server` instance runs at a time on port 8090 — stop the current one (and make
sure Ollama itself isn't holding the GPU with `ollama ps` / `ollama stop <model>`) before
starting the next.

**Caveat**: these blob paths point into Ollama's internal content-addressed storage
(`/usr/share/ollama/.ollama/models/blobs/`). They will break if the model is ever removed with
`ollama rm devstral:24b` (etc.) — accepted for now to avoid a redundant multi-GB download, but
worth knowing if `llama-server` suddenly can't find the file.

Not every Ollama-downloaded GGUF works with mainline llama.cpp — some newer architectures
(e.g. `gpt-oss`, `glm-4.7-*`, and `qwen3.6`) either use Ollama's own inference engine with
architecture tags llama.cpp doesn't recognize, or have GGUF metadata (e.g. incomplete MRoPE
`rope.dimension_sections`) that llama.cpp's loader rejects outright. Verify with a real load
test (`llama-server -m <blob> --port 8090 -ngl 99 -n 1`) before wiring a new Ollama model into
`run_benchmarks.sh`.

## Benchmarks

| Benchmark | What it tests |
| --- | --- |
| GSM8K | Math reasoning (5-shot) |
| HumanEval Instruct | Code generation |
| IFEval | Instruction following |
| DROP | Reading comprehension / extraction |
| Minerva Math500 | Math problem solving (4-shot) |

Default: 100 samples per task. Edit `LIMIT` in `run_benchmarks.sh` (set to `null` for full dataset).

### Custom task overrides

The `tasks/` directory contains local overrides for `humaneval_instruct` and `drop` that fix response parsing for chat models:

- **HumanEval**: Better code extraction filter that handles markdown code blocks (the upstream filter assumes models output raw code without fences)
- **DROP**: Improved prompt for concise answers, `\n` stop sequence instead of `.`, and post-processing to extract answers from verbose responses
- **Minerva Math500**: Better answer extraction that reads `\boxed{}` first instead of requiring the exact phrase `"Final Answer: The final answer is X. I hope it is correct."`

## Prerequisites

### macOS

- MLX models served via [mlx-lm](https://github.com/ml-explore/mlx-examples/tree/main/llms/mlx_lm) (see `~/local_ai/moa/serve.sh`)
- For Claude benchmarks: AWS credentials configured for Bedrock

### Linux

- NVIDIA drivers + CUDA toolkit (`nvcc`)
- [llama.cpp](https://github.com/ggml-org/llama.cpp) built with CUDA — provides `llama-server` and `llama-bench`
- GGUF model file (e.g., `Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf`)

**Install llama.cpp with CUDA:**

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp

# CUDA 12.8 headers are incompatible with GCC 13+.
# Use CUDA 12.6 if both are installed (common on Ubuntu 24.04).
cmake -B build -DGGML_CUDA=ON \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.6/bin/nvcc
cmake --build build --config Release -j$(nproc)

# Add to PATH (or symlink into ~/bin, /usr/local/bin, etc.)
export PATH="$PWD/build/bin:$PATH"
```

Verify: `llama-server --version` and `llama-bench --version`.

**Download a GGUF model:**

```bash
mkdir -p ~/models
# Example: Qwen3-Coder 30B Q4_K_M (~19 GB, fits RTX 4090 24 GB VRAM)
wget -c -O ~/models/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf \
    "https://huggingface.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF/resolve/main/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf"
```

## Usage

### macOS — MLX models

Start the MLX servers first:

```bash
cd ~/local_ai/moa && ./serve.sh start
```

Then run benchmarks:

```bash
# Run individual models
./run_benchmarks.sh qwen8     # Qwen3-Coder 8-bit (port 8001)
./run_benchmarks.sh devstral  # Devstral-Small-2 (port 8002)
./run_benchmarks.sh llama     # Llama 3.3 70B 4-bit (port 8003)
./run_benchmarks.sh qwen4     # Qwen3-Coder 4-bit (port 8003, optional swap)

# Run all local models sequentially
./run_benchmarks.sh all
```

### Linux — llama-server models

Start `llama-server` with your GGUF model:

```bash
llama-server -m ~/models/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf --port 8090 -ngl 99 --ctx-size 32768
```

Then run benchmarks:

```bash
./run_benchmarks.sh qwen4-gguf  # Q4_K_M
./run_benchmarks.sh qwen5-gguf  # Q5_K_M
```

For models pulled via Ollama (see the Ollama blob commands above), start `llama-server`
against the blob path with the matching `--ctx-size`, then:

```bash
./run_benchmarks.sh devstral-24b-gguf     # Devstral 24B, ctx 32768
./run_benchmarks.sh r1-distill-8k-gguf    # R1-Distill-Qwen 32B, ctx 8192
```

All GGUF/llama-server runs use `--gen_kwargs temperature=0` (greedy decoding) for
reproducible, comparable accuracy scores across models.

### Claude (via Bedrock)

Claude benchmarks require a litellm proxy to translate OpenAI-compatible requests to Bedrock. A wrapper proxy is also needed because Bedrock rejects whitespace-only stop sequences (like `\n`) that lm-eval sends.

**Step 1: Start litellm on port 4001 (internal)**

```bash
uv run litellm --model bedrock/us.anthropic.claude-opus-4-6-v1 --port 4001 --drop_params &
```

`--drop_params` tells litellm to silently drop unsupported parameters (e.g., `seed`) that Bedrock rejects.

**Step 2: Start the stop-sequence filter proxy on port 4000**

```bash
uv run python litellm_wrapper.py &
```

This tiny FastAPI proxy sits in front of litellm and strips whitespace-only stop sequences before they reach Bedrock. Without this, Bedrock returns `400 Bad Request` for stop sequences like `"\n"` or `"\n\n"`.

**Step 3: Run Claude benchmarks**

```bash
./run_benchmarks.sh claude
```

### Speed benchmarks

Measure generation speed independently from accuracy:

```bash
# macOS — uses mlx_lm.benchmark (raw throughput, no server overhead)
./run_speed_bench.sh llama
./run_speed_bench.sh all

# Linux — uses llama-bench (raw throughput, no server overhead)
# Stop llama-server first (llama-bench needs exclusive GPU access)
GGUF_MODEL_PATH=~/models/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf ./run_speed_bench.sh qwen4-gguf
GGUF_MODEL_PATH=~/models/Qwen3-Coder-30B-A3B-Instruct-Q5_K_M.gguf ./run_speed_bench.sh qwen5-gguf

# Claude — client-side timing against litellm proxy
./run_speed_bench.sh claude
```

Local models use native benchmark tools (`mlx_lm.benchmark` on Mac, `llama-bench` on Linux) for raw inference throughput without server overhead. Results are saved as `speed.json` in each model's results directory.

### Compare results

```bash
# Print comparison table
uv run python compare_results.py

# Also generate Pareto frontier plots (quality vs speed)
uv run python compare_results.py --plot
```

### Cross-platform comparison

Copy result directories between machines to compare side-by-side:

```bash
# On Linux, after benchmarks complete:
scp -r results/linux-rtx-4090--* mac-host:~/code/local-llm/benchmarks/results/

# On Mac, with both sets of results present:
uv run python compare_results.py --plot
```

When results from multiple hardware platforms are present, the comparison table adds a "Hardware" row and plots use different marker shapes per platform (circles for Mac, squares for Linux).

## Results

Results are saved per-model under `results/<hw_tag>--<model>/` with timestamps. The comparison script auto-discovers all model directories and prints a summary table with accuracy scores, generation speed (tok/s), and memory usage.

With `--plot`, it generates:

- `results/pareto.png` — average accuracy vs generation speed with Pareto frontier
- `results/pareto_per_task.png` — per-task scatter plots
