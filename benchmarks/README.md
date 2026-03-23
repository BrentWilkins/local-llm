# Local LLM Benchmarks

Compare local MLX models against Claude via standardized benchmarks using [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness).

## Models

| Model | Quant | Size | Port | Backend |
|---|---|---|---|---|
| Qwen3-Coder 30B | 8-bit | ~32 GB | 8001 | mlx-lm |
| Devstral-Small-2 24B | 4-bit | ~14 GB | 8002 | mlx-lm |
| Llama 3.3 70B | 4-bit | ~40 GB | 8003 | mlx-lm |
| Claude Opus 4.6 | Cloud | — | 4000 | AWS Bedrock (via litellm proxy) |

All three local models fit simultaneously in 128 GB unified RAM (~86 GB total).

Optionally swap Llama for Qwen3-Coder 30B 4-bit (~19 GB, `./run_benchmarks.sh qwen4`) for speed comparisons.

## Benchmarks

| Benchmark | What it tests |
|---|---|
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

- MLX models served via [mlx-lm](https://github.com/ml-explore/mlx-examples/tree/main/llms/mlx_lm) (see `~/local_ai/moa/serve.sh`)
- For Claude benchmarks: AWS credentials configured for Bedrock

## Usage

### Local models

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
# Run all models
./run_speed_bench.sh all

# Or individual models
./run_speed_bench.sh llama
./run_speed_bench.sh claude
```

Local models use `mlx_lm.benchmark` for clean tok/s numbers. Claude uses client-side timing against the litellm proxy. Results are saved as `speed.json` in each model's results directory.

### Compare results

```bash
# Print comparison table
uv run python compare_results.py

# Also generate Pareto frontier plots (quality vs speed)
uv run python compare_results.py --plot
```

## Results

Results are saved per-model under `results/` with timestamps. The comparison script auto-discovers all model directories and prints a summary table with accuracy scores, generation speed (tok/s), and memory usage.

With `--plot`, it generates:

- `results/pareto.png` — average accuracy vs generation speed with Pareto frontier
- `results/pareto_per_task.png` — per-task scatter plots
