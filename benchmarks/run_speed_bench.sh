#!/bin/bash
set -euo pipefail

# Speed benchmark for local LLM models and Claude via Bedrock.
# Supports MLX (macOS) and llama-server (Linux/CUDA).
# Results saved to results/<hw_tag>--<label>/speed.json

OUTPUT_DIR="./results"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
MOA_DIR="$(cd "$SCRIPT_DIR/../moa" && pwd)"

source "$SCRIPT_DIR/lib_hw.sh"

# Benchmark settings
PROMPT_TOKENS=512
GEN_TOKENS=256
NUM_TRIALS=5

HW_TAG=$(detect_hw_tag)
echo "Hardware tag: $HW_TAG"

run_mlx_speed() {
	local model="$1"
	local label="$2"
	local outdir="$OUTPUT_DIR/${HW_TAG}--${label}"
	mkdir -p "$outdir"

	echo "=== Speed benchmark: $label ==="
	# Run mlx_lm.benchmark from the moa venv (which has mlx-lm installed)
	output=$(cd "$MOA_DIR" && uv run python -m mlx_lm.benchmark \
		--model "$model" \
		-p "$PROMPT_TOKENS" \
		-g "$GEN_TOKENS" \
		-n "$NUM_TRIALS" 2>&1)

	echo "$output"

	# Parse averages line: "Averages: prompt_tps=X, generation_tps=Y, peak_memory=Z"
	avg_line=$(echo "$output" | grep "^Averages:" || true)
	if [[ -z "$avg_line" ]]; then
		echo "  ERROR: Could not find Averages line in benchmark output"
		return 1
	fi
	local prompt_tps="" gen_tps="" peak_mem=""
	[[ "$avg_line" =~ prompt_tps=([0-9.]+) ]] && prompt_tps="${BASH_REMATCH[1]}"
	[[ "$avg_line" =~ generation_tps=([0-9.]+) ]] && gen_tps="${BASH_REMATCH[1]}"
	[[ "$avg_line" =~ peak_memory=([0-9.]+) ]] && peak_mem="${BASH_REMATCH[1]}"

	if [[ -z "$prompt_tps" || -z "$gen_tps" || -z "$peak_mem" ]]; then
		echo "  ERROR: Failed to parse speed values from: $avg_line"
		return 1
	fi

	cat >"$outdir/speed.json" <<EOF
{
    "model": "$model",
    "label": "$label",
    "prompt_tokens": $PROMPT_TOKENS,
    "generation_tokens": $GEN_TOKENS,
    "num_trials": $NUM_TRIALS,
    "prompt_tps": $prompt_tps,
    "generation_tps": $gen_tps,
    "peak_memory_gb": $peak_mem
}
EOF
	echo "  -> Saved to $outdir/speed.json"
	echo ""
}

run_llama_speed() {
	local model_path="$1"
	local label="$2"
	local outdir="$OUTPUT_DIR/${HW_TAG}--${label}"
	mkdir -p "$outdir"

	echo "=== Speed benchmark: $label (via llama-bench) ==="

	# llama-bench measures raw inference throughput — no server overhead.
	# JSON goes to stdout, model loading logs to stderr (shown to user).
	local bench_json
	local bench_err
	bench_err=$(mktemp)
	trap 'rm -f "$bench_err"' RETURN
	if ! bench_json=$(llama-bench \
		-m "$model_path" \
		-p "$PROMPT_TOKENS" \
		-n "$GEN_TOKENS" \
		-r "$NUM_TRIALS" \
		-o json 2>"$bench_err"); then
		echo "  ERROR: llama-bench failed. Is another process using the GPU?"
		echo "  (Stop llama-server before running speed benchmarks)"
		cat "$bench_err"
		return 1
	fi
	if [[ -z "$bench_json" ]]; then
		echo "  ERROR: No JSON output from llama-bench"
		return 1
	fi

	# Pass JSON via stdin to avoid shell interpolation issues
	echo "$bench_json" | MODEL_PATH="$model_path" LABEL="$label" OUTDIR="$outdir" \
		PROMPT_TOKENS="$PROMPT_TOKENS" GEN_TOKENS="$GEN_TOKENS" NUM_TRIALS="$NUM_TRIALS" \
		uv run python -c "
import json, os, sys

entries = json.load(sys.stdin)

prompt_tps = None
gen_tps = None
model_size_gb = None
for entry in entries:
    if entry.get('n_gen', 0) == 0:
        prompt_tps = entry.get('avg_ts')
    else:
        gen_tps = entry.get('avg_ts')
    if entry.get('model_size') and model_size_gb is None:
        model_size_gb = round(entry['model_size'] / 1024**3, 2)

peak_mem = model_size_gb

if prompt_tps:
    print(f'  Prompt: {prompt_tps:.1f} tok/s')
if gen_tps:
    print(f'  Generation: {gen_tps:.1f} tok/s')
if peak_mem:
    print(f'  Peak VRAM: {peak_mem:.1f} GB')

result = {
    'model': os.environ['MODEL_PATH'],
    'label': os.environ['LABEL'],
    'prompt_tokens': int(os.environ['PROMPT_TOKENS']),
    'generation_tokens': int(os.environ['GEN_TOKENS']),
    'num_trials': int(os.environ['NUM_TRIALS']),
    'prompt_tps': round(prompt_tps, 3) if prompt_tps else None,
    'generation_tps': round(gen_tps, 3) if gen_tps else None,
    'peak_memory_gb': peak_mem,
}
outdir = os.environ['OUTDIR']
with open(f'{outdir}/speed.json', 'w') as f:
    json.dump(result, f, indent=4)
print(f'  -> Saved to {outdir}/speed.json')
"
	echo ""
}

run_claude_speed() {
	local outdir="$OUTPUT_DIR/${HW_TAG}--claude-opus-4-6"
	mkdir -p "$outdir"

	echo "=== Speed benchmark: Claude Opus 4.6 (via Bedrock) ==="
	echo "  Sending $NUM_TRIALS requests with ~$GEN_TOKENS token responses..."

	# Use python to time requests to the litellm proxy
	OUTDIR="$outdir" GEN_TOKENS="$GEN_TOKENS" NUM_TRIALS="$NUM_TRIALS" \
		uv run python -c "
import json, os, time, urllib.request

url = 'http://localhost:4000/v1/chat/completions'
gen_tokens = int(os.environ['GEN_TOKENS'])
num_trials = int(os.environ['NUM_TRIALS'])
outdir = os.environ['OUTDIR']

payload = {
    'model': 'bedrock/us.anthropic.claude-opus-4-6-v1',
    'messages': [{'role': 'user', 'content': 'Write a detailed essay about the history of computing, from Charles Babbage to modern AI. Include specific dates, names, and technical details. Make it approximately 500 words.'}],
    'max_tokens': gen_tokens,
}

gen_tps_list = []
for i in range(num_trials):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={'Content-Type': 'application/json'})
    start = time.perf_counter()
    resp = urllib.request.urlopen(req)
    elapsed = time.perf_counter() - start
    body = json.loads(resp.read())
    completion_tokens = body.get('usage', {}).get('completion_tokens', 0)
    tps = completion_tokens / elapsed if elapsed > 0 else 0
    gen_tps_list.append(tps)
    print(f'  Trial {i+1}: {completion_tokens} tokens in {elapsed:.2f}s = {tps:.1f} tok/s')

avg_tps = sum(gen_tps_list) / len(gen_tps_list)
print(f'  Average: {avg_tps:.1f} tok/s')

result = {
    'model': 'bedrock/us.anthropic.claude-opus-4-6-v1',
    'label': 'claude-opus-4-6',
    'prompt_tokens': None,
    'generation_tokens': gen_tokens,
    'num_trials': num_trials,
    'prompt_tps': None,
    'generation_tps': round(avg_tps, 3),
    'peak_memory_gb': None,
}
with open(f'{outdir}/speed.json', 'w') as f:
    json.dump(result, f, indent=4)
print(f'  -> Saved to {outdir}/speed.json')
"
	echo ""
}

case "${1:-all}" in
qwen8)
	run_mlx_speed "mlx-community/Qwen3-Coder-30B-A3B-Instruct-8bit" "qwen3-coder-30b-8bit"
	;;
devstral)
	run_mlx_speed "mlx-community/Devstral-Small-2-24B-Instruct-2512-4bit" "devstral-small-2-4bit"
	;;
llama)
	run_mlx_speed "mlx-community/Llama-3.3-70B-Instruct-4bit" "llama-3.3-70b-4bit"
	;;
qwen4)
	run_mlx_speed "mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit" "qwen3-coder-30b-4bit"
	;;
qwen4-gguf)
	if [[ -z "${GGUF_MODEL_PATH:-}" ]]; then
		echo "ERROR: Set GGUF_MODEL_PATH to your GGUF model file"
		echo "  e.g.: GGUF_MODEL_PATH=~/models/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf $0 qwen4-gguf"
		exit 1
	fi
	run_llama_speed "$GGUF_MODEL_PATH" "qwen3-coder-30b-4bit-gguf"
	;;
qwen5-gguf)
	if [[ -z "${GGUF_MODEL_PATH:-}" ]]; then
		echo "ERROR: Set GGUF_MODEL_PATH to your GGUF model file"
		echo "  e.g.: GGUF_MODEL_PATH=~/models/Qwen3-Coder-30B-A3B-Instruct-Q5_K_M.gguf $0 qwen5-gguf"
		exit 1
	fi
	run_llama_speed "$GGUF_MODEL_PATH" "qwen3-coder-30b-5bit-gguf"
	;;
claude)
	run_claude_speed
	;;
all)
	run_mlx_speed "mlx-community/Qwen3-Coder-30B-A3B-Instruct-8bit" "qwen3-coder-30b-8bit"
	run_mlx_speed "mlx-community/Devstral-Small-2-24B-Instruct-2512-4bit" "devstral-small-2-4bit"
	run_mlx_speed "mlx-community/Llama-3.3-70B-Instruct-4bit" "llama-3.3-70b-4bit"
	run_claude_speed
	;;
*)
	echo "Usage: $0 {qwen8|devstral|llama|qwen4|qwen4-gguf|qwen5-gguf|claude|all}"
	exit 1
	;;
esac

echo "=== Speed benchmarks done! ==="
echo "Results will be included in: uv run python compare_results.py"
