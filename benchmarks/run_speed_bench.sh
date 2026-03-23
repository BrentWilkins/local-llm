#!/bin/bash
set -euo pipefail

# Speed benchmark for local MLX models and Claude via Bedrock.
# Runs mlx_lm.benchmark for local models, client-side timing for Claude.
# Results saved to results/<label>/speed.json

OUTPUT_DIR="./results"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
MOA_DIR="$(cd "$SCRIPT_DIR/../moa" && pwd)"

# MLX benchmark settings
PROMPT_TOKENS=512
GEN_TOKENS=256
NUM_TRIALS=5

run_mlx_speed() {
	local model="$1"
	local label="$2"
	local outdir="$OUTPUT_DIR/$label"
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

run_claude_speed() {
	local outdir="$OUTPUT_DIR/claude-opus-4-6"
	mkdir -p "$outdir"

	echo "=== Speed benchmark: Claude Opus 4.6 (via Bedrock) ==="
	echo "  Sending $NUM_TRIALS requests with ~$GEN_TOKENS token responses..."

	# Use python to time requests to the litellm proxy
	uv run python -c "
import json, time, urllib.request

url = 'http://localhost:4000/v1/chat/completions'
payload = {
    'model': 'bedrock/us.anthropic.claude-opus-4-6-v1',
    'messages': [{'role': 'user', 'content': 'Write a detailed essay about the history of computing, from Charles Babbage to modern AI. Include specific dates, names, and technical details. Make it approximately 500 words.'}],
    'max_tokens': $GEN_TOKENS,
}

gen_tps_list = []
for i in range($NUM_TRIALS):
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
    'generation_tokens': $GEN_TOKENS,
    'num_trials': $NUM_TRIALS,
    'prompt_tps': None,
    'generation_tps': round(avg_tps, 3),
    'peak_memory_gb': None,
}
with open('$outdir/speed.json', 'w') as f:
    json.dump(result, f, indent=4)
print(f'  -> Saved to $outdir/speed.json')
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
	echo "Usage: $0 {qwen8|devstral|llama|qwen4|claude|all}"
	exit 1
	;;
esac

echo "=== Speed benchmarks done! ==="
echo "Results will be included in: uv run python compare_results.py"
