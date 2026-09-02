#!/bin/bash
set -euo pipefail

# Benchmark suite for comparing local LLM models vs Claude
# Uses lm-evaluation-harness with OpenAI-compatible API
# Supports MLX (macOS) and llama-server (Linux/CUDA)

# Only generate_until tasks work with chat completions APIs (no loglikelihood support)
TASKS="gsm8k,humaneval_instruct,ifeval,drop,minerva_math500"
LIMIT=100 # samples per task — set to null for full run
OUTPUT_DIR="./results"

export HF_ALLOW_CODE_EVAL=1

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/lib_hw.sh"

HW_TAG=$(detect_hw_tag)
echo "Hardware tag: $HW_TAG"

mkdir -p "$OUTPUT_DIR"

SYSTEM_INSTRUCTION="You are a helpful assistant. Answer questions concisely and directly. For math problems, put your final answer in \\boxed{}. For coding problems, respond with only the code inside a single code block — no explanations. For factual questions, answer with just the answer, no full sentences."

run_model() {
	local model="$1"
	local port="$2"
	local label="$3"
	local backend="${4:-local}"
	local -a extra_args=()
	if [ -n "${5:-}" ]; then
		extra_args=(--gen_kwargs "$5")
	fi
	local outdir="${HW_TAG}--${label}"
	echo "=== Running benchmarks for $label ($backend on port $port) ==="
	uv run lm_eval run \
		--model local-chat-completions \
		--model_args "model=$model,base_url=http://localhost:$port/v1/chat/completions,tokenized_requests=False" \
		--tasks "$TASKS" \
		--limit "$LIMIT" \
		--batch_size 1 \
		--output_path "$OUTPUT_DIR/$outdir" \
		--log_samples \
		--apply_chat_template \
		--confirm_run_unsafe_code \
		--system_instruction "$SYSTEM_INSTRUCTION" \
		--include_path ./tasks \
		"${extra_args[@]}"
}

case "${1:-all}" in
qwen8)
	run_model "mlx-community/Qwen3-Coder-30B-A3B-Instruct-8bit" 8001 "qwen3-coder-30b-8bit" "mlx-lm"
	;;
devstral)
	run_model "mlx-community/Devstral-Small-2-24B-Instruct-2512-4bit" 8002 "devstral-small-2-4bit" "mlx-lm"
	;;
llama)
	run_model "mlx-community/Llama-3.3-70B-Instruct-4bit" 8003 "llama-3.3-70b-4bit" "mlx-lm"
	;;
qwen4)
	run_model "mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit" 8003 "qwen3-coder-30b-4bit" "mlx-lm"
	;;
qwen4-gguf)
	run_model "qwen3-coder-30b-a3b-instruct-q4_k_m" 8090 "qwen3-coder-30b-4bit-gguf" "llama-server" "temperature=0"
	;;
qwen5-gguf)
	run_model "qwen3-coder-30b-a3b-instruct-q5_k_m" 8090 "qwen3-coder-30b-5bit-gguf" "llama-server" "temperature=0"
	;;
devstral-24b-gguf)
	run_model "devstral-24b" 8090 "devstral-24b-gguf" "llama-server" "temperature=0"
	;;
r1-distill-8k-gguf)
	run_model "r1-distill-8k" 8090 "r1-distill-8k-gguf" "llama-server" "temperature=0"
	;;
claude)
	run_model "bedrock/us.anthropic.claude-opus-4-6-v1" 4000 "claude-opus-4-6" "litellm"
	;;
all)
	run_model "mlx-community/Qwen3-Coder-30B-A3B-Instruct-8bit" 8001 "qwen3-coder-30b-8bit" "mlx-lm"
	run_model "mlx-community/Devstral-Small-2-24B-Instruct-2512-4bit" 8002 "devstral-small-2-4bit" "mlx-lm"
	run_model "mlx-community/Llama-3.3-70B-Instruct-4bit" 8003 "llama-3.3-70b-4bit" "mlx-lm"
	run_model "bedrock/us.anthropic.claude-opus-4-6-v1" 4000 "claude-opus-4-6" "litellm"
	;;
*)
	echo "Usage: $0 {qwen8|devstral|llama|qwen4|qwen4-gguf|qwen5-gguf|devstral-24b-gguf|r1-distill-8k-gguf|claude|all}"
	exit 1
	;;
esac

echo ""
echo "=== Done! Results saved to $OUTPUT_DIR ==="
echo "To compare results, run: uv run python compare_results.py"
