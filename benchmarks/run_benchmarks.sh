#!/bin/bash
set -euo pipefail

# Benchmark suite for comparing local Ollama models vs Claude
# Uses lm-evaluation-harness with OpenAI-compatible API

# Only generate_until tasks work with chat completions APIs (no loglikelihood support)
TASKS="gsm8k,humaneval_instruct,ifeval,drop,minerva_math500"
LIMIT=100 # samples per task — set to null for full run
OUTPUT_DIR="./results"

export HF_ALLOW_CODE_EVAL=1

mkdir -p "$OUTPUT_DIR"

SYSTEM_INSTRUCTION="You are a helpful assistant. Answer questions concisely and directly. For math problems, put your final answer in \\boxed{}. For coding problems, respond with only the code inside a single code block — no explanations. For factual questions, answer with just the answer, no full sentences."

run_mlx_model() {
	local model="$1"
	local port="$2"
	local label="$3"
	echo "=== Running benchmarks for $label (via mlx-lm on port $port) ==="
	uv run lm_eval run \
		--model local-chat-completions \
		--model_args "model=$model,base_url=http://localhost:$port/v1/chat/completions,tokenized_requests=False" \
		--tasks "$TASKS" \
		--limit "$LIMIT" \
		--batch_size 1 \
		--output_path "$OUTPUT_DIR/$label" \
		--log_samples \
		--apply_chat_template \
		--confirm_run_unsafe_code \
		--system_instruction "$SYSTEM_INSTRUCTION" \
		--include_path ./tasks
}

run_claude() {
	echo "=== Running benchmarks for Claude Opus 4.6 (via Bedrock) ==="
	# lm-evaluation-harness doesn't have native Bedrock support,
	# so we use litellm as a proxy (OpenAI-compatible wrapper for Bedrock)
	# Start litellm proxy first: litellm --model bedrock/us.anthropic.claude-opus-4-6-v1
	uv run lm_eval run \
		--model local-chat-completions \
		--model_args "model=bedrock/us.anthropic.claude-opus-4-6-v1,base_url=http://localhost:4000/v1/chat/completions,tokenized_requests=False" \
		--tasks "$TASKS" \
		--limit "$LIMIT" \
		--batch_size 1 \
		--output_path "$OUTPUT_DIR/claude-opus-4-6" \
		--log_samples \
		--apply_chat_template \
		--confirm_run_unsafe_code \
		--system_instruction "$SYSTEM_INSTRUCTION" \
		--include_path ./tasks
}

case "${1:-all}" in
qwen8)
	run_mlx_model "mlx-community/Qwen3-Coder-30B-A3B-Instruct-8bit" 8001 "qwen3-coder-30b-8bit"
	;;
devstral)
	run_mlx_model "mlx-community/Devstral-Small-2-24B-Instruct-2512-4bit" 8002 "devstral-small-2-4bit"
	;;
llama)
	run_mlx_model "mlx-community/Llama-3.3-70B-Instruct-4bit" 8003 "llama-3.3-70b-4bit"
	;;
qwen4)
	run_mlx_model "mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit" 8003 "qwen3-coder-30b-4bit"
	;;
claude)
	run_claude
	;;
all)
	run_mlx_model "mlx-community/Qwen3-Coder-30B-A3B-Instruct-8bit" 8001 "qwen3-coder-30b-8bit"
	run_mlx_model "mlx-community/Devstral-Small-2-24B-Instruct-2512-4bit" 8002 "devstral-small-2-4bit"
	run_mlx_model "mlx-community/Llama-3.3-70B-Instruct-4bit" 8003 "llama-3.3-70b-4bit"
	run_claude
	;;
*)
	echo "Usage: $0 {qwen8|devstral|llama|qwen4|claude|all}"
	exit 1
	;;
esac

echo ""
echo "=== Done! Results saved to $OUTPUT_DIR ==="
echo "To compare results, run: uv run python compare_results.py"
