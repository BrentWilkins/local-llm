#!/bin/bash
set -euo pipefail

export HF_HUB_ENABLE_HF_TRANSFER=1

# Start multiple mlx-lm servers on different ports
# Usage: ./serve.sh start|stop|status

# Default MOA ensemble — three diverse model families for maximum debate quality
# Qwen3-Coder 30B 8-bit  (~32 GB) — coding specialist, high quality, aggregator
# Devstral-Small-2 4-bit  (~14 GB) — Mistral's coding agent model
# Llama 3.3 70B 4-bit     (~40 GB) — Meta's best open model, different training/arch
# Total: ~86 GB — fits in 128 GB
MODELS=(
	"mlx-community/Qwen3-Coder-30B-A3B-Instruct-8bit:8001"
	"mlx-community/Devstral-Small-2-24B-Instruct-2512-4bit:8002"
	"mlx-community/Llama-3.3-70B-Instruct-4bit:8003"
)

# Optional: swap Llama for Qwen3-Coder 4-bit (~19 GB) for faster inference
# "mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit:8003"

PIDDIR="/tmp/moa-pids"
mkdir -p "$PIDDIR"

start_servers() {
	for entry in "${MODELS[@]}"; do
		model="${entry%:*}"
		port="${entry##*:}"
		label="${model##*/}"

		if [[ -f "$PIDDIR/$label.pid" ]] && kill -0 "$(cat "$PIDDIR/$label.pid")" 2>/dev/null; then
			echo "[$label] Already running on port $port (PID $(cat "$PIDDIR/$label.pid"))"
			continue
		fi

		echo "[$label] Starting on port $port..."
		uv run mlx_lm.server --model "$model" --port "$port" >"/tmp/moa-$label.log" 2>&1 &
		echo $! >"$PIDDIR/$label.pid"
		echo "[$label] Started (PID $!)"
	done
	echo ""
	echo "Servers starting up. Models will load on first request."
	echo "API endpoints:"
	for entry in "${MODELS[@]}"; do
		model="${entry%:*}"
		port="${entry##*:}"
		label="${model##*/}"
		echo "  $label -> http://localhost:$port/v1"
	done
}

stop_servers() {
	for entry in "${MODELS[@]}"; do
		model="${entry%:*}"
		label="${model##*/}"
		if [[ -f "$PIDDIR/$label.pid" ]]; then
			pid=$(cat "$PIDDIR/$label.pid")
			if kill -0 "$pid" 2>/dev/null; then
				kill "$pid"
				echo "[$label] Stopped (PID $pid)"
			else
				echo "[$label] Was not running"
			fi
			rm "$PIDDIR/$label.pid"
		else
			echo "[$label] No PID file"
		fi
	done
}

status_servers() {
	for entry in "${MODELS[@]}"; do
		model="${entry%:*}"
		port="${entry##*:}"
		label="${model##*/}"
		if [[ -f "$PIDDIR/$label.pid" ]] && kill -0 "$(cat "$PIDDIR/$label.pid")" 2>/dev/null; then
			echo "[$label] Running on port $port (PID $(cat "$PIDDIR/$label.pid"))"
		else
			echo "[$label] Not running"
		fi
	done
}

case "${1:-start}" in
start) start_servers ;;
stop) stop_servers ;;
status) status_servers ;;
*) echo "Usage: $0 {start|stop|status}" ;;
esac
