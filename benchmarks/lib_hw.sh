#!/bin/bash
# Shared hardware detection for benchmark scripts.

detect_hw_tag() {
	if [[ -n "${HW_TAG:-}" ]]; then
		echo "$HW_TAG"
		return
	fi
	if [[ "$(uname)" == "Darwin" ]]; then
		local chip
		chip=$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo "unknown")
		chip=$(echo "$chip" | tr '[:upper:]' '[:lower:]' | sed 's/apple //;s/ /-/g;s/[^a-z0-9-]//g')
		echo "mac-${chip}"
	elif command -v nvidia-smi &>/dev/null; then
		local gpu
		gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader,nounits 2>/dev/null | head -1 || echo "unknown")
		gpu=$(echo "$gpu" | tr '[:upper:]' '[:lower:]' | sed 's/nvidia //;s/geforce //;s/ /-/g;s/[^a-z0-9-]//g')
		echo "linux-${gpu}"
	else
		echo "linux-unknown"
	fi
}
