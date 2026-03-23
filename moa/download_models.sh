#!/bin/bash
set -euo pipefail

# Download MLX models via curl (much faster than huggingface_hub on this system)

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
TOKEN=$(cd "$SCRIPT_DIR" && uv run python -c "from huggingface_hub import get_token; print(get_token())" 2>/dev/null | tail -1)
CACHE_DIR="$HOME/.cache/huggingface/hub"

download_model() {
	local repo="$1"
	local repo_dir
	repo_dir="$CACHE_DIR/models--${repo//\//-\-}"
	local snapshot_dir

	echo "=== Downloading $repo ==="

	# Get file list from the API
	local files
	files=$(curl -sL -H "Authorization: Bearer $TOKEN" \
		"https://huggingface.co/api/models/$repo/tree/main" |
		uv run python -c "
import json, sys
for f in json.load(sys.stdin):
    if f['type'] == 'file':
        print(f['path'])
")

	# Get the commit hash for snapshot dir
	local revision
	revision=$(curl -sL -H "Authorization: Bearer $TOKEN" \
		"https://huggingface.co/api/models/$repo" |
		uv run python -c "import json,sys; print(json.load(sys.stdin)['sha'])")

	snapshot_dir="$repo_dir/snapshots/$revision"
	mkdir -p "$snapshot_dir" "$repo_dir/blobs" "$repo_dir/refs"
	echo "$revision" >"$repo_dir/refs/main"

	for file in $files; do
		local target="$snapshot_dir/$file"
		if [[ -f "$target" ]]; then
			echo "  [skip] $file (exists)"
			continue
		fi
		mkdir -p "$(dirname "$target")"
		echo "  [download] $file"
		curl -L -H "Authorization: Bearer $TOKEN" \
			"https://huggingface.co/${repo// /%20}/resolve/main/$file" \
			-o "$target" --progress-bar
		echo ""
	done
	echo "=== Done: $repo ==="
	echo ""
}

# Download all three models
download_model "mlx-community/Qwen3-Coder-30B-A3B-Instruct-8bit"
download_model "mlx-community/Devstral-Small-2-24B-Instruct-2512-4bit"
download_model "mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit"
