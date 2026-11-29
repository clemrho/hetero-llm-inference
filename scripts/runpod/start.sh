#!/usr/bin/env bash
# Run ON the RunPod pod: install once, then start vLLM in tmux and check it.
# Reuses scripts/ec2/{setup,serve}.sh; everything lives on the /workspace volume
# so a pod restart keeps the venv and model weights.
#   bash scripts/runpod/start.sh                  # Qwen3-4B, MAX_LEN=16384
#   MAX_LEN=32768 bash scripts/runpod/start.sh    # long-context runs
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
export HAR_ROOT="${HAR_ROOT:-/workspace/har}"
export VENV="${VENV:-$HAR_ROOT/venv}"
export PORT="${PORT:-8000}"
mkdir -p "$HAR_ROOT" "$REPO/logs"

if ! command -v tmux >/dev/null; then
  apt-get update -qq && apt-get install -y -qq tmux >/dev/null
fi
if ! command -v uv >/dev/null; then
  python3 -m pip install -q uv || python3 -m pip install -q --break-system-packages uv
fi
[[ -x "$VENV/bin/vllm" ]] || bash "$REPO/scripts/ec2/setup.sh"

LOG="$REPO/logs/gpu_serve_${MAX_LEN:-16384}.log"
tmux kill-session -t vllm 2>/dev/null || true
tmux new-session -d -s vllm "$(printf '%q ' env HAR_ROOT="$HAR_ROOT" VENV="$VENV" PORT="$PORT" \
  MODEL="${MODEL:-Qwen/Qwen3-4B}" MAX_LEN="${MAX_LEN:-16384}" MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}" \
  bash "$REPO/scripts/ec2/serve.sh" "$@") 2>&1 | tee $(printf '%q' "$LOG")"

echo "vLLM starting in tmux session 'vllm' (attach: tmux attach -t vllm), log: $LOG"
for i in $(seq 1 180); do
  curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null && break
  if ! tmux has-session -t vllm 2>/dev/null; then tail -50 "$LOG"; exit 1; fi
  sleep 5
done
curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null || { tail -50 "$LOG"; echo 'vLLM did not start' >&2; exit 1; }
source "$REPO/scripts/ec2/env.sh"
"$VENV/bin/python" "$REPO/scripts/check_backend.py" --url "http://127.0.0.1:$PORT" --model "$MODEL"
KV=$(grep -oE 'KV cache size: [0-9,]+ tokens' "$LOG" | tail -1 | grep -oE '[0-9,]+' | tr -d , || true)
echo "READY port=$PORT gpu_kv_cache_tokens=${KV:-unknown}   (put this into GPU_CACHE_TOKENS in the notebook)"
