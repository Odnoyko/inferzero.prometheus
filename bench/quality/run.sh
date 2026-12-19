#!/usr/bin/env bash
# One run of the 80-task benchmark on Qwen4 35B-A3B (IQ2_XXS) in the engine mode given: normal | flash
#   MODEL=/path/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf [MMPROJ=/path/mmproj-F16.gguf] bench/quality/run.sh flash
# Starts bin/serverz in that mode on PORT (8101) behind bench/gpu_guard.sh (a watchdog: a hung GPU job is killed and the
# machine is left alone), waits for it, runs the 80 tasks, stops the server. Source your Intel runtime environment first
# (Level Zero: LD_LIBRARY_PATH, ZE_ENABLE_ALT_DRIVERS ...). Result: bench/quality/results/results-<mode>.json
# normal = the exact kernels; flash = the faster kernels (ARC_FN_PRECISE=0 ARC_H8=1 ARC_HC_Q4_UP=1), see docs/flash-mode.md
set -eu
MODE=${1:?normal or flash}; PORT=${PORT:-8101}; HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/../.." && pwd)
: "${MODEL:?set MODEL to the first .gguf shard of Qwen4-35B-A3B-UD-IQ2_XXS}"
[ -e "${ARC_DATA_DIR:-$HOME/.prometheus}/gpu_hang.txt" ] && { echo "GPU hang marker present, not starting (docs/gpu-failsafe.md)"; exit 1; }
case "$MODE" in
  normal) ENVV="ARC_HC_Q4_UP=0 ARC_HC_EXACT4=1 ARC_PRECISE_MT=1 ARC_IQ_DOWN=1 ARC_FULL_POOL=1 ARC_ATTN_PLAN=vb=1 ARC_HC_SG=1 ARC_PROMPT_LAYERS=1";;
  flash)  ENVV="ARC_FN_PRECISE=0 ARC_H8=1 ARC_HC_Q4_UP=1 ARC_IQ_DOWN=1 ARC_FULL_POOL=1 ARC_HC_SG=1 ARC_PROMPT_LAYERS=1";;
  *) echo "mode: normal or flash"; exit 1;;
esac
ARGS=(--model "$MODEL" --alias qwen4-iq2-inferzero --ctx 122880 --host 127.0.0.1 --port "$PORT" --mtp --draft mtp --mtp-drafts 4 --expert-cache-gb 6 --think-budget 4000)
[ -n "${MMPROJ:-}" ] && ARGS+=(--mmproj "$MMPROJ")
mkdir -p "$HERE/results"
(cd "$ROOT" && env $ENVV bench/gpu_guard.sh --timeout "${TIMEOUT:-3000}" --log "$HERE/results/guard-$MODE.log" -- ./bin/serverz "${ARGS[@]}" > "$HERE/results/server-$MODE.log" 2>&1 &)
for i in $(seq 1 120); do curl -s -m 2 -o /dev/null -w "%{http_code}" "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q 200 && break; sleep 2; done
curl -s -m 2 "http://127.0.0.1:$PORT/health" > /dev/null || { echo "the server did not start, see results/server-$MODE.log"; exit 1; }
PORT=$PORT node "$HERE/bench.mjs" "$MODE" | tail -3
pkill -f "bin/serverz --model $MODEL" || true
