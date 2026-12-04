#!/bin/bash
# Measures decode (tg) and prompt (pp) speed for one NUMA node vs both nodes,
# at several thread counts, with the same image the server runs.
# Stop the server first so it doesn't fight for RAM and cores:
#   docker compose stop vlm && ./bench.sh && docker compose start vlm
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
set -a; . ./.env; set +a

IMAGE=arm-vlm/llama-server:v1.1.0
MODEL=${MODEL:-/models/Qwen3.6-35B-A3B-Q8_0.gguf}
OUT=bench-$(date +%Y%m%d-%H%M).md

if docker compose ps --status running -q vlm | grep -q .; then
  echo "The vlm service is running. Stop it first: docker compose stop vlm"; exit 1
fi

run() {  # $1 = label, $2 = cpuset, rest = command inside the container
  local label=$1 cpus=$2; shift 2
  echo "### $label" | tee -a "$OUT"
  docker run --rm --cap-add SYS_NICE --ulimit memlock=-1 --cpuset-cpus "$cpus" \
    -v "$PWD/models:/models:ro" --entrypoint bash "$IMAGE" -c "$*" | tee -a "$OUT"
  echo | tee -a "$OUT"
}

# Page cache from earlier runs may sit on the wrong node. Dropping it needs root on the host.
echo "Tip: for a clean comparison run 'sync; echo 3 | sudo tee /proc/sys/vm/drop_caches' before this script."

# Node and cpuset come from .env, so the same script runs on a 2-socket box
# (e.g. node 0 = 0-79) and a 1-socket box (e.g. node 0 = 0-63).
# BENCH_THREADS overrides the sweep (e.g. 32,48,56,60,64 on 64 cores).
NODE=${NUMA_NODE:-0}; [ "$NODE" = all ] && NODE=0
CPUS=${VLM_CPUSET:-0-79}
run "Node $NODE only (cpus $CPUS, memory on node $NODE)" "$CPUS" \
  "numactl --cpunodebind=$NODE --membind=$NODE llama-bench -m $MODEL --numa numactl -t ${BENCH_THREADS:-40,56,64,72,80} -p 512 -n 128 -r 3 -o md"

# Both-sockets comparison only where there is a second socket.
if [ -d /sys/devices/system/node/node1 ]; then
  run "Both nodes (cpus 0-159, memory interleaved)" 0-159 \
    "numactl --interleave=all llama-bench -m $MODEL --numa distribute -t 80,120,160 -p 512 -n 128 -r 3 -o md"
fi

echo "Saved $OUT. tg128 = decode tok/s per request, pp512 = prompt tok/s."
echo "Put the best single-node tg128 thread count in THREADS in .env."
echo "Only switch to NUMA_NODE=all if its best tg128 clearly beats node 0."
