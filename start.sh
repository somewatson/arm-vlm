#!/bin/bash
# llama-server for Qwen3.6-35B-A3B (vision) on one NUMA node of a Neoverse-N1 box.
# Settings come from .env (compose env_file). Every one has a default here.
set -euo pipefail

MODEL=${MODEL:-/models/Qwen3.6-35B-A3B-Q8_0.gguf}
MMPROJ=${MMPROJ:-/models/mmproj-Qwen3.6-35B-A3B-F16.gguf}
ALIAS=${ALIAS:-qwen3.6-35b-a3b}
PORT=${PORT:-8088}
NUMA_NODE=${NUMA_NODE:-0}
THREADS=${THREADS:-64}
THREADS_BATCH=${THREADS_BATCH:-64}
CTX_SIZE=${CTX_SIZE:-262144}
PARALLEL=${PARALLEL:-2}
IMAGE_MAX_TOKENS=${IMAGE_MAX_TOKENS:-2048}
REASONING=${REASONING:-off}
LOG_VERBOSITY=${LOG_VERBOSITY:-3}
MTP_DRAFT=${MTP_DRAFT:-}          # optional MTP sidecar GGUF, see .env
MTP_N_MAX=${MTP_N_MAX:-3}
# Optional --lazy-mode for models with very large lookup tensors that llama.cpp
# can read from the mmapped file on demand. Empty = flag not passed.
LAZY_MODE=${LAZY_MODE:-}
# mmap+mlock pins the whole model file (no page-fault jitter). On N1 the repack
# makes a second copy of the weights while loading, so with mlock the load peaks
# near 2x the model size. Machines with less RAM than that: LOAD_MODE=mmap.
LOAD_MODE=${LOAD_MODE:-mmap+mlock}
KV_TYPE=${KV_TYPE:-q8_0}         # f16 if a llama.cpp build rejects q8_0 KV for this model
# RAM the weights really occupy, for the free-memory check. Empty = the file size.
MODEL_RESIDENT_GIB=${MODEL_RESIDENT_GIB:-}
UBATCH=${UBATCH:-256}
MMPROJ_DEVICE=${MMPROJ_DEVICE:-}   # e.g. CUDA0 (set by docker-compose.cuda.yml)

# ── Preflight ──────────────────────────────────────────────────────────────
[ -f "$MODEL" ]  || { echo "FATAL: model missing: $MODEL";  exit 1; }
[ -f "$MMPROJ" ] || { echo "FATAL: mmproj missing: $MMPROJ"; exit 1; }
: "${LLM_API_KEY:?set LLM_API_KEY in .env}"

echo "cpus visible=$(nproc) numa nodes=$(cat /sys/devices/system/node/possible)"
b=$(cat /proc/sys/kernel/numa_balancing 2>/dev/null || echo "?")
[ "$b" = "0" ] || echo "WARN: kernel.numa_balancing=$b (on the host: sudo sysctl kernel.numa_balancing=0)"

model_gib=${MODEL_RESIDENT_GIB:-$(( $(stat -c %s "$MODEL") / 1073741824 ))}

if [ "$NUMA_NODE" = "all" ]; then
  # Both sockets: interleave pages so neither node's memory is the hot spot.
  echo "NUMA: both nodes, memory interleaved, threads=$THREADS/$THREADS_BATCH"
  PIN=(numactl --interleave=all)
  NUMA_FLAG=(--numa distribute)
else
  node_cpus=$(cat "/sys/devices/system/node/node${NUMA_NODE}/cpulist")
  allowed=$(grep Cpus_allowed_list /proc/self/status | awk '{print $2}')
  echo "NUMA: node $NUMA_NODE (cpus $node_cpus), container cpuset $allowed, threads=$THREADS/$THREADS_BATCH"
  free_kb=$(numactl -H | awk -v n="$NUMA_NODE" '$1=="node" && $2==n && $3=="free:" {print $4*1024}')
  [ -n "$free_kb" ] && [ $(( free_kb / 1048576 )) -lt $(( model_gib + 8 )) ] && \
    echo "WARN: node $NUMA_NODE has $(( free_kb / 1048576 )) GiB free, model needs ~$(( model_gib + 8 )) GiB with KV/images"
  if numactl --cpunodebind="$NUMA_NODE" --membind="$NUMA_NODE" true 2>/dev/null; then
    PIN=(numactl --cpunodebind="$NUMA_NODE" --membind="$NUMA_NODE")
    NUMA_FLAG=(--numa numactl)
  else
    echo "WARN: numactl --membind refused (missing cap_add: SYS_NICE?). Running unpinned."
    PIN=()
    NUMA_FLAG=()
  fi
fi

# Optional: speculative decoding with the model's multi-token-prediction head.
SPEC=()
if [ -n "$MTP_DRAFT" ]; then
  if [ -f "$MTP_DRAFT" ]; then
    echo "MTP: speculative decoding with $MTP_DRAFT, up to $MTP_N_MAX draft tokens"
    SPEC=(--spec-type draft-mtp --model-draft "$MTP_DRAFT" --spec-draft-n-max "$MTP_N_MAX")
  else
    echo "WARN: MTP_DRAFT=$MTP_DRAFT not found, running without speculative decoding"
  fi
fi

# Optional: vision encoder on a GPU, LLM on CPU.
# --device none keeps every LLM layer, the KV cache and the MTP head off the GPU,
# and also keeps the weights out of CUDA pinned memory, which would otherwise
# block the N1 repack (llama-model.cpp make_cpu_buft_list).
DEV=()
if [ -n "$MMPROJ_DEVICE" ]; then
  echo "GPU: vision encoder on $MMPROJ_DEVICE, LLM on CPU"
  llama-server --list-devices 2>&1 | grep -iE 'cuda|available' || echo "WARN: no CUDA device visible"
  DEV=(--device none --spec-draft-device none --mmproj-device "$MMPROJ_DEVICE")
fi

LAZY=()
[ -n "$LAZY_MODE" ] && LAZY=(--lazy-mode "$LAZY_MODE")

# No page-cache warm-up: on N1 llama.cpp repacks almost every weight
# (Q8_0/Q4_K/Q6_K -> dotprod layout) into its own buffer while loading, so it
# reads the file once anyway and a dd pass only doubles the disk read.

exec "${PIN[@]}" llama-server \
  -m "$MODEL" \
  --mmproj "$MMPROJ" \
  --alias "$ALIAS" \
  "${NUMA_FLAG[@]}" \
  "${SPEC[@]}" \
  "${DEV[@]}" \
  --threads "$THREADS" --threads-batch "$THREADS_BATCH" \
  --threads-http 8 \
  --ctx-size "$CTX_SIZE" \
  --parallel "$PARALLEL" \
  --cache-type-k "$KV_TYPE" --cache-type-v "$KV_TYPE" \
  --batch-size 4096 --ubatch-size "$UBATCH" \
  --image-max-tokens "$IMAGE_MAX_TOKENS" \
  --jinja \
  --reasoning "$REASONING" \
  --temp 0.7 --top-p 0.8 --top-k 20 --min-p 0 --presence-penalty 1.5 \
  --load-mode "$LOAD_MODE" "${LAZY[@]}" \
  --metrics \
  -lv "$LOG_VERBOSITY" \
  --api-key "$LLM_API_KEY" \
  --host 0.0.0.0 --port "$PORT"
