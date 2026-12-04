#!/bin/bash
# Downloads Qwen3.6-35B-A3B, its F16 vision projector and its MTP head into
# ./models. wget -c: resume-safe, re-running after a dropped connection
# continues where it stopped.
#   ./fetch-models.sh               # Q8_0 (~37 GB) + projector + MTP head
#   ./fetch-models.sh UD-Q4_K_XL    # ~22 GB, if RAM is tight
# F16 projector, not BF16: Neoverse-N1 has native fp16 (asimdhp) but no bf16.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
mkdir -p models

QUANT=${1:-Q8_0}
HF=https://huggingface.co

fetch() {  # $1 = URL, $2 = local name, $3 = minimum size in MiB
  echo "==> $2"
  wget -c --progress=dot:giga -O "models/$2" "$1"
  local mib=$(( $(stat -c %s "models/$2") / 1048576 ))
  if [ "$mib" -lt "$3" ]; then
    echo "FAIL: models/$2 is only $mib MiB (expected >= $3). Re-run to resume."; exit 1
  fi
  echo "    ok: $mib MiB"
}

case "$QUANT" in
  Q8_0)       MIN=34000 ;;
  UD-Q4_K_XL) MIN=20000 ;;
  *)          MIN=8000  ;;
esac
MODEL_FILE=Qwen3.6-35B-A3B-${QUANT}.gguf
MMPROJ_FILE=mmproj-Qwen3.6-35B-A3B-F16.gguf
MTP_FILE=mtp-Qwen3.6-35B-A3B-Q8_0.gguf
fetch "$HF/unsloth/Qwen3.6-35B-A3B-GGUF/resolve/main/$MODEL_FILE" "$MODEL_FILE" "$MIN"
fetch "$HF/unsloth/Qwen3.6-35B-A3B-GGUF/resolve/main/mmproj-F16.gguf" "$MMPROJ_FILE" 800
fetch "$HF/ggml-org/Qwen3.6-35B-A3B-GGUF/resolve/main/$MTP_FILE" "$MTP_FILE" 1800

echo "==> done"
ls -lh models/
grep -q "^MODEL=/models/$MODEL_FILE" .env 2>/dev/null || cat <<EOT
Set these in .env:
  MODEL=/models/$MODEL_FILE
  MMPROJ=/models/$MMPROJ_FILE
  MTP_DRAFT=/models/$MTP_FILE
EOT
