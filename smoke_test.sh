#!/bin/bash
# Sends one image to the running server and prints the answer and timings.
#   ./smoke_test.sh screenshot.png ["question"]
#   ENV_FILE=other.env ./smoke_test.sh screenshot.png    # a second instance
# Needs curl and python3 on the machine running it.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
set -a; . "${ENV_FILE:-./.env}"; set +a

IMG=${1:?usage: ./smoke_test.sh image.png [question]}
Q=${2:-"Describe this image. Transcribe any visible text exactly."}
URL=${VLM_URL:-http://127.0.0.1:${PORT:-8088}}

echo "--- /health"
curl -fsS "$URL/health"; echo
echo "--- /v1/models"
curl -fsS -H "Authorization: Bearer $LLM_API_KEY" "$URL/v1/models" \
  | python3 -c 'import sys,json; print([m["id"] for m in json.load(sys.stdin)["data"]])'

python3 - "$IMG" "$Q" "${ALIAS:-qwen3.6-35b-a3b}" > /tmp/vlm-req.json <<'PY'
import sys, json, base64, mimetypes
path, q, model = sys.argv[1:4]
mime = mimetypes.guess_type(path)[0] or "image/png"
b64 = base64.b64encode(open(path, "rb").read()).decode()
print(json.dumps({
    "model": model,
    "max_tokens": 1024,
    "temperature": 0.2,
    "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
        {"type": "text", "text": q},
    ]}],
}))
PY

echo "--- chat completion ($IMG)"
start=$(date +%s.%N)
curl -fsS -H "Authorization: Bearer $LLM_API_KEY" -H "Content-Type: application/json" \
  --data @/tmp/vlm-req.json "$URL/v1/chat/completions" > /tmp/vlm-resp.json
end=$(date +%s.%N)
python3 - "$start" "$end" <<'PY'
import sys, json
r = json.load(open("/tmp/vlm-resp.json"))
print(r["choices"][0]["message"]["content"])
t = r.get("timings", {})
u = r.get("usage", {})
print("\n--- prompt tokens (incl. image): %s, output tokens: %s" % (u.get("prompt_tokens"), u.get("completion_tokens")))
if t:
    print("prompt+image: %.1f s (%.1f tok/s)   decode: %.1f tok/s" % (
        t.get("prompt_ms", 0) / 1000, t.get("prompt_per_second", 0), t.get("predicted_per_second", 0)))
print("wall clock: %.1f s" % (float(sys.argv[2]) - float(sys.argv[1])))
PY
rm -f /tmp/vlm-req.json /tmp/vlm-resp.json
