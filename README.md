# arm-vlm

Self-host a vision language model on **ARM Neoverse-N1 CPUs** (Ampere Altra and similar) with llama.cpp and Docker Compose.

It serves [Qwen3.6-35B-A3B](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF) at Q8_0 with its F16 vision projector, on an OpenAI-compatible API, with 128K tokens of context per request. The LLM runs on the CPU, pinned to one NUMA node, with MTP speculative decoding. The vision encoder can optionally run on a small NVIDIA GPU.

**Read the full write-up:** [Self-hosting a vision model on ARM Neoverse-N1 CPUs with llama.cpp](docs/blog-post.md), also on [somewatson.com](https://somewatson.com). It explains every setting here and has the before/after numbers.

| Same 1280px image, ~400-token answer | First setup | Tuned |
|---|---|---|
| Decode | 9.3 tok/s | 13.3 tok/s |
| New image (prompt + vision) | 20 s | 7.6 s |
| Full answer | 66 s | 37 s |
| Same image again (prompt cache) | 1.1 s | 0.3 s |

Measured on one socket of a 2x80-core Ampere Altra, with an RTX A2000 running only the vision encoder.

## Tested on

| | Dual socket | Single socket |
|---|---|---|
| CPU | 2x 80-core Neoverse-N1 (Ampere Altra) | 1x 64-core Neoverse-N1 @ 2.2 GHz |
| RAM used | node 0 only (~50 GB free needed) | 62 GiB total |
| GPU (encoder only, optional) | RTX A2000, CUDA 13.0.3 | Quadro P4000, CUDA 12.9.1 |
| Env file | `.env.example` | `.env.single-socket.example` |
| Decode | 13.3 tok/s | 10.3–10.6 tok/s |
| New image | 7.6 s | 14.8 s |

llama.cpp v1.1.0, NVIDIA driver 580.x, December 2026. Other N1 machines should work, but these are the only ones I've measured. Treat this repo as "tested on this hardware, on these dates", not as a supported product.

## Host settings

| Setting | Value | How |
|---|---|---|
| `kernel.numa_balancing` | 0 | `echo 'kernel.numa_balancing = 0' \| sudo tee /etc/sysctl.d/99-numa-balancing.conf` |
| Transparent huge pages | `always` | `echo 'w /sys/kernel/mm/transparent_hugepage/enabled - - - - always' \| sudo tee /etc/tmpfiles.d/thp.conf` |
| CPU governor | performance | `sudo cpupower frequency-set -g performance` |
| NUMA layout | know your nodes | `numactl -H` |
| GPU (optional) | driver + container toolkit | `docker run --rm --gpus device=0 nvidia/cuda:13.0.3-base-ubuntu24.04 nvidia-smi -L` |

Apply the first two without a reboot: `sudo sysctl --system && sudo systemd-tmpfiles --create /etc/tmpfiles.d/thp.conf`.

## Layout

    arm-vlm/
    |-- Dockerfile                   # CPU-only build: pinned Ubuntu + llama.cpp v1.1.0, native N1
    |-- Dockerfile.cuda              # same + CUDA, for the vision encoder only
    |-- docker-compose.yml           # one service, one NUMA node, SYS_NICE only
    |-- docker-compose.cuda.yml      # overlay: CUDA image + GPU reservation + MMPROJ_DEVICE=CUDA0
    |-- start.sh                     # builds the llama-server command from .env (mounted ro)
    |-- up.sh                        # drop page cache, then compose up --force-recreate
    |-- fetch-models.sh              # model + F16 projector + MTP head (wget -c, resumable)
    |-- bench.sh                     # llama-bench: one node vs both, thread sweep
    |-- smoke_test.sh                # send one image, print the answer and timings
    |-- .env.example                 # dual socket (every knob lives here)
    |-- .env.single-socket.example   # single socket, lower RAM
    |-- docs/blog-post.md            # the full write-up
    `-- models/                      # GGUFs go here (git-ignored)

## Quickstart

Build on the N1 machine itself: `GGML_NATIVE=ON` compiles for the CPU it's built on, and an image built elsewhere may crash with an illegal instruction.

    cp .env.example .env && chmod 600 .env    # or .env.single-socket.example
    # set LLM_API_KEY (openssl rand -hex 32), VLM_CPUSET to one node's CPUs (numactl -H),
    # and delete the COMPOSE_FILE/CUDA lines if you have no GPU
    chmod +x *.sh
    ./fetch-models.sh                         # ~39 GB
    docker compose build --pull               # CUDA build: 20-30+ min
    ./up.sh
    docker compose logs -f vlm                # wait for "listening on"
    curl -s http://localhost:8088/health      # {"status":"ok"}
    ./smoke_test.sh some-screenshot.png

Use it at `http://<host>:8088/v1`, model `qwen3.6-35b-a3b`, header `Authorization: Bearer $LLM_API_KEY`. Images go in as `image_url` (a data URL or an http URL). The server listens on all interfaces, so keep the API key set and don't expose the port to the internet without something in front of it.

## Why it's set up this way

- **One NUMA node, memory pinned** (compose `cpuset` + `numactl --membind` + `--numa numactl`). On N1, llama.cpp repacks Q8_0 weights into a dotprod layout at load, into a new buffer on one node. `cpuset` alone doesn't control where that buffer lands. Both sockets were 2–4x slower.
- **64 threads on an 80-core node, not fewer.** Decode is flat from 16 to 72 threads, but `--threads` also drives the CPU vision encoder and the MTP draft. At 40 threads the image step doubled and MTP fell to 1.35 tok/s.
- **MTP speculative decoding, 3 drafts.** Batches are much cheaper per token than single-token decode on N1, so verifying 3 drafted tokens at once pays off. 2 and 4 were not faster.
- **`--device none --mmproj-device CUDA0`** when a GPU is set up. Only the vision encoder goes to the GPU. Without `--device none`, llama.cpp puts the CPU weights in CUDA pinned memory, which skips the N1 repack and slows decode.
- **F16 projector, not BF16.** N1 has native fp16 and no bf16.
- **THP `always`.** About 35 GB of experts are read in a scattered pattern, and 2 MB pages cut TLB misses: +7% decode, −14% on the image step.
- **`--ubatch-size 256`.** 274 vs 234 tok/s prompt processing at the default 512.
- **`--image-max-tokens 2048`, no minimum.** A minimum forces small images up to that many tokens. For grounding (boxes, coordinates), add `--image-min-tokens 1024`.
- **No `--cache-reuse`.** llama-server disables it whenever a projector is loaded. Plain prefix caching still works.
- **Thinking off by default.** It costs minutes on CPU. Per request: `"chat_template_kwargs": {"enable_thinking": true}`.
- **`--load-mode mmap+mlock`** where RAM allows, **`mmap`** where it doesn't. The repack makes a second ~35 GB copy while loading, so with mlock the load peaks near 75 GB. On a 62 GiB machine that ended in the OOM killer (exit 137).
- **KV cache at `q8_0`.** About half the size of FP16, effectively lossless.
- **Only `SYS_NICE`** as an extra capability (numactl needs it for `mbind`). No `seccomp=unconfined`, no ptrace.

## Tried and rejected

| Tried | Result |
|---|---|
| Both sockets, interleaved | 4.3 tok/s at 80 threads, 2.2 at 120, against ~10 on one node |
| UD-Q4_K_XL instead of Q8_0 | +12% decode without MTP, lower quality |
| Ampere's llama.cpp 3.4.5 | Illegal instruction on N1 |
| Ampere's llama.cpp 3.4.2 + Q8R16 | +3% decode on Qwen3-VL, older llama.cpp, no Qwen3.6 or MTP |
| Qwen4-35B-A3B on llama.cpp b12977 | Prompt processing ~10x slower on CPU (31 vs 301 tok/s pp512). Worth retrying with newer builds. |

## Day to day

    docker compose ps                         # healthy?
    docker compose logs -f vlm
    docker compose restart vlm                # after editing start.sh only
    docker compose up -d --force-recreate     # after editing .env (restart does NOT re-read it)
    docker compose build && ./up.sh           # after changing LLAMA_CPP_TAG or a Dockerfile

`sed -i 's/^X=.*/X=v/' .env` only changes a line that exists. For a new setting, append it (`echo 'X=v' >> .env`).

Benchmark with the server stopped: `docker compose stop vlm && ./bench.sh && ./up.sh`.

## Troubleshooting

- `FATAL: model missing` → check `MODEL`, `MMPROJ` and `MTP_DRAFT` in `.env` against `./models`.
- `WARN: kernel.numa_balancing=1` → `sudo sysctl kernel.numa_balancing=0`.
- `WARN: numactl --membind refused` → `cap_add: SYS_NICE` is missing from compose.
- `WARN: node N has X GiB free` → free RAM on that node, or use the UD-Q4_K_XL quant. The count leaves out page cache, which `up.sh` drops first.
- Exit code 137 while loading → out of memory. Set `LOAD_MODE=mmap`.
- `WARN: no CUDA device visible` → container toolkit, or `CUDA_DEVICE_ID` in `.env`.
- Decode well below expectations in GPU mode → check `threads=` in the first log line and that `--device none` is in effect. A lost repack shows up as slow decode.
- Container stays "starting" for minutes → normal: 37 GB load plus repack. The healthcheck allows 15 minutes.

## Author

Written by **Some Watson**: [somewatson.com](https://somewatson.com) · [GitHub](https://github.com/somewatson) · [Twitch](https://twitch.tv/somewatson). The full story, including what went wrong along the way, is in the [blog post](https://somewatson.com/blog/post.html?p=2026-12-04/llama-cpp-vision-neoverse-n1).

Debugging, benchmarking plans and first drafts were done with help from Claude, Anthropic's AI assistant. The hardware, the experiments and every benchmark run are mine.

## License

[MIT](LICENSE)
