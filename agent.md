# doit operator guide

This guide covers Windows PowerShell and Ubuntu Bash. Run commands from the repository root. The website and local API share the same selected model. Its HIP state belongs to an isolated GPU worker. Model preparation works with the Python standard library. Inference additionally requires PyTorch for ROCm, HIP RTC and the packages in `requirements.txt`.

## 1. Check the host

- Target the [Mistral Nano preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) at revision `001e8a39c5a0559a4da5683056bcc5547f0a2a18`. Confirm the [model terms](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md) apply to your use.
- Use a 64-bit operating system, Python 3.12, and a compatible AMD RDNA 3/4 GPU. The tested Windows setup uses Radeon 8060S, gfx1151, 64 GiB unified memory and PyTorch 2.13.0+rocm10.0.0. The engine uses PyTorch's `torch.cuda` interface to HIP.
- Install the driver, ROCm-enabled PyTorch and matching HIP RTC following [AMD's PyTorch instructions](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html). Check the [Windows compatibility table](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityryz/windows/windows_compatibility.html) or [Linux table](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityryz/native_linux/native_linux_compatibility.html).
- Keep 130 GB available for the source and converted set together. For a separate restore, add another 64 GB. Use an SSD. Prefer a fast internal NVMe for the expert file when available.
- Avoid counting shared GPU memory twice. The runtime probes GPU and host availability, then populates a GPU cache and a separate RAM cache. Setting `--slots` to a positive number overrides automatic residency and disables the extra host preload. Use `--slots 0` for automatic allocation.

## 2. Create the environment

Run the setup under a Python interpreter where AMD PyTorch already works. Using `--system-site-packages` makes that installation available in the local environment.

### Windows

```powershell
python -m venv --system-site-packages .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import torch; print(torch.version.hip, torch.cuda.get_device_properties(0))"
.\.venv\Scripts\python.exe -c "from doit_runtime.kernels import Wave32; Wave32(); print('HIP RTC ready')"
```

The Windows loader searches the ROCm SDK package and PyTorch library directories for the HIP runtime and RTC DLLs. No external GPU polling command is needed.

### Ubuntu

```bash
python3.12 -m venv --system-site-packages .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -c "import torch; print(torch.version.hip, torch.cuda.get_device_properties(0))"
.venv/bin/python -c "from doit_runtime.kernels import Wave32; Wave32(); print('HIP RTC ready')"
```

Check that the current account can use the ROCm device. Linux library resolution checks Python package paths, the PyTorch library directory, `ROCM_PATH` or `/opt/rocm`, and the system loader. If ROCm is installed elsewhere, set `ROCM_PATH` to the matching SDK root. Linux GPU activity comes from readable DRM `gpu_busy_percent` counters. A missing counter is shown as unavailable. Ubuntu GPU execution is pending hardware validation.

## 3. Download and convert

Use [the download page](docs/download.md) for the exact URLs, expected sizes and directory names. The commands below use `python` as shorthand for your selected interpreter. The model tools only use Python's standard library.

```bash
python -m doit_dt prepare
```

1. With an existing DT destination, `prepare` verifies that set and leaves it in place.
2. Otherwise it finds the ten original files beside the repository. Existing files are checked against the pinned manifest. Downloads are public and do not require a stored API token.
3. The downloader uses up to four connections, verifies lengths and hashes, and resumes its own `.part` files using HTTP byte ranges. A partial file is renamed only after validation. On a failed hash, inspect the named file. Preserve or quarantine it outside the destination before retrying.
4. Conversion writes to a sibling directory ending in `.partial`. It checks tensor shapes, offsets, model ID, layout, completeness and scale packing.
5. Verification reads all three containers, validates the directory and payload hashes, then reconstructs the original four file streams in memory a block at a time. Their SHA-256 hashes must match the source revision. The final directory is published only after verification.

For a custom parent or a pre-downloaded source, specify explicit paths. Use `pack` to skip network access.

```powershell
python -m doit_dt pack --source 'D:\models\NemoChonk-Nano-95B-A7B-Preview' --model-dir 'D:\models\NemoChonk-Nano-95B-A7B-Preview-DT-Native'
```

```bash
python -m doit_dt prepare --source /models/nano-original --model-dir /models/nano-dt
python -m doit_dt inspect --model-dir /models/nano-dt
python -m doit_dt verify --model-dir /models/nano-dt --report /models/nano-verified.json
```

To restore all ten original files, point `--output` at a **new** directory. The four binary files are streamed from DT data. The original tokenizer, license, card, index and configuration are restored from the embedded resources.

```bash
python -m doit_dt restore --model-dir /models/nano-dt --output /models/nano-restored
```

Do not publish an incomplete directory. If a conversion was interrupted, inspect the stage. A fully written stage can be checked with `verify --model-dir <stage>`. Preserve an incomplete stage under a different name before retrying. Raw downloads resume by byte range. The DT writer starts a new conversion.

## 4. Start the engine

Double-click `doit.cmd` on Windows or run `bash run.sh` on Ubuntu after setting up the environment. The launcher opens the local UI in the default browser. Launching again connects to an existing doit instance on that port and preserves its session. To run without opening a browser, use `.\run.ps1 -NoBrowser`, `bash run.sh --no-browser` or `python server.py`.

| Task | PowerShell | Ubuntu |
| --- | --- | --- |
| Prepare and start using defaults | `.\run.ps1 -Prepare` | `bash run.sh --prepare` |
| Open the UI with installed sets | `.\run.ps1` | `bash run.sh` |
| Custom model directory | `.\run.ps1 -ModelDir 'D:\models\nano'` | `bash run.sh --model-dir /models/nano-dt` |

For explicit overrides, use your environment's Python to run `server.py --model-dir PATH --port 8080 --slots 0 --policy adaptive --prefill-chunk 4096`. Pick a smaller chunk on devices with less available memory. Run only one engine for a given GPU during measurements.

### Separate SSD for the experts

You can keep the complete model set on one disk and use a verified copy of `nano-experts.dt` on a faster disk. Allow another 49,628,053,504 bytes. Check the full SHA-256 against [the report](reports/nano-native.json) before using a copy. The loader checks that the copy and original headers and directories match. It reads expert payloads from the selected copy. Both folders must remain accessible.

```bash
python server.py --model-dir /models/nano-dt --expert-dir /fast/nano
```

For a local preference with the default model directory, put `{"expert_dir":"C:/models/fast"}` in `.runtime/local.json`. Use the path to the directory, with forward slashes. The command-line option takes priority. Monitor shows the expert drive on Windows. This setting is excluded from the source archive. Local settings can be passed explicitly using `--settings-file settings.json` with keys from `/api/settings`.

The Windows gfx1151 path cross-checks memory against the WDDM budget and PyTorch reservations. Monitor separates device tensors from dedicated and shared GPU memory used by the process. These counters overlap. Do not add them together to estimate free RAM.

**Manual loading.** A fresh server discovers local DT headers and serves the UI on `127.0.0.1` with no GPU worker. The `--model` argument preselects a profile. Choose **Load model**, select the family and weights, then confirm to launch the worker. It compiles HIP kernels, loads the core and MTP tensors, and prepares the expert caches. The UI stays available during loading. Once ready, the centered model name opens the switch and unload controls.

With no complete sets installed, the UI shows a setup message. Add a complete DT set and restart the server to refresh discovery.

- [Chat](http://127.0.0.1:8080/chat) has a message composer, a Thinking menu, and no example prompts.
- [Monitor](http://127.0.0.1:8080/monitor) shows PP, TG, GPU activity, memory, file-read requests, expert hits, MTP acceptance and token counts. Switching tabs within the app keeps the conversation in memory. Reloading the page clears the UI conversation.
- The theme button switches between light and dark and remembers the choice in the browser. The settings button changes the running engine. Session settings reset on restart.
- MTP starts enabled. The model includes a shared draft head with a configured depth of three. The default MTP3 setting checks up to three sequential candidates together. Select MTP1, MTP2 or MTP3 under Draft depth. Use `mtp_depth` 0–3 in an API request to override the depth for that request. A rejected candidate rolls the recurrent and attention states back to the last committed position.
- FlashAttention is enabled by default for the Nano text and draft attention layers. This is a native HIP implementation of tiled online softmax. It supports causal, indexed and gathered key/value rows. Disable it to use the PyTorch reference path. GDP layers use a separate recurrent kernel.
- Set Main KV cache and MTP KV cache independently with `kv_bits` and `mtp_kv_bits`. Each accepts 16 for BF16 (default), 8 for FP8 E4M3FN or 4 for FP4 E2M1. Changing this option clears incompatible prefix snapshots. Both FP formats use a BF16 scale per 32 values. One 256-component K/V pair occupies 1,024, 544 or 288 bytes respectively. The 128-component indexer and recurrent state keep their own precision. Total device memory does not shrink by the same ratio. Cache quantization may change outputs and never rewrites the DT files.
- Vision starts disabled. Enable it before attaching an image. One PNG, JPEG or WebP image up to 8 MiB and 16 million pixels is accepted per request. Use a new chat to replace the image. The tokenizer's image processor converts pixels to patches.
- Choose 16K, 32K, 64K, 128K, 256K, 512K or 1M. The default is 131,072 tokens. This is a combined prompt and generation budget. Long inputs can be slow. The upper setting is not a throughput or full-context quality guarantee.
- The model's official reasoning levels are Low, High and Max. High is the default. Off is a local direct-answer template using an empty thinking span. Thinking tokens consume the context budget. The chat page streams Nano's thinking text in a collapsible panel. Final answers and fenced code blocks are separate. Only the final answer is added to subsequent messages. Off requests a direct answer.
- Stop the foreground process with Ctrl+C. To release weights while keeping HTTP available, select **Unload** on Monitor. The model runs in its own process. Unload waits for that process to exit, including its core tensors, host transfers, experts and HIP context. The HTTP service remains online, and /health returns 503 until reload completes. Loading again reinitializes the runtime and caches. Check worker_pid and core_loaded on the status endpoint.

### Flash prefill checks

A new Flash load may compute and save the fixed, empty chat header and its shared reasoning-mode prefix under `.runtime/flash-template/` before the model is ready. This is a local runtime cache and is not distributed with the model. A missing or damaged primary header is rebuilt on startup. Optional headers are used only after an exact token and checksum match. Live conversations are cached only in the worker's memory. The status response separates live snapshot storage (`prefix_bytes`) from the current limit (`prefix_budget_bytes`). This limit is recalculated at request start from host and device headroom, up to 384 MiB. The selected empty template has its own reserved slot. Reusing an exact prefix avoids the corresponding main-model work.

Run `python bench_flash_prefill.py --document` on an idle Flash server to measure the first request, a repeat, a follow-up and two different questions on a common document. The included `flash_warm.json` holds aggregate counts from the fixed synthetic corpus in `calibrate_flash.py`. If regenerating for comparison, unload the server first and pass a new output file to `python calibrate_flash.py --output other-profile.json`.

## 5. Call the local API

The base URL is `http://127.0.0.1:8080/v1`. Nano Native uses `doit-nano`. Use `doit-nano-q3`, `doit-nano-q2` or `doit-nano-q1` for [Nano quantizations](docs/quant.md). Select `doit-flash` for the experimental Flash runtime. `/v1/models` lists installed profiles and marks the active one. Include the active ID in chat requests. It is a single-user service without authentication. Keep it on loopback. A second concurrent request returns HTTP 429.

For a fresh server, request Nano Native once in the UI or through the API. The load is asynchronous. Wait for `GET /health` to return HTTP 200 for the requested ID before running either chat example. During loading, inspect `GET /api/status` for progress or errors.

```bash
curl http://127.0.0.1:8080/api/load -H 'Content-Type: application/json' -d '{"model":"doit-nano"}'
```

```powershell
Invoke-RestMethod http://127.0.0.1:8080/health
Invoke-RestMethod http://127.0.0.1:8080/v1/models
$body = @{
    model = 'doit-nano'
    messages = @(@{ role = 'user'; content = 'Name the capital of France.' })
    reasoning_effort = 'off'
    stream = $false
} | ConvertTo-Json -Depth 6
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8080/v1/chat/completions -ContentType 'application/json; charset=utf-8' -Body $body
```

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"doit-nano","messages":[{"role":"user","content":"What is 2+2?"}],"stream":true,"stream_options":{"include_usage":true},"reasoning_effort":"off"}'
```

To receive the local model's separate thinking channel, send `"stream": true` and `"include_reasoning": true`. The server emits `delta.reasoning_content` separately from `delta.content`. With the default `include_reasoning=false` the API returns answer text only. An active browser tab needs a refresh after a web update. Save important conversations first.

`GET /api/status` exposes `tg_avg` as the current request's cumulative generation rate. The same average appears in `usage.tg_avg` for a completed response. For streaming, request `stream_options.include_usage`. The rate is `(generated - 1) / (elapsed - ttft)` in tokens per second. It is `null` until there is a measurable interval between tokens.

Streaming sends SSE `data:` events ending in `[DONE]`. Non-streaming returns a single completion object. The API supports text roles system, user and assistant, ending with a user turn. For images use a user content list containing a `text` part and an `image_url` part with an inline data URL. External URLs are rejected. Tool calls and multiple completions are unsupported.

Defaults are `temperature=1.0`, `top_p=1.0` and `min_p=0.005`. The caller can override these per request. Set `temperature=0` for greedy evaluation. There is no output length control on the website. For API automation, optional `max_tokens` or `max_completion_tokens` can set an upper bound within the active context.

| Endpoint | Method | Purpose |
| --- | --- | --- |
| `/health` | GET | Model readiness. HTTP 503 while unloaded or loading, HTTP 200 when ready |
| `/api/status` | GET | Live metrics and settings |
| `/api/settings` | POST | Partial JSON update, e.g. `{"context":131072,"vision":false,"mtp":true,"mtp_depth":3,"kv_bits":8,"mtp_kv_bits":4,"flash_attention":true,"thinking":"high"}` |
| `/api/cancel` | POST | Stop an active generation at a safe boundary |
| `/api/unload`, `/api/load` | POST | Release or reload. The load body can also select a model by ID, for example `{"model":"doit-flash"}` |

Use `Content-Type: application/json` and `{}` for control POSTs. Settings changes during a generation are rejected. The server uses the same settings for all local clients.

## 6. Verification and performance

Start with `python -m unittest discover -s tests -v`. Run the following GPU checks one at a time with the HTTP worker unloaded. Supply the installed folders and unused output paths. For a single profile use `--bits 0` for Native or `--bits 3`, `--bits 2` or `--bits 1` for a quantized model in `validate_prefill_gpu.py`.

```bash
python validate_gpu.py --model-dir /models/nano-native
python validate_decode_gpu.py --root /models
python validate_flash_gpu.py --model-dir /models/flash-native
python -m tests.test_attention
python validate_prefill_gpu.py --root /models --variant nano
python validate_prefill_gpu.py --root /models --variant flash
python bench_kv_gather.py --output kv.json
```

`--root` expects a parent directory containing the standard DT folder names. The prefill checks compare exact scalar and WMMA fused outputs with the reference path, including split transfers. Attention checks cover mixed GPU and host pages, rollback, BF16, FP8 and FP4, plus dense, indexed and gathered split-K batches. `validate_gpu.py` also compares the fused BF16 indexer reduction with the paged reference. The synthetic 1M-position check covers one layer. End-to-end 1M quality and speed remain unverified.

Use `bench_inference.py` to compare new documents, repeated prompts, different questions on the same document and 96-token generation. It runs an isolated local benchmark, records answer hashes and reports both PP and TG. Set `--expert-dir` to an existing verified expert copy for storage comparisons. Use a fixed slot count on both revisions to hold cache capacity constant. Default automatic placement prioritizes MTP. The optional `--no-prefix` switch disables live prompt admission. Check `prefix_tokens`, `prefill_bytes` and `prefill_wait_s` alongside TTFT. PP reports zero for full reuse.

```bash
python bench_inference.py --model doit-nano --slots 240 --output native.json
python bench_inference.py --model doit-nano-q3 --tile 1024 --tokens 48 --kv-bits 8 --mtp-kv-bits 4 --output q3.json
python smoke_quant.py --bits 3 --report nano-smoke.json
python smoke_flash_quant.py --bits 3 --report flash-smoke.json
```

With the server loaded, use `bench_http.py` for the Nano HTTP check or `bench_flash_prefill.py --document` for Flash. Run `bench_nano.py` and other direct GPU tools only after unloading the worker. See [measurements and reproducibility notes](docs/benchmarks.md#wmma-prefill-and-vectorized-kernels).

## 7. Publishing

Run `python source_archive.py ../doit-source.zip` with an unused output name to create a portable bundle. The archive is built from an explicit allow list and checked for CRC errors. The archive includes both Nano and Flash PQ codebooks, the HIP kernel sources and benchmark reports. It excludes model payloads, temporary files, virtual environments and raw traces. Local model and expert folder fields are removed from exported reports. Keep the model folders outside the source repository. The README points to the download page and the pinned Hugging Face revision. [Nano DT Native](https://huggingface.co/HCHs/NemoChonk-Nano-95B-A7B-Preview-DT-Native) is available. For future model releases, include all three verified files together with the original license, attribution, source revision, conversion settings and checksums. Publish model and code separately. Flash conversion, verification and restoration are supported through [the Flash CLI](docs/flash.md). Flash text inference is experimental. For Nano Q profiles use `verify_quant.py` with the matching bit width. The native restore command only supports native files.
