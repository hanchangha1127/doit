<p align="center"><img src="docs/assets/doit.png" alt="doit" width="310"></p>

<h1 align="center">doit</h1>
<p align="center">Local inference for Mistral 5 Nano and Flash on AMD GPUs with SSD-backed experts.</p>

<p align="center">
  <a href="https://huggingface.co/HCHs/NemoChonk-Nano-95B-A7B-Preview-DT-Native">Nano on Hugging Face</a> · <a href="https://huggingface.co/HCHs/NemoChonk-Flash-422B-A24B-Preview-DT-Native">Flash on Hugging Face</a> · <a href="docs/download.md">Download</a> ·
  <a href="agent.md">Setup and operation</a> ·
  <a href="docs/format.md">DT format</a> ·
  <a href="docs/benchmarks.md">Benchmarks</a>
</p>

doit runs each preview from three `.dt` files. The local web interface starts with no model loaded. Select **Load model** to start the GPU worker and preload experts into GPU and host memory. HIP kernels read native MXFP4 and Nano or Flash Q3, Q2 or Q1 expert records directly from packed GPU buffers. In automatic mode priority goes to the 512 MTP experts. With enough memory, those rows stay on the GPU in numeric order. The remaining space is allocated using per-layer routing diversity. The CPU schedules missing records and groups nearby file reads. Flash uses a dedicated transfer stream, a calibrated expert cache, and reusable token-prefix states. See [Flash prefill measurements and first-load costs](docs/flash.md#flash-prefill). No inference requests are sent to a model provider.

**Prefill and repeat requests.** In [alternating Nano measurements](docs/benchmarks.md#wmma-prefill-and-vectorized-kernels) on a Radeon 8060S, a fully GPU-resident Nano Q1 run processed a new 4,044-token document at 727.59 PP tok/s with a 5.57 s first token, compared with 328.38 tok/s and 12.33 s at the prior revision. With 240 GPU slots and the Native expert file on NVMe, the same document improved from 315.90 to 457.47 PP tok/s and from 12.82 to 8.86 s TTFT. Repeating the document after a short exchange took 0.022–0.023 s, and a different question sharing 4,029 tokens took 0.217–0.242 s. Results depend on the workload, memory budget and storage.

Nano and Flash share a grouped HIP prefill kernel, an in-memory prefix cache and a KV-only path for priming MTP. RDNA 3 uses WMMA expert tiles, two-term BF16-split FlashAttention and Split-K FlashDecoding on eligible dense work, with scalar fallbacks for small batches and other targets. Fused BF16 indexer reduction, multi-channel recurrent updates and vectorized normalization reduce prompt-processing overhead. Existing weights, file formats and default settings are unchanged. See [Flash measurements on USB storage](docs/flash.md#flash-prefill) and the [operator guide](agent.md#6-verification-and-performance) for local comparisons.

<picture>
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/chat-light.png">
  <img src="docs/assets/chat.png" alt="doit start screen with manual model loading, PP, average TG and GPU utilization">
</picture>

## Model downloads

- **[Nano DT Native](https://huggingface.co/HCHs/NemoChonk-Nano-95B-A7B-Preview-DT-Native/tree/main)** · all three verified files, 63.33 GB. [Checksums](reports/nano-native.json).
- **Nano routed FFNs v2** · [Q3 · 44.70 GB](https://huggingface.co/HCHs/NemoChonk-Nano-95B-A7B-Preview-DT-Q3) · [Q2 · 41.88 GB](https://huggingface.co/HCHs/NemoChonk-Nano-95B-A7B-Preview-DT-Q2) · [Q1 · 39.06 GB](https://huggingface.co/HCHs/NemoChonk-Nano-95B-A7B-Preview-DT-Q1) · [Sensitivity, layout, checksums and quality checks](docs/quant.md). Original MXFP4 MTP, Core and Vision.
- **[Flash DT Native](https://huggingface.co/HCHs/NemoChonk-Flash-422B-A24B-Preview-DT-Native)** · [Conversion and restore instructions](docs/flash.md) · [77,432 verified tensors](reports/flash-native.json). Experimental Flash text inference is available. Read the [memory and speed notes](docs/flash.md) before switching.
- **Flash routed FFNs v2** · [Q3 · 175.57 GB](https://huggingface.co/HCHs/NemoChonk-Flash-422B-A24B-Preview-DT-Q3) · [Q2 · 162.89 GB](https://huggingface.co/HCHs/NemoChonk-Flash-422B-A24B-Preview-DT-Q2) · [Q1 · 150.21 GB](https://huggingface.co/HCHs/NemoChonk-Flash-422B-A24B-Preview-DT-Q1) · [Layout, checksums and quality checks](docs/quant.md#flash-q3-q2-and-q1-v2). Original MXFP4 MTP, Core and Vision.
- The original Nano weights can also be downloaded and converted locally with the commands below.

## Quick start

Use Python 3.12 with an AMD ROCm build of PyTorch and HIP RTC. See [the platform checks](agent.md#1-check-the-host) first. The tested device is a Radeon 8060S on Windows with 64 GiB of unified memory. The Ubuntu path has not been verified on hardware. This preview targets a single RDNA 3 or 4 GPU and one active chat request.

**Already set up?** Double-click `doit.cmd` on Windows or run `bash run.sh` on Ubuntu. The launcher opens [Chat](http://127.0.0.1:8080/) and reuses an existing doit server on the selected port. Keep the server terminal open while using doit.

**Windows PowerShell**

```powershell
python -m venv --system-site-packages .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\doit.cmd
```

**Ubuntu**

```bash
python3.12 -m venv --system-site-packages .venv
.venv/bin/python -m pip install -r requirements.txt
bash run.sh
```

If you already have a complete [DT set](docs/download.md), skip preparation. To prepare Nano Native from the original weights, replace the last command above with `.\run.ps1 -Prepare` or `bash run.sh --prepare`. Preparation downloads 63.33 GB from the [official Nano repository](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/001e8a39c5a0559a4da5683056bcc5547f0a2a18), converts the weights locally, and verifies the reconstructed source files. Allow at least 130 GB of free disk space. For later starts, use `.\run.ps1` or `bash run.sh` without the preparation flag.

In [Chat](http://127.0.0.1:8080/chat) or [Monitor](http://127.0.0.1:8080/monitor), choose **Load model**, select the model family and weights, then confirm. Wait for **Ready**. You can change inference settings before loading.

## Model switching

The application discovers complete, validated DT profiles in sibling folders. Select the model name at the top center to switch or unload it. Monitor also has a direct **Unload** button. Switching releases the old GPU worker first and clears the conversation. Use `POST /api/load` with `{"model":"doit-flash"}` or `{"model":"doit-nano"}` to switch through the API. For quantized Nano, pass `doit-nano-q3`, `doit-nano-q2` or `doit-nano-q1`; for quantized Flash, pass `doit-flash-q3`, `doit-flash-q2` or `doit-flash-q1`. Wait for `/health` to report the requested model as ready. Only one model can be resident. The `--model` flag preselects an installation. The server waits for an explicit load request.

## Local API

Before using the example, load Nano Native in the interface or send `POST /api/load` with `{"model":"doit-nano"}`. Wait for `/health` to return HTTP 200.

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"doit-nano","messages":[{"role":"user","content":"What is 6 times 7?"}],"reasoning_effort":"off","stream":false}'
```

The web chat displays streamed thinking in a collapsible section and adds a copy button to each fenced code block. The API supports `GET /v1/models` and a subset of OpenAI-style `POST /v1/chat/completions`, including streaming. Use [agent.md](agent.md#5-call-the-local-api) for request parameters and limits.

| Setting | Default |
| --- | --- |
| Context window | 128K, selectable from 16K to 1M |
| Thinking | High · Low, High and Max from the model, plus a local Off preset |
| Sampling | Temperature 1.0 · Top P 1.0 · Min P 0.005 |
| Attention | Native HIP FlashAttention for text and MTP attention · selectable PyTorch reference |
| KV cache | Main and MTP each default to BF16. Each can independently use scaled FP8 (E4M3FN) or packed FP4 (E2M1). |
| Multi-token prediction | On, MTP3 with up to three target-verified draft candidates |
| Vision | Off, loaded on demand |
| Generation length | Remaining context, EOS or user stop. API callers can set a smaller limit |

<details>
<summary>Chat example with a collapsible thinking panel and code copying</summary>

![Nano returning a Python function in a fenced code block](docs/assets/coding.png)

This earlier example used a per-request Low override while the global selector stayed on Off.
</details>

<details>
<summary>Settings example with FP8 for the main cache and BF16 for MTP</summary>

<img src="docs/assets/settings.png" alt="MTP3 with FlashAttention and independent KV precision" width="385">
</details>

## Monitor

![Idle Monitor with PP, average TG, GPU utilization, hardware and session settings](docs/assets/dashboard.png)

This offline preview uses sample hardware readings. Loading a model reveals the live graphs and expert cache.

Chat and Monitor show PP, average TG and GPU utilization. A dash means no measurement is available. PP counts uncached input tokens per second. TG divides the number of tokens generated after the first by the elapsed time since the first token, including thinking tokens. The final average stays with the response. The GPU counter reports the busiest compute or 3D engine of this process on Windows. Linux reports device-wide activity from DRM when available. File-read bytes count application requests, including reads the operating system satisfies from memory.

## Scope

- The native converter preserves all 60,861 tensors, including MTP, shared experts, image encoder and adapter. See [the verification report](reports/nano-native.json).
- The native runtime uses BF16 projections, FP32 recurrent state and routing, and the original MXFP4 expert values. It does not emulate the reference server's FP8 activation path. Bit-exact recovery applies to the files. Numerical parity with the official model server is unverified.
- The 1M selection sets the context budget. Full 1M-token generation has not been validated. See [measured limits](docs/benchmarks.md).
- Flash text generation has been smoke-tested on a 64 GiB Windows APU. Flash vision and long-context quality have not been validated. Nano and Flash [Q profiles](docs/quant.md) compress routed FFNs and retain the original MXFP4 draft experts. Do not rename GGUF or safetensors files to `.dt`.

## License and attribution

The original doit engine, converters, web interface and documentation are available under the [MIT License](LICENSE). Third-party packages retain their respective licenses. The MIT grant does not cover the Mistral model, tokenizers, or derived DT weight files.

Weights are provided separately by Mistral under the [Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/001e8a39c5a0559a4da5683056bcc5547f0a2a18/LICENSE.md). The converter embeds the original license in the core file. Review its terms before use or redistribution. The engine's model equations were checked against the [Mistral reference](https://github.com/mistral/Mistral5-NemoChonk-Preview) and [vLLM's Mistral 5 implementation](https://github.com/vllm-project/vllm/pull/75326).
