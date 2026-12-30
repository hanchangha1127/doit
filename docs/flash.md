# Mistral 5 Flash · DT Native

[Model repository](https://huggingface.co/HCHs/NemoChonk-Flash-422B-A24B-Preview-DT-Native) · [Conversion report](../reports/flash-native.json) · [Original weights and license](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/tree/5941d164b2d55751022d52304750b9878eafac29)

The runtime supports an experimental Flash text path. A fresh process reads the Flash profile, selects the 40-head GDP and 32-head MQA kernels, and uses the model's logit-space router bias. It maps input embeddings by token, prioritizes MTP on GPU and streams nonresident main experts from the SSD.

## Quantized Flash Q3, Q2 and Q1

The 18,432 main routed Flash FFNs are also available in sensitivity-guided v2 product quantization: [Q3 · 175.57 GB](https://huggingface.co/HCHs/NemoChonk-Flash-422B-A24B-Preview-DT-Q3), [Q2 · 162.89 GB](https://huggingface.co/HCHs/NemoChonk-Flash-422B-A24B-Preview-DT-Q2) and [Q1 · 150.21 GB](https://huggingface.co/HCHs/NemoChonk-Flash-422B-A24B-Preview-DT-Q1). They use the same Q3=(8,4), Q2=(7,3), Q1=(6,2) W1/W2 vector-bit layouts and scale compression as Nano v2. Core, Vision and all 512 MXFP4 draft experts match Native. The model IDs are `doit-flash-q3`, `doit-flash-q2` and `doit-flash-q1`. See [quantization details, checksums and quality results](quant.md#flash-q3-q2-and-q1-v2).

## Flash prefill

The [five-request HTTP test](../reports/pp-flash-runtime.json) used Flash Native on an external USB SSD, a Radeon 8060S and automatic placement. The worker kept 512 draft experts and 228 main experts on the GPU. It took 64.39 seconds to load with verified local templates. All five responses matched their expected answers.

| Request | Tokens reused / input | Time to first token | Expert bytes requested during prefill |
| --- | ---: | ---: | ---: |
| First arithmetic question | 14 / 26 | 20.66 s | 19.96 GB |
| Identical question | 26 / 26 | 0.016 s | 0 GB |
| Follow-up | 24 / 36 | 16.59 s | 17.91 GB |
| First question on a document | 14 / 729 | 92.36 s | 93.50 GB |
| Different question on that document | 714 / 729 | 24.76 s | 25.20 GB |

The first document needed 88.45 s of host batch waits and averaged 5.45% GPU activity. Storage throughput remains the main limit in this test. Byte counts include OS file-cache hits. Loading, first-use template creation and generation after the first token are excluded from TTFT. See the [earlier Flash measurements](../reports/flash-prefill.json) for the original setup.

- The worker reads and verifies core tensors through three buffers. It reserves draft experts first, then ranks main experts from [synthetic calibration](../calibrate_flash.py). It evaluates all ten selected experts and preserves their route order. Six host slices and two device banks let completed transfers run while slower reads finish.
- Empty chat headers and their exact shared prefix can be saved under `.runtime/flash-template/`. The key includes the model, expert payload, token IDs, runtime, device and KV settings. The worker verifies a matching snapshot before reuse. This also allows a request with a different Thinking level to use its own header, or the shared portion when available.
- The default prompt tile cap is 2,048 tokens. The [adaptive live prefix cache](benchmarks.md#how-the-runtime-avoids-repeated-work) can span tiles while the recurrent state, hidden rows and committed KV rows fit. It keeps up to four snapshots, counts shared storage once and excludes image requests. Live conversation state stays in the worker's memory and is released on unload.

Start the server with Flash, let it finish preparing, and run `python bench_flash_prefill.py --document` against the idle loopback service. Use a freshly loaded worker when comparing the first request. The optional document test can read tens of GB. Monitor reports **PP expert reads** (application-requested bytes, including OS cache hits) and **PP batch wait** (time waiting for host batches, which may overlap device work). PP speed uses uncached tokens only.

### Flash Q3 with a partially resident draft bank

The [mixed-request test](../reports/pp-prefix-pressure.json) used 40 resident draft experts, 967 resident main experts, 512-token tiles, FP8 target KV and FP4 draft KV. It inserted a short explanation and its repeat between two requests for the same 1,246-token document. All six response hashes matched across the two policies.

| Flash Q3 request | Fixed 192 MiB snapshot budget | Adaptive snapshot budget |
| --- | ---: | ---: |
| New document, TTFT | 138.90 s | 138.09 s |
| Same document after the short exchange, TTFT | 138.34 s | 0.019 s |
| Same document, full request | 139.85 s | 2.02 s |
| Same document, prefill reads | 138.57 GB | 0 GB |
| Changed question, TTFT | 12.40 s | 13.15 s |

The adaptive policy kept the document using 251.09 MiB across live snapshots at the repeat. Decode still needed 1.89 GB of expert requests. The first document remained storage-bound and the changed question was slightly slower. This is one run per policy. The reference was an intermediate build with a fixed prefix budget.

```bash
python bench_inference.py --model doit-flash-q3 --slots 40 --tile 512 --items 200 --tokens 12 --kv-bits 8 --mtp-kv-bits 4 --output flash-q3.json
```

## Flash decode optimization (2026-12-29)

The decode path now keeps host experts in the Windows OS file/standby cache instead of duplicating them in a private mmap cache. Startup warms the hottest non-GPU records in sorted contiguous runs. Decode uses a flat pinned staging ring, asynchronous route transfer, the 32-weight-per-lane Native/Q v2 expert kernels, tail-drain batching for the final cold reads, and a separate two-thread host-copy pool for explicit RAM-cache limits. When MTP is not fully GPU-resident on a quantized Flash model, draft host buffers are allocated lazily at the fixed native record width.

Flash draft confidence gating removes low-probability proposals before target verification. All ten routed experts are still evaluated for each verified token, and the target BF16 logits and sampling distribution are unchanged. On the tested 64 GiB machine with the external F: USB SSD, alternating runs improved Flash Q1 v2 by 1.60–1.62×, Flash Q3 v2 by 1.09–1.52× depending on the prompt and cache state, and Flash Native by 1.45× on the tested bicycle prompt. See [decode measurements and caveats](benchmarks.md#flash-decode-optimization-2026-12-29). Absolute speed remains bounded by the external SSD bandwidth and available host memory.

For a short functional check without the HTTP server, run `python smoke_flash_quant.py --bits 3 --report PATH` against the installed Flash Q3 set. The report must be a new file. It verifies two greedy MTP3 prompts and prints the selected GPU slots, OS-cache warm count and available memory.

## Earlier baseline

The 64 GiB Windows test machine loaded all 512 draft experts. A 26-token prompt asking for 2 + 2 returned 4 after 40.34 seconds to the first token. A separate 31-token counting prompt generated eight tokens in 57.95 seconds including prefill. The target verified all five draft candidates, including the third position. All 380 draft routes were GPU hits, with no MTP file reads. Main experts still incurred substantial SSD traffic. These are short functional checks with FP8 main K/V, BF16 MTP K/V and an external SSD. Do not infer long-context, multimodal or production performance from them.

Run `python server.py --model doit-flash` to preselect Flash Native. Open [Chat](http://127.0.0.1:8080/) and confirm **Load model**. If another model is active, select its name at the top center to switch. A non-default folder can be specified with `--flash-dir PATH`. To run the small GPU kernel comparison without a running model server, use `python validate_flash_gpu.py --model-dir PATH`.

![The Flash selector in the local chat interface](assets/flash-chat.png)

## Verified payload

| File | Bytes | Tensors |
| --- | ---: | ---: |
| `flash-core.dt` | 33,305,919,488 | 1,380 |
| `flash-experts.dt` | 221,612,343,296 | 75,776 |
| `flash-vision.dt` | 3,396,403,200 | 276 |
| **Total** | **258,314,665,984** | **77,432** |

The Flash profile uses a 2 MiB prefix for each file. The expert directory contains 36 × 512 main experts followed by 512 MTP experts. Records start at byte 2,097,152, with a fixed 11,698,176-byte stride and 32 KiB alignment. Each expert retains the original MXFP4 payload and its scales.

Six experts span two original source files. The converter maps their W1 and W2 pairs independently and stores each complete expert in one DT record. The verifier reconstructs the original source streams in their original order. All 13 reconstructed SHA-256 digests matched the published revision. This tests byte fidelity, not model execution.

## Download the verified release

The [public weights commit](https://huggingface.co/HCHs/NemoChonk-Flash-422B-A24B-Preview-DT-Native/commit/f7210b17c22b5ad89fa785dbb9044859bf527c8a) contains three complete DT files and a verification report. The expert file is a single 221.61 GB file. For a preconverted download use the Hugging Face CLI from the project root.

```bash
hf download HCHs/NemoChonk-Flash-422B-A24B-Preview-DT-Native --local-dir ../NemoChonk-Flash-422B-A24B-Preview-DT-Native
python -m doit_dt.flash verify
```

## CLI

Run these commands in separate processes from the project root. Use a disk with room for the original 258.31 GB and the DT set. An additional full restore takes a further 258.31 GB. The converter only needs Python 3.12 and the standard library.

```bash
python -m doit_dt.flash prepare
python -m doit_dt.flash inspect
python -m doit_dt.flash verify
```

With a downloaded original, skip the network stage.

```bash
python -m doit_dt.flash pack --source /models/flash-original --model-dir /models/flash-dt
python -m doit_dt.flash verify --model-dir /models/flash-dt
python -m doit_dt.flash restore --model-dir /models/flash-dt --output /models/flash-restored
```

Custom paths are accepted on Windows as well. Output directories for pack and restore must be new. The source and output remain separate. A full verify streams the data without creating another copy. The original Mistral 5 Ecosystem Open-Weight License and attribution apply.
