# Mistral 5 Flash · DT Native

[Model repository](https://huggingface.co/HCHs/NemoChonk-Flash-422B-A24B-Preview-DT-Native) · [Conversion report](../reports/flash-native.json) · [Original weights and license](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/tree/5941d164b2d55751022d52304750b9878eafac29)

The runtime supports an experimental Flash text path. A fresh process reads the Flash profile, selects the 40-head GDP and 32-head MQA kernels, and uses the model's logit-space router bias. It maps input embeddings by token, prioritizes MTP on GPU and streams nonresident main experts from the SSD.

## Quantized Flash Q3, Q2 and Q1

The 18,432 main routed Flash FFNs are also available in sensitivity-guided v2 product quantization: [Q3 · 175.57 GB](https://huggingface.co/HCHs/NemoChonk-Flash-422B-A24B-Preview-DT-Q3), [Q2 · 162.89 GB](https://huggingface.co/HCHs/NemoChonk-Flash-422B-A24B-Preview-DT-Q2) and [Q1 · 150.21 GB](https://huggingface.co/HCHs/NemoChonk-Flash-422B-A24B-Preview-DT-Q1). They use the same Q3=(8,4), Q2=(7,3), Q1=(6,2) W1/W2 vector-bit layouts and scale compression as Nano v2. Core, Vision and all 512 MXFP4 draft experts match Native. The model IDs are `doit-flash-q3`, `doit-flash-q2` and `doit-flash-q1`. See [quantization details, checksums and quality results](quant.md#flash-q3-q2-and-q1-v2).

## Flash prefill

Use the [Flash prefill report](../reports/flash-prefill.json) to distinguish the time from model selection to readiness, the time from sending a prompt to the first token (TTFT), and actual generation speed. The GPU is still gated by storage bandwidth on the tested external SSD.

- The worker streams the core through three bounded buffers while checking each tensor's original digest. It reserves draft experts first, then ranks main experts from a [synthetic calibration](../calibrate_flash.py). All ten routed experts are evaluated. The DT weights do not change.
- Six pinned host slices feed two GPU slices on a separate HIP stream. An expert is consumed when its transfers finish, even if an earlier request is slower. The output still uses the original token and routing order.
- The fixed, empty user-message header is evaluated once during Flash preparation. Later loads can restore it from a checksummed, tensor-only file in `.runtime/flash-template/`. Its key includes the model, expert payload, token IDs, runtime, device and KV settings. **No conversation text or live prompt state is persisted to disk.** Only exact token-prefix matches are reused. A system message or a different effort level can change the prefix. Images bypass conversation prefix reuse.
- Turn boundaries and document breaks can retain an extra in-memory checkpoint without a second pass over the experts. Snapshots are bounded and are discarded on unload. A different trailing question can reuse a matching document. A cache hit is not guaranteed.
- The default Flash prompt tile cap is 2,048 tokens, reduced under memory pressure. A fused HIP operation evaluates the four-tap convolution and SiLU on larger tiles. The dense prefix cache is bounded to 2,048 positions. The model context limit is separate.

On the 64 GiB Radeon 8060S system, the first request after reloading Flash for the same **26-token** arithmetic test took **19.46 s**, versus **40.32 s** before these changes. That result reused the 14-token template but no earlier question or answer. An immediate identical request took 0.02 s. The short follow-up took 15.52 s. Storage, driver memory budgets and OS page cache state can move these numbers substantially. The first build of the empty template in development took 25.41 s and later restoration took about 0.15 s. This one-time work is outside TTFT.

The first pass over a 729-token retrieval prompt took 94.70 s to the first token, with 93.23 GB of requested expert reads. On the next question about the same document, the engine reused 714 tokens and reached the first token in 25.03 s with 25.06 GB requested. Both answers matched the expected color. Mean GPU utilization during prefill was 27.93% for the initial document and 3.54% for the second question. The initial arithmetic test improved from 2.84% to 4.60%. These runs did not sustain 80% GPU utilization. The workload remains storage-bound.

Start the server with Flash, let it finish preparing, and run `python bench_flash_prefill.py --document` against the idle loopback service. Use a freshly loaded worker when comparing the first request. The optional document test can read tens of GB. Monitor reports **PP expert reads** (application-requested bytes, including OS cache hits) and **PP batch wait** (time waiting for host batches, which may overlap device work). PP speed uses uncached tokens only.

## Flash decode optimization (2026-12-29)

The decode path now keeps host experts in the Windows OS file/standby cache instead of duplicating them in a private mmap cache. Startup warms the hottest non-GPU records in sorted contiguous runs. Decode uses a flat pinned staging ring, asynchronous route transfer, the 32-weight-per-lane Native/Q v2 expert kernels, tail-drain batching for the final cold reads, and a separate two-thread host-copy pool for explicit RAM-cache limits. When MTP is not fully GPU-resident on a quantized Flash model, draft host buffers are allocated lazily at the fixed native record width.

Flash draft confidence gating removes low-probability proposals before target verification. All ten routed experts are still evaluated for each verified token, and the target BF16 logits and sampling distribution are unchanged. On the tested 64 GiB machine with the external F: USB SSD, alternating runs improved Flash Q1 v2 by 1.60–1.62×, Flash Q3 v2 by 1.09–1.52× depending on the prompt and cache state, and Flash Native by 1.45× on the tested bicycle prompt. See [decode measurements and caveats](benchmarks.md#flash-decode-optimization-2026-12-29). Absolute speed remains bounded by the external SSD bandwidth and available host memory.

For a short functional check without the HTTP server, run `python smoke_flash_quant.py --bits 3 --report PATH` against the installed Flash Q3 set. The report must be a new file. It verifies two greedy MTP3 prompts and prints the selected GPU slots, OS-cache warm count and available memory.

## Earlier baseline

The 64 GiB Windows test machine loaded all 512 draft experts. A 26-token prompt asking for 2 + 2 returned 4 after 40.34 seconds to the first token. A separate 31-token counting prompt generated eight tokens in 57.95 seconds including prefill. The target verified all five draft candidates, including the third position. All 380 draft routes were GPU hits, with no MTP file reads. Main experts still incurred substantial SSD traffic. These are short functional checks with FP8 main K/V, BF16 MTP K/V and an external SSD. Do not infer long-context, multimodal or production performance from them.

With both DT folders beside the project, run `python server.py --model doit-flash` or use the dropdown to switch from Nano. A non-default folder can be specified with `--flash-dir PATH`. To run the small GPU kernel comparison without a running model server, use `python validate_flash_gpu.py --model-dir PATH`.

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
