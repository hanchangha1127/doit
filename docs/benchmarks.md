# Runtime measurements

These numbers describe this machine and workload. They do not predict another system's sustained throughput. The engine ran on Windows, Radeon 8060S (gfx1151), Ryzen AI MAX+ 395 and 64 GiB of shared memory. The initial model files were on a USB-connected FireCuda 520 SSD. A later run used an extra copy of the experts on an internal NVMe.

## WMMA prefill and vectorized kernels

The [alternating comparison](../reports/pp-wmma-comparison.json) ran fresh processes against revision `0327379` on the same Windows machine. Every case used BF16 KV, MTP3, Thinking Off, greedy sampling and a 4,096-token tile cap. Nano Q1 stayed fully resident on the GPU. Nano Q3 used 13,137 GPU slots and about 1,420 host RAM slots. Nano Native used a fixed 240 GPU slots per bank with its expert copy on an internal NVMe. Q1 and Native report the mean of two alternating runs per revision. Q3 is one alternating run.

| Profile and case | `0327379` | Updated | Change |
| --- | ---: | ---: | ---: |
| Nano Q1, new 4,044-token document PP | 328.38 tok/s | **727.59 tok/s** | **2.22×** |
| Nano Q1, first token | 12.329 s | **5.567 s** | −54.8% |
| Nano Q1, 96-token explanation TG | 24.91 tok/s | **26.52 tok/s** | +6.5% |
| Nano Q3, new document PP | 329.13 tok/s | **681.43 tok/s** | **2.07×** |
| Nano Q3, first token | 12.300 s | **5.943 s** | −51.7% |
| Nano Native, new document PP | 315.90 tok/s | **457.47 tok/s** | +44.8% |
| Nano Native, first token | 12.815 s | **8.855 s** | −30.9% |
| Nano Native, first-token host wait | about 4.33 s | about 4.33 s | unchanged |

The Native first-token improvement came from shorter GPU work. With about the same 4.33 s NVMe wait, the remaining compute interval fell from about 8.49 s to 4.51 s, or 1.88× faster. Q1 reused all 4,044 document tokens in 0.023 s and answered a changed question in 0.217 s. Q3 took 0.022 s and 0.242 s for those cases. Q1 response hashes matched on all six cases. Native and Q3 matched on the document, branch and repeat cases. Their 96-token explanation changed one late word because vectorized RMSNorm sums values in a different order, a one-ULP difference that passed the generation check.

An [independent review rerun](../reports/pp-wmma-nano-q1.json) of the updated engine reached 582.05 PP tok/s and 6.969 s TTFT on the same 4,044-token document for Q1. A [Q3 rerun](../reports/pp-wmma-nano-q3.json) reached 626.26 PP tok/s and 6.473 s. A [fixed-240-slot Native rerun](../reports/pp-wmma-nano-native.json) reached 286.79 PP tok/s and 14.123 s, including 6.344 s of host wait. All 18 cases passed. The review runs happened after several Flash SSD runs and show that absolute speed remains sensitive to GPU clocks, OS cache state and storage state. The alternating table above is the controlled comparison.

### What changed in the kernels

- The RDNA 3 prompt kernel uses 16×16×16 WMMA tiles for dense expert spans. One wave computes 16 routes by 16 output rows and packs up to 48 routes per span. Each 32-weight group is decoded into two BF16 halves and scaled in FP32. The intermediate FFN activation is BF16, matching dense BF16 inference, and the second projection scatters directly to route positions.
- Small spans, exact validation and `gfx12` use the scalar prompt path. It caches PQ codebooks in shared memory, shares each group scale across four lanes and keeps FP32 intermediates. The exact path still matches the original packed FP32 path bit for bit.
- RDNA 3 FlashAttention assigns 16 query heads to each wave, so every K/V tile is read once for those heads. Query, probability and quantized K/V terms use two-term BF16 splits around an FP32 accumulator. Long low-query batches use Split-K FlashDecoding with a separate merge kernel. Short or ineligible batches keep the existing 32-key scalar attention kernel.
- The BF16 indexer reduction now computes ReLU-weighted sums and causal masking in one kernel. The GDP batch kernel handles four value channels per wave and stages the recurrent state through shared memory. Four-tap GDP preprocessing processes eight tokens per tile for prompt work. RMSNorm, stream normalization, residual writes, dense activation and routed-expert reduction use 16-byte vector loads where alignment permits.
- Routed-expert reduction now accepts the grouped FP32 pair buffer directly. This removes the per-layer FP32 product allocation and separate normalization launch during prompt processing.

### Verification

- `python -m unittest discover -s tests` passed **110/110** tests. The added unit checks cover flat route metadata packing and the BF16 query scratch budget.
- `validate_prefill_gpu.py --variant nano` and `--variant flash` passed Native, Q3, Q2 and Q1 on both model families. The exact scalar path matched `atol=0, rtol=0`. The WMMA path stayed below 0.5% relative error and above cosine similarity 0.99995 across single and split transfers.
- `python -m tests.test_attention` passed BF16, FP8 and FP4 across dense, indexed and gathered attention, including split-K paths and invalid index rows. Its largest absolute error was **8.11×10⁻⁶**. `validate_gpu.py` also compared the fused BF16 indexer reduction with the paged reference and matched top-k order and masking.
- `validate_decode_gpu.py`, `validate_flash_gpu.py`, the extended attention checks and the fused-indexer check all passed. `validate_gpu.py` also retained its earlier MXFP4 and GDP cursor checks.
- The [mixed KV gather run](../reports/pp-wmma-kv-gather.json) matched all 45 cases exactly. Median gather speedups were **3.28× for BF16, 3.24× for FP8 and 2.31× for FP4** in this run.
- [Nano Q3](../reports/pp-wmma-nano-q3-smoke.json), [Q2](../reports/pp-wmma-nano-q2-smoke.json) and [Q1](../reports/pp-wmma-nano-q1-smoke.json) passed all 12 short generation checks, including BF16, FP8 and FP4 draft KV storage. [Flash Q3](../reports/pp-wmma-flash-q3-smoke.json), [Q2](../reports/pp-wmma-flash-q2-smoke.json) and [Q1](../reports/pp-wmma-flash-q1-smoke.json) passed all six external-SSD generation checks. Flash kept 512 draft experts resident with 194, 214 and 240 main GPU slots respectively.

The WMMA and Split-K paths were exercised on `gfx11` hardware only. The `gfx12` scalar fallback compiles through the same source guards but was not measured here. Linux hardware and full long-context or vision quality remain unverified.

## Prefill and prefix reuse

The [Nano Native comparison](../reports/pp-runtime-native.json) measures two fresh processes per revision against `c92d2b7`. Each process ran six synthetic requests in the same order. Both revisions used the same verified NVMe expert copy, 240 GPU slots per bank including MTP, no private host cache, a 4,096-token tile cap, BF16 KV, MTP3, greedy sampling and Thinking Off. The OS file cache was left intact. The slot override makes this test repeatable. Normal operation still uses automatic placement.

| Nano Native test | Previous mean | Updated mean | Change |
| --- | ---: | ---: | ---: |
| New 4,044-token document, PP | 200.48 tok/s | **311.14 tok/s** | +55.2% |
| Same first request, TTFT | 20.19 s | **13.02 s** | −35.5% |
| First 96-token explanation, TG | 8.62 tok/s | **8.91 tok/s** | +3.4% |
| Repeated explanation, TG | 12.57 tok/s | **13.65 tok/s** | +8.6% |
| Identical document after the explanation, TTFT | 18.39 s | **0.022 s** | 4,044 tokens reused |
| Different question on the document, TTFT | 19.07 s | **0.789 s** | 4,029 tokens reused |
| Different question, requested prefill bytes | 16.39 GB | **2.16 GB** | −86.8% |

All six response hashes matched across all four processes. The document test checks a color lookup. The explanation test checks 96 generated tokens and repeatability. These checks cover the measured prompts only. Mean PP GPU activity on the first document was 75.8% before and 77.0% after. The results do not establish sustained 80% GPU utilization or performance on other hardware.

**Reading the counters.** PP counts newly processed prompt tokens. With full reuse it reports zero. A changed question needed only 15 new tokens, so TTFT and requested bytes are more useful than PP for that row. TG excludes the first token. TTFT excludes model loading, which averaged 33.78 s before and 34.25 s after. Application read requests can hit the OS cache. Earlier Nano builds omitted grouped prefill waits, so a recorded zero in the baseline does not imply an idle disk.

### How the runtime avoids repeated work

- The HIP prompt kernel shares each activation load across four output rows and each decoded weight across up to eight routes. The first projection reads BF16 token rows directly. The second writes to the original route positions. The grouped fallback remains available for small groups and other layouts.
- Preload alternates between two pinned buffers. Decode submits expert reads while the CPU prepares routing metadata. The adaptive policy weights prompt activity by the bank capacity and the number of distinct experts and routes. Large one-off scans have less influence on eviction.
- MTP priming builds the draft KV and index without computing unused expert outputs. Replaying committed tokens computes a prediction for the final row only. Draft expert routes for the first retrieval fell from 40,460 to 30. All emitted tokens still come from target verification.
- Nano and Flash each retain at most four live, image-free prefix snapshots. At request start the budget is capped at 384 MiB, one eighth of available host memory and one eighth of device headroom including existing snapshots, whichever is smallest. The limit does not reserve memory. Under byte pressure the engine favors recent checkpoints that save more recomputation, counting only the suffix if a matching earlier checkpoint remains. The maximum reusable length depends on the active KV precision, recurrent state, hidden width and layer count. Prompt snapshots retain committed rows of at most the first logical KV page. Later speculative writes cannot modify them. A changed document, different tokenization or eviction can reduce reuse to zero. The [Flash Q3 mixed-request check](flash.md#flash-q3-with-a-partially-resident-draft-bank) shows the effect of a short exchange between document requests.

### KV movement and generation checks

The [mixed KV gather test](../reports/pp-kv-gather.json) uses 17,408, 32,768 and 131,072 positions, with 1, 4 or 24 queries. The first page stays on the GPU. With several host pages the runtime transfers each selected host row once and restores duplicates on the GPU. Each of the 45 cases matched the original row values and ordering exactly. Each timing is the median of nine synchronized measurements. The median speedup across cases was **2.74× for BF16, 3.17× for FP8 and 2.46× for FP4**. These ratios apply only to gathering the selected keys and values.

The [generation checks](../reports/pp-runtime-checks.json) include 12 Nano and six Flash short prompts across Q3, Q2 and Q1. The tiled Nano Q3 run also combined 1,024-token tiles, FP8 target KV and FP4 draft KV. For the Flash Native HTTP run and the cost of an uncached document, see [Flash prefill](flash.md#flash-prefill).

### Reproduce locally

Stop the server before running the direct benchmarks. Choose unused output paths. Set `--model-dir` for a custom DT folder or `--expert-dir` for a verified copy. Omit `--slots` to use automatic placement, or use `--no-prefix` to disable live snapshot admission. Use the same benchmark script with both runtime revisions for a comparison.

```bash
python bench_inference.py --model doit-nano --slots 240 --output native.json
python bench_inference.py --model doit-nano-q3 --tile 1024 --tokens 48 --kv-bits 8 --mtp-kv-bits 4 --output tiled-q3.json
python bench_kv_gather.py --output kv.json
python validate_prefill_gpu.py --variant nano
python validate_prefill_gpu.py --variant flash
```

## Prompt processing

The same 2,463-token retrieval prompt asked for the color assigned to item 326. All three requests returned the correct word, `black`. They used greedy sampling, Thinking Off and the one-candidate MTP path. Each run used 143 GPU expert slots per layer. Available host RAM, preload counts and Windows file cache state varied across runs. Repeated startup and cache state mean these are engineering observations, not controlled isolated speedups.

| Maximum prompt tile | PP in tok/s | Time to first token | File bytes requested | Mean GPU during PP | Samples ≥80% |
| --- | ---: | ---: | ---: | ---: | ---: |
| [192](../reports/pp-before.json) | 38.15 | 64.57 s | 66.47 GB | 28.1% | 0/127 |
| [2,048](../reports/pp-after.json) | 75.58 | 32.62 s | 19.56 GB | 47.0% | 6/64 |
| [4,096](../reports/pp-4096.json) | 93.25 | 26.45 s | 12.49 GB | 55.4% | 11/51 |

`python bench_http.py` sends the test to an idle server. Set `--prefill-chunk` when starting the server for each comparison. The configured tile is an upper bound. Vision or low available graphics memory may reduce it to 768 or 2,048 tokens, increasing file traffic. Larger tiles let the runtime group more tokens by expert and read each required record once per tile. The GPU kernel keeps the GDP recurrent row live over a whole tile. Prompt indexing and routing use the CPU and GPU. The current runtime uses a six-worker read pool and a separate two-worker host copy pool.

PP excludes reused input tokens. TG includes generated thinking tokens and excludes first-token latency. Windows utilization is the maximum of the server process's compute and 3D engine counters sampled approximately every 500 ms. File bytes requested include operating system cache hits and are not physical SSD traffic. **Sustained 80% GPU utilization was not achieved.** No synthetic busywork is added to the inference loop.

## Long prompt and memory pressure

A separate test used 660 color records, 4,044 prompt tokens, and a two-token answer including EOS. The expected answer was `black`. Both runs returned that answer. The larger prefill used 4,098 requested expert records instead of 16,831. At startup, more than 9,300 records were preloaded across the GPU and host in each run.

| Startup state | Selected tile | PP in tok/s | Time to first token | Requested bytes | Mean PP GPU | Samples ≥80% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [After toggling vision](../reports/pp-long-final.json) | 768 | 52.73 | 76.71 s | 56.25 GB | 34.2% | 0/150 |
| [Fresh text-only start](../reports/pp-long-native.json) | 4,096 | 109.59 | 36.94 s | 13.70 GB | 70.0% | 33/72 |

The driver reported about 1.27 GiB free directly after the vision toggle and 5.57 GiB after a fresh start. The smaller tile was a memory guard. This comparison changes the available memory and cache state as well as the tile. For a repeated test, use `python bench_http.py --items 660`. The result describes prompt processing only. Two generated tokens do not characterize sustained decode speed.

A longer web request with the High preset on this PC generated 347 tokens including the thinking span. The measured generation rate was 5.86 tok/s after the first token, with 48.8% mean TG GPU utilization. 128 of 219 MTP candidates were accepted. This is a single observation. The page shows process activity rather than total device utilization on Windows.

### Internal NVMe

With an identical, SHA-256-checked expert file on the internal NVMe, GPU residency increased to 245 records per layer. A new run of the 4,044-token prompt reached **126.76 PP tok/s**, with the first token in **31.94 s**. The average prefill GPU engine reading was **68.3%**, with 32 of 62 samples at or above 80%. The answer was correct. The one decode sample from this two-token answer is insufficient for a sustained TG claim. This run also changed the GPU budget, enabled the vision weights and used the 1M context setting. The timing difference cannot be attributed solely to storage. See [the measured run](../reports/pp-nvme.json).

The Windows memory policy for gfx1151 uses the smaller of the available WDDM process budget and the ROCm total minus PyTorch reservations. In this run the driver reported about 26.65 GiB of shared GPU memory. Dedicated and shared counters describe the same underlying allocations as the tensor panel from different accounting perspectives. Do not add the three numbers.

A separate code generation check with a Low per-request override streamed 62 tokens including 44 thinking tokens. It produced a Python function and accepted 27 of 34 draft proposals. Measured TG was 5.62 tok/s and mean TG GPU utilization was 32.9%. The 80% sustained target remains open for both phases.

### Native MXFP4 optimization (2026-12-28)

The unquantized Native set was measured on the internal NVMe copy of `nano-experts.dt`, with automatic residency, MTP3, Thinking Off, greedy sampling, a 4,096-token tile and the same 4,044-token retrieval prompt. Both versions returned `black`. The [baseline commit](https://github.com/hanchangha1127/doit/tree/8e477fc) and the optimized working tree were run back to back on the same host.

| Version | PP tok/s | Time to first token | Requested expert bytes | GPU slots per layer |
| --- | ---: | ---: | ---: | ---: |
| [Baseline 8e477fc](../reports/native-baseline-long.json) | 117.04 | 34.60 s | 12.28 GB | 261 |
| [Optimized](../reports/native-optimized-long.json) | **199.62** | **20.28 s** | **11.67 GB** | **284** |

Prompt processing improved by **1.70×** and time to first token fell by **41.4%**. The optimized path uses 16-route weight reuse in the packed HIP kernel, vectorized FP32 input loads, pinned routing indices, two device transfer banks with a separate HIP transfer stream, fused dense-expert activation, and the existing HIP four-tap convolution for Native GDP layers during long prompts. The automatic GPU expert budget increased from 23.56 GiB to 25.64 GiB while keeping the same host reserve. The runtime still reads each required expert once per tile; fewer records were requested because more layers were GPU-resident and host hits were served from RAM.

For decode, a 96-token English explanation prompt produced 50 target verification passes and 45 accepted MTP candidates in both versions. The [baseline decode run](../reports/native-baseline-decode.json) measured 7.55 tok/s and requested 2,517 expert records. The [optimized decode run](../reports/native-optimized-decode.json) measured 7.51 tok/s and requested 2,407 records. Decode now packs duplicate routes to the same expert into shared weight spans, which removes repeated expert reads across MTP verification tokens. Decode remains sensitive to storage latency and small-kernel launch overhead; the measured generation rate is effectively unchanged within run-to-run variation.

The Windows PDH GPU-engine counters stopped reporting nonzero values during later repeated measurements. Earlier runs of the optimized prefill path, while the counters were available, averaged 77–79% GPU activity with 26–28 of 39–41 samples at or above 80%, compared with 57.7% on the baseline NVMe run. Sustained 80% is therefore improved but not yet guaranteed. The Q3, Q2 and Q1 v2 sets also passed the four-case runtime smoke test with this engine; [Q3](../reports/nano-q3-v2-smoke-final.json), [Q2](../reports/nano-q2-v2-smoke-final.json) and [Q1](../reports/nano-q1-v2-smoke-final.json) now keep all 14,848 expert records across GPU and host memory on this 64 GiB APU.

### Decode optimization (2026-12-29)

The decode path was profiled separately from prompt processing. Each MTP3 verification pass still launches many small HIP kernels, and the original path spent about 20 ms per pass reading the BF16 output matrix three times for the draft head. Native layers also synchronized after each layer and rebuilt small host routing tensors, leaving GPU gaps between layers. The following changes were measured against the prior `be1b3b1` engine on the same machine, with 96-token English explanation prompts, MTP3, Thinking Off, greedy sampling and automatic expert slots:

- Fused three-stream residual reads and RMSNorm, residual writes (including shared plus routed expert addition), GDP preprocessing and gated normalization, and dense expert activation. The GDP `beta` and `decay` rows are folded into the existing QKV projection for Nano with no extra VRAM.
- Dedicated 32-weight-per-lane expert kernels for Native MXFP4 and Nano/Flash Q v2 records. Native uses `uint4` loads and a shuffle LUT; Q profiles use byte-aligned vector indices and a shared codebook. W1 writes BF16 hidden values directly and W2 scatters route outputs into the MoE reduction buffer. Direct banks pack duplicate routes on the GPU without a CPU round trip.
- Preallocated pinned metadata buffers, a separate transfer stream and per-layer completion events. Native decode starts the route D2H copy immediately after routing and overlaps the CPU cache schedule with the remaining projection and attention work. RAM victim-cache hits and evictions run on background threads, and Windows expert reads use `FILE_FLAG_RANDOM_ACCESS` with six reader threads.
- When free memory permits and Vision is off, Nano builds a 428 MB INT4 group-64 draft LM head after expert preload. It scans with 128-bit loads, keeps the top 32 candidates, and reranks them with the exact BF16 output matrix. The target model's BF16 logits and verification remain unchanged, so speculative decoding stays lossless.

| Profile / turn | Prior `be1b3b1` | Optimized | Ratio |
| --- | ---: | ---: | ---: |
| Native MXFP4, first turn, internal NVMe | 7.54 / 7.93 (mean **7.74**) tok/s | 10.84 / 10.75 (mean **10.80**) tok/s | **1.40×** |
| Native MXFP4, second turn, internal NVMe | 10.76 / 10.39 (mean **10.58**) tok/s | 16.70 / 16.79 (mean **16.75**) tok/s | **1.58×** |
| Nano Q3 v2, F: drive, first / second turn | 14.94 / 15.53 tok/s | **22.80 / 22.11** tok/s | **1.53× / 1.42×** |
| Nano Q1 v2, F: drive, first / second turn | 18.62 / 18.62 tok/s | **27.25 / 27.59** tok/s | **1.46× / 1.48×** |

The runs were alternated between a temporary `be1b3b1` worktree and the optimized tree. They are engineering observations on this machine, not isolated component timings. The single formal Native decode report ([native-decode-opt.json](../reports/native-decode-opt.json)) measured **11.08 tok/s**, TTFT 1.61 s, 2.57 s host wait, 45 of 149 draft candidates accepted, and an answer identical to the baseline. The long retrieval report ([native-decode-opt-long.json](../reports/native-decode-opt-long.json)) returned `black` with **209.67 PP tok/s** and **19.30 s TTFT**, a 5.0% improvement over the 199.62 tok/s run. Mean prefill GPU activity was 76.4% with 24 of 36 samples at or above 80%.

The Q3, Q2 and Q1 v2 four-case smoke suites all passed (12/12), including MTP draft KV storage at 16, 8 and 4 bits. An earlier run of the Python code case reached 36.35, 40.07 and 45.39 TG tok/s for Q3, Q2 and Q1. A post-review rerun again passed 12/12; its reports ([Q3](../reports/nano-q3-decode-opt.json), [Q2](../reports/nano-q2-decode-opt.json), [Q1](../reports/nano-q1-decode-opt.json)) measured 21.12, 29.06 and 38.99 tok/s on that case, showing that F-drive and cache state still move absolute TG values. Flash Native and Flash Q3 also passed two greedy MTP3 prompts after the shared-kernel changes; see the [Native](../reports/flash-native-decode-opt-smoke.json) and [Q3](../reports/flash-q3-v2-decode-opt-smoke.json) reports. Flash remains storage-bound on the external F: drive.

Verification after review: 57 unit tests passed, `validate_gpu.py` passed, and [validate_decode_gpu.py](../validate_decode_gpu.py) checked the new fused kernels, GDP preprocessing and gating, INT4 draft scan with BF16 rerank, and Native/Q3/Q2/Q1 expert paths at M=1 and M=4. The review also fixed a small-cache staging race in the synchronous eviction branch where a warm host block could be reused before its pool copy finished.

Rejected experiments: prefetching the next layer from an approximate router hurt both cold and warm Native decode because of mispredictions and extra NVMe contention; Windows `FILE_FLAG_NO_BUFFERING` was slower than `FILE_FLAG_RANDOM_ACCESS`; and a custom Wave32 BF16 GEMV was unnecessary because the existing BF16 projections already saturated memory bandwidth on the tested matrices.

### Flash decode optimization (2026-12-29)

Flash decode was profiled separately on the same Radeon 8060S with the model on the external F: USB SSD. The link reported about 1.00 GB/s physical bandwidth, and 85% of decode time was host wait. A Flash pass must stream hundreds of nonresident main experts because the 31 GB core, 5.99 GB pinned MTP experts and 1.29 GB Q3 scale stream leave limited GPU slots for the 129–221 GB expert set.

The engine changes target that storage path while preserving all ten selected experts and the exact target distribution:

- Flash auto mode keeps the OS file/standby cache as its host tier instead of duplicating records in a private `mmap(-1)` cache. Startup sorts the hottest non-GPU records by file offset and reads them through the existing staging ring to warm the OS cache. This raised observed system-available memory from about 4.7 GiB to 7.4–10.1 GiB in the calibrated runs. A 2-hit plus ghost admission policy remains for explicit host-RAM limits and tests.
- Flash decode uses a dedicated flat-buffer transfer path with asynchronous route D2H, one metadata slab, double-buffered GPU scratch and the 32-weight-per-lane MXFP4/Q v2 expert kernels. Cold reads are drained in batches of four while work remains, then one at a time for the final experts so GPU work overlaps the last SSD reads. RAM memmoves use a separate two-thread copy pool.
- Nano's fused expert kernels are shared with Flash through `moe_decode_part` and `moe_reduce_norm`. Flash Q3/Native expert microbenchmarks improved from 3.79 to 1.89 ms (2.00×) and 2.68 to 1.64 ms (1.63×), respectively.
- Flash MTP uses a confidence gate only for drafting. It computes the draft top-1 probability with the normal masked vocabulary, and skips a candidate when its probability is below 0.45 or the cumulative probability is below 0.35. The target model still verifies every accepted proposal with its original BF16 logits and sampling distribution, so the change is lossless and only removes low-value speculative SSD reads.

Alternating runs against temporary worktrees of the prior commits measured:

| Profile / condition | Prior | Optimized | Ratio | MTP accepted / drafted |
| --- | ---: | ---: | ---: | --- |
| Flash Q1 v2, 32 tokens, turn 1, vs `be1b3b1` | 0.883 tok/s | **1.428 tok/s** | **1.62×** | 54% → **90%** |
| Flash Q1 v2, 32 tokens, turn 2, vs `be1b3b1` | 0.941 tok/s | **1.508 tok/s** | **1.60×** | 54% → **90%** |
| Flash Q3 v2, 32 tokens, Steam turn 1, vs `be1b3b1` | 0.655 tok/s | **0.860 tok/s** | **1.31×** | 47% → **79%** |
| Flash Q3 v2, 32 tokens, Steam turn 2, vs `be1b3b1` | 0.697 tok/s | **0.851 tok/s** | **1.22×** | 47% → **79%** |
| Flash Q3 v2, 32 tokens, bicycle explanation, vs `7ecec33` | 0.670 tok/s | **1.020 tok/s** | **1.52×** | 49% → **90%** |
| Flash Q3 v2, 32 tokens, Python code, vs `7ecec33` | 0.996 tok/s | **1.083 tok/s** | **1.09×** | 96% → **100%** |
| Flash Native MXFP4, 16 tokens, bicycle explanation, vs `7ecec33` | 0.313 tok/s | **0.454 tok/s** | **1.45×** | 50% → **73%** |

These are short deterministic generation checks on an external USB SSD, not long-context quality measurements. Absolute speed still depends on available host memory and whether the OS cache is warm. During review, a Flash Q3 smoke run under a lower-memory host state kept 176 draft experts on GPU and streamed all main experts; it still returned `4` and `Paris` with MTP3 ([report](../reports/flash-q3-v2-stream-opt-smoke.json)). A Nano Q1 four-case smoke also passed after the shared expert-kernel refactor ([report](../reports/nano-q1-stream-opt-smoke.json)).

The review added the dedicated copy pool and a lazy draft-width host buffer for quantized Flash when MTP is not fully GPU-resident. Verification after the change: 60 unit tests passed, `validate_gpu.py`, `validate_decode_gpu.py`, `validate_flash_gpu.py` and `tests.test_attention` passed. The [subsequent server-driven document check](../reports/pp-flash-runtime.json) passed all five cases.

## Cache replay

[Replay report](../reports/cache-replay.json). Five short synthetic requests covered arithmetic, Korean, Python, a repeated question and an image. The original route trace had 54,110 choices. At 128 entries per layer the LRU baseline requested 10,814 records. Frequency with a 0.98 decay per batch requested 9,518 records, about 12.0% fewer. Hits rose from 68.25% to 73.23%. In a separate live run both policies produced identical answers on these prompts. Fewer requested records did not guarantee lower total time.

For a fresh calibration, stop the normal server before running the offline benchmark. Use only non-private test inputs. The warm profile contains aggregate counts from the included five prompts. Keep it separate from runtime conversations.

```bash
python bench_nano.py /models/nano-dt --no-prefix --vision --policy lru --trace reports/routes.jsonl
python replay_cache.py reports/routes.jsonl --output reports/replay-local.json
```

`calibrate.py reports/routes.jsonl` replaces the local `doit_runtime/warm.json` histogram. This is optional. The normal server never writes an input trace.

## MTP3 and adaptive residency

The [held-out routing replay](../reports/cache-adaptive.json) used 21,130 synthetic routes to build a warm profile and evaluated 21,110 different routes. The new dispatcher checks the number of distinct experts in each bank for batches up to 120 routes. With an average of 261 records per bank, adaptive placement reduced simulated GPU record misses from 1,465 to 1,303. All 670 MTP choices in that evaluation were GPU hits. At 128 average slots it reduced misses by 2.67% under the recorded batching, but the one-tile simulation had slightly more misses. These are CPU simulations, not SSD counters. The public test suite supplies independent synthetic inputs. The benchmark report names the original fixed trace and digest. Raw local traces are not distributed.

[Three-depth verification measurements](../reports/mtp3.json) contain three 80-token greedy requests per case, first MTP3, then MTP1, then MTP3 again on the same server. In the final counting run MTP3 used 20 target passes for 79 generated tokens after the first. MTP1 used 40. Generation rates for that pair were 18.55 and 9.61 tok/s. The repeated code test was 9.14 and 7.36 tok/s and the repeated prose test was 7.88 and 6.30 tok/s. The requests ran sequentially with different cache contents, while the drive was also verifying Flash. The code samples produced different output hashes at depths 1 and 3. Changing the verification batch can change floating-point results. These measurements do not establish bit-identical generation or a universal speedup.

## KV and unload checks

On Radeon 8060S, the native HIP FlashAttention path was checked against a separate reference at each tested cache precision. The largest observed absolute difference over dense, indexed, gathered and split-K tests was 8.11e-6. This compares attention implementations using the same cached values. It does not measure the quality loss of quantizing the original K/V vectors.

An 80-token counting request with FP8 main K/V and BF16 draft K/V used 20 verification passes. The GPU served all 1,540 draft routes without MTP file reads. The associated dashboard screenshot is a short synthetic workload with predictable tokens. In a second unload test, approximately 33.56 GiB of PyTorch GPU allocations belonged to the worker. After unload the worker PID no longer existed, its OS GPU performance-counter records were gone and the HTTP process remained available. After transient host memory pressure, the RAM tier can now grow again as records leave GPU memory.

## Verification limits

- Four reconstructed safetensors files matched the pinned upstream digests. File correctness and inference parity are different tests.
- The grouped expert kernel was checked against a separate unpack-and-multiply calculation. The fused recurrent update was compared to a PyTorch loop.
- A synthetic index selection and gather reached 1,048,576 stored positions for one layer. A 4,044-token retrieval prompt was also tested end to end. No test here establishes 1M end-to-end speed, quality or memory fit.
- Main and MTP K/V pages independently support BF16, scaled FP8 and scaled FP4. The index keys retain BF16 precision. Below the sparse threshold it attends to all valid causal positions. At longer lengths the learned indexer selects up to 2,048 keys per query. More host memory is reclaimed from the cache as context grows.
- The Linux loader and shell launcher are provided for compatible ROCm systems. Hardware measurements in this document are from Windows only.
