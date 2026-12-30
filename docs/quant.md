# Nano routed expert quantization (v2)

[Model downloads](download.md) · [Runtime setup](../agent.md) · [Native parent](https://huggingface.co/HCHs/NemoChonk-Nano-95B-A7B-Preview-DT-Native)

The three profiles target the 14,336 routed FFNs in the Nano decoder. They start from the same Native checkpoint. Only W1 and W2 of the main routed experts are requantized. All 512 MTP experts retain their original MXFP4 values and E8M0 scales. Core and Vision are byte-identical to Native, including shared experts, routing weights, MTP common weights, tokenizer, encoder and adapter. Vision starts off. These are lossy conversions. Keep Native for lossless recovery.

## Release profiles

| Profile | W1 vector bits | W2 vector bits | Effective bits per main weight | Main record bytes | Complete set, GB | Reduction from v1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q3 | 8 | 4 | 2.597 | 2,039,808 | 44.698 | 10.181 GB (18.55%) |
| Q2 | 7 | 3 | 2.347 | 1,843,200 | 41.879 | 4.544 GB (9.79%) |
| Q1 | 6 | 2 | 2.097 | 1,646,592 | 39.061 | 5.953 GB (13.22%) |
| Native | — | — | 4.25 | 3,342,336 | 63.334 | — |

The last two columns include all three files in decimal GB. Effective bits include the sign, vector selectors and compressed scale stream, and exclude the one-time binary directory and escape stream amortized over the whole set. The complete sets occupy about 125.6 GB together, or about 150.4 GB for all three plus Native.

Each weight is stored as one sign bit and a four-element magnitude vector. The W1 magnitude vectors use 8, 7 or 6 selector bits and W2 uses 4, 3 or 2 selector bits, respectively. Thus the bit budget is weighted toward W1 because activation sensitivity measurements showed that W1 quantization errors propagate more strongly through the nonlinear activation and W2. The two projections together still use the same compact record size within each profile.

## Sensitivity analysis and allocation

A Native calibration pass recorded 2,102 tokens across English and Korean prose, math, Python/JavaScript, SQL, system notes and multilingual text. It observed 588,560 routed token-expert paths and activated 13,224 of 14,336 main experts. For every path we recorded the routing weight, the down-projected latent input, the W1 activation output and its local derivative. The sensitivity score combined scale-squared weight error with those measured activation and derivative energies. W1 and W2 were then evaluated separately instead of assuming that equal parameter counts imply equal output impact.

The bit split was selected by actual model measurements rather than weight MSE alone. At the same 44.70 GB Q3 record size, the following layouts were measured on the 219-position mixed diagnostic below:

| Q3 layout (W1, W2) | Next-token agreement with Native | Mean KL, nats | Mean NLL |
| --- | ---: | ---: | ---: |
| (11, 1) | 81.74% | 0.17947 | 1.97298 |
| (10, 2) | 84.02% | 0.11920 | 1.93850 |
| (9, 3) | 87.67% | 0.08806 | 1.89228 |
| **(8, 4)** | **87.67%** | **0.07204** | **1.84135** |
| (7, 5) | 84.93% | 0.09182 | 1.81489 |
| (6, 6) | 83.11% | 0.12948 | 1.86843 |

This showed that the initial extreme W1-heavy allocation was suboptimal; shifting two bits from W1 to W2 substantially improved the output distribution. The same grid principle chose (7, 3) for Q2 at 41.88 GB over (6, 4), and (6, 2) for Q1 at 39.06 GB over (5, 3). A per-layer split driven by the noisier per-layer sensitivity estimates was also built for Q3; it scored 83.56% agreement and KL 0.08803 at the same size, so the uniform (8, 4) layout is the released version.

The [mixed diagnostic](../reports/nano-quant-quality-v2.json) is 219 positions from an English/Korean/math/Python passage that was also part of the calibration text. The [held-out diagnostic](../reports/nano-quant-heldout-v2.json) is a separate 346-position passage covering history, Korean prose, probability and interval merging, not used in calibration or layout selection. Both pass the real preceding tokens through each model. Agreement counts matches with Native's highest-scoring next token. Perplexity is measured against the passage and lower KL means a closer distribution to Native.

| Profile | Mixed agreement | Mixed perplexity | Mixed KL | Held-out agreement | Held-out perplexity | Held-out KL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native | 100% | 5.9175 | 0 | 100% | 4.3322 | 0 |
| **Q3** | **87.67%** | **6.3051** | **0.07204** | **85.84%** | **4.5171** | **0.07212** |
| **Q2** | **84.93%** | **6.5108** | **0.12653** | **86.42%** | **4.6975** | **0.11462** |
| **Q1** | **76.71%** | **7.2614** | **0.21904** | **80.35%** | **4.8987** | **0.19689** |

Q2 now matches or slightly exceeds the old Q2 v1 quality on these diagnostics while using 4.54 GB less disk. Q3 is larger in quality margin and remains the recommended default. Q1 is the most aggressive profile and gives up more quality; compare on your own prompts if that matters.

## Download profiles

| Model | Download | Checksums | API ID |
| --- | --- | --- | --- |
| [Q3](https://huggingface.co/HCHs/NemoChonk-Nano-95B-A7B-Preview-DT-Q3) | [Files](https://huggingface.co/HCHs/NemoChonk-Nano-95B-A7B-Preview-DT-Q3/tree/main) | [SHA-256](../reports/nano-q3-v2.json) | `doit-nano-q3` |
| [Q2](https://huggingface.co/HCHs/NemoChonk-Nano-95B-A7B-Preview-DT-Q2) | [Files](https://huggingface.co/HCHs/NemoChonk-Nano-95B-A7B-Preview-DT-Q2/tree/main) | [SHA-256](../reports/nano-q2-v2.json) | `doit-nano-q2` |
| [Q1](https://huggingface.co/HCHs/NemoChonk-Nano-95B-A7B-Preview-DT-Q1) | [Files](https://huggingface.co/HCHs/NemoChonk-Nano-95B-A7B-Preview-DT-Q1/tree/main) | [SHA-256](../reports/nano-q1-v2.json) | `doit-nano-q1` |

Download one set from the project root with the Hugging Face CLI:

```bash
hf download HCHs/NemoChonk-Nano-95B-A7B-Preview-DT-Q3 --local-dir ../NemoChonk-Nano-95B-A7B-Preview-DT-Q3
```

## Run locally

Place all three files for one profile in one directory. Use separate directories for different profiles because filenames are identical. Install the ROCm dependencies in the [setup guide](../agent.md) first. For Q3 run:

```bash
python verify_quant.py --bits 3 --model-dir ../NemoChonk-Nano-95B-A7B-Preview-DT-Q3
python server.py --model-dir ../NemoChonk-Nano-95B-A7B-Preview-DT-Q3 --model doit-nano-q3
```

The server discovers sibling folders ending in `-DT-Native`, `-DT-Q3`, `-DT-Q2` and `-DT-Q1`. The `--model` flag only preselects a profile. Confirm **Load model** in Chat or Monitor. Use its active ID from `/v1/models` in API calls. Changing models releases the previous worker. All three v2 profiles pass the same four short greedy chat checks with MTP3, including switching the draft KV cache through 16, 8, 4 and back to 16 bits. The checks cover a Korean city name, addition, an English city name and a Python function.

## MTP cache

Main and draft KV formats are runtime settings. Both default to BF16. Choose them independently in Settings, or send a partial update to `POST /api/settings`.

```json
{"mtp":true,"mtp_depth":3,"kv_bits":8,"mtp_kv_bits":4}
```

Each KV field accepts 16 (BF16), 8 (FP8 E4M3FN) or 4 (FP4 E2M1). The packed formats use BF16 scales per 32 components. One draft K/V row takes 1,024, 544 or 288 bytes, excluding the separate attention index. Switching formats invalidates incompatible cache entries. The setting never rewrites a weight file.

## Build from Native

The encoder requires the ROCm runtime. For all three sets allow about 150 GB of free space plus temporary headroom. Each run refuses to overwrite an existing directory. Example:

```bash
python -m pip install -r requirements.txt
python train_pq.py --bits 0 1 2 3 4 5 6 7 8 9 10 11
python compact_nano.py --bits 3 --layout 8 4 --dest ../NemoChonk-Nano-95B-A7B-Preview-DT-Q3
python verify_quant.py --bits 3 --compare-native ../NemoChonk-Nano-95B-A7B-Preview-DT-Native --write-report reports/nano-q3-v2.json
python validate_pq.py --folder ../NemoChonk-Nano-95B-A7B-Preview-DT-Q3 --bits 3
python smoke_quant.py --bits 3
```

`build_pq_multi.py --build 3 8,4 DEST --build 2 7,3 DEST --build 1 6,2 DEST` encodes several sets from one read of Native. `calibrate_quant.py` and `sensitivity_energy.py` reproduce the activation measurements. `train_pq_sens.py` optionally fits sensitivity-weighted books; held-out sensitivity-weighted error was within about 2.7% of the scale-weighted books, so the released files use the scale-weighted books from `train_pq.py` for reproducible coverage. The verifier checks the header, directory, every record digest, payload hash, escape stream, Core and Vision SHA-256, and compares all 512 draft records against Native.

## DT v2 layout

The [Native](format.md) format stays unchanged. A v2 expert file uses profile `nano-qN-v2`, codec `20 + N`, and the same 1 MiB prefix and 64-byte binary directory as v1. Starting at 1 MiB, 14,336 main records precede the 512 native draft records. Main record stride is 2,039,808 bytes for Q3, 1,843,200 for Q2 and 1,646,592 for Q1. Draft records retain codec 2 and stride 3,342,336. The directory gives absolute offsets, lengths, codecs and per-record SHA-256.

Each main record stores W1 then W2. For a projection with `b` selector bits, the half record is:

| Part | Bytes | Contents |
| --- | ---: | --- |
| signs | 393,216 | One sign bit per weight, little bit order |
| indices | `b × 98,304` | Two `b`-bit vector IDs per eight weights, packed low bits first |
| scale codes | 24,576 | Two-bit codes per 32-weight block |
| scale cursors | 12,288 | One little-endian uint32 cursor per 32 scale codes |

The first 512 groups (W1) use 8-bit IDs and the second 512 groups (W2) use 4-bit IDs for Q3; Q2 uses 7 and 3 bits, Q1 uses 6 and 2 bits. Every ID selects one four-component magnitude vector from the profile codebook embedded as base64 float16 in the JSON metadata and verified by SHA-256. Signs are preserved independently. The four weights in a vector never cross a row boundary.

The 98,304 native E8M0 scale bytes per projection are compressed into 2-bit codes for exponents 119, 120 and 121; code 3 selects a verbatim exception. Each 32-scale block stores the global starting index of its exceptions in the cursor table. Exceptions form one shared append-only stream of 36,404,842 bytes at the end of the file, protected by its own SHA-256. The decoder expands the original scales exactly. The HIP kernel reads packed records directly from GPU banks or pinned transfer buffers, reconstructs each lane's eight weights in registers and applies the scale during the dot product; no expanded weight buffer is written.

The MTP bank uses the native kernel. Core and Vision files are unchanged Native files. The legacy v1 reader remains supported for older local installations.

## Flash Q3, Q2 and Q1 v2

Flash uses the same sign-plus-dim4-vector format, bit allocations and compact scale stream as Nano v2. Only W1 and W2 of the 18,432 main routed experts are requantized. The 512 MTP experts, Core and Vision remain byte-identical to Flash Native. Flash W1 has shape 7168×1536 and W2 has shape 1536×7168, so a record is 3.5 times larger than the Nano record. The shared Nano sensitivity-guided dim4 books were evaluated on held-out Flash MXFP4 blocks and produced lower weighted error than books retrained on that Flash sample, so Flash embeds the same verified vector books.

| Flash profile | W1/W2 selector bits | Main record bytes | Effective bits per main weight | Experts file GB | Complete set GB |
| --- | --- | ---: | ---: | ---: | ---: |
| Native | MXFP4 | 11,698,176 | 4.250 | 221.612 | 258.315 |
| Q3 | 8 / 4 | 7,139,328 | 2.619 | 138.870 | 175.572 |
| Q2 | 7 / 3 | 6,451,200 | 2.369 | 126.186 | 162.889 |
| Q1 | 6 / 2 | 5,763,072 | 2.119 | 113.503 | 150.205 |

Flash has 36 routed layers and 18,944 total expert slots. Its E8M0 scale distribution contains more low exponents than Nano, so the same lossless two-bit scale codec produces a 1,286,281,782-byte exception stream shared at the end of each quantized experts file. The v2 header stores the measured exception count in metadata. Core and Vision are hard-linked locally from Native when built on the same F: volume and are uploaded as regular files to each public model repository.

Build and verify from Native on the F: drive:

```bash
python quantize_flash.py --bits 3 2 1
python verify_flash_quant.py --bits 3 --compare-native ../NemoChonk-Flash-422B-A24B-Preview-DT-Native --write-report reports/flash-q3-v2.json
python smoke_flash_quant.py --bits 3 --report reports/flash-q3-v2-smoke.json
```

The Flash API IDs are `doit-flash-q3`, `doit-flash-q2` and `doit-flash-q1`. Flash text inference remains experimental and is expected to stream substantial main-expert traffic on 64 GiB systems. Q reports: [Q3](../reports/flash-q3-v2.json), [Q2](../reports/flash-q2-v2.json), [Q1](../reports/flash-q1-v2.json).

On the 219-position mixed next-token diagnostic ([report](../reports/flash-quant-quality-v2.json)), agreement with Flash Native was **87.21%** for Q3 (mean KL 0.06791), **86.76%** for Q2 (0.10137) and **77.63%** for Q1 (0.24296). These are short synthetic checks and do not establish long-context or vision quality. Flash Q3/Q2/Q1 each passed two greedy runtime smoke prompts (`4` and `Paris`) with MTP3.
