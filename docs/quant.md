# Nano routed expert quantization

[Model downloads](download.md) · [Runtime setup](../agent.md) · [Native parent](https://huggingface.co/HCHs/NemoChonk-Nano-95B-A7B-Preview-DT-Native)

The three profiles target the 14,336 routed FFNs in the Nano decoder. They start from the same native checkpoint. The encoder only changes W1 and W2 in those experts. All 512 MTP experts retain their original MXFP4 weights and E8M0 scales. The Core and Vision files match the native SHA-256 digests, including shared experts, routing weights, MTP projections, tokenizer, encoder and adapter. Vision starts off. These are lossy weight conversions. Keep Native for lossless restoration.

| Profile | Index bits | Weights per palette | Bits per main weight including selectors and scales | Main record bytes | Complete set, GB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q3 | 3 | 16 | 3.50 | 2,752,512 | 54.88 |
| Q2 | 2 | 8 | 2.75 | 2,162,688 | 46.42 |
| Q1 | 1 | 4 | 2.625 | 2,064,384 | 45.01 |
| Native | 4 | — | 4.25 | 3,342,336 | 63.33 |

The last column includes all three files in decimal GB. Smaller indices discard more information. For quality-sensitive work compare answers on your prompts with Native. The smoke checks below exercise short responses.

## Download profiles

| Model | Download | Checksums | API ID |
| --- | --- | --- | --- |
| [Q3](https://huggingface.co/HCHs/NemoChonk-Nano-95B-A7B-Preview-DT-Q3) | [Files](https://huggingface.co/HCHs/NemoChonk-Nano-95B-A7B-Preview-DT-Q3/tree/main) | [SHA-256](../reports/nano-q3.json) | `doit-nano-q3` |
| [Q2](https://huggingface.co/HCHs/NemoChonk-Nano-95B-A7B-Preview-DT-Q2) | [Files](https://huggingface.co/HCHs/NemoChonk-Nano-95B-A7B-Preview-DT-Q2/tree/main) | [SHA-256](../reports/nano-q2.json) | `doit-nano-q2` |
| [Q1](https://huggingface.co/HCHs/NemoChonk-Nano-95B-A7B-Preview-DT-Q1) | [Files](https://huggingface.co/HCHs/NemoChonk-Nano-95B-A7B-Preview-DT-Q1/tree/main) | [SHA-256](../reports/nano-q1.json) | `doit-nano-q1` |

Download one set from the project root with the Hugging Face CLI. For Q3, run

```bash
hf download HCHs/NemoChonk-Nano-95B-A7B-Preview-DT-Q3 --local-dir ../NemoChonk-Nano-95B-A7B-Preview-DT-Q3
```

## Local checks

On a Windows Radeon 8060S each profile passed the same four short greedy chat tests with MTP3. They covered a Korean city name, addition, an English city name and a Python function. The draft cache was switched through 16, 8, 4 and back to 16 bits. The Q1 design was revised after two earlier attempts failed these prompts, so treat this as a regression test.

The [next-token comparison](../reports/nano-quant-quality.json) uses the same 219 positions of a short English, Korean, math and Python passage. Each position receives the real preceding tokens. Agreement counts matches with Native's highest-scoring token. Perplexity is measured against the passage. Lower KL means a closer distribution to Native. This small, synthetic input cannot establish a general quality ranking.

| Profile | Agreement with Native | Perplexity | Mean KL from Native, nats |
| --- | ---: | ---: | ---: |
| Native | 100% | 5.9175 | 0 |
| Q3 | 91.32% | 6.0085 | 0.02437 |
| Q2 | 84.47% | 6.5406 | 0.13048 |
| Q1 | 83.11% | 6.5287 | 0.13563 |

To reproduce the comparison with all four sets installed in their default locations, run `python bench_quant.py --report comparison.json`. This uses BF16 main KV, HIP FlashAttention and no speculative decoding.

## Run locally

Place all three files for a single profile in the same directory. Use separate folders for different profiles because their filenames are identical. Install the ROCm dependencies in the [setup guide](../agent.md) first. For a Q3 installation, run the commands below from the source tree. Change both the directory suffix and the number for Q2 or Q1.

```bash
python verify_quant.py --bits 3 --model-dir ../NemoChonk-Nano-95B-A7B-Preview-DT-Q3
python server.py --model-dir ../NemoChonk-Nano-95B-A7B-Preview-DT-Q3 --model doit-nano-q3
```

The server discovers sibling folders ending in `-DT-Native`, `-DT-Q3`, `-DT-Q2` and `-DT-Q1`. Select a model in Chat or Monitor. Use its active ID from `/v1/models` in API calls. Changing models releases the previous worker.

## MTP cache

The main and draft KV formats are runtime settings. Both default to BF16. Choose them independently in Settings, or send a partial JSON update to `POST /api/settings`.

```json
{"mtp":true,"mtp_depth":3,"kv_bits":8,"mtp_kv_bits":4}
```

Each KV field accepts 16 (BF16), 8 (FP8 E4M3FN) or 4 (FP4 E2M1). The packed formats use BF16 scales per 32 components. One draft K/V row takes 1,024, 544 or 288 bytes, excluding the separate attention index. Switching formats invalidates incompatible cache entries. The setting never rewrites a weight file.

## Build from Native

The encoder requires the ROCm runtime. For all three sets allow another 147 GB of free space plus temporary headroom. The default destination is the parent of the source checkout. Each run refuses to overwrite an existing directory. Example for one profile with the default Native installation:

```bash
python quantize_nano.py --bits 3
python verify_quant.py --bits 3 --compare-native ../NemoChonk-Nano-95B-A7B-Preview-DT-Native
python validate_quant.py
python smoke_quant.py --bits 3
```

Use `--bits 3 2 1` to read Native once for all three conversions. Each output receives independent copies of Core and Vision. The verifier checks the header, directory, every record, entire payload, complete file digests and release manifest. The optional native argument compares every draft record digest with the original directory. The GPU validator checks a sample of the encoder against an independent minimum-error calculation and tests grouped prefill and decode against a CPU reconstruction. The smoke test checks short greedy answers with MTP3, exercising actual draft cache shapes in all three formats.

## DT layout

The [native](format.md) format stays unchanged. The Q expert file uses its own profile `nano-qN-v1` and codec `10 + N`. Its header stride describes a main record. Starting at 1 MiB, 14,336 main records precede the 512 native draft records. The latter use codec 2 and stride 3,342,336. Main records start on 64 KiB boundaries for Q3 and Q2 and on 32 KiB boundaries for Q1. The draft segment always starts on a 64 KiB boundary. The binary directory gives absolute offsets, lengths, codecs and digests.

Each main record stores W1 (4,096 × 768) followed by W2 (768 × 4,096). Each projection stores three contiguous byte streams in row-major order.

1. Weight indices packed low bits first, crossing byte boundaries for Q3. Q1 stores the sign of each weight here.
2. Q3 and Q2 use four-bit selectors, low nibble first, to choose one of 16 palettes per 16 or 8 weights respectively. Q1 uses a shared bit per eight weights to select one of two tables. Within that table, each group of four weights uses a five-bit selector for one of 32 four-element magnitude vectors. The low nibbles come first, followed by the fifth bits and finally the shared table bits, all in little-endian order.
3. Original E8M0 scales, one per 32 weights.

The FP32 palettes live in the JSON directory. The loader checks them against [the fixed table](../doit_dt/nano_books.json). The offline [palette trainer](../train_codebooks.py) uses a deterministic sample from both projections across all routed layers and fits mirrored palettes for Q3 and Q2. For Q1 it clusters four adjacent absolute values, then alternates between selecting a table per pair of groups and fitting the vectors. Each sign is preserved. The encoder minimizes the sum of squared errors for each group over those palettes. The HIP kernel reconstructs each lane's eight weights in registers and applies the scale during the dot product. GPU banks, host records and SSD transfers keep the packed representation. The MTP bank uses the native kernel.
