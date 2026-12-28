# Download NemoChonk Nano for doit

Looking for **Flash**? See the [Flash format, download and verification guide](flash.md).

[Back to README](../README.md) · [Setup guide](../agent.md) · [Original files on Hugging Face](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/001e8a39c5a0559a4da5683056bcc5547f0a2a18)

The supported source is Mistral's public Nano preview. Check the [license](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md) before using the model. The repository contains the converter, tokenizer integration and runtime. Weights are fetched separately from the official revision.

See [Nano Q3, Q2 and Q1](quant.md) for smaller routed experts, installation and verification. The commands below use the native files.

## Preconverted Nano

[Download all three files on Hugging Face](https://huggingface.co/HCHs/NemoChonk-Nano-95B-A7B-Preview-DT-Native/tree/main) or use the official Hugging Face CLI from the project root.

```bash
hf download HCHs/NemoChonk-Nano-95B-A7B-Preview-DT-Native --local-dir ../NemoChonk-Nano-95B-A7B-Preview-DT-Native
python -m doit_dt verify
```

## Convert from the original

Run this from the repository root using Python 3.12. It downloads the pinned source, verifies each file, converts local DT files, and rechecks the original hashes by reconstruction.

```bash
python -m doit_dt prepare
```

If you already have the matching source files, skip the network step with `python -m doit_dt pack`. Use `python -m doit_dt download` to fetch only the original. For non-default paths, see [custom paths](../agent.md#3-download-and-convert).

## Files and disk space

| Folder or file | Bytes |
| --- | ---: |
| Original, ten files | 63,329,304,222 |
| `nano-core.dt` | 10,365,960,192 |
| `nano-experts.dt` | 49,628,053,504 |
| `nano-vision.dt` | 3,340,304,384 |
| **DT total** | **63,334,318,080** |

Default source and destination are siblings of the project directory.

```text
parent/
  doit/
  NemoChonk-Nano-95B-A7B-Preview/
  NemoChonk-Nano-95B-A7B-Preview-DT-Native/
    nano-core.dt
    nano-experts.dt
    nano-vision.dt
```

The [source manifest](../doit_dt/nano_source.json) records all ten paths and their published digests. The [conversion report](../reports/nano-native.json) records the resulting files' SHA-256 checksums. Never rename an unrelated weight file to `.dt`.

## Verify without running the engine

```bash
python -m doit_dt inspect
python -m doit_dt verify
```

Inspection checks headers and directories. Verification also reads every payload byte and validates all four reconstructed safetensors streams. Keep the original until verification succeeds.
