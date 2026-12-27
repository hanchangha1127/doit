# Mistral 5 Flash · DT Native

[Model repository](https://huggingface.co/HCHs/NemoChonk-Flash-422B-A24B-Preview-DT-Native) · [Conversion report](../reports/flash-native.json) · [Original weights and license](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/tree/5941d164b2d55751022d52304750b9878eafac29)

The runtime supports an experimental Flash text path. A fresh process reads the Flash profile, selects the 40-head GDP and 32-head MQA kernels, and uses the model's logit-space router bias. It maps input embeddings by token, prioritizes MTP on GPU and streams nonresident main experts from the SSD.

## Memory and speed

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
