# DT 1.0 · Nano native layout

The three containers are little-endian. Byte positions are absolute unless specified. The Python [format module](../doit_dt/format.py) defines the canonical values. All weights are read-only. The core file embeds the source revision, card, license, tokenizer, original shard headers and index.

## Common prefix

A 4,096-byte header begins with `<8sHHHH16s16sQQQQQQ32s32s` (160 bytes). The remaining header is reserved and zero-filled up to the last 32 bytes, which hold the SHA-256 of bytes 0 to 4,063.

| Offset | Description |
| ---: | --- |
| 0 | Eight-byte magic `DOITDT` and two NUL bytes |
| 8 | Major, minor, part, codec as four uint16 values |
| 16 | 16-byte model ID and 16-byte profile ID |
| 48 | Six uint64 fields for file bytes, JSON length, data offset, data bytes, count, stride |
| 96 | SHA-256 of the directory area, followed by SHA-256 of the payload |
| 4,096 | UTF-8 JSON metadata |
| 65,536 | Expert file only, 64-byte record descriptors |
| 1,048,576 | First payload byte, aligned to 64 KiB |

Core, experts and vision have part IDs 1, 2 and 3. Native tensor storage uses codec 1. Packed native MXFP4 uses codec 2. The loader rejects unknown IDs. [Nano Q1, Q2 and Q3 v2](quant.md) use expert codecs 23, 22 and 21, respectively (legacy v1 used 13, 12 and 11). The original native profile rejects those codecs.

## Core and vision

Each tensor has its original name, dtype and shape, an absolute offset, a length, a region and a SHA-256 checksum. Tensors begin on 4 KiB boundaries. Region boundaries are aligned to 64 KiB. Core stores 1,160 text tensors, 33 optional MTP tensors and a non-weight assets section. Shared experts, router parameters and latent projections stay in the core. Vision has 276 tensors, including the patch merger and projector.

## Experts

The directory includes 14,336 main and 512 MTP records. The main-layer array uses actual checkpoint IDs and has 28 entries. The first main prefix is `layers.5`. MTP records use `mtp_layers.0`. For a main expert, its slot equals the layer ordinal times 512 plus its expert ID. For an MTP expert the slot equals 14,336 plus its expert ID.

The file offset is `1,048,576 + slot × 3,342,336`. This stride is exactly 51 blocks of 64 KiB. Each descriptor uses `<QIHHHHIQ32s` for offset, length, layer, expert ID, MTP flag, codec, slot number, reserved field and SHA-256. Descriptors are outside the payload, so adjacent expert reads need no embedded header removal.

| Component | Relative offset | Length | Physical shape, U8 |
| --- | ---: | ---: | --- |
| W1 packed values | 0 | 1,572,864 | 4096 × 384 |
| W1 scale | 1,572,864 | 98,304 | 4096 × 24 |
| W2 packed values | 1,671,168 | 1,572,864 | 768 × 2048 |
| W2 scale | 3,244,032 | 98,304 | 768 × 128 |

The original E2M1 nibble pairs and group-of-32 scale bytes are unchanged. The GPU kernel processes low nibble first and reads the associated scale. Each expert can be read with one range request. The reader can also deduplicate and merge adjacent slots. The runtime uses buffered filesystem reads with a worker pool and pinned transfers. Host file cache hits count toward requested bytes.

## Integrity

The SHA-256 digests in the container detect accidental corruption. A byte-for-byte reconstruction is also compared against the separately pinned source manifest during verification. The original JSON headers are retained verbatim, including their original whitespace and padding. Verification is independent of whether the model can run on the current GPU.
