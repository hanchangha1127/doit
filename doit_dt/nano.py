"""Manifest and layout rules pinned to the official Nano preview revision."""

import hashlib
import json
import re
import struct
from pathlib import Path

from .format import (
    AUX,
    BASE,
    COMPONENTS,
    DATA,
    FILES,
    GRANULARITY,
    INDEX,
    PAGE,
    SHARDS,
    SLOTS,
    STRIDE,
    TENSOR_COUNT,
    align,
    expert_names,
    require,
    tensor_size,
)

VISION = ("vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "vision_language_adapter.")
TEXT = ("layers.", "tok_embeddings.", "norm.", "output.", "wide_residual_readout.")


def check_asset(name, data):
    src = FILES[name]
    require(len(data) == src["size"], f"Wrong length: {name}")
    if "lfs" in src:
        actual = hashlib.sha256(data).hexdigest()
        expected = src["lfs"]["sha256"]
    else:
        actual = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        expected = src["blobId"]
    require(actual == expected, f"File differs from pinned revision: {name}")


def parse_resources(resources):
    require(set(resources) == set(AUX) | {n + ".header" for n in SHARDS}, "Unexpected asset list")
    for name in AUX:
        check_asset(name, resources[name])
    config = json.loads(resources["params.json"])
    require(
        config["moe"]["num_experts"] == 512
        and config["moe"]["num_experts_per_tok"] == 10
        and config["converted"]["PackMxfp4RoutedExperts"],
        "Wrong expert format",
    )
    index = json.loads(resources[INDEX])
    weights = {}
    total = 0
    for name in SHARDS:
        prefix = resources[name + ".header"]
        require(
            8 <= len(prefix) <= 16 * 1024 * 1024
            and struct.unpack_from("<Q", prefix)[0] == len(prefix) - 8,
            f"{name}: invalid header length",
        )
        entries = json.loads(prefix[8:])
        entries.pop("__metadata__", None)
        pos = 0
        for key, item in sorted(entries.items(), key=lambda v: v[1]["data_offsets"][0]):
            a, b = item["data_offsets"]
            size = tensor_size(item["dtype"], item["shape"])
            require(
                type(a) is int and type(b) is int and pos == a and b - a == size,
                f"Discontinuous or malformed tensor: {key}",
            )
            require(key not in weights and index["weight_map"].get(key) == name, f"Bad index: {key}")
            weights[key] = (name, a + len(prefix), size, item["dtype"], item["shape"])
            pos = b
        require(pos + len(prefix) == FILES[name]["size"], f"{name}: inconsistent payload size")
        total += pos
    require(
        total == index["metadata"]["total_size"]
        and len(weights) == len(index["weight_map"]) == TENSOR_COUNT,
        "Unexpected tensor count or size",
    )
    return weights


def source(path: Path):
    resources = {}
    for name, info in FILES.items():
        file = path / name
        require(file.stat().st_size == info["size"], f"Unexpected size of {file}")
        if name in AUX:
            resources[name] = file.read_bytes()
        else:
            with file.open("rb") as fp:
                size = fp.read(8)
                n = struct.unpack("<Q", size)[0]
                require(0 < n < 16 * 1024 * 1024, f"Invalid safetensors header: {file}")
                resources[name + ".header"] = size + fp.read(n)
    return resources, parse_resources(resources)


def expert_spans(weights):
    """Return contiguous runs per expert in logical order, even across shard boundaries."""
    spans = []
    for slot in range(SLOTS):
        keys = expert_names(slot)
        runs = []
        offset = 0
        for key, (_, shape, rel) in zip(keys, COMPONENTS):
            name, start, n, dtype, stored_shape = weights[key]
            require(
                (n, dtype, stored_shape, offset) == (tensor_size("U8", shape), "U8", shape, rel),
                f"Unsupported expert tensor layout: {key}",
            )
            if runs and runs[-1][0] == name and runs[-1][1] + runs[-1][2] == start:
                runs[-1][2] += n
            else:
                runs.append([name, start, n, offset])
            offset += n
        require(offset == STRIDE, "Bad expert record size")
        spans.append(runs)
    require(sum(".experts." in k for k in weights) == SLOTS * 4, "Unmapped routed experts")
    return spans


def region_of(key):
    if ".experts." in key:
        return "experts"
    if key.startswith(VISION):
        return "vision"
    if key.startswith("mtp"):
        return "mtp"
    if key.startswith(TEXT):
        return "text"
    raise ValueError("Unknown tensor family: " + key)


def ordering(key):
    # Sort numerically across layers. Pair qscale_weight with its projection.
    layer = re.match(r"layers\.(\d+)\.(.*)", key)
    if layer:
        seq, sub = int(layer[1]), layer[2]
    elif key.startswith("tok_embeddings."):
        seq, sub = -1, key
    else:
        seq, sub = 1000, key
    base = sub.removesuffix(".qscale_weight").removesuffix(".weight")
    numeric = re.sub(r"\d+", lambda m: m[0].zfill(8), base)
    return (seq, numeric, key.endswith(".qscale_weight"), key)


def plain_plan(part, weights, resources):
    regions = ["text", "mtp", "assets"] if part == "core" else ["vision"]
    meta = dict(BASE, part=part, layout="tensor-native-aligned", tensors={}, assets={}, regions={})
    cursor = DATA
    for region in regions:
        start = cursor
        if region == "assets":
            for name in sorted(resources):
                size = len(resources[name])
                meta["assets"][name] = {"offset": cursor, "nbytes": size}
                cursor = align(cursor + size, PAGE)
        else:
            keys = sorted((k for k in weights if region_of(k) == region), key=ordering)
            for key in keys:
                _, _, size, dtype, shape = weights[key]
                meta["tensors"][key] = dict(
                    region=region, dtype=dtype, shape=shape, offset=cursor, nbytes=size
                )
                cursor = align(cursor + size, PAGE)
        cursor = align(cursor, GRANULARITY)
        meta["regions"][region] = dict(offset=start, nbytes=cursor - start)
    return meta, cursor
