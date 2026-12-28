"""On-disk ABI for DT v1. All byte offsets and lengths are absolute unless noted."""

import hashlib
import json
import math
import struct
from pathlib import Path
from . import _variant

FLASH = _variant == "flash"
TENSOR_COUNT = 77432 if FLASH else 60861

KIB = 1024
MIB = KIB * KIB
HEADER_SIZE = 4096
PAGE = 4096
GRANULARITY = 65536
TABLE = 65536
DATA = 2 * MIB if FLASH else MIB
MAGIC = b"DOITDT\0\0"
HEADER = struct.Struct("<8sHHHH16s16sQQQQQQ32s32s")
RECORD = struct.Struct("<QIHHHHIQ32s")
PARTS = {"core": 1, "experts": 2, "vision": 3}
TENSOR_NATIVE, MXFP4_NATIVE = 1, 2
DTYPES = {"U8": 1, "BF16": 2, "F32": 4}
PER_LAYER = 512
# IDs are the checkpoint prefixes, not transformer block ordinals.
LAYERS = (
    5,
    7,
    9,
    12,
    14,
    16,
    18,
    21,
    23,
    25,
    27,
    30,
    32,
    34,
    36,
    39,
    41,
    43,
    45,
    48,
    50,
    52,
    54,
    57,
    59,
    61,
    64,
    66,
)
if FLASH:
    LAYERS = (
        5,
        7,
        9,
        12,
        14,
        16,
        19,
        21,
        23,
        26,
        28,
        30,
        33,
        35,
        37,
        40,
        42,
        44,
        47,
        49,
        51,
        53,
        56,
        58,
        60,
        63,
        65,
        67,
        70,
        72,
        74,
        77,
        79,
        81,
        84,
        86,
    )
ORDINAL = {v: i for i, v in enumerate(LAYERS)}
MAIN_SLOTS = len(LAYERS) * PER_LAYER
SLOTS = MAIN_SLOTS + PER_LAYER
STRIDE = 51 * GRANULARITY
COMPONENTS = (
    ("w1.weight", [4096, 384], 0),
    ("w1.weight_scale", [4096, 24], 1572864),
    ("w2.weight", [768, 2048], 1671168),
    ("w2.weight_scale", [768, 128], 3244032),
)
if FLASH:
    STRIDE = 11698176
    COMPONENTS = (
        ("w1.weight", [7168, 768], 0),
        ("w1.weight_scale", [7168, 48], 5505024),
        ("w2.weight", [1536, 3584], 5849088),
        ("w2.weight_scale", [1536, 224], 11354112),
    )
MANIFEST = json.loads(Path(__file__).with_name(_variant + "_source.json").read_bytes())
FILES = {f["rfilename"]: f for f in MANIFEST["siblings"]}
SHARDS = sorted(n for n in FILES if n.endswith(".safetensors"))
AUX = sorted(n for n in FILES if n not in SHARDS)
INDEX = "consolidated.safetensors.index.json"
PROFILE = _variant + "-native-v1"
BASE = {
    "repo": MANIFEST["id"],
    "revision": MANIFEST["sha"],
    "profile": PROFILE,
    "architecture": MANIFEST["id"].split("/")[-1].removesuffix("-Preview"),
    "format": "doit.dt/1.0",
}
MODEL = hashlib.sha256((BASE["repo"] + "@" + BASE["revision"]).encode()).digest()[:16]
BUILD = hashlib.sha256(MODEL + PROFILE.encode()).digest()[:16]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def align(n, boundary):
    return (n + boundary - 1) // boundary * boundary


def filename(part):
    return _variant + "-" + part + ".dt"


def tensor_size(dtype, shape):
    require(
        dtype in DTYPES
        and isinstance(shape, list)
        and len(shape) <= 8
        and all(type(i) is int and i > 0 for i in shape),
        "Invalid tensor spec",
    )
    return DTYPES[dtype] * math.prod(shape)


def slot_of(layer, expert, mtp=False):
    if type(layer) is not int or type(expert) is not int or not 0 <= expert < PER_LAYER:
        raise IndexError((layer, expert))
    if mtp:
        if layer != 0:
            raise IndexError("Only MTP layer 0 exists")
        return MAIN_SLOTS + expert
    if layer not in ORDINAL:
        raise IndexError(f"No routed experts at checkpoint layer {layer}")
    return ORDINAL[layer] * PER_LAYER + expert


def slot_info(slot):
    if not 0 <= slot < SLOTS:
        raise IndexError(slot)
    index, expert = divmod(slot, PER_LAYER)
    mtp = index == len(LAYERS)
    return (0 if mtp else LAYERS[index]), expert, mtp


def expert_names(slot):
    layer, expert, mtp = slot_info(slot)
    key = "mtp_layers" if mtp else "layers"
    return [f"{key}.{layer}.experts.{expert}.{name}" for name, _, _ in COMPONENTS]


def quant_profile(bits):
    require(not FLASH and type(bits) is int and bits in (1, 2, 3), "Expected Nano Q1, Q2 or Q3")
    return f"nano-q{bits}-v1"


def palettes(bits):
    quant_profile(bits)
    return json.loads(Path(__file__).with_name("nano_books.json").read_bytes())[str(bits)]


def record_bytes(bits=0):
    if not bits:
        return STRIDE
    quant_profile(bits)
    n = COMPONENTS[1][2] * 2
    return 2 * (n * bits // 8 + n // (4 << bits) + (3 * n // 64 if bits == 1 else 0) + n // 32)


def expert_offset(slot, bits=0):
    if not 0 <= slot < SLOTS:
        raise IndexError(slot)
    return DATA + min(slot, MAIN_SLOTS) * record_bytes(bits) + max(0, slot - MAIN_SLOTS) * STRIDE


def descriptor(slot, digest, bits=0):
    layer, expert, mtp = slot_info(slot)
    return RECORD.pack(
        expert_offset(slot, bits),
        STRIDE if mtp else record_bytes(bits),
        layer,
        expert,
        int(mtp),
        (10 + bits if bits and not mtp else MXFP4_NATIVE),
        slot,
        0,
        digest,
    )


def expert_meta(bits=0):
    if bits:
        base = expert_meta()
        n = COMPONENTS[1][2] * 2
        return dict(
            base,
            profile=quant_profile(bits),
            layout="nano-paired-sign-vector-mixed" if bits == 1 else "nano-palette-mixed",
            main_bits=bits,
            main_stride=record_bytes(bits),
            palette_group=2 << bits,
            palettes=palettes(bits),
            components=[
                dict(name=name, relative_offset=offset, nbytes=size)
                for half, key in enumerate(("w1", "w2"))
                for name, offset, size in (
                    (key + ".indices", half * record_bytes(bits) // 2, n * bits // 8),
                    (
                        key + ".palettes",
                        half * record_bytes(bits) // 2 + n * bits // 8,
                        n // (4 << bits) + (3 * n // 64 if bits == 1 else 0),
                    ),
                    (key + ".weight_scale", (half + 1) * record_bytes(bits) // 2 - n // 32, n // 32),
                )
            ],
            mtp_offset=expert_offset(MAIN_SLOTS, bits),
            mtp_components=base["components"],
            mtp_stride=STRIDE,
            mtp_layout=base["layout"],
        )
    return dict(
        BASE,
        part="experts",
        layout="mxfp4-raw-numeric",
        layers=list(LAYERS),
        experts_per_layer=PER_LAYER,
        main_slots=MAIN_SLOTS,
        mtp_slots=PER_LAYER,
        mtp_offset=expert_offset(MAIN_SLOTS),
        directory_offset=TABLE,
        directory_stride=RECORD.size,
        scale_group=32,
        matrix_order="source",
        components=[
            dict(name=k, dtype="U8", shape=s, relative_offset=o, nbytes=math.prod(s))
            for k, s, o in COMPONENTS
        ],
    )


def make_prefix(part, meta, file_size, count, data_digest, table=b"", bits=0):
    raw = json.dumps(meta, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    expert = part == "experts"
    require(
        len(raw) <= TABLE - HEADER_SIZE if expert else len(raw) <= DATA - HEADER_SIZE,
        "Directory exceeds reserved space",
    )
    require(
        len(table) == (SLOTS * RECORD.size if expert else 0) and TABLE + len(table) <= DATA,
        "Invalid binary directory size",
    )
    buf = bytearray(DATA)
    buf[HEADER_SIZE : HEADER_SIZE + len(raw)] = raw
    buf[TABLE : TABLE + len(table)] = table
    HEADER.pack_into(
        buf,
        0,
        MAGIC,
        1,
        0,
        PARTS[part],
        (10 + bits if bits else MXFP4_NATIVE) if expert else TENSOR_NATIVE,
        MODEL,
        hashlib.sha256(MODEL + quant_profile(bits).encode()).digest()[:16]
        if expert and bits
        else BUILD,
        file_size,
        len(raw),
        DATA,
        file_size - DATA,
        count,
        record_bytes(bits) if expert else 0,
        hashlib.sha256(buf[HEADER_SIZE:]).digest(),
        data_digest,
    )
    buf[HEADER_SIZE - 32 : HEADER_SIZE] = hashlib.sha256(buf[: HEADER_SIZE - 32]).digest()
    return buf


def decode_prefix(buf, part, file_size, bits=0):
    require(len(buf) == DATA, f"{part}: truncated file prefix")
    require(
        hashlib.sha256(buf[: HEADER_SIZE - 32]).digest() == buf[HEADER_SIZE - 32 : HEADER_SIZE],
        f"{part}: header checksum mismatch",
    )
    require(not bits or part == "experts", "Only expert files support quantization")
    profile = quant_profile(bits) if bits else PROFILE
    fields = HEADER.unpack_from(buf)
    (
        magic,
        major,
        minor,
        part_id,
        codec,
        model,
        build,
        size,
        n,
        off,
        nb,
        count,
        stride,
        index_sha,
        payload_sha,
    ) = fields
    expert = part == "experts"
    require(
        (magic, major, minor, part_id, model, build)
        == (MAGIC, 1, 0, PARTS[part], MODEL, hashlib.sha256(MODEL + profile.encode()).digest()[:16]),
        f"{part}: wrong version, model, profile or role",
    )
    require(
        (codec, stride)
        == (
            ((10 + bits if bits else MXFP4_NATIVE), record_bytes(bits))
            if expert
            else (TENSOR_NATIVE, 0)
        ),
        f"{part}: unsupported codec or stride",
    )
    require(
        size == file_size == off + nb
        and off == DATA
        and 0 < n <= (TABLE if expert else DATA) - HEADER_SIZE,
        f"{part}: invalid size",
    )
    require(hashlib.sha256(buf[HEADER_SIZE:]).digest() == index_sha, f"{part}: index checksum mismatch")
    meta = json.loads(buf[HEADER_SIZE : HEADER_SIZE + n])
    require(
        meta.get("part") == part
        and all(meta.get(k) == v for k, v in dict(BASE, profile=profile).items()),
        f"{part}: wrong metadata",
    )
    table = buf[TABLE : TABLE + SLOTS * RECORD.size] if expert else b""
    if expert:
        require(
            count == SLOTS
            and nb == MAIN_SLOTS * record_bytes(bits) + PER_LAYER * STRIDE
            and meta == expert_meta(bits),
            "Invalid expert dimensions",
        )
        for slot, values in enumerate(RECORD.iter_unpack(table)):
            require(
                descriptor(slot, values[-1], bits)
                == table[slot * RECORD.size : (slot + 1) * RECORD.size],
                f"Incorrect descriptor for expert slot {slot}",
            )
    else:
        require(count == len(meta["tensors"]), f"{part}: incorrect number of tensors")
    require(
        make_prefix(part, meta, file_size, count, payload_sha, table, bits) == buf,
        f"{part}: noncanonical metadata or reserved fields",
    )
    return meta, table, payload_sha
