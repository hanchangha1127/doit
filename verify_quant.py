"""Verify a complete Nano quantization against the shipped native/quantized manifests."""

import argparse
import hashlib
import json
from pathlib import Path
from doit_dt.format import MAIN_SLOTS, PER_LAYER, SLOTS, STRIDE, record_bytes, require
from doit_dt.reader import Part

ROOT = Path(__file__).resolve().parent
NATIVE = ROOT.parent / "NemoChonk-Nano-95B-A7B-Preview-DT-Native"


def verify(folder, bits, source=None):
    parent = json.loads((ROOT / "reports/nano-native.json").read_bytes())["files"]
    report = {
        "profile": f"nano-q{bits}-v1",
        "source_experts_sha256": parent["nano-experts.dt"]["sha256"],
        "main_slots": MAIN_SLOTS,
        "main_bits": bits,
        "main_record_bytes": record_bytes(bits),
        "main_bits_including_metadata": record_bytes(bits) * 8 / (2 * 4096 * 768),
        "mtp_slots": PER_LAYER,
        "mtp_format": "MXFP4",
        "mtp_record_bytes": STRIDE,
        "files": {},
    }
    for role in ("experts", "core", "vision"):
        with Part(folder, role, bits if role == "experts" else 0) as part:
            name = part.path.name
            full = hashlib.sha256(part.prefix)
            if role == "experts":
                tail = hashlib.sha256()
                payload = hashlib.sha256()
                if source:
                    with Part(source, "experts") as p:
                        expected = [p.digest(i) for i in range(MAIN_SLOTS, SLOTS)]
                for slot in range(SLOTS):
                    n = STRIDE if slot >= MAIN_SLOTS else record_bytes(bits)
                    raw = part.fp.read(n)
                    require(
                        len(raw) == n and hashlib.sha256(raw).digest() == part.digest(slot),
                        f"Bad record {slot}",
                    )
                    full.update(raw)
                    payload.update(raw)
                    if slot >= MAIN_SLOTS:
                        if source:
                            require(
                                part.digest(slot) == expected[slot - MAIN_SLOTS],
                                f"Changed draft expert {slot}",
                            )
                        tail.update(raw)
                    if (slot + 1) % 4096 == 0:
                        print(f"Q{bits}: {slot + 1} records checked", flush=True)
                require(
                    payload.digest() == part.payload_hash and not part.fp.read(1), "Invalid payload"
                )
                report["mtp_payload_sha256"] = tail.hexdigest()
            else:
                while block := part.fp.read(8 << 20):
                    full.update(block)
                require(full.hexdigest() == parent[name]["sha256"], f"{name} differs from native")
            report["files"][name] = {"size": part.size, "sha256": full.hexdigest()}
            print(f"Q{bits} verified {name} {part.size} bytes", flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bits", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--compare-native", type=Path)
    parser.add_argument("--write-report", type=Path)
    args = parser.parse_args()
    folder = args.model_dir or NATIVE.with_name(NATIVE.name[:-6] + f"Q{args.bits}")
    result = verify(folder, args.bits, args.compare_native)
    if args.write_report:
        require(args.compare_native, "Supply --compare-native when creating a manifest")
        with args.write_report.open("x", encoding="utf8") as fp:
            json.dump(result, fp, indent=2)
            fp.write("\n")
    else:
        ref = json.loads((ROOT / f"reports/nano-q{args.bits}.json").read_bytes())
        require(result == ref, "This set does not match the release manifest")
        print("Matched the release manifest")
