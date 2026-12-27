"""Run local, non-user benchmark prompts. Never attach tracing to the HTTP server."""

import argparse
import base64
import io
import json
from pathlib import Path
import threading

from PIL import Image
import torch
from doit_runtime.generate import generate, prepare, DEFAULTS
from doit_runtime.model import Nano


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--trace", type=Path, default=Path("reports/routes.jsonl"))
    ap.add_argument("--slots", type=int, default=128)
    ap.add_argument("--vision", action="store_true")
    ap.add_argument("--policy", default="lru")
    ap.add_argument("--no-prefix", action="store_true")
    args = ap.parse_args()
    prompts = [
        ("math", "What is 9 + 12? Reply with one number.", 8),
        ("korean", "대한민국의 수도는 어디인가요? 한 문장으로 답해 주세요.", 16),
        ("code", "Write a single line of Python adding a and b. Only code.", 14),
        ("repeat", "대한민국의 수도는 어디인가요? 한 문장으로 답해 주세요.", 16),
    ]
    if args.vision:
        im = io.BytesIO()
        Image.new("RGB", (56, 56), (255, 0, 0)).save(im, "PNG")
        data = "data:image/png;base64," + base64.b64encode(im.getvalue()).decode()
        prompts.append(
            (
                "image",
                [
                    {"type": "image_url", "image_url": {"url": data}},
                    {"type": "text", "text": "Name the image color. One English word."},
                ],
                6,
            )
        )
    stats = {}
    with torch.inference_mode():
        model = Nano(args.folder, stats, args.slots)
        model.options()
        if args.no_prefix:
            model.prefix.capacity = 0
        model.cache.policy = args.policy
        with args.trace.open("w", encoding="utf8") as f:
            normal = model.cache.schedule

            def trace(layer, ids, mtp):
                flat = ids.flatten().tolist()
                f.write(json.dumps([tag, stats["phase"], -1 if mtp else layer, flat]) + "\n")
                return normal(layer, ids, mtp)

            model.cache.schedule = trace
            for tag, prompt, limit in prompts:
                settings = dict(DEFAULTS, vision=tag == "image", thinking="off", temperature=0.0)
                model.options(settings["mtp"], settings["vision"])
                data = {"messages": [{"role": "user", "content": prompt}], "max_tokens": limit}
                prepared = prepare(model, data, settings)
                reply = []
                print("START", tag, flush=True)
                result = generate(model, prepared, settings, reply.append, threading.Event())
                f.flush()
                stats.pop("started", None)
                print(
                    json.dumps(
                        {"case": tag, "text": "".join(reply), "finish": result, **stats},
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
        model.cache.close()


if __name__ == "__main__":
    main()
