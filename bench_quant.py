"""Compare short teacher-forced next-token distributions to Native. This is a diagnostic, not a benchmark corpus."""

import argparse
import json
import math
from pathlib import Path
import tempfile
from subprocess import run
import sys
import doit_dt

TEXT = """A scientist marked the water level on a narrow glass tube every hour. By noon the level had dropped three millimeters. She checked for leaks, covered the top of the tube, and repeated the experiment the next morning. This time the level stayed constant.

기차가 부산역을 떠난 뒤 비가 내리기 시작했다. 창가에 앉은 아이가 유리창에 맺힌 빗방울을 세다가 물었다. “서울에는 몇 시에 도착해요?” 아빠는 표를 꺼내 도착 시간을 확인하고 대답했다. “오후 두 시야. 앞으로 한 시간 남았어.”

A rectangle has width 6 and height 9. Its area is 6 × 9 = 54 square units. Its perimeter is 2 × (6 + 9) = 30 units.

def running_totals(values):
    total = 0
    for value in values:
        total += value
        yield total

assert list(running_totals([3, 1, 4])) == [3, 4, 8]
"""


def measure(bits, temp):
    doit_dt._quant_bits = bits
    import torch
    import torch.nn.functional as F
    import numpy as np
    from doit_runtime.engine import Engine
    from doit_runtime.settings import DEFAULTS, STATS
    from doit_dt.format import require

    name = f"Q{bits}" if bits else "Native"
    folder = Path(__file__).resolve().parent.parent / ("NemoChonk-Nano-95B-A7B-Preview-DT-" + name)
    engine = Engine(
        dict.fromkeys(STATS, 0), folder, folder, 96, "adaptive", 4096, dict(DEFAULTS, mtp=False)
    )
    engine.load()
    try:
        with torch.inference_mode():
            model = engine.engine
            ids = model.tokenizer.instruct_tokenizer.tokenizer.encode(TEXT, bos=True, eos=False)
            model.stats["phase"] = "prefill"
            h, _ = model.forward(model.embed(ids[:-1]), {})
            target = torch.tensor(ids[1:], device="cuda")
            scores = F.log_softmax(model.logits(h), dim=-1)
            nll = F.nll_loss(scores, target).item()
            require(math.isfinite(nll), "Nonfinite response")
            dest = temp / "native.npy"
            if not bits:
                np.save(dest, scores.cpu().numpy())
            ref = torch.from_numpy(np.load(dest, allow_pickle=False)).cuda()
            match = (scores.argmax(1) == ref.argmax(1)).float().mean().item()
            kl = F.kl_div(scores, ref, log_target=True, reduction="batchmean").item()
            metrics = dict(
                model=name,
                tokens=len(target),
                mean_nll=round(nll, 5),
                perplexity=round(math.exp(nll), 4),
                native_top1_agreement=round(match, 4),
                native_kl_nats=round(kl, 5),
            )
            print(metrics, flush=True)
            (temp / f"{bits}.json").write_text(json.dumps(metrics))
    finally:
        engine.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bits", type=int, choices=(0, 1, 2, 3))
    parser.add_argument("--temp", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.bits is not None:
        measure(args.bits, args.temp)
    else:
        with tempfile.TemporaryDirectory() as scratch:
            reports = []
            for b in (0, 3, 2, 1):
                run([sys.executable, "-u", __file__, "--bits", str(b), "--temp", scratch], check=True)
                reports.append(json.loads((Path(scratch) / f"{b}.json").read_bytes()))
            if args.report:
                with args.report.open("x") as f:
                    json.dump(reports, f, indent=2)
                    f.write("\n")
