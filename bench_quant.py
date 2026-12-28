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


HELDOUT = """During the winter of 1887, a small observatory on the northern coast recorded the height of the tide twice each day. The keeper wrote every measurement in a blue notebook and compared the entries with the phase of the moon. After three months, he noticed that the largest tides arrived shortly after a new moon or a full moon. Storms sometimes pushed the water higher than the prediction, so he marked those days with a small star.

작은 도서관의 사서는 매주 금요일 오후에 반납된 책을 정리했다. 먼저 표지가 찢어진 책을 찾아 테이프로 고치고, 그다음에는 늦게 반납된 책의 목록을 만들었다. 어느 날 한 학생이 잃어버린 책을 찾아왔을 때, 사서는 목록 덕분에 그 책이 아직 다른 사람에게 빌려져 있다는 것을 바로 알려 줄 수 있었다.

A bag contains 4 red marbles, 6 blue marbles, and 10 green marbles. If one marble is chosen at random, the probability of choosing blue is 6 / 20 = 3 / 10 = 30 percent. The probability of choosing a marble that is not green is (4 + 6) / 20 = 1 / 2.

def merge_intervals(intervals):
    merged = []
    for start, end in sorted(intervals):
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return merged

print(merge_intervals([(1, 3), (2, 6), (8, 10)]))
"""

def measure(bits, temp, folder=None, text=TEXT):
    doit_dt._quant_bits = bits
    from doit_runtime.engine import Engine
    from doit_runtime.settings import DEFAULTS, STATS

    name = f"Q{bits}" if bits else "Native"
    folder = folder or Path(__file__).resolve().parent.parent / (
        "NemoChonk-Nano-95B-A7B-Preview-DT-" + name
    )
    engine = Engine(
        dict.fromkeys(STATS, 0), folder, folder, 96, "adaptive", 4096, dict(DEFAULTS, mtp=False)
    )
    engine.load()
    try:
        compare(engine.engine, bits, temp, text)
    finally:
        engine.release()


def compare(model, bits, temp, text=TEXT):
    import torch
    import torch.nn.functional as F
    import numpy as np
    from doit_dt.format import require

    name = f"Q{bits}" if bits else "Native"
    with torch.inference_mode():
        ids = model.tokenizer.instruct_tokenizer.tokenizer.encode(text, bos=True, eos=False)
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bits", type=int, choices=(0, 1, 2, 3))
    parser.add_argument("--temp", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--text", choices=["mixed", "heldout"], default="mixed")
    args = parser.parse_args()
    if args.bits is not None:
        measure(args.bits, args.temp, args.model_dir, HELDOUT if args.text == "heldout" else TEXT)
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
