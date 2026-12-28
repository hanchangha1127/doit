"""Collect activation-weighted expert sensitivities on the Native model.

The callback observes the exact routed latent inputs and W1 activation outputs.
No quantized weights are involved. The result is used only to allocate bits and
weight codebook fitting; it is not bundled into the model.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

import doit_dt
from doit_dt.format import LAYERS, PER_LAYER
from doit_runtime.engine import Engine
from doit_runtime.settings import DEFAULTS, STATS

ROOT = Path(__file__).resolve().parent

DOCS = [
    # Mixed English, Korean, arithmetic and code.
    """A scientist marked the water level on a narrow glass tube every hour. By noon the level had dropped three millimeters. She checked for leaks, covered the top of the tube, and repeated the experiment the next morning. This time the level stayed constant.

기차가 부산역을 떠난 뒤 비가 내리기 시작했다. 창가에 앉은 아이가 유리창에 맺힌 빗방울을 세다가 물었다. “서울에는 몇 시에 도착해요?” 아빠는 표를 꺼내 도착 시간을 확인하고 대답했다. “오후 두 시야. 앞으로 한 시간 남았어.”

A rectangle has width 6 and height 9. Its area is 6 × 9 = 54 square units. Its perimeter is 2 × (6 + 9) = 30 units.

def running_totals(values):
    total = 0
    for value in values:
        total += value
        yield total

assert list(running_totals([3, 1, 4])) == [3, 4, 8]
""",
    """Question: Why does ice float on liquid water?
Answer: Most substances become denser when they freeze. Water is unusual because its molecules form an open hexagonal crystal lattice in ice. The hydrogen bonds hold the molecules farther apart on average than they are in liquid water. As a result, a given mass of ice occupies more volume than the same mass of water, so ice has a lower density and floats.

Question: What is the difference between a compiler and an interpreter?
Answer: A compiler translates a complete program into machine code or another target language before execution. An interpreter reads and executes a program incrementally. Real language runtimes often combine both approaches: they compile to bytecode and then interpret or just-in-time compile that bytecode.

Question: Explain the purpose of a checksum.
Answer: A checksum is a small value computed from a larger block of data. It lets a receiver detect accidental corruption during storage or transmission. It is usually fast to compute and is not, by itself, a cryptographic authentication mechanism.
""",
    """사용자: 운영체제에서 가상 메모리는 어떤 역할을 하나요?
도우미: 가상 메모리는 각 프로그램에 실제 물리 메모리 주소와 분리된 주소 공간을 제공합니다. 프로그램은 연속된 메모리를 사용한다고 생각하지만, 운영체제는 페이지 단위로 물리 메모리와 디스크 공간을 연결합니다. 자주 쓰는 페이지는 메모리에 두고, 당분간 사용하지 않는 페이지는 디스크로 옮겨 더 많은 프로그램을 실행할 수 있습니다.

사용자: 캐시의 적중률을 높이려면 어떻게 해야 하나요?
도우미: 먼저 실제 접근 패턴을 측정해야 합니다. 자주 사용하는 항목을 오래 유지하고, 한 번만 쓰는 항목이 캐시 전체를 밀어내지 않도록 교체 정책을 조정합니다. 작업의 크기와 순서도 중요합니다. 같은 데이터를 연속해서 읽으면 지역성이 높아지고, 읽기 크기가 너무 작으면 호출 비용이 커집니다.

사용자: 좋은 테스트란 무엇인가요?
도우미: 좋은 테스트는 하나의 동작을 분명하게 확인하고, 실패했을 때 원인을 찾을 수 있도록 도와줍니다. 정상적인 입력뿐 아니라 경계값과 잘못된 입력도 다룹니다. 실행 결과가 외부 환경에 따라 달라지지 않도록 준비와 정리를 분리하는 것이 좋습니다.
""",
    """Let us solve the problem step by step.

Problem 1. A shop sells notebooks for 2,400 won each and pens for 900 won each. Mina buys three notebooks and five pens. How much does she spend?

Three notebooks cost 3 × 2,400 = 7,200 won. Five pens cost 5 × 900 = 4,500 won. The total is 7,200 + 4,500 = 11,700 won.

Problem 2. Find the value of x if 3x + 7 = 28.

Subtract 7 from both sides: 3x = 21. Divide both sides by 3: x = 7. Check: 3 × 7 + 7 = 21 + 7 = 28.

Problem 3. A train travels at a constant speed of 80 kilometers per hour for 2.5 hours. How far does it go?

Distance equals speed multiplied by time. 80 × 2.5 = 80 × 2 + 80 × 0.5 = 160 + 40 = 200 kilometers.

Problem 4. The sequence begins 2, 5, 10, 17, 26, ... What is the next term?

The differences are 3, 5, 7, 9. The next difference should be 11, so the next term is 26 + 11 = 37. Each term is n squared plus one for n = 1, 2, 3, ...
""",
    """Here is a small Python example.

from dataclasses import dataclass

@dataclass
class Item:
    name: str
    price: int
    quantity: int = 1

    def subtotal(self) -> int:
        return self.price * self.quantity

def invoice_total(items):
    return sum(item.subtotal() for item in items)

cart = [Item("pen", 900, 5), Item("notebook", 2400, 3)]
print(invoice_total(cart))

Now the same idea in JavaScript.

function invoiceTotal(items) {
  return items.reduce((total, item) => {
    return total + item.price * item.quantity;
  }, 0);
}

const cart = [
  { name: "pen", price: 900, quantity: 5 },
  { name: "notebook", price: 2400, quantity: 3 },
];
console.log(invoiceTotal(cart));

In SQL, one could store the items in a table and compute the sum with SELECT SUM(price * quantity) AS total FROM items;. When changing code, first identify the input and output contract, then update the smallest relevant part, and finally run the tests again.
""",
    """A practical guide to reading a research paper

Start with the title, abstract and conclusion. Write down the problem the authors are trying to solve and the main claim they make. Then inspect the figures and tables. Ask whether each experiment actually supports the claim. A large table of numbers is useful only when the baseline, metric and data split are clear.

Next, read the method section carefully. Identify the assumptions and the quantities that are measured or estimated. If a method has several components, ask what happens when each one is removed. This helps separate a central idea from implementation details. Look for limitations that the authors mention and for limitations they may have missed.

Finally, try to reproduce one small result or check one calculation by hand. Write a short summary in your own words. A good summary states what was done, why it matters, what evidence was provided, and what remains uncertain. If two papers disagree, compare their datasets, definitions and evaluation procedures before assuming that one of them must be wrong.

A useful habit is to keep a list of questions while reading. Some questions can be answered later in the paper. Others point to experiments that were never performed. Both kinds are valuable.
""",
    """프로그래밍과 시스템에 관한 짧은 대화

질문: JSON과 YAML의 차이는 무엇인가요?
답변: JSON은 중괄호와 대괄호를 사용하는 비교적 엄격한 텍스트 형식입니다. 숫자, 문자열, 배열, 객체와 불리언 값을 표현할 수 있습니다. YAML은 들여쓰기를 사용해 같은 종류의 데이터를 더 간결하게 표현합니다. 대신 공백과 들여쓰기에 민감하고, 여러 문서를 다루거나 주석을 쓰는 기능이 더 많습니다. 설정 파일에는 YAML이 편리할 수 있고, 서로 다른 프로그램이 데이터를 주고받을 때는 JSON이 단순하고 예측 가능한 경우가 많습니다.

질문: 왜 부동소수점 계산에서 0.1 + 0.2가 0.3과 정확히 같지 않나요?
답변: 대부분의 컴퓨터는 이진 부동소수점을 사용합니다. 0.1과 0.2는 이진법으로 유한한 자리 안에 정확히 표현되지 않습니다. 반올림된 두 값을 더하면 결과가 가장 가까운 표현 가능한 값으로 반올림되고, 그 결과가 0.3을 따로 저장한 값과 다를 수 있습니다. 금융 계산에서는 정수나 십진수 형식을 사용하는 것이 안전합니다.

질문: Git에서 커밋과 브랜치는 어떻게 다른가요?
답변: 커밋은 파일과 디렉터리 상태를 기록한 하나의 스냅샷입니다. 브랜치는 특정 커밋을 가리키는 이름일 뿐이며, 작업을 복사하는 별도의 폴더가 아닙니다. 새 브랜치를 만들면 같은 커밋을 가리키는 이름이 하나 더 생깁니다. 이후 그 브랜치에서 새 커밋을 만들면 브랜치 이름이 새 커밋을 가리키도록 이동합니다.
""",
    """Short multilingual notes

English: The library opens at nine in the morning and closes at six in the evening. Visitors may borrow up to five books for two weeks.
Français: La bibliothèque ouvre à neuf heures et ferme à dix-huit heures. Les visiteurs peuvent emprunter cinq livres pendant deux semaines.
Deutsch: Die Bibliothek öffnet um neun Uhr und schließt um achtzehn Uhr. Besucher können fünf Bücher für zwei Wochen ausleihen.
Español: La biblioteca abre a las nueve y cierra a las seis de la tarde. Los visitantes pueden tomar prestados cinco libros durante dos semanas.
日本語: 図書館は午前九時に開き、午後六時に閉まります。利用者は二週間まで五冊の本を借りることができます。
中文: 图书馆早上九点开门，下午六点关门。读者可以借阅五本书，借期为两周。

한국어: 도서관은 오전 9시에 문을 열고 오후 6시에 닫습니다. 이용자는 두 주 동안 책을 다섯 권까지 빌릴 수 있습니다.

When translating, preserve the meaning and tone of the original sentence. A literal word-for-word replacement can sound unnatural. Numbers, dates and names deserve special attention because a small mistake can change the meaning.
""",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=ROOT / ".runtime/v2/sensitivity.npz")
    ap.add_argument("--chunk", type=int, default=6)
    ap.add_argument("--slots", type=int, default=0)
    args = ap.parse_args()
    doit_dt._quant_bits = 0
    stats = dict.fromkeys(STATS, 0)
    cfg = dict(DEFAULTS, mtp=False)
    owner = Engine(stats, ROOT.parent / "NemoChonk-Nano-95B-A7B-Preview-DT-Native",
                   ROOT.parent / "NemoChonk-Nano-95B-A7B-Preview-DT-Native",
                   args.slots, "adaptive", 4096, cfg)
    owner.load()
    model = owner.engine
    counts = np.zeros((len(LAYERS), PER_LAYER), np.int64)
    prob_sum = np.zeros((len(LAYERS), PER_LAYER), np.float64)
    x_energy = np.zeros((len(LAYERS), PER_LAYER, 768), np.float32)
    h_energy = np.zeros((len(LAYERS), PER_LAYER, 4096), np.float32)
    d_energy = np.zeros((len(LAYERS), PER_LAYER, 4096), np.float32)
    seen_tokens = 0

    def callback(layer, latent, ids, probs, hidden):
        # Only ungrouped Nano expert calls expose the first projection output.
        if hidden is None:
            raise RuntimeError("Calibration requires an ungrouped expert batch")
        k = LAYERS.index(layer)
        idx = ids.detach().cpu().numpy().astype(np.int64).reshape(-1)
        p = probs.detach().float().cpu().numpy().reshape(-1)
        x = latent.detach().float().cpu().numpy()
        h = hidden.detach().float().cpu().numpy()
        xr = np.repeat(x, 10, axis=0)
        np.add.at(counts[k], idx, 1)
        np.add.at(prob_sum[k], idx, p)
        np.add.at(x_energy[k], idx, (p[:, None] * xr * xr).astype(np.float32))
        np.add.at(h_energy[k], idx, (p[:, None] * h * h).astype(np.float32))
        deriv = 2 * np.sqrt(np.maximum(h, 0)) * (1 - h / 256)
        np.add.at(d_energy[k], idx, (p[:, None] * deriv * deriv).astype(np.float32))

    model.calibration = callback
    torch.set_num_threads(6)
    try:
        with torch.inference_mode():
            for di, text in enumerate(DOCS):
                ids = model.tokenizer.instruct_tokenizer.tokenizer.encode(text, bos=True, eos=False)
                state = {}
                for start in range(0, len(ids), args.chunk):
                    block = ids[start:start + args.chunk]
                    model.forward(model.embed(block), state)
                    seen_tokens += len(block)
                print(f"calibrated document {di + 1}/{len(DOCS)}: {len(ids)} tokens, total {seen_tokens}", flush=True)
            torch.cuda.current_stream().synchronize()
    finally:
        model.calibration = None
        owner.release()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, counts=counts, prob_sum=prob_sum,
                        x_energy=x_energy, h_energy=h_energy, d_energy=d_energy,
                        tokens=np.array(seen_tokens), docs=np.array(len(DOCS)))
    active = int((counts > 0).sum())
    print(f"saved {args.output}: {seen_tokens} tokens, {int(counts.sum())} routes, {active}/{counts.size} experts active", flush=True)
    print("route count percentiles:", np.percentile(counts, [0, 25, 50, 75, 90, 95, 99, 100]), flush=True)


if __name__ == "__main__":
    main()
