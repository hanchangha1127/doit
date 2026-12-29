"""Fixed-capacity expert replacement. All routes in a batch stay live until dispatch."""

from collections import OrderedDict, Counter
from heapq import nsmallest
import math

_AGES = tuple(0.98**i for i in range(1025))
_RECENT = tuple(0.68**i for i in range(1025))


class Residency:
    def __init__(self, capacity):
        self.capacity = capacity
        self.order = OrderedDict()
        self.score = [0.0] * 512
        self.clock = [0] * 512
        self.tick = 0
        self.last_evicted = {}

    def __len__(self):
        return len(self.order)

    def clear(self):
        self.order.clear()
        self.last_evicted = {}

    def observe_flash(self, pairs):
        # A new tile contributes at most three uses; a very long prompt must
        # not drown out continued evidence from successive smaller batches.
        self.tick += 1
        for expert, positions in pairs.items():
            age = min(1024, self.tick - self.clock[expert])
            self.score[expert] = min(
                12.0, self.score[expert] * 0.9**age + min(3.0, math.log2(1 + len(positions)))
            )
            self.clock[expert] = self.tick

    def observe_prompt(self, pairs):
        # A long prompt can touch nearly every expert. Use it as a bounded
        # popularity hint, not a reason to evict the previous conversation.
        self.tick += 1
        for expert, indices in pairs.items():
            if len(indices) < 2:
                continue
            age = min(1024, self.tick - self.clock[expert])
            self.score[expert] = self.score[expert] * _AGES[age] + min(
                2.0, 0.35 * math.log2(len(indices))
            )
            self.clock[expert] = self.tick

    def priority(self, i):
        age = min(1024, self.tick - self.clock[i])
        return self.score[i] * _AGES[age] + 1.5 * _RECENT[age]

    def reserve(self, ids, policy):
        counts = {}
        for i in ids:
            if not 0 <= i < 512:
                raise ValueError("Invalid expert working set")
            counts[i] = counts.get(i, 0) + 1
        if len(counts) > self.capacity:
            raise ValueError("Invalid expert working set")
        tick = self.tick + 1
        self.tick = tick
        order = self.order
        missing = [i for i in counts if i not in order]
        if len(missing) > 1:
            missing.sort()
        hits = len(ids) - sum(counts[i] for i in missing) if missing else len(ids)
        score = self.score
        clock = self.clock
        if policy == "lru":
            for i in counts:
                if i in order:
                    order.move_to_end(i)
        elif policy == "adaptive":
            ages = _AGES
            log2 = math.log2
            for i, n in counts.items():
                age = tick - clock[i]
                if age > 1024:
                    age = 1024
                score[i] = score[i] * ages[age] + log2(n + 1)
                clock[i] = tick
        elif policy != "fifo":
            decay = {"freq": 1.0, "fast": 0.5, "recent": 0.8, "balanced": 0.94, "slow": 0.98}[policy]
            for i, n in counts.items():
                score[i] = score[i] * (decay ** (tick - clock[i])) + n
                clock[i] = tick
        needed = len(missing) + len(order) - self.capacity
        if needed > 0:
            candidates = [i for i in order if i not in counts]
            if policy == "adaptive":
                ages = _AGES
                recent = _RECENT

                def prio(i):
                    age = tick - clock[i]
                    if age > 1024:
                        age = 1024
                    return score[i] * ages[age] + 1.5 * recent[age]

                candidates = nsmallest(needed, candidates, key=prio)
            elif policy not in ("lru", "fifo"):
                candidates.sort(
                    key=lambda i: (score[i] * decay ** (tick - clock[i]), clock[i])
                )
            evicted = {}
            free = []
            for i in candidates[:needed]:
                row = order.pop(i)
                evicted[row] = i
                free.append(row)
            self.last_evicted = evicted
        else:
            free = []
            self.last_evicted = {}
        # Unallocated slots are consecutive. Recycle all removed rows before growing.
        for i in missing:
            order[i] = free.pop() if free else len(order)
        return [order[i] for i in ids], [(i, order[i]) for i in missing], hits
