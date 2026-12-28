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

    def __len__(self):
        return len(self.order)

    def clear(self):
        self.order.clear()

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
        counts = Counter(ids)
        active = set(counts)
        if len(active) > self.capacity or not all(0 <= i < 512 for i in active):
            raise ValueError("Invalid expert working set")
        self.tick += 1
        order = self.order
        missing = sorted(active.difference(order))
        hits = len(ids) - sum(counts[i] for i in missing)
        if policy == "lru":
            for i in active.intersection(order):
                order.move_to_end(i)
        elif policy == "adaptive":
            for i, n in counts.items():
                age = min(1024, self.tick - self.clock[i])
                self.score[i] = self.score[i] * _AGES[age] + math.log2(n + 1)
                self.clock[i] = self.tick
        elif policy != "fifo":
            decay = {"freq": 1.0, "fast": 0.5, "recent": 0.8, "balanced": 0.94, "slow": 0.98}[policy]
            for i, n in counts.items():
                self.score[i] = self.score[i] * (decay ** (self.tick - self.clock[i])) + n
                self.clock[i] = self.tick
        needed = len(missing) + len(order) - self.capacity
        if needed > 0:
            candidates = [i for i in order if i not in active]
            if policy == "adaptive":
                candidates = nsmallest(needed, candidates, key=self.priority)
            elif policy not in ("lru", "fifo"):
                candidates.sort(
                    key=lambda i: (self.score[i] * decay ** (self.tick - self.clock[i]), self.clock[i])
                )
            free = [order.pop(i) for i in candidates[:needed]]
        else:
            free = []
        # Unallocated slots are consecutive. Recycle all removed rows before growing.
        for i in missing:
            order[i] = free.pop() if free else len(order)
        return [order[i] for i in ids], [(i, order[i]) for i in missing], hits
