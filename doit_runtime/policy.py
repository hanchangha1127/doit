"""Fixed-capacity expert replacement. All routes in a batch stay live until dispatch."""

from collections import OrderedDict
from heapq import nsmallest
import math

_AGES = tuple(0.98**i for i in range(1025))
_FLASH_AGES = tuple(0.94**i for i in range(1025))
_RECENT = tuple(1.5 * 0.68**i for i in range(1025))


def _tile_weight(pairs, capacity):
    # Budget one distinct expert and two route observations per slot. Scale
    # before taking logs so a broad tile still distinguishes its heavy users.
    routes = sum(map(len, pairs.values()))
    return min(1.0, capacity / max(1, len(pairs), routes / 2))


class Residency:
    def __init__(self, capacity):
        self.capacity = capacity
        self.order = OrderedDict()
        self.score = [0.0] * 512
        self.clock = [0] * 512
        self._ages = _AGES
        self.tick = 0
        self.last_evicted = {}

    def __len__(self):
        return len(self.order)

    def clear(self):
        self.order.clear()
        self.last_evicted = {}

    def observe_flash(self, pairs):
        # Flash admits from the stream. Age an untouched incumbent at the
        # same rate as a challenger whose previous score is updated here.
        self._ages = _FLASH_AGES
        self.tick += 1
        weight = _tile_weight(pairs, self.capacity)
        for expert, positions in pairs.items():
            age = min(1024, self.tick - self.clock[expert])
            prior = min(12.0, self.score[expert] * _FLASH_AGES[age])
            evidence = min(3.0, math.log2(1 + weight * len(positions)))
            # Taper near the ceiling instead of tying every frequent expert
            # at 12 after a few dense tiles.
            self.score[expert] = prior + evidence * (1.0 - prior / 12.0)
            self.clock[expert] = self.tick

    def observe_prompt(self, pairs):
        # A long prompt can touch nearly every expert. Use it as a bounded
        # popularity hint, not a reason to evict the previous conversation.
        self._ages = _AGES
        self.tick += 1
        weight = _tile_weight(pairs, self.capacity)
        for expert, indices in pairs.items():
            if len(indices) < 2:
                continue
            age = min(1024, self.tick - self.clock[expert])
            self.score[expert] = self.score[expert] * _AGES[age] + min(
                2.0, math.log2(1 + weight * len(indices))
            )
            self.clock[expert] = self.tick

    def priority(self, i):
        age = self.tick - self.clock[i]
        if age > 1024:
            age = 1024
        score = self.score[i]
        # A single route earns 1.0. Give a resident one batch to show reuse,
        # but require stronger evidence for a promotion or a lasting bonus.
        recent = score >= 1.5 or (age <= 1 and score >= 1.0 and i in self.order)
        return score * self._ages[age] + (_RECENT[age] if recent else 0.0)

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
            ages = self._ages = _AGES
            log2 = math.log2
            # A full bank followed by distinct misses suggests a scan.
            # Half credit on first sight, recovering up to the usual single
            # use credit when there is evidence from an earlier batch.
            scan = len(missing) == len(ids) > 1 and len(order) == self.capacity
            for i, n in counts.items():
                age = tick - clock[i]
                if age > 1024:
                    age = 1024
                prior = score[i] * ages[age]
                gain = min(1.0, 0.5 + prior) if scan else log2(n + 1)
                score[i] = prior + gain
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
                candidates = nsmallest(needed, candidates, key=self.priority)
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
