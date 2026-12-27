"""Small, process-local FP32 recurrence + MQA snapshots keyed by exact token prefixes."""

from collections import OrderedDict
import hashlib
import array


class PrefixCache:
    def __init__(self, capacity=4, max_bytes=192 << 20):
        self.capacity, self.max_bytes = capacity, max_bytes
        self.entries = OrderedDict()
        self.total = 0

    @staticmethod
    def key(ids):
        return (len(ids), hashlib.sha256(array.array("I", ids).tobytes()).digest())

    def lookup(self, ids):
        for key in sorted(self.entries, reverse=True):
            length = key[0]
            if length <= len(ids) and key == self.key(ids[:length]):
                self.entries.move_to_end(key)
                state, h, _ = self.entries[key]
                return length, dict(state), h
        return 0, {}, None

    def remember(self, ids, state, h):
        if not self.capacity:
            return
        key = self.key(ids)
        if key in self.entries:
            return
        # Decoder replaces tensors, it never mutates the saved states in place.
        size = sum(t.nbytes for pair in state.values() for t in pair) + h.nbytes
        if size > self.max_bytes:
            return
        while self.entries and (
            self.total + size > self.max_bytes or len(self.entries) >= self.capacity
        ):
            self.total -= self.entries.popitem(last=False)[1][2]
        self.entries[key] = (dict(state), h, size)
        self.total += size
