"""Small, process-local FP32 recurrence + MQA snapshots keyed by exact token prefixes."""

from collections import OrderedDict
import hashlib
import array


def checkpoint_boundary(ids, tokenizer, offset):
    """Choose one exact fork without repeating the model's expert computation."""
    if not ids or offset >= len(ids):
        return 0
    end = len(ids) - (2 if ids[-2:] == [34, 35] else 0)
    # A shared document commonly ends with a newline before the question.
    # Save only bounded, dense state and never split a token.
    if end >= 96:
        for i in range(end - 2, max(32, end - 128), -1):
            if ids[i] >= 1000 and tokenizer.id_to_byte_piece(ids[i]).endswith(b"\n"):
                return i + 1 if i + 1 > offset else 0
        rounded = ((end - 8) // 32) * 32
        if rounded > offset:
            return rounded
    if offset == 0 and 3 in ids:
        return ids.index(3) + 1
    return end if offset < end < len(ids) else 0


class PrefixCache:
    def __init__(self, capacity=4, max_bytes=192 << 20):
        self.capacity, self.max_bytes = capacity, max_bytes
        self.entries = OrderedDict()
        self.total = 0
        self.fixed = None

    def pin(self, ids, state, h):
        # Only the deterministic empty chat header can use this reserved slot.
        self.fixed = (tuple(ids), dict(state), h)

    @staticmethod
    def key(ids):
        return (len(ids), hashlib.sha256(array.array("I", ids).tobytes()).digest())

    def lookup(self, ids):
        floor = 0
        if self.fixed and tuple(ids[: len(self.fixed[0])]) == self.fixed[0]:
            floor = len(self.fixed[0])
        for key in sorted(self.entries, reverse=True):
            length = key[0]
            if length <= floor:
                break
            if length <= len(ids) and key == self.key(ids[:length]):
                self.entries.move_to_end(key)
                state, h, _ = self.entries[key]
                return length, dict(state), h
        if floor:
            return floor, dict(self.fixed[1]), self.fixed[2]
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
