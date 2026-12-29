"""Small, process-local FP32 recurrence + MQA snapshots keyed by exact token prefixes."""

import array
from collections import Counter, OrderedDict
import hashlib
from itertools import chain

LIVE_LIMIT = 384 << 20


def checkpoint_boundary(ids, tokenizer, offset):
    """Choose one exact fork without repeating the model's expert computation."""
    end = len(ids) - (2 if len(ids) >= 2 and ids[-2] == 34 and ids[-1] == 35 else 0)
    if offset >= end:
        return 0
    # Sibling questions share the history through the last [INST]. Don't
    # mistake a newline in a previous answer for a document in this turn.
    start = max(0, end - 128)
    turn = next((i + 1 for i in range(end - 1, start - 1, -1) if ids[i] == 3), 0)
    if end >= 96:
        for i in range(end - 2, max(32, end - 128, turn - 1), -1):
            if ids[i] >= 1000 and tokenizer.id_to_byte_piece(ids[i]).endswith(b"\n"):
                return i + 1 if i + 1 > offset else 0
    # Only use the approximate location of a break for a long user turn.
    # The cache still requires an exact match of every token up to the cut.
    if end - turn >= 96:
        rounded = ((end - 8) // 32) * 32
        if rounded > offset:
            return rounded
    if turn > offset:
        # A shared reasoning header ends just before the first instruction.
        # On the first direct-answer turn the next message will reuse [/INST].
        if offset and end < len(ids) and turn <= 128 and 3 not in ids[:turn - 1]:
            return end
        return turn
    return end if end < len(ids) else 0


def _storage_bytes(state, h):
    # A small slice can own a large backing allocation. Packed K and V can
    # also be two different views of the same allocation. No tensor reads.
    sizes = {}
    for t in chain((h,), *state.values()):
        if hasattr(t, "untyped_storage"):
            storage = t.untyped_storage()
            sizes[storage] = storage.nbytes()
        else:
            sizes[id(t)] = t.nbytes
    return sizes


class PrefixCache:
    def __init__(self, capacity=4, max_bytes=192 << 20):
        self.capacity, self.max_bytes = capacity, max_bytes
        self.ceiling = max_bytes
        self.entries = OrderedDict()
        self._refs = Counter()
        self._parents = {}
        self._last_use = {}
        self._clock = 0
        self.total = 0
        self.fixed = None
        self._templates = {}

    def fit(self, device_free, host_free):
        """Bound live snapshots without reserving memory ahead of demand."""
        # Account for what this cache already owns once. Host and GPU
        # headroom can overlap on integrated devices, so take the smaller cap.
        self.max_bytes = min(
            self.ceiling, (max(0, int(device_free)) + self.total) // 8, max(0, int(host_free)) // 8
        )
        self._trim()

    def _touch(self, key):
        self._clock += 1
        self._last_use[key] = self._clock
        self.entries.move_to_end(key)

    def pin(self, ids, state, h):
        # Only the deterministic empty chat header can use this reserved slot.
        self.fixed = (tuple(ids), dict(state), h)

    def register_template(self, ids, restore):
        """Remember how to restore a verified public header after LRU eviction."""
        if ids:
            self._templates[tuple(ids)] = restore

    @staticmethod
    def key(ids):
        return (len(ids), hashlib.sha256(array.array("I", ids)).digest())

    def lookup(self, ids):
        floor = 0
        if self.fixed and tuple(ids[: len(self.fixed[0])]) == self.fixed[0]:
            floor = len(self.fixed[0])
        templates = {
            len(tokens): tokens for tokens in self._templates
            if floor < len(tokens) <= len(ids) and tuple(ids[:len(tokens)]) == tokens
        }
        lengths = {n for n, _ in self.entries if floor < n <= len(ids)} | templates.keys()
        for length in sorted(lengths, reverse=True):
            key = self.key(ids[:length])
            if key in self.entries:
                self._touch(key)
                state, h, _ = self.entries[key]
                return length, dict(state), h
            if length in templates:
                tokens = templates[length]
                try:
                    state, h = self._templates[tokens]()
                except (OSError, ValueError):
                    del self._templates[tokens]
                    continue
                self.remember(tokens, state, h)
                return length, dict(state), h
        if floor:
            return floor, dict(self.fixed[1]), self.fixed[2]
        return 0, {}, None

    def remember_prompt(self, ids, state, h, boundary=0, checkpoint=None, reused=0):
        """Store two exact lengths while copying the active KV pages just once."""
        from .context import History, PAGE

        if self.capacity <= 0 or not ids or len(ids) > PAGE:
            return
        frozen = {i: row.snapshot() if isinstance(row, History) else row for i, row in state.items()}
        if checkpoint is not None and 0 < boundary < len(ids):
            # The recurrent state really is different at the fork. Attention
            # rows, including their quantized scales, are a prefix of the same KV.
            branch = {
                i: tuple(t[:boundary] for t in frozen[i]) if isinstance(row, History) else row
                for i, row in checkpoint.items()
            }
            self.remember(ids[:boundary], branch, h[:boundary])
            reused = boundary
        parent = self.key(ids[:reused]) if 0 < reused < len(ids) else None
        self.remember(ids, frozen, h, parent=parent)

    def remember(self, ids, state, h, *, parent=None):
        if self.capacity <= 0 or not ids:
            return
        key = self.key(ids)
        if key in self.entries:
            return
        # Only dense records are replaced on append. Paged History can
        # overwrite a speculative tail, so it cannot be shared across requests.
        if any(not isinstance(row, tuple) for row in state.values()):
            return
        sizes = _storage_bytes(state, h)
        if sum(sizes.values()) > self.max_bytes:
            return
        # Charge shared storage until the last referring LRU entry leaves.
        self.entries[key] = (dict(state), h, sizes)
        self._touch(key)
        if parent in self.entries:
            self._parents[key] = parent
        for storage, size in sizes.items():
            if not self._refs[storage]:
                self.total += size
            self._refs[storage] += 1
        self._trim(newest=key)

    def _saved_work(self, key):
        # If a matching document checkpoint remains, the extra benefit of
        # keeping the exact request is just its suffix. Age out old documents.
        parent = self._parents.get(key)
        saved = key[0] - (parent[0] if parent in self.entries else 0)
        age = min(16, self._clock - self._last_use[key])
        return saved / (1 << age)

    def _trim(self, newest=None):
        while self.total > self.max_bytes or len(self.entries) > self.capacity:
            if self._parents and self.total > self.max_bytes and len(self.entries) > 1:
                victim = min((k for k in self.entries if k != newest), key=self._saved_work)
            else:
                victim = next(iter(self.entries))
            _, _, evicted = self.entries.pop(victim)
            self._last_use.pop(victim)
            self._parents.pop(victim, None)
            for storage, size in evicted.items():
                self._refs[storage] -= 1
                if not self._refs[storage]:
                    del self._refs[storage]
                    self.total -= size
