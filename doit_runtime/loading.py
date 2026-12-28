"""Bounded, sequential read-ahead for large Flash core tensors."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import torch


class Ahead:
    """Overlap SSD reads with hashing and transfer without bypassing either."""

    def __init__(self, part, chunk=16 << 20):
        self.part = part
        self.chunk = chunk
        self.buffers = torch.empty((3, chunk), dtype=torch.uint8, pin_memory=True)
        self.fences = [None] * 3
        self.queue = ThreadPoolExecutor(1, thread_name_prefix="dt-core")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.queue.shutdown(wait=True)
        for fence in self.fences:
            if fence is not None:
                fence.synchronize()

    def load(self, dest, offset):
        digest = hashlib.sha256()

        def submit(j):
            i = j % len(self.buffers)
            if self.fences[i] is not None:
                self.fences[i].synchronize()
            start = j * self.chunk
            out = dest[start : start + self.chunk]
            buf = self.buffers[i, : out.numel()]
            job = self.queue.submit(self.part.read_into, offset + start, buf.numpy())
            return i, buf, out, job

        blocks = (dest.numel() + self.chunk - 1) // self.chunk
        if blocks:
            pending = submit(0)
        for j in range(blocks):
            i, buf, out, job = pending
            if j + 1 < blocks:
                pending = submit(j + 1)
            job.result()
            digest.update(buf.numpy())
            out.copy_(buf, non_blocking=True)
            self.fences[i] = torch.cuda.current_stream().record_event()
        return digest.hexdigest()
