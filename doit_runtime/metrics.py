"""Read utilization through OS counters without shelling out to diagnostic utilities."""

import ctypes as c
import os
from pathlib import Path
import sys
import threading


def average_tg(generated, elapsed, ttft):
    """Throughput over all committed token intervals, excluding prompt and first-token time."""
    seconds = elapsed - ttft
    return (generated - 1) / seconds if generated > 1 and seconds > 0 else None


class Value(c.Structure):
    _fields_ = [("status", c.c_uint32), ("value", c.c_double)]


class Item(c.Structure):
    _fields_ = [("name", c.c_wchar_p), ("data", Value)]


class PDH:
    """Maximum utilization of this process's compute/3D engines, excluding copy engines."""

    def __init__(self):
        self.api = c.WinDLL("pdh")
        self.query = c.c_void_p()
        self.counter = c.c_void_p()
        if self.api.PdhOpenQueryW(None, 0, c.byref(self.query)):
            raise OSError("Cannot open performance counters")
        if self.api.PdhAddEnglishCounterW(
            self.query, r"\GPU Engine(*)\Utilization Percentage", 0, c.byref(self.counter)
        ):
            self.close()
            raise OSError("No GPU performance counters")
        self.memory = {}
        for key, metric in (("dedicated_used", "Dedicated Usage"), ("shared_used", "Shared Usage")):
            counter = c.c_void_p()
            if not self.api.PdhAddEnglishCounterW(
                self.query, "\\GPU Process Memory(*)\\" + metric, 0, c.byref(counter)
            ):
                self.memory[key] = counter
        self.api.PdhCollectQueryData(self.query)

    def close(self):
        self.api.PdhCloseQuery(self.query)

    def sample(self, stats=None):
        if self.api.PdhCollectQueryData(self.query):
            return None
        if stats is not None:
            for key, counter in self.memory.items():
                stats[key] = self.read(counter, False)
        return self.read(self.counter, True)

    def read(self, counter, util):
        size, count = c.c_uint32(), c.c_uint32()
        args = counter, 0x200, c.byref(size), c.byref(count)
        self.api.PdhGetFormattedCounterArrayW(*args, None)
        if size.value == 0:
            return None
        buf = c.create_string_buffer(size.value)
        if self.api.PdhGetFormattedCounterArrayW(*args, buf):
            return None
        entries = (Item * count.value).from_buffer(buf)
        prefix = f"pid_{os.getpid()}_"
        values = [
            entry.data.value
            for entry in entries
            if entry.name
            and entry.name.startswith(prefix)
            and entry.data.status in (0, 1)
            and (not util or "engtype_3D" in entry.name or "engtype_Compute" in entry.name)
        ]
        return max(values, default=None) if util else int(sum(values)) if values else None


class Sysfs:
    def __init__(self):
        self.paths = list(Path("/sys/class/drm").glob("card[0-9]*/device/gpu_busy_percent"))

    def sample(self, stats=None):
        return max((float(p.read_text().strip()) for p in self.paths), default=None)

    def close(self):
        pass


class Monitor:
    def __init__(self, stats):
        self.stats = stats
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.stats["gpu_scope"] = (
            "Process · busiest compute/3D engine" if sys.platform == "win32" else "Device · DRM busy"
        )

    def run(self):
        try:
            source = PDH() if sys.platform == "win32" else Sysfs()
        except OSError:
            self.stats["gpu_busy"] = None
            return
        try:
            while not self.stop.wait(0.5):
                try:
                    value = source.sample(self.stats)
                except (OSError, ValueError):
                    value = None
                self.stats["gpu_busy"] = None if value is None else round(value, 1)
                phase = self.stats.get("phase")
                if phase in ("prefill", "decode", "thinking") and value is not None:
                    mode = "prefill" if phase == "prefill" else "decode"
                    key = mode + "_gpu_samples"
                    n = self.stats.get(key, 0)
                    self.stats[mode + "_gpu_average"] = (
                        (self.stats.get(mode + "_gpu_average", 0) * n) + value
                    ) / (n + 1)
                    self.stats[key] = n + 1
                    self.stats[mode + "_gpu_above80"] = self.stats.get(mode + "_gpu_above80", 0) + int(
                        value >= 80
                    )
        finally:
            source.close()
