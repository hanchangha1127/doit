"""GPU-owned resources. This module is imported exclusively in the inference child."""

import gc
import time
import psutil
import torch
from .memory import headroom
from .model import Decoder
from doit_dt.format import FLASH, BASE, filename


class Engine:
    def __init__(self, stats, folder, expert_dir, slots, policy, tile, settings):
        self.stats = stats
        self.folder = folder
        self.expert_dir = expert_dir
        self.slots = slots
        self.policy = policy
        self.tile = tile
        self.settings = settings
        self.engine = None

    def record_memory(self):
        if torch.cuda.is_available():
            self.stats.update(
                gpu_allocated=torch.cuda.memory_allocated(), gpu_reserved=torch.cuda.memory_reserved()
            )

    @torch.inference_mode()
    def load(self):
        start = time.perf_counter()
        torch.set_num_threads(max(1, min(6, psutil.cpu_count(logical=False) or 4)))
        print("Loading " + BASE["architecture"] + " core and compiling GPU kernels...", flush=True)
        print(f"Expert source: {self.expert_dir / filename('experts')}", flush=True)
        self.stats["expert_drive"] = self.expert_dir.anchor.rstrip("/\\") or "/"
        model = Decoder(self.folder, self.stats, self.slots or 128, expert_dir=self.expert_dir)
        self.stats["expert_stride"]=model.cache.main_stride
        model.tile = min(2048, self.tile) if FLASH else self.tile
        try:
            model.options(
                self.settings["mtp"],
                self.settings["vision"],
                self.settings["kv_bits"],
                self.settings["flash_attention"],
                self.settings["mtp_kv_bits"],
            )
            model.cache.policy = self.policy
            model.cache.warm(self.settings["mtp"], self.settings["vision"], self.slots or None)
            model.build_draft_head()
            model.chunk = 8 if FLASH else min(12, min(model.cache.bank_sizes.values()) // 10)
            if FLASH:
                from .template import prime

                prime(model, self.settings)
        except BaseException:
            model.cache.close()
            raise
        self.engine = model
        self.stats["core_loaded"] = True
        self.stats["service_load_s"] = time.perf_counter() - start
        self.record_memory()

    @torch.inference_mode()
    def change(self, new):
        if self.engine.cache.primed != (new["mtp"], new["vision"]):
            cache = self.engine.cache
            if FLASH:
                cache.reset()
            if new["mtp"] and (0, True) not in cache.bank_sizes:
                cache.reset()
            if new["vision"] and self.engine.vision is None:
                cache.reserve_host(8.3)
                torch.cuda.synchronize()
                gc.collect()
                torch.cuda.empty_cache()
                if headroom(self.stats)[0] < 5.35 * 1024**3:
                    cache.reset()
            cache.primed = None
            self.engine.options(
                new["mtp"], new["vision"], new["kv_bits"], new["flash_attention"], new["mtp_kv_bits"]
            )
            torch.cuda.empty_cache()
            if not cache.banks:
                cache.warm(new["mtp"], new["vision"], self.slots or None)
                self.engine.chunk = 8 if FLASH else min(12, min(cache.bank_sizes.values()) // 10)
            else:
                cache.restore_capacity(new["mtp"], new["vision"])
            self.engine.build_draft_head()
        torch.cuda.empty_cache()
        self.engine.configure_attention(new["kv_bits"], new["flash_attention"], new["mtp_kv_bits"])
        if FLASH and any(
            new[k] != self.settings[k]
            for k in ("kv_bits", "mtp_kv_bits", "flash_attention", "mtp", "thinking")
        ):
            from .template import prime

            prime(self.engine, new, build=False)
        self.record_memory()

    def release(self):
        if self.engine is not None:
            torch.cuda.synchronize()
            self.engine.cache.close()
            self.engine = None
            gc.collect()
            torch.cuda.empty_cache()
        self.stats.update(
            mtp_loaded=False,
            vision_loaded=False,
            cached_bytes=0,
            load_pct=0,
            ram_slots=0,
            preloaded=0,
            prefix_bytes=0,
            prefix_budget_bytes=0,
        )
        self.record_memory()
