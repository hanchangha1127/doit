"""Exercise host cache shrink, MTP protection and gradual recovery without GPU allocation."""

import unittest
from collections import OrderedDict
from types import SimpleNamespace
from unittest.mock import patch
from doit_dt.format import MAIN_SLOTS
from doit_runtime.cache import ExpertCache, GIB


class HostTests(unittest.TestCase):
    def test_recovery(self):
        obj = ExpertCache.__new__(ExpertCache)
        obj.auto = True
        obj.policy = "adaptive"
        obj.stats = {}
        obj.tables = {}
        obj.direct = set()
        obj.banks = {(5, False): None}
        obj.bank_sizes = {(5, False): 261}
        obj.ram = OrderedDict([(MAIN_SLOTS, 1), (7, 2), (8, 3)])
        self.assertEqual(obj.pop_victim(), (7, 2))
        with (
            patch("doit_runtime.cache.torch.cuda.memory_allocated", return_value=0),
            patch("doit_runtime.cache.psutil.virtual_memory") as memory,
        ):
            for available, want in [(3, 0), (5, 0), (8, 128), (6, 0)]:
                obj.last_pressure = -1
                memory.return_value = SimpleNamespace(available=available * GIB)
                obj.pressure()
                self.assertEqual(obj.ram_limit, want)
                self.assertEqual(len(obj.ram), 0)
