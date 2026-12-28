"""Local model discovery without instantiating a GPU context."""

import tempfile
import unittest
from pathlib import Path
from doit_runtime.catalog import discover, inspect_set
from server import DEFAULT_FOLDER, Service


class Catalog(unittest.TestCase):
    def test_incomplete(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "fake"
            d.mkdir()
            with self.assertRaises(ValueError):
                discover(d)
            (d / "nano-core.dt").write_bytes(b"not a DT file")
            with self.assertRaises(ValueError):
                inspect_set(d, "doit-nano")

    @unittest.skipUnless(
        (DEFAULT_FOLDER.parent / "NemoChonk-Flash-422B-A24B-Preview-DT-Native").is_dir()
        and DEFAULT_FOLDER.is_dir(),
        "requires both real model sets",
    )
    def test_both_real_headers(self):
        catalog = discover(DEFAULT_FOLDER)
        self.assertTrue({"doit-flash", "doit-nano"} <= set(catalog))
        self.assertEqual(catalog["doit-flash"].size, "422B")
        self.assertNotEqual(catalog["doit-flash"].folder, catalog["doit-nano"].folder)
        self.assertNotIn("folder", catalog["doit-flash"].public())
        service = Service(DEFAULT_FOLDER, 0, 8080, "adaptive", initial="doit-flash")
        try:
            self.assertEqual(service.installation.id, "doit-flash")
            self.assertFalse(service.loaded())
        finally:
            service.executor.shutdown()
