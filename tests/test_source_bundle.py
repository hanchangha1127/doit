"""Portable runtime assets and synthetic reports must travel with the source bundle."""

import json
import posixpath
import re
import tempfile
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

import source_archive


class SourceBundleTests(TestCase):
    def test_required_assets_and_local_report_links(self):
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "source.zip"
            with redirect_stdout(StringIO()):
                source_archive.archive(dest)
            with ZipFile(dest) as bundle:
                paths = set(bundle.namelist())
                self.assertEqual(len(paths), len(bundle.namelist()))
                for launcher in ("doit.cmd", "run.sh", "run.ps1"):
                    self.assertIn(f"doit/{launcher}", paths)
                self.assertIn(b"\r\n", bundle.read("doit/doit.cmd"))
                for profile in ("nano", "flash"):
                    name = f"doit/doit_dt/{profile}_pq_books.json"
                    self.assertEqual(set(json.loads(bundle.read(name))), {"0", "1"})
                    self.assertIn(f"doit/doit_dt/{profile}_source.json", paths)
                for source in ("mxfp4.hip", "prefill.hip", "flash.hip"):
                    self.assertIn(f"doit/doit_runtime/{source}", paths)
                for name in paths:
                    self.assertNotIn("/.runtime/", name)
                    self.assertFalse(name.endswith((".dt", ".safetensors", ".log", ".jsonl")))
                    if name.endswith(".md"):
                        text = bundle.read(name).decode("utf8")
                        for link in re.findall(r"\]\(([^)]+\.json)\)", text):
                            if "://" not in link:
                                ref = posixpath.join(posixpath.dirname(name), link)
                                self.assertIn(posixpath.normpath(ref), paths)

    def test_export_omits_local_paths_without_changing_measurements_or_original(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            report = root / "reports" / "native-baseline-long.json"
            report.parent.mkdir()
            data = {"folder": "/models", "expert_dir": "/local-copy", "ttft": 1.25}
            report.write_text(json.dumps(data), encoding="utf8")
            with patch.object(source_archive, "ROOT", root):
                exported = source_archive.source_bytes(report)
            self.assertEqual(json.loads(exported), {"ttft": 1.25})
            self.assertEqual(json.loads(report.read_bytes()), data)
