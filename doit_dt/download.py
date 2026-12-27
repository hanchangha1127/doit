"""Fetch only the ten pinned public files, with resume, integrity checks and no user tokens."""

import concurrent.futures
import hashlib
import os
from pathlib import Path
import time
from urllib.request import Request, urlopen

from .format import FILES, MANIFEST, require


def download(folder: Path, workers=4):
    folder.mkdir(parents=True, exist_ok=True)

    def fetch(item):
        name, entry = item
        output = folder / name
        temp = folder / (name + ".part")
        url = "https://huggingface.co/{id}/resolve/{sha}/".format(**MANIFEST) + name
        size = entry["size"]

        def hasher():
            return hashlib.sha256() if "lfs" in entry else hashlib.sha1(f"blob {size}\0".encode())

        expected = entry["lfs"]["sha256"] if "lfs" in entry else entry["blobId"]

        def digest(path):
            h = hasher()
            with path.open("rb") as fp:
                while data := fp.read(8 << 20):
                    h.update(data)
            return h.hexdigest()

        if output.exists():
            require(
                output.stat().st_size == size and digest(output) == expected,
                f"Refusing to overwrite mismatched existing file: {output}",
            )
            print(f"OK {name}", flush=True)
            return
        require(not temp.is_symlink(), f"Refusing symbolic link {temp}")
        failures = 0
        with temp.open("ab") as fp:
            while fp.tell() < size:
                pos = fp.tell()
                request = Request(
                    url, headers={"Accept-Encoding": "identity", "User-Agent": "doit-nano/1.0"}
                )
                if pos:
                    request.add_header("Range", f"bytes={pos}-")
                try:
                    with urlopen(request, timeout=90) as r:
                        if pos or r.status == 206:
                            require(
                                r.status == 206
                                and r.headers.get("Content-Range") == f"bytes {pos}-{size - 1}/{size}",
                                f"Wrong resume range for {name}",
                            )
                        elif r.status != 200:
                            raise IOError("Bad HTTP status")
                        while block := r.read(4 << 20):
                            require(fp.tell() + len(block) <= size, "Response exceeds expected length")
                            fp.write(block)
                            failures = 0
                        if pos == fp.tell():
                            raise IOError("Empty response")
                except (OSError, TimeoutError) as exc:
                    failures += 1
                    if failures > 8:
                        raise
                    print(f"Retry {name} at {fp.tell()}: {type(exc).__name__}", flush=True)
                    time.sleep(min(2**failures, 30))
            fp.flush()
            os.fsync(fp.fileno())
        require(
            temp.stat().st_size == size and digest(temp) == expected,
            f"Incorrect download. Inspect {temp} before resuming.",
        )
        require(not output.exists(), f"Output appeared while downloading: {output}")
        temp.rename(output)
        print(f"Verified {name}", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(fetch, FILES.items()))
