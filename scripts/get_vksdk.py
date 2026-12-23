"""Fetch only the locked build dependencies into work/. Run via uv with zstandard and requests."""

import hashlib
import io
import json
import tarfile
import zipfile
from pathlib import Path

import requests
import zstandard


def main():
    lock = Path(__file__).with_name("vksdk.json")
    dst = lock.resolve().parents[1] / "work/vksdk"
    dst.mkdir(parents=True, exist_ok=True)
    for path, sha in json.loads(lock.read_text()).items():
        print(path, flush=True)
        r = requests.get("https://conda.anaconda.org/conda-forge/" + path, timeout=60)
        r.raise_for_status()
        if hashlib.sha256(r.content).hexdigest() != sha:
            raise ValueError(path)
        with zipfile.ZipFile(io.BytesIO(r.content)) as archive:
            (pkg,) = [n for n in archive.namelist() if n.startswith("pkg-")]
            with (
                archive.open(pkg) as src,
                zstandard.ZstdDecompressor().stream_reader(src) as stream,
                tarfile.open(fileobj=stream, mode="r|") as t,
            ):
                for m in t:
                    if m.name.startswith("Library/") and m.isfile():
                        t.extract(m, dst, filter="data")


if __name__ == "__main__":
    main()
