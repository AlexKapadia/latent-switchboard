"""Download WorkBench at a pinned commit, unpack it and record checksums.

    uv run python testbed/fetch_workbench.py

Re-running verifies an existing copy instead of downloading again.
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "49c7dfd00c03d384ec59ea57374f50b766aa5613"
URL = f"https://codeload.github.com/olly-styles/WorkBench/tar.gz/{COMMIT}"
DEST = ROOT / "data" / "raw" / "workbench"
REPO = DEST / f"WorkBench-{COMMIT}"
CHECKSUMS = Path(__file__).resolve().parent / "workbench_checksums.json"
SKIP = ("data/results/",)  # published model outputs, large and not needed


def digest_tree(repo: Path) -> dict[str, str]:
    return {
        p.relative_to(repo).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(repo.rglob("*"))
        if p.is_file() and "__pycache__" not in p.parts
    }


def main() -> int:
    if not REPO.exists():
        request = urllib.request.Request(URL, headers={"User-Agent": "research-testbed-script/0.1"})
        blob = urllib.request.urlopen(request, timeout=120).read()
        DEST.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
            members = [
                m for m in tar.getmembers()
                if m.isfile() and not m.name.split("/", 1)[-1].startswith(SKIP)
            ]
            tar.extractall(DEST, members=members, filter="data")
        print(f"downloaded {len(blob)} bytes, kept {len(members)} files")
    files = digest_tree(REPO)
    if CHECKSUMS.exists():
        recorded = json.loads(CHECKSUMS.read_text())
        if recorded["commit"] != COMMIT or recorded["files"] != files:
            print("checksum mismatch against testbed/workbench_checksums.json", file=sys.stderr)
            return 1
        print(f"verified {len(files)} files at {COMMIT}")
    else:
        CHECKSUMS.write_text(json.dumps({"commit": COMMIT, "url": URL, "files": files}, indent=1) + "\n")
        print(f"recorded {len(files)} checksums")
    return 0


if __name__ == "__main__":
    sys.exit(main())
