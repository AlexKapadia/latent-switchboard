"""Download the extended agent-side data (brief 3E) at pinned revisions and verify it.

    uv run python scripts/download_traces_ext.py             # fetch what is missing, verify everything
    uv run python scripts/download_traces_ext.py --pin NAME  # maintainers: list a revision, record checksums

Only the files named in ``WANTED`` are fetched, from three public sources and without a login.
SHA-256 values are kept in ``data/checksums_traces.sha256`` under ``traces_ext/<dataset>/``.
Pinning also checks every file against the hash that the host publishes for the pinned commit
(the LFS SHA-256, or the git blob id). Files are written as bytes under
``data/raw/traces_ext/``; nothing downloaded is executed, imported or unpickled.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path, PurePosixPath

from eventjepa.traces_ext import CHECKSUM_PREFIX, CHECKSUMS, RAW_DIR, SOURCES, read_checksums, sha256_file

USER_AGENT = "research-data-script/0.1"
CHUNK = 1 << 20
MAX_TOTAL_BYTES = 2_500_000_000
BFCL = "berkeley-function-call-leaderboard/bfcl_eval/data"
# The WorkBench files are those that ``results_file`` names for run group ``revisited_2026``;
# tests/test_traces_ext.py checks that none is missing.
WANTED = {
    "swe_openhands": r"trajectories\.parquet|tools\.json|config\.toml|LICENSE|README\.md",
    "workbench_published": r"LICENSE|data/results/item_level_results\.csv\.gz|data/results/\w+/[\w.-]+_all_2026-[\w-]+\.csv\.gz",
    "bfcl_multi_turn": rf"LICENSE|{BFCL}/(README\.md|(possible_answer/)?BFCL_v4_multi_turn_\w+\.json|multi_turn_func_doc/\w+\.json)",
}


def open_url(url: str, start: int = 0):
    headers = {"User-Agent": USER_AGENT} | ({"Range": f"bytes={start}-"} if start else {})
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120)


def with_retries(action, tries: int = 8):
    for attempt in range(tries):
        try:
            return action()
        except urllib.error.HTTPError as err:
            if err.code not in (408, 429, 500, 502, 503, 504) or attempt == tries - 1:
                raise
            wait = err.headers.get("Retry-After") or ""
            time.sleep(min(int(wait) + 1, 310) if wait.isdigit() else 2**attempt)
        except OSError:
            if attempt == tries - 1:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def safe_target(dataset: str, name: str) -> Path:
    """Local path for a remote file name; refuses names that would leave the dataset folder."""
    parts = PurePosixPath(name).parts
    if dataset not in SOURCES or not parts or name.startswith("/") or ".." in parts or "\\" in name or "\n" in name:
        raise ValueError(f"unsafe file name {name!r}")
    return RAW_DIR.joinpath(dataset, *parts)


def file_url(dataset: str, name: str) -> str:
    src, path = SOURCES[dataset], urllib.parse.quote(name)
    if src["host"] == "huggingface":
        return f"https://huggingface.co/datasets/{src['repo']}/resolve/{src['revision']}/{path}"
    return f"https://raw.githubusercontent.com/{src['repo']}/{src['revision']}/{path}"


def download(dataset: str, name: str) -> Path:
    """Stream to ``<file>.part``, resuming a partial file, then rename."""
    target = safe_target(dataset, name)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")

    def attempt() -> None:
        start = partial.stat().st_size if partial.exists() else 0
        try:
            response = open_url(file_url(dataset, name), start)
        except urllib.error.HTTPError as err:
            if err.code == 416:  # nothing left to fetch; the checksum decides whether it is right
                return
            raise
        with response:
            expected = response.headers.get("Content-Length")
            got = 0
            with open(partial, "ab" if response.status == 206 else "wb") as f:
                while block := response.read(CHUNK):
                    f.write(block)
                    got += len(block)
            if expected is not None and int(expected) != got:
                raise OSError(f"short read of {name}")

    with_retries(attempt)
    partial.replace(target)
    return target


def list_revision(dataset: str) -> list[dict]:
    """Wanted files of the pinned revision with size and published hash."""
    src = SOURCES[dataset]
    if src["host"] == "huggingface":
        url = f"https://huggingface.co/api/datasets/{src['repo']}/tree/{src['revision']}?recursive=true&limit=1000"
        kind, tree = "file", lambda body: body
    else:
        url = f"https://api.github.com/repos/{src['repo']}/git/trees/{src['revision']}?recursive=1"
        kind, tree = "blob", lambda body: body["tree"]

    def attempt() -> object:
        with open_url(url) as response:
            return json.loads(response.read())

    body = with_retries(attempt)
    if isinstance(body, dict) and body.get("truncated"):
        raise ValueError("the file list is incomplete")
    return [
        {"path": e["path"], "size": e["size"], "blob": e.get("oid") or e.get("sha"), "sha256": (e.get("lfs") or {}).get("oid")}
        for e in tree(body) if e["type"] == kind and re.fullmatch(WANTED[dataset], e["path"])
    ]


def matches_published_hash(path: Path, entry: dict) -> bool:
    if path.stat().st_size != entry["size"]:
        return False
    if entry["sha256"]:
        return sha256_file(path) == entry["sha256"]
    body = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(body) + body).hexdigest() == entry["blob"]


def pin(dataset: str) -> None:
    entries = list_revision(dataset)
    total = sum(e["size"] for e in entries)
    print(f"{dataset}: {len(entries)} files, {total:,} bytes")
    if total > MAX_TOTAL_BYTES:
        sys.exit("larger than the download budget; stopping")
    lines = CHECKSUMS.read_text(encoding="utf-8").splitlines()
    known = read_checksums()
    for entry in entries:
        path = safe_target(dataset, entry["path"])
        if not (path.exists() and matches_published_hash(path, entry)):
            path = download(dataset, entry["path"])
            if not matches_published_hash(path, entry):
                raise ValueError(f"{path} does not match the hash published for the revision")
        key, digest = f"{CHECKSUM_PREFIX}/{dataset}/{entry['path']}", sha256_file(path)
        if known.get(key, digest) != digest:
            raise ValueError(f"{key} is already recorded with another checksum")
        if key not in known:
            lines.append(f"{digest}  {key}")
    CHECKSUMS.write_text("\n".join(lines) + "\n", encoding="utf-8")  # existing lines are kept as they are


def fetch_and_verify(datasets: list[str]) -> int:
    bad = 0
    for dataset in datasets:
        prefix = f"{CHECKSUM_PREFIX}/{dataset}/"
        wanted = {k.removeprefix(prefix): v for k, v in read_checksums().items() if k.startswith(prefix)}
        states = []
        for name, digest in wanted.items():
            path = safe_target(dataset, name)
            if path.exists() and sha256_file(path) == digest:
                states.append("present")
            elif sha256_file(download(dataset, name)) == digest:
                states.append("downloaded")
            else:
                states.append("MISMATCH")
                print("checksum mismatch:", name)
        counts = ", ".join(f"{states.count(s)} {s}" for s in ("present", "downloaded", "MISMATCH"))
        print(f"{dataset} @ {SOURCES[dataset]['revision'][:12]}: {len(wanted)} files: {counts}")
        bad += states.count("MISMATCH") + (not wanted)
    return 1 if bad else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("datasets", nargs="*", help=f"default: all of {', '.join(SOURCES)}")
    parser.add_argument("--pin", action="store_true", help="record checksums for the pinned revision")
    args = parser.parse_args()
    datasets = args.datasets or list(SOURCES)
    if set(datasets) - set(SOURCES):
        parser.error(f"unknown dataset {sorted(set(datasets) - set(SOURCES))}")
    if args.pin:
        for dataset in datasets:
            pin(dataset)
    return fetch_and_verify(datasets)


if __name__ == "__main__":
    sys.exit(main())
