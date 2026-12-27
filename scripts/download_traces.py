"""Download the public agent-trace datasets at pinned revisions and verify them.

    uv run python scripts/download_traces.py             # fetch what is missing, verify everything
    uv run python scripts/download_traces.py --pin NAME  # maintainers: list a revision and record checksums

The list of files and their SHA-256 come from ``data/checksums_traces.sha256``. Pinning also
checks every file against the hash the Hugging Face API publishes for the pinned commit (the
LFS SHA-256, or the git blob id for small files). Files are only ever written as bytes under
``data/raw/traces/``; nothing downloaded is executed, imported or unpickled.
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
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

from eventjepa.traces import CHECKSUMS, RAW_DIR, SOURCES, read_checksums, sha256_file

USER_AGENT = "research-data-script/0.1"
HOST = "https://huggingface.co"
MAX_TOTAL_BYTES = 1_500_000_000


def fetch(url: str, tries: int = 8) -> tuple[bytes, dict]:
    """GET with retries; waits as asked when the server rate-limits."""
    for attempt in range(tries):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=120) as response:
                body = response.read()
                expected = response.headers.get("Content-Length")
                if expected is not None and int(expected) != len(body):
                    raise OSError(f"short read from {url}")
                return body, dict(response.headers)
        except urllib.error.HTTPError as err:
            if err.code not in (408, 429, 500, 502, 503, 504) or attempt == tries - 1:
                raise
            reset = re.search(r"t=(\d+)", err.headers.get("RateLimit", ""))
            wait = err.headers.get("Retry-After") or (reset.group(1) if reset else "")
            time.sleep(min(int(wait) + 1, 310) if wait.isdigit() else 2**attempt)
        except OSError:
            if attempt == tries - 1:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def safe_target(dataset: str, name: str) -> Path:
    """Local path for a remote file name; refuses names that would leave the dataset folder."""
    parts = PurePosixPath(name).parts
    if not parts or name.startswith("/") or ".." in parts or "\\" in name or "\n" in name:
        raise ValueError(f"unsafe file name {name!r}")
    return RAW_DIR.joinpath(dataset, *parts)


def download(dataset: str, name: str) -> Path:
    src = SOURCES[dataset]
    target = safe_target(dataset, name)
    url = f"{HOST}/datasets/{src['repo']}/resolve/{src['revision']}/{urllib.parse.quote(name)}"
    body, _ = fetch(url)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    partial.write_bytes(body)
    partial.replace(target)
    return target


def list_revision(dataset: str) -> list[dict]:
    """Every file of the pinned revision, following the API's pagination."""
    src = SOURCES[dataset]
    url = f"{HOST}/api/datasets/{src['repo']}/tree/{src['revision']}?recursive=true&limit=1000"
    files: list[dict] = []
    while url:
        body, headers = fetch(url)
        files += [entry for entry in json.loads(body) if entry["type"] == "file"]
        link = {k.lower(): v for k, v in headers.items()}.get("link", "")
        match = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = match.group(1) if match else ""
        if url and not url.startswith(HOST + "/"):
            raise ValueError(f"unexpected pagination host in {url}")
    return [f for f in files if f["path"] != ".gitattributes"]


def matches_published_hash(path: Path, entry: dict) -> bool:
    if "lfs" in entry:
        return sha256_file(path) == entry["lfs"]["oid"]
    body = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(body) + body).hexdigest() == entry["oid"]


def pin(dataset: str) -> None:
    entries = list_revision(dataset)
    total = sum(e["size"] for e in entries)
    print(f"{dataset}: {len(entries)} files, {total:,} bytes")
    if total > MAX_TOTAL_BYTES:
        sys.exit("larger than the download budget; stopping")

    def one(entry: dict) -> tuple[str, str]:
        path = safe_target(dataset, entry["path"])
        if not (path.exists() and matches_published_hash(path, entry)):
            path = download(dataset, entry["path"])
            if not matches_published_hash(path, entry):
                raise ValueError(f"{path} does not match the hash published for the revision")
        return f"{dataset}/{entry['path']}", sha256_file(path)

    with ThreadPoolExecutor(12) as pool:
        found = dict(pool.map(one, entries))
    known = read_checksums() if CHECKSUMS.exists() else {}
    known = {k: v for k, v in known.items() if k.split("/", 1)[0] != dataset} | found
    CHECKSUMS.write_text("".join(f"{known[k]}  {k}\n" for k in sorted(known)), encoding="utf-8")


def fetch_and_verify(datasets: list[str]) -> int:
    wanted = {k: v for k, v in read_checksums().items() if k.split("/", 1)[0] in datasets}

    def one(item: tuple[str, str]) -> tuple[str, str]:
        key, digest = item
        dataset, name = key.split("/", 1)
        path = safe_target(dataset, name)
        if path.exists() and sha256_file(path) == digest:
            return key, "present"
        return key, "downloaded" if sha256_file(download(dataset, name)) == digest else "MISMATCH"

    with ThreadPoolExecutor(12) as pool:
        states = dict(pool.map(one, wanted.items()))
    for dataset in datasets:
        mine = [s for k, s in states.items() if k.split("/", 1)[0] == dataset]
        counts = ", ".join(f"{mine.count(s)} {s}" for s in ("present", "downloaded", "MISMATCH"))
        print(f"{dataset} @ {SOURCES[dataset]['revision'][:12]}: {len(mine)} files: {counts}")
    bad = [k for k, s in states.items() if s == "MISMATCH"]
    for key in bad:
        print("checksum mismatch:", key)
    missing = [d for d in datasets if not any(k.startswith(d + "/") for k in wanted)]
    for dataset in missing:
        print("no checksums recorded for", dataset)
    return 1 if bad or missing else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("datasets", nargs="*", help=f"default: all of {', '.join(SOURCES)}")
    parser.add_argument("--pin", action="store_true", help="record checksums for the pinned revision")
    args = parser.parse_args()
    datasets = args.datasets or list(SOURCES)
    unknown = set(datasets) - set(SOURCES)
    if unknown:
        parser.error(f"unknown dataset {sorted(unknown)}")
    if args.pin:
        for dataset in datasets:
            pin(dataset)
    return fetch_and_verify(datasets)


if __name__ == "__main__":
    sys.exit(main())
