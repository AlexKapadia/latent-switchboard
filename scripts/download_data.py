"""Download the public event logs, and verify them.

    uv run python scripts/download_data.py            # everything
    uv run python scripts/download_data.py bpic2012   # one dataset

Idempotent: a file that is present and matches its recorded SHA-256 is not fetched again. A
file that does not match is an error and is never overwritten silently.

Source. The DOIs resolve to 4TU.ResearchData. The files come from 4TU's own deposit on
Figshare (article numbers are those in the DOI registration at DataCite). Each file must
match the size and MD5 that the deposit publishes, and then the SHA-256 in
``data/checksums.sha256``; a new file is added to that list only after the MD5 matched.
Downloaded files are data: nothing in them is ever executed.
"""

from __future__ import annotations

import hashlib
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CHECKSUMS = ROOT / "data" / "checksums.sha256"
USER_AGENT = "research-data-script/0.1"
URL = "https://ndownloader.figshare.com/files/{}"
RETRIES = 3
# Used only when the deposit's file host fails: Internet Archive captures of the official 4TU
# download URLs, by Figshare file number. The size and MD5 published by 4TU still decide.
# Only captures that were checked to be complete are listed.
ARCHIVE = {
    24027287: "https://web.archive.org/web/20230307164316if_/https://data.4tu.nl/ndownloader/files/24027287",
    24061976: "https://web.archive.org/web/20220929005834id_/https://data.4tu.nl/ndownloader/files/24061976",
    24018146: "https://web.archive.org/web/20230107233911id_/https://data.4tu.nl/ndownloader/files/24018146",
}
# Last resort, used when the deposit host and the archive both fail: a public copy of the same
# file elsewhere, pinned to a commit. The file is still accepted only on 4TU's size and MD5.
MIRROR = {
    24044117: "https://media.githubusercontent.com/media/linde9821/epa-visualizer/91140284cb9a58ce1b14ba15c1db3dce5d31e0a9/data/eventlogs/BPI%20Challenge%202017.xes.gz",
}

# dataset: [(file name, Figshare file number, size in bytes, published MD5)]
FILES = {
    "bpic2012": [("BPI_Challenge_2012.xes.gz", 24027287, 3342406, "74c7ba9aba85bfcb181a22c9d565e5b5")],
    "bpic2017": [("BPI Challenge 2017.xes.gz", 24044117, 29658747, "10b37a2f78e870d78406198403ff13d2")],
    "sepsis": [("Sepsis Cases - Event Log.xes.gz", 24061976, 202508, "b5671166ac71eb20680d3c74616c43d2")],
    "traffic_fines": [
        ("Road_Traffic_Fine_Management_Process.xes.gz", 24018146, 3454978, "dc4cae9a592938af92932ca6c043baeb")
    ],
    "hospital_billing": [
        ("Hospital Billing - Event Log.xes.gz", 24058772, 6615825, "2784619352be170e01c0a65594539972")
    ],
    "bpic2015": [
        ("BPIC15_1.xes", 24063818, 41227060, "6c8a04d566eef571cf0aaf7b6f70310b"),
        ("BPIC15_2.xes", 24044639, 34423078, "f271dc579cee2c067bf2d8d2b8b45162"),
        ("BPIC15_3.xes", 24076154, 46768886, "7fee0bd0bfb8169cb2f91f2c77d2598e"),
        ("BPIC15_4.xes", 24045332, 36998010, "fac8a0d1d7ee074c2780bc75b9154c6a"),
        ("BPIC15_5.xes", 24069341, 46039768, "25fbd274fa1cd1c447bab98e22816359"),
    ],
}


def digest(path: Path, algorithm: str) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, algorithm).hexdigest()


def read_checksums(path: Path = CHECKSUMS) -> dict[str, str]:
    """``sha256sum`` format: digest, two spaces, path relative to ``data/``."""
    if not path.exists():
        return {}
    pairs = (line.split("  ", 1) for line in path.read_text().splitlines() if line.strip())
    return {name: sha for sha, name in pairs}


def fetch(url: str, part: Path) -> None:
    for attempt in range(1, RETRIES + 1):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=120) as r, part.open("wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            return
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            if attempt == RETRIES:
                raise
            wait = 10 * 2 ** (attempt - 1)
            print(f"  {error}; retry {attempt} in {wait} s", flush=True)
            time.sleep(wait)


def ensure(dataset: str, name: str, number: int, size: int, md5: str, known: dict[str, str]) -> None:
    path = RAW / dataset / name
    key = f"raw/{dataset}/{name}"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(name + ".part")
        print(f"fetching {key}", flush=True)
        try:
            fetch(URL.format(number), part)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            if number in ARCHIVE:
                print(f"  deposit host failed ({error}); using the Internet Archive capture", flush=True)
                fetch(ARCHIVE[number], part)
            elif number in MIRROR:
                print(f"  deposit host failed ({error}); using the pinned public copy", flush=True)
                fetch(MIRROR[number], part)
            else:
                raise
        got = (part.stat().st_size, digest(part, "md5"))
        if got != (size, md5):
            part.unlink()
            raise SystemExit(f"{key}: got size and MD5 {got}, the deposit publishes {(size, md5)}")
        part.rename(path)
    sha = digest(path, "sha256")
    if key in known:
        if sha != known[key]:
            raise SystemExit(f"{key}: SHA-256 is {sha}, expected {known[key]}. Delete the file to refetch.")
    elif digest(path, "md5") != md5:
        raise SystemExit(f"{key}: MD5 does not match the deposit. Delete the file to refetch.")
    else:
        known[key] = sha
        CHECKSUMS.write_text("".join(f"{s}  {k}\n" for k, s in sorted(known.items())))
        print(f"recorded {key}")
    print(f"ok {key} {path.stat().st_size} {sha}", flush=True)


def main(names: list[str]) -> None:
    unknown = set(names) - set(FILES)
    if unknown:
        raise SystemExit(f"unknown datasets {sorted(unknown)}; choose from {sorted(FILES)}")
    known = read_checksums()
    failed = []
    for dataset in names or FILES:
        for entry in FILES[dataset]:
            try:
                ensure(dataset, *entry, known)
            except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
                failed.append(f"{dataset}/{entry[0]}: {error}")
    if failed:
        raise SystemExit("could not download:\n  " + "\n  ".join(failed))


if __name__ == "__main__":
    main(sys.argv[1:])
