"""Download the extended set of public event logs, and verify them.

    uv run python scripts/download_data_ext.py            # everything
    uv run python scripts/download_data_ext.py bpic2019   # one dataset

Same rules as ``download_data.py``, whose helpers are used: a file is accepted only if its
size and MD5 equal those that 4TU's deposit publishes (read from the public API of the deposit
on 2026-12-27); its SHA-256 is then appended to ``data/checksums.sha256`` and checked on every
later run. Files that are present and match are not fetched again.

Routes, in order: the deposit's file host; the 4TU site; an Internet Archive capture of the
4TU address; a public copy on GitHub pinned to a commit. The route that worked is printed, and
appended to ``data/raw/routes_ext.tsv``. Downloaded files are data: nothing in them is executed.
"""

from __future__ import annotations

import gzip
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_data import CHECKSUMS, FILES as BASE_FILES, RAW, USER_AGENT, digest, read_checksums  # noqa: E402

HOSTS = ("https://ndownloader.figshare.com/files/{}", "https://data.4tu.nl/ndownloader/files/{}")
ARCHIVE = "https://web.archive.org/web/{}id_/https://data.4tu.nl/ndownloader/files/{}"
COPY = (
    "https://media.githubusercontent.com/media/Gength/generalization_analysis/"
    "82d076ea0bb77c1164e6990b33b1f102540dacdc/data/"
)
ERRORS = (urllib.error.URLError, TimeoutError, ConnectionError, EOFError, gzip.BadGzipFile)


@dataclass(frozen=True)
class Item:
    name: str
    number: int  # Figshare file number
    size: int
    md5: str
    capture: str | None = None  # timestamp of an Internet Archive capture that may be complete
    copy: str | None = None  # path in the public copy
    copy_gzipped: bool = False  # the copy is a gzip of the published file; checked after unpacking


def _base(dataset: str, copies: list[str]) -> tuple[Item, ...]:
    return tuple(Item(*entry, copy=c) for entry, c in zip(BASE_FILES[dataset], copies, strict=True))


FILES: dict[str, tuple[Item, ...]] = {
    "hospital_billing": _base("hospital_billing", [
        "Hospital%20Billing%20-%20Event%20Log_1_all/Hospital%20Billing%20-%20Event%20Log.xes.gz"
    ]),
    "bpic2019": (
        Item("BPI_Challenge_2019.xes", 24072995, 728558522, "4eb909242351193a61e1c15b9c3cc814",
             copy="BPI-Challenge_2019/BPI_Challenge_2019.xes.gz", copy_gzipped=True),
    ),
    "bpic2015": _base("bpic2015", [f"BPI-Challenge_2015/Municipality_log_{i}.xes" for i in range(1, 6)]),
    "bpic2020_domestic": (
        Item("DomesticDeclarations.xes.gz", 24031811, 933930, "6a78c39491498363ce4788e0e8ca75ef",
             "20220924214915", "BPI-Challenge_2020/DomesticDeclarations.xes.gz"),
    ),
    "bpic2020_international": (
        Item("InternationalDeclarations.xes.gz", 24023492, 1581144, "1ec65e046f70bb399cc6d2c154cd615a",
             copy="BPI-Challenge_2020/InternationalDeclarations.xes.gz"),
    ),
    "bpic2020_prepaid": (
        Item("PrepaidTravelCost.xes.gz", 24043835, 370047, "b6ab8ee749e2954f09a4fef030960598",
             "20230127090255", "BPI-Challenge_2020/PrepaidTravelCost.xes.gz"),
    ),
    "bpic2020_payments": (
        Item("RequestForPayment.xes.gz", 24061154, 696896, "2eb4dd20e70b8de4e32cc3c239bde7f2",
             "20220703114247", "BPI-Challenge_2020/RequestForPayment.xes.gz"),
    ),
    "bpic2020_permits": (
        Item("PermitLog.xes.gz", 24075929, 1938192, "b6e9ff00d946f6ad4c91eb6fb550aee4",
             copy="BPI-Challenge_2020/PermitLog.xes.gz"),
    ),
    "bpic2018": (
        Item("BPI Challenge 2018.xes.gz", 24025820, 158270992, "66e54ddaa6b50d81a0166766d6f7a5d4",
             copy="BPI-Challenge_2018/BPI%20Challenge%202018.xes.gz"),
    ),
    "bpic2011": (
        Item("Hospital_log.xes.gz", 24073733, 2384410, "482adef27906fb3f0b66989798edd987",
             copy="BPI-Challenge_2011/Hospital_log.xes.gz"),
    ),
    "helpdesk": (Item("finale.csv", 23993303, 3271588, "a91d74377c55be5cbdfda05dae69db30"),),
}


def routes(item: Item) -> list[tuple[str, str, bool]]:
    """(name, address, whether the bytes must be gunzipped), in the order they are tried."""
    out = [("deposit host", HOSTS[0].format(item.number), False), ("4TU site", HOSTS[1].format(item.number), False)]
    if item.capture:
        out.append(("Internet Archive capture", ARCHIVE.format(item.capture, item.number), False))
    if item.copy:
        out.append(("public copy", COPY + item.copy, item.copy_gzipped))
    return out


def fetch(url: str, part: Path, size: int, gunzip: bool = False) -> None:
    """Write at most ``size + 1`` bytes: enough to see that a file is too long, and a bound on
    what a compressed stream can expand to."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=120) as reply, part.open("wb") as f:
        source = gzip.GzipFile(fileobj=reply) if gunzip else reply
        left = size + 1
        while left and (chunk := source.read(min(1 << 20, left))):
            f.write(chunk)
            left -= len(chunk)


def obtain(dataset: str, item: Item) -> str:
    """Try every route; return the name of the one whose bytes match. Leaves nothing behind
    when none does."""
    path = RAW / dataset / item.name
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    problems = []
    for name, url, gunzip in routes(item):
        try:
            fetch(url, part, item.size, gunzip)
            got = part.stat().st_size, digest(part, "md5")
            if got == (item.size, item.md5):
                part.rename(path)
                return f"{name}\t{url}"
            problems.append(f"{name}: size and MD5 {got}")
        except ERRORS as error:
            problems.append(f"{name}: {error}")
        finally:
            part.unlink(missing_ok=True)
    raise LookupError("; ".join(problems))


def ensure(dataset: str, item: Item, known: dict[str, str]) -> None:
    path, key = RAW / dataset / item.name, f"raw/{dataset}/{item.name}"
    if not path.exists():
        print(f"fetching {key} ({item.size} bytes)", flush=True)
        route = obtain(dataset, item)
        print(f"  from {route}", flush=True)
        with (RAW / "routes_ext.tsv").open("a") as f:
            f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\t{key}\t{item.size}\t{route}\n")
    sha = digest(path, "sha256")
    if key in known:
        if sha != known[key]:
            raise SystemExit(f"{key}: SHA-256 is {sha}, expected {known[key]}. Delete the file to refetch.")
    elif (path.stat().st_size, digest(path, "md5")) != (item.size, item.md5):
        raise SystemExit(f"{key}: size or MD5 does not match the deposit. Delete the file to refetch.")
    else:
        known[key] = sha
        with CHECKSUMS.open("a") as f:
            f.write(f"{sha}  {key}\n")
    print(f"ok {key} {path.stat().st_size} {sha}", flush=True)


def main(names: list[str]) -> None:
    unknown = set(names) - set(FILES)
    if unknown:
        raise SystemExit(f"unknown datasets {sorted(unknown)}; choose from {sorted(FILES)}")
    known, failed = read_checksums(), []
    for dataset in names or FILES:
        for item in FILES[dataset]:
            try:
                ensure(dataset, item, known)
            except LookupError as error:
                failed.append(f"{dataset}/{item.name}: {error}")
    if failed:
        raise SystemExit("could not obtain:\n  " + "\n  ".join(failed))


if __name__ == "__main__":
    main(sys.argv[1:])
