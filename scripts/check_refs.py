#!/usr/bin/env python3
"""Check every entry of paper/refs.bib against the network.

DOIs are resolved at Crossref, then DataCite. arXiv identifiers are resolved at the arXiv
API. Entries with neither are compared with the citation metadata of their own page when
it has any; otherwise only their URL is tested. A source that refuses scripts makes an entry
UNCHECKABLE. paper/refs_exceptions.csv lists the accepted differences and uncheckable
entries; one that no longer applies is a failure. The cache used by make_refs.py is never
read. Standard library only.

Usage:
    python3 scripts/check_refs.py             # full check, writes paper/refs_check.csv
    python3 scripts/check_refs.py --offline   # syntax, duplicate keys, required fields
"""
from __future__ import annotations

import argparse
import csv
import difflib
import html
import json
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIB = ROOT / "paper" / "refs.bib"
KEYS = ROOT / "literature" / "cited_keys.txt"
OUT = ROOT / "paper" / "refs_check.csv"
EXCEPTIONS = ROOT / "paper" / "refs_exceptions.csv"
USER_AGENT = "litreview-script/0.1"
ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV_NS = "{http://arxiv.org/schemas/atom}"
ARXIV_RE = re.compile(r"(\d{4}\.\d{4,5})(v\d+)?")
THRESHOLD = 0.90
REQUIRED = {
    "article": ("author", "title", "year", "journal"),
    "inproceedings": ("author", "title", "year", "booktitle"),
    "incollection": ("author", "title", "year", "booktitle"),
    "misc": ("author", "title", "year"),
}


# ---------------------------------------------------------------- BibTeX

class BibError(ValueError):
    """The file is not valid in the subset of BibTeX that this project writes."""


def parse_bib(text: str) -> list[dict]:
    """Entries as {'type', 'key', 'fields'} in file order. Text between entries is a comment."""
    entries, pos = [], 0
    while (at := text.find("@", pos)) != -1:
        head = re.compile(r"@(\w+)\s*\{\s*([^\s,{}]+)\s*,").match(text, at)
        if not head:
            raise BibError(f"malformed entry at: {text[at:at + 40]!r}")
        entry = {"type": head.group(1).lower(), "key": head.group(2), "fields": {}}
        pos = head.end()
        while True:
            pos = _skip(text, pos)
            if text[pos:pos + 1] == "}":
                pos += 1
                break
            name = re.compile(r"([A-Za-z][\w-]*)\s*=\s*").match(text, pos)
            if not name:
                raise BibError(f"{entry['key']}: expected a field at {text[pos:pos + 40]!r}")
            value, pos = _value(text, name.end(), entry["key"])
            field = name.group(1).lower()
            if field in entry["fields"]:
                raise BibError(f"{entry['key']}: field {field} given twice")
            entry["fields"][field] = value
            pos = _skip(text, pos)
            if text[pos:pos + 1] == ",":
                pos += 1
            elif text[pos:pos + 1] != "}":
                raise BibError(f"{entry['key']}: missing comma after {field}")
        entries.append(entry)
    return entries


def _skip(text: str, pos: int) -> int:
    while pos < len(text) and text[pos].isspace():
        pos += 1
    return pos


def _value(text: str, pos: int, key: str) -> tuple[str, int]:
    opener = text[pos:pos + 1]
    if opener not in ("{", '"'):
        number = re.compile(r"\d+").match(text, pos)
        if not number:
            raise BibError(f"{key}: value must be braced, quoted or a number")
        return number.group(), number.end()
    depth, start, pos = 0, pos + 1, pos + 1
    while pos < len(text):
        char = text[pos]
        if char == "\\":
            pos += 2
            continue
        if depth == 0 and char == ("}" if opener == "{" else '"'):
            return text[start:pos], pos + 1
        depth += (char == "{") - (char == "}")
        if depth < 0:
            break
        pos += 1
    raise BibError(f"{key}: unbalanced braces")


def format_entry(entry: dict) -> str:
    width = max(len(name) for name in entry["fields"])
    body = ",\n".join(f"  {name:<{width}} = {{{value}}}" for name, value in entry["fields"].items())
    return f"@{entry['type']}{{{entry['key']},\n{body}\n}}\n"


def duplicate_keys(entries: list[dict]) -> list[str]:
    """Keys used more than once. BibTeX ignores case in keys, so this does too."""
    seen, repeated = set(), []
    for entry in entries:
        low = entry["key"].lower()
        if low in seen:
            repeated.append(entry["key"])
        seen.add(low)
    return repeated


def offline_problems(entries: list[dict], wanted: list[str]) -> list[str]:
    problems = [f"{key}: duplicate key" for key in duplicate_keys(entries)]
    for entry in entries:
        fields, key = entry["fields"], entry["key"]
        if entry["type"] not in REQUIRED:
            problems.append(f"{key}: unexpected entry type @{entry['type']}")
        problems += [f"{key}: missing {name}" for name in REQUIRED.get(entry["type"], ())
                     if not fields.get(name, "").strip()]
        if not any(fields.get(name) for name in ("doi", "eprint", "url")):
            problems.append(f"{key}: no doi, eprint or url")
        if not re.fullmatch(r"(19|20)\d\d", fields.get("year", "")):
            problems.append(f"{key}: year is not four digits")
        if fields.get("eprint") and not ARXIV_RE.fullmatch(fields["eprint"]):
            problems.append(f"{key}: bad arXiv identifier")
    have = {entry["key"] for entry in entries}
    problems += [f"{key}: cited but has no entry" for key in wanted if key not in have]
    return problems


# ---------------------------------------------------------------- comparison

LATEX_LETTERS = {"ss": "ss", "o": "o", "O": "O", "l": "l", "L": "L", "ae": "ae", "AE": "AE",
                 "oe": "oe", "OE": "OE", "aa": "a", "AA": "A", "i": "i", "j": "j"}
PLAIN = str.maketrans({"ß": "ss", "ø": "o", "Ø": "O", "ł": "l", "Ł": "L", "æ": "ae", "Æ": "AE",
                       "œ": "oe", "Œ": "OE", "đ": "d", "Đ": "D", "ı": "i", "ð": "d", "þ": "th"})


def latex_to_text(text: str) -> str:
    """Drop braces, accent commands and escapes: Forstenh{\\"a}usler -> Forstenhausler."""
    text = re.sub(r"\\[\"'`^~=.]\s*(?:\{\s*\\?([A-Za-z])\s*\}|\\?([A-Za-z]))",
                  lambda m: m.group(1) or m.group(2), text)
    text = re.sub(r"\\[uvHcdbkrt](?:\s*\{\s*\\?([A-Za-z]+)\s*\}|\s+([A-Za-z]))",
                  lambda m: m.group(1) or m.group(2), text)
    text = re.sub(r"\\(ss|ae|AE|oe|OE|aa|AA|[oOlLij])(?![A-Za-z])\s*",
                  lambda m: LATEX_LETTERS[m.group(1)], text)
    text = re.sub(r"\\text(?:backslash|asciitilde|asciicircum)(?:\{\})?", " ", text)
    text = re.sub(r"\\(?:text|math)[a-z]+\s*\{", "{", text)
    return re.sub(r"\\([&%#_$ ])", r"\1", text).replace("{", "").replace("}", "")


def norm(text: str) -> str:
    """Lower-case letters and digits only, accents and LaTeX removed, spaces collapsed."""
    text = html.unescape(latex_to_text(text or "")).translate(PLAIN)
    text = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
    return re.sub(r"[\W_]+", " ", text.lower()).strip()


def title_similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, norm(a), norm(b), autojunk=False).ratio()


def split_authors(field: str) -> list[str]:
    """Split on ' and ' outside braces."""
    parts, depth, start = [], 0, 0
    for i, char in enumerate(field):
        depth += (char == "{") - (char == "}")
        if depth == 0 and field[i:i + 5] == " and ":
            parts.append(field[start:i])
            start = i + 5
    return [p.strip() for p in parts + [field[start:]] if p.strip()]


def same_family(a: str, b: str) -> bool:
    """Compare family names. 'Family, Given' states the family name; 'Given Family' does not,
    so there the stated family name must be the end of the full name."""
    def parts(name: str) -> tuple[str, bool]:
        if "," in name and not name.startswith("{"):
            return norm(name.split(",")[0]), True
        return norm(name), False
    (left, left_known), (right, right_known) = parts(a), parts(b)
    if not left or not right:
        return False
    if left_known and right_known:
        # Publishers split some names wrongly ("Rosa, Marcello La"), so equal full names pass.
        full_names = [norm(" ".join(reversed(name.split(",", 1)))) for name in (a, b)]
        return left == right or full_names[0] == full_names[1]
    if not left_known and not right_known:
        return left.split()[-1] == right.split()[-1]
    family, full = (left, right) if left_known else (right, left)
    return f" {full}".endswith(f" {family}")


def compare(fields: dict, found: dict, check_year: bool = True) -> list[str]:
    """Names of the fields that differ between a BibTeX entry and fetched metadata."""
    problems = []
    if title_similarity(fields.get("title", ""), found["title"]) < THRESHOLD:
        problems.append("title")
    ours = split_authors(fields.get("author", ""))
    if len(ours) != len(found["authors"]) or not all(map(same_family, ours, found["authors"])):
        problems.append("authors")
    if check_year and found["year"] and fields.get("year", "") != found["year"]:
        problems.append("year")
    return problems


# ---------------------------------------------------------------- fetching

class FetchFailed(Exception):
    """The service could not be reached or refused. Not the same as 'not found'."""


class Refused(FetchFailed):
    """The site refuses scripts (HTTP 401 or 403, or a browser check). It is not asked again."""


_last_call: dict[str, float] = {}
MIN_GAP = {"export.arxiv.org": 3.2}


def http_get(url: str, retries: int = 4, pause: float = 10.0, accept: str = "*/*") -> bytes | None:
    """Body, None on 404 or 410, or FetchFailed. Serial, with a gap between calls to a host."""
    host = urllib.parse.urlsplit(url).netloc
    error = ""
    for attempt in range(retries):
        wait = _last_call.get(host, 0) + MIN_GAP.get(host, 1.0) - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": accept})
            with urllib.request.urlopen(request, timeout=60) as response:
                if response.status != 200:  # bot-check pages answer 202
                    raise FetchFailed(f"HTTP {response.status} {url}")
                body = response.read()
                if b"<title>Verifying your browser" in body[:5000]:  # OpenReview, HTTP 200
                    raise Refused(f"browser check {url}")
                return body
        except urllib.error.HTTPError as err:
            if err.code in (404, 410):
                return None
            error = f"HTTP {err.code}"
            if err.code in (401, 403):
                raise Refused(f"{error} {url}") from err
            retry_after = err.headers.get("Retry-After", "")
            delay = int(retry_after) if retry_after.isdigit() else pause * (attempt + 1)
        except (OSError, ValueError) as err:
            error, delay = type(err).__name__, pause * (attempt + 1)
        finally:
            _last_call[host] = time.monotonic()
        if attempt + 1 < retries:
            time.sleep(min(delay, 120))
    raise FetchFailed(f"{error} {url}")


def clean(text: str) -> str:
    text = html.unescape(re.sub(r"<[^>]+>", "", html.unescape(text or "")))
    return re.sub(r"\s+", " ", text).strip()


def arxiv_url(ids: list[str]) -> str:
    return f"https://export.arxiv.org/api/query?max_results={len(ids)}&id_list={','.join(ids)}"


def parse_arxiv(raw: bytes | str) -> dict[str, dict]:
    out = {}
    for node in ET.fromstring(raw).iter(ATOM + "entry"):
        match = ARXIV_RE.search(node.findtext(ATOM + "id") or "")
        if not match or not node.findtext(ATOM + "title"):
            continue
        category = node.find(ARXIV_NS + "primary_category")
        out[match.group(1)] = {
            "title": clean(node.findtext(ATOM + "title")),
            "authors": [clean(a.findtext(ATOM + "name")) for a in node.findall(ATOM + "author")],
            "year": (node.findtext(ATOM + "published") or "")[:4],
            "doi": (node.findtext(ARXIV_NS + "doi") or "").strip(),
            "journal_ref": clean(node.findtext(ARXIV_NS + "journal_ref")),
            "comment": clean(node.findtext(ARXIV_NS + "comment")),
            "category": category.get("term", "") if category is not None else "",
        }
    return out


def fetch_arxiv(ids: list[str]) -> tuple[dict[str, dict], set[str]]:
    """({id: metadata}, ids whose request failed). An id in neither does not exist."""
    out, failed = {}, set()
    for start in range(0, len(ids), 40):
        chunk = ids[start:start + 40]
        try:
            out.update(parse_arxiv(http_get(arxiv_url(chunk), retries=6, pause=20) or b""))
        except (FetchFailed, ET.ParseError):
            failed.update(chunk)
    return out, failed


def doi_urls(doi: str) -> tuple[str, str]:
    quoted = urllib.parse.quote(doi, safe="/")
    return "https://api.crossref.org/works/" + quoted, "https://api.datacite.org/dois/" + quoted


def parse_crossref(msg: dict) -> dict:
    title = clean((msg.get("title") or [""])[0])
    subtitle = clean((msg.get("subtitle") or [""])[0])
    if subtitle and norm(subtitle) not in norm(title):
        title = f"{title}: {subtitle}"
    authors = []
    for person in msg.get("author") or []:
        family, given = clean(person.get("family", "")), clean(person.get("given", ""))
        authors.append(f"{family}, {given}" if family and given else family or f"{{{clean(person.get('name', ''))}}}")
    year = ""
    for field in ("published-print", "published-online", "published", "issued"):
        parts = (msg.get(field) or {}).get("date-parts") or [[None]]
        if parts[0] and parts[0][0]:
            year = str(parts[0][0])
            break
    return {"title": title, "authors": authors, "year": year, "type": msg.get("type", ""),
            # Springer chapters list the series first and the book second.
            "venue": clean((msg.get("container-title") or [""])[-1]),
            "series": clean((msg.get("container-title") or [""])[0])
            if len(msg.get("container-title") or []) > 1 else "",
            "volume": msg.get("volume", ""),
            "number": msg.get("issue", ""), "pages": msg.get("page") or msg.get("article-number", ""),
            "publisher": clean(msg.get("publisher", "")), "doi": msg.get("DOI", ""), "registry": "Crossref"}


def parse_datacite(attrs: dict) -> dict:
    authors = []
    for person in attrs.get("creators") or []:
        family, given = person.get("familyName"), person.get("givenName")
        name = clean(person.get("name", ""))
        authors.append(f"{family}, {given}" if family and given else name if "," in name else f"{{{name}}}")
    rights = attrs.get("rightsList") or [{}]
    return {"title": clean((attrs.get("titles") or [{}])[0].get("title", "")), "authors": authors,
            "year": str(attrs.get("publicationYear", "")), "type": "datacite", "doi": attrs.get("doi", ""),
            "resource": (attrs.get("types") or {}).get("resourceTypeGeneral") or "",
            "publisher": clean(attrs.get("publisher") if isinstance(attrs.get("publisher"), str)
                               else (attrs.get("publisher") or {}).get("name", "")),
            "licence": clean(rights[0].get("rights", "")) if rights else "", "registry": "DataCite"}


def fetch_doi(doi: str) -> dict | None:
    crossref, datacite = doi_urls(doi)
    raw = http_get(crossref)
    if raw is not None:
        return parse_crossref(json.loads(raw)["message"])
    raw = http_get(datacite)
    return parse_datacite(json.loads(raw)["data"]["attributes"]) if raw is not None else None


def parse_page(raw: bytes | str) -> dict | None:
    """Google Scholar style citation_* tags, as proceedings sites give them."""
    text = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw
    tags: dict[str, list[str]] = {}
    for tag in re.findall(r"<meta\b[^>]*>", text, re.I):
        name = re.search(r"""\bname\s*=\s*["']?(citation_\w+)""", tag, re.I)
        content = re.search(r"""\bcontent\s*=\s*(?:"([^"]*)"|'([^']*)')""", tag, re.I)
        if name and content:
            tags.setdefault(name.group(1).lower(), []).append(clean(content.group(1) or content.group(2)))
    if not tags.get("citation_title") or not tags.get("citation_author"):
        return None

    def first(*names: str) -> str:
        return next((tags[n][0] for n in names if tags.get(n)), "")
    pages = "-".join(p for p in (first("citation_firstpage"), first("citation_lastpage")) if p)
    return {"title": first("citation_title"), "authors": [a.replace("_", " ") for a in tags["citation_author"]],
            "year": first("citation_publication_date", "citation_date", "citation_year")[:4],
            "venue": first("citation_conference_title", "citation_inbook_title", "citation_journal_title"),
            "volume": first("citation_volume"), "number": "", "pages": pages, "doi": first("citation_doi"),
            "publisher": first("citation_publisher"), "type": "proceedings-article", "registry": "publisher page"}


# ---------------------------------------------------------------- check

def check_entry(fields: dict, arxiv: dict[str, dict], arxiv_failed: set[str]) -> tuple[str, str, dict[str, str]]:
    """(status, detail, differences). Differences map 'source:field' to the value found there."""
    doi, eprint = latex_to_text(fields.get("doi", "")), fields.get("eprint", "")
    url = latex_to_text(fields.get("url", ""))
    results = []
    if doi:
        try:
            found = fetch_doi(doi)
            results.append(("doi", found, compare(fields, found) if found else []))
        except (FetchFailed, ValueError, KeyError) as err:
            return "FETCH_FAILED", f"doi: {err}", {}
    page = None
    if url and not doi and (not eprint or "arxiv.org" not in url):
        try:
            raw = http_get(url, accept="text/html,*/*")
        except Refused as err:
            return "UNCHECKABLE", str(err), {}
        except FetchFailed as err:
            if eprint:
                return "FETCH_FAILED", f"url: {err}", {}
            return "NO_IDENTIFIER", f"unreachable: {err}", {}
        if raw is None:
            return ("NOT_FOUND", "url: 404", {}) if eprint else ("NO_IDENTIFIER", "unreachable: HTTP 404", {})
        page = parse_page(raw)
        if page:
            results.append(("page", page, compare(fields, page)))
        elif not eprint:
            return "NO_IDENTIFIER", "URL answers (HTTP 200)", {}
    if eprint:
        if eprint in arxiv_failed:
            return "FETCH_FAILED", "arXiv", {}
        found = arxiv.get(eprint)
        # An entry for a published version states that version's year, checked above.
        results.append(("arxiv", found, compare(fields, found, check_year=not doi and not page) if found else []))
    missing = [name for name, found, _ in results if not found]
    if missing:
        return "NOT_FOUND", "+".join(missing), {}
    differences = {f"{name}:{field}": "; ".join(found[field]) if field == "authors" else found[field]
                   for name, found, problems in results for field in problems}
    if differences:
        return "DIFFERS", ", ".join(differences), differences
    return "MATCH", "+".join(name for name, _, _ in results), {}


# ---------------------------------------------------------------- exceptions

EXCEPTION_COLUMNS = ["key", "field", "expected_difference", "reason", "source_checked", "date"]
UNCHECKABLE_FIELD = "record"


def read_exceptions(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    if reader.fieldnames != EXCEPTION_COLUMNS:
        raise ValueError(f"{path.name}: columns must be {', '.join(EXCEPTION_COLUMNS)}")
    for row in rows:
        if any(not (row[name] or "").strip() for name in EXCEPTION_COLUMNS):
            raise ValueError(f"{path.name}: {row['key']}: every column must be filled")
    pairs = [(row["key"], row["field"]) for row in rows]
    if len(set(pairs)) != len(pairs):
        raise ValueError(f"{path.name}: the same key and field are listed twice")
    return rows


def apply_exceptions(key: str, status: str, detail: str, differences: dict[str, str],
                     exceptions: list[dict]) -> tuple[str, str, bool, list[dict]]:
    """(status, detail, failed, exceptions used).

    A difference is excused only if the value found is still the one written in
    expected_difference. An entry whose source refuses scripts is excused by the field
    'record'; it stays UNCHECKABLE and is never shown as a match.
    """
    mine = [row for row in exceptions if row["key"] == key]
    if status == "UNCHECKABLE":
        used = [row for row in mine if row["field"] == UNCHECKABLE_FIELD]
        return status, detail, not used, used
    if status == "DIFFERS":
        used = [row for row in mine if differences.get(row["field"]) == row["expected_difference"]]
        left = [field for field in differences if field not in {row["field"] for row in used}]
        if not left:
            return "EXCEPTION", detail, False, used
        return status, ", ".join(left), True, used
    return status, detail, status in ("NOT_FOUND", "FETCH_FAILED"), []


def read_keys(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    return [line.strip() for line in lines if line.strip() and not line.startswith("#")]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--offline", action="store_true", help="syntax, duplicates and required fields only")
    parser.add_argument("--bib", type=Path, default=BIB)
    parser.add_argument("--keys", type=Path, default=KEYS)
    parser.add_argument("--exceptions", type=Path, default=EXCEPTIONS)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    try:
        entries = parse_bib(args.bib.read_text(encoding="utf-8"))
        exceptions = read_exceptions(args.exceptions)
    except (ValueError, OSError) as err:  # BibError is a ValueError
        print(f"cannot read the input: {err}")
        return 1
    wanted = read_keys(args.keys)
    problems = offline_problems(entries, wanted)
    have = {entry["key"] for entry in entries}
    problems += [f"{row['key']}: listed as an exception but has no entry" for row in exceptions
                 if row["key"] not in have]
    if not entries or not wanted:
        problems.append("the bibliography or the list of cited keys is empty")
    for problem in problems:
        print(f"PROBLEM        {problem}")
    print(f"{len(entries)} entries, {len(wanted)} cited keys, {len(problems)} offline problems")
    if args.offline:
        return 1 if problems else 0

    ids = sorted({e["fields"]["eprint"] for e in entries if e["fields"].get("eprint")})
    arxiv, failed = fetch_arxiv(ids)
    rows, counts, used, failures = [], {}, [], 0
    for entry in entries:
        status, detail, failed_entry, excused = apply_exceptions(
            entry["key"], *check_entry(entry["fields"], arxiv, failed), exceptions)
        failures += failed_entry
        used += excused
        if status == "FETCH_FAILED":  # nothing was learned, so its exceptions are not judged stale
            used += [row for row in exceptions if row["key"] == entry["key"]]
        counts[status] = counts.get(status, 0) + 1
        print(f"{status:14s} {entry['key']}  {detail}", flush=True)
        rows.append({"key": entry["key"], "status": status, "detail": detail,
                     "doi": entry["fields"].get("doi", ""), "eprint": entry["fields"].get("eprint", ""),
                     "url": entry["fields"].get("url", "")})
    with open(args.out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["key", "status", "detail", "doi", "eprint", "url"])
        writer.writeheader()
        writer.writerows(rows)
    stale = [row for row in exceptions if row["key"] in have and row not in used]
    print(f"\n{len(exceptions)} exceptions listed:")
    for row in exceptions:
        state = "STALE, no longer applies" if row in stale else "applies"
        print(f"  {row['key']} [{row['field']}] {state}: {row['reason']} (checked {row['date']})")
    print(", ".join(f"{status} {n}" for status, n in sorted(counts.items())) + f"; stale exceptions {len(stale)}")
    return 1 if failures or problems or stale else 0


if __name__ == "__main__":
    sys.exit(main())
