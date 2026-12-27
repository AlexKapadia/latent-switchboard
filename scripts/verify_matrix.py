#!/usr/bin/env python3
"""Independently re-resolve every identifier in the literature CSV files.

For each row with an arXiv ID or DOI, fetch the metadata from the arXiv API or
Crossref and compare title, first-author family name and year with what the
reviewer recorded. Writes a report CSV and prints a summary. Standard library
only, so it runs without the project environment.

Usage:
    python3 scripts/verify_matrix.py literature/topics/*.csv --out literature/verification_report.csv
"""
from __future__ import annotations

import argparse
import csv
import difflib
import json
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

USER_AGENT = "litreview-script/0.1"
ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV_RE = re.compile(r"(\d{4}\.\d{4,5})(v\d+)?")


def norm(text: str) -> str:
    """Lower-case, strip accents, punctuation and LaTeX braces, collapse spaces."""
    text = unicodedata.normalize("NFKD", text or "")
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"[^a-z0-9 ]+", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def title_similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()


class FetchFailed(Exception):
    """The service could not be reached (rate limit, timeout). Not the same as 'not found'."""


def http_get(url: str, retries: int = 6, pause: float = 20.0) -> bytes | None:
    """Return the body, None on a definite 404, or raise FetchFailed after retries."""
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.read()
        except urllib.error.HTTPError as err:
            if err.code == 404:
                return None
            time.sleep(pause * (attempt + 1))
        except Exception:
            time.sleep(pause * (attempt + 1))
    raise FetchFailed(url)


def fetch_arxiv(ids: list[str]) -> tuple[dict[str, dict], set[str]]:
    """Return ({arxiv_id: metadata} for ids that resolve, set of ids whose fetch failed)."""
    out: dict[str, dict] = {}
    failed: set[str] = set()
    for start in range(0, len(ids), 40):
        chunk = ids[start:start + 40]
        url = ("https://export.arxiv.org/api/query?max_results=100&id_list="
               + ",".join(chunk))
        try:
            raw = http_get(url)
            root = ET.fromstring(raw or b"")
        except (FetchFailed, ET.ParseError):
            failed.update(chunk)
            continue
        finally:
            time.sleep(3.2)
        for entry in root.findall(ATOM + "entry"):
            id_text = entry.findtext(ATOM + "id") or ""
            match = ARXIV_RE.search(id_text)
            title = entry.findtext(ATOM + "title")
            if not match or not title:
                continue
            authors = [a.findtext(ATOM + "name") or "" for a in entry.findall(ATOM + "author")]
            published = entry.findtext(ATOM + "published") or ""
            out[match.group(1)] = {
                "title": re.sub(r"\s+", " ", title).strip(),
                "first_author": authors[0] if authors else "",
                "n_authors": len(authors),
                "year": published[:4],
            }
    return out, failed


def fetch_crossref(doi: str) -> dict | None | str:
    """Metadata dict, None when neither registry knows the DOI, or 'FETCH_FAILED'."""
    try:
        return _fetch_crossref(doi)
    except FetchFailed:
        return "FETCH_FAILED"


def _fetch_crossref(doi: str) -> dict | None:
    raw = http_get("https://api.crossref.org/works/" + urllib.parse.quote(doi, safe="/"), retries=3, pause=5.0)
    time.sleep(1.0)
    if raw is None:
        # DataCite fallback (dataset DOIs such as 4TU are registered there).
        raw = http_get("https://api.datacite.org/dois/" + urllib.parse.quote(doi, safe="/"), retries=3, pause=5.0)
        if raw is None:
            return None
        try:
            attrs = json.loads(raw)["data"]["attributes"]
        except Exception:
            return None
        creators = attrs.get("creators") or [{}]
        return {
            "title": (attrs.get("titles") or [{}])[0].get("title", ""),
            "first_author": creators[0].get("familyName") or creators[0].get("name", ""),
            "n_authors": len(creators),
            "year": str(attrs.get("publicationYear", "")),
        }
    try:
        msg = json.loads(raw)["message"]
    except Exception:
        return None
    authors = msg.get("author") or [{}]
    year = ""
    for field in ("published-print", "published-online", "published", "issued"):
        parts = (msg.get(field) or {}).get("date-parts") or [[None]]
        if parts[0] and parts[0][0]:
            year = str(parts[0][0])
            break
    return {
        "title": (msg.get("title") or [""])[0],
        "first_author": authors[0].get("family") or authors[0].get("name", ""),
        "n_authors": len(authors),
        "year": year,
    }


def first_author_family(authors_field: str) -> str:
    first = re.split(r";| and |,(?=\s*[A-Z][a-z]+\s+[A-Z])", authors_field or "")[0].strip()
    first = first.replace("et al.", "").strip()
    return norm(first).split(" ")[-1] if first else ""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_files", nargs="+")
    parser.add_argument("--out", required=True)
    parser.add_argument("--title-threshold", type=float, default=0.90)
    args = parser.parse_args()

    rows: list[dict] = []
    for path in args.csv_files:
        with open(path, newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                row["_file"] = path
                rows.append(row)

    arxiv_ids, dois = set(), set()
    for row in rows:
        ident = (row.get("identifier") or "").strip()
        low = ident.lower()
        if low.startswith("arxiv:"):
            match = ARXIV_RE.search(ident)
            row["_kind"], row["_id"] = ("arxiv", match.group(1)) if match else ("none", "")
        elif low.startswith("doi:"):
            row["_kind"], row["_id"] = "doi", ident[4:].strip()
        else:
            row["_kind"], row["_id"] = "none", ""
        if row["_kind"] == "arxiv":
            arxiv_ids.add(row["_id"])
        elif row["_kind"] == "doi":
            dois.add(row["_id"])

    print(f"rows={len(rows)} arxiv_ids={len(arxiv_ids)} dois={len(dois)}", file=sys.stderr)
    arxiv_meta, arxiv_failed = fetch_arxiv(sorted(arxiv_ids))
    doi_meta = {doi: fetch_crossref(doi) for doi in sorted(dois)}

    report, counts = [], {}
    for row in rows:
        kind, ident = row["_kind"], row["_id"]
        found = arxiv_meta.get(ident) if kind == "arxiv" else doi_meta.get(ident) if kind == "doi" else None
        claimed = (row.get("verified") or "").strip()
        if kind == "none":
            status, sim, note = "NO_IDENTIFIER", "", ""
        elif found == "FETCH_FAILED" or (kind == "arxiv" and ident in arxiv_failed):
            status, sim, note, found = "FETCH_FAILED", "", "service unreachable; rerun", None
        elif found is None:
            status, sim, note = "NOT_FOUND", "", "registry answered but has no such identifier"
        else:
            sim_value = title_similarity(row.get("title", ""), found["title"])
            sim = f"{sim_value:.3f}"
            problems = []
            if sim_value < args.title_threshold:
                problems.append("title")
            claimed_first = first_author_family(row.get("authors", ""))
            found_first = norm(found["first_author"]).split(" ")
            if claimed_first and found["first_author"] and claimed_first not in found_first:
                problems.append("first_author")
            year = (row.get("year") or "").strip()
            # Published versions can post-date the preprint; flag only gaps over 2 years.
            if kind == "arxiv" and year.isdigit() and found["year"].isdigit():
                if not (0 <= int(year) - int(found["year"]) <= 2):
                    problems.append("year")
            if kind == "doi" and year.isdigit() and found["year"].isdigit():
                if abs(int(year) - int(found["year"])) > 1:
                    problems.append("year")
            status = "MATCH" if not problems else "DIFFERS:" + "+".join(problems)
            note = ""
        # A reviewer-declared MISMATCH or NOT_FOUND that we confirm is consistent.
        if claimed in ("MISMATCH", "NOT_FOUND") and status != "MATCH":
            agreement = "consistent_with_reviewer"
        elif claimed == "OK" and status == "MATCH":
            agreement = "consistent_with_reviewer"
        elif status in ("NO_IDENTIFIER", "FETCH_FAILED"):
            agreement = "not_checkable"
        else:
            agreement = "CHECK"
        counts[(status.split(":")[0], agreement)] = counts.get((status.split(":")[0], agreement), 0) + 1
        report.append({
            "file": row["_file"], "key": row.get("key", ""), "identifier": row.get("identifier", ""),
            "reviewer_verified": claimed, "script_status": status, "agreement": agreement,
            "title_similarity": sim, "title_recorded": row.get("title", ""),
            "title_found": found["title"] if found else "",
            "first_author_recorded": first_author_family(row.get("authors", "")),
            "first_author_found": found["first_author"] if found else "",
            "year_recorded": row.get("year", ""), "year_found": found["year"] if found else "",
            "read_depth": row.get("read_depth", ""), "note": note,
        })

    with open(args.out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(report[0].keys()) if report else ["file"])
        writer.writeheader()
        writer.writerows(report)

    for key in sorted(counts):
        print(f"{key[0]:15s} {key[1]:26s} {counts[key]}")
    needs_check = [r for r in report if r["agreement"] == "CHECK"]
    print(f"rows needing manual check: {len(needs_check)}")
    for r in needs_check[:60]:
        print(f"  {r['key']} | {r['identifier']} | {r['script_status']} | recorded: {r['title_recorded'][:60]} | found: {r['title_found'][:60]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
