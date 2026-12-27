#!/usr/bin/env python3
"""Merge the topic CSV files into literature/matrix.csv.

Duplicates (same arXiv ID or DOI, else same normalised title) are merged into one
row. The merged row keeps the deepest read ("full" over "abstract"), the highest
relevance, and lists every topic and key under which the paper was recorded.
Free-text fields from different reviewers are joined with " || " so that nothing
a reviewer wrote is dropped. Standard library only.

Usage: python3 scripts/build_matrix.py
"""
from __future__ import annotations

import csv
import glob
import re
import sys
import unicodedata

TOPIC_GLOB = "literature/topics/*.csv"
OUT = "literature/matrix.csv"
TEXT_FIELDS = ["method", "data", "baselines", "metrics", "headline_result", "result_location",
               "code_link", "code_checked", "relation_to_project", "notes"]


def norm_title(text: str) -> str:
    text = unicodedata.normalize("NFKD", text or "")
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def dedup_key(row: dict) -> str:
    ident = (row.get("identifier") or "").strip().lower()
    match = re.search(r"(\d{4}\.\d{4,5})", ident) if ident.startswith("arxiv:") else None
    if match:
        return "arxiv:" + match.group(1)
    if ident.startswith("doi:"):
        return ident
    return "title:" + norm_title(row.get("title", ""))


def join_unique(values: list[str]) -> str:
    seen, out = set(), []
    for value in values:
        value = (value or "").strip()
        if value and value not in seen:
            seen.add(value)
            out.append(value)
    return " || ".join(out)


def main() -> int:
    groups: dict[str, list[dict]] = {}
    columns = None
    n_rows = 0
    for path in sorted(glob.glob(TOPIC_GLOB)):
        with open(path, newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            columns = columns or list(reader.fieldnames)
            for row in reader:
                n_rows += 1
                groups.setdefault(dedup_key(row), []).append(row)

    merged = []
    for key, rows in groups.items():
        # Prefer the row read in full, then the most relevant, as the base record.
        rows.sort(key=lambda r: (r.get("read_depth") != "full", -int(r.get("relevance") or 0)))
        base = dict(rows[0])
        base["topic"] = join_unique([r.get("topic", "") for r in rows])
        base["key"] = join_unique([r.get("key", "") for r in rows])
        base["read_depth"] = "full" if any(r.get("read_depth") == "full" for r in rows) else "abstract"
        base["relevance"] = str(max(int(r.get("relevance") or 0) for r in rows))
        statuses = {r.get("verified", "") for r in rows}
        base["verified"] = "OK" if statuses == {"OK"} else join_unique(sorted(statuses))
        for field in TEXT_FIELDS:
            base[field] = join_unique([r.get(field, "") for r in rows])
        base["n_reviewers"] = str(len(rows))
        merged.append(base)

    merged.sort(key=lambda r: (-int(r["relevance"]), r.get("year", ""), r.get("title", "")))
    out_columns = columns + ["n_reviewers"]
    with open(OUT, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=out_columns)
        writer.writeheader()
        writer.writerows(merged)

    full = sum(r["read_depth"] == "full" for r in merged)
    excluded = sum(r["relevance"] == "0" for r in merged)
    multi = sum(int(r["n_reviewers"]) > 1 for r in merged)
    by_rel = {rel: sum(r["relevance"] == rel for r in merged) for rel in "3210"}
    print(f"topic rows read: {n_rows}")
    print(f"unique records: {len(merged)} (recorded by more than one reviewer: {multi})")
    print(f"read in full: {full}; abstract only: {len(merged) - full}; excluded (relevance 0): {excluded}")
    print(f"by relevance: {by_rel}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
