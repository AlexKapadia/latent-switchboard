#!/usr/bin/env python3
"""Build paper/refs.bib, literature/cited_keys.txt and paper/refs_report.md.

Every field comes from fetched metadata, cached per key under paper/refs_cache/, so a
second run makes no request. Standard library only.

Usage:
    python3 scripts/make_refs.py             # fetch what is not cached, then build
    python3 scripts/make_refs.py --refresh   # fetch everything again
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_refs import (  # noqa: E402
    ARXIV_RE, ATOM, BIB, KEYS, OUT, ROOT, THRESHOLD, FetchFailed, Refused, arxiv_url, clean, doi_urls,
    format_entry, http_get, norm, parse_arxiv, parse_crossref, parse_datacite, parse_page, same_family,
    title_similarity)

CACHE = ROOT / "paper" / "refs_cache"
REPORT = ROOT / "paper" / "refs_report.md"
ACCESSED = "2026-12-27"
CITING = ["literature/review.md", "literature/novelty.md", "PREREGISTRATION.md", "data/README.md",
          "data/TRACES.md"]
TOPIC = "literature/topics/t10_econ_coordination.csv"

# Data sources used by the project that the matrix does not hold as records (the two BPI
# keys are matrix records). Identifiers are from data/README.md and data/TRACES.md.
DATASETS = {
    "bpi2012dataset": "doi:10.4121/uuid:3926db30-f712-4394-aebc-75976070e91f",
    "bpi2017dataset": "doi:10.4121/uuid:5f3067df-f10b-45da-b98b-86ae4c7a310b",
    "sepsis2016dataset": "doi:10.4121/uuid:915d2bfb-7e84-49ad-a286-dc35f063a460",
    "trafficfines2015dataset": "doi:10.4121/uuid:270fd440-1057-4fb9-89a9-b699b47990f5",
    "hospitalbilling2017dataset": "doi:10.4121/uuid:76c46b83-c930-4798-a1c9-4be94dfeb741",
    "bpi2015m1dataset": "doi:10.4121/uuid:a0addfda-2044-4541-a450-fdcc9fe16d17",
    "bpi2015m2dataset": "doi:10.4121/uuid:63a8435a-077d-4ece-97cd-2c76d394d99c",
    "bpi2015m3dataset": "doi:10.4121/uuid:ed445cdd-27d5-4d77-a1f7-59fe7360cfbe",
    "bpi2015m4dataset": "doi:10.4121/uuid:679b11cf-47cd-459e-a6de-9ca614e25985",
    "bpi2015m5dataset": "doi:10.4121/uuid:b32c6fe5-f212-4286-9774-58dd53511cf8",
    "maadbenchfull2026dataset": "https://huggingface.co/datasets/hww123/MAADBench-full",
    "aftraj2026dataset": "https://huggingface.co/datasets/ZBox008003/AFTraj",
    "whowhen2025dataset": "https://huggingface.co/datasets/Kevin355/Who_and_When",
    "mastdata2025dataset": "https://huggingface.co/datasets/mcemri/MAST-Data",
    "workbench2024dataset": "https://github.com/olly-styles/WorkBench",
}

# Published versions with no DOI, found on 2026-12-27 by matching every cited title against
# the volume indexes of ICLR 2025 and 2026 and PMLR 267 and 306. The title and first author
# of each page are still checked before it is used.
ICLR = "https://proceedings.iclr.cc/paper_files/paper/"
PMLR = "https://proceedings.mlr.press/"
PROCEEDINGS = {
    "chae2024wma": ICLR + "2025/hash/a00548031e4647b13042c97c922fadf1-Abstract-Conference.html",
    "lu2025routerarena": ICLR + "2026/hash/4987bb24bc53c198785922d1bd9e18cf-Abstract-Conference.html",
    "xu2025trinity": ICLR + "2026/hash/727658ad24ba28e02dffd379bdc69448-Abstract-Conference.html",
    "lin2025supervisoragent": ICLR + "2026/hash/b86a195e70f27017c514fa0e5f80595f-Abstract-Conference.html",
    "nielsen2025conductor": ICLR + "2026/hash/dbb8193ad7e6fcbc7bb62ed9ee835110-Abstract-Conference.html",
    "cai2026mata": ICLR + "2026/hash/e1194b07221de8783a02087bb899d69f-Abstract-Conference.html",
    "ramesh2025activations": PMLR + "v267/ramesh25a.html",
    "zhang2025whowhen": PMLR + "v267/zhang25cq.html",
    "ruan2026aorchestra": PMLR + "v306/ruan26e.html",
    "yadav2026cooperative": PMLR + "v306/yadav26a.html",
    "zou2025latentmas": PMLR + "v306/zou26k.html",
}

# Records on OpenReview only, found in an open index by title match on 2026-12-27.
INDEXED = {
    "lecun2022path": "https://api.semanticscholar.org/graph/v1/paper/search/match?query="
                     "A%20Path%20Towards%20Autonomous%20Machine%20Intelligence&fields="
                     "title,authors,year,venue,externalIds,url,openAccessPdf,publicationDate",
}

# Names that BibTeX would lower and that have only one capital, so protect() cannot see them.
PROPER = {"Berkeley", "Bayesian", "Siamese", "Internet", "Goliath", "Lean", "Symphony-Coord"}


# ---------------------------------------------------------------- keys

def matrix_rows() -> dict[str, dict]:
    """Every matrix key, including the second and later names of merged records."""
    rows = {}
    with open(ROOT / "literature" / "matrix.csv", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            names = [name.strip() for name in row["key"].split("||")]
            for name in names:
                rows[name] = {**row, "names": names}
    return rows


def cited_keys(matrix: dict[str, dict]) -> list[str]:
    keys = set()
    for path in CITING:
        words = re.findall(r"[A-Za-z0-9_-]+", (ROOT / path).read_text(encoding="utf-8"))
        keys |= set(words) & set(matrix)
    with open(ROOT / TOPIC, newline="", encoding="utf-8") as handle:
        keys |= {row["key"] for row in csv.DictReader(handle) if row["relevance"].strip() == "3"}
    return sorted(keys | set(DATASETS))


# ---------------------------------------------------------------- cache

class Cache:
    """One JSON file per key: {url: {status, accessed, body}}."""

    def __init__(self, refresh: bool):
        self.refresh, self.fresh, self.requests = refresh, set(), 0

    def _load(self, key: str) -> dict:
        path = CACHE / f"{key}.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def has(self, key: str, url: str) -> bool:
        return url in self._load(key) and (not self.refresh or (key, url) in self.fresh)

    def put(self, key: str, url: str, status: str, body) -> None:
        data = self._load(key)
        data[url] = {"status": status, "accessed": ACCESSED, "body": body}
        CACHE.mkdir(parents=True, exist_ok=True)
        text = json.dumps(data, ensure_ascii=False, indent=1) + "\n"
        (CACHE / f"{key}.json").write_text(text, encoding="utf-8")
        self.fresh.add((key, url))

    def get(self, key: str, url: str, reduce):
        """The reduced body, or None if the source says the item does not exist.

        A refusal (401, 403 or a browser check) is cached too, so that a second run does
        not ask again. Other failures stop the build: rerun it.
        """
        if not self.has(key, url):
            self.requests += 1
            try:
                raw = http_get(url)
            except Refused as err:
                self.put(key, url, "refused", str(err))
            else:
                self.put(key, url, "ok" if raw is not None else "404", reduce(raw) if raw is not None else None)
        entry = self._load(key)[url]
        if entry["status"] == "refused":
            raise Refused(entry["body"])
        return entry["body"]


def crossref_body(raw: bytes) -> dict:
    """The record without its long parts (references, abstract) and without affiliations,
    which are unused and sometimes hold authors' email addresses."""
    def strip(node):
        if isinstance(node, dict):
            return {name: strip(value) for name, value in node.items()
                    if name not in ("reference", "abstract", "affiliation")}
        return [strip(item) for item in node] if isinstance(node, list) else node
    return strip(json.loads(raw)["message"])


def json_body(raw: bytes) -> dict:
    return {name: value for name, value in json.loads(raw).items() if name != "siblings"}


def page_head(raw: bytes) -> str:
    """Only what carries metadata: title, meta tags, JSON-LD, first heading and first date."""
    text = raw.decode("utf-8", "replace")
    parts = re.findall(r"<title.*?</title>|<meta\b[^>]*>|<script[^>]*ld\+json[^>]*>.*?</script>", text, re.S | re.I)
    parts += re.findall(r"<h1\b.*?</h1>", text, re.S | re.I)[:1] + re.findall(r"<time\b[^>]*>", text, re.I)[:1]
    return "\n".join(parts)


def load_arxiv(cache: Cache, wanted: dict[str, str]) -> dict[str, dict]:
    """{key: metadata}. Missing ones are fetched 40 at a time and stored one entry per key."""
    missing = [key for key, ident in wanted.items() if not cache.has(key, arxiv_url([ident]))]
    ET.register_namespace("", ATOM[1:-1])
    for start in range(0, len(missing), 40):
        chunk = missing[start:start + 40]
        cache.requests += 1
        root = ET.fromstring(http_get(arxiv_url(sorted({wanted[k] for k in chunk})), retries=6, pause=20) or b"<feed/>")
        nodes = {}
        for node in root.iter(ATOM + "entry"):
            if match := ARXIV_RE.search(node.findtext(ATOM + "id") or ""):
                nodes[match.group(1)] = "<feed>" + ET.tostring(node, encoding="unicode") + "</feed>"
        for key in chunk:
            body = nodes.get(wanted[key])
            cache.put(key, arxiv_url([wanted[key]]), "ok" if body else "404", body)
    out = {}
    for key, ident in wanted.items():
        body = cache.get(key, arxiv_url([ident]), lambda raw: raw.decode())
        if body and (meta := parse_arxiv(body).get(ident)):
            out[key] = meta
    return out


# ---------------------------------------------------------------- published versions

NOTICE = re.compile(r"(correction|corrigendum|erratum|retraction|retracted|editorial)\b")


def acceptable(found: dict, title: str, first_author: str) -> bool:
    """Same work, published: title similarity at least 0.9 and same first-author family name."""
    return (found["type"] in ("journal-article", "proceedings-article", "book-chapter")
            and bool(found["authors"]) and same_family(found["authors"][0], first_author)
            and title_similarity(found["title"], title) >= THRESHOLD
            and bool(NOTICE.match(norm(found["title"]))) == bool(NOTICE.match(norm(title))))


def published_version(cache: Cache, key: str, meta: dict) -> dict | None:
    """Publisher metadata for an arXiv paper: its own DOI, Crossref by title, then proceedings."""
    dois = [meta["doi"]] if meta["doi"] else []
    search = "https://api.crossref.org/works?" + urllib.parse.urlencode({
        "query.title": meta["title"], "query.author": meta["authors"][0], "rows": 6,
        "select": "DOI,title,subtitle,author,type,container-title,issued,published-print,published-online"})
    items = cache.get(key, search, crossref_body)["items"]
    hits = [found for found in map(parse_crossref, items) if acceptable(found, meta["title"], meta["authors"][0])]
    hits.sort(key=lambda found: -title_similarity(found["title"], meta["title"]))
    for doi in dois + [found["doi"] for found in hits]:
        body = cache.get(key, doi_urls(doi)[0], crossref_body)
        if body and acceptable(parse_crossref(body), meta["title"], meta["authors"][0]):
            return parse_crossref(body)
    if key in PROCEEDINGS:
        page = parse_page(cache.get(key, PROCEEDINGS[key], page_head) or "")
        if page and acceptable(page, meta["title"], meta["authors"][0]):
            volume = re.search(r"mlr\.press/v(\d+)/", PROCEEDINGS[key])
            return {**page, "url": PROCEEDINGS[key], "volume": volume.group(1) if volume else page["volume"]}
    return None


# ---------------------------------------------------------------- BibTeX fields

def escape(text: str) -> str:
    """Escape LaTeX special characters, leaving balanced $...$ mathematics alone."""
    text = re.sub(r'"([^"]*)"', r"``\1''", text)
    parts = text.split("$")
    if len(parts) % 2 == 0:
        parts = [text.replace("$", r"\$")]
    for i in range(0, len(parts), 2):
        part = re.sub(r"(?<!\\)([&%#_])", r"\\\1", parts[i])
        parts[i] = part.replace("~", r"\textasciitilde{}").replace("^", r"\textasciicircum{}")
    return "$".join(parts)


def protect(title: str) -> str:
    """Brace every word that BibTeX would spoil: a capital after its first letter, or a name."""
    words = []
    for word in title.split(" "):
        core = re.sub(r"^\W+|\W+$", "", word)
        inner = any(any(c.isupper() for c in piece[1:]) for piece in re.split(r"[-/–]", core))
        digits = any(c.isupper() for c in core) and any(c.isdigit() for c in core)
        if core and "$" not in word and (inner or digits or core.removesuffix("'s") in PROPER):
            words.append(word.replace(core, "{" + core + "}", 1))
        else:
            words.append(word)
    return escape(" ".join(words))


def tidy_name(name: str) -> str:
    """Repair three faults seen in publisher records, without changing who is named:
    "M. (Massimiliano)", an all-lower-case name, and "Rosa, Marcello La" for La Rosa."""
    if name.startswith("{"):
        return name
    name = re.sub(r"\b[A-Z]\.\s*\((\w+)\)", r"\1", name)
    name = re.sub(r"\s*\([^)]*\)", "", name)
    if name.islower():
        name = name.title()
    return re.sub(r"^([^,]+), (.+) (La|De|Di|Van|Von)$", r"\3 \1, \2", name)


def author_field(authors: list[str]) -> str:
    authors = [tidy_name(name) for name in authors]
    return " and ".join(escape(re.sub(r"(?<= )and(?= )", "{and}", name)) for name in authors)


def dashes(pages: str) -> str:
    return re.sub(r"\s*[-–]+\s*", "--", pages)


def published_entry(key: str, found: dict, arxiv: dict | None, ident: str) -> dict:
    kind = {"journal-article": "article", "proceedings-article": "inproceedings", "book-chapter": "incollection"}
    entry_type = kind[found["type"]]
    fields = {"author": author_field(found["authors"]), "title": protect(found["title"]), "year": found["year"],
              "journal" if entry_type == "article" else "booktitle": escape(found["venue"]),
              "series": escape(found.get("series", "")), "volume": found["volume"], "number": found["number"],
              "pages": dashes(found["pages"]),
              "publisher": "" if entry_type == "article" else escape(found["publisher"]),
              "doi": found["doi"], **arxiv_fields(arxiv, ident),
              "url": found.get("url") or "https://doi.org/" + found["doi"]}
    return {"type": entry_type, "key": key, "fields": {k: v for k, v in fields.items() if v}}


def arxiv_fields(meta: dict | None, ident: str) -> dict:
    return {"eprint": ident, "archivePrefix": "arXiv", "primaryClass": meta["category"]} if meta else {}


def misc_entry(key: str, **fields: str) -> dict:
    return {"type": "misc", "key": key, "fields": {k: v for k, v in fields.items() if v}}


# ---------------------------------------------------------------- records without an arXiv id

def doi_record(cache: Cache, key: str, doi: str) -> tuple[dict | None, str]:
    crossref, datacite = doi_urls(doi)
    body = cache.get(key, crossref, crossref_body)
    if body:
        return published_entry(key, parse_crossref(body), None, ""), "published"
    body = cache.get(key, datacite, lambda raw: json.loads(raw)["data"]["attributes"])
    if not body:
        return None, "neither Crossref nor DataCite has the DOI"
    found = parse_datacite(body)
    is_data = found["resource"] == "Dataset"
    note = ("Dataset" if is_data else found["resource"]) + (f". Licence: {found['licence']}" if found["licence"] else "")
    title = "{" + escape(found["title"]) + "}" if is_data else protect(found["title"])  # a dataset title is a name
    return misc_entry(key, author=author_field(found["authors"]), title=title, year=found["year"],
                      publisher=escape(found["publisher"]), note=escape(note), doi=found["doi"],
                      url="https://doi.org/" + found["doi"]), "dataset" if is_data else "preprint"


def hosted_record(cache: Cache, key: str, url: str) -> tuple[dict, str]:
    """GitHub repositories and Hugging Face datasets, from the host's public API."""
    if url.startswith("https://github.com/"):
        body = cache.get(key, url.replace("https://github.com/", "https://api.github.com/repos/"), json_body)
        owner, title, year = body["owner"]["login"], body["name"], body["created_at"][:4]
        licence, what = (body.get("license") or {}).get("spdx_id"), "Software repository"
        detail = ", created " + body["created_at"][:10]
    else:
        body = cache.get(key, url.replace("huggingface.co/datasets/", "huggingface.co/api/datasets/"), json_body)
        card = body.get("cardData") or {}
        owner, title, year = body["author"], card.get("pretty_name") or body["id"], body["createdAt"][:4]
        licence, what, detail = card.get("license"), "Dataset on Hugging Face", f", revision {body['sha'][:12]}"
    note = f"{what}{detail}. Licence: {licence or 'none stated by the host'}. Accessed {ACCESSED}"
    entry = misc_entry(key, author="{" + escape(owner) + "}", title="{" + escape(clean(title)) + "}", year=year,
                       howpublished=r"\url{" + url + "}", note=escape(note), url=url)
    return entry, "dataset" if key in DATASETS else "none"


def page_record(cache: Cache, key: str, url: str) -> tuple[dict | None, str]:
    """A proceedings page, or an essay or post described by JSON-LD or citation tags."""
    head = cache.get(key, url, page_head)
    if head is None:
        return None, "page not found"
    page = parse_page(head)
    if page and page["venue"]:
        volume = re.search(r"mlr\.press/v(\d+)/", url)
        return published_entry(key, {**page, "url": url, "volume": volume.group(1) if volume else page["volume"]},
                               None, ""), "published"
    title, authors, date, site = "", [], "", ""
    for block in re.findall(r"ld\+json[^>]*>(.*?)</script>", head, re.S):
        try:
            data = json.loads(block)
        except ValueError:
            continue
        if isinstance(data, dict) and data.get("headline") and data.get("author"):
            people = data["author"] if isinstance(data["author"], list) else [data["author"]]
            title, authors = clean(data["headline"]), [clean(p["name"]) for p in people]
            date = data.get("datePublished", "")
    if page:
        title, authors = page["title"], page["authors"]
    if not date and (stamp := re.search(r'<time[^>]*datetime="([^"]+)', head, re.I)):
        date = stamp.group(1)
    if not (title and authors and date):
        return None, "the page does not state a title, author and date"
    if name := re.search(r'property=["\']?og:site_name["\']?[^>]*content="([^"]+)"|content="([^"]+)" property=["\']?og:site_name', head):
        site = clean(name.group(1) or name.group(2)) + ", "
    return misc_entry(key, author=author_field(authors), title=protect(title), year=date[:4],
                      howpublished=r"\url{" + url + "}", note=escape(f"{site}{date[:10]}. Accessed {ACCESSED}"), url=url), "none"


def openreview_entry(key: str, row: dict, ident: str, index: dict | None) -> dict:
    """OpenReview requires a browser check, so the entry comes from an open index or, failing that,
    from the matrix record, and is marked for a human check. The checker reports it as UNCHECKABLE."""
    forum = re.search(r"([\w-]{10,})$", ident).group(1)
    if index:
        if title_similarity(index["title"], row["title"]) < THRESHOLD:
            raise ValueError(f"{key}: the index returned another paper: {index['title']}")
        row = {"title": index["title"], "year": str(index["year"]),
               "authors": "; ".join(person["name"] for person in index["authors"])}
        note = ("OpenReview preprint; record from Semantic Scholar; OpenReview page not checked by script because "
                "OpenReview blocks automated access")
    else:
        note = (f"Submission to ICLR 2027; record read from OpenReview on {ACCESSED}; not re-checked by script "
                "because OpenReview blocks automated access")
    authors = [name.strip() for name in row["authors"].split(";") if name.strip()] or ["Anonymous"]
    return misc_entry(key, author=author_field(authors), title=protect(row["title"]), year=row["year"], note=note,
                      url="https://openreview.net/forum?id=" + forum)


# ---------------------------------------------------------------- build

def build(cache: Cache) -> dict:
    matrix = matrix_rows()
    keys = cited_keys(matrix)
    source = {}
    for key in keys:
        row = matrix.get(key, {})
        source[key] = DATASETS.get(key) or row["identifier"].strip() or row["url"].strip()
    arxiv_ids = {key: ARXIV_RE.search(ident).group(1) for key, ident in source.items()
                 if ident.lower().startswith("arxiv:")}
    arxiv = load_arxiv(cache, arxiv_ids)

    entries, status, unresolved = [], {}, {}
    for key in keys:
        ident, entry = source[key], None
        try:
            if key in arxiv_ids:
                meta = arxiv.get(key)
                if meta is None:
                    unresolved[key] = "arXiv has no such identifier"
                    continue
                if found := published_version(cache, key, meta):
                    entry, status[key] = published_entry(key, found, meta, arxiv_ids[key]), "published"
                else:
                    entry = misc_entry(key, author=author_field(meta["authors"]), title=protect(meta["title"]),
                                       year=meta["year"], **arxiv_fields(meta, arxiv_ids[key]),
                                       url="https://arxiv.org/abs/" + arxiv_ids[key])
                    status[key] = "preprint"
            elif ident.lower().startswith("doi:"):
                entry, result = doi_record(cache, key, ident[4:])
            elif re.match(r"https://(github\.com|huggingface\.co/datasets)/", ident):
                entry, result = hosted_record(cache, key, ident)
            else:
                url = ident.replace("openreview:", "https://openreview.net/forum?id=")
                entry, result = page_record(cache, key, url)
            if entry is None:
                unresolved[key] = result
                continue
            status.setdefault(key, result if key not in arxiv_ids else "")
            entries.append(entry)
        except Refused as err:
            if "openreview" not in ident:
                unresolved[key] = f"the source refuses automated access ({err})"
                continue
            index = cache.get(key, INDEXED[key], lambda raw: json.loads(raw)["data"][0]) if key in INDEXED else None
            entries.append(openreview_entry(key, matrix[key], ident, index))
            status[key] = "human"
    return {"keys": keys, "entries": entries, "status": status, "unresolved": unresolved,
            "arxiv": arxiv, "matrix": matrix}


# ---------------------------------------------------------------- report

# Found by reading the sources on 2026-12-27; the script cannot detect these.
# Columns as in literature/corrections.csv: key, field, severity, correction, source.
CORRECTIONS = [
    ("lecun2022path", "url", "WRONG", "The url is not the paper. It is a slide deck headed 'Paper Review by "
     "Hongzheng Wang'. Use https://openreview.net/forum?id=BZ5a1r-kVsf.", "first slide and PDF metadata of the url"),
    ("weinzierl2025transfer", "notes", "CAVEAT", "The journal has published a correction to this article, "
     "doi:10.1007/s12599-026-00988-0. We have not read it.", "Crossref record of the correction"),
    ("lamas2026latency", "identifier", "CAVEAT", "The arXiv comment says this submission was intended as an update "
     "of arXiv:2601.10560 and that later updates will appear there. Cite arXiv:2601.10560.",
     "arXiv comment of 2607.13359"),
]


def proposed_corrections(result: dict, aliases: list[list[str]]) -> list[tuple]:
    rows = list(CORRECTIONS)
    for entry in result["entries"]:
        row, fields = result["matrix"].get(entry["key"]), entry["fields"]
        if row and row["year"].strip() != fields["year"]:
            what = ("the published version" if result["status"][entry["key"]] == "published"
                    else "the year the repository was created")
            source = "doi:" + fields["doi"] if "doi" in fields else fields["url"]
            rows.append((entry["key"], "year", "MINOR", f"{fields['year']}, not {row['year']}: {what}.", source))
    for keep, *others in aliases:
        rows.append((keep, "key", "MINOR", f"The same paper is also cited as {', '.join(others)}. Keep {keep}.",
                     "literature/matrix.csv, merged key"))
    return rows


LECUN_ROUTE = ("`lecun2022path`: author, title and year come from Semantic Scholar's public API (no key). OpenAlex has "
               "no record of it. The index gives no version, venue or OpenReview identifier, so the entry states no "
               "version, and the link rests on the identifier in the matrix, which came from a web search.")
LIMITS = [
    "DBLP was not used: it answers scripts with a bot-check page (HTTP 202).",
    "OpenReview was not used: record pages and the record API require a browser check. Papers published only "
    "there (TMLR, some workshops) therefore stay preprints here even when the arXiv comment names the venue.",
    "ICLR 2022 has no volume at proceedings.iclr.cc, NeurIPS 2026 none at proceedings.neurips.cc.",
    "The ICLR and PMLR links in `PROCEEDINGS` came from one title search of the volume indexes on 2026-12-27. "
    "A paper whose title changed a lot before publication would be missed there and in the Crossref search.",
    "`check_refs.py` compares title, authors and year. Volume, pages and publisher come from the same "
    "records but are not compared a second time. The checker and the builder share their response parsers.",
    "Springer gives a print year of 2027 for two chapters from 2025 and 2026 workshops (`oyamada2025llm`, "
    "`weytjens2026goliath`). The entries follow the publisher.",
    "Hugging Face and GitHub creators are account names, because the hosts state no author names.",
    "Cached Crossref records omit reference lists, abstracts and affiliations; cached web pages keep only their metadata tags.",
]


def bullets(lines: list[str]) -> str:
    return "\n".join(f"- {line}" for line in lines) or "None."


def matrix_differences(result: dict) -> list[str]:
    rows = []
    for entry in result["entries"]:
        row, fields = result["matrix"].get(entry["key"]), entry["fields"]
        if not row:
            continue
        title = cr_title(fields["title"])
        if norm(row["title"]) != norm(title):
            sim = title_similarity(row["title"], title)
            rows.append(f"`{entry['key']}` title ({sim:.2f}): matrix \"{row['title']}\"; now \"{title}\"")
        if row["year"].strip() != fields["year"]:
            rows.append(f"`{entry['key']}` year: matrix {row['year'] or 'empty'}; now {fields['year']} "
                        f"({result['status'][entry['key']]})")
        ours = fields["author"].split(" and ")
        theirs = [name for name in row["authors"].split(";") if name.strip()]
        if theirs and "et al" not in row["authors"] and len(theirs) != len(ours):
            rows.append(f"`{entry['key']}` authors: matrix lists {len(theirs)} without \"et al.\"; now {len(ours)}")
        first = theirs[0].strip() if theirs else ""
        if first and not same_family(fields["author"].split(" and ")[0], first):
            rows.append(f"`{entry['key']}` first author: matrix {first}; now {fields['author'].split(' and ')[0]}")
    return rows


def cr_title(title: str) -> str:
    return re.sub(r"\\([&%#_$])", r"\1", title).replace("{", "").replace("}", "")


def write_report(result: dict) -> None:
    entries, status, matrix = result["entries"], result["status"], result["matrix"]
    kinds = {kind: [e for e in entries if status[e["key"]] == kind]
             for kind in ("published", "preprint", "dataset", "none", "human")}
    venue = [f"`{e['key']}`: {e['fields'].get('journal') or e['fields'].get('booktitle')}, {e['fields']['year']}, "
             + (e["fields"].get("doi") or e["fields"]["url"]) for e in kinds["published"]]
    comments = [f"`{key}`: {meta['journal_ref'] or meta['comment']}" for key, meta in result["arxiv"].items()
                if status.get(key) == "preprint" and re.search(
                    r"accept|appear|publish|proceedings|workshop|spotlight|ICLR|ICML|NeurIPS|AAAI|TMLR|Transactions",
                    meta["journal_ref"] + meta["comment"], re.I)]
    used, aliases = set(result["keys"]), []
    for names in {tuple(matrix[key]["names"]) for key in used if key in matrix}:
        both = [name for name in names if name in used]
        if len(both) > 1:
            aliases.append(both)
    aliases.sort()
    table = "\n".join("| " + " | ".join(row) + " |" for row in proposed_corrections(result, aliases))
    authors = []
    for e in kinds["published"]:
        meta = result["arxiv"].get(e["key"])
        if meta:
            ours = e["fields"]["author"].split(" and ")
            if len(ours) != len(meta["authors"]) or not all(map(same_family, ours, meta["authors"])):
                authors.append(f"`{e['key']}`: published \"{e['fields']['author']}\"; arXiv \"{'; '.join(meta['authors'])}\"")
    if OUT.exists():
        with open(OUT, newline="", encoding="utf-8") as handle:
            checks = list(csv.DictReader(handle))
        counts = {name: sum(row["status"] == name for row in checks) for name in sorted({r["status"] for r in checks})}
        check = ", ".join(f"{name} {n}" for name, n in counts.items()) + ".\n\n" + bullets(
            [f"`{r['key']}` {r['status']}: {r['detail']}" for r in checks if r["status"] != "MATCH"])
    else:
        check = "Not run yet."
    REPORT.write_text(f"""# References report

Written by `scripts/make_refs.py`. Metadata fetched {ACCESSED}.

| | Count |
|---|---:|
| Keys to cover | {len(result['keys'])} |
| Entries in `refs.bib` | {len(entries)} |
| Published version used | {len(kinds['published'])} |
| Preprint only | {len(kinds['preprint'])} |
| Datasets | {len(kinds['dataset'])} |
| No persistent identifier (excluding datasets) | {len(kinds['none'])} |
| Needs a human check (OpenReview) | {len(kinds['human'])} |
| Not resolved, no entry | {len(result['unresolved'])} |

## Last network check (`scripts/check_refs.py`)

{check}

## Needs a human check

OpenReview requires a browser check, so no script has confirmed these. The three submissions were built from the matrix record. Open each page, compare the title, authors and year, and see whether the ICLR 2027 decisions (due 16 December 2026 on the ICLR dates page, see `literature/spotcheck_report.md`) changed the status or revealed the authors.

{bullets([f"`{e['key']}`: {cr_title(e['fields']['title'])}, {e['fields']['author']}, {e['fields']['year']}, {e['fields']['url']}" for e in kinds['human']])}

{LECUN_ROUTE}

## Not resolved

These keys have no entry, so `make refs` fails until each is resolved or no longer cited.

{bullets([f"`{key}` ({matrix[key]['title']}): {why}" for key, why in result['unresolved'].items()])}

## No persistent identifier

{bullets([f"`{e['key']}`: {e['fields']['url']}" for e in kinds['none']])}

## One paper, two cited keys

Both keys have an entry. The paper should use the first, or the work is listed twice.

{bullets(["`" + "` and `".join(names) + "`" for names in aliases])}

## Differences from the matrix

Titles are compared after normalisation. Similarity is in brackets.

{bullets(matrix_differences(result))}

## Published and arXiv author lists differ

{bullets(authors)}

## Proposed corrections to the matrix

Columns as in `literature/corrections.csv`. Nothing has been applied.

| key | field | severity | correction | source |
|---|---|---|---|---|
{table}

## Published versions used

{bullets(venue)}

## Preprint entries whose arXiv record names a venue

No publisher metadata was found for these, so the entry stays `@misc`. The text is the arXiv comment or journal reference.

{bullets(comments)}

## Preprints

{', '.join(f"`{e['key']}`" for e in kinds['preprint'])}

## Limits

{bullets(LIMITS)}
""", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--refresh", action="store_true", help="fetch every record again")
    cache = Cache(parser.parse_args().refresh)
    try:
        result = build(cache)
    except FetchFailed as err:
        print(f"a source could not be reached, nothing written; run again: {err}")
        return 1
    KEYS.write_text("# Written by scripts/make_refs.py. One citation key per line.\n"
                    + "\n".join(result["keys"]) + "\n", encoding="utf-8")
    header = "Written by scripts/make_refs.py from the metadata in paper/refs_cache/. Do not edit by hand.\n\n"
    BIB.write_text(header + "\n".join(map(format_entry, result["entries"])), encoding="utf-8")
    write_report(result)
    print(f"{len(result['keys'])} keys, {len(result['entries'])} entries, {len(result['unresolved'])} not resolved, "
          f"{cache.requests} requests")
    return 0


if __name__ == "__main__":
    sys.exit(main())
