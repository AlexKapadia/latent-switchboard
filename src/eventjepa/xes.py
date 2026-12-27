"""A small XES reader that uses only the Python standard library (and pandas for output).

It exists so that released code does not depend on ``pm4py`` (AGPL v3), which is kept as a
development dependency and used only to cross-check this reader in ``tests/test_xes.py``.

Supported: plain and gzipped files, any XML namespace, the scalar attribute types of XES
(string, date, int, float, boolean, id). Not supported, and ignored: list and container
attributes, attributes nested inside other attributes, ``global`` defaults, extensions and
classifiers. Events and traces come back in file order; nothing is sorted or dropped.
"""

from __future__ import annotations

import gzip
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

CASE = "case:"
SCALARS = {"string", "date", "int", "float", "boolean", "id"}


def _open(path: Path):
    with path.open("rb") as f:
        zipped = f.read(2) == b"\x1f\x8b"
    return gzip.open(path, "rb") if zipped else path.open("rb")


def _local(tag: str) -> str:
    return tag.rpartition("}")[2]


def _convert(kind: str, value: str):
    if kind == "int":
        return int(value)
    if kind == "float":
        return float(value)
    if kind == "boolean":
        return value.strip().lower() == "true"
    return value  # dates stay as text here and are parsed in one go by the caller


def _attributes(element, wanted: set[str]) -> dict:
    out = {}
    for child in element:
        key = child.get("key")
        kind = _local(child.tag)
        if key in wanted and kind in SCALARS:
            out[key] = _convert(kind, child.get("value"))
    return out


def read_xes(path, event_attributes=(), case_attributes=()) -> pd.DataFrame:
    """Read an XES log: one row per event, in file order.

    Columns are ``case_id``, ``activity``, ``resource`` and ``timestamp`` (from the standard
    keys ``concept:name``, ``org:resource`` and ``time:timestamp``; timestamps in UTC), then
    each requested event attribute under its own name, then each requested trace attribute
    prefixed with ``case:``. An absent attribute is ``None``. A trace without a name, or an
    event without a timestamp, is an error rather than a guess.
    """
    event_attributes, case_attributes = list(event_attributes), list(case_attributes)
    event_keys = {"concept:name", "org:resource", "time:timestamp", *event_attributes}
    case_keys = {"concept:name", *case_attributes}
    rows: list[tuple] = []
    with _open(Path(path)) as f:
        root = None
        for step, element in ET.iterparse(f, events=("start", "end")):
            if step == "start":
                if root is None:
                    root = element
                    if _local(root.tag) != "log":
                        raise ValueError(f"{path}: root element is {_local(root.tag)!r}, not 'log'")
                continue
            if _local(element.tag) != "trace":
                continue
            case = _attributes(element, case_keys)
            if case.get("concept:name") is None:
                raise ValueError(f"{path}: a trace has no concept:name")
            tail = tuple(case.get(k) for k in case_attributes)
            for child in element:
                if _local(child.tag) != "event":
                    continue
                e = _attributes(child, event_keys)
                rows.append(
                    (
                        str(case["concept:name"]), e.get("concept:name"), e.get("org:resource"),
                        e.get("time:timestamp"), *(e.get(k) for k in event_attributes), *tail,
                    )
                )
            root.clear()  # frees finished traces, so memory stays flat
    names = ["case_id", "activity", "resource", "timestamp", *event_attributes]
    df = pd.DataFrame(rows, columns=names + [CASE + k for k in case_attributes])
    if df["timestamp"].isna().any():
        raise ValueError(f"{path}: {int(df['timestamp'].isna().sum())} events have no time:timestamp")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, format="ISO8601")
    return df
