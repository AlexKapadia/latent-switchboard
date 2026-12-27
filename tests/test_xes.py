import gzip
import warnings

import pandas as pd
import pytest

from eventjepa.data import canonicalise
from eventjepa.realdata import LOGS, available, raw_paths
from eventjepa.xes import read_xes

XES = """<?xml version="1.0" encoding="UTF-8"?>
<log xes.version="1.0" {ns}>
  <extension name="Time" prefix="time" uri="http://www.xes-standard.org/time.xesext"/>
  <global scope="event"><string key="concept:name" value="default"/></global>
  <string key="concept:name" value="the log"/>
  <trace>
    <string key="concept:name" value="case B"/>
    <int key="amount" value="500"/>
    <event>
      <string key="concept:name" value="submit &amp; sign"/>
      <string key="org:resource" value="Zoë"/>
      <date key="time:timestamp" value="2024-01-02T09:00:00.123+01:00"/>
      <boolean key="closed" value="true"/>
      <float key="cost" value="1.5"/>
    </event>
    <event>
      <string key="concept:name" value="tie, second in file"/>
      <date key="time:timestamp" value="2024-01-02T10:00:00+01:00"/>
    </event>
    <event>
      <string key="concept:name" value="another tie"/>
      <string key="org:resource" value="Ann"/>
      <date key="time:timestamp" value="2024-01-02T09:00:00Z"/>
    </event>
  </trace>
  <trace>
    <string key="concept:name" value="case A"/>
    <event>
      <string key="concept:name" value="submit"/>
      <string key="org:resource" value="Bob"/>
      <date key="time:timestamp" value="2023-12-31T23:30:00.000-02:00"/>
    </event>
  </trace>
</log>
"""


@pytest.fixture(params=["", 'xmlns="http://www.xes-standard.org/"'])
def small(tmp_path, request):
    path = tmp_path / "small.xes"
    path.write_text(XES.format(ns=request.param), encoding="utf-8")
    return path


def with_pm4py(path) -> pd.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import pm4py

        raw = pm4py.read_xes(str(path), return_legacy_log_object=False)
    return pd.DataFrame(
        {
            "case_id": raw["case:concept:name"].astype(str),
            "activity": raw["concept:name"],
            "resource": raw["org:resource"],
            "timestamp": raw["time:timestamp"],
        }
    )


def assert_readers_agree(path):
    ours, theirs = read_xes(path), with_pm4py(path)
    assert len(ours) == len(theirs)
    for c in ("case_id", "activity"):  # file order, before any sorting
        assert ours[c].tolist() == theirs[c].tolist()
    pd.testing.assert_frame_equal(canonicalise(ours), canonicalise(theirs), check_dtype=False)


def test_reads_every_field(small):
    df = read_xes(small, event_attributes=["closed", "cost"], case_attributes=["amount"])
    assert df["case_id"].tolist() == ["case B"] * 3 + ["case A"]
    assert df["activity"].tolist() == ["submit & sign", "tie, second in file", "another tie", "submit"]
    assert df["resource"].tolist()[0] == "Zoë" and df["resource"].isna().tolist() == [False, True, False, False]
    assert df["timestamp"].iloc[0] == pd.Timestamp("2024-01-02T08:00:00.123Z")
    assert df["timestamp"].iloc[3] == pd.Timestamp("2024-01-01T01:30:00Z")
    assert df["closed"].iloc[0] is True and df["cost"].iloc[0] == 1.5
    assert df["case:amount"].iloc[0] == 500 and pd.isna(df["case:amount"].iloc[3])


def test_gzip_gives_the_same_frame(small, tmp_path):
    packed = tmp_path / "small.xes.gz"
    packed.write_bytes(gzip.compress(small.read_bytes()))
    pd.testing.assert_frame_equal(read_xes(packed), read_xes(small))


def test_nested_attributes_are_ignored(small):
    """pm4py returns a dictionary here; we keep the plain value. No log in use has this."""
    text = small.read_text(encoding="utf-8")
    nested = text.replace('value="Ann"/>', 'value="Ann"><string key="concept:name" value="nested"/></string>')
    plain = read_xes(small)
    assert nested != text
    small.write_text(nested, encoding="utf-8")
    pd.testing.assert_frame_equal(read_xes(small), plain)


def test_malformed_logs_are_errors(small):
    text = small.read_text(encoding="utf-8")
    small.write_text(text.replace('<date key="time:timestamp" value="2024-01-02T09:00:00Z"/>', ""), encoding="utf-8")
    with pytest.raises(ValueError, match="time:timestamp"):
        read_xes(small)
    small.write_text(text.replace('<string key="concept:name" value="case A"/>', ""), encoding="utf-8")
    with pytest.raises(ValueError, match="concept:name"):
        read_xes(small)
    small.write_text("<html><body>504</body></html>")
    with pytest.raises(ValueError, match="not 'log'"):
        read_xes(small)


def test_agrees_with_pm4py_on_a_small_log(small):
    assert_readers_agree(small)


@pytest.mark.skipif(not available("bpic2012"), reason="raw data absent")
def test_agrees_with_pm4py_on_bpic2012():
    assert_readers_agree(raw_paths("bpic2012")[0])


def test_every_log_spec_is_complete():
    for spec in LOGS.values():
        assert spec.files and set(spec.published) <= set(spec.tasks)
