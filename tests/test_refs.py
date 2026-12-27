"""Bibliography parser, comparison and builder rules. No network."""
import json

import pytest

from scripts import check_refs as cr
from scripts import make_refs as mr

ENTRY = """@inproceedings{math2026des,
  author    = {Hugo Math and Forstenh{\\"a}usler, Maximilian and van der Aalst, Wil},
  title     = {{DES-JEPA}: Learning a Shared Vocabulary \\& More},
  year      = {2026},
  booktitle = {Proceedings of Something},
  eprint    = {2610.38445}
}
"""
FOUND = {"title": "DES-JEPA: Learning a Shared Vocabulary & More", "year": "2026",
         "authors": ["Hugo Math", "Maximilian Forstenhäusler", "Wil van der Aalst"]}


@pytest.fixture
def fields():
    return cr.parse_bib(ENTRY)[0]["fields"]


def test_round_trip():
    entries = cr.parse_bib("a comment\n" + ENTRY)
    assert (entries[0]["type"], entries[0]["key"]) == ("inproceedings", "math2026des")
    assert cr.format_entry(entries[0]) == ENTRY
    assert cr.parse_bib(cr.format_entry(entries[0])) == entries


@pytest.mark.parametrize("broken", ["@misc{a, title = {x}", "@misc{a, title = {x{y}, year = {2020}}",
                                    "@misc{a, title = {x} year = {2020}}", "@misc{a, year = {1}, year = {2}}"])
def test_bad_syntax_is_rejected(broken):
    with pytest.raises(cr.BibError):
        cr.parse_bib(broken)


def test_correct_entry_matches(fields):
    assert cr.compare(fields, FOUND) == []


def test_wrong_title_is_flagged(fields):
    assert cr.compare(fields, {**FOUND, "title": "A Survey of Shared Vocabularies"}) == ["title"]


def test_wrong_author_order_is_flagged(fields):
    assert cr.compare(fields, {**FOUND, "authors": FOUND["authors"][::-1]}) == ["authors"]


def test_missing_author_is_flagged(fields):
    assert cr.compare(fields, {**FOUND, "authors": FOUND["authors"][:2]}) == ["authors"]


def test_wrong_year_is_flagged(fields):
    assert cr.compare(fields, {**FOUND, "year": "2025"}) == ["year"]
    assert cr.compare(fields, {**FOUND, "year": "2025"}, check_year=False) == []


def test_title_normalisation():
    assert cr.norm("{VICR}eg: Forstenh{\\\"a}usler \\& {\\'E}cole, Stra{\\ss}e") == "vicreg forstenhausler ecole strasse"
    assert cr.norm("Forstenhäusler") == cr.norm('Forstenh\\"{a}usler') == cr.norm('Forstenh\\"ausler')
    assert cr.norm("Müller–Łódź") == "muller lodz"


def test_family_names():
    assert cr.same_family("van Dongen, Boudewijn", "Boudewijn van Dongen")
    assert cr.same_family("de la Banda, Maria Garcia", "Maria Garcia de la Banda")
    assert not cr.same_family("Li, Hao", "Hao Lin")
    assert not cr.same_family("Dongen, Boudewijn", "van Dongen, Boudewijn")


def test_publisher_name_faults_are_repaired():
    for raw, tidy in [("Rosa, Marcello La", "La Rosa, Marcello"), ("chen, shaowen", "Chen, Shaowen"),
                      ("de Leoni, M. (Massimiliano)", "de Leoni, Massimiliano"),
                      ("Lu, Yifan (Louie)", "Lu, Yifan"), ("Wang, Di", "Wang, Di"), ("{ACME la}", "{ACME la}")]:
        assert mr.tidy_name(raw) == tidy
        assert cr.same_family(raw, tidy)


def test_duplicate_keys_are_detected():
    entries = cr.parse_bib(ENTRY + ENTRY.replace("math2026des", "Math2026DES"))
    assert cr.duplicate_keys(entries) == ["Math2026DES"]
    assert any("duplicate" in problem for problem in cr.offline_problems(entries, []))


def test_offline_problems():
    entries = cr.parse_bib("@article{a2020b, title = {T}, year = {20}}")
    text = "\n".join(cr.offline_problems(entries, ["a2020b", "absent2021"]))
    for expected in ("missing author", "missing journal", "no doi, eprint or url", "four digits", "absent2021: cited"):
        assert expected in text


@pytest.mark.parametrize("entry_year, status", [("2026", "MATCH"), ("2025", "DIFFERS")])
def test_check_entry_uses_the_first_arxiv_year(fields, entry_year, status):
    assert cr.check_entry({**fields, "year": entry_year}, {"2610.38445": FOUND}, set())[0] == status


def test_check_entry_failures(fields, monkeypatch):
    assert cr.check_entry(fields, {}, set())[0] == "NOT_FOUND"
    assert cr.check_entry(fields, {}, {"2610.38445"})[0] == "FETCH_FAILED"
    monkeypatch.setattr(cr, "fetch_doi", lambda doi: None)
    assert cr.check_entry({"doi": "10.1/x"}, {}, set())[:2] == ("NOT_FOUND", "doi")

    def fail(error):
        def get(*args, **kwargs):
            raise error
        monkeypatch.setattr(cr, "http_get", get)
        return cr.check_entry({"url": "https://example.org"}, {}, set())[:2]
    status, detail = fail(cr.FetchFailed("timeout"))
    assert status == "NO_IDENTIFIER" and "unreachable" in detail
    assert fail(cr.Refused("browser check"))[0] == "UNCHECKABLE"


def exception(**changes):
    return {"key": "k", "field": "arxiv:authors", "expected_difference": "A B; C D", "reason": "r",
            "source_checked": "s", "date": "2026-12-27", **changes}


def test_a_listed_difference_is_excused_only_while_it_is_the_same():
    differs = ("k", "DIFFERS", "arxiv:authors", {"arxiv:authors": "A B; C D"})
    assert cr.apply_exceptions(*differs, []) == ("DIFFERS", "arxiv:authors", True, [])
    row = exception()
    assert cr.apply_exceptions(*differs, [row]) == ("EXCEPTION", "arxiv:authors", False, [row])
    for other in (exception(key="other"), exception(field="doi:authors"), exception(expected_difference="C D; A B")):
        assert cr.apply_exceptions(*differs, [other])[0::2] == ("DIFFERS", True)
    two = ("k", "DIFFERS", "x", {"arxiv:authors": "A B; C D", "doi:year": "2020"})
    assert cr.apply_exceptions(*two, [row])[:3] == ("DIFFERS", "doi:year", True)


def test_uncheckable_fails_unless_listed_and_is_never_a_match():
    refused = ("k", "UNCHECKABLE", "browser check", {})
    assert cr.apply_exceptions(*refused, [exception()])[2]
    status, _, failed, _ = cr.apply_exceptions(*refused, [exception(field="record")])
    assert (status, failed) == ("UNCHECKABLE", False)


@pytest.mark.parametrize("arxiv_authors, code, message", [
    (["Cy D", "Ann B"], 0, "applies"),       # the difference that is listed
    (["Ann B", "Cy D"], 1, "STALE"),         # the difference has gone
    (["Eve F", "Ann B"], 1, "DIFFERS"),      # a different difference
])
def test_checker_exit_code_with_exceptions(tmp_path, monkeypatch, capsys, arxiv_authors, code, message):
    (tmp_path / "r.bib").write_text("@misc{k, author = {Ann B and Cy D}, title = {T}, year = {2026},"
                                    " eprint = {2601.00001}}")
    (tmp_path / "keys").write_text("k\n")
    (tmp_path / "e.csv").write_text(",".join(cr.EXCEPTION_COLUMNS) + "\nk,arxiv:authors,Cy D; Ann B,why,src,2026\n")
    found = {"title": "T", "authors": arxiv_authors, "year": "2026"}
    monkeypatch.setattr(cr, "fetch_arxiv", lambda ids: ({"2601.00001": found}, set()))
    monkeypatch.setattr("sys.argv", ["check_refs.py", "--bib", str(tmp_path / "r.bib"), "--keys", str(tmp_path / "keys"),
                                     "--exceptions", str(tmp_path / "e.csv"), "--out", str(tmp_path / "out.csv")])
    assert cr.main() == code
    assert message in capsys.readouterr().out


def test_incomplete_exceptions_are_rejected(tmp_path):
    path = tmp_path / "e.csv"
    path.write_text(",".join(cr.EXCEPTION_COLUMNS) + "\nk,record,x,,s,2026\n")
    with pytest.raises(ValueError, match="every column"):
        cr.read_exceptions(path)
    path.write_text("key,reason\nk,x\n")
    with pytest.raises(ValueError, match="columns"):
        cr.read_exceptions(path)


def test_protect_and_escape():
    assert mr.protect("VICReg for LLM-based Agents: A Study") == "{VICReg} for {LLM-based} Agents: A Study"
    assert mr.protect("Who&When at 5%") == r"{Who\&When} at 5\%"
    assert mr.escape("$\\tau$-bench costs $5") == r"\$\tau\$-bench costs \$5"
    assert mr.escape("$\\tau_1$-bench & co") == r"$\tau_1$-bench \& co"


def test_published_version_must_be_the_same_work():
    found = {"type": "journal-article", "title": "From Source to Target", "authors": ["Weinzierl, Sven"]}
    title, first = "From Source to Target", "Sven Weinzierl"
    assert mr.acceptable(found, title, first)
    assert not mr.acceptable({**found, "type": "posted-content"}, title, first)
    assert not mr.acceptable({**found, "authors": ["Li, Hao"]}, title, first)
    assert not mr.acceptable({**found, "title": "Something Else Entirely"}, title, first)
    long = "From Source to Target: Leveraging Transfer Learning for Predictive Process Monitoring in Organizations"
    assert not mr.acceptable({**found, "title": "Correction: " + long}, long, first)


def test_cache_is_used_and_refusals_are_remembered(tmp_path, monkeypatch):
    monkeypatch.setattr(mr, "CACHE", tmp_path)
    calls = []

    def fake(url, **kwargs):
        calls.append(url)
        if "refused" in url:
            raise mr.Refused("HTTP 403 " + url)
        return b'{"a": 1}'
    monkeypatch.setattr(mr, "http_get", fake)
    for _ in range(2):
        cache = mr.Cache(refresh=False)
        assert cache.get("k", "https://x/ok", json.loads) == {"a": 1}
        with pytest.raises(mr.Refused):
            cache.get("k", "https://x/refused", json.loads)
    assert len(calls) == 2
    mr.Cache(refresh=True).get("k", "https://x/ok", json.loads)
    assert len(calls) == 3
