"""The checker states what it did not check, and notes online-year/print-volume pairs."""
import json
import urllib.parse

from reference_checker import checker, review
from reference_checker.checker import SCOPE_NOTE, check_note, markdown

DOI = "10.1000/online.first"
TITLE = "Adaptive Assignment in a Field Experiment"
LINK = f"[Rivera, Ana (2023). {TITLE}](https://doi.org/{DOI})"


class OnlineFirstClient:
    """A Crossref record published online in 2023 and printed in 2024."""

    def __init__(self, *args, **kwargs):
        pass

    def get(self, url):
        if "/doiRA/" in url:
            return {"status": 200, "data": [{"RA": "Crossref"}]}
        if url.endswith("/works/" + urllib.parse.quote(DOI, safe="")):
            return {"status": 200, "data": {"message": {
                "title": [TITLE], "author": [{"family": "Rivera"}], "DOI": DOI,
                "container-title": ["Journal of Examples"], "volume": "22", "page": "781-836",
                "published-online": {"date-parts": [[2023, 11]]},
                "published-print": {"date-parts": [[2024, 4]]}}}}
        raise AssertionError(url)


def _rows(line):
    return check_note("## References\n\n- " + line + "\n", OnlineFirstClient())


def test_online_year_with_print_volume_gets_a_non_blocking_advisory():
    row, = _rows(f"**{LINK}** (*Journal of Examples*, 22(2), 781–836).")

    assert row["advisories"] == ["cited 2023 is the online year; volume 22 is dated 2024 in print"]
    assert (row["tier"], row["classification"], row["text_fidelity"]) == ("CONFIRMED", "MATCH", ["OK"])


def test_online_year_without_a_volume_gets_no_advisory():
    row, = _rows(f"{LINK} (*Journal of Examples*, advance online).")

    assert "advisories" not in row


def test_print_year_with_print_volume_gets_no_advisory():
    row, = _rows(f"{LINK.replace('(2023)', '(2024)')} (*Journal of Examples*, 22(2), 781–836).")

    assert "advisories" not in row


def test_an_unrelated_number_equal_to_the_volume_does_not_count():
    row, = _rows(f"{LINK} (Working paper, 22 pages).")

    assert "advisories" not in row


def test_markdown_report_states_scope_and_lists_advisories():
    report = markdown(_rows(f"{LINK} (*Journal of Examples*, 22(2), 781–836)."))

    assert SCOPE_NOTE in report
    assert "Advisories (do not block):" in report
    assert f"- {DOI} (line 3): cited 2023 is the online year" in report


def test_markdown_report_without_advisories_still_states_scope():
    report = markdown(_rows(LINK))

    assert SCOPE_NOTE in report
    assert "Advisories" not in report


def test_checker_json_output_states_scope(tmp_path, capsys, monkeypatch):
    note = tmp_path / "note.md"
    note.write_text(f"## References\n\n- {LINK}\n", encoding="utf-8")
    monkeypatch.setattr(checker, "RegistryClient", OnlineFirstClient)

    checker.main([str(note), "--format", "json"])

    assert json.loads(capsys.readouterr().out)["scope"] == SCOPE_NOTE


def test_raise_output_states_scope_and_carries_advisories(tmp_path, capsys, monkeypatch):
    note = tmp_path / "note.md"
    note.write_text(f"## References\n\n- {LINK} (*Journal of Examples*, 22(2), 781–836).\n", encoding="utf-8")
    monkeypatch.setattr(review, "RegistryClient", OnlineFirstClient)
    monkeypatch.setattr(review, "DEFAULT_REPO_ROOT", tmp_path)
    monkeypatch.setattr(review, "DEFAULT_STORE", tmp_path / "store")

    assert review.main(["raise", str(note)]) == 0

    payload = json.loads(capsys.readouterr().out)
    assert payload["scope"] == SCOPE_NOTE
    assert payload["advisories"] == [{"note": "note.md", "doi": DOI, "line": 3,
                                      "advisory": "cited 2023 is the online year; volume 22 is dated 2024 in print"}]
    assert payload["items"] == [] and payload["defects"] == []
