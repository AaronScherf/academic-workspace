import json
import tempfile
import unittest
from pathlib import Path

from discovery.discover_journal_articles.discovery import Topic, Work
from discovery.discover_journal_articles.metadata_sidecar import sidecar_path, write_sidecar


def _work():
    return Work(
        openalex_id="W1", doi="10.1/abc", title="A Paper", authors=["Jane Doe"],
        year=2024, abstract="...", concepts=["Climate change"], page_count=12,
        topics=[Topic(id="https://openalex.org/T1", display_name="Climate Adaptation", score=0.87)],
    )


class TestSidecarPath(unittest.TestCase):
    def test_replaces_pdf_extension(self):
        self.assertEqual(sidecar_path(Path("/x/paper.pdf")), Path("/x/paper.meta.json"))


class TestWriteSidecar(unittest.TestCase):
    def test_writes_expected_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "paper.pdf"
            pdf_path.write_bytes(b"%PDF-1.4")

            write_sidecar(pdf_path, _work(), relevance_score=0.82, source_tier="open_access")

            data = json.loads((Path(tmp) / "paper.meta.json").read_text(encoding="utf-8"))
            self.assertEqual(data["title"], "A Paper")
            self.assertEqual(data["authors"], ["Jane Doe"])
            self.assertEqual(data["year"], 2024)
            self.assertEqual(data["doi"], "10.1/abc")
            self.assertEqual(data["concepts"], ["Climate change"])
            self.assertEqual(data["source_tier"], "open_access")
            self.assertEqual(data["relevance_score"], 0.82)
            self.assertEqual(data["page_count"], 12)

    def test_null_relevance_score_for_unscored_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "paper.pdf"
            write_sidecar(pdf_path, _work(), relevance_score=None, source_tier="unpaywall")
            data = json.loads((Path(tmp) / "paper.meta.json").read_text(encoding="utf-8"))
            self.assertIsNone(data["relevance_score"])

    def test_writes_topics(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "paper.pdf"
            write_sidecar(pdf_path, _work(), relevance_score=0.82, source_tier="open_access")

            data = json.loads((Path(tmp) / "paper.meta.json").read_text(encoding="utf-8"))
            self.assertEqual(data["topics"], [{"id": "https://openalex.org/T1", "display_name": "Climate Adaptation", "score": 0.87}])


if __name__ == "__main__":
    unittest.main()


def test_sidecar_records_a_reference_check_caveat_only_when_there_is_one(tmp_path):
    work = Work(openalex_id="W1", doi="10.1/x", title="T", authors=["A B"], year=2020, abstract="x")
    plain, noted = tmp_path / "plain.pdf", tmp_path / "noted.pdf"
    write_sidecar(plain, work, 0.9, "open_access")
    write_sidecar(noted, work, 0.9, "open_access", reference_note="registry gives no publication year")
    assert "reference_check_note" not in json.loads(sidecar_path(plain).read_text(encoding="utf-8"))
    assert json.loads(sidecar_path(noted).read_text(encoding="utf-8"))["reference_check_note"] == (
        "registry gives no publication year")


def test_sidecar_records_source_kind_issuer_when_present_and_omits_them_otherwise(tmp_path):
    from discovery.discover_journal_articles.candidate import Candidate

    optional = ("source", "source_id", "kind", "issuer", "topic_match_score")
    write_sidecar(tmp_path / "plain.pdf", _work(), 0.9, "open_access")
    plain = json.loads((tmp_path / "plain.meta.json").read_text(encoding="utf-8"))
    assert not set(optional) & set(plain)

    report = Candidate(title="R", source="file_import", source_id="row-3", kind="evaluation", issuer="IEG")
    write_sidecar(tmp_path / "report.pdf", report, 0.9, "open_access", topic_match_score=0.0)
    data = json.loads((tmp_path / "report.meta.json").read_text(encoding="utf-8"))
    assert [data[k] for k in optional] == ["file_import", "row-3", "evaluation", "IEG", 0.0]
