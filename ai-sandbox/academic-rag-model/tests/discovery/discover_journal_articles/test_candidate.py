import dataclasses
import unittest

from discovery.discover_journal_articles.candidate import Candidate
from discovery.discover_journal_articles.discovery import Topic, Work


class TestCandidate(unittest.TestCase):
    def test_candidate_roundtrip_keeps_every_field(self):
        candidate = Candidate(
            title="A Report", authors=["Ana Smith"], year=2020, abstract="About things.",
            doi="10.1/x", openalex_id="https://openalex.org/W1", urls=["https://example.org/a.pdf"],
            source="worldbank", source_id="WB-1", issuer="World Bank", issuer_doc_id="ICR-1",
            kind="report", oa_url="https://example.org/oa.pdf", is_oa=True, arxiv_id="2001.00001",
            page_count=12, concepts=["Economics"], topics=[Topic(id="T1", display_name="Trade", score=0.9)],
            query_label="trade", found_at="2026-12-26T10:00:00",
        )
        data = candidate.to_dict()
        self.assertEqual(set(data), {f.name for f in dataclasses.fields(Candidate)})
        self.assertEqual(data["topics"], [{"id": "T1", "display_name": "Trade", "score": 0.9}])
        self.assertEqual(Candidate.from_dict(data), candidate)

    def test_from_work_copies_openalex_fields_and_sets_source(self):
        work = Work(
            openalex_id="https://openalex.org/W2", doi="10.1/y", title="T", authors=["B"], year=2019,
            abstract="Abs", concepts=["Economics"], topics=[Topic(id="T1", display_name="Trade", score=0.5)],
            oa_url="https://example.org/b.pdf", is_oa=True, arxiv_id="1901.00001", page_count=3,
        )
        candidate = Candidate.from_work(work, query_label="trade")
        self.assertEqual(candidate.source, "openalex")
        self.assertEqual(candidate.source_id, work.openalex_id)
        for field in dataclasses.fields(Work):
            self.assertEqual(getattr(candidate, field.name), getattr(work, field.name), field.name)
        self.assertEqual(candidate.query_label, "trade")
        self.assertEqual(candidate.kind, "journal_article")

    def test_candidate_without_doi_or_openalex_id_is_valid(self):
        candidate = Candidate(title="Untracked report", source="web")
        self.assertIsNone(candidate.doi)
        self.assertIsNone(candidate.openalex_id)
        self.assertEqual(Candidate.from_dict(candidate.to_dict()), candidate)


if __name__ == "__main__":
    unittest.main()
