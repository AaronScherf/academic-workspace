import argparse
import tempfile
import unittest
from pathlib import Path

from discovery.discover_journal_articles.query import Query


class TestQuery(unittest.TestCase):
    def test_query_from_args_maps_topic_and_faculty(self):
        args = argparse.Namespace(topic=["cash transfers", "schooling"], faculty=["Ana Smith"],
                                  relevance_prompt="effects on enrolment")
        query = Query.from_args(args)
        self.assertEqual(query.topics, ["cash transfers", "schooling"])
        self.assertEqual(query.authors, ["Ana Smith"])
        self.assertEqual(query.relevance_prompt, "effects on enrolment")
        self.assertEqual(query.label, "cash transfers, schooling")
        self.assertEqual(query.seeds, [])

    def test_query_save_load_roundtrip(self):
        query = Query(topics=["caf\u00e9 markets"], authors=["B"], seeds=["10.1/x", "W123"],
                      relevance_prompt="prompt", year_from=2000, year_to=2020, kinds=["report"],
                      project="nexus", label="coffee")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "query.json"
            query.save(path)
            raw = path.read_bytes()
            self.assertNotIn(b"\r", raw)
            self.assertIn("caf\u00e9".encode("utf-8"), raw)
            self.assertEqual(Query.load(path), query)


if __name__ == "__main__":
    unittest.main()
