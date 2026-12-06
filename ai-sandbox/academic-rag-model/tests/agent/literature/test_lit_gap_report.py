import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from agent.literature.gap.classify import classify
from agent.literature.gap.coverage import COMPLETENESS, Sidecar, coverage
from agent.literature.gap.match import Constraint
from agent.literature.gap.probe import wilson
from agent.literature.gap.report import SCHEMA_VERSION, build_report, gap_dir, render_markdown, write_report
from agent.literature.gap.subregions import load_subregions
from gap_helpers import VOCABS, fx, make_corpus, write_toy_tables

CONSTRAINTS = [Constraint("intervention", "i.cash", "cash", "exact"), Constraint("countries", "SO", "Somalia", "user")]
PAPERS = {
    "p1": {"title": "Study One", "year": 2018, "facts": [fx("intervention", "i.cash_uncond"), fx("countries", "SO"),
                                                      fx("study_design", "d.panel")], "results": [("Cash raised food use", "positive")]},
    "p2": {"title": "Study Two", "year": 2020, "facts": [fx("intervention", "i.cash"), fx("countries", "KE")],
           "results": [("No change", "null")]},
    "p3": {"title": "Study Three", "year": 2015, "facts": [fx("intervention", "i.cash"), fx("sector", "s.social")]},
}


def side(stale=False):
    return Sidecar(eligible=4, excluded=0, without_record=1, open_tier_c=2, db_stale=stale, db_path="db.sqlite",
                   db_mtime=1.0, db_papers=3, scales={})


class TestReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as tmp:
            cls.toy = load_subregions(*write_toy_tables(tmp))

    def report(self, papers=PAPERS, constraints=CONSTRAINTS, stale=False, **kw):
        corpus = make_corpus(papers)
        result = classify(corpus, constraints, VOCABS, self.toy)
        cov = coverage(corpus, result, constraints, side(stale))
        return build_report("Has cash been tried in Somalia?", constraints, VOCABS, result, cov, corpus, **kw)

    def test_report_json_has_schema_version_and_null_external(self):
        r = self.report()
        self.assertEqual((r["schema_version"], r["external"]), (SCHEMA_VERSION, None))
        self.assertEqual(r["verdict"], "tried_directly")
        self.assertEqual(r["counts"], {"direct": 1, "adjacent": 1, "different_method": 0, "partial": 1})
        first = r["constraints"][0]
        self.assertEqual((first["phrase"], first["label"], first["level"], first["resolved_by"]), ("cash", "Cash transfers", 1, "exact"))
        self.assertEqual([e["file_id"] for e in r["evidence"]], ["p1", "p2"])
        self.assertEqual(r["evidence"][1]["labels"], ["different country (same subregion: Eastern Africa)"])
        json.dumps(r)

    def test_markdown_contains_verdict_rule_caveat_and_completeness_line(self):
        md = render_markdown(self.report())
        for needle in ("tried_directly", "Facets are per paper", COMPLETENESS, "Has cash been tried in Somalia?", "Study One"):
            self.assertIn(needle, md)

    def test_quotes_absent_by_default_and_present_with_flag(self):
        self.assertNotIn("quote p1-1", json.dumps(self.report()))
        self.assertNotIn("quote p1-1", render_markdown(self.report()))
        flagged = self.report(include_quotes=True)
        self.assertIn("quote p1-1", json.dumps(flagged))
        self.assertIn("quote p1-1", render_markdown(flagged))

    def test_stale_db_warning_leads_the_markdown(self):
        md = render_markdown(self.report(stale=True))
        self.assertTrue(md.lstrip().lower().startswith("> **warning"))
        self.assertNotIn("warning", render_markdown(self.report()).lower().split("# gap analysis")[0])

    def test_unmapped_phrases_are_printed_first(self):
        md = render_markdown(self.report(unmapped=["conflict settings"]))
        self.assertLess(md.index("conflict settings"), md.index("# Gap analysis"))

    def test_rendering_is_deterministic(self):
        self.assertEqual(render_markdown(self.report()), render_markdown(self.report()))

    def test_empty_corpus_report_still_renders(self):
        md = render_markdown(self.report(papers={}))
        self.assertIn("no_evidence_in_corpus", md)
        self.assertIn(COMPLETENESS, md)

    def test_write_report_creates_both_files_and_gap_dir_rejects_bad_run_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = gap_dir(tmp, "g1")
            js, md = write_report(self.report(), run_dir)
            self.assertEqual((js.name, md.name), ("report.json", "report.md"))
            self.assertEqual(json.loads(js.read_text(encoding="utf-8"))["verdict"], "tried_directly")
            self.assertTrue(md.read_text(encoding="utf-8").startswith("#") or "Gap analysis" in md.read_text(encoding="utf-8"))
        for bad in ("../x", "G1", "", "a b"):
            with self.assertRaises(ValueError):
                gap_dir("root", bad)

    def test_gap_dir_rejects_windows_reserved_names(self):
        for name in ("con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)),
                     *(f"lpt{i}" for i in range(1, 10))):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, f"{name}.*reserved name"):
                gap_dir("root", name)
        for name in ("console", "com10", "nul2", "g1"):
            with self.subTest(name=name):
                self.assertEqual(gap_dir("root", name), Path("root") / name)

    def test_write_report_keeps_old_pair_if_second_temp_write_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            js, md = run_dir / "report.json", run_dir / "report.md"
            old_json, old_md = b"old json\n", b"old markdown\n"
            js.write_bytes(old_json)
            md.write_bytes(old_md)
            original_write_text = Path.write_text

            def fail_second_temp(path, text, **kwargs):
                if path.name == "report.md.tmp":
                    raise OSError("second temp write failed")
                return original_write_text(path, text, **kwargs)

            with mock.patch.object(Path, "write_text", new=fail_second_temp):
                with self.assertRaisesRegex(OSError, "second temp write failed"):
                    write_report(self.report(), run_dir)
            self.assertEqual(js.read_bytes(), old_json)
            self.assertEqual(md.read_bytes(), old_md)
            self.assertEqual(list(run_dir.glob("*.tmp")), [])

    def test_gitignore_keeps_literature_gap_runs_out_of_git(self):
        template = Path(__file__).resolve().parents[3] / "tools/public_repo/gitignore"
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["git", "init", "--quiet"], cwd=tmp, check=True)
            (Path(tmp) / ".gitignore").write_bytes(template.read_bytes())
            done = subprocess.run(
                ["git", "check-ignore", "-q", "ai-sandbox/research/literature_gap/run/report.json"],
                cwd=tmp,
            )
        self.assertEqual(done.returncode, 0)


class TestProbeSection(TestReport):
    OK = {"query": "Cash transfers Somalia", "requested": 25, "retrieved": 25, "in_corpus": 2, "interval": list(wilson(2, 25)),
          "matched": [], "not_in_corpus": 23, "fetched": "2026-10-31"}

    def test_probe_fills_external_without_changing_the_verdict(self):
        plain, probed = self.report(), self.report(probe=self.OK)
        self.assertIsNone(plain["external"])
        self.assertEqual(probed["external"], {"probe": self.OK})
        self.assertEqual((probed["verdict"], probed["counts"]), (plain["verdict"], plain["counts"]))
        json.dumps(probed)

    def test_markdown_states_k_of_n_and_the_interval(self):
        lo, hi = wilson(2, 25)
        md = render_markdown(self.report(probe=self.OK))
        self.assertIn(f'Top 25 OpenAlex results by relevance for "Cash transfers Somalia"; 2 are in the corpus '
                      f"({lo:.0%} to {hi:.0%} interval).", md)
        self.assertIn("not against all the literature", md)

    def test_markdown_for_no_results_and_for_an_error(self):
        none = {**self.OK, "retrieved": 0, "in_corpus": 0, "interval": None}
        self.assertIn('OpenAlex returned no results for "Cash transfers Somalia".', render_markdown(self.report(probe=none)))
        err = {"query": "q", "requested": 25, "error": "RuntimeError: boom"}
        self.assertIn("Probe not run: RuntimeError: boom", render_markdown(self.report(probe=err)))


if __name__ == "__main__":
    unittest.main()
