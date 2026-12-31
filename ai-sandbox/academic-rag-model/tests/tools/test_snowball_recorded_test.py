"""The recorded snowball test's driver, run against a fake citation graph: no network and no model."""
from discovery.discover_journal_articles.candidate import Candidate
from discovery.discover_journal_articles.http_utils import FetchError
from tools import snowball_recorded_test as srt
from tools.discovery_coverage import Study


def _studies():
    return [Study(f"Fertiliser study number {i}", f"10.1/{i}", "Banda", "Journal Article") for i in range(40)] + [
        Study("A report on irrigation in the highlands", None, "Okello", "Report")]


def _coverage():
    state = {f"openalex:{i}": "doi" for i in range(40)}
    state["openalex:40"] = "title+author"
    return state


class _Graph:
    """Study i cites study i+1; every study is also cited by one paper off the list."""
    name = "fake"
    has_citation_graph = True

    def __init__(self, fail_after=None):
        self.calls, self.fail_after = 0, fail_after

    def _ask(self):
        if self.fail_after is not None and self.calls >= self.fail_after:
            raise FetchError("budget spent", status_code=429)
        self.calls += 1

    def references(self, paper_id, limit):
        self._ask()
        i = (int(paper_id.rsplit("/", 1)[1].lstrip("W")) + 1) % 40
        return iter([Candidate(title=f"Fertiliser study number {i}", authors=["Ann Banda"], doi=f"10.1/{i}")])

    def citations(self, paper_id, limit):
        self._ask()
        return iter([Candidate(title=f"Unlisted paper about {paper_id}", doi=f"10.9/{paper_id.rsplit('/', 1)[1]}")])


def _plan():
    return srt.make_plan(_studies(), _coverage())


def test_the_plan_draws_seeds_only_from_studies_with_a_doi_that_openalex_holds():
    plan = _plan()
    assert plan == _plan()  # the recorded random seeds fix the draw
    assert all(0 <= row < 40 for run in plan["runs"] for row in run["seed_rows"])
    assert {len(run["seed_rows"]) for run in plan["runs"]} == {2, 6}  # 5 and 15 percent of 40
    assert len(plan["runs"]) == 36 and len({run["id"] for run in plan["runs"]}) == 36
    assert [run["share"] for run in plan["runs"][:6]] == [0.05] * 6  # smallest and first draw first


def test_a_candidate_is_matched_by_doi_or_by_title_and_surname():
    match = srt.Matcher(_studies())
    assert match(Candidate(title="x", doi="https://doi.org/10.1/7")) == 7
    assert match(Candidate(title="A report on irrigation in the highlands", authors=["Grace Okello"])) == 40
    assert match(Candidate(title="A report on irrigation in the highlands", authors=["Grace Mutua"])) is None


def _score(candidates):
    return [srt.ScoredCandidate(c, 0.9, "title") for c in candidates]


def test_recording_then_analysis_reports_recall_against_the_list(tmp_path):
    plan, graph = _plan(), _Graph()
    plan["runs"] = [r for r in plan["runs"] if r["share"] == 0.05 and r["draw"] == 1 and r["direction"] == "backward"]
    assert srt.record(plan, _studies(), tmp_path, graph, _score, max_calls=1000) is True
    asked = graph.calls
    assert srt.record(plan, _studies(), tmp_path, graph, _score, max_calls=1000) is True
    assert graph.calls == asked  # finished runs are not run again

    rows, estimates = srt.analyze(plan, _studies(), _coverage(), tmp_path)

    oracle = [r for r in rows if r["accept"] == "oracle"]
    assert oracle and all(0 < r["recall_full_depth_vs_known"] <= 1 for r in oracle)
    seeds = len(plan["runs"][0]["seed_rows"])
    # three rounds find at most three new studies per seed; seeds are not counted as found
    assert max(r["recall_full_depth_vs_known"] for r in oracle) <= 3 * seeds / (41 - seeds)
    assert {r["rule"] for r in rows} >= {"no_new_k2", "round_yield_0.05", "capture_recapture"}
    assert estimates and {"run", "round", "estimated_total", "found", "reachable"} <= set(estimates[0])


def test_recording_stops_at_the_call_cap_and_carries_on_without_repeating(tmp_path):
    plan, graph = _plan(), _Graph()
    plan["runs"] = plan["runs"][:4]
    assert srt.record(plan, _studies(), tmp_path, graph, _score, max_calls=3) is False
    assert graph.calls == 3
    assert srt.record(plan, _studies(), tmp_path, graph, _score, max_calls=1000) is True
    saved = (tmp_path / "answers.jsonl").read_text(encoding="ascii").splitlines()
    assert graph.calls == len(saved) == len(set(saved))


def test_a_spent_budget_stops_every_run(tmp_path):
    plan, graph = _plan(), _Graph(fail_after=2)
    assert srt.record(plan, _studies(), tmp_path, graph, _score, max_calls=1000) is False
    assert graph.calls == 2
    assert len(list((tmp_path / "runs").iterdir())) == 1
