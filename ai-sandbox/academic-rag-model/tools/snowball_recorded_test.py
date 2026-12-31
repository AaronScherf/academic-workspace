"""
snowball_recorded_test.py
The recorded test of the snowball sampler and its stopping rules (design section 7), on a 3ie evidence gap map
export whose coverage `tools.discovery_coverage` has already measured. The export is only read.

    python -m tools.snowball_recorded_test plan <export.csv> --coverage <state.json> --plan <plan.json>
    python -m tools.snowball_recorded_test record <export.csv> --plan <plan.json> --out <folder> --max-calls <n>
    python -m tools.snowball_recorded_test analyze <export.csv> --coverage <state.json> --plan <plan.json> --out <folder>

`plan` fixes the seed subsets, query and settings before any result exists. `record` is the only step that reaches
OpenAlex: it runs the planned chases through one shared recording, so a question is asked once, and stops at
--max-calls requests or a spent budget; running it again carries on. `analyze` is offline. Seeds are never counted
as found. Seeds are drawn only from studies with a DOI that OpenAlex holds.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from dataclasses import replace
from functools import partial
from pathlib import Path

from discovery.discover_journal_articles import identity
from discovery.discover_journal_articles.candidate import Candidate
from discovery.discover_journal_articles.manifest import fold_title, load_manifest, manifest_path
from discovery.discover_journal_articles.relevance import ScoredCandidate
from discovery.snowball import roundlog
from discovery.snowball.chase import RESUMABLE, ChaseConfig, Chaser, load_state
from discovery.snowball.graph import graphs_for
from discovery.snowball.replay import RecordingGraph, load_answers, replay
from discovery.snowball.stopping import (
    capture_recapture, chao_lower_bound, no_new_in_k_batches, round_yield_below,
)
from tools.discovery_coverage import Study, best_match, load_studies

RANDOM_SEEDS = (20261230, 20261231, 20270101)
SHARES = (0.05, 0.15)
DIRECTIONS = ("both", "backward", "forward")
ACCEPTANCE = ("oracle", "threshold")
RELEVANCE_PROMPT = ("Agriculture-led growth in low- and middle-income countries: evaluations of agricultural "
                    "policies and interventions and their effects on productivity, incomes, poverty, food security, "
                    "nutrition and employment.")
_FOUND = ("doi", "title+author")


def make_plan(studies: list[Study], coverage: dict) -> dict:
    pool = [i for i, s in enumerate(studies) if s.doi and coverage.get(f"openalex:{i}") == "doi"]
    runs = []
    for draw, random_seed in enumerate(RANDOM_SEEDS, 1):
        for share in SHARES:
            rows = sorted(random.Random(random_seed).sample(pool, round(share * len(pool))))
            runs += [{"id": f"s{round(share * 100):02d}-d{draw}-{direction}-{accept}", "share": share, "draw": draw,
                      "random_seed": random_seed, "direction": direction, "accept": accept, "seed_rows": rows}
                     for direction in DIRECTIONS for accept in ACCEPTANCE]
    return {"studies": len(studies), "seed_pool": len(pool), "relevance_prompt": RELEVANCE_PROMPT,
            "threshold": 0.5, "max_rounds": 3, "per_seed_limit": 200, "max_candidates_per_round": 1_000_000,
            "runs": runs}


def _bare_doi(doi: str | None) -> str:
    return (doi or "").lower().removeprefix("https://doi.org/")


class Matcher:
    """The row of the list a candidate is, or None: by DOI, else by title and first author's surname."""

    def __init__(self, studies: list[Study]):
        self.studies = studies
        self.by_doi = {s.doi: i for i, s in enumerate(studies) if s.doi}
        self.by_surname: dict[str, list[int]] = {}
        for i, study in enumerate(studies):
            if fold_title(study.surname):
                self.by_surname.setdefault(fold_title(study.surname), []).append(i)

    def __call__(self, candidate: Candidate) -> int | None:
        row = self.by_doi.get(_bare_doi(candidate.doi))
        if row is not None:
            return row
        names = set()
        for author in candidate.authors:
            words = author.split()
            names.update(fold_title("".join(words[-n:])) for n in (1, 2, 3))
        for i in sorted({i for name in names for i in self.by_surname.get(name, ())}):
            if best_match(self.studies[i], [(candidate.title, candidate.authors)]) == "title+author":
                return i
        return None


def oracle_scores(match: Matcher, candidates) -> list[ScoredCandidate]:
    return [ScoredCandidate(c, 1.0 if match(c) is not None else 0.0, "oracle") for c in candidates]


def _seed(study: Study) -> Candidate:
    return Candidate(title=study.title, doi=study.doi)


def record(plan: dict, studies: list[Study], out: Path, graph, score_fn, max_calls: int) -> bool:
    """Runs, or carries on, every planned chase. True when all are done; False at the cap or a spent budget."""
    recording = RecordingGraph(graph, out / "answers.jsonl")
    oracle = partial(oracle_scores, Matcher(studies))
    start = recording.calls
    for run in plan["runs"]:
        folder = out / "runs" / run["id"]
        try:
            state = load_state(folder, run["id"])
        except FileNotFoundError:
            state = {}
        if state.get("phase") == "done":
            continue
        remaining = max_calls - (recording.calls - start)
        logged = sum(b.calls for b in roundlog.batches_from_records(roundlog.load_records(folder, run["id"])))
        config = ChaseConfig(
            direction=run["direction"], max_rounds=plan["max_rounds"], per_seed_limit=plan["per_seed_limit"],
            max_candidates_per_round=plan["max_candidates_per_round"], threshold=plan["threshold"],
            review_first_round=False, max_calls=logged + max(remaining, 0),
        )
        manifest = load_manifest(manifest_path(folder))
        chaser = Chaser(graphs_for([recording], run["direction"]), oracle if run["accept"] == "oracle" else score_fn,
                        config, folder, manifest, run["id"])
        if state.get("phase") == "ready":
            reason = chaser.continue_run()
        else:
            seeds = [_seed(studies[i]) for i in run["seed_rows"]]
            for seed in seeds:  # so that a seed found again is not counted
                identity.record_relevant(manifest, replace(seed), 1.0, "seed")
            reason = chaser.run(seeds)
        print(f"{run['id']}: {reason}, {recording.calls - start} requests used in this run", flush=True)
        if reason in RESUMABLE:
            return False
    return True


def _rows_for_keys(answers: dict, match: Matcher) -> dict[str, str]:
    rows = {}
    for by_id in answers.values():
        for answer in by_id.values():
            for data in answer:
                candidate = Candidate.from_dict(data)
                row = match(candidate)
                if row is not None:
                    rows[identity.key_for(candidate)] = f"row:{row}"
    return rows


def _in_rows(records: list[dict], rows: dict[str, str]) -> list[dict]:
    """The log with each listed paper named by its row, so two identifiers of one study count once."""
    out = []
    for record_ in records:
        if record_.get("kind") != "batch":
            out.append(record_)
            continue
        found_by: dict[str, list[str]] = {}
        for key, routes in (record_.get("found_by") or {}).items():
            found_by.setdefault(str(rows.get(key, key)), []).extend(routes)
        out.append({**record_, "included_ids": list(dict.fromkeys(rows.get(k, k) for k in record_["included_ids"])),
                    "found_by": found_by})
    return out


def _by_method(log):
    """Capture-recapture compares the two directions, not each seed."""
    collapsed = [replace(b, found_by={k: tuple({r.split(":", 1)[0] for r in v})
                                      for k, v in (b.found_by or {}).items()}) for b in log]
    return capture_recapture(collapsed, "references", "citations")


RULES = {
    **{f"no_new_k{k}": partial(no_new_in_k_batches, k=k) for k in (1, 2, 3, 5)},
    **{f"round_yield_{x}": partial(round_yield_below, x=x) for x in (0.01, 0.05, 0.1, 0.2)},
    "chao": chao_lower_bound,
    "capture_recapture": _by_method,
}


def analyze(plan: dict, studies: list[Study], coverage: dict, out: Path) -> tuple[list[dict], list[dict]]:
    """(one row per finished run and rule, one row per finished run and round for the two estimators)."""
    rows_for = _rows_for_keys(load_answers(out / "answers.jsonl"), Matcher(studies))
    results, estimates = [], []
    for run in plan["runs"]:
        folder = out / "runs" / run["id"]
        try:
            if load_state(folder, run["id"]).get("phase") != "done":
                continue
        except FileNotFoundError:
            continue
        records = _in_rows(roundlog.load_records(folder, run["id"]), rows_for)
        seeds = set(run["seed_rows"])
        known = {f"row:{i}" for i in range(len(studies)) if i not in seeds}
        reachable = {f"row:{i}" for i in range(len(studies))
                     if i not in seeds and coverage.get(f"openalex:{i}") in _FOUND}
        label = {k: run[k] for k in ("share", "draw", "direction", "accept")}
        results += [{"run": run["id"], **label, **row} for row in replay(records, known, reachable, RULES)]
        batches = roundlog.batches_from_records(records)
        for n in sorted({b.round for b in batches if b.round is not None}):
            upto = [b for b in batches if b.round is not None and b.round <= n]
            found = {i for b in upto for i in b.included_ids}
            for name in ("chao", "capture_recapture"):
                result = RULES[name](upto)
                estimates.append({"run": run["id"], **label, "round": n, "estimator": name,
                                  "refused": result.refused, "estimated_total": result.numbers.get("estimated_total"),
                                  "found": len(found & known), "found_off_list": len(found - known),
                                  "reachable": len(reachable), "numbers": json.dumps(dict(result.numbers))})
    return results, estimates


def _write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as handle:
        if rows:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="The recorded snowball test (design section 7).")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "record", "analyze"):
        command = commands.add_parser(name)
        command.add_argument("export", type=Path)
        command.add_argument("--plan", type=Path, required=True)
        if name != "record":
            command.add_argument("--coverage", type=Path, required=True)
        if name != "plan":
            command.add_argument("--out", type=Path, required=True)
        if name == "record":
            command.add_argument("--max-calls", type=int, required=True, help="requests in this run; spends quota")
    args = parser.parse_args(argv)

    studies = load_studies(args.export)
    digest = hashlib.sha256(args.export.read_bytes()).hexdigest()
    coverage = json.loads(args.coverage.read_text(encoding="utf-8")) if args.command != "record" else {}
    if args.command == "plan":
        if args.plan.exists():
            parser.error("the plan exists; it is fixed once written")
        plan = {"export_sha256": digest, **make_plan(studies, coverage)}
        args.plan.write_text(json.dumps(plan, indent=1), encoding="ascii", newline="\n")
        print(f"{len(plan['runs'])} runs, seeds drawn from {plan['seed_pool']} of {plan['studies']} studies")
        return 0

    plan = json.loads(args.plan.read_text(encoding="ascii"))
    if digest != plan["export_sha256"]:
        parser.error("this is not the export the plan was written for")
    if args.command == "record":
        from discovery.discover_journal_articles.relevance import load_relevance_model, score_candidates
        from discovery.snowball.cli import _make_graphs

        score_fn = partial(score_candidates, model=load_relevance_model(), relevance_prompt=plan["relevance_prompt"])
        done = record(plan, studies, args.out, _make_graphs(argparse.Namespace())[0], score_fn, args.max_calls)
        print("all planned runs are done" if done else "stopped early; run the same command again to carry on")
        return 0
    results, estimates = analyze(plan, studies, coverage, args.out)
    _write_csv(args.out / "rules.csv", results)
    _write_csv(args.out / "estimates.csv", estimates)
    print(f"{len({r['run'] for r in results})} finished runs analysed; rules.csv and estimates.csv in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
