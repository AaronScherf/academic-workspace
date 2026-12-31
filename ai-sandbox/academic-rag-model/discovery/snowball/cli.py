"""
cli.py
python -m discovery.snowball run | resume | report

`run` chases citations in rounds from fetched papers (or --seed-doi); round 1 stops for a hand review. `resume`
applies the review decisions and carries on. `report` prints what a run did. Stopping rules are advisory unless
--halt-on-stop. Every default number is an untested draft.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

from discovery.discover_journal_articles.candidate import Candidate
from discovery.discover_journal_articles.manifest import load_manifest, manifest_path
from discovery.snowball import review, roundlog
from discovery.snowball.chase import Chaser, ChaseConfig, load_state, save_state
from discovery.snowball.graph import graphs_for
from discovery.snowball.stopping import chao_lower_bound, no_new_in_k_batches, round_yield_below

# The knee rule is left out: it needs a log examined in score order, and a citation chase is not.
RULES = {"no_new": no_new_in_k_batches, "round_yield": round_yield_below, "chao": chao_lower_bound}
_OPENALEX_ID_RE = re.compile(r"^(?:https?://openalex\.org/)?W\d+$", re.IGNORECASE)


def _default_articles_dir() -> Path:
    return Path(__file__).resolve().parent.parent.parent.parent / "research" / "journal-articles"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m discovery.snowball", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Chase citations in rounds; round 1 waits for a hand review.")
    run.add_argument("--relevance-prompt", required=True)
    run.add_argument("--direction", choices=["backward", "forward", "both"], default="both")
    run.add_argument("--rounds", type=int, default=3, help="Maximum rounds (untested draft).")
    run.add_argument("--seed-doi", action="append", default=[], help="Seed papers instead of every fetched one.")
    run.add_argument("--seed-sample", type=int, help="Use a random sample of this many seeds.")
    run.add_argument("--random-seed", type=int, help="Makes --seed-sample repeatable; recorded in the state file.")
    run.add_argument("--threshold", type=float, default=0.5)
    run.add_argument("--batch-size", type=int, default=50)
    run.add_argument("--per-seed-limit", type=int, default=200)
    run.add_argument("--max-candidates", type=int, default=500, help="Candidates scored per round.")
    run.add_argument("--stop-rule", action="append", default=[], choices=sorted(RULES))
    run.add_argument("--halt-on-stop", action="store_true", help="End the chase when a rule says stop.")
    run.add_argument("--max-calls", type=int)
    run.add_argument("--max-seconds", type=float)
    run.add_argument("--mailto")
    run.add_argument("--run-id")

    resume = sub.add_parser("resume", help="Apply round-1 decisions and continue.")
    resume.add_argument("--run-id", required=True)
    resume.add_argument("--decisions-file", required=True, help='JSON object: {"<key>": "accept"|"reject"|"offtopic"}.')

    cont = sub.add_parser("continue", help="Carry on a chase that stopped on its quota or call cap.")
    cont.add_argument("--run-id", required=True)

    report = sub.add_parser("report", help="Print what a run did.")
    report.add_argument("--run-id", required=True)

    for p in (run, resume, cont, report):
        p.add_argument("--articles-dir", default=str(_default_articles_dir()))
    return parser


def config_from_args(args: argparse.Namespace) -> ChaseConfig:
    return ChaseConfig(
        direction=args.direction, max_rounds=args.rounds, max_candidates_per_round=args.max_candidates,
        per_seed_limit=args.per_seed_limit, batch_size=args.batch_size, threshold=args.threshold,
        rules=[RULES[name] for name in args.stop_rule], halt_on_stop=args.halt_on_stop,
        max_calls=args.max_calls, max_seconds=args.max_seconds,
    )


def select_seeds(manifest: dict, seed_dois: list[str], sample: int | None, random_seed: int | None) -> list[Candidate]:
    """The seed papers: --seed-doi if given, else every fetched or downloaded entry; optionally a random sample, which
    is the same for the same random seed."""
    if seed_dois:
        return [Candidate(title=doi, doi=doi) for doi in seed_dois]
    seeds = []
    for key in sorted(manifest):
        entry = manifest[key]
        if entry.get("status") not in ("fetched", "downloaded"):
            continue
        seeds.append(Candidate(
            title=entry.get("title") or key,
            doi=key if key.startswith("10.") else None,
            openalex_id=key if _OPENALEX_ID_RE.match(key) else None,
        ))
    if sample is not None and sample < len(seeds):
        seeds = random.Random(random_seed).sample(seeds, sample)
    return seeds


def _make_graphs(args: argparse.Namespace) -> list:
    from core.env.gemini_utils import load_dotenv_override
    from discovery.discover_journal_articles.sources.openalex import OpenAlexAdapter

    load_dotenv_override()
    mailto = getattr(args, "mailto", None) or os.environ.get("OPENALEX_CONTACT_EMAIL") or ""
    return [OpenAlexAdapter(mailto)]


def _make_score_fn(args: argparse.Namespace):
    from discovery.discover_journal_articles.relevance import load_relevance_model, score_candidates

    return partial(score_candidates, model=load_relevance_model(), relevance_prompt=args.relevance_prompt)


def _chaser(args: argparse.Namespace, manifest: dict, run_id: str) -> Chaser:
    graphs = graphs_for(_make_graphs(args), args.direction)
    return Chaser(graphs, _make_score_fn(args), config_from_args(args), args.articles_dir, manifest, run_id)


def format_report(articles_dir, run_id: str) -> str:
    records = roundlog.load_records(articles_dir, run_id)
    rounds = [r for r in records if r.get("kind") == "round"]
    lines = [f"Snowball run {run_id}", "",
             "round | seeds | examined | already known | accepted (by) | scored from title | ended"]
    per_seed: dict[str, int] = {}
    for r in rounds:
        lines.append(f"{r['round']} | {len(r.get('seeds') or [])} | {r['examined']} | {r.get('already_seen', 0)} | "
                     f"{r['accepted']} ({r.get('accepted_by')}) | {r.get('titles_only', 0)} | {r.get('stop_reason') or '-'}")
        for seed, n in (r.get("per_seed_accepted") or {}).items():
            per_seed[seed] = per_seed.get(seed, 0) + n
    if rounds:
        lines += ["", "Flow: " + " -> ".join([
            f"{len(rounds[0].get('seeds') or [])} seeds",
            f"{sum(r['examined'] for r in rounds)} candidates screened "
            f"(already known: {sum(r.get('already_seen', 0) for r in rounds)}, not screened again)",
            f"{sum(r['accepted'] for r in rounds)} accepted"])]
    if per_seed:
        lines += ["", "Accepted per seed (all rounds):"] + [f"  {s}: {n}" for s, n in sorted(per_seed.items(), key=lambda kv: -kv[1])]
    decisions = [r for r in records if r.get("kind") == "decision"]
    if decisions:
        lines += ["", "Stopping decisions (advisory unless halted; defaults are untested drafts):"]
        for d in decisions:
            lines.append(f"  round {d['round']}: stop={d['stop']} halted={d['halted']}")
            lines += [f"    - {x['rule']}: {x['reason']} {json.dumps(x['numbers'])}" + (" (refused)" if x["refused"] else "")
                      for x in d["results"]]
    run_dir = Path(articles_dir) / ".discovery" / "snowball" / run_id
    for name, what in (("labels.jsonl", "Round-1 labels"), ("review.json", "Review ledger")):
        if (run_dir / name).exists():
            lines.append(f"{what}: {run_dir / name}")
    lines += [f"Sample for round {p.name.split('-')[1]}: {p}" for p in sorted(run_dir.glob("round-*-sample.json"))] if run_dir.exists() else []
    return "\n".join(lines)


def _after(args, reason: str, run_id: str) -> None:
    print(f"Run {run_id}: {reason}")
    if reason == "awaiting_review":
        items = review.items_from_state(args.articles_dir, run_id)
        path = review.write_review(args.articles_dir, run_id, items)
        print(f"{len(items)} candidates in round 1 need your decision (ledger: {path}).")
        print("Publish them on a review page, collect accept/reject/offtopic per key, save the answers as JSON, then:")
        print(f"  python -m discovery.snowball resume --run-id {run_id} --decisions-file <answers.json>")
    else:
        if reason in ("quota", "max_calls"):
            print(f"Stopped early; carry on later with: python -m discovery.snowball continue --run-id {run_id}")
        print(format_report(args.articles_dir, run_id))


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "report":
        print(format_report(args.articles_dir, args.run_id))
        return 0
    manifest = load_manifest(manifest_path(args.articles_dir))
    if args.command == "run":
        run_id = args.run_id or datetime.now(timezone.utc).strftime("snowball-%Y%m%d-%H%M%S")
        seeds = select_seeds(manifest, args.seed_doi, args.seed_sample, args.random_seed)
        if not seeds:
            print("No seed papers: nothing is fetched or downloaded yet, and no --seed-doi was given.")
            return 1
        # What a later `resume` or `continue` needs, saved before any request. The contact address is left out: it is
        # read from OPENALEX_CONTACT_EMAIL again, so it never sits in a state file.
        stored_args = {k: v for k, v in vars(args).items() if k not in ("command", "mailto")}
        save_state(args.articles_dir, run_id, {"phase": "starting", "args": stored_args, "batch_index": 0,
                                               "seed_keys": [c.doi or c.openalex_id for c in seeds]})
        _after(args, _chaser(args, manifest, run_id).run(seeds), run_id)
        return 0
    state = load_state(args.articles_dir, args.run_id)
    stored = argparse.Namespace(**{**state["args"], "articles_dir": args.articles_dir})
    if args.command == "continue":
        _after(args, _chaser(stored, manifest, args.run_id).continue_run(), args.run_id)
        return 0
    answers = json.loads(Path(args.decisions_file).read_text(encoding="utf-8-sig"))
    accepted = review.apply_decisions(args.articles_dir, args.run_id, answers)
    review.export_labels(args.articles_dir, args.run_id)
    _after(args, _chaser(stored, manifest, args.run_id).resume(accepted), args.run_id)
    return 0


if __name__ == "__main__":
    sys.exit(main())
