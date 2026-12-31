"""
chase.py
Round-based citation chasing. A round asks every citation graph for the references and/or citers of the previous
round's accepted papers, drops what is already known, scores the rest, and accepts. Round 1 is accepted by hand
(`run` stops at "awaiting_review"; `resume` continues with the accepted keys); later rounds accept on score. Every
batch, round and stopping decision is appended to rounds.jsonl. Rules are advisory unless `halt_on_stop` is set.
"""
from __future__ import annotations

import json
import random
import time
from collections import Counter
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from typing import Literal

from discovery.discover_journal_articles import identity
from discovery.discover_journal_articles.candidate import Candidate
from discovery.discover_journal_articles.funnel import Funnel, scrub
from discovery.discover_journal_articles.http_utils import QUOTA_STATUSES, FetchError
from discovery.discover_journal_articles.manifest import manifest_path, save_manifest
from discovery.discover_journal_articles.relevance import ScoredCandidate
from discovery.snowball import roundlog
from discovery.snowball.graph import paper_id_of
from discovery.snowball.stopping import Batch, Rule, caps, decide

RESUMABLE = frozenset({"quota", "max_calls"})  # stops that leave seeds unasked, so `continue_run` can carry on
_DIRECTION_OF = {"references": "backward", "citations": "forward"}


@dataclass
class ChaseConfig:
    # Every number below is an untested draft (UNTESTED_DRAFT), not a validated setting.
    direction: Literal["backward", "forward", "both"] = "both"
    max_rounds: int = 3
    max_candidates_per_round: int = 500
    per_seed_limit: int = 200
    batch_size: int = 50
    threshold: float = 0.5
    sample_size: int = 20
    rules: Sequence[Rule] = ()
    halt_on_stop: bool = False
    review_first_round: bool = True
    max_calls: int | None = None
    max_cost: float | None = None
    max_seconds: float | None = None


@dataclass
class RoundResult:
    round: int
    seeds: list[str]
    scored: list[ScoredCandidate]
    accepted: list[ScoredCandidate] = field(default_factory=list)
    found_by: dict[str, list[str]] = field(default_factory=dict)  # candidate key -> "method:seed id" labels
    stop_reason: str | None = None
    already_seen: int = 0
    pending_seeds: list[Candidate] = field(default_factory=list)  # seeds not (fully) asked when the round stopped
    unasked: list[str] = field(default_factory=list)  # seeds left out when max_candidates cut the round short
    calls: int = 0
    cost: float = 0.0
    seconds: float = 0.0


def accept_above(threshold: float) -> Callable[[list[ScoredCandidate]], list[ScoredCandidate]]:
    return lambda scored: [s for s in scored if s.score is not None and s.score >= threshold]


def _state_path(articles_dir, run_id: str) -> Path:
    return Path(articles_dir) / ".discovery" / "snowball" / f"{run_id}.json"


def save_state(articles_dir, run_id: str, state: dict) -> Path:
    path = _state_path(articles_dir, run_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=1), encoding="ascii", newline="\n")
    return path


def load_state(articles_dir, run_id: str) -> dict:
    return json.loads(_state_path(articles_dir, run_id).read_text(encoding="ascii"))


class Chaser:
    def __init__(self, graphs: Sequence[tuple], score_fn: Callable, config: ChaseConfig, articles_dir,
                 manifest: dict, run_id: str, funnel: Funnel | None = None, clock: Callable[[], float] = time.monotonic):
        self.graphs, self.score_fn, self.config = list(graphs), score_fn, config
        self.articles_dir, self.manifest, self.run_id, self.funnel = articles_dir, manifest, run_id, funnel
        self._clock = clock
        self._batch_index = 0

    # -- public ---------------------------------------------------------------------------------------------------

    def run(self, seeds: Sequence[Candidate]) -> str:
        """Chases from `seeds`. Returns "awaiting_review" after round 1 when it is to be reviewed by hand, else the
        reason the chase ended. "quota" and "max_calls" can be carried on with `continue_run`."""
        return self._loop(list(seeds), 1, [])

    def resume(self, accepted_keys: Collection[str]) -> str:
        """Continues after round 1: `accepted_keys` are the candidates the owner accepted. Allowed once per review."""
        state = load_state(self.articles_dir, self.run_id)
        if state.get("phase") != "awaiting_review":
            raise ValueError(f"run {self.run_id!r} is not awaiting review (phase {state.get('phase')!r}); "
                             "use continue_run to pick up a stopped chase")
        self._batch_index = state.get("batch_index", 0)
        scored = [ScoredCandidate(Candidate.from_dict(i["candidate"]), i["score"], i["scored_from"])
                  for i in state["pending"]]
        chosen = set(accepted_keys)
        accepted = [s for s, i in zip(scored, state["pending"]) if i["key"] in chosen]
        meta = state["round"]
        result = RoundResult(1, meta["seeds"], scored, found_by=state["found_by"], stop_reason=meta["stop_reason"],
                             already_seen=meta["already_seen"], calls=meta["calls"], cost=meta["cost"],
                             seconds=meta["seconds"],
                             pending_seeds=[Candidate.from_dict(d) for d in state.get("pending_seeds", [])])
        carry = [Candidate.from_dict(d) for d in state.get("carry", [])]
        reason = self._advance(result, accepted, carry, self._finish_round(result, accepted, "hand"))
        if reason:
            return reason
        return self._loop(carry + [s.candidate for s in accepted], 2, [])

    def continue_run(self) -> str:
        """Picks up a chase that stopped on its quota or call cap (or was left ready): asks the seeds not yet asked,
        carries the papers already accepted into the next round, and goes on."""
        state = load_state(self.articles_dir, self.run_id)
        if state.get("phase") != "ready":
            raise ValueError(f"run {self.run_id!r} cannot be continued (phase {state.get('phase')!r})")
        self._batch_index = state.get("batch_index", 0)
        seeds = [Candidate.from_dict(d) for d in state["next_seeds"]]
        carry = [Candidate.from_dict(d) for d in state.get("carry", [])]
        n = state["next_round"]
        if not seeds:
            seeds, carry, n = carry, [], n + 1
        return self._loop(seeds, n, carry)

    def run_round(self, seeds: Sequence[Candidate], n: int,
                  accept: Callable[[list[ScoredCandidate]], list[ScoredCandidate]]) -> RoundResult:
        """One round: gather, score, accept, record. Returns the result; its `stop_reason` is why the round or the
        chase ended, if it did. A low-level step: it does not stop for the round-1 review, so a reviewed chase uses
        `run` and `resume` instead."""
        result = self._score_round(seeds, n)
        accepted = accept(result.scored) if result.scored else []
        reason = self._finish_round(result, accepted, "auto")
        result.stop_reason = reason or result.stop_reason
        return result

    # -- the loop -------------------------------------------------------------------------------------------------

    def _loop(self, seeds: list[Candidate], n: int, carry: list[Candidate]) -> str:
        while True:
            if not seeds:
                self._save_state(phase="done", last_reason="no_seeds")
                return "no_seeds"
            result = self._score_round(seeds, n)
            if n == 1 and self.config.review_first_round and result.scored:
                self._save_pending(result, carry)
                return "awaiting_review"
            accepted = accept_above(self.config.threshold)(result.scored)
            reason = self._advance(result, accepted, carry, self._finish_round(result, accepted, "auto"))
            if reason:
                return reason
            seeds = carry + [s.candidate for s in accepted]
            carry = []
            n += 1

    def _save_state(self, **fields) -> Path:
        try:
            state = load_state(self.articles_dir, self.run_id)
        except FileNotFoundError:
            state = {}
        state.update(fields)
        state["batch_index"] = self._batch_index
        return save_state(self.articles_dir, self.run_id, state)

    def _advance(self, result: RoundResult, accepted: list[ScoredCandidate], carry: list[Candidate],
                 reason: str | None) -> str | None:
        """Writes what a restart needs and passes the stop reason on."""
        carried = [c.to_dict() for c in carry + [s.candidate for s in accepted]]
        if reason in RESUMABLE:
            self._save_state(phase="ready", next_round=result.round,
                             next_seeds=[c.to_dict() for c in result.pending_seeds], carry=carried, last_reason=reason)
        elif reason:
            self._save_state(phase="done", last_reason=reason)
        else:
            self._save_state(phase="ready", next_round=result.round + 1, next_seeds=carried, carry=[],
                             last_reason=None)
        return reason

    # -- one round ------------------------------------------------------------------------------------------------

    def _usage(self) -> tuple[int, float]:
        graphs = {id(g): g for g, _ in self.graphs}.values()
        return sum(getattr(g, "calls", 0) for g in graphs), sum(getattr(g, "cost", 0.0) for g in graphs)

    def _logged_calls(self) -> int:
        return sum(b.calls for b in roundlog.batches_from_records(roundlog.load_records(self.articles_dir, self.run_id)))

    def _failure(self, source: str, reason: str) -> None:
        if self.funnel is not None:
            self.funnel.failure(source, reason)
        else:
            text = f"WARNING: {source}: {scrub(reason)}"
            print(text.encode("ascii", "backslashreplace").decode("ascii"))

    def _score_round(self, seeds: Sequence[Candidate], n: int) -> RoundResult:
        started, (calls0, cost0) = self._clock(), self._usage()
        logged_calls = self._logged_calls() if self.config.max_calls is not None else 0
        pending: list[Candidate] = []
        unasked: list[str] = []
        cands: dict[str, Candidate] = {}
        found_by: dict[str, list[str]] = {}
        seen: set[str] = set()
        stop: str | None = None
        seed_ids: list[str] = []
        for index, seed in enumerate(seeds):
            pid = paper_id_of(seed)
            if pid is None:
                self._failure("snowball", f"seed {seed.title!r} has no identifier and was skipped")
                continue
            seed_ids.append(pid)
            for graph, method in self.graphs:
                label = f"{method}:{pid}"
                cap = self.config.max_calls
                if cap is not None and logged_calls + self._usage()[0] - calls0 >= cap:
                    stop = "max_calls"
                    break
                try:
                    limit = self.config.per_seed_limit
                    for cand in islice(getattr(graph, method)(pid, limit), limit):
                        try:
                            key = identity.key_for(cand)
                        except ValueError:
                            continue
                        if key not in cands and identity.find_by_identifiers(self.manifest, cand) is not None:
                            seen.add(key)
                            continue
                        routes = found_by.setdefault(key, [])
                        if label not in routes:
                            routes.append(label)
                        cands.setdefault(key, cand)
                        if len(cands) >= self.config.max_candidates_per_round:
                            stop = "max_candidates"
                            break
                except FetchError as err:
                    if err.status_code in QUOTA_STATUSES:
                        stop = "quota"
                    else:
                        self._failure(graph.name, f"{method} {pid}: {err}")
                except Exception as err:  # one broken seed must not end the round
                    self._failure(graph.name, f"{method} {pid}: {type(err).__name__}: {err}")
                if stop:
                    break
            if stop:
                if stop in RESUMABLE:
                    pending = list(seeds[index:])
                else:
                    unasked = [paper_id_of(s) or s.title for s in seeds[index + 1:]]
                break
        scored = list(self.score_fn(cands.values())) if cands else []
        calls1, cost1 = self._usage()
        return RoundResult(n, seed_ids, scored, found_by=found_by, stop_reason=stop, already_seen=len(seen),
                           pending_seeds=pending, unasked=unasked,
                           calls=calls1 - calls0, cost=cost1 - cost0, seconds=self._clock() - started)

    def _save_pending(self, result: RoundResult, carry: list[Candidate]) -> None:
        pending = [{"key": identity.key_for(s.candidate), "candidate": s.candidate.to_dict(), "score": s.score,
                    "scored_from": s.scored_from, "found_by": result.found_by.get(identity.key_for(s.candidate), [])}
                   for s in result.scored]
        self._save_state(
            phase="awaiting_review", pending=pending, found_by=result.found_by,
            pending_seeds=[c.to_dict() for c in result.pending_seeds], carry=[c.to_dict() for c in carry],
            round={"seeds": result.seeds, "stop_reason": result.stop_reason, "already_seen": result.already_seen,
                   "calls": result.calls, "cost": result.cost, "seconds": result.seconds},
        )

    def _finish_round(self, result: RoundResult, accepted: list[ScoredCandidate], by: str) -> str | None:
        """Records the accepted candidates, writes the batch, round and decision records, and returns the reason the
        chase should end after this round, or None."""
        cfg, n = self.config, result.round
        accepted_keys = {identity.key_for(s.candidate) for s in accepted}
        per_seed: Counter = Counter()
        for s in accepted:
            key = identity.key_for(s.candidate)
            routes = result.found_by.get(key, [])
            seeds = [r.split(":", 1)[1] for r in routes]
            directions = {_DIRECTION_OF[r.split(":", 1)[0]] for r in routes}
            recorded = identity.record_relevant(self.manifest, s.candidate, s.score, s.scored_from)
            entry = self.manifest[recorded]
            earlier = entry.get("cites_seed") or []
            earlier = [earlier] if isinstance(earlier, str) else list(earlier)  # older entries hold one string
            entry["cites_seed"] = sorted(set(earlier) | set(seeds))
            entry["chase_direction"] = next(iter(directions)) if len(directions) == 1 else "both"
            per_seed.update(seeds)
        result.accepted = accepted
        save_manifest(manifest_path(self.articles_dir), self.manifest)

        round_batches: list[Batch] = []
        for start in range(0, len(result.scored), cfg.batch_size):
            chunk = result.scored[start:start + cfg.batch_size]
            keys = [identity.key_for(s.candidate) for s in chunk]
            included = [k for k in keys if k in accepted_keys]
            first = start == 0
            batch = Batch(
                index=self._batch_index, examined=len(chunk), new_included=len(included),
                included_ids=tuple(included), found_by={k: tuple(result.found_by.get(k, [])) for k in included},
                round=n, calls=result.calls if first else 0, cost=result.cost if first else 0.0,
                seconds=result.seconds if first else 0.0,
            )
            self._batch_index += 1
            round_batches.append(batch)
            roundlog.append_record(self.articles_dir, {
                "kind": "batch", "run_id": self.run_id, "round": n, "index": batch.index, "examined": batch.examined,
                "new_included": batch.new_included, "included_ids": list(batch.included_ids),
                "found_by": {k: list(v) for k, v in (batch.found_by or {}).items()},
                "scored": [{"key": k, "score": sc.score, "scored_from": sc.scored_from,
                            "found_by": result.found_by.get(k, [])} for k, sc in zip(keys, chunk)],
                "calls": batch.calls, "cost": batch.cost, "seconds": batch.seconds,
            })

        self._write_sample(result, accepted)
        reason = self._stop_reason(result, accepted, round_batches)
        roundlog.append_record(self.articles_dir, {
            "kind": "round", "run_id": self.run_id, "round": n, "direction": cfg.direction,
            "graphs": sorted({g.name for g, _ in self.graphs}), "seeds": result.seeds,
            "examined": len(result.scored), "new": len(result.scored), "already_seen": result.already_seen,
            "accepted": len(accepted), "accepted_by": by,
            "titles_only": sum(1 for s in result.scored if s.scored_from == "title"),
            "per_seed_accepted": dict(per_seed), "truncated": result.stop_reason if result.stop_reason ==
            "max_candidates" else None, "unasked_seeds": result.unasked, "stop_reason": reason, "calls": result.calls, "cost": result.cost,
            "seconds": result.seconds,
        })
        if reason:
            result.stop_reason = reason
        if self.funnel is not None:
            for s in result.scored:
                source = getattr(s.candidate, "source", "") or "unknown"
                self.funnel.count(source, "found")
                self.funnel.count(source, "new")
                self.funnel.count(source, "scored")
            for s in accepted:
                self.funnel.count(getattr(s.candidate, "source", "") or "unknown", "relevant")
        return reason

    def _write_sample(self, result: RoundResult, accepted: list[ScoredCandidate]) -> Path:
        """A sample of what was accepted and of what just missed, for a person to check the threshold against."""
        k = self.config.sample_size

        def row(s: ScoredCandidate) -> dict:
            return {"key": identity.key_for(s.candidate), "title": s.candidate.title, "score": s.score,
                    "scored_from": s.scored_from}

        chosen = {identity.key_for(s.candidate) for s in accepted}
        below = sorted((s for s in result.scored if identity.key_for(s.candidate) not in chosen and s.score is not None),
                       key=lambda s: -s.score)[:k]
        picked = random.Random(result.round).sample(accepted, min(k, len(accepted)))
        path = Path(self.articles_dir) / ".discovery" / "snowball" / self.run_id / f"round-{result.round}-sample.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"round": result.round, "accepted": [row(s) for s in picked],
                                    "just_below": [row(s) for s in below]}, indent=1), encoding="ascii", newline="\n")
        return path

    def _stop_reason(self, result: RoundResult, accepted: list[ScoredCandidate], round_batches: list[Batch]) -> str | None:
        cfg = self.config
        decision_reason = None
        if cfg.rules and round_batches:
            decision = decide(round_batches, cfg.rules, advisory=not cfg.halt_on_stop)
            stopping = [r.rule for r in decision.results if r.stop and not r.refused]
            decision_reason = ("rule: " + ", ".join(stopping)) if decision.stop and cfg.halt_on_stop else None
            roundlog.append_record(self.articles_dir, {
                "kind": "decision", "run_id": self.run_id, "round": result.round, "stop": decision.stop,
                "advisory": decision.advisory, "halted": decision_reason is not None,
                "results": [{"rule": r.rule, "stop": r.stop, "reason": r.reason, "refused": r.refused,
                             "numbers": dict(r.numbers)} for r in decision.results],
            })
        if result.stop_reason in RESUMABLE:
            return result.stop_reason
        if not result.scored:
            return "exhausted"
        if result.round >= cfg.max_rounds:
            return "max_rounds"
        spent = caps(roundlog.batches_from_records(roundlog.load_records(self.articles_dir, self.run_id)),
                     max_calls=cfg.max_calls, max_cost=cfg.max_cost, max_seconds=cfg.max_seconds)
        if spent.stop:
            return spent.reason
        if decision_reason:
            return decision_reason
        return None if accepted else "exhausted"
