"""
stopping.py
Stopping rules over a plain log of search batches. Any search process (keyword
search, snowballing, screening) can build `Batch` records and ask whether to
stop. Standard library only; nothing here imports the rest of the package, so
the module can move out unchanged.

Every threshold is an argument. A default is the plan's untested draft and is
labelled so: a result's numbers["defaults"] is "UNTESTED_DRAFT" when any
default was used, "explicit" otherwise. None of these rules is validated.
"""
from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

DEFAULT_K = 2
DEFAULT_YIELD = 0.05
UNTESTED_DRAFT = "UNTESTED_DRAFT"
EXPLICIT = "explicit"


@dataclass(frozen=True)
class Batch:
    index: int
    examined: int
    new_included: int
    included_ids: tuple[str, ...] = ()
    found_by: Mapping[str, tuple[str, ...]] | None = None  # included id -> routes that surfaced it
    round: int | None = None
    source: str | None = None
    ranked: bool = False  # True when candidates were examined in descending score order
    calls: int = 0
    cost: float = 0.0
    seconds: float = 0.0


@dataclass(frozen=True)
class RuleResult:
    rule: str
    stop: bool
    reason: str
    numbers: Mapping[str, float | int | str]
    refused: bool = False


@dataclass(frozen=True)
class Decision:
    stop: bool
    results: tuple[RuleResult, ...]
    advisory: bool


Rule = Callable[[Sequence[Batch]], RuleResult]


def _labelled(*values) -> str:
    return UNTESTED_DRAFT if any(v is None for v in values) else EXPLICIT


def no_new_in_k_batches(
    log: Sequence[Batch], k: int | None = None, min_examined: int = 0, source: str | None = None,
) -> RuleResult:
    """Stops when the last k batches (of `source`, if given) added no new inclusion, once at least `min_examined`
    candidates have been examined. Draft: two batches of about 50."""
    defaults = _labelled(k)
    k = DEFAULT_K if k is None else k
    batches = [b for b in log if source is None or b.source == source]
    examined = sum(b.examined for b in batches)
    numbers = {"k": k, "batches": len(batches), "examined": examined, "defaults": defaults}
    if len(batches) < k:
        return RuleResult("no_new_in_k_batches", False, "too few batches", numbers)
    if examined < min_examined:
        return RuleResult("no_new_in_k_batches", False, f"examined {examined} of the minimum {min_examined}", numbers)
    quiet = all(b.new_included == 0 for b in batches[-k:])
    reason = f"last {k} batches added nothing" if quiet else "a recent batch added a new inclusion"
    return RuleResult("no_new_in_k_batches", quiet, reason, numbers)


def round_yield_below(log: Sequence[Batch], x: float | None = None, round: int | None = None) -> RuleResult:
    """Stops when new inclusions are under `x` of the candidates examined (in round `round`, if given). Nothing
    examined means the search is exhausted, which also stops. Draft: 5 percent."""
    defaults = _labelled(x)
    x = DEFAULT_YIELD if x is None else x
    batches = [b for b in log if round is None or b.round == round]
    examined = sum(b.examined for b in batches)
    new = sum(b.new_included for b in batches)
    if examined == 0:
        return RuleResult("round_yield_below", True, "exhausted: nothing was examined",
                          {"examined": 0, "new_included": 0, "x": x, "defaults": defaults})
    value = new / examined
    numbers = {"yield": value, "examined": examined, "new_included": new, "x": x, "defaults": defaults}
    return RuleResult("round_yield_below", value < x, f"yield {value:.3f} against {x}", numbers)


def seed_recovery(log: Sequence[Batch], target_ids: Collection[str], min_share: float) -> RuleResult:
    """Stops when at least `min_share` of a pre-set key-paper or known set has been included."""
    targets = set(target_ids)
    if not targets:
        return RuleResult("seed_recovery", False, "no target set given", {"targets": 0}, refused=True)
    found = targets & {i for b in log for i in b.included_ids}
    share = len(found) / len(targets)
    numbers = {"share": share, "found": len(found), "targets": len(targets), "min_share": min_share}
    return RuleResult("seed_recovery", share >= min_share, f"recovered {len(found)} of {len(targets)}", numbers)


def caps(
    log: Sequence[Batch], *, max_rounds: int | None = None, max_calls: int | None = None,
    max_cost: float | None = None, max_seconds: float | None = None,
) -> RuleResult:
    """A hard limit. Reaching any cap stops; the reason names it."""
    totals = {
        "max_rounds": len({b.round for b in log if b.round is not None}),
        "max_calls": sum(b.calls for b in log),
        "max_cost": sum(b.cost for b in log),
        "max_seconds": sum(b.seconds for b in log),
    }
    limits = {"max_rounds": max_rounds, "max_calls": max_calls, "max_cost": max_cost, "max_seconds": max_seconds}
    reached = [name for name, limit in limits.items() if limit is not None and totals[name] >= limit]
    numbers = {name: totals[name] for name in totals}
    reason = ("reached " + ", ".join(reached)) if reached else "no cap reached"
    return RuleResult("caps", bool(reached), reason, numbers)


def combine(log: Sequence[Batch], rules: Sequence[Rule], mode: Literal["all", "any"]) -> RuleResult:
    """SAFE-style combination: "all" stops only when every rule says stop (a refused rule never does), "any"
    when one does."""
    results = [rule(log) for rule in rules]
    flags = [r.stop and not r.refused for r in results]
    stop = all(flags) if mode == "all" and results else any(flags)
    names = ", ".join(r.rule for r, f in zip(results, flags) if f) or "none"
    return RuleResult(f"combine_{mode}", stop, f"stopping: {names}", {"rules": len(results), "stopping": sum(flags)})


def decide(log: Sequence[Batch], rules: Sequence[Rule], advisory: bool = True) -> Decision:
    """Runs every rule and keeps every result. Stops if any usable rule stops; `advisory` only records whether the
    caller is expected to halt on it."""
    results = tuple(rule(log) for rule in rules)
    return Decision(stop=any(r.stop and not r.refused for r in results), results=results, advisory=advisory)
