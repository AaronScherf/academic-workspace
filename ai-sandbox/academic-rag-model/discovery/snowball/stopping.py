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

import math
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


def knee(log: Sequence[Batch], min_examined: int = 1000) -> RuleResult:
    """The knee method of Cormack and Grossman as restated by Bron et al. (see the survey note; the primary paper was
    not read). On the cumulative curve of inclusions against examined candidates, find the point `i` furthest from the
    line from the origin to the current point; stop when the slope before it divided by the slope after it is at least
    156 - min(found, 150) and at least `min_examined` have been examined. Valid only for a stream examined in
    descending score order, so it refuses a log with an unranked batch."""
    if not log or not all(b.ranked for b in log):
        return RuleResult("knee", False, "needs a ranked log: every batch must be examined in score order",
                          {"min_examined": min_examined}, refused=True)
    points, examined, found = [], 0, 0
    for b in log:
        examined += b.examined
        found += b.new_included
        points.append((examined, found))
    numbers = {"examined": examined, "found": found, "min_examined": min_examined}
    if examined < min_examined:
        return RuleResult("knee", False, f"too few examined ({examined} of the minimum {min_examined})", numbers)
    if found == 0 or len(points) < 2:
        return RuleResult("knee", False, "no knee yet: nothing found or a single batch", numbers)
    norm = math.hypot(examined, found)
    xi, yi = max(points[:-1], key=lambda p: abs(p[1] * examined - p[0] * found) / norm)
    before = yi / xi
    after = (found - yi + 1) / (examined - xi)
    ratio = before / after
    bound = 156 - min(found, 150)
    numbers.update({"knee_examined": xi, "knee_found": yi, "slope_ratio": ratio, "bound": bound})
    return RuleResult("knee", ratio >= bound, f"slope ratio {ratio:.1f} against bound {bound}", numbers)


def _capture_counts(log: Sequence[Batch]) -> dict[str, int] | None:
    """Included id -> number of distinct routes that surfaced it, or None when the log has no `found_by`."""
    if not any(b.found_by for b in log):
        return None
    routes: dict[str, set[str]] = {}
    for b in log:
        for item in b.included_ids:
            routes.setdefault(item, set())
        for item, found in (b.found_by or {}).items():
            routes.setdefault(item, set()).update(found)
    return {item: max(len(found), 1) for item, found in routes.items()}


def chao_lower_bound(log: Sequence[Batch], min_singletons: int = 1, min_doubletons: int = 1) -> RuleResult:
    """Chao-type lower bound on the number of relevant items not yet found, from how many routes surfaced each
    included item (Bron et al., sections 3.2 and 3.4). f0 = f1^2 / (2 f2) when f2 > 0, else f1 (f1 - 1) / (2 (f2 + 1)).
    The interval uses the Chao (1987) variance and a log-normal form; that variance was not checked against the
    paper. It never stops a search by itself (it is a bound, not a verdict) and refuses on too few singletons or
    doubletons rather than giving a number."""
    counts = _capture_counts(log)
    if counts is None:
        return RuleResult("chao_lower_bound", False, "no found_by data to count captures from", {}, refused=True)
    observed = len(counts)
    f1 = sum(1 for c in counts.values() if c == 1)
    f2 = sum(1 for c in counts.values() if c == 2)
    numbers: dict = {"observed": observed, "f1": f1, "f2": f2, "kind": "bound"}
    if f1 < min_singletons or f2 < min_doubletons:
        what = "doubletons" if f2 < min_doubletons else "singletons"
        return RuleResult("chao_lower_bound", False, f"too few {what} to estimate (f1={f1}, f2={f2})",
                          numbers, refused=True)
    if f2 > 0:
        unseen = f1 * f1 / (2 * f2)
        var = f2 * (0.25 * (f1 / f2) ** 4 + (f1 / f2) ** 3 + 0.5 * (f1 / f2) ** 2)
    else:
        unseen = f1 * (f1 - 1) / 2
        var = 0.0  # no variance formula checked for f2 = 0, so no interval is given
    numbers.update({"unseen_lower_bound": unseen, "estimated_total": observed + unseen})
    if unseen > 0 and var > 0:
        q = math.exp(1.96 * math.sqrt(math.log(1 + var / unseen**2)))
        numbers.update({"interval_low": observed + unseen / q, "interval_high": observed + unseen * q,
                        "interval_basis": "Chao 1987 variance, unverified against Bron et al."})
    return RuleResult("chao_lower_bound", False,
                      f"at least {unseen:.1f} relevant items not yet found (a lower bound on the unseen)", numbers)


def capture_recapture(log: Sequence[Batch], route_a: str, route_b: str, min_overlap: int = 3) -> RuleResult:
    """Two-route Chapman estimate of the relevant items in all, from how many each route found and how many both did.
    The estimate assumes the two routes find items independently; routes that share seeds or a source do not, and then
    this under-estimates what is missing."""
    counts_present = any(b.found_by for b in log)
    if not counts_present:
        return RuleResult("capture_recapture", False, "no found_by data", {}, refused=True)
    found_by: dict[str, set[str]] = {}
    for b in log:
        for item, routes in (b.found_by or {}).items():
            found_by.setdefault(item, set()).update(routes)
    a = {i for i, r in found_by.items() if route_a in r}
    b_set = {i for i, r in found_by.items() if route_b in r}
    overlap = len(a & b_set)
    numbers: dict = {"found_a": len(a), "found_b": len(b_set), "overlap": overlap, "kind": "bound"}
    if overlap < min_overlap:
        return RuleResult("capture_recapture", False, f"overlap {overlap} is under the minimum {min_overlap}",
                          numbers, refused=True)
    total = (len(a) + 1) * (len(b_set) + 1) / (overlap + 1) - 1
    seen = len(a | b_set)
    numbers.update({"estimated_total": total, "unseen": max(total - seen, 0.0)})
    return RuleResult("capture_recapture", False,
                      "Chapman estimate; assumes independence between the two routes, which chases from shared seeds break",
                      numbers)
