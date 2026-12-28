"""Turn validated chapter metadata into prefilled index cards (preview first; no generation calls).

Input is the `accepted` list from `pipelines.chapter_metadata.validate`. For one split book this
plans, per chapter, whether to create its card, replace a card that is out of date for the payload,
leave it, or defer to the normal indexer path, and counts the embedding calls (the only paid call a
prefilled card makes). Nothing is written without `--apply` and an explicit `--max-embeddings`
cap; the corpus write lock is held for the whole write.

    python -m pipelines.chapter_metadata.apply --hub-root PATH --parent <file_id or path> \
        --accepted VALIDATE_REPORT.json [--apply --max-embeddings N] [--out PLAN.json]

Decision per chapter, from the plan row the indexer's own Markdown planner produces:
  create          no card yet
  replace         card is stale (hash changed), a needs_indexing card, or built from another split result;
                  the new card is built first and swapped in, so a failure leaves the old one
  unchanged       card already carries this payload's split_result_id and the hash is current
  keep_generated  a generated card whose hash is current: not rebuilt only because a payload exists
  defer           planner action is move or update_metadata: the normal path handles it
  stale_payload   the payload was made for different chapter text than the file now holds
  no_plan_row     the planner has no chapter row for this file
Chapters with no payload are listed as `no_payload` and left alone.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from core.env.corpus_write_lock import corpus_write_lock
from core.indexer.index_card import (
    EMBEDDING_DIMENSIONALITY, EMBEDDING_MODEL_ID, KNOWN_DOC_TYPES, carry_note_identity,
    find_card_by_file_id, generate_index_card, list_courses, load_shard, reconcile_and_write,
    recompute_course_entry, save_shard,
)

PAID = ("create", "replace")


def _embedding_reusable(old_card: dict | None, prefilled: dict) -> bool:
    if not old_card:
        return False
    vector = old_card.get("embedding") or []
    return (old_card.get("embedding_model") == EMBEDDING_MODEL_ID and len(vector) == EMBEDDING_DIMENSIONALITY
            and (old_card.get("title") or "").strip() == prefilled["title"].strip()
            and (old_card.get("summary") or "").strip() == prefilled["summary"].strip())


def _prefilled(record: dict, doc_type: str) -> dict:
    return {"title": record["title"], "doc_type": doc_type, "summary": record["summary"], "level": record["level"],
            "has_solutions": record["has_solutions"], "split_result_id": record["split_result_id"]}


def find_parent(hub_root: str, ref: str) -> tuple[str, dict]:
    ref = ref.replace("\\", "/")
    matches = []
    for course in list_courses(hub_root):
        for card in load_shard(hub_root, course):
            if card.get("companion_role") == "chapter":
                continue
            if card["file_id"] == ref or ref in card["path"].replace("\\", "/"):
                matches.append((course, card))
    if len(matches) != 1:
        raise SystemExit(f"--parent {ref!r} matched {len(matches)} cards; give the file_id or a unique path")
    return matches[0]


def plan_prefilled(hub_root: str, parent: dict, accepted: list[dict], rows: list[dict] | None = None,
                   course: str | None = None) -> list[dict]:
    """One plan entry per chapter row of the parent book (plus payloads that matched no row)."""
    if rows is None:
        from core.indexer.index_search import markdown_preview
        rows = markdown_preview(hub_root, course)
    chapters = [r for r in rows if r.get("companion_role") == "chapter"
                and r.get("companion_of_file_id") == parent["file_id"]]
    by_file = {os.path.basename(r["path"]): r for r in chapters}
    doc_type = parent["doc_type"]
    if doc_type not in KNOWN_DOC_TYPES:
        raise ValueError(f"parent doc_type {doc_type!r} is not a known document type")
    records = {a["chapter_file"]: a for a in accepted}
    plan: list[dict] = []
    for name in sorted(set(by_file) | set(records)):
        row, record = by_file.get(name), records.get(name)
        entry = {"chapter_file": name, "file_id": row["file_id"] if row else None, "paid_embeddings": 0}
        if row is None:
            entry["decision"] = "no_plan_row"
        elif record is None:
            entry["decision"] = "no_payload"
        elif record["content_hash"] != row["content_hash"]:
            entry["decision"] = "stale_payload"
        elif row["action"] in ("move", "update_metadata"):
            entry["decision"] = "defer"
        else:
            old = find_card_by_file_id(hub_root, row["file_id"])
            old_card = old[1] if old else None
            payload = _prefilled(record, doc_type)
            if old_card is None:
                decision = "create"
            elif old_card.get("needs_indexing") or row["action"] == "refresh":
                decision = "replace"
            elif old_card.get("split_result_id") is None:
                decision = "keep_generated"
            elif old_card["split_result_id"] != payload["split_result_id"]:
                decision = "replace"
            else:
                decision = "unchanged"
            entry["decision"] = decision
            entry["prefilled"] = payload
            if decision in PAID:
                entry["paid_embeddings"] = 0 if (decision == "replace" and _embedding_reusable(old_card, payload)) else 1
        if row is not None:
            entry["row"] = row
        plan.append(entry)
    return plan


def summarize(plan: list[dict]) -> dict:
    counts: dict[str, int] = {}
    for entry in plan:
        counts[entry["decision"]] = counts.get(entry["decision"], 0) + 1
    return {"decisions": counts, "paid_embeddings": sum(e["paid_embeddings"] for e in plan), "generation_calls": 0}


def _card_args(row: dict, client) -> dict:
    return dict(
        file_id=row["file_id"], path=row["path"], source_pdf_path=None, course=row["course"],
        folder_category=row["folder_category"], content_sample="", page_count=None, client=client,
        content_hash=row["content_hash"], source_kind=row["source_kind"],
        companion_of_file_id=row["companion_of_file_id"], companion_role=row["companion_role"],
        relationship_basis=row["relationship_basis"],
    )


def _audit(hub_root: str, row: dict, payload: dict) -> bool:
    found = find_card_by_file_id(hub_root, row["file_id"])
    if found is None:
        return False
    course, card = found
    return (course == row["course"] and card.get("path") == row["path"]
            and card.get("content_hash") == row["content_hash"]
            and card.get("split_result_id") == payload["split_result_id"]
            and card.get("source_kind") == row["source_kind"]
            and card.get("companion_of_file_id") == row["companion_of_file_id"]
            and card.get("companion_role") == "chapter" and not card.get("needs_indexing"))


def apply_prefilled(hub_root: str, plan: list[dict], client, max_embeddings: int) -> list[dict]:
    """Executes the plan. The caller holds the corpus write lock. Raises before any write when the
    plan needs more embedding calls than `max_embeddings`."""
    if max_embeddings < 0:
        raise ValueError("max_embeddings must be non-negative")
    needed = sum(e["paid_embeddings"] for e in plan)
    if needed > max_embeddings:
        raise ValueError(f"plan needs {needed} embedding calls; cap is {max_embeddings}")
    results = []
    for entry in plan:
        result = {k: v for k, v in entry.items() if k not in ("row", "prefilled")}
        decision = entry["decision"]
        if decision not in PAID:
            result["status"] = "skipped"
            results.append(result)
            continue
        row, payload = entry["row"], entry["prefilled"]
        try:
            if decision == "create":
                card = reconcile_and_write(hub_root, prefilled=payload, **_card_args(row, client))
            else:
                old_course, old_card = find_card_by_file_id(hub_root, row["file_id"])
                reuse = list(old_card["embedding"]) if _embedding_reusable(old_card, payload) else None
                card = generate_index_card(prefilled=payload, embedding=reuse,
                                           known_doc_types=KNOWN_DOC_TYPES, **_card_args(row, client))
                carry_note_identity(hub_root, card, old_card)
                card["tags"] = list(old_card.get("tags") or [])
                cards = load_shard(hub_root, old_course)
                save_shard(hub_root, old_course, [card if c.get("file_id") == row["file_id"] else c for c in cards])
                recompute_course_entry(hub_root, old_course)
        except Exception as err:  # the old card, if any, is untouched: it is replaced only after the new one exists
            result.update(status="failed", error=str(err))
            results.append(result)
            continue
        if card.get("needs_indexing"):
            result["status"] = "needs_indexing"
        else:
            result["status"] = "applied" if _audit(hub_root, row, payload) else "audit_failed"
        results.append(result)
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--hub-root", required=True)
    ap.add_argument("--parent", required=True, help="parent book card: file_id or a unique part of its path")
    ap.add_argument("--accepted", required=True, help="JSON from pipelines.chapter_metadata.validate")
    ap.add_argument("--apply", action="store_true", help="write cards (needs --max-embeddings)")
    ap.add_argument("--max-embeddings", type=int, help="hard cap on embedding calls for --apply")
    ap.add_argument("--out", help="write the plan or results here as JSON")
    args = ap.parse_args(argv)
    course, parent = find_parent(args.hub_root, args.parent)
    with open(args.accepted, "r", encoding="utf-8") as f:
        accepted = json.load(f)["accepted"]
    if args.apply:
        if args.max_embeddings is None:
            raise SystemExit("--apply needs --max-embeddings N")
        from core.env.gemini_utils import get_gemini_client, load_dotenv_override
        load_dotenv_override()
        # The plan is made inside the lock so it cannot go stale before the writes.
        with corpus_write_lock([args.hub_root], "chapter metadata prefill"):
            plan = plan_prefilled(args.hub_root, parent, accepted, course=course)
            summary = summarize(plan)
            client = get_gemini_client("PAID_GEMINI_KEY") if summary["paid_embeddings"] else None
            if summary["paid_embeddings"] and client is None:
                raise SystemExit("no Gemini client (PAID_GEMINI_KEY): nothing was written")
            results = apply_prefilled(args.hub_root, plan, client, args.max_embeddings)
    else:
        plan = plan_prefilled(args.hub_root, parent, accepted, course=course)
        summary = summarize(plan)
    print(f"parent: {parent['path']}")
    print(f"decisions: {summary['decisions']}; paid embeddings: {summary['paid_embeddings']}; generation calls: 0")
    output: dict = {"parent": parent["path"], "summary": summary, "plan": plan}
    if args.apply:
        output["results"] = results
        statuses: dict[str, int] = {}
        for r in results:
            statuses[r["status"]] = statuses.get(r["status"], 0) + 1
        print(f"applied: {statuses}")
    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(output, f, indent=1, ensure_ascii=False)
            f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
