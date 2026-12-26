"""
fetch_dois.py
Route 4: fetch exactly the DOIs you name. python -m discovery.discover_journal_articles.fetch_dois

Unlike discover.py (faculty/topic queries behind a relevance gate) and
snowball.py (citation graph), this takes an explicit list of DOIs, so no
relevance scoring is run and nothing is filtered out. Each DOI is resolved
in OpenAlex, or from its registry's metadata when OpenAlex does not know it,
recorded in the same manifest and fetched by the same acquire step as every
other route, so a paper that cannot be fetched lands on
needs_manual_downloads.md. Like discover.py it never imports indexer/ and
never runs conversion.

A per-DOI report (doi_fetch_report.md, beside the manifest) records the
outcome of every DOI in the run, including DOIs no source knows.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
from dataclasses import replace
from pathlib import Path

from core.env.gemini_utils import load_dotenv_override
from discovery.discover_journal_articles.acquire import acquire, lazy_topic_matcher
from discovery.discover_journal_articles.candidate import Candidate
from discovery.discover_journal_articles.discovery import doi_url, resolve_work_by_doi
from discovery.discover_journal_articles.funnel import scrub
from discovery.discover_journal_articles.identity import find_by_identifiers, record_relevant, transition
from discovery.discover_journal_articles.manifest import load_manifest, manifest_path, save_manifest
from discovery.discover_journal_articles.projects import check_slug
from discovery.discover_journal_articles.reference_gate import decide, make_client, write_reference_check_file
from discovery.discover_journal_articles.topic_routing import route_to_folder, sanitize_topic_name
from discovery.discover_journal_articles.worklist import write_needs_manual_worklist
from reference_checker.checker import registry_record

_DOI_PREFIX_RE = re.compile(r"^(?:doi:\s*|https?://(?:dx\.)?doi\.org/)", re.IGNORECASE)
_DOI_RE = re.compile(r"^10\.\d{4,9}/\S+$")
_TRAILING_PUNCT = ".,;:"


def _clean_doi(raw: str) -> str | None:
    """A bare DOI from one list entry, or None when it is not a DOI. Strips a doi:/doi.org prefix and trailing
    punctuation, but keeps a closing parenthesis that balances an opening one inside the DOI (legacy SICI-style
    and Elsevier PII DOIs contain parentheses)."""
    text = _DOI_PREFIX_RE.sub("", raw.strip())
    while text and (text[-1] in _TRAILING_PUNCT or (text[-1] == ")" and text.count(")") > text.count("("))):
        text = text[:-1]
    return text if _DOI_RE.match(text) else None


def parse_doi_text(text: str) -> tuple[list[tuple[str, str]], list[str]]:
    """Parses a DOI list: one DOI per line, `#` starts a comment (kept as the DOI's label), blank lines ignored,
    CRLF tolerated. Returns ([(doi, label)], [rejected lines]). Duplicates (case-insensitive) keep the first."""
    entries: list[tuple[str, str]] = []
    rejected: list[str] = []
    seen: set[str] = set()
    for line in text.splitlines():
        body, _, comment = line.partition("#")
        body = body.strip()
        if not body:
            continue
        doi = _clean_doi(body.split()[0])
        if doi is None:
            rejected.append(line.strip())
            continue
        if doi.lower() in seen:
            continue
        seen.add(doi.lower())
        entries.append((doi, comment.strip()))
    return entries, rejected


def collect_dois(cli_dois: list[str], doi_file: str | None) -> tuple[list[tuple[str, str]], list[str]]:
    lines = list(cli_dois or [])
    if doi_file:
        lines.extend(Path(doi_file).read_text(encoding="utf-8").splitlines())
    return parse_doi_text("\n".join(lines))


def _registry_candidate(doi: str, client) -> Candidate | None:
    """A paper from its registration agency's metadata, or None when the registry does not describe it."""
    try:
        record = registry_record(doi, client)[1]
    except Exception as err:  # one failed lookup must not end the run
        print(scrub(f"WARNING: registry lookup for {doi} failed ({type(err).__name__}: {err})"))
        return None
    if not record or not record.get("title"):
        return None
    authors = record.get("authors") or [a for a in [record.get("author")] if a]
    return Candidate(title=record["title"], authors=list(authors), year=record.get("year"), doi=doi.lower(),
                     source="crossref_registry", source_id=doi.lower())


def _target_folder(args: argparse.Namespace, candidate: Candidate) -> str | None:
    """The folder to record: --folder, else concept routing for an OpenAlex paper. None leaves it to acquire."""
    if getattr(args, "folder", None):
        return sanitize_topic_name(args.folder)
    if candidate.source == "openalex":
        return route_to_folder(args.articles_dir, candidate).name
    return None


# Entry fields that describe the last attempt, so a new one does not carry them over.
_ATTEMPT_FIELDS = ("status", "fetched_at", "folder", "failure_reason")


def _record_and_acquire(args, manifest: dict, candidate: Candidate, reference_note: str | None, mailto: str,
                        core_api_key: str | None, deadline: float | None, rec: dict, topic_matcher) -> None:
    """Records one paper as "relevant" and fetches it, filling in its report row. A registry-only candidate for a
    paper already recorded changes nothing about it (OpenAlex may only be unavailable): the entry is retried with
    its own candidate, metadata and folder."""
    existing = find_by_identifiers(manifest, candidate)
    keep = existing is not None and candidate.source == "crossref_registry"
    key = existing if keep else record_relevant(manifest, candidate, None, "none", reference_note)
    old = dict(manifest[key])
    kept: dict = {}
    if keep:
        kept = {k: v for k, v in old.items() if k not in _ATTEMPT_FIELDS}
        if old.get("candidate"):
            candidate = Candidate.from_dict(old["candidate"])
        candidate = replace(candidate, **{k: old[k] for k in ("title", "authors", "year") if old.get(k)})
        folder = sanitize_topic_name(args.folder) if getattr(args, "folder", None) else old.get("folder")
    else:
        folder = _target_folder(args, candidate)
        kept = {k: old[k] for k in ("url", "access_note") if old.get(k)}  # what only the owner's list knew
    project = getattr(args, "project", None)
    projects = list(dict.fromkeys([*(old.get("projects") or []), *([project] if project else [])]))
    transition(manifest, key, "relevant", folder=folder, metadata={
        "title": candidate.title,
        "authors": candidate.authors,
        "year": candidate.year,
        "doi_url": doi_url(candidate),
        **kept,
        "candidate": candidate.to_dict(),
        **({"projects": projects} if projects else {}),
        **({"reference_check_note": reference_note} if reference_note else {}),
    })
    acquired = acquire(args.articles_dir, manifest, [key], mailto, core_api_key, deadline=deadline,
                       topic_matcher=topic_matcher)
    for name, value in kept.items():  # such as access_note and url, which a status change drops
        manifest[key].setdefault(name, value)
    rec["folder"] = manifest[key].get("folder")
    if acquired["fetched"]:
        rec["outcome"], rec["tier"] = "fetched", acquired["fetched_tiers"][0]
    elif acquired["needs_manual"]:
        rec["outcome"] = "needs_manual"
    else:  # the time budget ran out; the entry stays "relevant" for `discover --acquire-relevant`
        rec["outcome"] = "not_attempted_time_budget"


def run(args: argparse.Namespace) -> list[dict]:
    mailto = getattr(args, "mailto", None) or os.environ.get("OPENALEX_CONTACT_EMAIL")
    core_api_key = getattr(args, "core_api_key", None) or os.environ.get("CORE_API_KEY")
    dry_run = bool(getattr(args, "dry_run", False))
    check_references = bool(getattr(args, "check_references", False))
    client = make_client() if check_references else None  # else made when a DOI first needs the registry
    held: list[tuple[str, str]] = []

    entries, rejected = collect_dois(args.doi, args.doi_file)
    manifest_file = manifest_path(args.articles_dir)
    manifest = load_manifest(manifest_file)
    budget = getattr(args, "time_budget_seconds", None)
    deadline = time.monotonic() + budget if budget else None
    topic_matcher = lazy_topic_matcher(args.articles_dir)

    results: list[dict] = [
        {"doi": line, "label": "", "outcome": "not_a_doi", "tier": None, "folder": None} for line in rejected
    ]
    for doi, label in entries:
        rec = {"doi": doi, "label": label, "outcome": None, "tier": None, "folder": None}
        results.append(rec)

        existing = manifest.get(doi.lower())
        if existing and existing.get("status") in ("fetched", "downloaded"):
            rec["outcome"], rec["folder"] = "already_seen", existing.get("folder")
            continue
        if deadline is not None and time.monotonic() >= deadline:
            rec["outcome"] = "not_attempted_time_budget"
            continue

        reference_note = None
        if check_references:
            decision = decide(label, doi, client)
            rec["checked"] = decision.fetch
            if not decision.fetch:
                rec["outcome"], rec["tier"] = decision.outcome, decision.tier
                rec["detail"] = _detail(decision)
                held.append((label, doi))
                continue
            reference_note = decision.caveat or None

        work = resolve_work_by_doi(doi, mailto)
        if work is not None:
            candidate = Candidate.from_work(work)
        else:
            print(f"WARNING: {doi}: OpenAlex returned no record (unknown or unavailable); trying its registry.")
            client = client or make_client()
            candidate = _registry_candidate(doi, client)
            if candidate is None:
                rec["outcome"] = "not_in_openalex"
                continue
            rec["reason"] = "not_in_openalex"
        if dry_run:
            rec["outcome"] = "would_try"
            rec["tier"] = "open_access_listed" if candidate.is_oa else "no_open_access_listed"
            continue

        # The same paper may be recorded under another key, such as its OpenAlex id.
        key = find_by_identifiers(manifest, candidate)
        if key is not None and manifest[key].get("status") in ("fetched", "downloaded"):
            rec["outcome"], rec["folder"] = "already_seen", manifest[key].get("folder")
            continue
        try:
            _record_and_acquire(args, manifest, candidate, reference_note, mailto, core_api_key, deadline, rec,
                                topic_matcher)
        finally:
            save_manifest(manifest_file, manifest)  # per DOI: an interrupted run keeps what it fetched

    if not dry_run:
        write_needs_manual_worklist(manifest, args.articles_dir)
        check_file = write_reference_check_file(args.articles_dir, held) if check_references else None
        report = Path(args.articles_dir) / ".discovery" / "doi_fetch_report.md"
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(render_report(results, check_references, check_file), encoding="utf-8", newline="\n")
    return results


def _detail(decision) -> str:
    if decision.outcome == "reference_defect":
        return f"{decision.tier}; registry title: {decision.registry_title}"
    return f"{decision.tier}: {decision.reason}" if decision.tier else decision.reason


def render_report(results: list[dict], check_references: bool = False, check_file: Path | None = None) -> str:
    header = "| DOI | Label | Outcome | Tier | Folder |" + (" Checked | Detail |" if check_references else "")
    lines = ["# DOI fetch report", "", header, "|---|---|---|---|---|" + ("---|---|" if check_references else "")]
    for r in results:
        label = (r["label"] or "").replace("|", "/")
        row = f"| `{r['doi']}` | {label} | {r['outcome']} | {r['tier'] or ''} | {r['folder'] or ''} |"
        if check_references:
            detail = (r.get("detail") or "").replace("|", "/")
            row += f" {'yes' if r.get('checked') else ''} | {detail} |"
        lines.append(row)
    counts: dict[str, int] = {}
    for r in results:
        counts[r["outcome"]] = counts.get(r["outcome"], 0) + 1
    lines += ["", "Totals: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())), ""]
    if check_file is not None:
        lines += [f"Not fetched: held or defective references are listed in `{check_file}`. To review them run:",
                  "", f'    python -m reference_checker.review raise "{check_file}"', ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Fetch full text for an explicit list of DOIs.")
    parser.add_argument("--doi", action="append", default=[], help="A DOI to fetch (repeatable).")
    parser.add_argument("--doi-file", help="Text file: one DOI per line, `#` starts a comment.")
    parser.add_argument("--folder", help="Save every paper in this folder under the articles dir (default: topic routing).")
    parser.add_argument("--project", metavar="SLUG",
                        help="Tag every paper with this project (an independent-research/projects folder name). "
                             "Tagged papers are pinned: audits never move them.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Resolve each DOI in OpenAlex and report open-access status; download and write nothing.")
    parser.add_argument("--check-references", action="store_true",
                        help="Before downloading, check each DOI's citation (its # label) against the registry that "
                             "issued it. A DOI is fetched only when its label names a work the registry confirms; "
                             "bare, title-less, wrong or unconfirmed ones are held and listed in "
                             ".discovery/reference_check.md.")
    parser.add_argument("--time-budget-seconds", type=float, default=None,
                        help="Stop cleanly after this many seconds; remaining DOIs are reported as not attempted.")
    default_articles_dir = Path(__file__).resolve().parent.parent.parent.parent / "research" / "journal-articles"
    parser.add_argument("--articles-dir", default=str(default_articles_dir))
    args = parser.parse_args()

    if not args.doi and not args.doi_file:
        parser.error("give at least one --doi or a --doi-file")

    load_dotenv_override()
    if not os.environ.get("OPENALEX_CONTACT_EMAIL"):
        print("ERROR: OPENALEX_CONTACT_EMAIL must be set in .env (required by OpenAlex/Unpaywall).")
        sys.exit(1)

    if args.project:
        warning = check_slug(args.articles_dir, args.project)
        if warning:
            print(warning)
    results = run(args)
    check_file = Path(args.articles_dir) / ".discovery" / "reference_check.md"
    # Only a flagged, non-dry run writes or clears this file; any other run would point at an earlier run's list.
    this_run_checked = args.check_references and not args.dry_run
    print(render_report(results, args.check_references,
                        check_file if this_run_checked and check_file.exists() else None))
    if not args.dry_run:
        print(f"Report written to {Path(args.articles_dir) / '.discovery' / 'doi_fetch_report.md'}")


if __name__ == "__main__":
    main()
