#!/usr/bin/env python3
"""
split_chapters.py
Post-processes an already-converted textbook's merged <Book>.rag.md
(written by describe_images.py) into one file per chapter, using
toc_identify.identify_chapters() to find confident chapter boundaries.
Exists because a single 500KB-2MB textbook .rag.md file was crashing
tablet sync -- see docs/superpowers/specs/2026-09-23-textbook-chapter-
split-design.md.

Only ever acts on a book when identify_chapters() is confident; anything
less is skipped and reported, never best-effort split. For a confident
book: chapter files land in the mirrored academic_notes/.../<Book>/
chapters/ directory (tablet-synced), and the full merged .rag.md is
relocated to academic_resources/.../<Book>/ instead -- everything else
about a book already lives there, and it's the one place too big to
sync to the tablet.

When a book has no usable folio tags at all (confirmed live: Hansen's
front-matter OCR never anchored a folio offset during conversion, so
none were ever written), falls back to matching the book's own source
PDF outline/bookmarks against its printed TOC
(toc_identify.identify_chapters_via_outline) -- see that module's
docstring for why this works with no OCR involved. The PDF is located
from the book's own metadata.json (source_pdf_filename, or the older
source_pdf_path field -- see _locate_source_pdf), never required to
exist.

Last resort, when neither of those works either (confirmed live: Simon
has zero PDF outline entries at all): a human fills in a simple
"Title | PageNumber" template (toc_identify.generate_chapter_template)
at the book's own chapter_titles.txt. Run with --init-template to
create a starter file for every book that isn't already splittable
without overwriting one a human has started filling in; a normal run
picks it up automatically once it's filled in.

If even that's still empty, pass --allow-gemini-repair (real API cost,
so never on by default) to try toc_repair.py's Gemini-assisted repair
as the very last step: it classifies the book's own heading structure
into a chapter list (writing the same chapter_titles.txt, marked for
review) and, only when the printed TOC itself is confirmed unparseable
(not just missing folio tags), also reconstructs a clean replacement
table directly in .rag.md (never the raw .md), backing up the original
alongside it first. Never overwrites a template that already has real
content in it -- human or a prior Gemini run.

Pure-Python except for the CLI driver, filesystem I/O, and pypdf (used
only for the outline fallback's already-local source PDF, no GPU/
network/Marker dependency) -- same posture as chapter_index.py and
toc_identify.py.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import unicodedata
from contextlib import nullcontext, redirect_stdout
from pathlib import Path

from pypdf import PdfReader

from core.env.short_names import book_sidecar_path
from core.env.academic_hub_paths import textbook_rag_md_path, to_notes_root, to_resources_root
from core.env.corpus_write_lock import CorpusWriteLockError, corpus_write_lock
from pipelines.convert_textbook import split_publish
from pipelines.convert_textbook.toc_identify import (
    TocIdentification,
    front_matter_window,
    generate_chapter_template,
    generate_verified_template,
    identify_chapters,
    identify_chapters_from_manual_list,
    identify_chapters_via_outline,
    parse_manual_chapter_list,
    parse_verified_list,
)
from pipelines.convert_textbook.toc_repair import (
    chapters_to_review_template,
    classify_chapters_via_gemini,
    extract_heading_outline,
    find_large_heading_gaps,
    reconstruct_toc_table_via_gemini,
    splice_repaired_table,
)

_CHAPTER_TEMPLATE_FILENAME = "chapter_titles.txt"


_MAX_SLUG_LEN = 60


def _slugify(title: str) -> str:
    slug = re.sub(r"[^\w\s-]", "", title.lower())
    slug = re.sub(r"[\s_-]+", "_", slug).strip("_")
    if len(slug) > _MAX_SLUG_LEN:
        # A garbled TOC title (a chapter's own nested sub-TOC bled into
        # its title -- confirmed live in Cameron's rag.md) can otherwise
        # produce a 100+ char filename; cut at the last word boundary
        # within the cap rather than mid-word.
        slug = slug[:_MAX_SLUG_LEN].rsplit("_", 1)[0]
    return slug or "untitled"


def _chapter_files(text: str, result: TocIdentification) -> dict[str, str]:
    """
    Builds {filename: content} from an already-confident identification.
    "00_front_matter.rag.md" covers everything before the first matched
    chapter heading (omitted if the first chapter starts at offset 0);
    "NN_<slug>.rag.md" covers each chapter through the byte before the
    next chapter's heading (or end of text for the last chapter).
    """
    files: dict[str, str] = {}
    first_offset = result.matches[0].offset
    if first_offset > 0:
        files["00_front_matter.rag.md"] = text[:first_offset]

    for i, match in enumerate(result.matches, 1):
        end = result.matches[i].offset if i < len(result.matches) else len(text)
        filename = f"{i:02d}_{_slugify(match.chapter.title)}.rag.md"
        files[filename] = text[match.offset:end]

    return files


def split_into_chapter_files(text: str) -> dict[str, str] | None:
    """Returns _chapter_files(text, ...) for a confidently-identified
    book, or None if identify_chapters() isn't confident."""
    result = identify_chapters(text)
    if not result.confident:
        return None
    return _chapter_files(text, result)


def _resources_rag_path(rag_path: str) -> str | None:
    """The academic_resources/ mirror of a notes-side rag_path, or None
    if rag_path isn't under academic_notes/ at all (ad-hoc/test paths)."""
    parts = rag_path.replace("\\", "/").split("/")
    if "academic_notes" not in parts:
        return None
    return to_resources_root(rag_path)


def _resources_book_dir(book_dir: str) -> str:
    """book_dir mapped onto academic_resources/, where a book's
    metadata.json and source PDF both live -- book_dir itself may
    already be there, or may be the academic_notes/ mirror."""
    parts = book_dir.replace("\\", "/").split("/")
    if "academic_notes" in parts:
        return to_resources_root(book_dir)
    return book_dir


def _locate_source_pdf(book_dir: str) -> str | None:
    """
    The book's own source PDF, if findable. Tries two tiers, same order
    describe_images.py's reconcile_book_naming already uses:

    1. source_pdf_filename from metadata.json (recorded since
       convert_textbook.py started saving it) -- looked up directly in
       the course's textbooks/ directory.
    2. source_pdf_path -- an older field, still present on conversions
       from before source_pdf_filename existed (confirmed live: Axler,
       Simon). Usable only when it's a real, academic-hub-root-relative
       local path; a GCP VM conversion's source_pdf_path is instead the
       temp download's own path (confirmed live: Hansen's "../academic-
       rag-model/temp_gcs_input_...pdf"), never useful locally, so any
       path containing "temp_gcs_input" is skipped rather than resolved.

    Returns None if metadata, both fields, or the file itself isn't
    found; never raises.
    """
    resources_dir = _resources_book_dir(book_dir)
    folder_name = os.path.basename(os.path.normpath(resources_dir))
    metadata_path = book_sidecar_path(resources_dir, "metadata")
    try:
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None

    # resources_dir = .../academic_resources/<course>/textbooks/processed_outputs/<Book>/
    textbooks_dir = os.path.dirname(os.path.dirname(resources_dir))

    filename = metadata.get("source_pdf_filename")
    if filename:
        pdf_path = os.path.join(textbooks_dir, filename)
        if os.path.exists(pdf_path):
            return pdf_path

    legacy_path = metadata.get("source_pdf_path")
    if legacy_path and "temp_gcs_input" not in legacy_path:
        # textbooks_dir = <hub_root>/academic_resources/<course>/textbooks
        hub_root = os.path.dirname(os.path.dirname(os.path.dirname(textbooks_dir)))
        # legacy_path is recorded with forward slashes even on Windows
        # (see academic_hub_paths.py's own normalization); os.path.join
        # alone wouldn't convert those, leaving a mixed-separator string.
        candidate = os.path.normpath(os.path.join(hub_root, legacy_path))
        if os.path.exists(candidate):
            return candidate

    return None


def _manual_chapter_list_path(book_dir: str) -> str:
    """Where a human-filled chapter template lives for this book -- see
    toc_identify.generate_chapter_template. Always returns the path;
    existence is the caller's concern."""
    resources_dir = _resources_book_dir(book_dir)
    return os.path.join(resources_dir, _CHAPTER_TEMPLATE_FILENAME)


def ensure_chapter_template(book_dir: str) -> str:
    """
    Writes a starter chapter template for this book if one doesn't
    already exist -- never overwrites a template a human may have
    already started filling in. Returns a one-line status string.
    """
    folder_name = os.path.basename(os.path.normpath(book_dir))
    template_path = _manual_chapter_list_path(book_dir)
    if os.path.exists(template_path):
        return f"[{folder_name}] template already exists at {template_path}"

    os.makedirs(os.path.dirname(template_path), exist_ok=True)
    with open(template_path, "w", encoding="utf-8") as f:
        f.write(generate_chapter_template(folder_name))
    return f"[{folder_name}] template created at {template_path}"


def split_book(
    book_dir: str,
    dry_run: bool = False,
    gemini_client=None,
    gemini_model: str = "gemini-3.6-flash",
) -> str:
    """
    book_dir: a book's processed_outputs/<Book>/ directory, under either
    academic_resources/ or academic_notes/ -- textbook_rag_md_path
    resolves either to the same notes-mirrored .rag.md. Returns a
    one-line status string; never raises for a missing or unconfident
    book, so a caller looping over many books can just print each result.

    gemini_client: pass an already-built client (common.gemini_utils.
    get_gemini_client) to enable the last-resort Gemini-assisted repair
    (toc_repair.py) once folio tags, PDF outline, and any existing
    manual template have all failed. None (the default) disables it
    entirely -- never attempted during dry_run either, since it's the
    one path here that costs a real (if small) API call.
    """
    folder_name = os.path.basename(os.path.normpath(book_dir))
    rag_path = textbook_rag_md_path(book_dir)
    if not os.path.exists(rag_path):
        return f"[{folder_name}] SKIP -- no .rag.md found at {rag_path}"

    with open(rag_path, "r", encoding="utf-8") as f:
        text = f.read()

    result = identify_chapters(text)
    method = "folio tags"

    # Table repair -- runs before any other matching attempt, and
    # whenever folio tags alone weren't enough to split the book,
    # regardless of the specific reason why. Deliberately not narrowed
    # to "TOC fully unparseable": confirmed live (Simon) that a TOC can
    # parse to real, correct entries -- reason "no folio tags found in
    # the body" -- while still rendering just as unusably for a human
    # reader as a fully garbled one. It exists to fix the file as a
    # standalone artifact (see toc_repair.py's docstring), so it must
    # also run ahead of outline/manual-template regardless of whether
    # one of those ends up making the split itself confident on its own
    # (confirmed live: Hayashi) -- text may grow/shrink here, so every
    # offset computed afterward must be against the same final text;
    # nothing above this point may be trusted once repair has run.
    # Never repeats once a backup exists.
    if not result.confident and gemini_client is not None and not dry_run:
        backup_path = (_resources_rag_path(rag_path) or rag_path) + ".bak"
        if not os.path.exists(backup_path):
            repair = reconstruct_toc_table_via_gemini(front_matter_window(text), gemini_client, gemini_model)
            if repair is None:
                print(f"WARNING: [{folder_name}] Gemini did not return a usable TOC table repair.")
            else:
                patched = splice_repaired_table(text, repair)
                if patched is None:
                    print(
                        f"WARNING: [{folder_name}] Gemini's repair markers weren't found "
                        f"verbatim in the text; TOC table left untouched."
                    )
                else:
                    os.makedirs(os.path.dirname(backup_path), exist_ok=True)
                    with open(backup_path, "w", encoding="utf-8") as f:
                        f.write(text)
                    with open(rag_path, "w", encoding="utf-8") as f:
                        f.write(patched)
                    text = patched
                    print(f"[{folder_name}] repaired TOC table in {rag_path} (original backed up to {backup_path}).")
                    result = identify_chapters(text)  # the repaired table may now parse on its own
                    if result.confident:
                        method = "folio tags (after Gemini TOC repair)"

    if not result.confident:
        pdf_path = _locate_source_pdf(book_dir)
        if pdf_path is not None:
            try:
                outline_result = identify_chapters_via_outline(text, PdfReader(pdf_path))
            except Exception as err:
                outline_result = None
                print(f"WARNING: [{folder_name}] could not read source PDF at {pdf_path} ({err}).")
            if outline_result is not None and outline_result.confident:
                result = outline_result
                method = "PDF outline"

    template_path = _manual_chapter_list_path(book_dir)
    if not result.confident and os.path.exists(template_path):
        with open(template_path, "r", encoding="utf-8") as f:
            manual_result = identify_chapters_from_manual_list(text, f.read())
        if manual_result.confident:
            result = manual_result
            method = "manual chapter template"

    if not result.confident and gemini_client is not None and not dry_run:
        # Never overwrite a template that already has real content -- a
        # human (or an earlier Gemini run) may already be partway
        # through it. An untouched blank scaffold (0 parsed chapters) is
        # safe to auto-fill.
        existing_chapters = []
        if os.path.exists(template_path):
            with open(template_path, "r", encoding="utf-8") as f:
                existing_chapters = parse_manual_chapter_list(f.read())
        if not existing_chapters:
            outline = extract_heading_outline(text)
            for start_page, end_page in find_large_heading_gaps(outline):
                print(
                    f"WARNING: [{folder_name}] no headings at all between pages {start_page} and "
                    f"{end_page} -- a real chapter's heading may not have converted there (confirmed "
                    f"live: Hayashi). Worth checking the source PDF for a bad scan or missing pages "
                    f"in that range, or a better copy of it."
                )
            chapters = classify_chapters_via_gemini(outline, gemini_client, gemini_model)
            if not chapters:
                print(f"WARNING: [{folder_name}] Gemini did not return a usable chapter classification.")
            else:
                template_text = chapters_to_review_template(folder_name, chapters)
                os.makedirs(os.path.dirname(template_path), exist_ok=True)
                with open(template_path, "w", encoding="utf-8") as f:
                    f.write(template_text)
                manual_result = identify_chapters_from_manual_list(text, template_text)
                if manual_result.confident:
                    result = manual_result
                    method = "Gemini chapter classification (needs review)"

    if not result.confident:
        return f"[{folder_name}] SKIP -- {result.reason}"

    if dry_run:
        return f"[{folder_name}] OK -- {len(result.matches)} chapter(s) matched via {method} (dry run, no writes)"

    files = _chapter_files(text, result)
    chapters_dir = os.path.join(os.path.dirname(rag_path), "chapters")
    os.makedirs(chapters_dir, exist_ok=True)
    for filename, content in files.items():
        with open(os.path.join(chapters_dir, filename), "w", encoding="utf-8") as f:
            f.write(content)

    resources_path = _resources_rag_path(rag_path)
    if resources_path is not None:
        os.makedirs(os.path.dirname(resources_path), exist_ok=True)
        os.replace(rag_path, resources_path)
        source_note = resources_path
    else:
        source_note = rag_path

    return (
        f"[{folder_name}] OK -- wrote {len(files)} chapter file(s) via {method} to {chapters_dir}; "
        f"source at {source_note}"
    )


def discover_book_dirs(processed_outputs_dir: str) -> list[str]:
    if not os.path.isdir(processed_outputs_dir):
        return []
    dirs = []
    for name in sorted(os.listdir(processed_outputs_dir)):
        full = os.path.join(processed_outputs_dir, name)
        if os.path.isdir(full) and os.path.exists(textbook_rag_md_path(full)):
            dirs.append(full)
    return dirs


def main():
    parser = argparse.ArgumentParser(
        description="Split already-converted textbooks' merged .rag.md files into "
                    "per-chapter files under academic_notes/, moving the full merged "
                    "file to academic_resources/. Only acts on books whose chapters "
                    "can be confidently identified from their own printed TOC."
    )
    parser.add_argument(
        "--textbook-subdir",
        help="Path, relative to the academic-hub/ folder next to this project, "
             "containing processed_outputs/ (e.g. academic_resources/math-camp/textbooks).",
    )
    parser.add_argument("--book", default=None, help="Only process this one book folder name (default: every book found).")
    parser.add_argument(
        "--report", action="store_true",
        help="Dry run: report per-book confidence without writing or moving anything.",
    )
    parser.add_argument(
        "--init-template", action="store_true",
        help="For each book that isn't already confidently splittable (folio tags or "
             "PDF outline), write a starter chapter_titles.txt for manual fill-in, unless "
             "one already exists. Does not split anything itself.",
    )
    parser.add_argument(
        "--allow-gemini-repair", action="store_true",
        help="For any book that still can't be split after folio tags, PDF outline, and "
             "any existing manual template have all failed, try toc_repair.py's "
             "Gemini-assisted repair as a last resort (real, if small, API cost per book -- "
             "never attempted without this flag, and never during --report).",
    )
    parser.add_argument(
        "--gemini-model", default="gemini-3.6-flash",
        help="Model to use for --allow-gemini-repair (default: %(default)s).",
    )
    parser.add_argument(
        "--use-paid-key", action="store_true",
        help="Use PAID_GEMINI_KEY from ai-sandbox/.env instead of GEMINI_API_KEY for "
             "--allow-gemini-repair, same flag as describe_images.py.",
    )
    parser.add_argument("--boundaries", choices=("auto", "verified"), default="auto")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--report-json")
    parser.add_argument("--abandon-run")
    parser.add_argument("--audit-index", action="store_true")
    args = parser.parse_args()
    verified = args.boundaries == "verified"
    terminal_options = (args.report, args.init_template, args.abandon_run, args.audit_index)
    if sum(map(bool, terminal_options)) > 1:
        parser.error("--report, --init-template, --abandon-run and --audit-index are exclusive")
    if not args.textbook_subdir and not args.audit_index:
        parser.error("--textbook-subdir is required")
    if (args.source or args.audit_index or args.abandon_run or
            (verified and not args.report and not args.init_template)) and not args.book:
        parser.error("this operation requires one exact --book")
    if args.source and (not verified or any(terminal_options[1:])):
        parser.error("--source requires a verified split or report")
    if args.abandon_run and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.abandon_run):
        parser.error("--abandon-run requires one exact run ID")
    if args.report_json and (any(terminal_options[1:]) or not (args.report or verified)):
        parser.error("--report-json requires --report or verified publish")
    try:
        destination = _report_destination(args.report_json)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    with redirect_stdout(sys.stderr) if args.report_json == "-" else nullcontext():
        code, results = _run(args, _hub_directory())
    if args.report_json and results:
        payload = json.dumps(results[0] if len(results) == 1 else results, ensure_ascii=False, indent=2)
        if destination is None:
            print(payload)
        else:
            try:
                split_publish._atomic_bytes(destination, (payload + "\n").encode("utf-8"), exclusive=True)
            except OSError as exc:
                print(f"REPORT-JSON-FAILED {exc}")
                return 2
    return code


def _hub_directory() -> Path:
    root = Path(__file__).resolve().parents[4]
    if root.parent.name == ".worktrees":
        root = root.parent.parent
    return root / "ai-sandbox" / "academic-hub"


def _report_destination(argument: str | None) -> Path | None:
    if argument in (None, "-"):
        return None
    path, forbidden = Path(argument), {"academic_notes", "chapters", ".split_runs", "processed_outputs"}
    resolved = path.resolve()
    if (path.exists() or path.is_symlink() or not resolved.parent.is_dir()
            or any(p.casefold() in forbidden for p in (*path.parts[:-1], *resolved.parts[:-1]))):
        raise ValueError(f"report destination must be a new file outside corpus output folders: {path}")
    return resolved


def find_merged_source(book_dir: str | Path, override: Path | None = None) -> split_publish.Source:
    book = Path(_resources_book_dir(str(book_dir)))
    canonical = book / f"{book.name}.rag.md"
    notes = Path(textbook_rag_md_path(str(book_dir)))
    pointer_path = book / "split_source.json"
    if pointer_path.exists():
        pointer = split_publish.read_json(pointer_path)
        if not pointer or type(pointer.get("promoted")) is not bool or not isinstance(
            pointer.get("active_source"), str
        ):
            raise ValueError(f"invalid derivative pointer: {pointer_path}")
        if not pointer["promoted"] and override is None:
            message = f"approved derivative {pointer['active_source']}; pass --source"
            if canonical.is_file() and split_publish.sha256(canonical.read_bytes()) == pointer.get(
                "superseded_canonical_sha256"
            ):
                message = "STALE-CANONICAL: " + message
            raise ValueError(message)
        if override is not None and pointer["promoted"]:
            raise ValueError(f"cannot replace a promoted pointer: {pointer_path}")
        if override is not None and override.is_file() and (
            split_publish.sha256(override.read_bytes()) == pointer.get("sha256")
            and override.resolve() != (book / pointer["active_source"]).resolve()
        ):
            raise ValueError("pass the retained active derivative or a newly pinned derivative")
    if override is not None:
        if not override.is_file():
            raise ValueError(f"--source is not a file: {override}")
        return split_publish.Source(override.resolve(), "derivative")
    if canonical.is_file():
        if notes.is_file() and notes != canonical and split_publish.sha256(
            notes.read_bytes()
        ) != split_publish.sha256(canonical.read_bytes()):
            raise ValueError(f"merged sources differ: {notes} and {canonical}")
        return split_publish.Source(canonical, "resources")
    if notes.is_file():
        return split_publish.Source(notes, "notes")
    raise FileNotFoundError(f"no merged source at {notes} or {canonical}")


def _compare_auto(book: Path, data: bytes, cuts: list[dict]) -> dict:
    text = data.decode("utf-8")
    method, result = "folio tags", identify_chapters(text)
    if not result.confident:
        pdf = _locate_source_pdf(str(book))
        if pdf:
            try:
                outline = identify_chapters_via_outline(text, PdfReader(pdf))
            except Exception as exc:
                print(f"WARNING could not compare PDF outline: {exc}")
            else:
                if outline.confident:
                    method, result = "PDF outline", outline
    template = Path(_manual_chapter_list_path(str(book)))
    if not result.confident and template.is_file():
        manual = identify_chapters_from_manual_list(text, template.read_text(encoding="utf-8"))
        if manual.confident:
            method, result = "legacy template", manual

    def normalized_title(title):
        return re.sub(r"^[0-9]+[.\s]+", "", title).strip().casefold()

    positions = {normalized_title(m.chapter.title): len(text[:m.offset].encode("utf-8")) for m in result.matches}
    differences = []
    for cut in cuts:
        offset = positions.get(normalized_title(cut["title"]))
        if offset != cut["offset"]:
            differences.append({"title": cut["title"], "tag": cut["tag"], "auto_offset": offset})
    return {"method": method, "confident": result.confident, "differing_entries": differences}


def _show_result(result: dict) -> None:
    print(f"[{result['book']}] {result['status'].upper()} via {result['method']}")
    for value in (result["source"], result["boundaries_file"]):
        if value:
            print(f"  {value}")
    if result["canonical_stale"]:
        print("  canonical_stale: true")
    for message in result["reasons"] + result["warnings"]:
        print(f"  {message}")
    for cut in result["cuts"]:
        print(f"  {cut['filename']} | {cut['declared_page']} ({cut['page_base']}) | {cut['tag']} | "
              f"{cut['offset']} (line {cut['line']}) | {cut['bytes']} | {cut['title']}")
    for name, check in result["checks"].items():
        print(f"  {'PASS' if check['ok'] else 'FAIL'} {name}: {check['detail']}")
    for diff in result.get("auto_comparison", {}).get("differing_entries", []):
        print(f"  AUTO DIFF {diff['title']}: tag {diff['tag']}, auto offset {diff['auto_offset']}")


def _verified_book(book: Path, chapters: Path, args) -> tuple[int, dict]:
    result = split_publish.build_result(book.name, "report" if args.report else "publish")
    template = book / "chapter_boundaries.txt"
    pointer_path = book / "split_source.json"
    result["canonical_stale"] = pointer_path.exists() and (
        split_publish.read_json(pointer_path) or {}
    ).get("promoted") is not True
    try:
        source = find_merged_source(book, args.source)
    except FileNotFoundError as exc:
        result.update(status="skip", reasons=[str(exc)])
        return 0, result
    except (OSError, ValueError) as exc:
        result.update(status="error", reasons=[str(exc)])
        return 2, result
    try:
        data = source.path.read_bytes()
        split_publish.describe_source(result, source, data)
        try:
            raw = template.read_bytes()
            boundaries = parse_verified_list(raw.decode("utf-8-sig"))
        except (OSError, ValueError) as exc:
            result.update(status="skip", reasons=[f"{template}: {exc}"])
            return 2, result
        result["boundaries_file"] = {
            "path": str(template), "sha256": split_publish.sha256(raw),
            "page_base": boundaries.page_base, "verified": boundaries.verified,
        }
        if boundaries.source_sha256 != result["source_sha256"]:
            raise ValueError("source-sha256 does not match the selected merged source")
        previous = sorted(p.name for p in chapters.iterdir()) if chapters.is_dir() else []
        parent = chapters.parent.parent
        book_name = chapters.parent.name
        if parent.is_dir():
            result["external_backups"] = sorted(
                str(p) for p in parent.iterdir()
                if p.name.startswith((book_name + ".backup-", book_name + ".eq-backup-"))
            )
        pointer = None
        if source.kind == "derivative":
            result["canonical_stale"] = True
            result["source"]["provenance"] = str(source.path)
        if source.kind == "derivative" and not args.report:
            source = split_publish.retain_derivative(book, source, data, boundaries.source_sha256)
            data = source.path.read_bytes()
            if split_publish.sha256(data) != boundaries.source_sha256:
                raise ValueError("retained derivative failed the source pin check")
            result["source"]["path"] = str(source.path)
            canonical = book / f"{book.name}.rag.md"
            pointer = {
                "active_source": source.path.relative_to(book).as_posix(),
                "sha256": boundaries.source_sha256, "kind": "derivative",
                "boundaries_sha256": result["boundaries_file"]["sha256"],
                "verified": boundaries.verified, "promoted": False,
                "superseded_canonical_sha256": split_publish.sha256(canonical.read_bytes())
                if canonical.is_file() else None,
            }
        files = split_publish.plan_split(data, boundaries, result, previous)
        if args.report:
            result["auto_comparison"] = _compare_auto(book, data, result["cuts"])
        if not split_publish.checks_pass(result):
            raise ValueError("split validation failed")
        if args.report:
            return 0, result
        run, outcome = split_publish.publish(book, chapters, source, files, data, result, pointer)
        split_publish.print_recovery(run, chapters, outcome)
        if outcome.outcome != "done":
            result.update(status="error", reasons=[outcome.case])
            result["publish"]["journal_state"] = split_publish.journal_state(run)
            return 2, split_publish.read_json(run / "result.json") or result
        return 0, split_publish.read_json(run / "result.json") or result
    except (OSError, ValueError) as exc:
        result.update(status="error", reasons=[str(exc)])
        return 2, result


def _selected_books(hub: Path, subdir: str | None, exact: str | None) -> list[Path]:
    if subdir:
        root = (hub / subdir / "processed_outputs").resolve()
        if not root.is_relative_to(hub):
            raise ValueError("--textbook-subdir must be inside the hub")
        roots = [Path(_resources_book_dir(str(root)))]
    else:
        roots = [p for p in (hub / "academic_resources").rglob("processed_outputs")
                 if not any(part.startswith(".") for part in p.relative_to(hub).parts)]
    books = {}
    for root in roots:
        notes = Path(to_notes_root(str(root))) if "academic_resources" in root.parts else root
        for parent in (root, notes):
            if not parent.is_dir():
                continue
            for path in sorted(parent.iterdir()):
                if not path.is_dir() or path.is_symlink() or path.name.startswith("."):
                    continue
                if exact is None or unicodedata.normalize("NFC", path.name) == unicodedata.normalize("NFC", exact):
                    books[root / path.name] = None
    return list(books)


def _run(args, hub: Path) -> tuple[int, list[dict]]:
    results = []
    if args.report:
        print("Read-only snapshot")
    lease = nullcontext() if args.report or args.audit_index else corpus_write_lock(
        [hub, hub / "academic_notes"], "textbook split",
    )
    try:
        with lease:
            books = _selected_books(hub, args.textbook_subdir, args.book)
            if args.book and len(books) != 1:
                label = "AUDIT-UNAVAILABLE" if args.audit_index else "REFUSED"
                print(f"{label} exact book selector matched {len(books)} folders: {args.book}")
                return (3 if args.audit_index else 2), results
            if not books:
                print("No textbook folders found.")
                return 1, results
            status, client = 0, None
            for book in books:
                notes = Path(to_notes_root(str(book))) if "academic_resources" in book.parts else book
                chapters = notes / "chapters"
                if args.audit_index:
                    return _audit_index(hub, book, chapters), results
                if args.abandon_run:
                    return split_publish.abandon_run(book / ".split_runs" / args.abandon_run, chapters), results
                runs = split_publish.unfinished_runs(book)
                if args.report:
                    for run in runs:
                        print(f"UNFINISHED RUN {run.name} state {split_publish.journal_state(run)}; run recovery")
                elif runs:
                    if args.boundaries == "verified" and len(runs) == 1 and not args.init_template:
                        outcome = split_publish.recover(runs[0], chapters)
                        split_publish.print_recovery(runs[0], chapters, outcome)
                        result = split_publish.read_json(runs[0] / "result.json")
                        return outcome.code, [result] if result else []
                    print(f"[{book.name}] REFUSED unfinished run(s): {', '.join(r.name for r in runs)}")
                    status = 2
                    continue
                template = book / "chapter_boundaries.txt"
                if args.boundaries == "verified":
                    if args.init_template:
                        book.mkdir(parents=True, exist_ok=True)
                        try:
                            with template.open("x", encoding="utf-8", newline="\n") as handle:
                                handle.write(generate_verified_template(book.name))
                            print(f"Created {template}")
                        except FileExistsError:
                            print(f"Kept existing {template}")
                        continue
                    code, result = _verified_book(book, chapters, args)
                    _show_result(result)
                    results.append(result)
                    status = max(status, code)
                    continue
                if args.report and template.exists():
                    print("WARNING verified list present but not selected")
                if not args.report and (book / "split_source.json").exists():
                    print(f"[{book.name}] REFUSED derivative pointer present")
                    status = 2
                    continue
                merged = Path(textbook_rag_md_path(str(book)))
                if not merged.is_file():
                    if args.book or (book / f"{book.name}.rag.md").is_file():
                        reason = "no notes-side .rag.md; use --boundaries verified for relocated books"
                        print(f"[{book.name}] SKIP -- {reason}")
                        if args.report_json:
                            result = split_publish.build_result(book.name, "report")
                            result.update(status="skip", method="auto", reasons=[reason])
                            results.append(result)
                    continue
                if args.init_template:
                    report = split_book(str(book), dry_run=True)
                    print(ensure_chapter_template(str(book)) if "SKIP" in report else f"{report} -- template not needed")
                    continue
                if args.allow_gemini_repair and not args.report and client is None:
                    from core.env.gemini_utils import get_gemini_client, load_dotenv_override
                    load_dotenv_override()
                    client = get_gemini_client("PAID_GEMINI_KEY" if args.use_paid_key else "GEMINI_API_KEY")
                    if client is None:
                        return 1, results
                report = split_book(str(book), dry_run=args.report,
                                    gemini_client=client, gemini_model=args.gemini_model)
                print(report)
                if args.report_json:
                    result = split_publish.build_result(book.name, "report")
                    result.update(status="skip" if "SKIP" in report else "ok", method="auto", reasons=[report])
                    split_publish.describe_source(result, split_publish.Source(merged, "notes"), merged.read_bytes())
                    results.append(result)
            return status, results
    except (CorpusWriteLockError, OSError, ValueError) as exc:
        print(f"{'AUDIT-UNAVAILABLE ' if args.audit_index else ''}{exc}")
        return (3 if args.audit_index else 2), results


def _audit_index(hub: Path, book: Path, chapters: Path) -> int:
    from core.indexer.index_card import content_hash_matches, list_courses, load_shard
    from core.indexer.markdown_sources import classify_markdown

    try:
        relative = chapters.relative_to(hub)
        prefix, course = relative.as_posix() + "/", relative.parts[1]
        runs = sorted((r for r in (book / ".split_runs").iterdir() if r.is_dir()
                       and split_publish.journal_state(r) not in {"aborted", "swapping"}), reverse=True)
        result = split_publish.read_json(runs[0] / "result.json") if runs else None
        removed = result.get("removed") if result else None
        if not isinstance(removed, list) or any(
            not isinstance(name, str) or not re.fullmatch(r"[^\\/]+\.rag\.md", name) for name in removed
        ):
            raise ValueError("missing or invalid result.json removed list")
        root = str(hub)
        if course not in list_courses(root):
            raise ValueError(f"course shard not listed: {course}")
        cards = load_shard(root, course)
        if not isinstance(cards, list) or course not in list_courses(root):
            raise ValueError(f"course shard unavailable: {course}")
        removed_paths = {prefix + name for name in removed}
        stale, changed = [], set()
        for card in cards:
            matches = set()
            for field in ("path", "rag_md_path"):
                path = card.get(field)
                if not isinstance(path, str) or not path.startswith(prefix):
                    continue
                target = hub / path
                if not target.resolve().is_relative_to(chapters.resolve()):
                    continue
                if path in removed_paths or not target.is_file():
                    matches.add(path)
                elif card.get("content_hash") and not content_hash_matches(str(target), card["content_hash"]):
                    changed.add(path)
            if matches:
                stale.append(matches)
        rows = classify_markdown(root, course)
        backups = sum(row["classification"] == "unknown_origin" and any(
            re.search(r"\.(?:eq-)?backup-", part) for part in row["path"].split("/")
        ) for row in rows)
    except Exception as exc:
        print(f"AUDIT-UNAVAILABLE {exc}")
        return 3
    print(f"STALE-CARDS {len(stale)}")
    for paths in stale:
        for path in sorted(paths):
            print(f"  {path}")
    for path in sorted(changed):
        print(f"CONTENT-CHANGED {path}")
    print(f"UNKNOWN-ORIGIN-BACKUPS {backups}")
    return 2 if stale else 0


if __name__ == "__main__":
    sys.exit(main())
