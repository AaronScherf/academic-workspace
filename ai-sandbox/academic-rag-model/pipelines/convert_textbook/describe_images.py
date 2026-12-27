#!/usr/bin/env python3
"""
describe_images.py
Runs locally (no GCP VM needed) against textbooks already converted by
convert_textbook.py. For each image in a book's markdown, asks a Gemini
model whether the image is meaningful academic content worth describing
(skipping decorative/non-informational images), and writes a derived
"<book>.rag.md" file with descriptions inserted directly beneath each
kept image's link -- the original "<book>.md" is never modified. The
.rag.md is written to the mirrored academic_notes/ path (see
common/academic_hub_paths.py's textbook_rag_md_path) so it syncs to the
tablet; every other book artifact stays in academic_resources/.

Before that, each book also goes through reconcile_book_naming(): a free,
local, no-LLM pass that re-derives the book's author_title_year folder name
from what's already recorded in metadata.json plus a fresh filename-based
guess, and renames the folder in place if a better name is now available --
fixing books stuck named e.g. "UnknownAuthor_SomeTitle_0000" from before
convert_textbook.py had a filename-based fallback tier.

Everything except the actual Gemini network call and the CLI driver is
pure-Python and independently unit-tested (test_describe_images.py) --
no torch/marker/pypdf dependency, matching chapter_index.py/page_markers.py.

AGENT COORDINATION: Do not start this corpus writer independently or
concurrently when acting on a corpus-health finding. Its apply adapter is
not implemented yet; until then, run only when explicitly directed and
after confirming no other writer is touching the same book/output targets.
Once apply support exists, route finding-driven runs through that
orchestrator.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import re
import sys
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

from core.env.short_names import book_sidecar_path
from core.env.academic_hub_paths import textbook_rag_md_path
from core.env.corpus_write_lock import CorpusWriteLockError, corpus_write_lock
from core.env.gemini_utils import (
    call_with_retries,
    get_gemini_client,
    load_dotenv_override,
    load_json_cache,
    save_json_cache,
)
from core.indexer.chunk_index import IMAGE_DESCRIPTION_END
from core.indexer.index_card import set_rag_md_path, update_card_paths
from pipelines.convert_textbook.bib_info import derive_folder_name, extract_bibliographic_info_from_filename, merge_bibliographic_info

# pg_<page>_: Marker's images. fig_p<page>_: figures recover_figures cropped from the PDF, with alt text.
_IMAGE_REF_RE = re.compile(r"!\[[^\]\n]*\]\(((?:pg_|fig_p)(\d+)_[^)]+)\)")
_TAG_ONLY_RE = re.compile(r"^(?:\s*<!--.*?-->\s*)+$")
_HEADING_RE = re.compile(r"^#{1,6}\s+(.+?)\s*$", re.MULTILINE)


@dataclass
class ImageRef:
    filename: str
    physical_page: int
    start: int
    end: int


# pg_<s>__page_<k>_...: page k of the chunk that starts at page s (s counted from 1, k from 0).
# pg_<p>_<name> and fig_p<p>_<label>: page p counted from 1.
_IMAGE_PAGE_RE = re.compile(r"^(?:pg_|fig_p)(\d+)_(?:_page_(\d+)_)?")


def _image_page(filename: str) -> int:
    """The image's page, numbered as the <!-- page N --> markers are (from 0)."""
    m = _IMAGE_PAGE_RE.match(filename)
    return int(m.group(1)) - 1 + int(m.group(2) or 0)


def find_image_references(text: str) -> list[ImageRef]:
    """
    Locates every image link Marker's output produces after the
    remap_image_links fix (convert_textbook.py) -- "![](pg_{page}_...)".
    Links without that prefix (e.g. output converted before the fix
    shipped) can't be page-attributed and are skipped rather than
    crashing the parser.
    """
    refs = []
    for m in _IMAGE_REF_RE.finditer(text):
        refs.append(ImageRef(
            filename=m.group(1),
            physical_page=_image_page(m.group(1)),
            start=m.start(),
            end=m.end(),
        ))
    return refs


def filter_front_matter(refs: list[ImageRef], first_body_page: int | None) -> list[ImageRef]:
    """
    Drops images before the book's first body page (cover art, publisher
    logos, title-page decoration) -- a free filter, no LLM call needed. None
    means "keep everything, let the per-image LLM call judge instead."
    """
    if first_body_page is None:
        return list(refs)
    return [r for r in refs if r.physical_page >= first_body_page]


def _paragraphs(text: str) -> list[str]:
    blocks = re.split(r"\n\s*\n", text)
    return [b.strip() for b in blocks if b.strip() and not _TAG_ONLY_RE.match(b.strip())]


def extract_paragraph_context(
    text: str, ref: ImageRef, paragraphs_before: int = 1, paragraphs_after: int = 1
) -> tuple[str, str]:
    """
    Grabs the prose paragraph(s) immediately surrounding an image
    reference, skipping over <!-- page/folio --> tag lines so they don't
    get treated as prose context.
    """
    before_paragraphs = _paragraphs(text[:ref.start])
    after_paragraphs = _paragraphs(text[ref.end:])
    before = "\n\n".join(before_paragraphs[-paragraphs_before:]) if paragraphs_before > 0 else ""
    after = "\n\n".join(after_paragraphs[:paragraphs_after]) if paragraphs_after > 0 else ""
    return before, after


def nearest_preceding_heading(text: str, position: int) -> str | None:
    """Cheap chapter/section-name hint for the prompt: the nearest # heading above the image."""
    heading = None
    for m in _HEADING_RE.finditer(text, 0, position):
        heading = m.group(1).strip()
    return heading


def build_description_prompt(context_before: str, context_after: str, heading: str | None) -> str:
    heading_line = f"Chapter/section: {heading}\n\n" if heading else ""
    context_block = ""
    if context_before:
        context_block += f"Text immediately before the image:\n{context_before}\n\n"
    if context_after:
        context_block += f"Text immediately after the image:\n{context_after}\n\n"
    return (
        "You are helping convert a textbook into a study-friendly RAG-ready markdown file. "
        "An image extracted from the book is attached. Decide whether it is meaningful "
        "academic content -- a diagram, chart, plot, graph, geometric figure, table, or "
        "photo relevant to the surrounding material -- that a student would benefit from "
        "having described in text form. Decorative content (stock photos, publisher logos, "
        "cover art, blank or near-blank scan artifacts, ornamental borders) should be "
        "skipped.\n\n"
        f"{heading_line}{context_block}"
        "Respond with ONLY a JSON object with exactly these keys: "
        '"skip" (boolean) and "description" (a string; empty if skip is true, otherwise a '
        "clear, self-contained plain-text description of the image's content -- accurate "
        "enough that a reader who cannot see the image understands what it shows).\n"
    )


# A model that writes LaTeX into JSON with a single backslash has "\bar", "\frac", "\theta" or
# "\rho" decoded as a control character followed by the rest of the command.
_LOST_ESCAPES = (
    (re.compile("\x08(?=[a-zA-Z])"), r"\\b"),
    (re.compile("\x0c(?=[a-zA-Z])"), r"\\f"),
    (re.compile("\t(?=(?:ext|heta|au|imes|ilde)(?![a-zA-Z]))"), r"\\t"),
    (re.compile("\r(?=(?:ho|ight)(?![a-zA-Z]))"), r"\\r"),
)


def parse_description_response(response_text: str) -> dict:
    default = {"skip": True, "description": ""}
    try:
        parsed = json.loads(response_text)
    except (json.JSONDecodeError, TypeError):
        return default
    if not isinstance(parsed, dict):
        return default
    skip = parsed.get("skip")
    description = parsed.get("description")
    if not isinstance(skip, bool) or not isinstance(description, str):
        return default
    for pattern, replacement in _LOST_ESCAPES:
        description = pattern.sub(replacement, description)
    return {"skip": skip, "description": description}


def load_first_body_page(book_dir: str) -> int | None:
    """
    The first page that is not front matter, numbered as the <!-- page N -->
    markers are (from 0). run_config.json's `first_body_page` is a checked
    value and wins. Without it the start of the second conversion chunk is
    used; that is often just the converter's page cap, so it can be too late.
    None (no run_config, or a single chunk) keeps every page.
    """
    run_config_path = os.path.join(book_dir, "run_config.json")
    if not os.path.exists(run_config_path):
        return None
    try:
        with open(run_config_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("first_body_page") is not None:
            return int(data["first_body_page"])
        boundaries = data.get("boundaries") or []
        if len(boundaries) > 1:
            return int(boundaries[0][1])
    except (json.JSONDecodeError, OSError, ValueError, TypeError, IndexError):
        pass
    return None


def build_rag_markdown(text: str, results: dict) -> str:
    """
    Builds the derived .rag.md text: a description blockquote is
    inserted directly beneath each described image's link; skipped or
    not-yet-processed images are left completely untouched. Strictly
    additive -- never edits or removes anything from the source text.
    """
    refs = find_image_references(text)
    for ref in sorted(refs, key=lambda r: r.start, reverse=True):
        result = results.get(ref.filename)
        if not result or result.get("skip", True):
            continue
        description = result.get("description", "")
        if not description:
            continue
        lines = f"**Image description:** {description.strip()}".splitlines()
        quoted = "\n".join(f"> {line}" if line.strip() else ">" for line in lines)
        insertion = f"\n\n{quoted}\n{IMAGE_DESCRIPTION_END}"
        text = text[:ref.end] + insertion + text[ref.end:]
    return text


def discover_book_dirs(processed_outputs_dir: str, book_filter: str | None = None) -> list[str]:
    if not os.path.isdir(processed_outputs_dir):
        return []
    dirs = []
    for name in sorted(os.listdir(processed_outputs_dir)):
        full = os.path.join(processed_outputs_dir, name)
        if os.path.isdir(full) and os.path.exists(os.path.join(full, f"{name}.md")):
            if book_filter is None or name == book_filter:
                dirs.append(full)
    return dirs


def describe_image_via_gemini(client, model: str, image_path: str, prompt: str) -> dict:
    """Only function in this module that touches the network -- not unit-tested locally."""
    from google.genai import types

    mime_type = mimetypes.guess_type(image_path)[0] or "image/jpeg"
    with open(image_path, "rb") as f:
        image_bytes = f.read()

    response = client.models.generate_content(
        model=model,
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            prompt,
        ],
        config={
            "response_mime_type": "application/json",
            "temperature": 0,
            "thinking_config": {"thinking_level": "minimal"},
        },
    )
    return parse_description_response(response.text)


def reconcile_book_naming(book_dir: str, academic_hub_root: str, dry_run: bool = False) -> str:
    """
    Re-derives this book's author_title_year folder name using the same
    rule convert_textbook.py applies at conversion time (derive_folder_name,
    textbook/bib_info.py), but with one more chance to fill gaps: rerunning
    extract_bibliographic_info_from_filename() against the source PDF's own
    recorded path -- a tier that didn't exist yet when older books were
    converted, so some are still stuck named e.g. "UnknownAuthor_..._0000"
    even though their source filename had the missing author/year in it all
    along.

    Never touches actual content -- title/author/year are read from what's
    already recorded in metadata.json, nothing is re-extracted from the PDF
    or re-billed to an LLM. When the re-derived name differs from the
    current one, renames the folder and every "<old_name>*" file inside it
    (.md, .rag.md, image_descriptions.json, metadata.json), and repoints
    the book's index card (path, and rag_md_path if already set) at the new
    location via file_id. Returns the (possibly renamed) book directory, so
    the caller keeps operating on the right path for the rest of this run.
    """
    folder_name = os.path.basename(book_dir)
    metadata_path = book_sidecar_path(book_dir, "metadata")
    try:
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
    except (OSError, json.JSONDecodeError) as err:
        print(f"WARNING: [{folder_name}] could not read {metadata_path} ({err}); skipping naming reconciliation.")
        return book_dir

    source_info = metadata.get("source_pdf_document_info") or {"title": "", "author": "", "year": ""}
    markdown_info = metadata.get("markdown_parsed_info") or {"title": "", "author": "", "year": ""}
    # source_pdf_filename is the real source filename, unconditionally --
    # source_pdf_path (older field, still used below for the "no filename
    # tier match at all" whole-name fallback) is, for a book converted from
    # a gs:// input, actually the *local temp download's* path, not the real
    # filename (see convert_textbook.py's own comment where it's written).
    # Confirmed live: reading source_pdf_path here extracted "temp" (from
    # "temp_gcs_input_...") as a book's "author". A book converted before
    # source_pdf_filename existed falls back to source_pdf_path, same
    # (mis)behavior as before this fix for those older conversions only.
    naming_source = metadata.get("source_pdf_filename") or metadata.get("source_pdf_path") or folder_name

    bib_info = merge_bibliographic_info(source_info, markdown_info)
    filename_info = extract_bibliographic_info_from_filename(naming_source)
    bib_info = merge_bibliographic_info(bib_info, filename_info)

    ideal_name = derive_folder_name(bib_info, naming_source)
    if ideal_name == folder_name:
        return book_dir

    print(f"[{folder_name}] best-guess name is now '{ideal_name}' -- "
          f"{'would rename (dry run)' if dry_run else 'renaming'}.")
    if dry_run:
        return book_dir

    parent_dir = os.path.dirname(book_dir)
    new_dir = os.path.join(parent_dir, ideal_name)
    if os.path.exists(new_dir):
        print(f"WARNING: [{folder_name}] target folder '{ideal_name}' already exists -- "
              f"skipping rename to avoid clobbering it.")
        return book_dir

    old_rag_path = textbook_rag_md_path(book_dir)

    # Rename every "<old_name>*" file inside before the folder itself, so
    # nothing inside is left pointing at a name that no longer exists.
    for entry in os.listdir(book_dir):
        if entry.startswith(folder_name):
            new_entry = ideal_name + entry[len(folder_name):]
            os.rename(os.path.join(book_dir, entry), os.path.join(book_dir, new_entry))
    os.rename(book_dir, new_dir)

    # A book under academic_resources/ keeps its .rag.md in the mirrored
    # academic_notes/ folder instead, which the loop above never touched.
    new_rag_path = textbook_rag_md_path(new_dir)
    if os.path.dirname(old_rag_path) != book_dir and os.path.exists(old_rag_path):
        os.makedirs(os.path.dirname(new_rag_path), exist_ok=True)
        os.rename(old_rag_path, new_rag_path)
        try:
            os.rmdir(os.path.dirname(old_rag_path))
        except OSError:
            pass  # something else still lives there -- leave it

    # Keep metadata.json's own recorded rag_md_path in sync with the
    # renamed .rag.md file, same as link_rag_md() does when it's first set.
    new_rag_md_rel = None
    if metadata.get("rag_md_path"):
        new_rag_md_rel = os.path.relpath(new_rag_path, academic_hub_root).replace(os.sep, "/")
        metadata["rag_md_path"] = new_rag_md_rel
        with open(book_sidecar_path(new_dir, "metadata"), "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=4, ensure_ascii=False)

    file_id = metadata.get("source_pdf_file_id")
    if not file_id:
        print(f"WARNING: [{folder_name}] no source_pdf_file_id in metadata (converted before "
              f"this field existed) -- renamed on disk, but its index card (if any) won't be "
              f"repointed automatically.")
        return new_dir

    new_md_rel = os.path.relpath(os.path.join(new_dir, f"{ideal_name}.md"), academic_hub_root).replace(os.sep, "/")
    found = update_card_paths(academic_hub_root, file_id, new_md_rel, new_rag_md_rel)
    if not found:
        print(f"WARNING: [{folder_name}] no index card found for file_id {file_id} yet -- "
              f"renamed on disk regardless; rerun `python index_search.py rebuild` later to pick it up.")

    return new_dir


def link_rag_md(book_dir: str, folder_name: str, rag_path: str, academic_hub_root: str) -> bool:
    """Called by process_book() right after it writes .rag.md. Records the
    linkage in metadata.json unconditionally (independent of whether a
    matching index card exists yet), and updates the card's rag_md_path
    when one does. Never raises -- a linkage failure must not affect the
    .rag.md file this runs after, or abort process_book()'s caller's loop
    over the rest of the books being processed."""
    metadata_path = book_sidecar_path(book_dir, "metadata")
    try:
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
    except (OSError, json.JSONDecodeError) as err:
        print(f"WARNING: [{folder_name}] could not read {metadata_path} ({err}); "
              f"skipping .rag.md linkage.")
        return False

    file_id = metadata.get("source_pdf_file_id")
    if not file_id:
        print(f"WARNING: [{folder_name}] no source_pdf_file_id in {metadata_path} "
              f"(converted before this field existed) -- skipping .rag.md linkage. "
              f"Re-run convert_textbook.py on its PDF, or add the field by hand, "
              f"then rerun describe_images.py.")
        return False

    rel_rag_path = os.path.relpath(rag_path, academic_hub_root).replace(os.sep, "/")
    metadata["rag_md_path"] = rel_rag_path
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4, ensure_ascii=False)

    found = set_rag_md_path(academic_hub_root, file_id, rel_rag_path)
    if not found:
        print(f"WARNING: [{folder_name}] no index card found for file_id {file_id} yet -- "
              f"metadata.json's rag_md_path is recorded regardless; rerun "
              f"`python index_search.py rebuild` later to pick it up.")
    return found


def process_book(
    book_dir: str,
    client,
    model: str,
    academic_hub_root: str,
    paragraphs_before: int = 1,
    paragraphs_after: int = 1,
    dry_run: bool = False,
) -> None:
    folder_name = os.path.basename(book_dir)
    md_path = os.path.join(book_dir, f"{folder_name}.md")
    images_dir = os.path.join(book_dir, "images")
    cache_path = book_sidecar_path(book_dir, "image_descriptions")
    # The .rag.md goes to the mirrored academic_notes/ path (tablet-synced);
    # the raw .md, images/, and JSON sidecars stay in academic_resources/.
    rag_path = textbook_rag_md_path(book_dir)

    with open(md_path, "r", encoding="utf-8") as f:
        text = f.read()

    first_body_page = load_first_body_page(book_dir)
    refs = filter_front_matter(find_image_references(text), first_body_page)

    print(f"[{folder_name}] {len(refs)} candidate image(s) past front matter "
          f"(first_body_page={first_body_page}).")

    cache = load_json_cache(cache_path)

    if dry_run:
        for ref in refs:
            status = "cached" if ref.filename in cache else "would call Gemini"
            print(f"  page {ref.physical_page}: {ref.filename} ({status})")
        return

    for i, ref in enumerate(refs, 1):
        if ref.filename in cache:
            continue

        image_path = os.path.join(images_dir, ref.filename)
        if not os.path.exists(image_path):
            print(f"  WARNING: {ref.filename} referenced in markdown but missing from images/; skipping.")
            cache[ref.filename] = {"skip": True, "description": ""}
            save_json_cache(cache_path, cache)
            continue

        before, after = extract_paragraph_context(text, ref, paragraphs_before, paragraphs_after)
        heading = nearest_preceding_heading(text, ref.start)
        prompt = build_description_prompt(before, after, heading)

        try:
            result = call_with_retries(
                lambda: describe_image_via_gemini(client, model, image_path, prompt)
            )
        except Exception as err:
            print(f"  WARNING: giving up on {ref.filename} after retries ({err}); leaving unprocessed for a future rerun.")
            continue

        cache[ref.filename] = result
        save_json_cache(cache_path, cache)
        tag = "described" if not result["skip"] else "skipped (decorative)"
        print(f"  [{i}/{len(refs)}] page {ref.physical_page}: {ref.filename} -- {tag}")

    rag_text = build_rag_markdown(text, cache)
    os.makedirs(os.path.dirname(rag_path), exist_ok=True)
    with open(rag_path, "w", encoding="utf-8") as f:
        f.write(rag_text)
    print(f"[{folder_name}] wrote {rag_path}")

    link_rag_md(book_dir, folder_name, rag_path, academic_hub_root)


def main():
    parser = argparse.ArgumentParser(
        description="Describe images in already-converted textbook markdown for RAG use. "
                    "Runs locally -- no GCP VM needed."
    )
    parser.add_argument(
        "--textbook-subdir", required=True,
        help="Path, relative to the academic-hub/ folder next to this project, "
             "containing processed_outputs/ (same value as gcp_instructions.md Step 0.2).",
    )
    parser.add_argument("--book", default=None, help="Only process this one book folder name (default: every book found).")
    parser.add_argument("--model", default="gemini-3.6-flash")
    parser.add_argument("--context-paragraphs-before", type=int, default=1)
    parser.add_argument("--context-paragraphs-after", type=int, default=1)
    parser.add_argument(
        "--dry-run", action="store_true",
        help="List which images would be processed (and which are already cached) without calling the API.",
    )
    parser.add_argument(
        "--keep-names", action="store_true",
        help="Don't rename book folders to the re-derived name first (use for folders whose names were set by hand).",
    )
    parser.add_argument(
        "--use-paid-key", action="store_true",
        help="Use PAID_GEMINI_KEY from ai-sandbox/.env instead of GEMINI_API_KEY -- same flag as "
             "notes/route_notes_transcribe.py, for when GEMINI_API_KEY is a low-quota free-tier key.",
    )
    args = parser.parse_args()

    load_dotenv_override()

    academic_hub_dir = Path(__file__).resolve().parent.parent.parent.parent / "academic-hub"
    processed_outputs_dir = academic_hub_dir / args.textbook_subdir / "processed_outputs"
    book_dirs = discover_book_dirs(str(processed_outputs_dir), args.book)
    if not book_dirs:
        print(f"No book folders with a matching .md file found under {processed_outputs_dir}.")
        sys.exit(1)

    client = None
    if not args.dry_run:
        client = get_gemini_client("PAID_GEMINI_KEY" if args.use_paid_key else "GEMINI_API_KEY")
        if client is None:
            sys.exit(1)

    lease = nullcontext() if args.dry_run else corpus_write_lock(
        [academic_hub_dir, academic_hub_dir / "academic_notes"], "textbook image description",
    )
    try:
        with lease:
            for book_dir in book_dirs:
                if not args.keep_names:
                    book_dir = reconcile_book_naming(book_dir, str(academic_hub_dir), dry_run=args.dry_run)
                process_book(
                    book_dir, client, args.model, str(academic_hub_dir),
                    args.context_paragraphs_before, args.context_paragraphs_after,
                    dry_run=args.dry_run,
                )
    except CorpusWriteLockError as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
