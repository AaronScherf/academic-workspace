"""
pipeline.py
CLI entry point + orchestration for audio_generator: discover source .md
files for a course -> skip ones already up to date -> clean -> synthesize ->
write the sibling .mp3 -> update state. Spec:
docs/superpowers/specs/2026-09-06-audio-generator-design.md.

Run as a module from academic-rag-model/:
    python -m audio_generator.pipeline --course math-camp
    python -m audio_generator.pipeline --course math-camp --content-type textbook --engine kokoro
    python -m audio_generator.pipeline --course math-camp --dry-run
"""
from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import os
from pathlib import Path
import shutil

from audio_generator.cleaner import clean_markdown_for_speech
from audio_generator.discovery import CONTENT_TYPES, discover_source_files
from audio_generator.engine import ENGINES, synthesize_speech
from audio_generator.narrate import narrate_for_speech
from audio_generator.sections import (
    AUDIOGEN_SECTIONS_CHARS_PER_MINUTE,
    group_sections_into_episodes,
    narrate_sections,
    split_into_sections,
)
from audio_generator.state import (
    chapter_state_key,
    compute_content_hash,
    legacy_content_hash,
    upgrade_legacy_entry,
    episode_state_key,
    load_state,
    needs_regeneration,
    save_state,
)
from audio_generator.textbook_chapters import split_into_chapters

DEFAULT_ACADEMIC_HUB_ROOT = "../academic-hub"

# TTS synthesis is CPU-bound (unlike narration's network-bound API calls),
# so this defaults much lower than AUDIOGEN_NARRATE_MAX_WORKERS -- more
# threads than spare CPU cores would just add contention, not speed.
AUDIOGEN_SECTIONS_SYNTH_MAX_WORKERS = int(os.environ.get("AUDIOGEN_SECTIONS_SYNTH_MAX_WORKERS", "3"))


def _narrated_md_path(abs_md_path: str) -> str:
    base, _ext = os.path.splitext(abs_md_path)
    return f"{base}.narrated.md"


def _write_index_manifest(base: str, episodes: list) -> None:
    """Writes <base>__index.md, a plain-text manifest mapping each part to
    the section titles it contains and its estimated duration (spec §3.2)
    -- a listening aid, not audio metadata (embedding real MP3 chapter
    markers via ID3 tags was considered and deferred as unnecessary
    complexity for v1)."""
    lines = ["# Episode index", ""]
    for i, episode in enumerate(episodes, start=1):
        minutes = len(episode.text) / AUDIOGEN_SECTIONS_CHARS_PER_MINUTE
        titles = ", ".join(episode.section_titles) if episode.section_titles else "(untitled)"
        lines.append(f"- Part {i:02d} (~{minutes:.0f} min): {titles}")
    with open(f"{base}__index.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _synthesize_episode(md_base: str, mp3_base: str, i: int, episode, engine: str) -> dict:
    """Runs in a worker thread (spec §3.2) -- returns a plain outcome
    dict rather than mutating summary/state directly, so those shared
    dicts are only ever written back on the main thread after every
    future completes. Two threads racing to do `summary["generated"] += 1`
    concurrently is a real lost-update risk (read-modify-write, not
    atomic) that this sidesteps entirely rather than needing a lock.

    md_base and mp3_base (2026-09-22) are deliberately separate: the .mp3
    is heavy derived audio and lives under the mirrored academic_resources/
    path (mp3_base), while its .narrated.md sibling is light text and
    stays under academic_notes/ (md_base) -- see discovery.py's own
    docstring for why. synthesize_speech() creates mp3_base's parent
    directory itself if it doesn't exist yet."""
    if not episode.text:
        return {"i": i, "status": "skipped_empty"}
    abs_mp3_path = f"{mp3_base}__part{i:02d}.mp3"
    try:
        synthesize_speech(episode.text, abs_mp3_path, engine=engine)
    except Exception as err:
        return {"i": i, "status": "failed", "error": err}
    with open(f"{md_base}__part{i:02d}.narrated.md", "w", encoding="utf-8") as f:
        f.write(episode.text)
    return {"i": i, "status": "generated"}


def _run_notes_source(source, state: dict, engine: str, summary: dict) -> None:
    """Episode-aware path for notes sources (spec §3.2): splits the raw
    .md at every header level, narrates/cleans each section via one
    shared concurrent dispatch (narrate_sections()), groups sections into
    10-20 minute episodes, then synthesizes each episode's MP3
    concurrently too (AUDIOGEN_SECTIONS_SYNTH_MAX_WORKERS threads) --
    TTS is independent per episode, same reasoning as narration's own
    concurrency. Idempotency is tracked per-episode but still hashed on
    the whole source file (a deliberate simplification -- spec §3.2/§9)."""
    current_hash = compute_content_hash(source.abs_md_path)
    legacy_hash = legacy_content_hash(source.abs_md_path)
    with open(source.abs_md_path, "r", encoding="utf-8") as f:
        md_text = f.read()

    sections = split_into_sections(md_text)
    narrated_sections = narrate_sections(sections)
    episodes = group_sections_into_episodes(narrated_sections)

    # md_base (light: .narrated.md, __index.md) and mp3_base (heavy audio)
    # are deliberately separate paths -- see _synthesize_episode's own
    # docstring. source.abs_mp3_path is already the mirrored
    # academic_resources/ location (discovery.py), so mp3_base is derived
    # from it, not from source.abs_md_path.
    md_base, _ext = os.path.splitext(source.abs_md_path)
    mp3_base, _ext = os.path.splitext(source.abs_mp3_path)

    to_synthesize = []
    for i, episode in enumerate(episodes, start=1):
        key = episode_state_key(source.rel_md_path, i)
        abs_mp3_path = f"{mp3_base}__part{i:02d}.mp3"
        episode_source = dataclasses.replace(source, rel_md_path=key, abs_mp3_path=abs_mp3_path)
        if not needs_regeneration(state, episode_source, current_hash, legacy_hash):
            upgrade_legacy_entry(state, episode_source, current_hash, legacy_hash)
            summary["skipped_unchanged"] += 1
            continue
        to_synthesize.append((i, episode))

    if to_synthesize:
        with concurrent.futures.ThreadPoolExecutor(max_workers=AUDIOGEN_SECTIONS_SYNTH_MAX_WORKERS) as executor:
            futures = [
                executor.submit(_synthesize_episode, md_base, mp3_base, i, episode, engine)
                for i, episode in to_synthesize
            ]
            for future in concurrent.futures.as_completed(futures):
                result = future.result()
                i = result["i"]
                key = episode_state_key(source.rel_md_path, i)
                if result["status"] == "skipped_empty":
                    summary["skipped_empty"] += 1
                elif result["status"] == "failed":
                    print(f"WARNING: failed to synthesize {key}: {result['error']}")
                    summary["failed"] += 1
                else:
                    state[key] = current_hash
                    summary["generated"] += 1

    _write_index_manifest(md_base, episodes)


def _run_textbook_source_single(source, state: dict, engine: str, summary: dict, current_hash: str, md_text: str, legacy_hash: str | None = None) -> None:
    """The original one-file-one-MP3 path -- used whenever
    textbook_chapters.split_into_chapters() can't confidently resolve at
    least two chapter boundaries for this book (no parseable TOC, or no
    folio tags anywhere in its converted markdown, e.g. because its
    conversion run never found a confident folio offset)."""
    if not needs_regeneration(state, source, current_hash, legacy_hash):
        upgrade_legacy_entry(state, source, current_hash, legacy_hash)
        summary["skipped_unchanged"] += 1
        return

    narrated_md = narrate_for_speech(md_text)
    text = clean_markdown_for_speech(narrated_md)
    if not text:
        print(f"WARNING: {source.rel_md_path} has no speakable text after cleaning -- skipping.")
        summary["skipped_empty"] += 1
        return

    try:
        synthesize_speech(text, source.abs_mp3_path, engine=engine)
    except Exception as err:
        print(f"WARNING: failed to synthesize {source.rel_md_path}: {err}")
        summary["failed"] += 1
        return

    with open(_narrated_md_path(source.abs_md_path), "w", encoding="utf-8") as f:
        f.write(text)

    state[source.rel_md_path] = current_hash
    summary["generated"] += 1


def _run_textbook_source_chapters(source, state: dict, engine: str, summary: dict, current_hash: str, chapters: list, legacy_hash: str | None = None) -> None:
    """Chapter-aware textbook path (TODO-0057): one MP3/.narrated.md per
    resolved chapter (`<name>__chNN.mp3`, mirroring notes' `__partNN`
    naming but with a distinct infix so the two content types' outputs
    are never visually confusable). Each chapter is narrated/cleaned
    independently via the same narrate_for_speech()/
    clean_markdown_for_speech() calls the single-file path already used
    -- deliberately not reusing sections.py's multi-section concurrent
    dispatch, which is notes-specific (spec §3.2) and out of scope here.
    Idempotency is tracked per-chapter but still hashed on the whole
    source file (chapter_state_key), the same deliberate simplification
    episode_state_key already documents for notes."""
    md_base, _ext = os.path.splitext(source.abs_md_path)
    mp3_base, _ext = os.path.splitext(source.abs_mp3_path)

    for chapter in chapters:
        key = chapter_state_key(source.rel_md_path, chapter.index)
        abs_mp3_path = f"{mp3_base}__ch{chapter.index:02d}.mp3"
        chapter_source = dataclasses.replace(source, rel_md_path=key, abs_mp3_path=abs_mp3_path)
        if not needs_regeneration(state, chapter_source, current_hash, legacy_hash):
            upgrade_legacy_entry(state, chapter_source, current_hash, legacy_hash)
            summary["skipped_unchanged"] += 1
            continue

        narrated_md = narrate_for_speech(chapter.text)
        text = clean_markdown_for_speech(narrated_md)
        if not text:
            print(
                f"WARNING: {source.rel_md_path} chapter {chapter.index} "
                f"({chapter.title}) has no speakable text after cleaning -- skipping.",
            )
            summary["skipped_empty"] += 1
            continue

        try:
            synthesize_speech(text, abs_mp3_path, engine=engine)
        except Exception as err:
            print(f"WARNING: failed to synthesize {key}: {err}")
            summary["failed"] += 1
            continue

        with open(f"{md_base}__ch{chapter.index:02d}.narrated.md", "w", encoding="utf-8") as f:
            f.write(text)

        state[key] = current_hash
        summary["generated"] += 1


def _run_textbook_source(source, state: dict, engine: str, summary: dict) -> None:
    """Textbook content type (TODO-0057): splits at chapter boundaries
    when textbook_chapters.split_into_chapters() can resolve at least
    two of them for this book (reusing chapter_index.py's printed-TOC
    parser and the folio tags convert_textbook already burned into the
    converted markdown); otherwise falls back to the original
    one-file-one-MP3 behavior unchanged."""
    current_hash = compute_content_hash(source.abs_md_path)
    legacy_hash = legacy_content_hash(source.abs_md_path)
    with open(source.abs_md_path, "r", encoding="utf-8") as f:
        md_text = f.read()

    chapters = split_into_chapters(md_text)
    if not chapters:
        _run_textbook_source_single(source, state, engine, summary, current_hash, md_text, legacy_hash)
        return

    _run_textbook_source_chapters(source, state, engine, summary, current_hash, chapters, legacy_hash)


def run_pipeline(
    course: str, academic_hub_root: str, audio_generator_root: str, content_types: list, engine: str = "piper",
) -> dict:
    sources = discover_source_files(academic_hub_root, course, content_types)
    state = load_state(audio_generator_root)
    summary = {"generated": 0, "skipped_unchanged": 0, "skipped_empty": 0, "failed": 0}

    for source in sources:
        if source.content_type == "notes":
            _run_notes_source(source, state, engine, summary)
        else:
            _run_textbook_source(source, state, engine, summary)

    save_state(audio_generator_root, state)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert a course's Markdown notes/textbooks into local TTS audio (MP3s).",
    )
    parser.add_argument("--course", required=True, help="Matches an existing academic_notes/<course>/ or academic_resources/<course>/ folder.")
    parser.add_argument("--academic-hub-root", default=DEFAULT_ACADEMIC_HUB_ROOT)
    parser.add_argument(
        "--content-type", default=",".join(CONTENT_TYPES),
        help=f"Comma-separated subset of {CONTENT_TYPES}. Defaults to both.",
    )
    parser.add_argument("--engine", choices=ENGINES, default="piper")
    parser.add_argument("--ignore-unresolved", action="store_true",
                        help="Run even though unresolved link decisions are open (results may use stale paths).")
    parser.add_argument("--dry-run", action="store_true", help="List what would be (re)generated without synthesizing anything.")
    args = parser.parse_args()

    from core.env.inputs import require_input
    from core.indexer.preflight import Needs, enforce

    require_input(Path(args.academic_hub_root), "Academic hub root")
    enforce(args.academic_hub_root, Needs(courses=frozenset({args.course})), ignore=args.ignore_unresolved, refuse=not args.dry_run)
    content_types = [c.strip() for c in args.content_type.split(",") if c.strip()]
    audio_generator_root = os.path.dirname(os.path.abspath(__file__))

    if shutil.which("ffmpeg") is None:
        print(
            "WARNING: ffmpeg not found on PATH -- MP3 encoding will fail for every file. "
            "Install ffmpeg (e.g. `winget install ffmpeg` or https://ffmpeg.org/download.html) and retry.",
        )

    if args.dry_run:
        sources = discover_source_files(args.academic_hub_root, args.course, content_types)
        state = load_state(audio_generator_root)
        for source in sources:
            current_hash = compute_content_hash(source.abs_md_path)
            legacy_hash = legacy_content_hash(source.abs_md_path)
            status = "regenerate" if needs_regeneration(state, source, current_hash, legacy_hash) else "up to date"
            print(f"{status}: {source.rel_md_path}")
        return

    summary = run_pipeline(args.course, args.academic_hub_root, audio_generator_root, content_types, args.engine)
    print(f"Done: {summary}")


if __name__ == "__main__":
    main()
