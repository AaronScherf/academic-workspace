"""Byte-exact planning and publication for attested textbook boundaries."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time
from typing import NamedTuple

from pipelines.convert_textbook.toc_identify import (
    VerifiedList,
    identify_chapters_from_verified_list,
)

_PAGE = re.compile(rb"<!-- page ([0-9]+) -->")
_IMAGE = re.compile(rb"!\[[^\]\r\n]*\]\([^\r\n]*?\)")
_CHAPTER = re.compile(r"^([0-9]+)\b[.\s]*")
_TERMINAL = {"done", "aborted"}
_STATES = _TERMINAL | {"swapping", "swapped", "source-moved"}


class Source(NamedTuple):
    path: Path
    kind: str


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _tags(data: bytes) -> list[int]:
    return [int(m[1]) for m in _PAGE.finditer(data)]


def _gaps(tags: list[int]) -> list[list[int]]:
    unique = sorted(set(tags))
    return [[left + 1, right - 1] for left, right in zip(unique, unique[1:]) if right > left + 1]


def verified_names(titles: list[str]) -> list[str]:
    names = []
    chapter, letter = 0, 0
    for title in titles:
        match = _CHAPTER.match(title)
        if match:
            number = int(match[1])
            if not chapter < number <= 99:
                raise ValueError(f"{title}: chapter numbers must be strictly increasing from 1 to 99")
            chapter, letter = number, 0
            prefix = f"{chapter:02d}"
            title = title[match.end():]
        else:
            if letter == 26:
                raise ValueError(f"{title}: more than 26 non-chapter entries in one gap")
            prefix = f"{chapter:02d}{chr(ord('a') + letter)}"
            letter += 1
        slug = re.sub(r"[^\w\s-]", "", title.lower())
        slug = re.sub(r"[\s_-]+", "_", slug).strip("_")[:60].rstrip("_")
        if not slug and not match:
            raise ValueError(f"{title}: empty non-chapter slug")
        names.append(f"{prefix}_{slug or 'untitled'}.rag.md")
    return names


def build_result(book: str, mode: str) -> dict:
    return {
        "schema": "split-result-v1", "book": book, "mode": mode, "runid": None,
        "status": "ok", "reasons": [], "warnings": [], "non_boundary_gaps": [],
        "source": None, "source_kind": None, "source_sha256": None, "canonical_stale": False,
        "method": "verified list", "boundaries_file": None, "cuts": [],
        "front_matter": {"bytes": 0, "tags": []}, "checks": {},
        "external_backups": [], "removed": [],
        "stale": {"previous_files": [], "removed": [], "added": []},
        "publish": {"backup_path": None, "journal_state": None},
    }


def describe_source(result: dict, source: Source, data: bytes) -> None:
    tags = _tags(data)
    gaps = _gaps(tags)
    digest = sha256(data)
    result.update(source_kind=source.kind, source_sha256=digest, non_boundary_gaps=gaps)
    result["source"] = {
        "path": str(source.path), "location": source.kind, "bytes": len(data), "sha256": digest,
        "tags": {"min": min(tags, default=None), "max": max(tags, default=None),
                 "count": len(tags), "missing": gaps},
    }
    if gaps:
        result["warnings"].append(f"non_boundary_gaps: {gaps}")


def plan_split(
    data: bytes, boundaries: VerifiedList, result: dict, previous_names: list[str],
) -> dict[str, bytes]:
    text = data.decode("utf-8")
    char_offsets = identify_chapters_from_verified_list(text, boundaries)
    offsets = []
    char_start = byte_start = 0
    for char_end in char_offsets:
        byte_start += len(text[char_start:char_end].encode("utf-8"))
        char_start = char_end
        offsets.append(byte_start)
    names = verified_names([entry.title for entry in boundaries.entries])
    files = {}
    if offsets[0]:
        front = data[:offsets[0]]
        files["00_front_matter.rag.md"] = front
        result["front_matter"] = {"bytes": len(front), "tags": _tags(front)}
    tag_starts = {}
    for found in _PAGE.finditer(data):
        tag_starts.setdefault(int(found[1]), data.rfind(b"\n", 0, found.start()) + 1)
    for seq, (entry, name, start, end) in enumerate(
        zip(boundaries.entries, names, offsets, offsets[1:] + [len(data)]), 1,
    ):
        # A cut at a heading line leaves the page tag in the previous file; repeat it on top.
        inside_page = entry.anchor is not None and start != tag_starts[entry.tag]
        prefix = _repeated_tag(data, tag_starts[entry.tag]) if inside_page else b""
        chunk = prefix + data[start:end]
        tags = _tags(chunk)
        files[name] = chunk
        next_page = _PAGE.search(chunk, _PAGE.search(chunk).end())
        first_page = chunk[:next_page.start()] if next_page else chunk
        result["cuts"].append({
            "seq": seq, "filename": name, "title": entry.title,
            "declared_page": entry.declared_page, "page_base": boundaries.page_base,
            "tag": entry.tag, "offset": start, "line": data.count(b"\n", 0, start) + 1,
            "bytes": len(chunk), "first_tag": tags[0], "last_tag": tags[-1],
            "repeated_tag_from": tag_starts[entry.tag] if inside_page else None,
            "title_in_first_page": entry.title.casefold() in first_page.decode("utf-8").casefold(),
        })
    result["checks"] = validate_split(data, files, result["cuts"], previous_names)
    result["stale"] = {"previous_files": previous_names,
                       "removed": sorted(set(previous_names) - files.keys()),
                       "added": sorted(files.keys() - set(previous_names))}
    result["removed"] = result["stale"]["removed"]
    return files


def _repeated_tag(data: bytes, tag_start: int) -> bytes:
    line = data[tag_start:data.index(b"\n", tag_start) + 1]
    return line + (b"\r\n" if line.endswith(b"\r\n") else b"\n")


def validate_split(
    source_bytes: bytes, files: dict[str, bytes], cuts: list[dict], previous_names: list[str],
) -> dict:
    """Validate actual chapter bytes and names, in their public sort order."""
    names = sorted(files)
    expected = [c["filename"] for c in cuts]
    if cuts and cuts[0]["offset"]:
        expected.insert(0, "00_front_matter.rag.md")
    repeated = {c["filename"]: _repeated_tag(source_bytes, c["repeated_tag_from"])
                for c in cuts if c.get("repeated_tag_from") is not None}
    # Each repeated tag must be exactly the source's; it is removed before comparing with the source.
    repeats_ok = all(files.get(n, b"").startswith(prefix) for n, prefix in repeated.items())
    combined = b"".join(files[n].removeprefix(repeated.get(n, b"")) for n in names)
    tags = _tags(source_bytes)
    actual_names = verified_names([c["title"] for c in cuts])
    cut_names = [c["filename"] for c in cuts]
    starts = []
    for cut, next_cut in zip(cuts, cuts[1:] + [None]):
        chunk = files.get(cut["filename"], b"")
        page = _PAGE.search(chunk.partition(b"\n")[0])
        chunk_tags = _tags(chunk)
        starts.append(bool(page and int(page[1]) == cut["tag"] and
                           (not next_cut or all(
                               t < next_cut["tag"] or
                               (t == next_cut["tag"] and next_cut.get("repeated_tag_from") is not None)
                               for t in chunk_tags))))
    appendix_indices = [i for i, c in enumerate(cuts)
                        if re.match(r"^(appendix\b|references\b)", c["title"], re.I)]
    heading_misses = [c["filename"] for c in cuts if not c["title_in_first_page"]]
    return {
        "byte_coverage": {"ok": repeats_ok and combined == source_bytes,
                          "detail": "concatenated bytes, repeated page tags removed"},
        "page_coverage": {"ok": _tags(combined) == tags and len(tags) == len(set(tags)),
                          "detail": "present tags in source order exactly once"},
        "chapter_starts": {"ok": all(starts), "detail": "exact opening tag and end before next cut"},
        "appendices": {"ok": all(starts[i] and (not i or starts[i - 1]) for i in appendix_indices),
                        "detail": "appendices and references start their own files"},
        "file_set": {"ok": names == expected == sorted(files, key=str.casefold)
                     and actual_names == cut_names,
                     "detail": {"removed": sorted(set(previous_names) - files.keys())}},
        "images": {"ok": Counter(_IMAGE.findall(combined)) == Counter(_IMAGE.findall(source_bytes)),
                   "detail": "image reference multiset"},
        "headings": {"ok": True, "detail": {"advisory_misses": heading_misses}},
    }


def checks_pass(result: dict) -> bool:
    return all(check["ok"] for check in result["checks"].values())


def read_json(path: Path) -> dict | None:
    try:
        value = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _atomic_bytes(path: Path, data: bytes, *, exclusive: bool = False) -> None:
    # Leave interrupted transaction evidence available for inspection.
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    if exclusive:
        try:
            os.link(temporary, path)
        finally:
            temporary.unlink()
    else:
        os.replace(temporary, path)


def _write_json(path: Path, value: dict) -> None:
    _atomic_bytes(path, (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))


def retain_derivative(resources: Path, source: Source, data: bytes, digest: str) -> Source:
    directory = resources / ".derivatives"
    directory.mkdir(parents=True, exist_ok=True)
    retained = directory / f"{resources.name}.recovered-{digest[:12]}.rag.md"
    if not retained.exists():
        _atomic_bytes(retained, data, exclusive=True)
    if sha256(retained.read_bytes()) != digest:
        raise ValueError(f"retained derivative does not match source-sha256: {retained}")
    return Source(retained, "derivative")


def _inventory(directory: Path) -> dict:
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError(f"not a chapter directory: {directory}")
    files = {}
    for path in sorted(directory.iterdir()):
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"not a regular chapter file: {path}")
        data = path.read_bytes()
        files[path.name] = {"bytes": len(data), "sha256": sha256(data)}
    return files


def _matches(directory: Path, manifest: dict) -> bool:
    try:
        return _inventory(directory) == manifest["files"]
    except (OSError, ValueError):
        return False


def _present(path: Path) -> bool:
    return path.exists() or path.is_symlink()


def _rename(source: Path, destination: Path) -> None:
    for attempt in range(4):
        if _present(destination):
            raise FileExistsError(str(destination))
        try:
            os.replace(source, destination)
            return
        except PermissionError:
            if attempt == 3:
                raise
            time.sleep(0.5)


def _journal(run: Path, state: str, **details) -> None:
    _write_json(run / "journal.json", {"state": state, **details})


def journal_state(run: Path) -> str:
    journal = read_json(run / "journal.json")
    state = journal.get("state") if journal else None
    if state == "done" and not (run / "result.json").is_file():
        return "invalid"
    return state if isinstance(state, str) and state in _STATES else "invalid"


def unfinished_runs(resources: Path) -> list[Path]:
    root = resources / ".split_runs"
    if not root.exists():
        return []
    return sorted(path for path in root.iterdir() if path.is_dir() and not path.is_symlink()
                  and journal_state(path) not in _TERMINAL)


def _valid_digest(value) -> bool:
    return isinstance(value, str) and bool(re.fullmatch(r"[0-9a-f]{64}", value))


def _manifest(run: Path) -> dict | None:
    value = read_json(run / "manifest.json")
    if not value:
        return None
    files = value.get("files")
    result = value.get("result")
    if (not isinstance(files, dict) or not files or not isinstance(result, dict)
            or type(value.get("had_previous")) is not bool
            or value.get("source_relocation") not in ("none", "pending", "derivative")
            or not _valid_digest(value.get("source_sha256"))
            or not isinstance(value.get("source_path"), str)
            or result.get("schema") != "split-result-v1"
            or result.get("source_sha256") != value.get("source_sha256")
            or not isinstance(result.get("publish"), dict)
            or not isinstance(result.get("cuts"), list)
            or not isinstance(result.get("checks"), dict)
            or not isinstance(result.get("removed"), list)):
        return None
    for name, info in files.items():
        if (not re.fullmatch(r"\d{2}[a-z]?_\w+\.rag\.md", name)
                or not isinstance(info, dict) or type(info.get("bytes")) is not int
                or info["bytes"] < 0 or not _valid_digest(info.get("sha256"))):
            return None
    if value["source_relocation"] == "derivative":
        pointer = value.get("pointer")
        if (not isinstance(pointer, dict) or pointer.get("promoted") is not False
                or pointer.get("kind") != "derivative" or pointer.get("run") != run.name
                or pointer.get("sha256") != value["source_sha256"]
                or not isinstance(pointer.get("active_source"), str)
                or not _valid_digest(pointer.get("boundaries_sha256"))
                or not isinstance(pointer.get("verified"), str)):
            return None
    return value


class Recovery(NamedTuple):
    code: int
    case: str
    action: str
    outcome: str


def _decision(run: Path, chapters: Path, manifest: dict | None) -> str:
    staging, backup = run / "staging", run / "previous_chapters"
    c, s, b = map(_present, (chapters, staging, backup))
    state = journal_state(run)
    if state in _TERMINAL:
        return "TERMINAL"
    missing_journal = not _present(run / "journal.json")
    if missing_journal and not manifest and s and not b:
        return "ABORTED-STAGING"
    if not manifest:
        if state == "swapping" and not c and b and s:
            return "ROLLED-BACK"
        return "ROLLED-BACK-NO-MANIFEST" if not c and b else "BLOCKED-NO-MANIFEST"
    if state == "invalid":
        return "ROLLED-BACK-NO-JOURNAL" if not c and b else "BLOCKED-NO-JOURNAL"
    if state == "swapping":
        if manifest["had_previous"]:
            if c and s and not b:
                return "ABORTED-BEFORE-SWAP"
            if not c and b:
                return "ROLLED-FORWARD" if _matches(staging, manifest) else "ROLLED-BACK"
            if not (c and b and not s):
                return "BLOCKED-SWAP-EVIDENCE"
        elif not c and not b:
            return "ABORTED-BEFORE-SWAP-FIRST" if s else "ABORTED-FIRST-SPLIT-LOST-STAGING"
        elif b or s:
            return "BLOCKED-C-UNVERIFIED"
        return "COMMITTED" if _matches(chapters, manifest) else "BLOCKED-C-UNVERIFIED"
    return "CONTINUE" if _matches(chapters, manifest) else "BLOCKED-C-UNVERIFIED"


def _hash_matches(path: Path, digest: str) -> bool:
    try:
        return path.is_file() and not path.is_symlink() and sha256(path.read_bytes()) == digest
    except OSError:
        return False


def _source_step(run: Path, chapters: Path, manifest: dict, *, apply: bool) -> str:
    resources = run.parent.parent
    relocation = manifest["source_relocation"]
    digest = manifest["source_sha256"]
    if relocation == "derivative":
        pointer = manifest["pointer"]
        expected = f".derivatives/{resources.name}.recovered-{digest[:12]}.rag.md"
        if pointer["active_source"] != expected or not _hash_matches(resources / expected, digest):
            return "BLOCKED-DERIVATIVE-UNVERIFIED"
        path = resources / "split_source.json"
        current = read_json(path)
        if current and current.get("promoted") is True:
            return "BLOCKED-DERIVATIVE-POINTER"
        if current != pointer:
            if apply:
                _write_json(path, pointer)
            return "POINTER-REBUILT"
    if relocation == "pending" and journal_state(run) != "source-moved":
        source = chapters.parent / f"{chapters.parent.name}.rag.md"
        target = resources / f"{resources.name}.rag.md"
        if str(source) != manifest["source_path"]:
            return "BLOCKED-SOURCE-UNVERIFIED"
        if _present(target):
            if not _hash_matches(target, digest):
                return "BLOCKED-SOURCE-UNVERIFIED"
            if not _present(source):
                return "SOURCE-MOVE-RECOGNIZED"
            if _hash_matches(source, digest):
                return "SOURCE-DUPLICATE-IDENTICAL"
            return "BLOCKED-SOURCE-UNVERIFIED"
        if not _hash_matches(source, digest):
            return "BLOCKED-SOURCE-UNVERIFIED"
        if apply:
            try:
                _rename(source, target)
            except OSError as exc:
                return f"SOURCE-MOVE-FAILED {exc}"
        return "SOURCE-MOVED"
    return "CONTINUE"


def recover(run: Path, chapters: Path) -> Recovery:
    manifest = _manifest(run)
    case = _decision(run, chapters, manifest)
    staging, backup = run / "staging", run / "previous_chapters"
    rejected = run / "staging.rejected"
    if case.startswith("BLOCKED") or case == "TERMINAL":
        return Recovery(2, case, "none", "inspect")
    if case.startswith(("ABORTED", "ROLLED-BACK")):
        try:
            if _present(staging):
                _rename(staging, rejected)
            if case.startswith("ROLLED-BACK"):
                _rename(backup, chapters)
            _journal(run, "aborted", reason=case)
        except OSError as exc:
            return Recovery(2, case, "abort-failed", str(exc))
        return Recovery(0, case, "abort", "aborted")
    try:
        if case == "ROLLED-FORWARD":
            try:
                _rename(staging, chapters)
            except PermissionError:
                if _present(chapters):
                    raise
                _rename(staging, rejected)
                _rename(backup, chapters)
                _journal(run, "aborted", reason="ROLLED-BACK")
                return Recovery(0, "ROLLED-BACK", "restore", "aborted")
            if not _matches(chapters, manifest):
                return Recovery(2, "BLOCKED-C-UNVERIFIED", "none", "inspect")
        if case in {"ROLLED-FORWARD", "COMMITTED"}:
            _journal(run, "swapped")
        step = _source_step(run, chapters, manifest, apply=True)
        if step.startswith(("BLOCKED", "SOURCE-MOVE-FAILED")):
            return Recovery(2, step, "source", "inspect")
        if manifest["source_relocation"] != "none" and journal_state(run) != "source-moved":
            _journal(run, "source-moved")
        result = manifest["result"]
        result["publish"]["journal_state"] = "done"
        existing = read_json(run / "result.json")
        if existing != result:
            _write_json(run / "result.json", result)
        _journal(run, "done")
        label = case if case != "CONTINUE" else step
        if label == "CONTINUE":
            label = "RESULT-REBUILT" if existing != result else "RESULT-VERIFIED"
        return Recovery(0, label, "finish", "done")
    except OSError as exc:
        return Recovery(2, case, "finish-failed", str(exc))


def print_recovery(run: Path, chapters: Path, recovery: Recovery) -> None:
    print(f"RECOVERY {run.name} {recovery.case} {recovery.action} {recovery.outcome}")
    if recovery.code:
        print(f"Run folder: {run}")
        for path in (chapters, run / "staging", run / "previous_chapters"):
            try:
                count = len(list(path.iterdir())) if path.is_dir() else 0
                detail = f"exists={_present(path)} entries={count}"
            except OSError as exc:
                detail = str(exc)
            print(f"  {path}: {detail}")


def abandon_run(run: Path, chapters: Path) -> int:
    manifest = _manifest(run) if run.is_dir() and not run.is_symlink() else None
    if not manifest:
        reason = "run or valid manifest missing"
    elif not _matches(chapters, manifest):
        reason = "live chapters missing or unverifiable against manifest"
    else:
        decision = _decision(run, chapters, manifest)
        if decision == "CONTINUE":
            decision = _source_step(run, chapters, manifest, apply=False)
        if decision.startswith("BLOCKED"):
            _journal(run, "aborted", reason="owner-abandoned")
            print(f"RECOVERY {run.name} {decision} abandon aborted")
            return 0
        reason = "run is not blocked"
    print(f"ABANDON-REFUSED {reason}")
    return 2


def publish(
    resources: Path, chapters: Path, source: Source, files: dict[str, bytes],
    data: bytes, result: dict, pointer: dict | None = None,
) -> tuple[Path, Recovery]:
    run = resources / ".split_runs" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    staging, backup = run / "staging", run / "previous_chapters"
    staging.mkdir(parents=True)
    for name, content in files.items():
        with (staging / name).open("xb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
    previous = _present(chapters)
    result.update(runid=run.name)
    result["publish"]["backup_path"] = str(backup) if previous else None
    result["checks"] = validate_split(
        data, {path.name: path.read_bytes() for path in staging.iterdir()},
        result["cuts"], result["stale"]["previous_files"],
    )
    if not checks_pass(result):
        _rename(staging, run / "staging.rejected")
        result.update(status="error", reasons=["staged validation failed"])
        result["publish"]["journal_state"] = "aborted"
        _journal(run, "aborted", reason="staged-validation-failed")
        _write_json(run / "result.json", result)
        return run, Recovery(2, "STAGED-VALIDATION-FAILED", "abort", "aborted")
    if pointer is not None:
        pointer["run"] = run.name
    manifest = {
        "files": _inventory(staging), "result": result, "had_previous": previous,
        "source_sha256": result["source_sha256"], "source_path": str(source.path),
        "source_relocation": {"notes": "pending", "resources": "none", "derivative": "derivative"}[source.kind],
        "pointer": pointer,
    }
    _write_json(run / "manifest.json", manifest)
    _journal(run, "swapping")
    try:
        if previous:
            _rename(chapters, backup)
        else:
            chapters.parent.mkdir(parents=True, exist_ok=True)
        _rename(staging, chapters)
        _journal(run, "swapped")
    except OSError:
        return run, recover(run, chapters)
    return run, recover(run, chapters)
