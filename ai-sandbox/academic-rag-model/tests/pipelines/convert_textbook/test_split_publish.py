"""Synthetic splitter transactions, including interrupted disk states."""
from argparse import Namespace
from pathlib import Path

import pytest

from pipelines.convert_textbook import split_chapters as cli, split_publish as sp
from pipelines.convert_textbook.toc_identify import parse_verified_list


def paged(tags, ending=b"\n"):
    return b"".join(ending.join((f"<!-- page {tag} -->".encode(),
                                 f"Fixture {tag} ![](image-{tag}.png)".encode(), b""))
                    for tag in tags)


def attested(data, rows):
    return parse_verified_list(
        f"# verified: fixture\n# page-base: index\n# source-sha256: {sp.sha256(data)}\n"
        + "\n".join(f"{title} | {page}" for title, page in rows)
    )


def plan(data, rows):
    result = sp.build_result("Fixture", "publish")
    source = sp.Source(Path("source.rag.md"), "resources")
    sp.describe_source(result, source, data)
    files = sp.plan_split(data, attested(data, rows), result, ["old.rag.md"])
    return result, files


@pytest.mark.parametrize("ending", [b"\n", b"\r\n"])
def test_verified_validation(ending):
    data = paged(range(6), ending)
    result, files = plan(data, [("29 Fixture", 1), ("Appendix A Matrix Algebra", 3),
                                ("Appendix B Useful Inequalities", 4), ("References", 5)])
    assert list(files) == ["00_front_matter.rag.md", "29_fixture.rag.md",
                           "29a_appendix_a_matrix_algebra.rag.md",
                           "29b_appendix_b_useful_inequalities.rag.md", "29c_references.rag.md"]
    assert b"".join(files.values()) == data
    assert sp.checks_pass(result)
    chapter, appendix = list(files)[1:3]

    def validate(changes):
        return sp.validate_split(data, changes, result["cuts"], ["old.rag.md"])

    assert not validate({**files, chapter: files[chapter].replace(b"Fixture", b"Corrupt")})["byte_coverage"]["ok"]
    assert not validate({**files, chapter: files[chapter].replace(b"image-", b"other-")})["images"]["ok"]
    assert not validate({**files, chapter: files[chapter].replace(b"<!-- page 2 -->", b"")})["page_coverage"]["ok"]
    assert not validate({**files, chapter: files[chapter] * 2})["page_coverage"]["ok"]
    assert not validate({**files, chapter: files[chapter] + files[appendix], appendix: b""})["appendices"]["ok"]
    assert not validate({**files, "old.rag.md": b""})["file_set"]["ok"]


def test_interleaved_printed_names_and_cuts():
    front = ["Cover", "Title", "Copyright", "Contents", "List of Figures", "List of Tables",
             "Preface", "Part I Preliminaries"]
    rows = list(zip(front, range(8)))
    named = {1: "Overview", 2: "Causal and Noncausal Models", 3: "Microeconomic Data Structures",
             4: "Linear Models", 10: "Numerical Optimization", 11: "Bootstrap Methods",
             27: "Missing Data and Imputation"}
    parts = {3: (100, "Part II Core Methods"), 10: (378, "Part III Simulation Based Methods"),
             15: (490, "Part IV"), 20: (615, "Part V"), 24: (715, "Part VI")}
    for i in range(1, 28):
        tag = {1: 26, 2: 60, 3: 90, 10: 359, 11: 380}.get(i, i * 30 if i < 10 else 400 + (i - 12) * 25)
        rows.append((f"{i} {named.get(i, 'Fixture')}", tag))
        if i in parts:
            page, title = parts[i]
            rows.append((title, page))
    rows += list(zip(["Appendix A Asymptotic Theory", "Appendix B Making Pseudo Random Draws",
                      "References", "Index Author and Subject"], range(815, 819)))
    data = paged(range(819)).replace(b"Fixture 379 ![](image-379.png)\n", b"\n")
    result, files = plan(data, rows)
    names = list(files)
    assert names == sorted(names) == sorted(names, key=str.casefold)
    assert names[:8] == [f"00{letter}_{slug}.rag.md" for letter, slug in zip(
        "abcdefgh", ["cover", "title", "copyright", "contents", "list_of_figures", "list_of_tables",
                     "preface", "part_i_preliminaries"]
    )]
    expected = {
        "01_overview.rag.md": (26, 59),
        "02_causal_and_noncausal_models.rag.md": (60, 89),
        "03_microeconomic_data_structures.rag.md": (90, 99),
        "03a_part_ii_core_methods.rag.md": (100, 119),
        "04_linear_models.rag.md": (120, 149),
        "10_numerical_optimization.rag.md": (359, 377),
        "10a_part_iii_simulation_based_methods.rag.md": (378, 379),
        "11_bootstrap_methods.rag.md": (380, 399),
    }
    assert {c["filename"]: (c["tag"], c["last_tag"]) for c in result["cuts"]
            if c["filename"] in expected} == expected
    assert files["11_bootstrap_methods.rag.md"].startswith(b"<!-- page 380 -->")
    assert names[-5:] == ["27_missing_data_and_imputation.rag.md",
                          "27a_appendix_a_asymptotic_theory.rag.md",
                          "27b_appendix_b_making_pseudo_random_draws.rag.md",
                          "27c_references.rag.md", "27d_index_author_and_subject.rag.md"]
    assert [c["filename"][:2] for c in result["cuts"] if c["title"][0].isdigit()] == [
        f"{i:02d}" for i in range(1, 28)
    ]
    assert b"".join(files.values()) == data
    assert sp.checks_pass(result)


@pytest.mark.parametrize("titles", [
    ["2 A", "1 B"], ["1 A", "1 B"], ["Part"] * 27, ["100 Fixture"], ["?!"],
])
def test_verified_naming_errors(titles):
    with pytest.raises(ValueError):
        sp.verified_names(titles)


@pytest.fixture
def transaction(tmp_path):
    resources = tmp_path / "academic_resources" / "Fixture"
    notes = tmp_path / "academic_notes" / "Fixture"
    resources.mkdir(parents=True)
    notes.mkdir(parents=True)
    data = paged(range(4))
    source = notes / "Fixture.rag.md"
    source.write_bytes(data)
    chapters = notes / "chapters"
    result, files = plan(data, [("1 First fixture", 0), ("2 Second fixture", 2)])
    sp.describe_source(result, sp.Source(source, "notes"), data)
    return resources, chapters, source, data, result, files


@pytest.mark.parametrize("case,state,previous,c,s,b,manifest,journal,expected,code", [
    ("1", None, True, "old", "new", False, False, False, "ABORTED-STAGING", 0),
    ("2", "swapping", True, "old", "new", False, True, True, "ABORTED-BEFORE-SWAP", 0),
    ("3", "swapping", True, None, "new", True, True, True, "ROLLED-FORWARD", 0),
    ("4", "swapping", True, None, "bad", True, True, True, "ROLLED-BACK", 0),
    ("5", "swapping", True, "new", None, True, True, True, "COMMITTED", 0),
    ("5b", "swapping", True, "bad", None, True, True, True, "BLOCKED-C-UNVERIFIED", 2),
    ("6", "swapping", False, None, "new", False, True, True, "ABORTED-BEFORE-SWAP-FIRST", 0),
    ("7", "swapping", False, None, None, False, True, True, "ABORTED-FIRST-SPLIT-LOST-STAGING", 0),
    ("8", "swapping", False, "new", None, False, True, True, "COMMITTED", 0),
    ("9", "swapping", False, "bad", "new", False, True, True, "BLOCKED-C-UNVERIFIED", 2),
    ("10", "swapped", False, "new", None, False, True, True, "SOURCE-MOVED", 0),
    ("11", "source-moved", False, "new", None, False, True, True, "RESULT-REBUILT", 0),
    ("12", "swapped", True, None, None, True, False, True, "ROLLED-BACK-NO-MANIFEST", 0),
    ("12b", "swapped", True, "new", None, True, False, True, "BLOCKED-NO-MANIFEST", 2),
    ("13", None, True, None, "new", True, True, "invalid", "ROLLED-BACK-NO-JOURNAL", 0),
    ("13b", None, True, "old", "new", False, True, "invalid", "BLOCKED-NO-JOURNAL", 2),
    ("14", None, False, None, "new", False, False, False, "ABORTED-STAGING", 0),
])
def test_recovery_table(transaction, case, state, previous, c, s, b, manifest, journal, expected, code):
    resources, chapters, source, data, result, files = transaction
    run = resources / ".split_runs" / case
    run.mkdir(parents=True)
    inventory = {name: {"bytes": len(contents), "sha256": sp.sha256(contents)}
                 for name, contents in files.items()}
    for folder, kind in [(chapters, c), (run / "staging", s), (run / "previous_chapters", "old" if b else None)]:
        if kind:
            folder.mkdir()
            contents = files if kind == "new" else {f"{kind}.rag.md": kind.encode()}
            for name, value in contents.items():
                (folder / name).write_bytes(value)
    if manifest:
        sp._write_json(run / "manifest.json", {
            "files": inventory, "had_previous": previous, "source_path": str(source),
            "source_sha256": sp.sha256(data), "source_relocation": "pending", "result": result,
        })
    if journal == "invalid":
        (run / "journal.json").write_text("bad")
    elif journal:
        sp._journal(run, state)
    before = sorted(p.read_bytes() for p in resources.parent.parent.rglob("*.rag.md"))
    outcome = sp.recover(run, chapters)
    assert (outcome.case, outcome.code) == (expected, code)
    after = sorted(p.read_bytes() for p in resources.parent.parent.rglob("*.rag.md"))
    assert before == after
    if not code:
        assert sp.journal_state(run) in {"done", "aborted"}
        assert sp.unfinished_runs(resources) == []


@pytest.mark.parametrize("destination", ["recognized", "different", "duplicate"])
def test_source_move_crash_window(transaction, monkeypatch, destination):
    resources, chapters, source, data, result, files = transaction
    journal = sp._journal

    def crash(run, state, **kwargs):
        if state == "source-moved":
            raise RuntimeError("injected crash")
        journal(run, state, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(sp, "_journal", crash)
        with pytest.raises(RuntimeError, match="injected"):
            sp.publish(resources, chapters, sp.Source(source, "notes"), files, data, result)
    run, = sp.unfinished_runs(resources)
    target = resources / source.name
    if destination == "different":
        target.write_bytes(b"mismatch")
    elif destination == "duplicate":
        source.write_bytes(data)
    expected = {"recognized": "SOURCE-MOVE-RECOGNIZED", "different": "BLOCKED-SOURCE-UNVERIFIED",
                "duplicate": "SOURCE-DUPLICATE-IDENTICAL"}
    assert sp.recover(run, chapters).case == expected[destination]
    if destination != "different":
        assert sp.journal_state(run) == "done"


def test_derivative_retention_before_journal(transaction, tmp_path, monkeypatch):
    resources, chapters, _, data, _, _ = transaction
    scratch = tmp_path / "scratch.rag.md"
    scratch.write_bytes(data)
    canonical = resources / f"{resources.name}.rag.md"
    canonical.write_bytes(b"older")
    template = resources / "chapter_boundaries.txt"
    template.write_text(f"# verified: fixture\n# page-base: index\n# source-sha256: {sp.sha256(data)}\n1 First | 0\n")
    retain = sp.retain_derivative

    def remove_scratch(*args):
        assert not (resources / ".split_runs").exists()
        retained = retain(*args)
        scratch.unlink()
        return retained

    monkeypatch.setattr(sp, "retain_derivative", remove_scratch)
    code, result = cli._verified_book(resources, chapters, Namespace(report=False, source=scratch))
    assert code == 0
    assert result["canonical_stale"]
    assert canonical.read_bytes() == b"older"
    pointer = sp.read_json(resources / "split_source.json")
    assert pointer["promoted"] is False
    assert (resources / pointer["active_source"]).read_bytes() == data
    with pytest.raises(ValueError, match="STALE-CANONICAL"):
        cli.find_merged_source(resources)


@pytest.mark.parametrize("step", ["previous", "staging", "source", "result"])
def test_publish_fault_injection(transaction, monkeypatch, step):
    resources, chapters, source, data, result, files = transaction
    chapters.mkdir()
    (chapters / "old.rag.md").write_bytes(b"old")
    replace = sp.os.replace
    calls = 0

    def fail_once(origin, destination):
        nonlocal calls
        origin, destination = Path(origin), Path(destination)
        matches = {
            "previous": destination.name == "previous_chapters",
            "staging": origin.name == "staging" and destination == chapters,
            "source": origin == source,
            "result": destination.name == "result.json",
        }
        if matches[step] and calls == 0:
            calls += 1
            raise OSError(f"injected {step} failure")
        replace(origin, destination)

    with monkeypatch.context() as patch:
        patch.setattr(sp.os, "replace", fail_once)
        run, outcome = sp.publish(resources, chapters, sp.Source(source, "notes"), files, data, result)
    assert calls == 1
    if step == "previous":
        assert (outcome.case, outcome.code) == ("ABORTED-BEFORE-SWAP", 0)
        assert (chapters / "old.rag.md").read_bytes() == b"old"
        assert (run / "staging.rejected").is_dir()
        assert source.read_bytes() == data
        return
    if step in {"source", "result"}:
        assert outcome.code == 2
        assert sp.recover(run, chapters).code == 0
    assert sp.journal_state(run) == "done"
    assert {p.name: p.read_bytes() for p in chapters.iterdir()} == files
    assert (run / "previous_chapters" / "old.rag.md").read_bytes() == b"old"
    assert (resources / source.name).read_bytes() == data


@pytest.mark.parametrize("damage", ["missing", "removed", "resized", "altered", "extra",
                                     "manifest_missing", "manifest_invalid", "unreadable", None])
def test_abandon_requires_complete_live_chapters(transaction, monkeypatch, damage, capsys):
    resources, chapters, source, data, result, files = transaction
    run = resources / ".split_runs" / "evidence"
    run.mkdir(parents=True)
    chapters.mkdir()
    for name, payload in files.items():
        (chapters / name).write_bytes(payload)
    staging = run / "staging"
    previous = run / "previous_chapters"
    for folder in (staging, previous):
        folder.mkdir()
        (folder / "evidence.txt").write_bytes(b"preserve")
    manifest = {
        "files": sp._inventory(chapters), "had_previous": True, "source_path": str(source),
        "source_sha256": sp.sha256(data), "source_relocation": "pending", "result": result,
    }
    manifest_path = run / "manifest.json"
    sp._write_json(manifest_path, manifest)
    sp._journal(run, "swapped")
    (resources / source.name).write_bytes(b"other")
    first = chapters / next(iter(files))
    if damage == "missing":
        chapters.rename(chapters.with_name("absent"))
    if damage == "removed":
        first.unlink()
    if damage == "resized":
        first.write_bytes(b"x")
    if damage == "altered":
        first.write_bytes(b"X" * first.stat().st_size)
    if damage == "extra":
        (chapters / "extra.rag.md").write_bytes(b"extra")
    if damage == "manifest_missing":
        manifest_path.unlink()
    if damage == "manifest_invalid":
        manifest_path.write_bytes(b"bad")
    read_bytes = Path.read_bytes

    def guarded_read(path):
        if damage == "unreadable" and path == first:
            raise PermissionError("injected")
        return read_bytes(path)

    before = {p: p.read_bytes() for p in run.rglob("*") if p.is_file()}
    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_bytes", guarded_read)
        assert sp.abandon_run(run, chapters) == (0 if damage is None else 2)
    if damage is None:
        assert sp.read_json(run / "journal.json") == {"state": "aborted", "reason": "owner-abandoned"}
        before.pop(run / "journal.json")
    else:
        assert "ABANDON-REFUSED" in capsys.readouterr().out
    assert all(p.read_bytes() == payload for p, payload in before.items())


@pytest.mark.parametrize("damage", [False, True])
def test_pointer_recovery_after_swap(transaction, tmp_path, monkeypatch, damage):
    resources, chapters, _, data, _, _ = transaction
    scratch = tmp_path / "scratch.rag.md"
    scratch.write_bytes(data)
    (resources / "chapter_boundaries.txt").write_text(
        f"# verified: fixture\n# page-base: index\n# source-sha256: {sp.sha256(data)}\n1 First | 0\n"
    )
    write = sp._write_json

    def crash(path, value):
        if path.name == "split_source.json":
            raise RuntimeError("crash before pointer")
        write(path, value)

    with monkeypatch.context() as patch:
        patch.setattr(sp, "_write_json", crash)
        with pytest.raises(RuntimeError, match="crash before pointer"):
            cli._verified_book(resources, chapters, Namespace(report=False, source=scratch))
    run, = sp.unfinished_runs(resources)
    retained, = (resources / ".derivatives").glob("*.rag.md")
    if damage:
        retained.write_bytes(b"changed")
    outcome = sp.recover(run, chapters)
    expected = (2, "BLOCKED-DERIVATIVE-UNVERIFIED") if damage else (0, "POINTER-REBUILT")
    assert (outcome.code, outcome.case) == expected
    assert (resources / "split_source.json").exists() is not damage


def spread(ending=b"\n"):
    """Two-printed-page scans: chapter two opens partway down the image tagged 1."""
    return ending.join((
        b"<!-- page 0 -->", b"## 1", b"One body", b"",
        b"<!-- page 1 -->", b"End of one ![](a.png)", b"## 2 Draw a diagram", b"## 2", b"Two body", b"",
        b"<!-- page 2 -->", b"More of two", b""))


@pytest.mark.parametrize("ending", [b"\n", b"\r\n"])
def test_heading_line_cut_splits_inside_a_page(ending):
    data = spread(ending)
    result, files = plan(data, [("1 One", 0), ("2 Two", "1 | ## 2")])
    one, two = files.values()
    assert one.endswith(ending.join((b"End of one ![](a.png)", b"## 2 Draw a diagram", b"")))
    assert two.startswith(ending.join((b"<!-- page 1 -->", b"", b"## 2", b"Two body")))
    assert [(c["first_tag"], c["last_tag"]) for c in result["cuts"]] == [(0, 1), (1, 2)]
    assert sp.checks_pass(result), result["checks"]


def test_heading_line_cut_checks_the_repeated_marker_and_the_bytes():
    data = spread()
    result, files = plan(data, [("1 One", 0), ("2 Two", "1 | ## 2")])
    one, two = files

    def validate(changes):
        return sp.validate_split(data, {**files, **changes}, result["cuts"], [])

    assert not validate({two: files[two].replace(b"page 1", b"page 9")})["byte_coverage"]["ok"]
    assert not validate({two: files[two].replace(b"<!-- page 1 -->\n\n", b"")})["byte_coverage"]["ok"]
    assert not validate({one: files[one].replace(b"End of one", b"")})["byte_coverage"]["ok"]


def test_heading_line_directly_under_the_marker_repeats_nothing():
    data = paged(range(3)).replace(b"Fixture 1 ", b"## 2\nFixture 1 ")
    result, files = plan(data, [("1 One", 0), ("2 Two", "1 | ## 2")])
    assert b"".join(files.values()) == data
    assert [c["last_tag"] for c in result["cuts"]] == [0, 2]
    assert sp.checks_pass(result), result["checks"]


def test_appendix_may_open_partway_down_a_page():
    result, _ = plan(spread(), [("1 One", 0), ("Appendix A Sets", "1 | ## 2")])
    assert sp.checks_pass(result), result["checks"]


@pytest.mark.parametrize("anchor, why", [("## 3", "not found"), ("## ", "not found"), ("Body", "occurs 2 times")])
def test_heading_line_must_match_one_whole_line_on_its_page(anchor, why):
    data = spread().replace(b"One body", b"## 3").replace(b"Two body", b"Body\nBody")
    with pytest.raises(ValueError, match=why):
        plan(data, [("2 Two", f"1 | {anchor}")])


def test_boundary_line_heading_is_optional_but_not_empty():
    rows = attested(b"x", [("One", 0), ("Two", "1 | ## a | b")]).entries
    assert [e.anchor for e in rows] == [None, "## a | b"]
    with pytest.raises(ValueError, match="Title | Page"):
        attested(b"x", [("One", "0 |  ")])
