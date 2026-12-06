from core.env.short_names import shorten
from tools import migrate_short_names as m

LONG = "a very long paper title that runs well past the forty character limit"


def _write(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{}", encoding="utf-8")
    return path


def _tree(root):
    book = root / "hub" / "processed_outputs" / "Author_Title_2026"
    out = root / "journals" / "processed_outputs"
    _write(book / "Author_Title_2026_metadata.json")
    _write(book / "Author_Title_2026_image_descriptions.json")
    _write(out / f"{LONG}_pages_driver.json")
    _write(out / "short_pages_driver.json")
    _write(root / ".worktrees" / "x" / f"{LONG}_pages_driver.json")
    return book, out


def test_dry_run_lists_renames_and_moves_nothing(tmp_path, capsys):
    book, out = _tree(tmp_path)

    assert m.main([str(tmp_path)]) == 0

    assert "3 to rename" in capsys.readouterr().out
    assert (book / "Author_Title_2026_metadata.json").exists() and not (book / "metadata.json").exists()


def test_apply_renames_sidecars_and_long_driver_records_only(tmp_path):
    book, out = _tree(tmp_path)

    assert m.main([str(tmp_path), "--apply"]) == 0

    assert sorted(p.name for p in book.iterdir()) == ["image_descriptions.json", "metadata.json"]
    assert sorted(p.name for p in out.iterdir()) == sorted(
        [shorten(LONG, 40) + "_pages_driver.json", "short_pages_driver.json"])
    assert (tmp_path / ".worktrees" / "x" / f"{LONG}_pages_driver.json").exists()


def test_an_existing_target_is_reported_and_left_alone(tmp_path, capsys):
    book, _ = _tree(tmp_path)
    _write(book / "metadata.json")

    assert m.main([str(tmp_path), "--apply"]) == 1

    assert (book / "Author_Title_2026_metadata.json").exists()
    assert "target exists" in capsys.readouterr().out
