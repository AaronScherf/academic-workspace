"""Short output names, so tracked paths stay under the Windows path limit."""
import os

from core.env import short_names as s

LONG = "J Agricultural Economics - 2015 - Arslan - Climate Smart Agriculture Assessing the Adaptation"


def _touch(path):
    path.write_text("{}", encoding="utf-8")
    return path


def test_name_within_the_limit_is_unchanged():
    assert s.shorten("a" * 40, 40) == "a" * 40


def test_long_name_is_cut_to_the_limit_and_stays_distinct():
    first, second = s.shorten(LONG + " one", 40), s.shorten(LONG + " two", 40)
    assert len(first) <= 40 and first.startswith("J Agricultural Economics")
    assert first != second
    assert first == s.shorten(LONG + " one", 40)


def test_driver_path_uses_the_short_stem(tmp_path):
    cache = str(tmp_path / f"{LONG}_pages_cache.json")
    name = os.path.basename(s.pages_driver_path(cache))
    assert name == s.shorten(LONG, 40) + "_pages_driver.json"
    assert os.path.dirname(s.pages_driver_path(cache)) == str(tmp_path)


def test_driver_path_keeps_an_existing_full_name_file(tmp_path):
    legacy = _touch(tmp_path / f"{LONG}_pages_driver.json")
    assert s.pages_driver_path(str(tmp_path / f"{LONG}_pages_cache.json")) == str(legacy)


def test_book_sidecar_is_named_for_its_kind_only(tmp_path):
    book = tmp_path / "Author_Title_2026"
    assert s.book_sidecar_path(str(book), "metadata") == os.path.join(str(book), "metadata.json")
    assert s.book_sidecar_path(str(book), "image_descriptions") == os.path.join(str(book), "image_descriptions.json")


def test_book_sidecar_falls_back_to_the_old_name(tmp_path):
    book = tmp_path / "Author_Title_2026"
    book.mkdir()
    legacy = _touch(book / "Author_Title_2026_metadata.json")
    assert s.book_sidecar_path(str(book), "metadata") == str(legacy)
    new = _touch(book / "metadata.json")
    assert s.book_sidecar_path(str(book), "metadata") == str(new)
