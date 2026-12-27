"""Front matter ends before the first body page; an image's page comes from its chunk and local page."""
from __future__ import annotations

import json

from core.indexer.chunk_index import _strip_front_matter_by_page
from pipelines.convert_textbook.describe_images import (
    filter_front_matter, find_image_references, load_first_body_page)


def _config(tmp_path, **data):
    (tmp_path / "run_config.json").write_text(json.dumps(data), encoding="utf-8")
    return load_first_body_page(str(tmp_path))


def test_image_page_is_the_chunk_start_plus_the_local_page():
    text = ("![](pg_21__page_3_Figure_1.jpeg) ![](pg_1__page_0_Picture_98.jpeg) "
            "![Figure 2.1](fig_p57_2.1.png) ![](pg_8_a.png)")
    assert [r.physical_page for r in find_image_references(text)] == [23, 0, 56, 7]


def test_images_on_body_pages_inside_the_first_chunk_are_kept():
    refs = find_image_references("![](pg_1__page_0_Cover.jpeg) ![](pg_1__page_15_Figure.jpeg)")
    assert [r.physical_page for r in filter_front_matter(refs, 14)] == [15]


def test_the_first_body_page_itself_is_kept():
    body = "<!-- page 19 -->\n\nContents.\n\n<!-- page 20 -->\n\nChapter one."
    assert _strip_front_matter_by_page(body, 20) == "<!-- page 20 -->\n\nChapter one."


def test_a_checked_value_overrides_the_chunk_boundary(tmp_path):
    assert _config(tmp_path, first_body_page=14, boundaries=[[0, 20], [20, 100]]) == 14


def test_without_a_checked_value_the_second_chunk_starts_the_body(tmp_path):
    assert _config(tmp_path, boundaries=[[0, 20], [20, 100]]) == 20


def test_a_single_chunk_marks_no_front_matter(tmp_path):
    assert _config(tmp_path, boundaries=[[770, 899]]) is None
