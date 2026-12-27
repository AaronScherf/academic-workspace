"""A description block is fully quoted, ends at its marker, and is removed whole."""
from __future__ import annotations

from core.indexer.chunk_index import description_free_key
from pipelines.convert_textbook.describe_images import build_rag_markdown, parse_description_response

END = "<!-- /image description -->"
SOURCE = "Before.\n\n![](pg_3_a.png)\n\nAfter the figure."
DESCRIPTION = "A plot of $\\bar{p}$.\n\n- The curve slopes down.\nIt is convex."


def _rag(description: str = DESCRIPTION) -> str:
    return build_rag_markdown(SOURCE, {"pg_3_a.png": {"skip": False, "description": description}})


def test_every_description_line_is_quoted_and_the_block_is_closed():
    assert _rag() == (
        "Before.\n\n![](pg_3_a.png)\n\n> **Image description:** A plot of $\\bar{p}$.\n>\n"
        f"> - The curve slopes down.\n> It is convex.\n{END}\n\nAfter the figure.")


def test_removal_takes_the_whole_block():
    assert description_free_key(_rag()) == "Before. ![](pg_3_a.png) After the figure."


def test_removal_runs_to_the_marker_past_a_blank_line_added_by_hand():
    text = f"Kept.\n\n> **Image description:** One.\n\nTwo, unquoted.\n{END}\n\nAlso kept."
    assert description_free_key(text) == "Kept. Also kept."


def test_old_block_without_a_marker_never_reaches_a_later_blocks_marker():
    text = ("> **Image description:** Old.\n\nBook text.\n\n"
            f"> **Image description:** New.\n{END}\n\nEnd.")
    assert description_free_key(text) == "Book text. End."


def test_latex_lost_to_json_escapes_is_restored():
    raw = '{"skip": false, "description": "$\\bar{p}$ $\\frac{1}{2}$ $\\theta$ $\\rho$\\nnext"}'
    assert parse_description_response(raw)["description"] == (
        "$\\bar{p}$ $\\frac{1}{2}$ $\\theta$ $\\rho$\nnext")
