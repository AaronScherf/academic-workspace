"""A paper counts as downloaded only when its own front matter names it, not when another paper cites it."""
from discovery.discover_journal_articles.text_match import front_matter_text, is_confirmed_downloaded

OWN_DOI, OWN_TITLE = "10.1234/own", "Rainfall Shocks and School Attendance in Rural Districts"
CITED_DOI, CITED_TITLE = "10.1234/cited", "Cash Transfers and Household Savings Under Conflict"


def transcript(tmp_path, name, pages):
    path = tmp_path / "processed_outputs" / name
    path.parent.mkdir(exist_ok=True)
    path.write_text("---\nsource_pdf: x.pdf\n---\n\n" + "\n\n".join(
        f"<!-- page {n} -->\n\n{text}" for n, text in enumerate(pages, 1)), encoding="utf-8")
    return path


def citing_paper(tmp_path, name="a-citing-paper.md"):
    return transcript(tmp_path, name, [
        "A Study of Something Else\nSome Author. Introduction.", "Methods and data.", "Results.",
        f"References\n- Doe (2019). {CITED_TITLE}. https://doi.org/{CITED_DOI}"])


def test_front_matter_is_the_first_two_pages(tmp_path):
    text = front_matter_text(citing_paper(tmp_path).read_text(encoding="utf-8"))
    assert "Introduction" in text and "Methods and data" in text
    assert "Results" not in text and CITED_DOI not in text


def test_a_paper_only_cited_by_another_is_not_confirmed(tmp_path):
    citing = citing_paper(tmp_path)
    assert is_confirmed_downloaded(CITED_DOI, CITED_TITLE, [citing]) is None
    assert is_confirmed_downloaded(None, CITED_TITLE, [citing]) is None


def test_the_papers_own_transcript_wins_over_a_citing_one_listed_first(tmp_path):
    citing = citing_paper(tmp_path, "a-citing-paper.md")
    own = transcript(tmp_path, "z-own.md", [f"{CITED_TITLE}\nDoe. doi:{CITED_DOI}", "Body."])
    assert is_confirmed_downloaded(CITED_DOI, CITED_TITLE, [citing, own]) == own


def test_a_title_or_doi_on_the_first_page_confirms_a_paper(tmp_path):
    own = transcript(tmp_path, "own.md", [f"{OWN_TITLE}\nRoe.", "More.", "Even more."])
    assert is_confirmed_downloaded(OWN_DOI, "Something Unrelated Entirely", [own]) is None
    printed = transcript(tmp_path, "printed.md", [f"Journal header. https://doi.org/{OWN_DOI}", "More.", "Even more."])
    assert is_confirmed_downloaded(OWN_DOI, "Something Unrelated Entirely", [printed]) == printed
    assert is_confirmed_downloaded(None, OWN_TITLE, [own]) == own


def test_an_issuer_document_number_counts_only_in_the_front_matter(tmp_path):
    report = transcript(tmp_path, "report.md", ["Report GAO-21-140 cover.", "Summary.", "Body."])
    citing = transcript(tmp_path, "other.md", ["Other.", "Other.", "Other.", "See GAO-21-140 for details."])
    assert is_confirmed_downloaded(None, "", [citing, report], ("GAO-21-140",)) == report
    assert is_confirmed_downloaded(None, "", [citing], ("GAO-21-140",)) is None


def test_a_transcript_without_page_markers_uses_its_opening_text(tmp_path):
    path = tmp_path / "processed_outputs" / "plain.md"
    path.parent.mkdir()
    path.write_text(f"{OWN_TITLE}\n" + "filler " * 3000 + f"\nSee also {CITED_TITLE} {CITED_DOI}", encoding="utf-8")
    assert is_confirmed_downloaded(None, OWN_TITLE, [path]) == path
    assert is_confirmed_downloaded(CITED_DOI, CITED_TITLE, [path]) is None
