import unittest

from resume_manager.normalize import (
    ResumeParseError, extract_resume_schema, match_section_header, verify_extraction,
)

# An invented resume exercising multiple roles without per-role dates and a
# thesis attached to the preceding entry between adjacent institutions.
_SAMPLE_RESUME = """---
source_pdf: Avery Fernwick CV.pdf
total_pages: 2
routing: local
tags: []
---

<!-- page 1 -->

Avery Fernwick

WORK EXPERIENCE

Samplebrook Seed Clock
06/2020 - 07/2025
Garden Program Lead
Samplebrook

• Designed a randomized control
trial to evaluate seed germination in raised beds.

Seed Library Coordinator
Fernbank

• Planned planting schedules and led workshops for four community gardens.

Samplebrook Field College
08/2018 - 05/2020
Graduate Student Instructor
Example Crossing

• GARD 10A - Methods of Soil Sampling: Taught two seminars and prepared
quizzes and workshop materials.
• GARD 297 - Garden Records: Designed exercises on tracking seasonal yields.

<!-- page 2 -->

EDUCATION

Example Field College
Master of Science in Computer Science • GPA: 3.88
Example Crossing • 01/2022 - 12/2025
Meadowglass Institute
Master of Science in Mathematics • GPA: 3.85
Meadowglass • 05/2021 - 05/2024

Thesis: Novel Omnibus Normality Test for Seed Counts

Fernbank College
Master of Science (audited) in Economics
Fernbank • 07/2017 - 06/2018

AWARDS & SCHOLARSHIPS

Seed Library Fellow (Seed inventory fellowship with Samplebrook Seed Clock)
05/2017
Garden Teaching Fellow (Research Fellow at Fernbank)
05/2017

RESEARCH PRESENTATIONS & PUBLICATIONS

Applications of PCA for Mapping Seed Inventory
12/2019
Samplebrook Field College: Seed Lab
Integration Progress: Results from Two Seed Exchange Surveys
08/2018
Fernbank Garden Research Center

Published at: https://example.com/seed-exchange-surveys

SKILLS

Computer Programming and
Artificial Intelligence

• Python,​ ​R,​ ​JavaScript
• Machine ​Learning

Languages and Other

• Information ​Communications ​
Technology
"""


class TestMatchSectionHeader(unittest.TestCase):
    def test_exact_header_matches(self):
        self.assertEqual(match_section_header("WORK EXPERIENCE"), "work_experience")
        self.assertEqual(match_section_header("EDUCATION"), "education")
        self.assertEqual(match_section_header("AWARDS & SCHOLARSHIPS"), "awards")
        self.assertEqual(match_section_header("RESEARCH PRESENTATIONS & PUBLICATIONS"), "publications")
        self.assertEqual(match_section_header("SKILLS"), "skills")

    def test_synonym_headers_match_via_fuzzy_ratio(self):
        self.assertEqual(match_section_header("PROFESSIONAL EXPERIENCE"), "work_experience")
        self.assertEqual(match_section_header("Job Experience"), "work_experience")
        self.assertEqual(match_section_header("Honors and Awards"), "awards")
        self.assertEqual(match_section_header("Technical Skills"), "skills")

    def test_bullet_line_is_never_a_header(self):
        self.assertIsNone(match_section_header("• Did a thing at 30% growth"))

    def test_long_line_is_never_a_header(self):
        self.assertIsNone(match_section_header("This is a much longer sentence that just happens to mention experience"))

    def test_unrelated_short_line_does_not_match(self):
        self.assertIsNone(match_section_header("Samplebrook"))


class TestExtractResumeSchema(unittest.TestCase):
    def setUp(self):
        self.parsed = extract_resume_schema(_SAMPLE_RESUME)

    def test_returns_a_dict_not_none(self):
        self.assertIsInstance(self.parsed, dict)

    def test_name_extracted_from_first_line(self):
        self.assertEqual(self.parsed["contact"]["name"], "Avery Fernwick")

    def test_missing_contact_fields_are_not_specified(self):
        self.assertEqual(self.parsed["contact"]["email"], "Not specified")
        self.assertEqual(self.parsed["contact"]["linkedin_url"], "Not specified")

    def test_multiple_roles_under_one_employer_become_separate_entries_with_shared_org(self):
        # The real bug this must not reproduce: v1's LLM once substituted
        # a role's location into its date field; this parser must
        # instead honestly report "Not specified" for a role with no
        # date of its own, never guess.
        seed_clock_entries = [e for e in self.parsed["work_experience"] if e["org"] == "Samplebrook Seed Clock"]
        self.assertEqual(len(seed_clock_entries), 2)
        self.assertEqual(seed_clock_entries[0]["start_date"], "06/2020")
        self.assertEqual(seed_clock_entries[0]["end_date"], "07/2025")
        self.assertEqual(seed_clock_entries[1]["start_date"], "Not specified")
        self.assertEqual(seed_clock_entries[1]["end_date"], "Not specified")
        self.assertEqual(seed_clock_entries[1]["role"], "Seed Library Coordinator")

    def test_line_wrapped_bullet_is_joined_into_one_bullet(self):
        first_bullet = self.parsed["work_experience"][0]["bullets"][0]
        self.assertIn("randomized control trial to evaluate", first_bullet)
        self.assertNotIn("\n", first_bullet)

    def test_graduate_student_instructor_is_work_experience_not_education(self):
        # The real bug this must fix: v1's LLM miscategorized this role as
        # an "education" entry and dropped its bullets entirely.
        gsi_entries = [e for e in self.parsed["work_experience"] if e["role"] == "Graduate Student Instructor"]
        self.assertEqual(len(gsi_entries), 1)
        self.assertEqual(gsi_entries[0]["org"], "Samplebrook Field College")
        self.assertEqual(len(gsi_entries[0]["bullets"]), 2)
        self.assertNotIn("Graduate Student Instructor", [e["degree"] for e in self.parsed["education"]])

    def test_education_entries_with_no_blank_line_between_them_are_still_separated(self):
        institutions = [e["institution"] for e in self.parsed["education"]]
        self.assertIn("Example Field College", institutions)
        self.assertIn("Meadowglass Institute", institutions)

    def test_gpa_split_from_degree_line(self):
        gatech = next(e for e in self.parsed["education"] if e["institution"] == "Example Field College")
        self.assertEqual(gatech["degree"], "Master of Science in Computer Science")
        self.assertEqual(gatech["gpa"], "3.88")

    def test_missing_gpa_is_not_specified(self):
        heidelberg = next(e for e in self.parsed["education"] if e["institution"] == "Fernbank College")
        self.assertEqual(heidelberg["gpa"], "Not specified")

    def test_thesis_line_attaches_to_the_entry_immediately_before_it(self):
        # The real bug this must fix: v1's LLM wrote "Not specified" for
        # this thesis even though it's present in the raw text.
        indiana = next(e for e in self.parsed["education"] if e["institution"] == "Meadowglass Institute")
        self.assertIn("Novel Omnibus Normality Test", indiana["thesis"])
        gatech = next(e for e in self.parsed["education"] if e["institution"] == "Example Field College")
        self.assertEqual(gatech["thesis"], "Not specified")

    def test_award_name_and_parenthetical_description_are_split(self):
        payne = next(a for a in self.parsed["awards"] if "Seed Library" in a["name"])
        self.assertEqual(payne["description"], "Seed inventory fellowship with Samplebrook Seed Clock")
        self.assertEqual(payne["date"], "05/2017")

    def test_published_at_line_attaches_to_the_publication_before_it(self):
        zew_pub = next(p for p in self.parsed["publications"] if "Integration Progress" in p["title"])
        self.assertEqual(zew_pub["link"], "https://example.com/seed-exchange-surveys")
        pca_pub = next(p for p in self.parsed["publications"] if "PCA" in p["title"])
        self.assertEqual(pca_pub["link"], "Not specified")

    def test_skills_category_spanning_two_lines_is_joined(self):
        category_names = [c["category"] for c in self.parsed["skills"]]
        self.assertIn("Computer Programming and Artificial Intelligence", category_names)

    def test_comma_separated_bullet_splits_into_multiple_items(self):
        cs_category = next(c for c in self.parsed["skills"] if "Computer Programming" in c["category"])
        self.assertIn("Python", cs_category["items"])
        self.assertIn("R", cs_category["items"])
        self.assertIn("JavaScript", cs_category["items"])

    def test_single_item_bullet_is_not_split(self):
        cs_category = next(c for c in self.parsed["skills"] if "Computer Programming" in c["category"])
        self.assertIn("Machine Learning", cs_category["items"])

    def test_zero_width_space_and_wrapped_item_is_cleaned_and_joined(self):
        languages_category = next(c for c in self.parsed["skills"] if "Languages" in c["category"])
        self.assertIn("Information Communications Technology", languages_category["items"])


class TestExtractResumeSchemaFailureMode(unittest.TestCase):
    def test_unrecognized_document_returns_none_not_an_exception(self):
        self.assertIsNone(extract_resume_schema("This document has no recognizable resume structure at all."))


class TestVerifyExtraction(unittest.TestCase):
    def test_deterministically_parsed_output_always_verifies_clean(self):
        parsed = extract_resume_schema(_SAMPLE_RESUME)
        from resume_manager.schema import assign_ids
        assign_ids(parsed["work_experience"], "org")
        assign_ids(parsed["education"], "institution")
        raw_text = _SAMPLE_RESUME
        problems = verify_extraction(parsed, raw_text)
        self.assertEqual(problems, [])
