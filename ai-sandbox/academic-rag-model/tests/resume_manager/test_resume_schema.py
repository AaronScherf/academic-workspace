import unittest

from resume_manager.schema import assign_ids, slugify, verify_entry_fields


class TestSlugify(unittest.TestCase):
    def test_lowercases_and_hyphenates(self):
        self.assertEqual(slugify("Samplebrook, Seed Clock"), "samplebrook-seed-clock")

    def test_empty_input_falls_back_to_entry(self):
        self.assertEqual(slugify("   "), "entry")


class TestAssignIds(unittest.TestCase):
    def test_disambiguates_duplicate_keys_with_ordinals(self):
        entries = [{"org": "Samplebrook Seed Clock"}, {"org": "Samplebrook Seed Clock"}, {"org": "Samplebrook Seed Clock"}]
        assign_ids(entries, "org")
        self.assertEqual([e["id"] for e in entries], ["samplebrook-seed-clock-1", "samplebrook-seed-clock-2", "samplebrook-seed-clock-3"])

    def test_distinct_keys_get_distinct_slugs(self):
        entries = [{"org": "Acme"}, {"org": "Globex"}]
        assign_ids(entries, "org")
        self.assertEqual([e["id"] for e in entries], ["acme-1", "globex-1"])

    def test_existing_ids_prevents_collision_with_the_same_base_slug(self):
        # Real case (spec §12): a new source resume adds a second role at
        # an org already in the master -- the new entry must not reuse
        # "acme-1", which already exists.
        entries = [{"org": "Acme"}]
        assign_ids(entries, "org", existing_ids={"acme-1"})
        self.assertEqual(entries[0]["id"], "acme-2")

    def test_existing_ids_with_no_matching_base_is_unaffected(self):
        entries = [{"org": "Acme"}]
        assign_ids(entries, "org", existing_ids={"globex-1", "globex-2"})
        self.assertEqual(entries[0]["id"], "acme-1")

    def test_no_existing_ids_behaves_like_the_original_bootstrap(self):
        entries = [{"org": "Acme"}, {"org": "Acme"}]
        assign_ids(entries, "org")
        self.assertEqual([e["id"] for e in entries], ["acme-1", "acme-2"])


class TestVerifyEntryFields(unittest.TestCase):
    def test_clean_entry_has_no_problems(self):
        entry = {
            "id": "acme-1", "org": "Acme", "role": "Engineer", "location": "NYC",
            "start_date": "2020", "end_date": "2022", "bullets": ["Did a thing"],
        }
        raw = "Acme\nEngineer\nNYC\n2020 - 2022\nDid a thing"
        problems = verify_entry_fields(entry, raw, ["org", "role", "location", "start_date", "end_date"], ["bullets"])
        self.assertEqual(problems, [])

    def test_empty_required_field_is_flagged(self):
        entry = {"id": "acme-1", "org": "Acme", "role": "", "location": "NYC", "start_date": "2020", "end_date": "2022"}
        raw = "Acme\nNYC\n2020 - 2022"
        problems = verify_entry_fields(entry, raw, ["org", "role", "location", "start_date", "end_date"])
        self.assertTrue(any("role" in p for p in problems))

    def test_untraceable_field_value_is_flagged(self):
        entry = {
            "id": "acme-1", "org": "Acme", "role": "Engineer", "location": "Los Angeles",
            "start_date": "2020", "end_date": "2022",
        }
        raw = "Acme\nEngineer\nNYC\n2020 - 2022"
        problems = verify_entry_fields(entry, raw, ["org", "role", "location", "start_date", "end_date"])
        self.assertTrue(any("location" in p for p in problems))

    def test_present_end_date_is_never_flagged_as_untraceable(self):
        entry = {
            "id": "acme-1", "org": "Acme", "role": "Engineer", "location": "NYC",
            "start_date": "2020", "end_date": "Present",
        }
        raw = "Acme\nEngineer\nNYC\n2020"
        problems = verify_entry_fields(entry, raw, ["org", "role", "location", "start_date", "end_date"])
        self.assertEqual(problems, [])

    def test_untraceable_list_item_is_flagged(self):
        entry = {"id": "acme-1", "bullets": ["Did a thing that never appears in the raw text"]}
        raw = "Acme\nEngineer"
        problems = verify_entry_fields(entry, raw, [], ["bullets"])
        self.assertTrue(any("bullets" in p for p in problems))

    def test_mid_word_line_wrap_in_raw_text_is_not_flagged(self):
        # Real, confirmed false positive against the actual resume
        # bootstrap (2026-09-09): the source PDF line-wraps mid-sentence
        # ("...randomized control\ntrial to evaluate..."), and the LLM
        # correctly joins it into flowing prose with a single space. A
        # literal substring check flags this as "invented" even though
        # every word is faithfully preserved.
        entry = {"id": "acme-1", "bullets": ["...randomized control trial to evaluate..."]}
        raw = "...randomized control\ntrial to evaluate..."
        problems = verify_entry_fields(entry, raw, [], ["bullets"])
        self.assertEqual(problems, [])

    def test_non_breaking_space_and_double_spacing_in_raw_text_is_not_flagged(self):
        # Real, confirmed false positive: the source PDF's text layer uses
        # non-breaking spaces and doubled spacing between words in some
        # sections ("Natural\xa0\xa0Language\xa0\xa0Processing"), which the
        # LLM correctly normalizes to single ordinary spaces.
        entry = {"id": "s-1", "category": "x", "items": ["Natural Language Processing"]}
        raw = "Natural\xa0\xa0Language\xa0\xa0Processing"
        problems = verify_entry_fields(entry, raw, [], ["items"])
        self.assertEqual(problems, [])

    def test_capitalization_difference_is_not_flagged(self):
        # Real, confirmed false positive: the LLM capitalized the first
        # letter of an extracted description sentence
        # ("in partnership..." -> "In partnership...") -- faithful
        # content, trivial cosmetic normalization.
        entry = {"id": "a-1", "description": "In partnership with Samplebrook Seed Clock"}
        raw = "Garden Education Fellow (in partnership with Samplebrook Seed Clock)"
        problems = verify_entry_fields(entry, raw, ["description"])
        self.assertEqual(problems, [])

    def test_zero_width_space_embedded_in_raw_words_is_not_flagged(self):
        # Real, confirmed false positive against the actual resume
        # bootstrap (2026-09-09): the Skills section's raw text embeds a
        # zero-width space (U+200B) between words ("Natural ​Language
        # ​Processing"). U+200B is Unicode category Cf (format), not
        # Zs (separator), so Python's \s regex -- and therefore the plain
        # whitespace-collapse normalization -- does not match it; it must
        # be stripped explicitly.
        entry = {"id": "s-1", "category": "x", "items": ["Natural Language Processing"]}
        raw = "Natural ​Language ​Processing"
        problems = verify_entry_fields(entry, raw, [], ["items"])
        self.assertEqual(problems, [])

    def test_not_specified_placeholder_is_never_flagged_as_untraceable(self):
        # Real, confirmed case against the actual resume bootstrap
        # (2026-09-09): the source resume prints ONE date range against
        # the employer line, covering three sequential sub-roles, with no
        # per-role dates to extract for two of them -- and no contact
        # info (email/links) anywhere in the extracted text at all. The
        # model honestly wrote "Not specified" rather than fabricating or
        # misplacing a value (the exact failure mode Revision 2 was built
        # to prevent) -- this must be accepted, not flagged, the same way
        # "Present" already is for end_date specifically.
        entry = {"id": "acme-1", "org": "Acme", "role": "Engineer", "location": "NYC",
                  "start_date": "Not specified", "end_date": "Not specified"}
        raw = "Acme\nEngineer\nNYC"
        problems = verify_entry_fields(entry, raw, ["org", "role", "location", "start_date", "end_date"])
        self.assertEqual(problems, [])

    def test_not_specified_placeholder_still_counts_as_present_not_empty(self):
        entry = {"id": "acme-1", "org": "Acme", "role": "Not specified"}
        raw = "Acme"
        problems = verify_entry_fields(entry, raw, ["org", "role"])
        self.assertEqual(problems, [])

    def test_genuinely_fabricated_value_is_still_flagged_despite_normalization(self):
        entry = {"id": "acme-1", "role": "Chief Executive Officer"}
        raw = "Acme\nSenior Engineer\n2020"
        problems = verify_entry_fields(entry, raw, ["role"])
        self.assertTrue(any("role" in p for p in problems))
