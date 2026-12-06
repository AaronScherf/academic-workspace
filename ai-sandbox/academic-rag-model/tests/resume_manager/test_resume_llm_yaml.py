import unittest

from resume_manager.llm_yaml import parse_llm_yaml


class TestParseLlmYaml(unittest.TestCase):
    def test_parses_plain_yaml(self):
        self.assertEqual(parse_llm_yaml("name: Avery\nrole: Engineer"), {"name": "Avery", "role": "Engineer"})

    def test_strips_code_fence(self):
        self.assertEqual(parse_llm_yaml("```yaml\nname: Avery\n```"), {"name": "Avery"})

    def test_returns_none_on_unrecoverable_invalid_yaml(self):
        self.assertIsNone(parse_llm_yaml("not: [valid: yaml: at all"))

    def test_bare_dash_placeholder_is_quoted_not_a_parse_failure(self):
        # Real, confirmed pattern from a live Ollama response (2026-09-09):
        # the model wrote "location: -" meaning "no value", which raw
        # yaml.safe_load rejects ("sequence entries are not allowed
        # here") because a bare "-" at that position is a sequence-item
        # marker, not a scalar. Sanitized rather than treated as an
        # unrecoverable failure -- retrying the whole slow CPU-only
        # Ollama call for a one-token placeholder is wasteful.
        text = "org: Acme\nlocation: -\nrole: Engineer"
        result = parse_llm_yaml(text)
        self.assertEqual(result, {"org": "Acme", "location": "-", "role": "Engineer"})

    def test_bare_dash_placeholder_inside_nested_mapping(self):
        text = "work_experience:\n  - org: Acme\n    location: -\n    role: Engineer"
        result = parse_llm_yaml(text)
        self.assertEqual(result["work_experience"][0]["location"], "-")

    def test_real_multi_field_response_with_dash_placeholders_parses(self):
        # The exact shape of the real failing response, trimmed to the
        # fields that triggered it.
        text = (
            "contact:\n"
            "  name: Avery Fernwick\n"
            "  location: -\n"
            "  email: -\n"
            "publications:\n"
            "  - title: A Paper\n"
            "    link: -\n"
        )
        result = parse_llm_yaml(text)
        self.assertEqual(result["contact"]["location"], "-")
        self.assertEqual(result["publications"][0]["link"], "-")

    def test_unquoted_value_containing_colon_space_is_quoted_not_a_parse_failure(self):
        # An unquoted venue with a colon and space is invalid YAML.
        # Raw yaml.safe_load rejects this
        # ("mapping values are not allowed here") because YAML treats any
        # unescaped ": " as introducing a nested mapping key, ambiguous
        # with a scalar that happens to contain one.
        text = "title: A Paper\nvenue: Samplebrook Field College: Seed Lab\ndate: 12/2019"
        result = parse_llm_yaml(text)
        self.assertEqual(result["venue"], "Samplebrook Field College: Seed Lab")

    def test_url_value_with_colon_slash_slash_is_not_touched(self):
        # "https://..." has no colon-followed-by-*space*, so it's already
        # unambiguous, valid YAML -- confirm the sanitizer leaves it alone
        # (quoting it would still be harmless, but this proves the
        # sanitizer isn't over-matching every colon in a value).
        text = "link: https://example.com/seed-exchange-surveys"
        result = parse_llm_yaml(text)
        self.assertEqual(result["link"], "https://example.com/seed-exchange-surveys")

    def test_nested_list_item_with_unquoted_colon_value_is_quoted(self):
        text = "publications:\n  - title: A Paper\n    venue: Samplebrook Field College: Seed Lab\n"
        result = parse_llm_yaml(text)
        self.assertEqual(result["publications"][0]["venue"], "Samplebrook Field College: Seed Lab")

    def test_unescaped_apostrophe_in_single_quoted_scalar_is_escaped(self):
        # Real, confirmed pattern from a live Ollama response (2026-09-26):
        # a bullet preserved verbatim from the master contained a real
        # apostrophe ("Samplebrook's garden plots"), which raw
        # yaml.safe_load rejects because a single-quoted YAML scalar must
        # double a literal "'" as "''" -- the model just wrote a plain
        # apostrophe, so the string appeared to end at "Samplebrook'".
        text = (
            "bullets_by_id:\n"
            "  samplebrook-seed-clock-1: ['Developed a model for Samplebrook's garden plots, "
            "to track plant watering.']\n"
        )
        result = parse_llm_yaml(text)
        self.assertEqual(
            result["bullets_by_id"]["samplebrook-seed-clock-1"],
            ["Developed a model for Samplebrook's garden plots, to track plant watering."],
        )

    def test_apostrophe_followed_by_space_is_also_escaped(self):
        # A plural possessive ("seekers' education") puts the apostrophe
        # right before a space rather than a letter -- still ambiguous
        # with a valid closing quote, so it needs the same fix.
        text = "bullets: ['Analyzed asylum seekers' education outcomes using Stata.']"
        result = parse_llm_yaml(text)
        self.assertEqual(result["bullets"], ["Analyzed asylum seekers' education outcomes using Stata."])

    def test_already_correctly_escaped_apostrophe_is_not_double_escaped(self):
        text = "bullets: ['Won''t be double-escaped.']"
        result = parse_llm_yaml(text)
        self.assertEqual(result["bullets"], ["Won't be double-escaped."])

    def test_multiple_bullets_with_apostrophes_in_one_list_all_parse(self):
        text = "bullets: ['Samplebrook's economy.', 'The team's second project.']"
        result = parse_llm_yaml(text)
        self.assertEqual(result["bullets"], ["Samplebrook's economy.", "The team's second project."])
