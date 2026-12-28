import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import MagicMock, patch

# Stub Marker before importing convert_textbook so these pure-logic tests
# can run without Marker or a GPU.
for _mod in ("marker", "marker.converters", "marker.converters.pdf", "marker.models", "marker.output"):
    sys.modules.setdefault(_mod, MagicMock())

from pypdf import PdfReader, PdfWriter

# When torch is missing, stub it only during this import so other libraries
# such as SciPy never see it. The textbook module retains the stub.
if importlib.util.find_spec("torch") is None:
    torch_stub = MagicMock()
    torch_stub.cuda.is_available.return_value = False
    sys.modules["torch"] = torch_stub
    try:
        from pipelines.convert_textbook import convert_textbook as ct
    finally:
        sys.modules.pop("torch", None)
else:
    from pipelines.convert_textbook import convert_textbook as ct


class TestPageRange(unittest.TestCase):
    def test_parse_is_zero_based_and_inclusive(self):
        self.assertEqual(ct.parse_page_range("20-169"), (20, 169))
        self.assertEqual(ct.parse_page_range(" 5 : 5 "), (5, 5))

    def test_parse_rejects_bad_input(self):
        for bad in ("", "20", "a-b", "30-10", "-5-9"):
            with self.assertRaises(ValueError):
                ct.parse_page_range(bad)

    def test_chunks_cover_the_range_with_absolute_indices(self):
        self.assertEqual(ct.range_chunk_boundaries(20, 169, 150), [(20, 170)])
        self.assertEqual(ct.range_chunk_boundaries(470, 619, 100), [(470, 570), (570, 620)])
        self.assertEqual(ct.range_chunk_boundaries(3, 3, 150), [(3, 4)])


class TestLlmBibliographicInfo(unittest.TestCase):
    def _run(self, response_text):
        client = MagicMock()
        client.models.generate_content.return_value = MagicMock(text=response_text)
        genai = MagicMock()
        genai.Client.return_value = client
        google = MagicMock(genai=genai)
        with patch.dict(sys.modules, {"google": google, "google.genai": genai}), \
                patch.object(ct, "resolve_vertex_project", return_value="proj", create=True):
            out = ct.extract_bibliographic_info_via_llm("title page", "proj", "global", "gemini-3.8-flash")
        return out, client

    def test_numeric_year_is_kept_and_thinking_level_is_low(self):
        out, client = self._run('{"title": "T", "author": "A B", "year": 2019}')
        self.assertEqual(out, {"title": "T", "author": "A B", "year": "2019"})
        config = client.models.generate_content.call_args.kwargs["config"]
        self.assertEqual(config["thinking_config"], {"thinking_level": "low"})

    def test_string_year_is_unchanged(self):
        out, _ = self._run('{"title": "T", "author": "A", "year": "1988"}')
        self.assertEqual(out["year"], "1988")


class TestConverterVersions(unittest.TestCase):
    def test_reports_versions_and_none_for_missing_packages(self):
        fake = {"marker-pdf": "2.2.1", "surya-ocr": "0.24.1"}

        def version_fn(name):
            if name not in fake:
                raise KeyError(name)
            return fake[name]

        out = ct.collect_converter_versions(("marker-pdf", "surya-ocr", "indra-ocr"), version_fn)
        self.assertEqual(out, {"marker-pdf": "2.2.1", "surya-ocr": "0.24.1", "indra-ocr": None})


def _blank_pdf_reader(num_pages):
    writer = PdfWriter()
    for _ in range(num_pages):
        writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)
    buf.seek(0)
    return PdfReader(buf)


_FOUR_PAGES = "".join(f"<!-- page {p} -->\n\ntext\n\n" for p in range(4))


class TestLoadOrComputeBoundariesCorruptRunConfig(unittest.TestCase):
    # Issue #3: a corrupt/truncated run_config.json hit the same silent
    # except-pass as the old-format case, but never got the stale-chunk-
    # clearing treatment the old-format case does -- risking a duplicate-
    # content merge if the recomputed boundaries differ (the probe is
    # documented as potentially nondeterministic).

    def test_corrupt_run_config_clears_stale_chunks_before_recompute(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint_dir = os.path.join(tmp, "marker_checkpoints", "book")
            chunks_dir = os.path.join(checkpoint_dir, "chunks")
            os.makedirs(chunks_dir)
            stale_chunk = os.path.join(chunks_dir, "00000_00010.md")
            with open(stale_chunk, "w") as f:
                f.write("stale content from an old boundary scheme")

            run_config_path = os.path.join(checkpoint_dir, "run_config.json")
            with open(run_config_path, "w") as f:
                f.write("{not valid json")  # corrupt/truncated

            with patch.object(ct, "compute_chunk_boundaries", return_value=([(0, 20)], 3, 20)):
                boundaries, folio_offset, folio_start_page = ct._load_or_compute_boundaries(
                    run_config_path, MagicMock(), MagicMock(), tmp, 20, 150, 20, 5, True,
                )

            self.assertEqual(boundaries, [(0, 20)])
            self.assertFalse(os.path.exists(stale_chunk), "stale chunk from the old scheme should be discarded")

    def test_missing_boundaries_key_still_clears_stale_chunks(self):
        # The pre-existing old-format-file behavior, confirmed unbroken by
        # the fix above.
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint_dir = os.path.join(tmp, "marker_checkpoints", "book")
            chunks_dir = os.path.join(checkpoint_dir, "chunks")
            os.makedirs(chunks_dir)
            stale_chunk = os.path.join(chunks_dir, "00000_00010.md")
            with open(stale_chunk, "w") as f:
                f.write("stale")

            run_config_path = os.path.join(checkpoint_dir, "run_config.json")
            with open(run_config_path, "w") as f:
                json.dump({"chunk_size": 150}, f)  # old format, no "boundaries" key

            with patch.object(ct, "compute_chunk_boundaries", return_value=([(0, 20)], None, 20)):
                ct._load_or_compute_boundaries(
                    run_config_path, MagicMock(), MagicMock(), tmp, 20, 150, 20, 5, True,
                )

            self.assertFalse(os.path.exists(stale_chunk))

    def test_valid_run_config_is_used_without_recomputing(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint_dir = os.path.join(tmp, "marker_checkpoints", "book")
            os.makedirs(checkpoint_dir)
            run_config_path = os.path.join(checkpoint_dir, "run_config.json")
            with open(run_config_path, "w") as f:
                json.dump({"boundaries": [[0, 10], [10, 20]], "folio_offset": 2, "folio_start_page": 10}, f)

            with patch.object(ct, "compute_chunk_boundaries") as mock_compute:
                boundaries, folio_offset, folio_start_page = ct._load_or_compute_boundaries(
                    run_config_path, MagicMock(), MagicMock(), tmp, 20, 150, 20, 5, True,
                )

            mock_compute.assert_not_called()
            self.assertEqual(boundaries, [(0, 10), (10, 20)])
            self.assertEqual(folio_offset, 2)

    def test_writes_run_config_atomically_no_leftover_tmp_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint_dir = os.path.join(tmp, "marker_checkpoints", "book")
            os.makedirs(checkpoint_dir)
            run_config_path = os.path.join(checkpoint_dir, "run_config.json")

            with patch.object(ct, "compute_chunk_boundaries", return_value=([(0, 20)], 3, 20)):
                ct._load_or_compute_boundaries(
                    run_config_path, MagicMock(), MagicMock(), tmp, 20, 150, 20, 5, True,
                )

            self.assertTrue(os.path.exists(run_config_path))
            with open(run_config_path) as f:
                saved = json.load(f)
            self.assertEqual(saved["boundaries"], [[0, 20]])
            leftover_tmp = [f for f in os.listdir(checkpoint_dir) if f.endswith(".tmp")]
            self.assertEqual(leftover_tmp, [])


class TestProbeAndShiftBoundaryShiftCap(unittest.TestCase):
    # Issue #4a: `while shifted <= max_shift` permits max_shift + 1 shifts.

    def test_never_shifts_more_than_max_shift_times(self):
        reader = _blank_pdf_reader(30)
        converter = MagicMock(return_value="rendered")
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(ct, "text_from_rendered", return_value=("some text", None, None)), \
             patch.object(ct, "_page_looks_unterminated", return_value=True):
            end_page = ct.probe_and_shift_boundary(
                converter, reader, tmp, candidate_end_page=10, max_shift=3, hard_limit_page=25,
            )
        self.assertEqual(end_page, 13)  # exactly 3 shifts from 10, never 4


class TestProcessPageRangeFallbackRatio(unittest.TestCase):
    # Real, repeatedly-confirmed incident this session: when the local
    # Marker/VLM inference server dies mid-run, every page in a chunk falls
    # back to raw PyPDF text extraction, producing a chunk 10-100x smaller
    # than its neighbors -- caught only by manually eyeballing chunk file
    # sizes after the fact. process_page_range now reports what fraction of
    # a chunk's pages took that fallback path, so callers can detect this
    # automatically instead.

    def test_ratio_reflects_fraction_of_pages_that_hit_pypdf_fallback(self):
        reader = _blank_pdf_reader(4)
        # Whole-chunk call fails immediately (forcing per-page recovery);
        # of the 4 individual pages, 2 also fail (raw PyPDF fallback) and 2
        # succeed via the per-page VLM retry.
        converter = MagicMock(side_effect=[
            RuntimeError("whole chunk failed"),
            RuntimeError("page 0 failed"),
            RuntimeError("page 1 failed"),
            "rendered-2",
            "rendered-3",
        ])
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(ct, "text_from_rendered", return_value=("page text", {}, {})), \
             patch.object(ct, "remap_page_markers", side_effect=lambda text, *a, **kw: text), \
             patch.object(ct, "remap_image_links", side_effect=lambda text, *a, **kw: text), \
             patch.object(ct, "tag_single_page", side_effect=lambda text, *a, **kw: text):
            images_dir = os.path.join(tmp, "images")
            os.makedirs(images_dir)
            chunk_text, chunk_meta, hit_exception, ratio = ct.process_page_range(
                converter, reader, tmp, 0, 4, images_dir,
                chunk_timeout_s=30, page_timeout_s=30, folio_offset=None, folio_start_page=4,
            )

        self.assertTrue(hit_exception)
        self.assertEqual(ratio, 0.5)

    def test_ratio_is_zero_when_whole_chunk_succeeds(self):
        reader = _blank_pdf_reader(3)
        converter = MagicMock(return_value="rendered")
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(ct, "text_from_rendered", return_value=("page text", {}, {})), \
             patch.object(ct, "remap_page_markers", side_effect=lambda text, *a, **kw: text), \
             patch.object(ct, "remap_image_links", side_effect=lambda text, *a, **kw: text):
            images_dir = os.path.join(tmp, "images")
            os.makedirs(images_dir)
            _, _, hit_exception, ratio = ct.process_page_range(
                converter, reader, tmp, 0, 3, images_dir,
                chunk_timeout_s=30, page_timeout_s=30, folio_offset=None, folio_start_page=3,
            )

        self.assertFalse(hit_exception)
        self.assertEqual(ratio, 0.0)


class TestChunkIsDegraded(unittest.TestCase):
    def test_majority_fallback_is_degraded(self):
        self.assertTrue(ct.chunk_is_degraded(0.75))

    def test_exactly_half_is_not_degraded(self):
        # A tight cluster of hard pages recovering via the normal per-page
        # fallback path is tolerated -- only a clear majority indicates the
        # inference server itself is dead.
        self.assertFalse(ct.chunk_is_degraded(0.5))

    def test_zero_is_not_degraded(self):
        self.assertFalse(ct.chunk_is_degraded(0.0))


class TestComputeChunkBoundariesBootstrapCleanupAndTimeouts(unittest.TestCase):
    # Issue #4: _boundary_bootstrap_images is never cleaned up (accumulates
    # across a whole batch), and the bootstrap process_page_range call
    # hardcodes chunk_timeout_s=1800/page_timeout_s=240 instead of honoring
    # the user's --chunk-timeout/--page-timeout overrides.

    def _run(self, tmp, chunk_timeout_s=1800, page_timeout_s=240):
        reader = _blank_pdf_reader(30)
        converter = MagicMock()
        with patch.object(ct, "process_page_range", return_value=("front matter text", {}, False, 0.0)) as mock_ppr, \
             patch.object(ct.chapter_index, "get_all_outline_entries", return_value=[]), \
             patch.object(ct.chapter_index, "parse_printed_toc", return_value=[]), \
             patch.object(ct.chapter_index, "bootstrap_chapter_index_from_front_matter", return_value=([], None)), \
             patch.object(ct.chapter_index, "pack_chapters_into_chunks", return_value=[(0, 30)]), \
             patch.object(ct.chapter_index, "resolve_probe_boundaries", return_value=[(0, 30)]):
            ct.compute_chunk_boundaries(
                converter, reader, tmp, 30, 150, 20, 5, True,
                chunk_timeout_s=chunk_timeout_s, page_timeout_s=page_timeout_s,
            )
        return mock_ppr

    def test_bootstrap_images_dir_is_cleaned_up_after_use(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._run(tmp)
            images_dir = os.path.join(tmp, "marker_checkpoints", "_boundary_bootstrap_images")
            self.assertFalse(os.path.exists(images_dir), "bootstrap scratch images should not persist after use")

    def test_custom_timeouts_are_threaded_through_not_hardcoded(self):
        with tempfile.TemporaryDirectory() as tmp:
            mock_ppr = self._run(tmp, chunk_timeout_s=99, page_timeout_s=17)
            _, kwargs = mock_ppr.call_args
            self.assertEqual(kwargs["chunk_timeout_s"], 99)
            self.assertEqual(kwargs["page_timeout_s"], 17)


class TestFindExistingOutputByFileId(unittest.TestCase):
    # The index card check alone is unreliable in the actual deployment:
    # running on the GCP VM (Step 3.3), the source-indexer needs
    # GEMINI_API_KEY and a real local academic-hub checkout, neither of
    # which exist there, so it silently no-ops every time and no index card
    # is ever written to find. raw_output (GCS or local) is what's actually
    # durable in that environment -- this is the check keyed on that instead.

    def test_local_output_finds_matching_file_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            book_dir = os.path.join(tmp, "Hansen_Econometrics_2022")
            os.makedirs(book_dir)
            metadata_path = os.path.join(book_dir, "Hansen_Econometrics_2022_metadata.json")
            with open(metadata_path, "w", encoding="utf-8") as f:
                json.dump({"source_pdf_file_id": "fid1"}, f)

            found = ct.find_existing_output_by_file_id(tmp, "fid1")
            self.assertEqual(found, book_dir)

    def test_local_output_found_by_short_metadata_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            book_dir = os.path.join(tmp, "Hansen_Econometrics_2022")
            os.makedirs(book_dir)
            with open(os.path.join(book_dir, "metadata.json"), "w", encoding="utf-8") as f:
                json.dump({"source_pdf_file_id": "fid1"}, f)

            self.assertEqual(ct.find_existing_output_by_file_id(tmp, "fid1"), book_dir)

    def test_gcs_listing_uses_one_pattern_for_both_metadata_names(self):
        list_result = MagicMock(returncode=0, stdout="gs://bucket/processed_outputs/Book_2022/metadata.json\n")
        cat_result = MagicMock(returncode=0, stdout=json.dumps({"source_pdf_file_id": "fid1"}))
        with patch.object(ct.subprocess, "run", side_effect=[list_result, cat_result]) as run:
            found = ct.find_existing_output_by_file_id("gs://bucket/processed_outputs", "fid1")
        self.assertEqual(found, "gs://bucket/processed_outputs/Book_2022")
        listed = run.call_args_list[0].args[0]
        # One pattern for both names: `gcloud storage ls` fails if any pattern it is given matches nothing.
        self.assertIn("gs://bucket/processed_outputs/**/*metadata.json", listed)

    def test_local_output_no_match_returns_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            book_dir = os.path.join(tmp, "SomeOtherBook_2020")
            os.makedirs(book_dir)
            with open(os.path.join(book_dir, "SomeOtherBook_2020_metadata.json"), "w", encoding="utf-8") as f:
                json.dump({"source_pdf_file_id": "different-fid"}, f)

            found = ct.find_existing_output_by_file_id(tmp, "fid1")
            self.assertIsNone(found)

    def test_empty_local_output_dir_returns_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            found = ct.find_existing_output_by_file_id(tmp, "fid1")
            self.assertIsNone(found)

    def test_gcs_output_finds_matching_file_id(self):
        list_result = MagicMock(returncode=0, stdout="gs://bucket/processed_outputs/Hansen_Econometrics_2022/Hansen_Econometrics_2022_metadata.json\n")
        cat_result = MagicMock(returncode=0, stdout=json.dumps({"source_pdf_file_id": "fid1"}))
        with patch.object(ct.subprocess, "run", side_effect=[list_result, cat_result]):
            found = ct.find_existing_output_by_file_id("gs://bucket/processed_outputs", "fid1")
        self.assertEqual(found, "gs://bucket/processed_outputs/Hansen_Econometrics_2022")

    def test_gcs_output_no_uploads_yet_returns_none(self):
        list_result = MagicMock(returncode=1, stdout="", stderr="One or more URLs matched no objects.")
        with patch.object(ct.subprocess, "run", return_value=list_result):
            found = ct.find_existing_output_by_file_id("gs://bucket/processed_outputs", "fid1")
        self.assertIsNone(found)

    def test_gcs_output_non_matching_file_id_returns_none(self):
        list_result = MagicMock(returncode=0, stdout="gs://bucket/processed_outputs/Other_2020/Other_2020_metadata.json\n")
        cat_result = MagicMock(returncode=0, stdout=json.dumps({"source_pdf_file_id": "different-fid"}))
        with patch.object(ct.subprocess, "run", side_effect=[list_result, cat_result]):
            found = ct.find_existing_output_by_file_id("gs://bucket/processed_outputs", "fid1")
        self.assertIsNone(found)


class TestCleanupStaleRenamedOutput(unittest.TestCase):
    # Real, confirmed incident: two "UnknownAuthor_..." folders, from before
    # this pipeline had a filename-based naming tier, were left orphaned in
    # both the local download and the GCS bucket after later runs derived
    # better names ("Hansen_Econometrics_2022"-style) for the same two
    # books -- delete_existing_gcs_output() only ever replaces a prior
    # upload at the *exact* current folder name, so a rename between runs
    # left the old name behind forever instead of being cleaned up.

    def test_removes_local_output_under_a_different_stale_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            stale_dir = os.path.join(tmp, "UnknownAuthor_Econometrics_0000")
            os.makedirs(stale_dir)
            with open(os.path.join(stale_dir, "UnknownAuthor_Econometrics_0000_metadata.json"), "w", encoding="utf-8") as f:
                json.dump({"source_pdf_file_id": "fid1"}, f)

            ct.cleanup_stale_renamed_output(tmp, "fid1", "Hansen_Econometrics_2022", is_gcs_output=False)

            self.assertFalse(os.path.exists(stale_dir))

    def test_does_nothing_when_stale_name_matches_current_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            book_dir = os.path.join(tmp, "Hansen_Econometrics_2022")
            os.makedirs(book_dir)
            with open(os.path.join(book_dir, "Hansen_Econometrics_2022_metadata.json"), "w", encoding="utf-8") as f:
                json.dump({"source_pdf_file_id": "fid1"}, f)

            ct.cleanup_stale_renamed_output(tmp, "fid1", "Hansen_Econometrics_2022", is_gcs_output=False)

            self.assertTrue(os.path.exists(book_dir), "should not delete the current, correctly-named output")

    def test_does_nothing_when_no_prior_output_exists(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Should not raise even though nothing is there yet.
            ct.cleanup_stale_renamed_output(tmp, "fid1", "Hansen_Econometrics_2022", is_gcs_output=False)

    def test_removes_gcs_output_under_a_different_stale_name(self):
        list_result = MagicMock(returncode=0, stdout="gs://bucket/processed_outputs/UnknownAuthor_Econometrics_0000/UnknownAuthor_Econometrics_0000_metadata.json\n")
        cat_result = MagicMock(returncode=0, stdout=json.dumps({"source_pdf_file_id": "fid1"}))
        rm_result = MagicMock(returncode=0)
        with patch.object(ct.subprocess, "run", side_effect=[list_result, cat_result, rm_result]) as mock_run:
            ct.cleanup_stale_renamed_output(
                "gs://bucket/processed_outputs", "fid1", "Hansen_Econometrics_2022", is_gcs_output=True,
            )
        rm_call = mock_run.call_args_list[-1]
        self.assertEqual(rm_call.args[0][:3], ["gcloud", "storage", "rm"])
        self.assertIn("gs://bucket/processed_outputs/UnknownAuthor_Econometrics_0000", rm_call.args[0])


class TestProcessOnePdfSkipsAlreadyConvertedBook(unittest.TestCase):
    # A batch interrupted partway through book 3 of 4, then rerun from the
    # top, used to redo books 1-2 from scratch even though they'd already
    # succeeded and uploaded -- checkpoint_dir is deleted on success (see
    # process_one_pdf's cleanup at the end of a run), so chunk-level resume
    # has nothing left to find for an already-finished book. This is the
    # whole-book skip added ahead of that, keyed on the index card that's
    # only ever written after a book's conversion actually succeeded.

    def test_skips_and_returns_early_when_index_card_already_exists(self):
        with tempfile.TemporaryDirectory() as tmp:
            input_pdf = os.path.join(tmp, "some_book.pdf")
            with open(input_pdf, "wb") as f:
                f.write(b"%PDF-1.4 fake bytes, only ever hashed in this test, never parsed")

            fake_card = {"path": "processed_outputs/Hansen_Econometrics_2022/Hansen_Econometrics_2022.md"}
            with patch.object(ct, "find_card_by_file_id", return_value=("econ-101", fake_card)) as mock_find, \
                 patch.object(ct, "PdfReader") as mock_reader:
                result = ct.process_one_pdf(
                    converter=MagicMock(), raw_input=input_pdf, raw_output=tmp,
                    workspace=tmp, args=MagicMock(),
                )

            self.assertEqual(result, fake_card["path"])
            mock_reader.assert_not_called()
            mock_find.assert_called_once()

    def test_skips_via_output_dir_when_no_index_card_but_output_already_exists(self):
        # The realistic case on the GCP VM: the indexer never wrote a card
        # there (no GEMINI_API_KEY, no local academic-hub), but the book's
        # own output IS already sitting under raw_output from an earlier,
        # interrupted-later run of this same batch.
        with tempfile.TemporaryDirectory() as tmp:
            input_pdf = os.path.join(tmp, "some_book.pdf")
            with open(input_pdf, "wb") as f:
                f.write(b"%PDF-1.4 fake bytes, only ever hashed in this test, never parsed")

            output_dir = os.path.join(tmp, "output")
            book_dir = os.path.join(output_dir, "Hansen_Econometrics_2022")
            os.makedirs(book_dir)
            file_id = ct.compute_file_id(input_pdf)
            with open(os.path.join(book_dir, "Hansen_Econometrics_2022_metadata.json"), "w", encoding="utf-8") as f:
                json.dump({"source_pdf_file_id": file_id}, f)

            with patch.object(ct, "find_card_by_file_id", return_value=None), \
                 patch.object(ct, "PdfReader") as mock_reader:
                result = ct.process_one_pdf(
                    converter=MagicMock(), raw_input=input_pdf, raw_output=output_dir,
                    workspace=tmp, args=MagicMock(),
                )

            self.assertEqual(result, book_dir)
            mock_reader.assert_not_called()

    def test_proceeds_normally_when_nothing_already_converted(self):
        # Not a full end-to-end run (that needs a real batch of mocks this
        # test doesn't set up) -- just confirms both skip checks are a no-op
        # when there's genuinely nothing to skip, i.e. PdfReader IS reached.
        with tempfile.TemporaryDirectory() as tmp:
            input_pdf = os.path.join(tmp, "some_book.pdf")
            with open(input_pdf, "wb") as f:
                f.write(b"not a real pdf, just needs to exist and be hashable")

            output_dir = os.path.join(tmp, "output")
            os.makedirs(output_dir)

            with patch.object(ct, "find_card_by_file_id", return_value=None), \
                 patch.object(ct, "PdfReader", side_effect=RuntimeError("reached PdfReader, as expected")):
                with self.assertRaises(RuntimeError):
                    ct.process_one_pdf(
                        converter=MagicMock(), raw_input=input_pdf, raw_output=output_dir,
                        workspace=tmp, args=MagicMock(),
                    )


class TestRepairEmptyPages(unittest.TestCase):
    # surya swallows a dead inference server's errors, so Marker "succeeds"
    # with empty pages: no exception and a 0% fallback ratio.

    CHUNK = "<!-- page 0 -->\n\na\n\n<!-- page 1 -->\n\n<!-- page 2 -->\n\nc\n\n<!-- page 3 -->\n\nd"

    def _run(self, chunk_text, retry_texts, blank=(), end=4, max_empty=3):
        converter = MagicMock(return_value="rendered")
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(ct, "text_from_rendered", side_effect=[(t, {}, {}) for t in retry_texts]), \
             patch.object(ct.page_audit, "is_blank_page", side_effect=lambda _r, p: p in blank):
            text, unresolved = ct.repair_empty_pages(
                converter, _blank_pdf_reader(end), tmp, chunk_text, 0, end, tmp,
                page_timeout_s=30, folio_offset=None, folio_start_page=end, max_empty_pages=max_empty,
            )
        return text, unresolved, converter

    def test_retry_fills_an_empty_page(self):
        text, unresolved, _ = self._run(self.CHUNK, ["{0}" + "-" * 48 + "\n\nrecovered"])
        self.assertEqual(unresolved, [])
        self.assertIn("recovered", text)
        self.assertEqual(ct.page_audit.empty_pages(text, 0, 4), [])

    def test_blank_source_pages_are_not_retried(self):
        _, unresolved, converter = self._run(self.CHUNK, [], blank={1})
        self.assertEqual(unresolved, [])
        converter.assert_not_called()

    def test_a_page_that_stays_empty_is_flagged_not_silent(self):
        text, unresolved, _ = self._run(self.CHUNK, [""])
        self.assertEqual(unresolved, [1])
        self.assertIn(ct.page_audit.UNCONVERTED_FLAG, text)

    def test_stops_retrying_once_over_the_limit(self):
        _, unresolved, converter = self._run("", [""] * 20, end=20)
        self.assertEqual(unresolved, list(range(20)))
        self.assertEqual(converter.call_count, 4)


class TestProcessOnePdfAbortsOnDegradedChunk(unittest.TestCase):
    # The safety property behind the fix: process_one_pdf must never
    # checkpoint a chunk as done when process_page_range reports the local
    # inference server was effectively dead for it -- but a lone hard page
    # recovering through the normal per-page fallback (low ratio) must NOT
    # abort the run.

    def _setup(self, tmp):
        input_pdf = os.path.join(tmp, "some_book.pdf")
        with open(input_pdf, "wb") as f:
            f.write(b"not a real pdf, just needs to exist and be hashable")
        output_dir = os.path.join(tmp, "output")
        os.makedirs(output_dir)
        reader = _blank_pdf_reader(4)
        args = MagicMock(chunk_timeout=30, page_timeout=30, max_empty_pages=3)
        return input_pdf, output_dir, reader, args

    def test_aborts_before_writing_done_marker_when_chunk_is_degraded(self):
        with tempfile.TemporaryDirectory() as tmp:
            input_pdf, output_dir, reader, args = self._setup(tmp)

            with patch.object(ct, "find_card_by_file_id", return_value=None), \
                 patch.object(ct, "PdfReader", return_value=reader), \
                 patch.object(ct, "_load_or_compute_boundaries", return_value=([(0, 4)], None, 4)), \
                 patch.object(ct, "process_page_range", return_value=("mostly empty", {}, True, 0.75)):
                with self.assertRaises(SystemExit):
                    ct.process_one_pdf(
                        converter=MagicMock(), raw_input=input_pdf, raw_output=output_dir,
                        workspace=tmp, args=args,
                    )

            done_marker = os.path.join(tmp, "marker_checkpoints", "some_book", "chunks", "00000_00004.done")
            self.assertFalse(os.path.exists(done_marker), "a degraded chunk must never be checkpointed as done")

    def test_aborts_when_marker_succeeds_but_returns_empty_pages(self):
        with tempfile.TemporaryDirectory() as tmp:
            input_pdf, output_dir, reader, args = self._setup(tmp)

            with patch.object(ct, "find_card_by_file_id", return_value=None), \
                 patch.object(ct, "PdfReader", return_value=reader), \
                 patch.object(ct, "_load_or_compute_boundaries", return_value=([(0, 4)], None, 4)), \
                 patch.object(ct, "process_page_range", return_value=("", {}, False, 0.0)), \
                 patch.object(ct, "text_from_rendered", return_value=("", {}, {})), \
                 patch.object(ct.page_audit, "is_blank_page", return_value=False):
                with self.assertRaises(SystemExit):
                    ct.process_one_pdf(
                        converter=MagicMock(), raw_input=input_pdf, raw_output=output_dir,
                        workspace=tmp, args=args,
                    )

            done_marker = os.path.join(tmp, "marker_checkpoints", "some_book", "chunks", "00000_00004.done")
            self.assertFalse(os.path.exists(done_marker))

    def test_does_not_abort_when_fallback_ratio_is_low(self):
        with tempfile.TemporaryDirectory() as tmp:
            input_pdf, output_dir, reader, args = self._setup(tmp)

            with patch.object(ct, "find_card_by_file_id", return_value=None), \
                 patch.object(ct, "PdfReader", return_value=reader), \
                 patch.object(ct, "_load_or_compute_boundaries", return_value=([(0, 4)], None, 4)), \
                 patch.object(ct, "process_page_range", return_value=(_FOUR_PAGES, {}, True, 0.25)), \
                 patch.object(ct.gc, "collect", side_effect=RuntimeError("reached post-checkpoint cleanup, as expected")):
                with self.assertRaises(RuntimeError):
                    ct.process_one_pdf(
                        converter=MagicMock(), raw_input=input_pdf, raw_output=output_dir,
                        workspace=tmp, args=args,
                    )

            done_marker = os.path.join(tmp, "marker_checkpoints", "some_book", "chunks", "00000_00004.done")
            self.assertTrue(os.path.exists(done_marker), "a merely-recovered chunk should still be checkpointed")


class TestProcessOnePdfEmitsRamSizingMarkers(unittest.TestCase):
    def _setup(self, tmp):
        input_pdf = os.path.join(tmp, "some_book.pdf")
        with open(input_pdf, "wb") as f:
            f.write(b"not a real pdf, just needs to exist, be hashable, and be sized")
        output_dir = os.path.join(tmp, "output")
        os.makedirs(output_dir)
        reader = _blank_pdf_reader(4)
        args = MagicMock(chunk_timeout=30, page_timeout=30, llm_bib=False, max_empty_pages=3)
        return input_pdf, output_dir, reader, args

    def test_emits_start_marker_with_pages_and_file_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            input_pdf, output_dir, reader, args = self._setup(tmp)
            expected_size = os.path.getsize(input_pdf)
            captured = io.StringIO()
            with patch.object(ct, "find_card_by_file_id", return_value=None), \
                 patch.object(ct, "PdfReader", return_value=reader), \
                 patch.object(ct, "_load_or_compute_boundaries", side_effect=RuntimeError("reached boundaries, as expected")), \
                 redirect_stdout(captured):
                with self.assertRaises(RuntimeError):
                    ct.process_one_pdf(
                        converter=MagicMock(), raw_input=input_pdf, raw_output=output_dir,
                        workspace=tmp, args=args,
                    )
            output = captured.getvalue()
            self.assertIn(f"RAM_SIZING_START book=some_book pages=4 file_size_bytes={expected_size} ts=", output)

    def test_ram_sizing_start_marker_includes_cumulative_totals_across_books(self):
        # Reset module-level counters since they persist across tests in a pytest session.
        ct._cumulative_pages_this_batch = 0
        ct._cumulative_file_size_bytes_this_batch = 0

        with tempfile.TemporaryDirectory() as tmp:
            input_pdf_a, output_dir, reader, args = self._setup(tmp)
            input_pdf_b = os.path.join(tmp, "second_book.pdf")
            with open(input_pdf_b, "wb") as f:
                f.write(b"a second fake pdf, different size from the first one")
            size_a = os.path.getsize(input_pdf_a)
            size_b = os.path.getsize(input_pdf_b)

            captured = io.StringIO()
            with patch.object(ct, "find_card_by_file_id", return_value=None), \
                 patch.object(ct, "PdfReader", return_value=reader), \
                 patch.object(ct, "_load_or_compute_boundaries", side_effect=RuntimeError("reached boundaries, as expected")), \
                 redirect_stdout(captured):
                with self.assertRaises(RuntimeError):
                    ct.process_one_pdf(
                        converter=MagicMock(), raw_input=input_pdf_a, raw_output=output_dir,
                        workspace=tmp, args=args,
                    )
                with self.assertRaises(RuntimeError):
                    ct.process_one_pdf(
                        converter=MagicMock(), raw_input=input_pdf_b, raw_output=output_dir,
                        workspace=tmp, args=args,
                    )
            lines = [l for l in captured.getvalue().splitlines() if l.startswith("RAM_SIZING_START")]
            self.assertEqual(len(lines), 2)

            # First book: cumulative totals equal that book's own totals.
            # Trailing space anchors the match -- without it, "=4" is a
            # substring of "=40"/"=48" too and the assertion would pass
            # even if the wrong number were printed.
            self.assertIn("cumulative_pages_so_far=4 ", lines[0])
            self.assertIn(f"cumulative_file_size_bytes_so_far={size_a}", lines[0])

            # Second book: cumulative totals include both books.
            self.assertIn("cumulative_pages_so_far=8 ", lines[1])
            self.assertIn(f"cumulative_file_size_bytes_so_far={size_a + size_b}", lines[1])

            # New fields come AFTER ts=, not before it -- confirms the
            # existing field order/regex sequence wasn't disturbed.
            self.assertRegex(lines[0], r"file_size_bytes=\d+ ts=\d+ cumulative_pages_so_far=")

    def test_no_ram_sizing_marker_when_book_is_skipped_as_already_converted(self):
        with tempfile.TemporaryDirectory() as tmp:
            input_pdf, output_dir, reader, args = self._setup(tmp)
            fake_card = {"path": "processed_outputs/Hansen_Econometrics_2022/Hansen_Econometrics_2022.md"}
            captured = io.StringIO()
            with patch.object(ct, "find_card_by_file_id", return_value=("econ-101", fake_card)), \
                 patch.object(ct, "PdfReader") as mock_reader, \
                 redirect_stdout(captured):
                ct.process_one_pdf(
                    converter=MagicMock(), raw_input=input_pdf, raw_output=output_dir,
                    workspace=tmp, args=args,
                )
            mock_reader.assert_not_called()
            self.assertNotIn("RAM_SIZING", captured.getvalue())

    def test_emits_end_marker_with_status_success_on_a_successful_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            input_pdf, output_dir, reader, args = self._setup(tmp)
            captured = io.StringIO()
            with patch.object(ct, "find_card_by_file_id", return_value=None), \
                 patch.object(ct, "PdfReader", return_value=reader), \
                 patch.object(ct, "_load_or_compute_boundaries", return_value=([(0, 4)], None, 4)), \
                 patch.object(ct, "process_page_range", return_value=(_FOUR_PAGES, {}, False, 0.0)), \
                 patch.object(ct, "get_gemini_client", return_value=None), \
                 patch.object(ct, "load_dotenv_override"), \
                 redirect_stdout(captured):
                ct.process_one_pdf(
                    converter=MagicMock(), raw_input=input_pdf, raw_output=output_dir,
                    workspace=tmp, args=args,
                )
            output = captured.getvalue()
            self.assertIn("RAM_SIZING_END book=some_book ts=", output)
            self.assertIn("status=success", output)

    def test_gcs_input_records_no_temp_path_and_skips_the_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, output_dir, reader, args = self._setup(tmp)

            def fake_download(uri, local_path):
                with open(local_path, "wb") as f:
                    f.write(b"downloaded bytes")

            with patch.object(ct, "find_card_by_file_id", return_value=None), \
                 patch.object(ct, "download_from_gcs", side_effect=fake_download), \
                 patch.object(ct, "PdfReader", return_value=reader), \
                 patch.object(ct, "_load_or_compute_boundaries", return_value=([(0, 4)], None, 4)), \
                 patch.object(ct, "process_page_range", return_value=(_FOUR_PAGES, {}, False, 0.0)), \
                 patch.object(ct, "get_gemini_client", return_value=MagicMock()), \
                 patch.object(ct, "load_dotenv_override"), \
                 patch.object(ct, "reconcile_and_write") as write_card, \
                 redirect_stdout(io.StringIO()):
                ct.process_one_pdf(
                    converter=MagicMock(), raw_input="gs://bucket/in/some_book.pdf", raw_output=output_dir,
                    workspace=tmp, args=args,
                )
            found = [os.path.join(d, n) for d, _, names in os.walk(output_dir)
                     for n in names if n.endswith("metadata.json")]
            with open(found[0], encoding="utf-8") as f:
                metadata = json.load(f)
            self.assertIsNone(metadata["source_pdf_path"])
            self.assertEqual(metadata["source_pdf_filename"], "some_book.pdf")
            write_card.assert_not_called()

    def test_emits_end_marker_with_status_failed_on_an_unhandled_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            input_pdf, output_dir, reader, args = self._setup(tmp)
            captured = io.StringIO()
            with patch.object(ct, "find_card_by_file_id", return_value=None), \
                 patch.object(ct, "PdfReader", return_value=reader), \
                 patch.object(ct, "_load_or_compute_boundaries", return_value=([(0, 4)], None, 4)), \
                 patch.object(ct, "process_page_range", return_value=(_FOUR_PAGES, {}, False, 0.0)), \
                 patch.object(ct.gc, "collect", side_effect=RuntimeError("reached post-checkpoint cleanup, as expected")), \
                 redirect_stdout(captured):
                with self.assertRaises(RuntimeError):
                    ct.process_one_pdf(
                        converter=MagicMock(), raw_input=input_pdf, raw_output=output_dir,
                        workspace=tmp, args=args,
                    )
            output = captured.getvalue()
            self.assertIn("RAM_SIZING_END book=some_book ts=", output)
            self.assertIn("status=failed", output)

    def test_emits_end_marker_with_status_failed_when_a_chunk_is_degraded(self):
        with tempfile.TemporaryDirectory() as tmp:
            input_pdf, output_dir, reader, args = self._setup(tmp)
            captured = io.StringIO()
            with patch.object(ct, "find_card_by_file_id", return_value=None), \
                 patch.object(ct, "PdfReader", return_value=reader), \
                 patch.object(ct, "_load_or_compute_boundaries", return_value=([(0, 4)], None, 4)), \
                 patch.object(ct, "process_page_range", return_value=("mostly empty", {}, True, 0.75)), \
                 redirect_stdout(captured):
                with self.assertRaises(SystemExit):
                    ct.process_one_pdf(
                        converter=MagicMock(), raw_input=input_pdf, raw_output=output_dir,
                        workspace=tmp, args=args,
                    )
            output = captured.getvalue()
            self.assertIn("RAM_SIZING_END book=some_book ts=", output)
            self.assertIn("status=failed", output)


if __name__ == "__main__":
    unittest.main()


class TestPdfSliceFallback(unittest.TestCase):
    """Greene's PDF defeats pypdf's page copy; Bewley's defeats opening it."""

    def _blank_pdf(self, path, pages=5):
        w = PdfWriter()
        for _ in range(pages):
            w.add_blank_page(width=200, height=200)
        with open(path, "wb") as f:
            w.write(f)

    def test_falls_back_to_pypdfium2_when_pypdf_cannot_copy(self):
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "src.pdf")
            out = os.path.join(d, "slice.pdf")
            self._blank_pdf(src)
            reader = MagicMock()
            reader.pages.__getitem__.side_effect = RecursionError("maximum recursion depth exceeded")
            reader._source_path = src
            with redirect_stdout(io.StringIO()):
                ct.write_pdf_pages(reader, range(1, 4), out)
            self.assertEqual(len(PdfReader(out).pages), 3)

    def test_normal_path_uses_pypdf(self):
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "src.pdf")
            out = os.path.join(d, "slice.pdf")
            self._blank_pdf(src)
            reader = PdfReader(src)
            ct.write_pdf_pages(reader, [0, 4], out)
            self.assertEqual(len(PdfReader(out).pages), 2)

    def test_reraises_when_no_source_path_to_fall_back_on(self):
        reader = MagicMock()
        reader.pages.__getitem__.side_effect = RecursionError("deep")
        reader._source_path = None
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(RecursionError):
                ct.write_pdf_pages(reader, [0], os.path.join(d, "x.pdf"))

    def test_repair_pdf_copy_round_trips_page_count(self):
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "src.pdf")
            self._blank_pdf(src, pages=4)
            repaired = ct.repair_pdf_copy(src, os.path.join(d, "fixed.pdf"))
            self.assertEqual(len(PdfReader(repaired).pages), 4)
