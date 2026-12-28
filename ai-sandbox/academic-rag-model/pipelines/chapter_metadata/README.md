# Chapter metadata

Supply reviewed summaries and reading levels for published textbook chapters.
Run these modules from the project root.

1. Prepare a JSON list with `book`, `chapter_file`, `content_hash`,
   `split_result_id`, `summary`, `level`, `has_solutions` and `evidence`
   for each chapter. Each evidence entry has `supports` (`summary` or
   `has_solutions`), `page` (the PDF index in the chapter marker), and an
   exact `quote`. A complete worked solution needs evidence when
   `has_solutions` is true. The validator takes titles and page ranges from
   the published split and verifies evidence against text with generated
   image descriptions removed.
2. Run `python -m pipelines.chapter_metadata.validate --book-dir BOOK --chapters CHAPTERS --payloads PAYLOADS.json --out VALIDATED.json`.
   Review rejections and compare a sample of summaries and solutions flags
   against the chapter files. The December textbook pilot sampled at least
   five chapters of its first book before proceeding to the next batch.
3. Run `python -m pipelines.chapter_metadata.apply --hub-root HUB --parent PARENT --accepted VALIDATED.json --out PLAN.json`.
   The parent selector is a card ID or a unique path fragment.
4. After approving the embedding count, repeat with `--apply --max-embeddings N`
   and a separate results file. The write replans under the corpus lock and
   uses the supplied metadata without a generation call. Preview passage
   indexing separately with the [Source Indexer](../../core/indexer/).

A re-split can change the split result ID or content hash. Revalidate against
the published files before applying any retained payloads.
