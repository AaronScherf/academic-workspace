# Journal Article Conversion

## Status

2026-12-01. Article PDFs use the notes transcription router. The journal-specific defect check avoids interpreting statistical shorthand as damaged mathematical notation.

Converts academic journal-article PDFs — typically short, born-digital,
publisher-rendered documents — into Markdown by reusing
[`transcribe_notes/transcribe_notes.py`](../transcribe_notes/)'s tiered pipeline directly, unchanged.

## Key file

- `convert_journal_articles.py` — needed almost no new code: `process_pdf()`
  already does exactly what a journal article needs (tiered cost-routing,
  content-hash caching, indexing hook), so this just points it at a
  recursively-walked folder (journal articles live under thematic
  subfolders, e.g. `economics/`, that may nest further — unlike the flat,
  single-level folders the notes pipeline usually sees) with its own
  `known_doc_types={"journal_article"}`. A document over `--max-pages`
  (default 100) is flagged and **skipped entirely** until the owner decides (see "Oversize PDFs" below), never converted — the
  GPU/Marker [`convert_textbook/`](../convert_textbook/) pipeline is the most expensive step
  in this whole project, and it only ever runs on files a human deliberately
  moves into `academic-hub/`'s own folder structure, never something this
  script triggers on its own.

Depends on `core/env/`, `core/indexer/`, and `pipelines/transcribe_notes/` (whose `process_pdf()` it calls
directly). Part of the same growing research corpus as
[`convert_essays/`](../convert_essays/) — see the root [`README.md`](../../README.md) for the
full dependency graph.

## Full usage guide

Companion to [`pipelines/transcribe_notes/README.md`](../transcribe_notes/README.md), for a corpus that's structurally the
same kind of document (a PDF, usually born-digital, no table of contents
worth chapter-chunking) but conceptually different: academic journal
articles rather than course notes. `convert_journal_articles.py` reuses
`pipelines/transcribe_notes/transcribe_notes.py`'s `process_pdf()` completely unchanged -- same
tiered cost-routing (free local extraction, hybrid repair, full
Gemini-vision transcription), same caching, same indexing hook -- just
pointed at a different folder with a different `known_doc_types`.

**Default transport (2026-10-16, literature taxonomy stage 1):** transcription runs through the
Antigravity subscription as task cards, not the paid API. `--driver agent` is the default and a bare
run does nothing and exits 1; use `--driver api` for the old fully metered behaviour. Index-card
summaries and embeddings still use the Gemini API at submit time (small calls); transcription does not.

### Step 1: One-time local setup

Same dependencies as `pipelines/transcribe_notes/transcribe_notes.py` -- no new ones.

```powershell
cd academic-rag-model
pip install google-genai python-dotenv pymupdf pypdf
```

### Step 2: Run it

Recursively finds every `.pdf` under the target folder, however deep its
thematic subfolders go (`journal-articles/economics/paper.pdf`,
`journal-articles/economics/development/paper.pdf`, ...).

```powershell
# 1. Stage task cards for every paper that needs transcription (no API calls)
python -m pipelines.convert_journal_articles.convert_journal_articles --collect --run-id r1
# 2. In Antigravity, follow the contract printed by --bootstrap r1 and fill the cards
python -m pipelines.convert_journal_articles.convert_journal_articles --bootstrap r1
# 3. Validate, write and index. Clean machine-text papers have no cards and convert locally here.
python -m pipelines.convert_journal_articles.convert_journal_articles --submit r1
```

* Cards and page images live in `<index-root>/.agent_work/<run-id>/` (`research/.agent_work/` by default).
  They hold paper text, so that folder is gitignored; never commit it.
* `--submit` leaves a pending or bounced card pending. `--allow-api-fallback` is the explicit, never
  automatic opt-in to finish those via the metered API.
* `--driver api` runs the original single-step metered path. Warn before running it over a large
  batch (project rule: over $1 needs a go-ahead).
* `--backfill-identity` stamps OpenAlex id, DOI, topics and year from each paper's discovery
  `.meta.json` sidecar onto its index card. No transcription, no API calls; papers converted before
  this existed need it once. Newly converted papers are stamped automatically.
  After a `--submit` or an API run (and with `--backfill-identity`) it also links papers that have no sidecar to their
  download-list entry (`manual_identity`): a paper saved by hand gets its sidecar, DOI, year and kind as soon as it is
  indexed. This step is best effort and never fails a conversion; ambiguous and unmatched papers are only counted.
* `--dry-run` works with any driver and needs no flags.

* Defaults to `research/journal-articles` (the folder next to this
  project). Pass `--articles-dir <path>` to point at a different folder.
* Add `--file "some-paper.pdf"` to convert just one file instead of the
  whole corpus.
* Add `--dry-run` first to see which tier each paper would route to
  (and which oversized documents would get flagged) without spending
  any API calls.
* Add `--index-root <path>` to change where the source-indexer's
  `.index/` lives (default: `research/`, sibling of `academic-hub/`,
  same convention `convert_essays/convert_essays.py` uses). Course is derived
  from each paper's path relative to this root, so with the default a
  paper's thematic subfolder (`economics/`, `misc/`, ...) becomes its
  course automatically.
* Add `--max-pages <N>` to change the oversized-document threshold
  (default 100, `oversize.THRESHOLD`). A document over it that has not been
  transcribed yet is flagged and **skipped** -- not converted, not indexed --
  until the owner decides; see "Oversize PDFs" below. This is deliberate: a
  book is not a research paper, and the GPU/Marker textbook pipeline is the
  most expensive part of this whole project. Confirmed real: a 402-page
  monograph briefly sat in `journal-articles/` alongside genuine ~20-page
  papers before this guard existed. A PDF that already has a transcript is
  never flagged.
* Output: `processed_outputs/<name>.md` next to each source PDF (same
  `processed_outputs/`-alongside-the-input convention as the notes
  pipeline), including the `<!-- page N -->` tags and YAML frontmatter
  (`routing`, `model`, `tags: []`, ...) `transcribe_notes.py` always
  produces.

### Oversize PDFs (owner decision)

A PDF over 100 pages with no transcript is recorded in
`<index-root>/.index/oversize_review/decisions.json` (`oversize.py`) with an `OVERSIZE:` warning, and the owner answers
on a review Artifact (project rule in `academic-rag-model/CLAUDE.md`). Apply the answers with
`oversize.apply_decisions(index_root, {rel_path: choice})`:

* `article` -- transcribe it and treat it like a paper (later runs let it through).
* `leave` -- keep the PDF where it is, do not transcribe it, stop warning about it.
* `move` -- move the PDF and its `.meta.json` to `<base>/oversize_PDF/`, which discovery skips. Refuses to overwrite.

### Pending-transcription queue

`--queue` writes `journal-articles/TRANSCRIPTION_QUEUE.md` (no transcription, no API calls) from the disk and the
oversize ledger: PDFs with no `processed_outputs/<name>.md`, in four sections -- ready (short first, with a page total),
ready but long (cleared as `article`), waiting on an owner decision, unreadable. Use the page totals to plan Gemini
subscription quota. The file is generated; rebuild it, do not edit it.

### Running in rounds, and what is skipped

* An agent run transcribes **six pages per document per round**, in strict page order (each card needs the previous
  pages as context). `--submit` writes the pages it received and stages the next card, so a 90-page document needs
  about 15 rounds. Finish a short tail on the paid key with `--submit <run> --file "<name>.pdf" --allow-api-fallback`
  (one document per call; warn first if the estimate passes $1).
* A PDF byte-identical to one already transcribed is **linked** to the existing transcript at no cost.
* Discovery skips folders named `zotero`, `local`, `replication_materials` (a paper's data-and-code package, not
  papers) and `oversize_PDF`.
* Paper folders under `journal-articles/` are reorganised by the research profile (discipline folders, project
  folders, nested sub-folders); see [`agent/literature/profile/README.md`](../../agent/literature/profile/README.md).
  The transcriber's `_pages_cache.json` / `_pages_driver.json` files move with the transcript. A driver record's name is the paper's name cut to 40 characters (`core/env/short_names.py`).

### How it works

Two small, real changes made this reuse possible, both driven by
running against the actual corpus rather than assumed upfront:

* **`known_doc_types` is now a parameter on `process_pdf()`/
  `_write_markdown_and_index()`**, not a hardcoded constant -- mirrors
  the same fix `index_card.py`'s `generate_index_card()` already got
  for `convert_essays/convert_essays.py`. Default is unchanged (academic-hub's
  own vocabulary), so the notes pipeline itself is unaffected; this
  script passes its own `{"journal_article"}` set.
* **`has_reliable_pagination()`'s marker list now recognizes Apache FOP
  and XEP** (RenderX), two real academic-publisher PDF renderers behind
  2 of the first 3 real papers in this corpus -- previously only
  LaTeX/Word/LibreOffice were recognized, so genuinely clean,
  reliably-paginated papers from these renderers were routed to
  expensive full-page vision transcription for no reason. This benefits
  `academic-hub`'s own notes pipeline too, not just this corpus.

**Defect heuristic (updated 2026-10-16):** `page_looks_defective()` was tuned against LaTeX math notes.
This converter now passes `check_math_notation=False` (a bare `R2` or `H1` in a paper is a statistic or
hypothesis label, not a lost exponent). `defect_audit.py` measures the effect per signal without printing
page text: `python -m pipelines.convert_journal_articles.defect_audit --articles-dir <dir> --no-math-notation`.

**Journal routing profile (2026-12-15).** Every journal call passes `journal_profile=True` to `process_pdf()`
(via `_process_kwargs()`; `submit_doc()` must receive the same flag, or the final rerun routes differently from
the staged cards). Do not route journals through the note defaults. Measured on 49 real journal PDFs, the
note gate `has_reliable_pagination()` passed 6: it trusts only LaTeX/Word/FOP-style producer strings, but
journal PDFs carry Elsevier, Acrobat Distiller, Arbortext, PDFlib and similar strings that no list keeps up
with, and 42 went to full-page vision. In agent mode that sends commercial pages verbatim to the model, which
trips its copyright recitation filter. The profile changes three things:
* **Gate:** `has_trusted_journal_pagination()` trusts any PDF unless its `/Creator`/`/Producer` names a messy
  tablet export (`_MESSY_EXPORT_MARKERS`) or OCR software (`_OCR_SCAN_MARKERS`: ABBYY, Paper Capture, ocrmypdf
  and so on). OCR'd reprints stay on vision, since their text layer is OCR output the defect check cannot vouch
  for. Missing metadata is trusted. A new typesetter needs no list edit; a new OCR tool does.
* **Accented prose:** `page_looks_defective(allow_accented_prose=True)` does not count an accented letter that
  follows an ASCII letter (`José`, `Zürich`) or `© § ¶`. It still counts Private Use Area glyphs, `ð Ð Þ þ`
  (Symbol-font parentheses, `ðxÞ` for `(x)`, the most common real corruption signal in this corpus) and
  standalone accents. Do not widen this to all of Latin-1: that hides real math-font corruption. Unicode
  spaces are never counted (`isspace()`).
* **Hybrid threshold:** `_MAX_DEFECT_RATIO_FOR_HYBRID_JOURNAL = 0.15` (notes stay at 0.10), so a paper with a
  few bad pages gets page-level repair instead of whole-document batching. Owner decision.
Remaining limit: papers with real math-font corruption on more than 15% of pages still go to whole-document
batch vision and can still hit the recitation filter (33 of 48 in `voi-trial-design` before the threshold
change). To check a corpus without printing text: `defect_audit --articles-dir <dir> --no-math-notation
--journal-profile`. Tests: `tests/pipelines/transcribe_notes/test_journal_profile.py`. Cards staged before a
routing change must be cleared and re-collected.

**Recitation-blocked cards (2026-12-16).** Gemini's content filter refuses to reproduce some commercial-publisher
pages ("RECITATION: material that resembles existing copyrighted works"); retrying verbatim does not help, and a
bounced card otherwise holds the paper open forever (5 of 49 papers in `voi-trial-design`). Leave those cards
bounced, then run `--submit <run> --keep-local-text-for-bounced`. For each bounced `batch` card of a trusted journal
PDF, the pages keep the PDF's own extracted text (no API calls) and the transcript's frontmatter lists them as
`local_text_pages` (with `driver: local` or `mixed`). Prose and results read fine; math-font glyphs on those pages
(`ðxÞ` for `(x)`) are not repaired, so do not quote formulas from them. It never applies to tier-3 cards or to OCR'd
or messy-export PDFs, and it is an operator choice, not automatic. A bounce for another reason (missing pages) is
treated the same under the flag, so check the worklist before using it.

**Index cards stuck at `needs_indexing` (2026-12-16).** When card generation fails (for example the Gemini call is
blocked from a sandbox), the transcript is still written and its card stays a stub. `--submit` skips papers that
already have a transcript and `index_search rebuild --file` only accepts the `academic_notes/<course>/` layout, so
neither retries these. `python -m pipelines.convert_journal_articles.reindex --index-root <research> --plan` lists
them with no API calls; without `--plan` (and with `--use-paid-key`) it makes one generation call per card under the
corpus write lock, replacing only the stub (DOI and other identity fields stay), saving after each card, and
leaving a failed card's stub in place. `--max-paid` (default 25) refuses a larger run before any call.

Original observation, before that change: `page_looks_defective()`'s
heuristics (tuned against LaTeX-typeset math lecture notes) flag a real,
substantial fraction of pages in every one of the 4 real papers tested
(32-43%) -- enough to push all of them into whole-document Gemini
batching rather than the cheaper hybrid-repair tier. Likely candidates
are citation/footnote/DOI conventions this checker has never seen, not
tuned against academic-paper prose specifically. Not fixed here --
whole-document batching is still correct and still cheap (~$0.02/paper
at real per-page rates) -- but worth knowing this corpus isn't hitting
the free tier as often as its clean PDF metadata alone would suggest.

Recursive discovery (`os.walk`, not a flat `os.listdir`) is the one other
real difference from `pipelines/transcribe_notes/transcribe_notes.py`'s own `discover_pdf_files` --
journal articles live under thematic subfolders from the start, and may
nest further, unlike academic-hub's flat per-category PDF folders.

No chunking, page markers, or indexing changes beyond `known_doc_types` --
everything downstream (`core.indexer.chunk_index`, `core.indexer.index_search`)
already works unmodified once a `journal_article`-typed card exists,
the same way it did for essays.

## Requirements

- **Python packages** — PyMuPDF, pypdf, google-genai and project requirements.
- **Local software** — None.
- **Models** — Gemini for API transcription and classification.
- **Accounts and keys** — Gemini key for API runs.
- **Costs** — Metered API usage for API runs.
- **Input data** — Article PDFs.
- **Cloud resources** — None beyond the APIs described above.
