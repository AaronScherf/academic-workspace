# Essay Conversion

## Status

2026-12-01. DOCX conversion and optional indexing are implemented. The converter handles prose and basic document structure, and converted output can be searched after indexing.

Converts short prose `.docx` documents — statement-of-purpose / PhD
application essays, loose research notes — straight to Markdown. Unlike the
PDF pipelines elsewhere in this repo, a `.docx` already carries its own
structure (headings, bold/italic, lists) in the file format itself, so
there's no OCR problem to solve: no vision model, no GPU, entirely local. This file provides a quick orientation; see the full usage guide below.

## Key file

- `convert_essays.py` — reads each `.docx` via
  [`mammoth`](https://github.com/mwilliamson/python-mammoth) and inverts its
  writer's defensive backslash-escaping (`well\-known` → `well-known`) so the
  output reads as plain prose. Indexing is a live hook per file (mirroring
  `transcribe_notes/transcribe_notes.py`'s own), reusing the
  [Source Indexer](../../core/indexer/)'s `reconcile_and_write()` completely
  unmodified except for its own `known_doc_types` vocabulary
  (`personal_essay`, `research_notes`) — that reuse is what proved the
  indexer's design generalizes past the one corpus (`academic-hub`) it was
  originally built for.

Depends on `core/env/` and `core/indexer/`. Part of a small, growing personal
research corpus alongside [`convert_journal_articles/`](../convert_journal_articles/) — see
the root [`README.md`](../../README.md) for the full dependency graph.

## Full usage guide

### Essay (.docx) Conversion Pipeline

Companion to [`pipelines/transcribe_notes/README.md`](../transcribe_notes/README.md), for a simpler input format: short
prose `.docx` documents (statement-of-purpose / application essays) that
carry their own structure (headings, bold/italic, lists) in the file
format itself. No OCR, no vision model, no GCP VM -- it's a pure-Python
conversion using [mammoth](https://github.com/mwilliamson/python-mammoth).
The conversion itself makes no API calls; by default each converted
file is *also* reconciled into its own source-indexer card (one Gemini
generation call + one embedding call per new/changed file -- pass
`--no-index` to skip this and stay fully local/free).

### Step 1: One-time local setup

```powershell
cd academic-rag-model
pip install mammoth
```

### Step 2: Run it

Batches over every `.docx` found directly under the target folder.

```powershell
python -m pipelines.convert_essays.convert_essays
```

* Defaults to `research/independent-research/notes/application_essays`
  (the folder next to this project). Pass `--essays-dir <path>` to
  point at a different folder.
* Add `--file "Statement of Purpose - Harvard.docx"` to convert just one
  file instead of the whole folder.
* Add `--dry-run` to see which files would be converted without writing
  anything.
* Add `--output-dir <path>` to write output somewhere other than
  `<essays-dir>/processed_outputs` -- useful for consolidating several
  `--essays-dir` subfolders (e.g. `application_essays/` and other
  folders under a shared `notes/` parent) into one output location.
* Output: `processed_outputs/<name>.md` (or `--output-dir`), one file per input `.docx` --
  a small YAML frontmatter block (`source_docx`, `word_count`,
  `conversion_warnings`, `tags`) followed by the converted Markdown
  body, same `processed_outputs/`-alongside-the-input convention as the
  notes pipeline. `tags: []` matches the notes pipeline's own
  convention so `retag`'s frontmatter write-back (see below) can patch
  it in place.
* Add `--index-root <path>` to change where the source-indexer's
  `.index/` lives (default: `research/`, sibling of `academic-hub/`).
  Add `--no-index` to skip indexing entirely (no Gemini calls, no
  `.index/` writes) -- just convert.

### How it works

`mammoth.convert_to_markdown()` reads the `.docx`'s own paragraph
styles (Heading 1/2/..., bold/italic runs, bulleted/numbered lists)
directly into Markdown. Its writer also defensively backslash-escapes
punctuation like `.`/`-`/`(` everywhere in ordinary text (not just
where it would actually be ambiguous, e.g. a literal `1.` at the start
of a line) -- `convert_docx_to_markdown` inverts that escaping
afterward (`_unescape_markdown`) so the output reads as plain prose,
confirmed safe against this corpus since none of these essays have a
real paragraph starting with a literal `1.` or `-` (the case the
escaping exists to protect against).

No chunking or page markers -- these are short, single documents, no
need for `convert_textbook/`'s chapter-boundary machinery. Indexing reuses
`core/indexer/index_card.py`'s `reconcile_and_write()` completely unchanged
(it's already generic on its root-directory argument, not hardcoded to
`academic-hub`) -- `_index_essay()` in `convert_essays.py` is a ~15-line
hook mirroring `transcribe_notes/transcribe_notes.py`'s own `_write_markdown_and_index`,
called live per file rather than needing a separate `rebuild` backfill
pass (this converter already visits every file itself). `course` is
derived from the essay's path relative to `--index-root`
(`derive_course()`, unmodified) -- with the default `research/` root,
everything under `independent-research/notes/**` resolves to course
`notes`, regardless of nesting.

Once indexed, `python -m core.indexer.index_search --root research
{query,retag,chunk,ask}` all work unmodified against this corpus (`--root`
is repeatable -- `--root academic-hub --root research query "..."` searches
both corpora together; `retag`/`chunk`/`rebuild` are per-corpus
maintenance and take exactly one `--root`). Confirmed live against the
full 19-file real corpus
(2026-08-30): `retag` produced 5 real tags (`phd-admissions`,
`development-economics`, `climate-adaptation`, `data-science-methods`,
`heterodox-economics`) covering every card with 0 fallbacks, and
`query` returns sensible semantic matches. One known rough edge:
`generate_index_card()`'s prompt constrains `doc_type` to
`{textbook, problem_set, ta_notes, handwritten_notes}` -- an
academic-hub-specific enum with no "personal essay" option, so every
essay gets force-fit into one of those (cosmetically wrong, doesn't
affect search/tags since those key off the embedding, not `doc_type`).
`rebuild` was *not* generalized -- its directory-walk
(`_notes_pdf_paths`/`_textbook_book_dirs`) is still hardcoded to the
`academic_notes/`/`academic_resources/` layout and won't discover this
corpus; not needed as long as the live hook covers every conversion.

## Requirements

- **Python packages** — Project requirements, including the DOCX converter dependencies.
- **Local software** — None.
- **Models** — Gemini for optional indexing only.
- **Accounts and keys** — Gemini key for optional indexing.
- **Costs** — Gemini usage for optional indexing.
- **Input data** — A directory containing DOCX files.
- **Cloud resources** — None beyond the APIs described above.
