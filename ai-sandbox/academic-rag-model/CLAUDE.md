# CLAUDE.md — academic-rag-model

Python 3.13 packages that convert academic PDFs/docs into Markdown, index them, and power a tutoring agent. `README.md` has the subproject map; each package has its own README. Read only the README for the package you're working in.

## Commands (run from this directory, venv at `.venv/`)
- Run scripts as modules: `python -m pipelines.transcribe_notes.transcribe_notes ...`, `python -m core.indexer.index_search query "..."` (never as bare file paths).
- Tests: `python -m pytest tests/` for a single file or `-k` filter while iterating. `tests/` mirrors the package tree (`tests/pipelines/...`, `tests/agent/...`, `tests/core/...`, etc.). For the full suite, use `python tools/run_tests_chunked.py` instead of `pytest tests/` directly — it runs one subprocess per top-level package so memory is freed between them; a single long-lived `pytest tests/` process has OOM'd on this machine. Pass `--include-local-llm` to also run tests marked `local_llm` (none exist yet; see `pytest.ini`).
- To look something up in the corpus (when one is present), use `python -m core.indexer.index_search query "..."` rather than grepping `academic-hub/`.

## Line endings (Windows)
- The workspace repository stores LF (`.gitattributes`: `* text=auto`) but working-tree files are CRLF (`core.autocrlf=true`), so files you read and edit here are CRLF. Scripted edits must detect and preserve a file's existing endings: read with `newline=''`, write with `newline=''`.
- Python text-mode `open(..., 'w')` writes CRLF on Windows. For lists consumed by shell loops, JSON/IDs and anything compared byte-wise, pass `newline='\n'`, end the file with a newline, and strip `\r` before use.
- Content hashes are line-ending-insensitive (`compute_content_hash` normalizes CRLF to LF; `content_hash_matches` still accepts older stored hashes), so an LF/CRLF flip no longer stales a card. Normalizing line endings in `academic_notes/` (separate repo, mixed LF/CRLF, tablet sync) is still the owner's call: add a `.gitattributes` there only after a live `python -m tools.rehash_content_hashes` dry run is reviewed.

## Scope
- `core/env/` and `core/indexer/` are shared by everything; changes there need tests for the callers too.
- **Any step that needs a human decision produces an interactive Artifact by default**, not a JSON or Markdown file to hand-edit. Use a checkbox/Link/Dismiss page with decisions in its `db` collection, then apply them with the pipeline's own resolve/reject functions. Raw ledger files (e.g. `.index/offering_links/review.json`) are for the code, not for review. Reference: `core/indexer/offering_links.py`.
- **Oversize PDFs in the research corpus (over 100 pages).** A book or monograph is not a paper, so the journal-article pipeline never transcribes one on its own. Warn the owner, list the file in `.index/oversize_review/decisions.json` (`pipelines/convert_journal_articles/oversize.py`), and ask on an Artifact for one of: `article` (transcribe and treat as a paper), `report` (transcribe as a report or evaluation; its card gets `publication_kind: report`), `leave` (keep the PDF, do not transcribe), `move` (to `<base>/oversize_PDF/`). Apply the answers with `oversize.apply_decisions`. Do not decide this for the owner.
- **Analysing the index (owner decision 2026-12-26).** `.claude/settings.json` denies the `Read` tool on `.index/chunks/**` to save tokens. That is not a ban on using the data. An agent may run a script that loads it with `core.indexer.chunk_index.load_chunks` and `core.indexer.index_card.load_shard`, for read-only analysis (reports, audits, comparisons). Never `Read`, `cat` or `Grep` the shard files themselves, never copy them elsewhere to read them, and never print vectors or whole passages: print counts and snippets of at most 200 characters, and write per-item detail to a report file read in line ranges. Writes still go through the indexer's own writers under the corpus lock.
- Ignore `archive/old_attempts/` (superseded), `.venv/`, `__pycache__/`, `audio_generator/models/`.
- When `docs/` is present, design history lives in `docs/status/<package>/<date>-*.md` (subfoldered by package; latest date wins within a package's subfolder) and `docs/superpowers/{specs,plans}/`. Grep these for the relevant section; don't read them whole.
- API keys come from `../.env` (`GEMINI_API_KEY`, `PAID_GEMINI_KEY`). Never print or commit them. Don't trigger paid Gemini runs over large batches without asking.
- **Worktrees have no `.env`** (it's gitignored). `load_dotenv_override()` falls back to the main checkout's `ai-sandbox/.env` (via git's common dir) when the local one is missing, so every pipeline works from `.worktrees/<task>/` unchanged -- but scripts that call `dotenv.load_dotenv` directly or read `../.env` themselves do not get this. If a key still reads as "not set", check it exists with `grep -c "^PAID_GEMINI_KEY=." <main-checkout>/ai-sandbox/.env` (never print the value). `GEMINI_API_KEY` may be a free-tier key (20 requests/day per model); use `get_gemini_client("PAID_GEMINI_KEY")` for pipeline runs.

## Tutoring sessions

Two different things are both called "tutor" in this repo; do not mix them up.
- **Interactive Socratic tutoring session** (the user says "start a tutoring session", "tutor me on homework N", "office hours"): use `agent/tutor/`. Run `python -m agent.tutor.cli --hub-root <hub> --course <course> --problem-set <ps> bootstrap`, then follow the printed contract on every turn (`turn` -> follow `rules` -> `say`; `verify` when a part is covered). Never improvise a tutoring session from `rag_agent.py`.
- **One-off lookups and draft diagnosis** (`agent/rag/rag_agent.py` REPL: `/draft`, `/hint`, `/verify`, `/summarize`): the older metered-Gemini RAG Q&A agent. Use it only when the user asks for a quick grounded answer or a rubric check of a draft.

## Multi-agent routing

See [the shared routing convention](../../docs/AGENT_ROUTING.md).
Gemini defaults to using existing pipelines, documentation review, and
large-context synthesis. Codex handles code maintenance, tests, and Git;
Claude handles architecture and technical design decisions.
