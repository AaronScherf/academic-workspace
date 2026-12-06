# Example Evidence Review

This folder is the starting point for Example Evidence Review, an evidence project: a recorded search, screening
and extraction of sources, and a synthesis whose claims cite those sources. Add the research question here
when the project takes shape.

A **quick check** is a one-minute test that the project's software runs on your computer. It uses three
made-up sources, so you need no downloads or accounts. **PASS** means reprokit's evidence checks ran and your
basic setup works. It does not show that this project's own sources or findings are correct.

## Quick start

The grey boxes below are commands to type into a terminal. Use **PowerShell** on Windows or **Terminal** on
Mac. First move into the project folder; replace the example path with its real location on your computer.

Windows (PowerShell):

```powershell
cd C:\path\to\example-evidence-review
```

Mac (Terminal):

```sh
cd /path/to/example-evidence-review
```

`uv` sets up Python and the packages this project needs. If `uv.lock` is missing, type `uv lock` once to
create the list of exact package versions. Then type these commands:

```text
uv sync --locked
uv run reprokit quick-check
```

If your terminal says `uv` is not found, type `python -m pip install uv` to install it, then replace `uv` in
the commands above with `python -m uv`.

## After the quick check

| Command | What it does |
| --- | --- |
| `uv run reprokit validate` | Checks `project.yaml`, `evidence/manifest.yaml`, the claims in `synthesis.md` and any extraction records. No network. |
| `uv run reprokit verify-sources` | Checks online that each included source's DOI still resolves. Free, no account. |
| `uv run reprokit evidence-run` | Combines the extraction records of included sources into `outputs/evidence_aggregate.yaml`. Add `--exclude <ids>` or `--only <ids>` to see how the result changes without some sources. It never calls an AI service. |

`protocol.md` records the search, screening and extraction decisions; `project.yaml` lists the planned
outputs; the [verification note](notes/verification.md) records what someone actually checked.

## If the quick check fails

`quick_check.py` is the file in this project folder that runs the made-up-source test. Read its message, run
`uv sync --locked` if it asks you to restore packages, and then type `uv run reprokit quick-check` again.

## Sources and claims

- Every source is one entry in `evidence/manifest.yaml`, with an identifier (DOI, OpenAlex id, URL, ...),
  its access class, and its screening and verification status. The manifest is the only list of sources.
- New entries start as `candidate`; set `included` or `excluded` when you screen them.
- **No source documents or full text are committed.** Local copies go in the `cache/` folder, which is
  git-ignored; text transcriptions go there too (`cache/text/`). `uv run reprokit validate` rejects PDF,
  EPUB, Word (DOC, DOCX), RTF, ODT, DjVu, MOBI, AZW3, PostScript (PS) and XPS files anywhere else.
- In a public repository, a `confidential` source is rejected (move it to a private project), a `restricted`
  source gives a warning (check its title and notes may be shown publicly), and a project package may be
  listed only as an open pointer: `open` or `restricted` access and no extraction record.
- Every claim in `synthesis.md` cites its source by manifest id in square brackets: `[@id]`, or
  `[@id1; @id2]` for several. A cited source must be `included` and at least `source-verified`.
- Dataset sources link to a dataset descriptor through the manifest's `descriptor` field.

## AI and compute

- AI screening and extraction are optional (the `screening_pipeline` setting when this project was created
  adds `evidence/extraction_schema.yaml`, `evidence/extractions/`, `compute.yaml` and `agents.yaml`).
- Record what each AI screening or extraction step costs in `compute.yaml`. Anything estimated over $1 needs
  the owner's go-ahead before it runs.
- Extraction records are committed as plain files, so you do not need an AI subscription to reproduce the
  aggregates.

## Accounts and keys

`.env` is a local file in this project folder for account names and keys (for example a Zotero API key).
Create it from the example file: on Windows (PowerShell), run `copy .env.example .env`; on Mac (Terminal), run
`cp .env.example .env`. `.env` is git-ignored and must never be committed.

## License and citation

Code: MIT (see `LICENSE`). Sources: see each source's own terms. Cite using `CITATION.cff`.
