# Reference checker

## Status

2026-12-01. The checker validates citation title and identifier pairings against scholarly registry records and supports a local review workflow.

Checks that each citation in a Markdown research note points at the work it names. It resolves every DOI with the registry that issued it, compares the registered record with how the note cites it, sorts each citation into a tier, and sends anything a machine cannot settle to a person through a review page. The private research repository’s pre-push citation gate blocks pushes that include changed notes with known-bad or undecided citations.

It exists because an AI writing agent marked every reference in four literature notes as verified. When the 38 `doi.org` links were checked against Crossref, 13 resolved to the cited paper, 13 resolved to a different paper and 12 did not resolve. The agent's correction pass then reported "zero unverified" while still leaving errors. The checker makes that claim mechanical, and the gate makes it unavoidable.

## What it checks, and what it does not

**Checks:**
- that each DOI or arXiv ID is registered, with Crossref, DataCite or arXiv;
- that the registered work is the one cited: authors, year and title, scored against the citation text;
- for a citation with no title, that its authors and year match; venue, volume and pages can add agreement or expose a conflict;
- for a cited title that does not match the record, whether that title exists anywhere in Crossref or OpenAlex. If it doesn't, the title was invented.

**Does not check:**
- that the paper supports the claim it is cited for, or that a description of the paper is accurate (there is no claim check yet). The checker report and `raise` output say so in a `Scope:` line or `scope` field;
- URLs that are not DOIs, which it counts but does not resolve;
- DOIs it does not read as citations. In a Markdown note it reads list items, table rows and any paragraph or quote that contains a DOI. It skips code fences, headings, and bare-DOI list items outside the reference section of a note that has one (where quoted corrections sit). `checker` reports each such DOI as "unattached" and exits 2, but `review raise` and the landing gates do not count them;

## Files

All paths are relative to `ai-sandbox/academic-rag-model/`.

| File | Role |
|---|---|
| `reference_checker/checker.py` | Parses citations, queries registries, assigns tiers. Usable on its own. |
| `reference_checker/review.py` | Ledger: raises review items, applies decisions, records defects, runs the gate. |
| `reference_checker/review_page.html` | Source of the interactive review page (a Claude Artifact). |
| `tools/land_branch.py` | Calls the gate during `check` and again just before `land`. |
| `reference_checker/pre_push.py` | Runs the gate from the research repository's `pre-push` hook. |
| `reference_checker/lookup.py` | Batch lookup for agents, separate from the ledger and the gate; see [Batch lookup for agents](#batch-lookup-for-agents). |
| `tests/reference_checker/` | Tests on recorded registry answers; none of them use the network. |
| `.reference_checker_cache/` | Registry response cache (gitignored). |
| `.reference_checker_review/` | Ledger: `review.json`, `dismissals.json`, `defects.json`, `quoted.json` (gitignored). |

The cache and ledger always live in the main checkout, found through git's common directory, so every worktree shares one set of decisions.

## Website gate

From this project directory, use `python -m tools.land_website check <website-worktree>`.
After the owner approves its change ID, use `python -m tools.land_website land <website-worktree> --change-id <id>`.
The check verifies the website repo and clean branch, fetches and requires a fast-forward from `origin/main`, blocks overlaps with unmerged local branches, builds Hugo into a temporary directory, checks changed Markdown under `content/`, and records a change ID. It never merges or pushes. The land command rechecks before fast-forwarding and pushing website `main`.

## Running it

From `ai-sandbox/academic-rag-model/`, with the project venv:

```powershell
# Check a note or reference list and print a table (read-only; writes only the cache)
python -m reference_checker.checker "path\to\note.md" --format markdown

# Check notes and update the review ledger; prints open items and defects
python -m reference_checker.review raise "path\to\note.md" ["path\to\other.md" ...]

# Maintenance sweep of untouched notes using v17 rules
python -m reference_checker.review raise --sweep "path\to\note.md" ["path\to\other.md" ...]

# Show the ledger
python -m reference_checker.review list --status open

# Apply decisions exported from the review page
python -m reference_checker.review apply decisions.json --dry-run
python -m reference_checker.review apply decisions.json

# Export note-local checker defects as cards for the page's defects collection
python -m reference_checker.review list --status defects
```

`reference_checker.checker` options:
- `--offline` answers from the cache only;
- `--refresh` ignores the cache;
- `--pace` sets the minimum seconds between requests (default 0.2; the client backs off and honours `Retry-After` on HTTP 429);
- `--exit-nonzero-on-findings` makes it usable in scripts.

## Tiers

| Tier | Meaning | Outcome |
|---|---|---|
| CONFIRMED | Title scores ≥0.92 and the year is within one, or the title scores ≥0.5 and the year matches exactly | Passes |
| AUTHOR_YEAR | Sweep mode only: no title; cited surnames and year match the registry, and any venue, volume and pages given agree | Passes in sweeps |
| DESCRIBED | A descriptive link shares at least two content words with the registered title or venue. A year inside the link text is read as part of the title unless it follows the author names ("Smith (2020)", "Smith et al., 2020") | Passes |
| PLAUSIBLE | No title, and one of the AUTHOR_YEAR conditions fails | Review |
| UNCHECKED | No DOI (plain URL or bare citation); the checker only offers candidates | Counted, not gated |
| UNRESOLVED | A registry lookup failed | Gate fails closed; retry |
| REVIEW / AMBIGUOUS | Same authors, but the title or year disagrees and no rule settles it | Review |
| TITLE_WRONG | Right DOI and authors, but the cited title exists in neither Crossref nor OpenAlex | Defect: fix the title in the note |
| TITLE_MISSING | Strict mode: a DOI citation has no title in any mention or linked reference entry | Defect: writer names the intended work |
| NOT_FOUND | The DOI is not registered | Defect |
| WRONG_WORK | The DOI resolves to a different work | Defect |

**Same-team guard.** For title-less rows, the checker lists nearby same-team works as context. Siblings alone do not hold a row for review, and an incomplete sibling lookup does not block an author/year pass. If a cited venue and year fit a sibling better than the DOI record, the row stays in review.

`raise` and the landing gate use strict mode: every DOI citation in a touched note needs the intended work's title, while descriptive links that match the registered work still pass. `raise --sweep` keeps v17 classification for untouched notes and preserves any existing TITLE_MISSING defects. Search for the work by title and authors before taking its DOI from the registry record; copying a title from a DOI record can make a wrong DOI appear correct.

## Advisories

An advisory is reported and never blocks: it changes no tier, classification, review item or gate result. The checker report lists them under `Advisories (do not block)`, and `raise` returns them in `advisories`.

- **Online year with a print volume:** the cited year is the online publication year, but the same line cites a volume that Crossref dates to a later print year. The line is read whole, because a venue and volume written outside a link are not part of the citation text and are not otherwise compared.

## The review loop

1. `raise` turns every row that needs a person into a ledger item: one per DOI per note, showing all of that DOI's mentions.
2. An agent seeds the review page's `items` collection from `list --status open`, flattening each item's `subject_ids` and first `candidates` entry into `note`, `doi`, `mentions`, `registry`, `tier` and `reason` as before. It seeds the `defects` collection directly from `list --status defects`. Both collections use each card's `item_id` as its document ID. The page shows citations and available registry evidence. Defect cards offer the quoted decision.
3. The reviewer picks one of six decisions:
   - **Same work:** dismissed. It carries over to the same citation text in other notes.
   - **Wrong work:** recorded as a WRONG_WORK defect for this note.
   - **Title wrong, DOI right:** recorded as a TITLE_WRONG defect with the registered title.
   - **Not found:** recorded as a NOT_FOUND defect.
   - **Can't tell:** deferred, and stays open.
   - **Quoted on purpose:** dismisses an item or checker defect only for its current citation text in this note. A changed citation text needs a new decision; the same citation in another note remains reviewable. This decision is available only through the page and `apply`.
4. The agent reads the page's `decisions` collection and runs `apply`.

After each sweep, inspect `raise`'s `review_load` summary: queued items by tier, the acceptance rate of recorded human decisions, and tiers with at least ten decisions that were all accepted. Those tiers are candidates for a future rule change.
Decisions recorded before v17 lack their originating tier and are excluded from per-tier rates.

Defects clear when the note's citation text changes or a reviewer marks that exact note and citation `quoted`. An unchanged citation otherwise keeps its defect when the note is raised again.

## Citation gates

Research notes use the [research repository push gate](#research-repository-push-gate). Website content uses the [website landing gate](#website-gate). The public workspace landing check does not see the separate private research repository.

### Research repository push gate

Since the public/private split, `ai-sandbox/research/` is its own private repository, so `land_branch` never sees its notes. Its `pre-push` hook (tracked in that repository as `.githooks/pre-push`, enabled per clone with `git config core.hooksPath .githooks`) runs `python -m reference_checker.pre_push --repo <research-root>` with the main checkout's `.venv`. It applies the same gate to the Markdown files added or edited by the commits being pushed (commits not yet on any remote; pure renames and files deleted again are skipped). Markdown files directly in `journal-articles/` (`needs_manual_downloads.md` and the other discovery worklists) are skipped too: the pipeline writes them from registry data as lists of papers to fetch, and they make no claims. The research repository's `journal-articles/README.md` records the rule: no claim information goes in Markdown directly in that folder. The checker reads notes from disk, so a push is refused while one of those notes has uncommitted edits. Exit 0 passes, 1 blocks (`citation gate: push blocked`, with per-note counts), 2 means the gate could not run and also blocks. `git push --no-verify` skips any hook; agents must not use it.

Agents are told to run `raise` before handing off any note that cites literature, and never to write `[source-verified]`-style tags themselves (see `GEMINI.md`, "Citing literature").

## Batch lookup for agents

`python -m reference_checker.lookup items.json` checks a list of articles before an agent uses them. It is separate from the review ledger and the push gate: `lookup.py` imports only this checker's functions, writes no review items or defects, and keeps its own run log (`lookup_runs.jsonl` in the cache folder), so it can be assessed on its own.

Input is a JSON list (or `{"items": [...]}`). Each item: `title`, `authors` (list of names), `year`, and optionally `venue`, `doi`, `url`, `where_found`, `snippet`. The title is an explicit field, so nothing is guessed from prose. Every item comes back with a status, and none is dropped:

| Status | Meaning |
|---|---|
| `VERIFIED` | the DOI matches the cited title, authors and year (strict rule), or a registry record found by title and authors supplied the DOI |
| `VERIFIED_NO_DOI` | no DOI given or found, but a Crossref or OpenAlex record without a DOI matches title (score at least 0.92), authors and year (within one year) |
| `DEFECT` | the DOI is unregistered or belongs to a different work |
| `FLAGGED` | not found, authors or year disagree, title missing, or a registry could not be reached; the reason says which |
| `GRAY_CANDIDATE` | not in either registry, but `url` and `where_found` show it was retrieved; not verified; record it through the no-DOI source route (`discovery.discover_journal_articles.add_sources`) with a kind and issuer |

Options: `--format json|markdown`, `--offline`, `--refresh`, `--pace`, `--exit-nonzero-on-findings` (exit 1 unless every item is `VERIFIED` or `VERIFIED_NO_DOI`); exit 2 for unreadable input. Data sent: the DOI, or the title and author surnames. `where_found` and `snippet` never leave the machine. Measured 2026-12-15 on a cold cache: 50 items (38 with DOIs, 10 title only, 1 invented, 1 gray candidate) took 56 s with no rate-limit responses; repeats are answered from the cache. One work often has several same-title records (working paper, preprint, published article); the lookup matches any of them whose authors and year agree. Title-only search covers Crossref and OpenAlex; DataCite and arXiv are reached by DOI.

## Data sent to outside services

There are no API keys, and no email address or user name is sent. The User-Agent is `ReferenceChecker/1.0 (bibliographic metadata validation)`. Note bodies never leave the machine.

| Service | What is sent |
|---|---|
| doi.org RA lookup, Crossref, DataCite | the DOI |
| Crossref (no-DOI rows) | the extracted title, or at most 200 characters of the citation |
| Crossref (same-team guard) | up to four registered author surnames and a three-year window |
| OpenAlex (same-team guard) | the DOI, then OpenAlex author IDs and a year range |
| Crossref and OpenAlex (title search) | at most 200 characters of the cited title, plus cited surnames to Crossref |

## Known limits

- **One citation per DOI.** Two different DOIs on one source line with the same citation text (a table cell holding two DOIs, say) cannot each be judged against it, so both are held as defects (`TITLE_MISSING`, reason "one citation per DOI: name each work") until each names its own work. DOIs with their own link text are unaffected. Two bare DOIs in one sentence: the first takes the author and year before it, the second has no citation text; both are title-missing in strict mode.
- **OpenAlex sometimes splits one person into two author IDs,** which can hide a sibling from the guard. Crossref is a second net, but not a complete one.
- **A transient title-search failure reopens a decided item.** The row's reason changes to "title search unavailable", which makes the item differ from the one decided. Raise the note again once the registries answer.
- **Identity is not the same as support.** A CONFIRMED citation may still be cited for a claim the paper does not make: in the first live test (2026-12-02), all 16 DOIs held while 4 paper descriptions were wrong.

## Using it elsewhere

`checker.py` uses only the Python standard library and runs on its own. The ledger (`review.py`) is not standalone: it imports `core.indexer.review_envelope`, which loads `core.indexer.index_card` and, through it, `numpy`, so the project's packages must be installed first. Beyond the standard library it has two in-repo imports: `tools.git_workflow.git_common_dir`, which locates the main checkout, and `core.indexer.review_envelope.ReviewItem`, which supplies the ledger's item format. To use them outside the academic-workspace checkout, copy the `reference_checker/` folder and its tests, replace `shared_project_root()` with a fixed path, and vendor `ReviewItem` (a small dataclass). The review page needs Claude Artifacts. Without them, `list` and `apply` work on hand-written JSON decisions. The research pre-push hook and website landing command use the citation gate. `reference_checker.review.gate(paths, client)` returns per-note counts for other callers.

## Requirements

- **Python packages** — Project requirements.
- **Local software** — A browser for review.
- **Models** — None.
- **Accounts and keys** — Public scholarly registry access.
- **Costs** — None.
- **Input data** — Markdown containing citations.
- **Cloud resources** — None.
