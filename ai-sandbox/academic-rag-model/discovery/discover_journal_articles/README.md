# Journal Discovery Pipeline

## Status

2026-12-26. Discovery is split into stages: search and record, then fetch. Each search or `--acquire-relevant` run logs
a per-source funnel. Reference checks are optional, and access still depends on the source and the user's entitlements.

Finds papers from a topic, an author or a list you exported, scores them for relevance, records the ones that pass, and
fetches full text through a chain of open-access sources (falling back to a manual-download worklist when none succeed).

Companion to [`pipelines/convert_journal_articles/README.md`](../../pipelines/convert_journal_articles/README.md), one step upstream: resolves
a faculty name or topic query into full-text PDFs on disk under
`research/journal-articles/<topic>/`, ready for `convert_journal_articles.py`
to pick up exactly as it does for manually-added papers.

## Step 1: One-time local setup

```powershell
cd academic-rag-model
pip install requests sentence-transformers pyzotero
```

Add to `ai-sandbox/.env` (copy the placeholders from `.env.example`):
- `OPENALEX_CONTACT_EMAIL` -- required. OpenAlex and Unpaywall both use
  this for their "polite pool" of higher, faster rate limits.
- `OPENALEX_API_KEY` -- optional, free (https://openalex.org/settings/api-key). Raises OpenAlex's daily budget from
  $0.10, shared with everyone on your network, to $1: a keyword search costs $0.001 per 25 papers, a filtered list
  $0.0001, a DOI lookup nothing.
  `python -m tools.openalex_quota` shows what is left today, at no cost. With a key set, a search run also prints it
  and warns when less than $0.20 is left (`OPENALEX_WARN_BELOW_USD` changes the level).
- `CORE_API_KEY` -- optional. A fourth, free open-access-discovery tier
  (tried after Semantic Scholar, before arXiv). Register a free key at
  [core.ac.uk/services/api](https://core.ac.uk/services/api); the tier
  is silently skipped when unset.
- `ZOTERO_LIBRARY_ID` / `ZOTERO_API_KEY` -- optional, only needed with `--zotero`.

## Step 2: Run it

```powershell
python -m discovery.discover_journal_articles.discover --faculty "Alexander de Sherbinin" `
  --relevance-prompt "climate-forced displacement and migration vulnerability"

python -m discovery.discover_journal_articles.discover --topic "climate-forced displacement" `
  --relevance-prompt "empirical measurement of displacement, not policy commentary" `
  --max-results 50

# record only, then fetch later
python -m discovery.discover_journal_articles.discover --import-file export.ris --import-label scopus `
  --relevance-prompt "climate-forced displacement" --no-fetch
python -m discovery.discover_journal_articles.discover --acquire-relevant
```

- `--faculty` / `--topic` are both repeatable and can be combined in one run.
- `--relevance-prompt` is required to search (it may come from a saved `--query-file`): describe what you're actually
  looking for, not just the author/topic name. Each candidate's abstract (its title when it has none) is scored against
  it locally with `sentence-transformers`, with no Gemini API cost.
- `--relevance-threshold` (default `0.5`), `--max-results` (default `100`) and `--max-examined` (default `300`) control
  the two-layer volume cap; a run that reaches either ceiling reads no further, and prints and logs that -- tune the threshold against a few real runs before trusting the default.
- `--source openalex|crossref|datacite|worldbank|reliefweb` (repeatable) picks where to search; the default is `openalex` alone. Sources are
  read one after another in the order given and share both ceilings, so a later source is reached only if the earlier
  ones have not filled them. Crossref and DataCite take topics and authors, not seeds; World Bank takes topics only, is limited to its publications
  and research without briefs, and is for non-commercial use with attribution. Crossref is asked for documents
  (articles, preprints, reports, books) and DataCite leaves out datasets and software. A contact address
  (`--mailto` or `OPENALEX_CONTACT_EMAIL`) is sent to both for their higher rate limits. Neither gives a download link
  for most records, so the fetch relies on the DOI lookups in the access chain (World Bank does give one).
  ReliefWeb (English evaluations, assessments and analyses; topics only) needs an approved appname in `RELIEFWEB_APPNAME` and keeps only the first 2,000
  characters of a report as its abstract. Its [terms](https://reliefweb.int/terms-conditions) allow personal,
  non-commercial use without redistributing or compiling its materials; attribution goes to each report's source.
- `--import-file PATH --import-label NAME` also takes candidates from a hand-exported `.ris`, `.bib` or `.csv` list (CSV
  needs a `Title` column), as source `file:NAME`. Titled records are read before any OpenAlex results
  and scored like the rest, until `--max-results` or `--max-examined` is reached: raise both for a long list. A record lacking a DOI or an abstract is looked up in OpenAlex and Crossref, and filled only from a
  matching work. With no `--topic` or `--faculty`, only the file is searched.
- `--query-file PATH` loads the query (topics, authors, seed DOIs or OpenAlex IDs, relevance prompt) from JSON, and then
  ignores `--topic`, `--faculty` and `--relevance-prompt`; if the file does not exist yet, this run's query is saved
  there. Its `year_from`, `year_to` and `kinds` fields are not applied yet.
- `--no-fetch` stops after recording what is relevant (the reference check still runs).
- `--acquire-relevant` searches nothing and fetches every entry recorded as `relevant`.
- `--time-budget-seconds` (default `900`, `0` for no limit) stops fetching cleanly; what was not tried stays `relevant` and the next search run tries it.
- `--zotero` additionally pushes fetched papers into a Zotero collection matching the topic folder.
- `--check-references` (off by default) checks each work's DOI against the registry that issued it before recording or
  downloading; see [Reference check](#reference-check) under Route 4.
- A source that fails is reported and the others still run; what it had already returned is kept. After the summary,
  `discover` (and `run_all`) then exits non-zero.
- Output: PDFs land in `research/journal-articles/<topic>/` (see [Folder placement](#folder-placement)), each with a
  `.meta.json` sidecar (title, authors, year, DOI, concepts, relevance score, source). The manifest
  `research/journal-articles/.discovery/seen.json` tracks every recorded document across runs.
- This step never calls `convert_journal_articles.py`. Run that separately (`--dry-run` first, as its own docs already
  say) once you're happy with what landed on disk, or use `run_all`, which converts what a run fetched.

## How a run works

`query -> source adapters -> known filter and scoring -> identity check and record -> acquire -> funnel report`

1. **Query** (`query.py`): what to look for, independent of the source that answers it.
2. **Adapters** (`sources/`): the file list and the chosen sources yield `Candidate` records (`candidate.py`).
3. **Scoring** (`relevance.py`): documents already in the manifest are skipped first, then the rest are scored and cut by
   the threshold and caps.
4. **Identity and record** (`identity.py`, `manifest.py`): the optional reference check, then a manifest entry with
   status `relevant`.
5. **Acquire** (`acquire.py`): each `relevant` entry ends as `fetched` or `needs_manual`.
6. **Funnel** (`funnel.py`): counts per source and stage, printed and logged.

**Status `relevant`** means recorded, not yet fetched. It is not on the manual-download list, and later searches skip it
as already seen, so use `--acquire-relevant` to fetch it. The exception is one a run queued but did not get to (time
budget or a crash): the next search run tries it, counted in the funnel as `<source> (carried over)`.

**Identity.** An entry has an `entry_id` and a list of `identifiers` (DOI, OpenAlex ID, issuer and document number,
URLs, or a hash of title, year and first author when there is nothing else). A candidate matching any of them is the
same document, although a shared URL alone never joins two different DOIs or document numbers, nor two titles that differ
(near-identical wording and the same numbers count as one title; a missing title lets the URL decide). Within a run, a
repeated title is dropped even under another DOI (a working paper and its journal version), unless the title is generic
("Introduction", "Annual Report 2019"). Entries recorded earlier
keep their keys and are still matched. `identity.suspected_duplicates(manifest)` lists pairs with one issuer and year,
near-identical titles and no shared identifier. It only flags, and no command or review page calls it yet.

**Items without a DOI are unverified.** The registry check works on DOIs, so nothing confirms these items' identity,
even with `--check-references`.

**Why a fetch failed.** A `needs_manual` entry may carry `failure_reason`: `paywall` (HTTP 401, 402 or 403),
`link_dead` (404, 410 or no connection), `no_file_offered` (nothing to try, or the response was not a PDF) or
`no_open_access_copy` (no source listed one). It is left out when the failure was temporary or unclassified.

**Download URLs.** Every URL a paper is downloaded from, whether a provider, a page or an imported list supplied it,
must be `http(s)` and resolve only to public addresses, including each redirect (at most 10, followed by hand).
This does not defend against DNS rebinding.

**Funnel report.** Each search or `--acquire-relevant` run appends one line to `.discovery/runs.jsonl` (query, model,
threshold, counts, failures, skipped query parts, candidates below the threshold, dropped duplicates, any ceiling
reached) and prints that run's per-source table.
Each rate is a share of the previous stage, and a source that fetched under half of its relevant papers is flagged
(not for runs stopped early). `--retry`, `snowball`, `fetch_dois` and `add_sources` write no line.

**Adding a source.** Write one module in `sources/` implementing the `SourceAdapter` protocol (`sources/base.py`):
`name`, `supports` (any of `topic`, `author`, `seed`), `returns_abstracts`, `has_citation_graph`, and a lazy
`search(query, batch_size)` yielding `Candidate`s. Add it to `discover._SEARCH_SOURCES`. Test it against recorded
answers, with no live network, as in `tests/discovery/discover_journal_articles/test_sources.py`.

**Measuring the threshold.** `python -m tools.relevance_sample --seen <seen.json> --out <sample.json>` draws recorded
entries to label by hand; `tools.relevance_sample.evaluate` then reports precision and recall per threshold. The manifest
holds only what already passed, so recall is relative to the sample.

## Folder placement

An OpenAlex paper goes to the folder of its top concept, as before. A paper from another source (or with no concepts)
goes to the nearest OpenAlex topic folder, by comparing its title and abstract with the OpenAlex taxonomy using the
local relevance model; `misc` if that is unavailable. The taxonomy is fetched from OpenAlex on first use and cached in
`.discovery/openalex_topics.json`. A folder already recorded on the entry, or a listed project folder for its project,
takes precedence. How often the matching agrees with OpenAlex has not been measured yet; to measure it:

```powershell
python -m discovery.discover_journal_articles.topic_match --evaluate
```

## Step 3: Reconcile manual downloads

Runs that fetch or record papers (re)write `research/journal-articles/needs_manual_downloads.md` from the *entire*
current manifest: a click-through list of every paper auto-fetch couldn't reach (title linking to its DOI or URL, and
the folder to save the PDF into once you download it by hand). A paper you drop into that folder is picked up the next
time `convert_journal_articles.py` runs. Mark a row `[x]` once you have the paper: the next rewrite drops it if the paper
is confirmed in a converted file (an `[x]` not yet confirmed stays, with a note). Mark a row `[u]` if it is not relevant:
it is dropped and recorded as `skipped_irrelevant`, so discovery never offers it again. Rows whose documents share one
address get a `#row-...` ending on their links, so each mark stays with its own row.

After you've downloaded some of `needs_manual_downloads.md`'s papers by
hand and run `convert_journal_articles.py`, run:

```powershell
python -m tools.reconcile_needs_manual
```

A manually-downloaded PDF's filename is arbitrary -- it never matches
anything this pipeline would have generated -- so this matches by real
content instead: a DOI substring match against the converted `.md`
first, a normalized-title match as fallback. Confirmed papers are
marked `status="downloaded"` in the manifest and drop out of
`needs_manual_downloads.md` automatically, so the list always reflects
what you actually still need.

**Identity for manual downloads (2026-12-16).** Reconciliation also links each converted paper to its list entry.
Before this, it only marked the entry "downloaded", so a manually downloaded paper had no `<paper>.meta.json`
sidecar and its index card never got a DOI, year or authors (38 of 49 papers in `voi-trial-design`). Now, for each
converted paper with no sidecar, `manual_identity.stamp_manual_downloads` writes one from the list entry
(`source_tier: manual_download`; an existing sidecar is never overwritten), and this command stamps the card from it
under the corpus write lock. The link is stricter than the "downloaded" check: the entry's DOI or title must appear in
the paper's first 6,000 characters (a paper that only cites another does not match) and exactly one entry may match. A title of six or more words matches anywhere in those characters; a shorter one ("The Humanitarian-Development-Peace Nexus") must be the whole of a cover block or a `... Title:` line, because short titles also appear inside other papers on the topic. A paper whose title is not printed that way is left unmatched, never guessed.
Ambiguous and unmatched papers are counted, never guessed. The same sidecar step runs whenever the worklist is
regenerated (discover, fetch_dois, snowball), without touching the index. To backfill a folder without the audit:

```powershell
python -m discovery.discover_journal_articles.manual_identity --articles-dir <journal-articles> --plan
python -m discovery.discover_journal_articles.manual_identity --articles-dir <journal-articles> --index-root <research>
```

Right after reconciling, this also runs a metadata/folder audit
automatically (`audit_metadata.py`, requires `OPENALEX_CONTACT_EMAIL` --
skipped with a warning if that's not set) -- re-checking every newly
converted paper's folder placement and tag sync against fresh OpenAlex
data and the academic-hub index (both auto-corrected when there's a
well-defined right answer), and flagging title/author mismatches it
can't safely auto-fix into `metadata_audit_flags.md`. Already-audited
papers are skipped on later runs. The audit also checks each paper's DOI against the registry that issued it
(Crossref, DataCite or arXiv), using the paper's stored title, authors and
year -- a `registry_identity` flag means the DOI it was filed under belongs to
a different work or could not be checked -- and flags (`md_doi_mismatch`,
advisory) a converted text that prints a DOI other than the manifest's near
its start. Flags are only reported, never auto-corrected, and the audit stays a
manual command. For a full forced re-audit (e.g.
after fixing a flagged paper by hand):

```powershell
python -m tools.audit_metadata --recheck-all
```

A paper can stay listed even with a real PDF downloaded if its content
doesn't match what was expected for that DOI (checked, not guessed) --
seen for real: an OpenAlex title that didn't match the actual PDF's
subtitle, and two different SSRN listing IDs that turned out to be the
same underlying paper. Worth a manual look rather than assuming the
reconciler missed something.

## Route 3: Citation snowball sampling

A third way to find papers, alongside `--faculty`/`--topic`: follow
citations from what's already in your corpus, via OpenAlex's own
"cited by" graph. Two steps, deliberately never auto-fetching anything:

```powershell
python -m discovery.discover_journal_articles.snowball propose --relevance-prompt "climate-forced displacement and adaptation policy"
```

Seeds from every paper already `fetched`/`downloaded` in your corpus
(or `--seed-doi`, repeatable, to scope it to specific papers), finds
what cites them, scores each candidate through the same relevance gate
`discover.py` uses, and writes `snowball_candidates.md` -- a checkbox
list, nothing downloaded yet. Each entry shows its relevance score and
which corpus paper it cites, so you have context for *why* it was
proposed. Check the ones you actually want, then:

```powershell
python -m discovery.discover_journal_articles.snowball confirm
```

Fetches full text only for checked candidates, through the same acquire step as `discover` (an open-access URL from
OpenAlex, then the Zenodo record for a Zenodo DOI -> Unpaywall -> Semantic Scholar -> CORE.ac.uk -> arXiv), so a failure records `failure_reason`. A confirmed candidate that can't be auto-fetched lands in
`needs_manual_downloads.md` exactly like any other route's outcome --
nothing downstream treats a snowball-sourced paper any differently once
you've confirmed it.

`confirm --check-references` runs the [reference check](#reference-check)
on each ticked candidate before fetching it; a mismatch stays `proposed`
and is listed in `.discovery/reference_check.md`.

An unchecked candidate is never re-proposed on a later `propose` run --
leaving it unchecked *is* the reject; there's no separate action
needed. Change your mind later by checking it before your next
`confirm`.

### Route 3b: rounds, both directions, stopping rules (`discovery/snowball/`)

`python -m discovery.snowball` chases citations in **rounds**, backward (what a paper cites), forward (what cites it)
or both, from your fetched papers (`--seed-doi`, or `--seed-sample N --random-seed S` for a repeatable random subset).
Round n asks only about the papers accepted in round n-1, drops what the manifest already knows, scores the rest with
the same relevance gate, and accepts.

```powershell
python -m discovery.snowball run --relevance-prompt "..." --direction both --rounds 3 --stop-rule no_new --stop-rule round_yield
# round 1 stops: it lists its candidates for you to decide (accept / reject / offtopic per key)
python -m discovery.snowball resume --run-id <id> --decisions-file answers.json
python -m discovery.snowball continue --run-id <id>   # after a stop on the quota or a call cap
python -m discovery.snowball report --run-id <id>
```

- **Round 1 is always yours.** Nothing from it is accepted automatically; your answers are saved as relevance labels
  (`.discovery/snowball/<run>/labels.jsonl`, for TODO-0098). Later rounds accept on score and write a sample of what
  was accepted and what just missed (`round-N-sample.json`).
- **Accepted papers are recorded `relevant`** (not fetched); fetch them with the acquire step as for any route. Each
  carries `cites_seed` (a list) and `chase_direction`.
- **Stopping rules are advisory.** `--stop-rule no_new | round_yield | chao` report a decision each round
  (`.discovery/rounds.jsonl`); `--halt-on-stop` makes a rule end the chase. Caps (`--rounds`, `--max-calls`,
  `--max-seconds`) always stop it; `--max-calls` counts HTTP requests this process sends (retries included) and is
  checked before each request. **Every default number (2 quiet batches, 5 percent yield, 3 rounds, 500 candidates a
  round, 200 per seed) is an untested draft**; the rule results label theirs `UNTESTED_DRAFT`. A spent OpenAlex budget
  (HTTP 402 or 429 after retries) or a call cap ends the chase with reason `quota` or `max_calls`, keeps the partial
  round, and `continue` asks the seeds not yet asked. Round-1 `resume` can be run once per review.
- `rounds.jsonl` keeps every scored candidate with its score (below-threshold ones too) in each batch record.
- The Chao rule gives a lower bound on what is still unseen, not a recall figure, and refuses on too little data.
  The knee rule exists in `stopping.py` but is not offered here: it needs candidates examined in score order.
- The older `snowball propose` / `confirm` commands above are unchanged.

## Gated papers

Only open-access and arXiv sources are searched for automatically (an imported item with no DOI is also tried at the URL
its list gives). A paper behind a
publisher paywall ends on `needs_manual_downloads.md` for you to download by hand.
An institutional-proxy (EZProxy) tier was tried in 2026-09 and removed 2026-12-07:
major publishers (Taylor & Francis, Elsevier/ScienceDirect) block scripted
requests with Cloudflare bot protection before proxy access matters, so it never
worked in practice, and working around that protection is out of scope.

## Route 4: Fetch an explicit DOI list

When you already know exactly which papers you want (for example the
references of a literature check), skip discovery and name them:

```powershell
python -m discovery.discover_journal_articles.fetch_dois --doi-file dois.txt --folder novelty-check --dry-run
python -m discovery.discover_journal_articles.fetch_dois --doi-file dois.txt --folder novelty-check
```

- `--doi-file`: one DOI per line; `#` starts a comment (kept as the DOI's
  label in the report); blank lines, CRLF, `doi:` / `doi.org` prefixes and
  duplicates are handled, and DOIs containing parentheses or colons are
  kept intact. `--doi` (repeatable) takes DOIs on the command line.
- No relevance model is loaded and nothing is filtered. Each DOI is
  resolved in OpenAlex, recorded in the same manifest and fetched by the same
  acquire step, so anything that cannot be fetched lands on
  `needs_manual_downloads.md`. A DOI already `fetched` or `downloaded` is
  skipped without a network lookup; a `needs_manual` one is retried.
- `--folder NAME` puts the whole batch in one folder under the articles
  dir (default is the usual [folder placement](#folder-placement)).
- `--dry-run` resolves each DOI in OpenAlex and reports whether OpenAlex
  lists an open-access copy; it downloads and writes nothing.
- A DOI OpenAlex returns no record for is recorded and fetched from its
  registration agency's metadata (title, authors, year). If that paper is
  already in the manifest, its recorded metadata and folder are kept. Only when
  the registry does not describe it either is it reported as `not_in_openalex`,
  with no manifest entry.
- `doi_fetch_report.md` (beside `seen.json`) lists every DOI's outcome: fetched,
  already_seen, needs_manual, not_in_openalex, not_a_doi,
  not_attempted_time_budget, reference_defect, reference_held (a `--dry-run`
  prints `would_try` instead of fetching).
- Not checked (without the flag below): that a downloaded PDF is really the
  requested paper. Use `tools.reconcile_needs_manual` (DOI/title match on
  the converted `.md`) after conversion.

### Reference check

`--check-references` (also on `discover`, `snowball confirm` and `run_all`;
off by default, and with it off nothing changes) compares each DOI's citation
with the registry that issued the DOI before anything is downloaded. **With the
flag on, a DOI is fetched only when its citation names a work the registry
confirms.** The citation is the DOI's `#` label in `--doi-file` (write
`Author (Year). Full title.`), or the authors, year and title of the OpenAlex work in
`discover` and `snowball`. It uses the reference checker's strict rule
(`reference_checker.checker.strict_tier`) and sends only what the checker's
README lists.

| Result | What happens | Report outcome |
|---|---|---|
| Registry confirms the citation | fetched as usual | the usual outcome, `Checked: yes` |
| Author and title agree but the registry record has no year | fetched; the manifest entry and the paper's `.meta.json` get a `reference_check_note` saying the year was not confirmed (a work that goes to the manual-download list keeps the note, and `manual_identity` copies it into the sidecar of the file you download) | the usual outcome, `Checked: yes` |
| DOI unregistered, or its record is a different work | not fetched, no manifest entry | `reference_defect` |
| Label without a title (author and year only), no label at all, or a match the checker cannot settle | not fetched, no manifest entry | `reference_held` |
| OpenAlex work with no DOI (`discover`) | fetched | counted as `no_doi_unchecked` |

A registry that names only an organisation as author is not compared on authors: the title and year decide, and the
reason says so. A year that disagrees with the registry's is still held.

To fetch an unlabelled list on purpose, run without the flag. Held and
defective DOIs are listed in `.discovery/reference_check.md`, one per line,
and `python -m reference_checker.review raise <that file>` turns them into
ordinary review items and defects. A held DOI is checked again on the next
run. With `--dry-run` the check runs and the report prints, but nothing is
written. This checks identity only (author, year and title), not whether a
paper supports a claim.

## Route 5: Documents without a DOI (reports, evaluations, web pages)

    python -m discovery.discover_journal_articles.add_sources --list items.json --folder abca-benefit-cost --project

A list reader, not a crawler: it searches and downloads nothing. An item a search had recorded as `relevant` is moved to
`needs_manual` with the list's fields; other known entries are never downgraded. Each item (`title` and `url` required; optional
`kind`, `issuer`, `issuer_doc_id`, `doi`, `authors`, `year`, `folder`, `access_note`) becomes a `needs_manual` entry
on `needs_manual_downloads.md`, labelled `No DOI - <kind> - <issuer> <document number>`. Its key is the DOI if it has
one, else the canonical URL (a title key when `url` is not a web address); a document already known by key, `aliases` or
(issuer, document number) is not duplicated, the new URL is added as an alias. Different titles at one URL are separate
entries, except that a later list may retitle an entry when only one of the two has a document number; the outcome line
then says so. `[x]` / `[u]` marks work as for any row, and an `[x]` is confirmed when
the converted text prints the document number. Reports are never run through the registry identity check and are never
verified journal articles. OpenAlex works with no DOI were already listed; they now carry the same label. A rejected
item is printed with its reason (missing title, missing url, or unknown kind).

**Datasets.** `kind` may also be `dataset`: no DOI, the issuer (and document number) and the source URL, listed for
manual download like a paywalled report. A dataset is registered, listed and cited, never converted: the file stays
exactly as downloaded, and no transcript matching applies to it (`reconcile_needs_manual`, the `[x]` check and manual
identity stamping skip it). Ticking `[x]` on its row flips it to `downloaded` and records the source and the date;
`python -m discovery.discover_journal_articles.datasets register <source URL> <downloaded file>` records where the
file lives (relative to `journal-articles/`). `datasets.md`, beside the worklist, lists every dataset: what it is, its
source, whether and when it was downloaded, and the file's location (or "file location not recorded").

## Folders: topic and project folders mix

Papers may sit in topic folders (`economics/`) or project folders (`abca-benefit-cost/`). The audit never forces
either. By default it only records `folder_suggestion` on a manifest entry when a paper's folder differs from its top
OpenAlex topic. To reorganize, ask for it: `python -m tools.audit_metadata --reorganize topic` moves unpinned papers to
their topic folder; `--move FOLDER KEY [KEY ...]` moves the named papers anywhere (`--project` also pins them and
lists FOLDER as a project folder). A converted paper loose in the articles root has no folder, so the audit always
files it under its topic folder (`misc` when it has none). A paper is pinned (never suggested, never moved by
`--reorganize`, left out of topic-folder proposals) when its folder is listed in `.discovery/project_folders.json`
(a JSON list of folder names) or its entry has `folder_kind: "project"`. `fetch_dois --folder X --project` and
`add_sources --project` set that.

**Project tags.** `projects: [slug]` on a sidecar, manifest entry and card (`research_profile.projects`) ties a paper
to a project; a slug is an `independent-research/projects/` folder name (`evidence-map`, `transferability`, ...), the
vocabulary the literature profile already uses, so `folders plan` leaves such a paper where it is. `fetch_dois
--project SLUG`, `add_sources --project SLUG` and `audit_metadata --move FOLDER KEY... --project SLUG` set it (an unknown
slug prints a warning with the known ones). A tagged paper is pinned: the audit never suggests or moves it, and a card
tagged through `literature profile project <folder> <slug>` is pinned the same way.

**Loose papers.** A PDF no manifest entry claims (dropped in by hand) is handled by every audit:
1. Not transcribed yet: listed in `loose_papers.md`; convert it, and the next audit sees it.
2. Transcribed: the audit reads the paper's own text. A DOI printed in the opening is looked up in OpenAlex (one
   request, seconds). Only a record whose title and one author's surname both appear in the paper's opening is
   accepted (`loose_match.py`); this is a text check against the registry record, not a similarity search over
   authors. A paper that prints no DOI is NOT searched by title unless the audit runs with `--deep-match` (below), and
   goes to the review queue with the reason "title search is off". An accepted paper becomes a `downloaded` manifest entry (`matched_by: loose_audit`) with a
   sidecar, is stamped on its card, and, if it sat in the root, is filed under its topic folder.
3. Anything else is queued in `.discovery/loose_review.json` with the reason and any unconfirmed proposal, and shown in
   `loose_papers.md`; it is never filed on a guess. The owner decides on a review page (`accept` the proposal,
   `identify:<doi>`, `source:<kind>|<issuer>|<url or document name>[|<year>]`, or `leave`);
   `python -m tools.audit_metadata --loose-decisions decisions.json` applies the answers. `source:` is for a report,
   evaluation or web page that has no DOI: you name the kind (`report`, `evaluation`, `web_page`, `working_paper`), the
   issuer, and its link or, with no link, a document name (`source:evaluation|FCDO DevTracker|GB-1-204258 Project
   Completion Review|2019`). Nothing is looked up. A link becomes the entry's key; a name becomes a key on the reserved
   host `owner-named.invalid`, which can never be fetched. The paper gets a `downloaded` entry and a sidecar with its kind and
   issuer; run `manual_identity --index-root` (or `convert_journal_articles --backfill-identity`) to stamp its card.
   `--skip-loose-match` turns the lookups off (they send only a DOI or a title of a paper already on disk).

   **Review page (repeatable).** `tools/loose_review_page.html` is the review page: one card per queued paper with
   accept / identify by DOI / name by hand (issuer optional when a link is given; year optional) / leave. It keeps
   what is typed as a draft and sets a card's `choice` only once it is complete, so nothing needs a placeholder.
   To run it: publish the template as an Artifact with the `db` capability, seed its `loose_review/<id>` documents
   from `loose_match.review_rows(articles_dir, folder=None)` (pass a folder to limit it; each row's `choice` starts
   None), let the owner decide, then read the documents back and pass `{row["path"]: row["choice"]}` for the rows
   with a `choice` to `loose_match.apply_decisions` (rows the owner skips stay queued). Papers it adopts in a project
   folder are tagged with that project, on the manifest, the sidecar and (after `attach_identity`) the card.

**Known limit: title search is slow and unreliable, so it is opt-in.** Looking a paper up by title (`--deep-match`:
the top title lines searched in OpenAlex, then in Crossref, which is sent the title only, never a contact address)
costs minutes per paper that cannot be found. Each request has a 30-second timeout and up to 3 attempts with waits, a
paper tries up to 3 titles in 2 registries, and a scan with a garbled first page fails every one of them. There is no
way to know a paper is absent from the registries except by failing, and a paper may simply have no DOI or no OpenAlex
record (reports, working papers, News & Views pieces). A real run on 26 papers in one folder took tens of minutes to
get through 10 of them. So:
- The default audit looks up printed DOIs only and queues every other paper for review, with a reason that says
  whether it was not found or not searched. Review the queue by hand; that is usually faster than the lookups.
- `--deep-match` is for an unattended (overnight) run. Each paper has a time budget
  (`loose_match.DEFAULT_PAPER_BUDGET_SECONDS`, 60 s, checked between lookups, so one slow lookup can overrun it by its
  own retries) and the whole run stops searching after `--loose-max-minutes` (default 120). Papers not reached are
  retried on the next deep run; nothing is adopted without the text check above.

**Which audit runs when.** The daytime audit runs at the end of every `reconcile_needs_manual` (and standalone as
`python -m tools.audit_metadata`); it is fast (printed DOIs only). Nothing runs `--deep-match` by itself: schedule
`tools/run_overnight_audit.ps1` (it passes `--deep-match --loose-max-minutes 180` and logs to a folder you name) as a
Task Scheduler job, and do not run it while a daytime reconcile or audit is running. Windows Task Scheduler is not
part of this repository, so registering the job is a one-time step on the machine.

**Project tag from the folder.** A paper written, adopted or audited while it sits in a folder listed in
`.discovery/project_folders.json` gets that folder's project tag (manifest `projects`, sidecar, and card) when
`independent-research/projects/` has a project of the same name (`projects.folder_project`). A project folder named
differently from its project is tagged with `--project SLUG`.

Long reports: choose `report` on the oversize review to transcribe them and mark their card `publication_kind:
report`; `index_search query --publication-kind report` (or `journal_article`, ...) filters search by kind.

## Requirements

- **Python packages** — Project requirements.
- **Local software** — None.
- **Models** — A local `sentence-transformers` model (`all-MiniLM-L6-v2`).
- **Accounts and keys** — Contact email for scholarly services, optional institutional access.
- **Costs** — None from the discovery code.
- **Input data** — A topic or author query, an exported list, or a DOI list.
- **Cloud resources** — None.
