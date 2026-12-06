# Journal Discovery Pipeline

## Status

2026-12-01. Discovery ranks results and tracks full-text acquisition separately. Reliability classification and validation are supported, and access still depends on the source and the user's entitlements.

Resolves a faculty name or topic query into full-text PDFs on disk, one step
upstream of [`convert_journal_articles/`](../../pipelines/convert_journal_articles/):
searches OpenAlex, scores candidates for relevance, and fetches full text
through a chain of open-access sources (falling back to a manual-download
worklist when none succeed), so `convert_journal_articles.py` can pick up the
result exactly as it does for manually-added papers.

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
- `EZPROXY_SESSION_COOKIE` -- optional. Only needed for gated (non-open-
  access, non-arXiv) papers. See "EZProxy setup" below before relying on
  this for real use.
- `CORE_API_KEY` -- optional. A fourth, free open-access-discovery tier
  (tried after Semantic Scholar, before arXiv). Register a free key at
  [core.ac.uk/services/api](https://core.ac.uk/services/api); the tier
  is silently skipped, same as EZProxy without a cookie, when unset.
- `ZOTERO_LIBRARY_ID` / `ZOTERO_API_KEY` -- optional, only needed with `--zotero`.

## Step 2: Run it

```powershell
python -m discovery.discover_journal_articles.discover --faculty "Alexander de Sherbinin" `
  --relevance-prompt "climate-forced displacement and migration vulnerability"

python -m discovery.discover_journal_articles.discover --topic "climate-forced displacement" `
  --relevance-prompt "empirical measurement of displacement, not policy commentary" `
  --max-results 50
```

- `--faculty` / `--topic` are both repeatable and can be combined in one run.
- `--relevance-prompt` is required: describe what you're actually looking
  for, not just the author/topic name -- it's what every candidate's
  abstract is scored against (locally, via `sentence-transformers`, no
  Gemini API cost) before any full-text access is attempted.
- `--relevance-threshold` (default `0.5`), `--max-results` (default `100`),
  `--max-examined` (default `300`) control the two-layer volume cap from
  the spec's S1 -- tune the threshold empirically against a few real runs
  before trusting the default.
- `--pace-per-hour` (default `25`, jittered +/-30%) applies **only to the
  EZProxy tier** -- confirmed 2026-09-02 that OA/arXiv downloads carry
  none of the account-safety risk this exists for (they hit diverse,
  unrelated hosts, not the institutional proxy), so they're never paced. Don't
  raise this casually; it protects your own institutional EZProxy access
  from automated-abuse detection.
- `--zotero` additionally pushes fetched papers into a Zotero collection
  matching the topic folder.
- Output: PDFs land in `research/journal-articles/<topic>/`, auto-created
  from each paper's top OpenAlex concept if it doesn't already exist, each
  with a `.meta.json` sidecar (title/authors/year/DOI/concepts/relevance
  score). A `research/journal-articles/.discovery/seen.json` manifest
  tracks what's already been fetched or flagged, across runs.
- Every run also (re)writes `research/journal-articles/needs_manual_downloads.md`
  from the *entire* current manifest, not just this run's results -- a
  click-through Markdown list of every paper auto-fetch couldn't reach
  (title linking to its DOI, and exactly which auto-created topic folder
  to save the PDF into once you download it by hand). A paper you drop
  into that folder is picked up automatically the next time
  `convert_journal_articles.py` runs -- no separate step needed.
- This step never calls into `core/indexer/` or `convert_journal_articles.py`.
  Run that separately (`--dry-run` first, as its own docs already say)
  once you're happy with what landed on disk.

## Step 3: Reconcile manual downloads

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

Right after reconciling, this also runs a metadata/folder audit
automatically (`audit_metadata.py`, requires `OPENALEX_CONTACT_EMAIL` --
skipped with a warning if that's not set) -- re-checking every newly
converted paper's folder placement and tag sync against fresh OpenAlex
data and the academic-hub index (both auto-corrected when there's a
well-defined right answer), and flagging title/author mismatches it
can't safely auto-fix into `metadata_audit_flags.md`. Already-audited
papers are skipped on later runs. For a full forced re-audit (e.g.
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

Fetches full text only for checked candidates, through the same
Unpaywall -> Semantic Scholar -> CORE.ac.uk -> arXiv -> EZProxy chain
as any other route. A confirmed candidate that can't be auto-fetched lands in
`needs_manual_downloads.md` exactly like any other route's outcome --
nothing downstream treats a snowball-sourced paper any differently once
you've confirmed it.

An unchecked candidate is never re-proposed on a later `propose` run --
leaving it unchecked *is* the reject; there's no separate action
needed. Change your mind later by checking it before your next
`confirm`.

## EZProxy setup

`EZPROXY_SESSION_COOKIE` is a manually-obtained session cookie, not
automated login. **Confirmed live:** visiting the bare
`https://<institution-proxy>` does *not* prompt a login -- it just
serves a menu of proxied resources, since EZProxy only authenticates when
asked to proxy a specific target. To actually get a session cookie, visit
the same URL shape the code itself builds, for one real article you have
legitimate access to:

```
https://<institution-proxy>/login?url=https://doi.org/<a-real-gated-doi>
```

That routes through the institution's SSO (CAS/Shibboleth, with 2FA) and lands
you on the article via the proxy -- at which point the session cookie is
set for `<institution-proxy>` in your browser. Copy its value from
DevTools (Application/Storage -> Cookies -> `<institution-proxy>`).
It will expire; when gated-paper fetches start failing
(`needs_manual_download` climbing), re-obtain it the same way. Semi-
automated browser login is a deliberate non-goal for now (see the design
spec's S9) -- revisit only if the manual hand-off proves too brittle in
practice, per the validation below.

Before relying on this for a real discovery run, validate it manually:

```powershell
python -m discovery.discover_journal_articles.manual_validate_ezproxy `
  --doi <real-gated-doi-1> --doi <real-gated-doi-2> --doi <real-gated-doi-3> `
  --pace-per-hour 25
```

Pick 5-6 real DOIs you know are gated behind your institution's subscriptions.
This takes roughly `N * (3600/25)` seconds at default pacing (~12 minutes
for 5 DOIs). Record the outcome below.

## EZProxy validation results

**Tested live 2026-09-01.** The blocker in practice isn't
cookie freshness -- it's that major publishers (confirmed against both
Taylor & Francis and Elsevier/ScienceDirect) front their sites with
Cloudflare bot protection that blocks a scripted request's fingerprint
directly, before institutional proxy authorization is even the limiting
factor. Expect `needs_manual_download` often for gated papers; that
fallback is correct, working behavior, not a bug. OA/arXiv tiers are
unaffected. Working around Cloudflare's bot detection itself is out of
scope (see the status doc for why).

**Update, 2026-09-03:** a real instance of this same failure class
(a CORE.ac.uk `downloadUrl`, not EZProxy) turned out to be fixable with
just a realistic `User-Agent` header -- `_download()` now always sends
one, benefiting every tier automatically, EZProxy included. This is a
real, low-cost improvement, but the original EZProxy test above predates
the fix and hasn't been re-run, so it's not confirmed whether a UA alone
would clear EZProxy's specific wall too (the original finding pointed at
TLS/JS fingerprinting as well, not just the UA string) -- worth
re-testing if EZProxy volume ever becomes worth revisiting.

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
  resolved in OpenAlex, fetched through the same OA -> arXiv -> EZProxy
  chain, and recorded in the same manifest, so anything that cannot be
  fetched lands on `needs_manual_downloads.md`. A DOI already `fetched`
  or `downloaded` is skipped without a network lookup; a `needs_manual`
  one is retried.
- `--folder NAME` puts the whole batch in one folder under the articles
  dir (default is the usual top-concept routing).
- `--dry-run` resolves each DOI in OpenAlex and reports whether OpenAlex
  lists an open-access copy; it downloads and writes nothing.
- A DOI OpenAlex does not know is reported as `not_in_openalex` and gets
  no manifest entry. `doi_fetch_report.md` (beside `seen.json`) lists
  every DOI's outcome: fetched, already_seen, needs_manual,
  not_in_openalex, not_a_doi, not_attempted_time_budget.
- Not checked: that a downloaded PDF is really the requested paper. Use
  `tools.reconcile_needs_manual` (DOI/title match on the converted `.md`)
  after conversion.

## Requirements

- **Python packages** — Project requirements.
- **Local software** — None.
- **Models** — None for discovery.
- **Accounts and keys** — Contact email for scholarly services, optional institutional access.
- **Costs** — None from the discovery code.
- **Input data** — A topic or author query.
- **Cloud resources** — None.
