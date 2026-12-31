# Agent routing convention

Three agents work across this workspace: Claude (Claude Code), Gemini
(Antigravity), and Codex (OpenAI). This file is the single source of truth
for which agent handles what — `CLAUDE.md`, `GEMINI.md`, and `AGENTS.md`
each link here instead of repeating this content, so the convention can't
drift out of sync between them.

## Why route at all

Claude Code sessions run on a fixed per-session token budget. Reading large
files, whole directory trees, or long status docs just to answer "what does
this do" spends that budget on retrieval instead of judgment. Gemini's
context window and Codex's mechanical-task throughput exist to absorb that
kind of work, so Claude's budget stays free for decisions that actually need
it.

## Claude — judgment, architecture, continuity

Use for:
- New project/subproject initiation, brainstorming, design tradeoffs
- Architectural decisions and substantive technical design tradeoffs
- Code review / security review
- Anything that depends on prior decisions or open threads — Claude holds
  cross-session memory in this workspace; Gemini and Codex sessions start
  cold every time
- Technical or product-design decisions escalated by another agent

## Gemini — pipeline operation, documentation, writing, large-context reading

Gemini in Antigravity is the default for:

- Live Socratic tutoring sessions run through `agent/tutor` (start with its `bootstrap` command and follow the
  printed contract); `agent/rag` is for one-off grounded lookups and `/draft` diagnosis, not tutoring sessions.
- Using existing pipelines: live RAG study sessions, resume tailoring for a
  supplied job opportunity, conversions, indexing, and other documented runs.
- Reviewing project documentation for accuracy, clarity, and consistency;
  writing or revising documentation within established behavior.
- Writing and revising project pages and blog posts on the personal website,
  including organizing source material and improving prose in the user's voice.
- Large-context reading: many-file audits, long status-doc/PDF/transcript
  synthesis, full-codebase searches, and large-log/diff triage.

Gemini can make ordinary editorial choices and select documented options
within the user's request. It preserves factual accuracy, citations, resume
claims, and the user's intent. It does not invent results or credentials.
Content drafting does not authorize publishing, deploying, or submitting
applications; act on existing authorization when it explicitly covers those.

For operational tasks, use the existing implementation and configured backend,
confirm input/output locations, and inspect generated results. Follow package
READMEs and local rules for paid batches and shared data. A Gemini-operated
pipeline can still use Ollama or another configured backend internally.

Code defects go to Codex with reproduction details; architecture, new
capabilities, schema changes, and substantive website structure/configuration
tradeoffs go to Claude. Editorial decisions alone do not require escalation.
The website is a separate repository. Its local agent guidance is supplied
by [website PR #3](https://github.com/AaronScherf/AaronScherf.github.io/pull/3).
Check that the chosen website checkout contains that guidance before using
this workflow; a change in the workspace repository does not install files into the website repository.

## Codex — routine, mechanical, well-specified

Use for:
- Git mechanics: rebases, cherry-picks, branch cleanup, routine merges
- Running and fixing unit tests, lint/format passes
- Maintenance/debugging script execution, dependency bumps, boilerplate/CRUD scaffolding

If a "routine" task turns out to need a design decision mid-way (schema
change, a new dependency with real tradeoffs, ambiguous test intent), stop
and flag for Claude rather than deciding it inline.

## Escalation runs both ways

- Gemini finds a routine code failure while operating a pipeline -> send
  Codex the command, expected/actual result, and relevant logs.
- Gemini or Codex encounters an architecture/product decision -> flag it
  for Claude rather than choosing a new design.
- Claude delegates established pipeline usage, documentation review, and
  website writing to Gemini; test fixes, Git mechanics, and maintenance to
  Codex. Large reading/synthesis tasks also default to Gemini.
- These are defaults, not restrictions on the user's explicit assignment.

## Result failures and review cases

Gemini follows [the bug handoff procedure](BUG_HANDOFF.md) for failed checks,
unexpected results, or user-reported incorrect output. It preserves evidence,
writes a local report, and prepares a case for Codex or Claude to review
against the relevant full codebase. Validators passing do not override user
feedback, and a suspected cause is not an established diagnosis.

## Repositories in this workspace (since 2026-12-06)

**The structure changed on 2026-12-06.** Until then everything lived in one repository,
`AaronScherf/ai-sandbox-master` (often called "the monorepo"), including the status docs, the hub vault and the
research notes. That repository is now a private, archived copy on GitHub; do no work in it. The local working folder
(still named `ai-sandbox-master`) keeps its path but is now a clone of the public `AaronScherf/academic-workspace`,
with private repositories mounted inside it at their old paths.

Older handoffs, plans, status docs, trackers, READMEs and agent memories may still describe the old setup: one
repository; `tools.land_branch` landing docs, hub or research changes; research notes gated at landing; PDFs tracked
in Git; `ai-sandbox-master` as a GitHub repository. **Treat any such reference as possibly outdated.** Before acting
on it, check it against this section, and follow this section where they differ. If the difference changes what you
would do and the right route is unclear, ask the owner.

| Repository (GitHub) | Visibility | Local path | How changes land |
|---|---|---|---|
| `academic-workspace` | Public | root of `ai-sandbox-master/` | Branch + worktree, `tools.land_branch check`, owner approves the change ID, `land` pushes |
| `academic-workspace-docs` | Private | `ai-sandbox/academic-rag-model/docs/` | Direct commits on `main`; agents may push |
| `academic-workspace-hub` | Private | `ai-sandbox/academic-hub/` | Direct commits on `main`; agents may push |
| `academic_notes` | Private | `ai-sandbox/academic-hub/academic_notes/` | Its own repository (tablet sync); see `ai-sandbox/academic-hub/CLAUDE.md` |
| `academic-workspace-research` | Private | `ai-sandbox/research/` | Direct commits on `main`; agents may push; its `pre-push` hook runs the citation gate |
| Project repositories | Mixed | `ai-sandbox/research/independent-research/projects/<name>/` | Each its own repository, ignored by the research repository; follow its own `AGENTS.md`/`protocol.md`, or ask |
| `AaronScherf.github.io` | Public | `ai-sandbox/personal-website/AaronScherf.github.io/` | Branch + worktree, `tools.land_website check`, owner approves the change ID, `land` pushes |
| `academic-workspace-vr` | Private | `ai-sandbox/virtual-reality/` | Direct commits on `main`; agents may push |
| `academic-network`, `trading` | Private, no remote | `ai-sandbox/academic-network/`, `ai-sandbox/trading/` | Own repositories; follow their own instructions |

- The public repository ignores every private path above, so `git status` at the root never shows their changes.
  Run Git inside the repository that owns a file (`git -C <folder>`); check with
  `git -C <folder> rev-parse --show-toplevel` before staging.
- Worktrees of the public repository do not contain the private repositories. Read and write private files in the
  main checkout, and never copy private content into a public repository, its commit messages or its issues.
- "Agents may push" covers only the three private `academic-workspace-*` repositories, after a commit that stages
  explicit paths. It does not cover the public repositories (landing only), project repositories (follow their rules
  or ask), or skipping hooks: never use `git push --no-verify`.
- One writer per repository at a time still applies to the direct-commit repositories: check `git status` first and
  leave other sessions' uncommitted changes alone.
- Each new clone of the research repository needs `git config core.hooksPath .githooks` to enable its hook.
- Records (docs repository): `status/tools/2026-12-06-switch-run-record.md`,
  `status/tools/2026-12-07-publish-and-relink-record.md`.

## Shared rules, all agents, all repos in this workspace

For the public workspace repository and the website, follow [the worktree procedure](WORKTREE_WORKFLOW.md) before
writing: one task, one branch, one worktree, one writer; integration is serialized. The private repositories take
direct commits on `main` instead (see the table above).

- **Private folders.** `ai-sandbox/academic-rag-model/docs/`, `ai-sandbox/academic-hub/`, `ai-sandbox/research/`,
  `ai-sandbox/academic-network/`, `ai-sandbox/trading/`,
  `ai-sandbox/virtual-reality/`, and any other Git repository under `ai-sandbox/` except the public
  `ai-sandbox/personal-website/` hold private data. They may be absent; a worktree
  never contains the ones that are separate repositories, so look in the main checkout before concluding one is missing.
  A rule that names a file in them applies when that file exists. Do not read them unless the task is about them, and
  never copy their content into public files, agent memory or commit messages.
- Never `git add -A` / `git add .`. Stage explicit task paths only and
  preserve unrelated changes encountered during handoff. This does not permit
  concurrent writers in one worktree.
- Check `git status` before staging or committing; don't assume a broad add
  is safe.
- Deliverables and artifacts produced during agent sessions (such as study
  guides, tutoring hints, audits, synthesized notes, and generated files) must
  be persisted to their proper repository or vault destination (e.g.
  `academic_notes/`), not left solely in temporary agent session storage.
- **Python.** Never run workspace code with the bare system `python`: it has only what was installed globally and
  lacks the project's packages (for example `pypdfium2`), so a landing check run with it fails on tests unrelated
  to the change. A venv is a separate set of packages for one project; call the right interpreter by its full path.
  - Pipelines, `tools.*`, tests and landing (`tools.active_work`, `tools.land_branch`):
    `ai-sandbox\academic-rag-model\.venv\Scripts\python.exe`, run from `ai-sandbox/academic-rag-model/`. There is one
    venv, in the main checkout; use it from a worktree as well (the commands in
    [the landing procedure](WORKTREE_LANDING.md) already do).
  - A project repository under `ai-sandbox/research/independent-research/projects/<name>/` (reprokit and repos
    generated from it) has its own `.venv`, created by `uv sync --locked`; that venv holds `copier` and reprokit.
    `uv` may not be on the PATH in agent sessions, so call `.venv\Scripts\python.exe -m pytest` (and
    `.venv\Scripts\ruff.exe check`) directly.
  - If a venv is missing or lacks a package, say so and ask; do not install into the system Python.
- **Parallel Gemini handoffs.** Waiting on Gemini runs is the usual bottleneck. When a task needs several handoffs
  to Gemini and it is safe to do so, write the prompts so they can run at the same time in separate Gemini sessions
  (one session per run, so no session sees another's answers). Safe means the runs touch different run folders and
  no run's input depends on another's output. Filling task cards is parallel-safe; **applying results is not**, when
  several runs write the same shared files (index shards, a ledger) without a lock. So in a parallel batch, tell the
  Gemini sessions to fill the cards and *not* run `submit`; the integrating agent then submits the runs one after
  another. Runs that depend on each other (for example tag level 2 after level 1) stay sequential; stage every
  independent run in the same turn rather than one per turn.
- **Course sources are not literature citations.** References to the owner's internal academic materials,
  including local copies of assigned textbooks, lecture slides, notes, recitations, problem sets and exams,
  are course-source locators. Verify them against the local material and give the title and the relevant
  chapter, section or page. They need no registry lookup, no `reference_checker.review raise` run and no
  owner approval, whether they appear in source lines, study guides or handoff reports. If a draft directly
  cites an external scholarly work mentioned in a course source, that work follows the "Citing literature"
  rules below. Example: a guide that cites *Microeconomic Theory* §19.E from the local textbook files
  proceeds without the checker; a guide that cites an article it found through that chapter verifies the
  article.
- **Citing literature.** Any agent writing or revising a research note or website page that cites
  external scholarly literature follows the "Citing literature" rules in the root `CLAUDE.md` (the same rules are in
  `AGENTS.md` and `GEMINI.md`): give every citation the work's title, run
  `python -m reference_checker.review raise <note>` before handing off, fix every defect, report the
  counts, and never write `[source-verified]` or a similar tag by hand. The gates enforce this:
  the research repository's `pre-push` hook (`reference_checker.pre_push`) for notes under
  `ai-sandbox/research/`, which is its own private repository that `tools.land_branch` never sees,
  and `tools.land_website` for the website's `content/`.
- Don't copy this file's content into `CLAUDE.md` / `GEMINI.md` /
  `AGENTS.md` — link to it and add only agent-specific notes locally.

## Open question

Whether Gemini Antigravity and Codex auto-discover a repo-root `GEMINI.md` /
`AGENTS.md` when a session is launched from a subproject directory (the way
Claude Code reads CLAUDE.md relative to cwd) is unconfirmed as of
2026-09-23 — check each tool's docs. If a tool only reads its context file
from cwd rather than walking up, root-only `GEMINI.md`/`AGENTS.md` won't be
seen from inside `academic-rag-model/` or `academic-hub/`, and per-subproject
copies would need to be added.
