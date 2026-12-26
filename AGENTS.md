# AGENTS.md

Private data folders may be absent. Follow the private-folder rule in
[the routing convention](docs/AGENT_ROUTING.md#shared-rules-all-agents-all-repos-in-this-workspace) before reading them.

**Several repositories since 2026-12-06.** This root is the public `academic-workspace` repository; the docs, hub
and research folders are private repositories mounted inside it.
[Repositories in this workspace](docs/AGENT_ROUTING.md#repositories-in-this-workspace-since-2026-12-06) says which
repository owns a path and how changes land there. Older documents and memories may describe the old single
repository ("the monorepo", `ai-sandbox-master`); treat such references as possibly outdated and check them against
that section before following them.

Work happens in `ai-sandbox/academic-rag-model/` (Python
pipelines) or `ai-sandbox/academic-hub/` (the content vault they populate);
each has its own `CLAUDE.md` with commands, scope, and gotchas that apply
regardless of which agent is running — read the relevant one before editing
there. See `docs/AGENT_ROUTING.md` for the full multi-agent convention.

## What Codex is for in this workspace

Routine, well-specified, mechanical work: git mechanics (rebase,
cherry-pick, branch cleanup), running/fixing unit tests, lint/format passes,
maintenance script execution, dependency bumps, boilerplate.
Using existing pipelines for study or resume tailoring, documentation review,
and website writing defaults to Gemini; see the shared routing convention.
If a task turns out to need
a design decision mid-way, stop and flag for Claude rather than deciding it
inline.

Running an existing pipeline on workspace materials, when requested by the
user, authorizes its documented API calls and the data transfers they require;
keep calls within the requested inputs and options, and ask only if the run
would materially expand that scope.

## Owner decisions and task stages

If the user asks Codex to check back in or report a plan before executing,
report the planned execution and stop the turn. Do not run tools or commands,
create a worktree, call an API, or change files for that task until the user
explicitly authorizes proceeding after the report.

Treat workflow stages literally. A statement that a batch is already approved
describes existing state; it does not authorize approving additional proposals.
Verify which items are approved before writing owner decisions, and apply only
the specific decisions the user asks to make.

A request to select, rank, or recommend a to-do item authorizes assessment and
a recommendation only. Do not create a worktree, edit files, run implementation
tests, or commit for that item until the user explicitly asks to start or fix it.
Once implementation is requested, follow the Git landing approval rules below.

## Codex completion updates

- After a long-running code task or multi-stage implementation, summarize the
  completed work and the current project status. Include the verification
  results and any remaining tasks or gates; reporting only that tests finished
  is not enough. Distinguish a reviewed design, passing fixture tests, a
  successful live run, and behavior observed over time; do not present one as
  evidence of another.
- End each user-facing response with a concise question about next steps. When
  work remains, recommend the most useful next action; when no follow-up is
  apparent, ask whether the user wants to continue with another task or stop.

## Local file links for review

Whenever asking the user to review a file, or responding to the user's request
for a file to review, include a clickable Markdown link to that file in local
project storage. Use the full absolute Windows filepath as the visible label
and the absolute forward-slash path in angle brackets as the link target:

```markdown
[C:\path\to\repo\AGENTS.md](<C:/path/to/repo/AGENTS.md>)
```

Resolve the actual file location before linking: use the task worktree for
unmerged changes and the main checkout after landing. Do not substitute a bare
filename, a code-formatted path, or a GitHub link for the clickable local path.

Whenever a local file link is meant to open a file for the user, also print its
full absolute Windows filepath as a separate, copyable line. The path is a
fallback for chat clients that do not open local Markdown links; include both.

## Planning and architecture work

When explicitly asked to plan or design a project change:

- Before proposing architecture, read the relevant subproject guidance and
  package README, then search for existing tools, specs, status docs, and
  conventions that solve part of the problem — concretely, check `tools/`,
  `docs/superpowers/{specs,plans}/`, `docs/status/<package>/`, and
  `docs/trackers/academic_hub_to_do.md` for adjacent or already-planned work,
  not just the package you're extending. Name the relevant files and
  distinguish verified behavior from assumptions.
- Turn the request into explicit requirements and constraints first. Don't
  re-ask questions the user or project rules have already answered; reserve
  open questions for decisions that remain genuinely unresolved.
- For workflows spanning tools or pipelines, make a capability table covering
  discovery, scope, side effects and cost, outputs, idempotency, and
  verification. Identify unsupported behavior as a prerequisite instead of
  assuming it exists.
- For scheduled or unattended workflows, specify the actual execution
  mechanism, scan cost, persistent state, retry behavior, and what happens
  when no human is available. Separate internal machine state from the human
  review surface, and verify that the proposed interface can be used by the
  requested execution mode. When a project convention already governs the
  human-decision surface (e.g., the interactive-Artifact-by-default rule in
  `academic-rag-model/CLAUDE.md`), follow it, or state explicitly why the
  execution mode makes it inapplicable and what replaces it — don't treat a
  settled convention as an open design axis.
- Define stable identity and state transitions for recurring findings.
  Explain how changed inputs invalidate prior decisions and how declined or
  deferred items avoid recurring as new alerts.
- Map every repository and write destination. Verify which paths share a
  Git repository, which are nested or external checkouts, and how sync
  processes affect writes. Never infer that a directory is a separate
  repository from its name or role.
- After incorporating design review, re-read the original request and derive
  the smallest usable release again. State which new infrastructure (such as
  a server, persistent store, locking, or a multi-phase rollout) is necessary
  for that release, which belongs to later phases, and which early phase can
  deliver value on its own.

## Project implementation

- Before a multi-stage implementation, map every requirement and the plan's
  global constraints to tasks and acceptance evidence, including constraints
  stated outside individual task acceptance criteria. Record what is blocked
  or deferred. After each milestone, update the plan's status and distinguish
  implemented behavior, fixture-tested behavior, live observations, and work
  still unverified.
- Before enabling a repair action, require an exact target selector,
  machine-readable results for each target, coordination with every writer to
  each destination, atomic output where interruption could corrupt state, and
  a post-run audit. If any part is missing, keep that action blocked.
- For a scanner or migration, compare a small, varied sample of live read-only
  findings with the underlying files or records. Record false positives and
  correct classification rules before treating aggregate counts as reliable.

## Python

Never run workspace code with the bare system `python`: it lacks the project's packages. Use `ai-sandbox\academic-rag-model\.venv\Scripts\python.exe` (from `ai-sandbox/academic-rag-model/`, also from a worktree); a project repository has its own `.venv`. Full rule: [shared rules, Python](docs/AGENT_ROUTING.md#shared-rules-all-agents-all-repos-in-this-workspace).

## Git

This section is for the public repository and the website. The private docs, hub and research repositories take
direct commits on `main`, which agents may push; see
[Repositories in this workspace](docs/AGENT_ROUTING.md#repositories-in-this-workspace-since-2026-12-06).

Before any write, follow [the worktree procedure](docs/WORKTREE_WORKFLOW.md).
Use a dedicated `codex/<task>` branch and worktree; launch the session there
and keep shell and IDE edits inside it. Main is for the designated integrator.

Stage explicit task paths only, never `git add -A` / `git add .`.
Preserve unrelated changes encountered during handoff; their presence does
not authorize concurrent writers in this worktree.

## Citing literature

Scope first. References to the owner's internal academic materials, including local copies of assigned textbooks, lecture slides, notes, recitations, problem sets and exams, are course-source locators, not literature citations. Verify them against the local material and give the title and the relevant chapter, section or page; they need no registry lookup, no `reference_checker.review raise` run and no owner approval, in source lines, study guides and handoff reports alike. An external scholarly work cited directly, even one found through a course source, follows the rules below. See [course sources](docs/AGENT_ROUTING.md#shared-rules-all-agents-all-repos-in-this-workspace).

The rules below apply to anything Codex writes that cites external scholarly works, including test fixtures and status docs that name papers. Reference: [reference checker README](ai-sandbox/academic-rag-model/reference_checker/README.md).
- Take identifiers (DOIs, URLs) and bibliographic details from a registry lookup or a source file, never from memory.
- Give every citation the work's title. Find the work in a registry by title and authors, then take its DOI from that record; never fill in a title by reading a DOI's record.
- Before handing off a note that cites literature, run `python -m reference_checker.review raise <note>` from `ai-sandbox/academic-rag-model/`. Fix every defect, and report the counts.
- Never write a `[source-verified]`-style tag yourself.
- Never hand-edit `.reference_checker_review/` files. Decisions go through the review page and `python -m reference_checker.review apply`.
- Tests for the checker use recorded registry answers only.
- A landing stopped by `STOP: citation gate` (or a research push stopped by `citation gate: push blocked`) is a finding to report, not a check to work around. Report the per-note counts to the user.

## Looking up articles

When you search for research articles to read or cite (a web or database search, or a list from another agent),
collect them in a JSON list before you use any of them: one object per article with `title`, `authors`, `year`,
and `doi`, `url` and `where_found` where you have them. Run
`python -m reference_checker.lookup items.json` from `ai-sandbox/academic-rag-model/` once per search session, not
once per article. It checks identity only (that a registry holds this work with these authors, year and title),
not what the paper says. Never drop an item it flags. Describe anything marked FLAGGED, DEFECT or GRAY_CANDIDATE as
unverified wherever you use it, and never tag it `[source-verified]`. Reports and programme documents are not
journal articles: GRAY_CANDIDATE items go to the no-DOI source route (`add_sources`, Route 5 in the journal discovery README), recorded with a kind and issuer and never as verified journal articles. See
[the checker README](ai-sandbox/academic-rag-model/reference_checker/README.md#batch-lookup-for-agents).

## Bug report intake

Follow [reviewer responsibilities](docs/BUG_HANDOFF.md#reviewer-responsibilities).

## Owner rules

When `ai-sandbox/academic-rag-model/docs/owner-agent-rules.md` exists (look in the main checkout), read and follow it
before running a pipeline that calls an API. Without it, no standing authorization exists: ask first.
