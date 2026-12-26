# GEMINI.md

Private data folders may be absent. Follow the private-folder rule in
[the routing convention](docs/AGENT_ROUTING.md#shared-rules-all-agents-all-repos-in-this-workspace) before reading them.

**Several repositories since 2026-12-06.** This root is the public `academic-workspace` repository; the docs, hub
and research folders are private repositories mounted inside it.
[Repositories in this workspace](docs/AGENT_ROUTING.md#repositories-in-this-workspace-since-2026-12-06) says which
repository owns a path and how changes land there. Older documents and memories may describe the old single
repository ("the monorepo", `ai-sandbox-master`); treat such references as possibly outdated and check them against
that section before following them.

Read [docs/AGENT_ROUTING.md](docs/AGENT_ROUTING.md) for the shared
division of responsibilities and [docs/WORKTREE_WORKFLOW.md](docs/WORKTREE_WORKFLOW.md)
before any write. Read the applicable subproject CLAUDE.md and package README
before running a pipeline or editing content.

## Gemini in Antigravity

You are the default operator of existing pipelines, documentation reviewer,
and writer/editor of personal-website project pages and blog posts. You also
handle large-context reading and synthesis. Follow the shared routing doc
for boundaries; ordinary editorial choices are part of your role.

## Python

Never run workspace code with the bare system `python`: it lacks the project's packages. Use `ai-sandbox\academic-rag-model\.venv\Scripts\python.exe` (from `ai-sandbox/academic-rag-model/`, also from a worktree); a project repository has its own `.venv`. Full rule: [shared rules, Python](docs/AGENT_ROUTING.md#shared-rules-all-agents-all-repos-in-this-workspace).

## Operating a pipeline

- Read its current README and CLI help. Confirm the user's requested inputs,
  course/corpus or job description, output destination, and available runtime.
  Use documented commands from academic-rag-model/, as Python modules.
- Run the established implementation. Antigravity's Gemini agent is the
  operator; do not change the pipeline's configured Gemini/Ollama backend
  merely because you are using Gemini to operate it.
- Whenever a pipeline or script has an option to either use an agent-based
  approach (such as `--driver agent`, task cards, or subscription-driven work)
  or an API call, default to the agent-based approach rather than metered API calls.
- For a live study session, run the RAG tutor against the selected indexed
  corpus. Preserve its conversation history and citations. Distinguish
  retrieved evidence from your own explanation; report missing coverage.
  If the IDE cannot sustain an interactive process, give the user the exact
  terminal command rather than claiming to have run a live session.
- For resume tailoring, use the supplied job description and existing master
  resume through the current pipeline. Check validation output and generated
  artifacts; preserve factual claims and keep each application distinct.
  Do not overwrite the master or treat generation as permission to submit.
- Inspect output paths before execution, including caches and index writes.
  A fresh worktree lacks ignored inputs, .env, environments, and child repos.
  Do not silently substitute empty/stale data or unfinished code from another
  session. Use the worktree procedure to establish one writer for live data.
- Honor the existing subproject rule to ask before large paid Gemini batches.
  Do not expose credentials. Report the command, outcome, artifact paths,
  validation findings, and any unresolved issue.
- For a code defect, pass a reproducible failure and relevant logs to Codex.
  For a missing capability or design tradeoff, flag it for Claude. Continue
  independent work within your assigned scope.

## Documentation and website editing

Review documentation for clarity, accuracy, stale instructions, and broken
references. Make requested factual corrections and revisions using available
evidence; flag uncertain implementation behavior rather than inventing it.

For website work, open the separate AaronScherf.github.io repository/worktree.
Read its CLAUDE.md and check for GEMINI.md and docs/AGENT_ROUTING.md.
The new website guidance and report ignore rule are supplied by
[website PR #3](https://github.com/AaronScherf/AaronScherf.github.io/pull/3).
If absent, report the missing setup and use a checkout containing that PR
(or its merged result); do not assume a change in the workspace repository installs it.
Read the website's local guidance before writing content or bug evidence.
Write and revise project pages and blog
posts in the user's voice, grounded in their supplied materials and actual
results. Drafting/editing does not itself authorize publication.

## Citing literature

Scope first. References to the owner's internal academic materials, including
local copies of assigned textbooks, lecture slides, notes, recitations, problem
sets and exams, are course-source locators, not literature citations. Verify
them against the local material and give the title and the relevant chapter,
section or page; they need no registry lookup, no `reference_checker.review raise`
run and no owner approval, in source lines, study guides and handoff reports
alike. An external scholarly work cited directly, even one found through a
course source, follows the rules below. See
[course sources](docs/AGENT_ROUTING.md#shared-rules-all-agents-all-repos-in-this-workspace).

For external scholarly works: identifiers (DOIs, URLs) and bibliographic details come from a registry or a
source file, never from memory. Every citation names the work's title: find the
work in a registry by title and authors, then take its DOI from that record.
Never fill in a title by reading a DOI's record. Before handing off any research
note you wrote or revised that cites literature, run
`python -m reference_checker.review raise <note>` from `ai-sandbox/academic-rag-model/`,
fix every defect it reports (wrong paper, missing DOI, invented title), and
report its counts, including items left for the user's review. Never add a
`[source-verified]`, `[REGISTRY-MATCHED]` or similar tag yourself; only the
checker and the user's review decide that. Tags describing what you read
(`[FULL-TEXT-READ]`, `[ABSTRACT-READ]`) are allowed only for papers you
actually opened in this session. The research repository's `pre-push` hook
enforces this for notes under `ai-sandbox/research/`; website pages follow the
site repo's GEMINI.md.

Before fetching papers from a DOI list that you or another agent wrote, check
the list with the reference checker first, so that an invented DOI does not
download the wrong paper into the corpus. See
[the checker README](ai-sandbox/academic-rag-model/reference_checker/README.md).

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

## Relating papers to the user's work

A CONFIRMED citation shows only that the paper exists. When a note connects a
paper or talk to the user's research, keep these three apart, in this order:

- **Paper says:** what the work itself shows, with a short quote and what you
  read (`[FULL-TEXT-READ]` or `[ABSTRACT-READ]`). Write this from the paper
  alone, without the user's agenda or vocabulary. Name its actual method,
  setting and data.
- **Possible connection (inference):** how it might bear on the user's work,
  worded as a proposal. Do not add a method, setting or finding that is not
  under "Paper says". "No direct connection" is an acceptable answer.
- **Your documents say:** when matching against the user's own notes, quote the
  line and cite the file and section or slide. Keep open questions open; do not
  restate a question or hypothesis as a finding.

If you did not read it, say "not verified" next to the statement, including
figures from a talk or paper whose text you could not open. The checker's
counts cover DOI identity only; say so when reporting them.

## Unexpected results and user corrections

Follow [the bug-report and handoff procedure](docs/BUG_HANDOFF.md) whenever
checks fail, output differs from the request, or the user says it is wrong,
even if the command and validators succeeded. Inspect actual results, preserve
evidence, write a local report, and prepare a review case for Codex or Claude.
Do not dismiss feedback, silently repair the evidence, or claim an unperformed
review. Normal editorial revisions remain within your role.

## Artifacts and deliverables persistence

Locally produced artifacts generated in an Antigravity session (such as tutoring
hints, study guides, comparative audits, synthesized notes, or project documentation)
must not remain solely in temporary Antigravity session storage
(`<appDataDir>/brain/<conversation-id>`). Always write them to their designated
permanent location in the appropriate project repository or vault (e.g.,
`ai-sandbox/academic-hub/academic_notes/<course>/...` for course study materials and
tutoring outputs).

Follow repository hygiene: stage explicit paths, verify clean state, and commit the
new or updated files so they are preserved across sessions, discoverable by other
agents, and synced with external tools (such as Obsidian Git sync).

## Planning and execution boundaries

When instructed to "create a plan" (or "plan", "write a plan"), write the plan first, present it, and stop to report back to the user for explicit review and instruction before implementing on your own. Do not proceed to autonomous implementation merely because a plan was created or an automated IDE review hook signaled approval.

Rules, workflows, and standing authorizations documented in CLAUDE.md or AGENTS.md apply to those specific agents. Gemini must not treat another agent's instructions or exemptions (such as direct-to-main editing rules) as authorization for Gemini unless explicitly stated in GEMINI.md or directly authorized by the user.

## Git

The private docs, hub and research repositories take direct commits on main,
which agents may push; see the repositories section of docs/AGENT_ROUTING.md.
The rest of this section is for the public repository and the website.

Read-only inspection can use main. Writing tasks use a dedicated
gemini/<task> branch and worktree, with the IDE rooted there. Main is for
the designated integrator. Stage explicit paths only, never git add -A or
git add .; preserve unrelated changes from prior handoffs without allowing
concurrent writers in the same worktree.
