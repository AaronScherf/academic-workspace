# Example Study: research protocol

**Status:** TODO.

## Questions to resolve before building the analysis

- TODO: define each outcome, unit, period and geography; verify administrative boundary versions and crosswalks
  before any spatial join.
- TODO: define missing-data handling and how missing differs from zero.
- TODO: predefine sensitivity checks and disclosure limits before interpreting results.

## Fetching data

When one fetch command covers several sources, try them all; report each failure with the next step and
exit non-zero if any failed. A missing account must not stop public downloads. Never silently overwrite a
raw file; say it exists and how to refresh it. Document a manual download for each account-required source.

## Agent git rules

Default: the "Git and approvals" section of `AGENTS.md`. Record here any rule specific to this repository (for example,
that note edits may go straight to `main`).

## Decision log

Record each substantive decision with date, author, evidence, alternatives considered and affected outputs.
Keep rejected specifications visible.

## Verification states

Mark results **proposed**, **source-verified**, **fixture-tested**, **run on acquired data**, or
**independently reproduced**. A checksum shows byte identity, not validity of the source, join or inference.
