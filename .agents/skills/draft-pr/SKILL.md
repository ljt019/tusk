---
name: draft-pr
description: Draft a pull request title and body from the current branch without creating or modifying a pull request.
user-invocable: true
---

# PR Drafting

Check the working tree before drafting. If it contains staged, unstaged, or
untracked changes, stop and ask whether to include those changes, ignore them, or
cancel the draft. Continue only after the user chooses. If included, inspect them
alongside the committed branch diff; if ignored, exclude them from the draft.

Fetch `main` from `origin`. If the fetch fails, stop and report the
failure. Compare the selected changes against `origin/main` using the
merge base. If there are no changes to describe, stop and report that instead of
inventing a draft.

Inspect the actual diff as the source of truth. Use commit messages only as
supporting context, never as a substitute for reading the diff. Do not run tests,
builds, linters, type checks, or other verification commands while drafting.

Draft the pull request body using [format.md](format.md).

Return only two triple-backtick Markdown blocks. The first should be the title, and the 
second should be the pull request body.

Never create, open, publish, or modify a pull request. This skill only drafts a
possible title and body for the user and returns them inline in chat.