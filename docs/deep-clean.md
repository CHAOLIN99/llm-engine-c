# Deep clean

A cleanup pass after every 3 merged PRs. `.github/workflows/deep-clean.yml` opens a `deep-clean` issue listing those PRs; `sh scripts/deep-clean-due.sh` shows the count locally. This file is read only during a deep clean, so it costs nothing in other sessions.

Goal: the code and docs get smaller and truer. No new features, no behaviour changes.

## Steps

1. **Scope.** Only the files the listed PRs touched: `gh pr view <n> --json files --jq '.files[].path'` for each, deduplicated. Do not widen it.
2. **Lock behaviour.** Run the check command (`sh scripts/check.sh`) first and keep the output. Add a test before touching any code that has none. The plain-loop kernels look like duplicates of the fast ones; they are the reference, so keep them.
3. **Machine checks first** (cheap, no model reasoning): unused functions (`cppcheck`), duplication (`jscpd`), complexity (`lizard`), compiler warnings. Fix what they report.
4. **Slop pass**, one smell at a time, rerunning `sh scripts/check.sh` after each:
   dead code and unused functions → duplicated logic → needless wrappers and single-use abstractions → stale comments ("now", "fixed", step narration) → weak or missing tests.
   Optional, with oh-my-claudecode: `/oh-my-claudecode:ai-slop-cleaner <files>` on Sonnet.
5. **Docs.** Make `AGENTS.md` match the code: delete stale lines, keep it under its budget (`sh scripts/check-agent-docs.sh`). Tick finished items in the plan doc, if any. Delete docs nobody reads.
6. **Review in a separate pass**: a fresh reviewer agent (`code-reviewer`), never the agent that made the changes; `ai-slop-cleaner --review` only in a new session.
7. **One PR** labelled `deep-clean` that closes the issue, with receipts: lines removed vs added, the check command (`sh scripts/check.sh`) output before and after, what was not checked.

Stop and ask if a cleanup would change behaviour, the command line, a file format, a tolerance, a published number, or a test's expectations.
