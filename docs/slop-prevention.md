# Slop prevention

Slop is code, tests, docs or PR text that an agent produced, nobody fully understood, and that adds lines without adding value. [AGENTS.md](../AGENTS.md) has the short rules; this file says how each one is checked. Read it before reviewing a PR or changing a check.

It applies the owner's general slop-prevention guide and agent playbook to a C project.

## Rules

1. **The author owns every line.** You can explain and defend all of it, whoever or whatever wrote it.
2. **Disclose AI use** in the PR template, and with a `Co-Authored-By:` trailer on the commit.
3. **Evidence, not claims.** "Tests pass" is not a receipt; the command and its output are.
4. **Small PRs.** At most 400 changed lines. More needs a reason and the owner's `large-pr` label.
5. **No deleted or weakened tests** without the owner's explicit agreement.
6. **Writer, reviewer and approver are not the same agent.** [AGENTS.md](../AGENTS.md) says when an agent may merge.
7. **Agent docs stay short.** Agents keep the facts in them current; changing a rule needs the owner.

## What it looks like, and what catches it

"M0", "M2" and "M3" mark checks that start with that `PLAN.md` milestone.

| Symptom | Caught by | Active |
|---|---|---|
| PR too large to review | `scripts/pr-size.sh` in CI | Yes |
| Agent instructions grow or split into two files | `scripts/check-agent-docs.sh` | Yes |
| Filler words in the main docs | `scripts/check.sh` | Yes |
| Code added without its checks | `scripts/check.sh` | Yes |
| Claims without evidence | PR template, reviewer | Yes |
| Leftovers: unused functions and variables | `cppcheck --enable=unusedFunction`, `-Wall -Wextra -Werror` | M0 |
| A second copy of an existing helper | `jscpd`; the plain and fast kernels are meant to look alike, so any exception for them needs the owner | M0 |
| Casts that hide a problem | `-Wconversion`, `-Wcast-qual` | M0 |
| Long or deeply nested functions | `lizard` | M0 |
| Memory errors and undefined behaviour that happen to work | Tests run with `-fsanitize=address,undefined` | M0 |
| Data races | Thread tests run with `-fsanitize=thread` | M3 |
| A speed claim nobody can repeat | Reviewer reruns the command | M2 |
| Tests that pass whatever the code does | Reviewer breaks the code on purpose; no mutation tool is set up for C | Yes |
| Comments that repeat the code | Reviewer, deep clean | Yes |
| Handling for cases that can't happen | Reviewer, deep clean | Yes |
| An abstraction with one user | Reviewer, deep clean | Yes |
| Tests that only check that a mock was called | Reviewer, deep clean | Yes |

These checks report problems; no GitHub rule blocks a merge that ignores them.

## Reviewer checklist

- Does the PR do its one `PLAN.md` step and nothing else?
- Does a similar helper already exist? Search before answering.
- Break the changed code on purpose: does a test fail?
- Was any test, tolerance or compiler warning loosened?
- Do the receipts match the commands, and is "what was NOT checked" honest?

## When a check is wrong

Fix the check in its own PR, with the false alarm as the example. Do not add an ignore line to get one PR through.

## Why these rules

- Copy-pasted lines rose from 8.3% to 12.3% of changes between 2020 and 2024 ([GitClear](https://www.gitclear.com/ai_assistant_code_quality_2025_research), a vendor). Hence the duplication check.
- Test commits by agents add mocks more often than those by people, 36% against 28% in repos with more agent activity ([preprint](https://arxiv.org/abs/2602.00409)). Hence the question about breaking the code.
- In a small 2025 trial, experienced developers were 19% slower with AI but believed they were 20% faster ([METR](https://metr.org/blog/2025-07-10-early-2025-ai-experienced-os-dev-study/)). Hence receipts.
- Large projects agree on disclosure, a responsible human, and testing: [LLVM](https://raw.githubusercontent.com/llvm/llvm-project/main/llvm/docs/AIToolPolicy.md), [Linux](https://raw.githubusercontent.com/torvalds/linux/master/Documentation/process/coding-assistants.rst), [Django](https://docs.djangoproject.com/en/dev/internals/contributing/writing-code/submitting-patches).
