# AGENTS.md: llm-engine-c

Agent instructions (`CLAUDE.md` is a symlink to this file). Budget: 80 lines, checked in CI. Only what the code does not tell you. Scope, proofs and milestones: [PLAN.md](PLAN.md). Read it before starting a step; a changed decision updates it in the same PR.

**Optimize for correct output first, then for honest measurements. Speed comes third.**

## What is here

`build/llm` loads a model and writes text, multiplying with plain loops, Accelerate (32-bit weights) or our own NEON code (8-bit and 4-bit weights) (`-k`), on one or more threads (`-j`). A smaller model can guess tokens for it (`-d`). `tools/convert.c` makes the 8-bit and 4-bit models. `tests/` checks its parts and the program itself. `tools/` holds the measuring commands (`bench` for speed and memory, `draft` for speed with guesses, `compare.py` for all engines in one session, `report.py` for its tables and chart, `loss` for quality) and `reference.py`, which computes the expected logits with PyTorch.

## Commands

```bash
brew install cppcheck uv       # once; npx (Node) is needed too
sh scripts/check.sh            # THE check. Run before saying "done"; CI runs the same.
make                           # builds build/llm; run it without arguments for its options
make test                      # only the tests, with sanitizers
sh scripts/get-models.sh       # models, tokenizers and stories into models/, about 580 MB
uv run tools/reference.py models/stories15M.pt models/stories15M.logits && make test-15m   # stories15M against PyTorch; needs the models
python3 tools/bench.py models/stories15M.bin   # speed and memory, saved in results/; --hot takes over 10 minutes per model
make build/convert && ./build/convert models/stories15M.bin models/stories15M.q8   # 8-bit weights; add 4 for 4-bit
python3 tools/compare.py models/stories15M models/stories110M   # every step next to llama2.c and llama.cpp (sh scripts/get-engines.sh); --hot takes 2 hours; for guesses: --draft models/stories15M models/stories110M
make build/loss && ./build/loss models/stories15M.bin models/tokenizer.bin models/TinyStories-valid.txt 100 accelerate 3   # quality loss
sh scripts/pr-size.sh          # changed lines against origin/main, limit 400
sh scripts/deep-clean-due.sh   # merged PRs since the last deep clean
```

## Domain rules

1. **Never copy code from llama2.c or llama.cpp.** Running them for comparison is fine.
2. **The plain-loop kernels are the reference.** Never optimize or delete them; every faster kernel is tested against them.
3. **Compare logits, not text.** Fluent output can still be wrong.
4. **Never raise a tolerance to make a kernel pass.** Find the cause, or ask.
5. **No speed number without its command, commit, thread count and hot or cold state.** Never compare numbers from different sessions.
6. **A model file is untrusted input.** Check the header and the file size before using any offset from it.

## Gotchas

- stories260K shares key/value heads and stories15M does not. Test both.
- Sentencepiece rewrites some text before encoding; the `.bin` tokenizers do not say so, and we do not copy it. tok512 collapses extra spaces and simplifies some characters; both treat `▁` as a space. Avoid such text when comparing.
- Rotary positions act on neighbouring pairs here. Hugging Face Llama weights are reordered for a different pairing, so its code does not match this file.
- Accelerate needs `-DACCELERATE_NEW_LAPACK`; without it `cblas_sgemv` is deprecated and `-Werror` fails.
- Accelerate may start its own threads; `BLASSetThreading` (macOS 15+) forbids it, only for the thread that calls it. On this Mac `cblas_sgemv` kept to one core even when allowed more, up to 32,000 x 4,096.
- `-Ofast` and `-ffast-math` made llama2.c 5 times faster here, but they change results. Never use them in the reference build.
- With 8-bit or 4-bit weights a float difference of 1e-7 can flip a rounding, which flips thousands more: with 8 bits, two correct builds differ by about 0.001 in loss. Compare with PyTorch on a few tokens only.
- Measure on a quiet Mac: an open browser, other builds or agents spoil the numbers. Commit first, or the result is marked `-dirty`.
- This Mac has 4 fast and 6 efficient cores, so 10 equal shares wait for the slowest core. With large models, memory is the limit. On the 4 fast cores together our NEON loops read about 73 GB/s, hardly more than 1 core alone; Accelerate read 80 to 114 with 2 threads (#28 has the details).
- stories260K is too small for `team.c` to share its work. Only `test_team` and `make test-15m` test the threads.
- With no fan, the GPU lost about 40% of its speed within 4 minutes. One thread of plain loops lost only 3 to 6% after 10 minutes (`results/`). Accelerate loses far more: hot, 3 threads are slower than 1. Measure hot only on mains power with a full battery.

## Model routing: cheapest model that does the task well

- **Haiku**: Makefile targets, command-line flags, download scripts, tests from cases already listed, docs.
- **Sonnet**: file loading, tokenizer, forward pass, Accelerate kernels, unknown-cause bugs, code review.
- **Opus** (the highest used): threading, the 8-bit and 4-bit formats and kernels, the measurement method, final review before a release.
- Name the model for every subagent. Move up a tier after two failed attempts. Delegate only when it saves more than the brief costs.

## How to work

- Least code that does the task: no unrequested features, no abstractions for one-time code, no handling for cases that can't happen. Search for an existing helper first; match the surrounding style.
- Comments explain why; no history narration ("now", "fixed", "Step 1"). Delete dead code and docs that no longer match.
- Never weaken or delete a test, compiler warning or check to make it pass; never `--no-verify`.
- Report exact commands and output, and say what was NOT checked. More rules, and which check catches what: [docs/slop-prevention.md](docs/slop-prevention.md). Read it before a review.
- Context: `.claude/settings.json` makes Claude Code compact at 30%. Finish or hand off the current step before then. In other tools, run `/compact` yourself at 30%.

## Merging: one step = one PR

- One `PLAN.md` checkbox = one branch = one PR, started from the merged `main`, at most 400 changed lines.
- Clean the PR's own diff first, then rerun `sh scripts/check.sh`. The body follows the template: receipts, what was NOT checked, AI assistance.
- An agent may merge once CI passes and a separate reviewer agent (never the author) found no open problem: `gh pr merge --squash --delete-branch`. The owner allowed this on 2026-12-25.

## Deep clean: every 3 merged PRs

CI opens a `deep-clean` issue after every 3rd merged PR. **Do it before starting the next step**, as one PR, following [docs/deep-clean.md](docs/deep-clean.md).

## Stop and ask first

- Merging with a failing check or an open review problem, adding the `large-pr` label, changing a rule in this file, or loosening anything in `scripts/` or `.github/`.
- Changing a tolerance, a weights format or the measurement method.
- New dependencies, or committing any model other than stories260K.
