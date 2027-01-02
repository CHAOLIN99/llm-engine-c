# Plan: llm-engine-c

Written 2026-12-25. Status: M0 to M4 are done and released as v0.1.0. The numbers are in the README, and what they mean is in `docs/write-up.md`. M5 has begun with a draft model. A changed decision updates this file in the same PR.

Source: project 1 in the owner's list "Top 20 machine learning projects a MacBook Air M4 can train".

## 1. Goal

A C program that loads a small open model and generates text, then gets faster in measured steps: plain loops, Accelerate, threads, 8-bit weights, 4-bit weights.

**Success:** a table in the README with tokens per second, peak memory and quality loss for every step, which anyone with the same Mac can reproduce with one command.

## 2. What already exists

| Tool | Covers | Used here for |
|---|---|---|
| [llama2.c](https://github.com/karpathy/llama2.c) | The same models in one C file, with 8-bit weights | Speed baseline, second opinion on output |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | Many models, many formats, GPU | Upper reference for speed |

Measured on this Mac in [docs/baselines.md](docs/baselines.md). On the 15M model llama2.c generates about 200 tokens/s with `-O3`, the first target, and about 990 with `-Ofast`, the target for our single-threaded kernels. llama.cpp reaches about 1,140 on 4 threads. **The engine is written without copying from either.** What this adds is the step-by-step measurement, including on a hot, fanless machine.

## 3. Models

All from [karpathy/tinyllamas](https://huggingface.co/karpathy/tinyllamas) (MIT). Shapes below were read from the file headers and the model's readme.

| Model | Size | Shape | Used for |
|---|---|---|---|
| stories260K | 1 MB | 5 layers, 8 heads sharing 4 key/value heads, 512 tokens | Tests; small enough to commit |
| stories15M | 61 MB | 6 layers, 6 heads, no sharing, 32,000 tokens | Main benchmark |
| stories110M | 438 MB | 12 layers, 12 heads, no sharing, 32,000 tokens | Benchmark at a size where memory use matters |

The two smaller models are both needed for correctness: only stories260K exercises shared key/value heads, and only stories15M uses the full vocabulary.

A model trained in a later project can replace these if it is exported to the same file format.

## 4. Design

| Decision | Choice | Why |
|---|---|---|
| Language | C17, Apple clang, macOS on Apple silicon | The project is about this machine |
| Runtime dependencies | Accelerate and pthreads only | Both ship with macOS |
| Build | One Makefile | One program, few files |
| Weights | Memory-mapped, read-only | Starts fast, and memory use is easy to explain |
| Kernels | Plain, Accelerate, 8-bit and 4-bit behind the same function signature, chosen by a flag | Every step stays runnable, so the table can be reproduced |
| Reference | Our own short PyTorch script in `tools/`, reading the `.pt` file | Reading the `.pt` instead of the `.bin` means a misread file cannot fool both sides |
| Python | Only in `tools/`, managed with uv | Never needed to run the engine |

## 5. How each claim is proved

- **Correct:** for fixed prompts, the largest difference between our logits and PyTorch's stays within 1e-4, and the first 200 greedy tokens are identical. The plain loops are at most 3.8e-5 away on stories15M. 1e-4 catches a rotary base of 10001 instead of 10000, which is 3.4e-4 away and would pass at 1e-3. The 8-bit and 4-bit weights are judged by quality loss instead.
- **Fast:** tokens per second for prompt reading and for generation, reported separately. At least 5 runs per setting, median and range, order shuffled, with cooling time between runs. A 10-minute run gives the hot number. In the final comparison (`tools/compare.py`), a measurement waits until the Mac is quiet, and a cold one is repeated when other programs used more than a quarter of a core during it, whatever its speed.
- **Small:** size of the weights file, and peak resident memory.
- **Quality loss:** average loss per token on the first 100 stories of the TinyStories validation file, compared with the 32-bit weights. Every format reads the same tokens. The models may have seen this text in training, so the number compares formats and says nothing about how good the model is.

## 6. Milestones

One checkbox is one PR of at most 400 changed lines. A deep clean follows every third merged PR.

**M0: setup**
- [x] Scaffold: Makefile, one real function with a test, address and undefined-behaviour sanitizers in the test build. `make verify` runs the build with warnings as errors, the tests, and the machine checks in `docs/slop-prevention.md`. The `check` job moves to a macOS runner. Done when CI fails on a planted unused function, a planted duplicate and a planted out-of-bounds read.
- [x] Baselines: a script that downloads the models, plus the 32,000-token `tokenizer.bin` from the llama2.c repo (the model repo does not have it), and checks their hashes. Run llama2.c and llama.cpp on this Mac and record tokens/s with the exact commands and versions.

**M1: correct**
- [x] Load the model file: header checks, memory-mapped weights, a clear error for a cut-off or wrong file.
- [x] Tokenizer: encode and decode, tested on accents, emoji and an empty prompt.
- [x] PyTorch reference script, with its logits for stories260K committed as a test fixture.
- [x] Forward pass with plain loops, matching the reference on stories260K in CI and on stories15M locally.
- [x] Generation: greedy, temperature and top-p sampling with a fixed seed. Greedy text matches the sample in the stories260K readme.

**M2: measure**
- [x] `bench` command following section 5, writing one JSON file per run with chip, macOS and compiler versions.
- [x] Quality loss command.
- [x] Record the plain-loop numbers as step 1, measured on `main`: a squash merge would drop the commit they name.

**M3: faster**
- [x] Accelerate kernel, single-threaded. Its own threading is not a separate row: for this operation it never used a second core on this Mac.
- [x] Our own threads.
- [x] Record Accelerate at 1, 2, 3, 4, 6, 8 and 10 threads, measured on `main`.
- [x] 8-bit weights: multiplying them, with the plain loops. Whole numbers from -127 to 127 and one scale per row, chosen by the owner on 2026-12-26 over one scale per 64 weights: faster and simpler, for slightly more loss. The input is rounded the same way.
- [x] 8-bit weights: the programs open the model first, because its bits decide which kernels it can use.
- [x] 8-bit weights: file format, loader and converter.
- [x] 8-bit weights: a fast kernel, bit for bit the same as the plain one.
- [x] Record the 8-bit weights at 1, 2, 3, 4, 6, 8 and 10 threads, measured on `main`.
- [x] 4-bit weights: packing and multiplying them, with the plain loops. Groups of 32 weights, each with a step and a low of 8 bits, chosen by the owner on 2026-12-26 over groups of 16: smaller and faster, for more loss (`src/kernels.h` has the layout). The input is rounded to bytes, as for 8-bit weights.
- [x] 4-bit weights: file format, loader and converter.
- [x] 4-bit weights: a fast kernel, bit for bit the same as the plain one.
- [x] Record the 4-bit weights at 1, 2, 3, 4, 6, 8 and 10 threads, measured on `main`.

**M4: publish**
- [x] A command that measures every step, llama2.c and llama.cpp in one session, theirs with 8-bit and 4-bit weights too: ours would look too good next to only their 32-bit ones.
- [x] Final table and chart in the README, all from one session on one commit, with llama2.c and llama.cpp rerun in that same session. Hot runs with a full battery: charging may have slowed the first ones.
- [x] Write-up: what each step gained, what it cost, and what did not work (`docs/write-up.md`).
- [x] Release v0.1.0, once the owner has read the write-up and the numbers.

**M5: a draft model** (project 10 in the list)

stories15M guesses the next tokens, and stories110M checks them all at once. The text stays what stories110M writes alone. In a first test (60 stories, always the likeliest token) both chose the same next token 86% of the time, which gives about 3.7 tokens per round of 4 guesses. That pays off only when reading several tokens together is at least 1.6 times as fast per token as one by one, or nearer 1.7 when counting that stories15M must also read its own last guess after a round without mistakes. Only 8-bit and 4-bit weights get fast code for this. The owner chose these steps on 2026-12-30.

- [x] Multiply several inputs by one matrix, with the plain loops.
- [x] The same with the fast kernels for 8-bit and 4-bit weights, bit for bit the same as the plain one.
- [x] Read prompts in groups of tokens.
- [x] Record the speed of that, measured on `main`: one by one, 16 at once for prompts, and 5 at once with the logits for each, which checking 4 guesses needs. If 5 at once are less than 1.6 times as fast per token as one by one, stop and show the owner.
- [x] A draft model as an option, always taking the likeliest token. A test checks that the text is the same without it.
- [x] Record 1, 2, 3, 4 and 8 guesses, also if they turn out slower.
- [ ] Random sampling with a draft model. The same seed may then give another story than without it.

**Later, separate decisions:** GPU, SME2 instructions, other model families.

## 7. Risks

| Risk | Response |
|---|---|
| The Mac slows down when hot, so whichever step runs last looks worse | Shuffled order, cooling time, hot and cold numbers reported separately |
| Output looks fluent but is subtly wrong | Compare logits, not text |
| Accelerate starts its own threads, so the "threads" step gets counted twice | We tell it not to |
| The project turns into a small copy of llama.cpp | Section 8, and no step without a row in the table |

## 8. Not planned

Training, a chat interface, a server, Windows or Linux support, models too large for 16 GB of memory.
