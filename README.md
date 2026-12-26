# llm-engine-c

**A language model engine written from scratch in C, made faster one measured step at a time.** It will load a small open model, generate text, and report what each speed-up gained and what it cost, on a MacBook Air M4 with no fan.

> **Status: step 3 of 5.** With Accelerate and 3 threads it is 6 to 9 times as fast as the plain version when cold, and less when hot, with the same output. Smaller weights come next. The design and build order are in [PLAN.md](PLAN.md).

## Try it

On a Mac with Apple silicon and Xcode's command line tools:

```bash
make
sh scripts/get-models.sh   # about 580 MB
./build/llm -i "Once upon a time, a small robot" models/stories15M.bin models/tokenizer.bin
```

The models are tiny and only know simple children's stories. Run `./build/llm` without arguments to see the options.

## The steps

| Step | What changes | What gets reported |
|---|---|---|
| 1. Plain loops | Nothing clever; this is the reference | Output matches PyTorch within rounding; speed and memory to compare against |
| 2. Accelerate | Apple's math library does the matrix work | Speed, memory, quality loss |
| 3. Threads | Work is split across the CPU cores | Speed, cold and hot, memory, quality loss |
| 4. 8-bit weights | Each weight takes about a quarter of the space | Speed, memory, quality loss |
| 5. 4-bit weights | About an eighth of the space | Speed, memory, quality loss |

A step that turns out slower is reported too.

## Results so far

Tokens per second when generating, cold: short runs with pauses in between. Median of 5 runs, with the lowest and highest in brackets.

| Step | Threads | stories15M | stories110M |
|---|---|---|---|
| 1. Plain loops | 1 | 211 (210-212) | 22.4 (22.3-22.6) |
| 2. Accelerate | 1 | 1,000 (997-1,001) | 152 (152-152) |
| 3. Threads | 2 | 1,253 (1,204-1,265) | 200 (200-201) |
| | **3** | **1,292 (1,287-1,297)** | **210 (208-210)** |
| | 4 | 1,225 (1,220-1,230) | 206 (200-206) |
| | 6 | 1,232 (1,230-1,232) | 207 (202-208) |
| | 8 | 1,210 (1,208-1,214) | 196 (192-201) |
| | 10 | 1,161 (810-1,176) | 167 (163-174) |

| Every step so far | stories15M | stories110M |
|---|---|---|
| Weights | 61 MB | 438 MB |
| Peak memory | 69 MB | 458 MB |
| Loss per token | 0.8592 | 0.6067 |

- **Three threads are the fastest when cold, 3 to 5% ahead of two; more do not help.** The weights have to be read from memory for every token, and in a separate test ([#19](https://github.com/CHAOLIN99/llm-engine-c/pull/19)) two cores together already read as fast as four or more.
- Reading a prompt, cold: 1,417 and 220 tokens per second with 3 threads, 215 and 22.6 with the plain loops.
- The loss is the average over the first 100 TinyStories validation stories; lower is better. It is for comparing steps of the same model. It does not say how good a model is, because both may have seen these stories in training.
- Measured on 2026-12-26 at commit `3ccb0de` on a MacBook Air M4 (Mac16,12, 16 GB, macOS 27.3.1, Apple clang 21.0.0), on mains power. The thread counts ran in a random order. Every speed run is in [results/](results/), the earlier attempts too.

**Hot, Accelerate slows down a lot, and how much is not settled.** After 10 minutes of non-stop work, two attempts disagree, also on whether 3 threads still beat 1:

| Hot, Accelerate | Threads | stories15M | stories110M |
|---|---|---|---|
| First attempt | 1 | 884 (811-975) | 137 (136-139) |
|  | 3 | 1,140 (745-1,288) | 150 (148-153) |
| Second attempt | 1 | 769 (749-772) | 121 (92.4-126) |
|  | 3 | 694 (684-697) | 120 (118-121) |

In the first attempt the charger was unplugged for part of the time. In the second it stayed in and the battery was charging, which adds heat. The plain loops lost only 3 to 4%, in another session on battery. The final comparison will repeat this with a full battery.

```bash
python3 tools/bench.py --kernel plain --threads 1 models/stories15M.bin models/stories110M.bin        # cold, about 5 minutes
python3 tools/bench.py --kernel accelerate --threads 3 models/stories15M.bin models/stories110M.bin   # the same for the other rows
python3 tools/bench.py --hot --kernel accelerate --threads 3 models/stories15M.bin models/stories110M.bin   # hot, about 22 minutes
make build/loss
./build/loss models/stories15M.bin models/tokenizer.bin models/TinyStories-valid.txt 100 accelerate 3  # quality loss
```

## Why another one

[llama2.c](https://github.com/karpathy/llama2.c) and [llama.cpp](https://github.com/ggml-org/llama.cpp) already do this, and llama.cpp does far more. Use them for real work. This project is for understanding where the time goes, so its product is the measured write-up. Their code is used only for comparison, never copied.

## Contributing

Read [AGENTS.md](AGENTS.md) (rules for people and coding agents) and [docs/slop-prevention.md](docs/slop-prevention.md). MIT licensed.
