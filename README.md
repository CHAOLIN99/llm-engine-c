# llm-engine-c

**A language model engine written from scratch in C, made faster one measured step at a time.** It will load a small open model, generate text, and report what each speed-up gained and what it cost, on a MacBook Air M4 with no fan.

> **Status: step 3 of 5.** With Accelerate and 3 threads it is 6 to 9 times as fast as the plain version, with the same output. Smaller weights come next. The design and build order are in [PLAN.md](PLAN.md).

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

- **Three threads are the fastest, and more do not help.** The weights have to be read from memory for every token, and two cores already read about as fast as this Mac allows.
- **Hot, Accelerate slows down a lot; how much is not settled.** After 10 minutes of non-stop work, 3 threads fell to 694 and 120 tokens per second, and 1 thread to 769 and 121, so the extra threads gained nothing. The battery was charging, which adds heat. An earlier attempt, in which the charger was unplugged for a while, gave 1,140 and 150 for 3 threads, with single runs from 745 to 1,288. The plain loops lost only 3 to 4%, in another session on battery. The final comparison will repeat this with a full battery.
- The loss is the average over the first 100 TinyStories validation stories; lower is better. It is for comparing steps of the same model. It does not say how good a model is, because both may have seen these stories in training.
- Measured on 2026-12-26 at commit `3ccb0de` on a MacBook Air M4 (Mac16,12, 16 GB, macOS 27.3.1, Apple clang 21.0.0), on mains power. The thread counts ran in a random order. Every speed run is in [results/](results/), the earlier attempts too.

```bash
python3 tools/bench.py --kernel plain --threads 1 models/stories15M.bin models/stories110M.bin        # cold, about 5 minutes
python3 tools/bench.py --kernel accelerate --threads 3 models/stories15M.bin models/stories110M.bin   # the same for the other rows
make build/loss
./build/loss models/stories15M.bin models/tokenizer.bin models/TinyStories-valid.txt 100 accelerate 3  # quality loss
```

## Why another one

[llama2.c](https://github.com/karpathy/llama2.c) and [llama.cpp](https://github.com/ggml-org/llama.cpp) already do this, and llama.cpp does far more. Use them for real work. This project is for understanding where the time goes, so its product is the measured write-up. Their code is used only for comparison, never copied.

## Contributing

Read [AGENTS.md](AGENTS.md) (rules for people and coding agents) and [docs/slop-prevention.md](docs/slop-prevention.md). MIT licensed.
