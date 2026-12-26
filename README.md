# llm-engine-c

**A language model engine written from scratch in C, made faster one measured step at a time.** It will load a small open model, generate text, and report what each speed-up gained and what it cost, on a MacBook Air M4 with no fan.

> **Status: step 2 of 5.** The plain version is measured. The Accelerate version works and matches PyTorch; its official numbers come together with those for threads. The design and build order are in [PLAN.md](PLAN.md).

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

Tokens per second when generating, on one thread. Median of 5 runs, with the lowest and highest in brackets. Hot means after 10 minutes of non-stop work. Loss is the average over the first 100 TinyStories validation stories; lower is better.

| Step | Model | Cold | Hot | Peak memory | Weights | Loss per token |
|---|---|---|---|---|---|---|
| 1. Plain loops | stories15M | 212 (212-212) | 204 (202-205) | 65 MB | 61 MB | 0.8592 |
| | stories110M | 22.7 (22.2-22.7) | 22.1 (21.6-22.1) | 455 MB | 438 MB | 0.6067 |

- Reading a prompt is hardly faster than generating yet: 215 and 22.8 tokens per second cold. Both go one token at a time.
- The loss is for comparing steps of the same model. It does not say how good a model is, because both may have seen these stories in training.
- Measured on 2026-12-26 at commit `4c6fb93` on a MacBook Air M4 (Mac16,12, 16 GB, macOS 27.3.1, Apple clang 21.0.0), on battery. Every speed run is in [results/](results/).

```bash
python3 tools/bench.py --kernel plain models/stories15M.bin models/stories110M.bin         # cold, about 5 minutes
python3 tools/bench.py --kernel plain --hot models/stories15M.bin models/stories110M.bin   # about 25 minutes
make build/loss
./build/loss models/stories15M.bin models/tokenizer.bin models/TinyStories-valid.txt 100 plain    # the same for stories110M
```

## Why another one

[llama2.c](https://github.com/karpathy/llama2.c) and [llama.cpp](https://github.com/ggml-org/llama.cpp) already do this, and llama.cpp does far more. Use them for real work. This project is for understanding where the time goes, so its product is the measured write-up. Their code is used only for comparison, never copied.

## Contributing

Read [AGENTS.md](AGENTS.md) (rules for people and coding agents) and [docs/slop-prevention.md](docs/slop-prevention.md). MIT licensed.
