# llm-engine-c

**A language model engine written from scratch in C, made faster one measured step at a time.** It will load a small open model, generate text, and report what each speed-up gained and what it cost, on a MacBook Air M4 with no fan.

> **Status: early.** It computes the same next-token scores as PyTorch, but there is no program to run yet. The design and build order are in [PLAN.md](PLAN.md).

## The steps

| Step | What changes | What gets reported |
|---|---|---|
| 1. Plain loops | Nothing clever; this is the reference | Output matches PyTorch within rounding; speed and memory to compare against |
| 2. Accelerate | Apple's math library does the matrix work | Speed, memory, quality loss |
| 3. Threads | Work is split across the CPU cores | Speed, cold and hot, memory, quality loss |
| 4. 8-bit weights | Each weight takes about a quarter of the space | Speed, memory, quality loss |
| 5. 4-bit weights | About an eighth of the space | Speed, memory, quality loss |

A step that turns out slower is reported too.

## Why another one

[llama2.c](https://github.com/karpathy/llama2.c) and [llama.cpp](https://github.com/ggml-org/llama.cpp) already do this, and llama.cpp does far more. Use them for real work. This project is for understanding where the time goes, so its product is the measured write-up. Their code is used only for comparison, never copied.

## Contributing

Read [AGENTS.md](AGENTS.md) (rules for people and coding agents) and [docs/slop-prevention.md](docs/slop-prevention.md). MIT licensed.
