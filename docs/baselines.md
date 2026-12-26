# Baselines

How fast llama2.c and llama.cpp run the same 32-bit models on this Mac. Measured on 2026-12-25, before the engine existed.

The final table in the README reruns both in its own session. Use these numbers to set targets, not for comparison.

## Generation, tokens per second

Median of 5 runs, with the lowest and highest in brackets.

| Engine | stories15M | stories110M |
|---|---|---|
| llama2.c, `-O3`, 1 thread | 202 (193-208) | 22 (13-22) |
| llama2.c, `-Ofast`, 1 thread | 987 (974-1047) | 141 (128-145) |
| llama.cpp, CPU, 1 thread | 1032 (973-1052) | 133 (50-139) |
| llama.cpp, CPU, 4 threads | 1138 (1126-1230) | 158 (152-160) |
| llama.cpp, GPU | 709 (338-723) | 198 (115-201) |

## Reading a 128-token prompt, tokens per second

llama2.c reads a prompt one token at a time and does not report that speed separately.

| Engine | stories15M | stories110M |
|---|---|---|
| llama.cpp, CPU, 1 thread | 29,893 (26,796-30,325) | 4,121 (3,916-4,319) |
| llama.cpp, CPU, 4 threads | 44,987 (40,670-45,210) | 5,319 (3,637-5,422) |
| llama.cpp, GPU | 22,263 (18,120-38,385) | 9,492 (6,724-10,252) |

## What this says

- **One compiler flag makes llama2.c 5 to 6 times faster.** `-Ofast` lets the compiler reorder additions, so it can add several numbers at once. `-O3` alone must keep the written order.
- **Four threads add only 10% to 19% to generation.** Prompt reading gains more.
- **On the small model, the GPU generates more slowly than one CPU thread.**

## Setup

MacBook Air (Mac16,12), M4, 16 GB, macOS 27.3.1, Apple clang 21.0.0, on battery at about 90%, low power mode off, no thermal warning.

- Models: `sh scripts/get-models.sh`
- llama2.c at `350e04fe35433e6d2941dce5a1f53308f87058eb`: `make run` for `-O3`, `make runfast` for `-Ofast`
- llama.cpp v1.2.0 (`7b923e60af99239b876f33c192b736623ab573cf`): `cmake -B build -DCMAKE_BUILD_TYPE=Release`, then `cmake --build build -t llama-bench llama-convert-llama2c-to-ggml`

```bash
# in llama2.c; MODELS is this repo's models/ folder
./run $MODELS/stories15M.bin -z $MODELS/tokenizer.bin -t 0 -n 256

# in llama.cpp
build/bin/llama-convert-llama2c-to-ggml --copy-vocab-from-model $MODELS/tokenizer.bin --llama2c-model $MODELS/stories15M.bin --llama2c-output-model s15M.gguf
build/bin/llama-bench -m s15M.gguf -p 128 -n 200 -r 1 -dev none -ngl 0 -t 1   # CPU; -t 4 for 4 threads
build/bin/llama-bench -m s15M.gguf -p 128 -n 200 -r 1 -ngl 99 -t 4            # GPU
```

The ten combinations ran in a new random order in each of 5 rounds, with 1 second between runs.

## Limits

- These are cold numbers: every run took seconds, so nothing here shows the speed after minutes of load.
- Some single runs were far below the rest, for example 50 against 133. The Mac was in normal use, so trust the medians.
- llama2.c stops when the story ends, so it did not generate exactly 200 tokens as llama.cpp did.
- llama.cpp's CPU build uses Accelerate, which may start threads of its own beyond `-t`.
- Memory was not measured.
