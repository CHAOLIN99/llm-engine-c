# llm-engine-c

**A language model engine written from scratch in C, made faster one measured step at a time.** It loads a small open model and generates text on a MacBook Air M4 with no fan. This page reports what each speed-up gained and what it cost.

> **Status: all 5 steps are built and measured cold; the final comparison comes next.** With Accelerate and 3 threads it is 6 to 9 times as fast as the plain version when cold, and less when hot, with the same output. 8-bit weights make that another 2.1 to 3.4 times as fast (cold), with a quarter of the space and slightly worse predictions. With 3 threads, 4-bit weights are another 1.4 times as fast on the larger model and 10% slower on the small one, with clearly worse predictions there. The design and build order are in [PLAN.md](PLAN.md).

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
| 5. 4-bit weights | About a seventh of the space | Speed, memory, quality loss |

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

| Steps 1 to 3 | stories15M | stories110M |
|---|---|---|
| Weights | 61 MB | 438 MB |
| Peak memory | 69 MB | 458 MB |
| Loss per token | 0.8592 | 0.6067 |

- **Three threads are the fastest when cold, 3 to 5% ahead of two; more do not help.** The weights have to be read from memory for every token, and in a separate test ([#19](https://github.com/CHAOLIN99/llm-engine-c/pull/19)) two cores together already read as fast as four or more.
- Reading a prompt, cold: 1,417 and 220 tokens per second with 3 threads, 215 and 22.6 with the plain loops.
- The loss is the average over the first 100 TinyStories validation stories; lower is better. It is for comparing steps of the same model. It does not say how good a model is, because both may have seen these stories in training.
- Measured on 2026-12-26 at commit `3ccb0de` on a MacBook Air M4 (Mac16,12, 16 GB, macOS 27.3.1, Apple clang 21.0.0), on mains power. The thread counts ran in a random order. Every speed run is in [results/](results/), the earlier attempts too.

### 8-bit weights

Measured in a session of their own, with Accelerate again for comparison:

| Weights | Threads | stories15M | stories110M |
|---|---|---|---|
| 32-bit, Accelerate | 3 | 1,284 (1,278-1,288) | 209 (208-209) |
| 8-bit, our own NEON code | 1 | 3,603 (3,561-3,624) | 448 (447-449) |
| | 2 | 4,424 (4,397-4,468) | 452 (449-453) |
| | 3 (the default) | 4,334 (4,300-4,366) | 446 (433-447) |
| | 4 | 4,462 (4,357-4,472) | 445 (435-445) |
| | 6 | 3,616 (3,472-3,644) | 449 (448-456) |
| | 8 | 3,471 (3,367-3,553) | 412 (399-420) |
| | 10 | 2,428 (2,074-2,826) | 375 (364-378) |

| 3 threads | stories15M, 32-bit | 8-bit | stories110M, 32-bit | 8-bit |
|---|---|---|---|---|
| Weights | 61 MB | 15 MB | 438 MB | 110 MB |
| Peak memory | 69 MB | 23 MB | 458 MB | 130 MB |
| Loss per token | 0.8592 | 0.8629 | 0.6067 | 0.6076 |

- **3.4 times as fast on stories15M and 2.1 times on stories110M, for 0.4% and 0.1% more loss.** The fourth digit of an 8-bit loss is not exact: in 12 test runs, tiny random changes to the values moved it by up to 0.0005.
- **More threads do not help stories110M.** One core alone already reads the weights from memory almost as fast as the four fast cores together can ([#28](https://github.com/CHAOLIN99/llm-engine-c/pull/28)). The weights of stories15M are small enough for the caches, and there a second thread helps. 3 and 4 threads add little when generating, but do read a prompt faster.
- Reading a prompt with 3 threads: 7,240 and 497 tokens per second, against 1,402 and 220 with 32-bit weights.
- Measured on 2026-12-26 at commit `8c074b0` on the same Mac, cold, on mains power with a full battery, thread counts in a random order. Not measured hot yet.

### 4-bit weights

Measured in a third session, with the 32-bit and 8-bit weights again for comparison:

| Weights | Threads | stories15M | stories110M |
|---|---|---|---|
| 32-bit, Accelerate | 3 | 1,240 (976-1,266) | 200 (197-203) |
| 8-bit, our own NEON code | 3 | **4,340 (4,300-4,364)** | 445 (443-447) |
| 4-bit, our own NEON code | 1 | 2,526 (2,480-2,537) | 439 (436-442) |
| | 2 | 3,535 (3,529-3,568) | 604 (600-609) |
| | 3 (the default) | 3,900 (3,889-3,910) | 641 (641-646) |
| | 4 | 3,800 (3,772-3,831) | 646 (592-650) |
| | 6 | 3,377 (3,368-3,398) | 598 (594-600) |
| | 8 | 3,330 (3,288-3,349) | 466 (463-467) |
| | 10 | 2,214 (588-3,091) | 429 (421-445) |

| 3 threads | stories15M, 8-bit | 4-bit | stories110M, 8-bit | 4-bit |
|---|---|---|---|---|
| Weights | 15 MB | 9 MB | 110 MB | 63 MB |
| Peak memory | 23 MB | 16 MB | 129 MB | 82 MB |
| Loss per token | 0.8629 | 0.9318 | 0.6076 | 0.6163 |

- **On stories110M with 3 threads, 4-bit weights are 1.4 times as fast as 8-bit ones, for 1.6% more loss than 32-bit.**
- **On stories15M they are only smaller:** 10% slower than 8-bit weights, with 8.5% more loss than 32-bit. Probably the 8-bit weights already fit in the caches there, so unpacking 4 bits is only extra work.
- Reading a prompt with 3 threads: 5,966 and 749 tokens per second, against 7,212 and 496 with 8-bit weights.
- Measured on 2026-12-29 at commit `9ed3b58` on the same Mac, cold, on mains power with a full battery, thread counts in a random order. A setting was measured again when another program used more than half a core during it, whatever the speed; the table has the first run of each in which a check every 5 seconds saw no such program. Two of them had to wait until the others were done. Shorter disturbances can be missed, and the 10-thread row may contain one. The other runs of the day, disturbed or with the battery still charging, are in [results/](results/) too. Not measured hot yet.

### Hot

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
make build/convert
./build/convert models/stories15M.bin models/stories15M.q8      # the same for stories110M
./build/convert models/stories15M.bin models/stories15M.q4 4    # 4-bit
python3 tools/bench.py --kernel neon --threads 3 models/stories15M.q8 models/stories110M.q8           # cold, about 2 minutes; .q4 for 4-bit
make build/loss
./build/loss models/stories15M.bin models/tokenizer.bin models/TinyStories-valid.txt 100 accelerate 3  # quality loss; neon for 8-bit and 4-bit
```

## Why another one

[llama2.c](https://github.com/karpathy/llama2.c) and [llama.cpp](https://github.com/ggml-org/llama.cpp) already do this, and llama.cpp does far more. Use them for real work. This project is for understanding where the time goes, so its product is the measured write-up. Their code is used only for comparison, never copied.

## Contributing

Read [AGENTS.md](AGENTS.md) (rules for people and coding agents) and [docs/slop-prevention.md](docs/slop-prevention.md). MIT licensed.
