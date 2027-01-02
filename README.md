# llm-engine-c

**A language model engine written from scratch in C, made faster one measured step at a time.** It loads a small open model and generates text on a MacBook Air M4 with no fan. This page reports what each speed-up gained and what it cost.

> **Status: all 5 steps are built, and measured against llama2.c and llama.cpp in one session.** From the plain loops to the fastest version, stories110M went from 22 to 650 tokens per second and stories15M from 207 to 4,252 (cold). **llama.cpp is still faster with every weight size**, by 6% to 90%. What each step gained, what it cost and what did not work is in the [write-up](docs/write-up.md); the design and build order are in [PLAN.md](PLAN.md).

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

## Final comparison

![Bar chart of the cold speeds in the tables below](docs/final-comparison.svg)

Tokens per second when generating. Median of 5 measurements, with the lowest and highest in brackets.

| | stories15M, cold | stories15M, hot | stories110M, cold | stories110M, hot |
|---|---|---|---|---|
| 1. Plain loops, 1 thread | 207 (204-208) | 194 (194-194) | 21.9 (21.8-22.2) | 20.8 (20.8-20.9) |
| 2. Accelerate, 1 thread | 999 (998-999) | 770 (747-771) | 152 (151-152) | 138 (136-138) |
| 3. Accelerate, 3 threads | 1,289 (1,287-1,290) | 664 (661-666) | 208 (208-209) | 120 (119-121) |
| 4. 8-bit, 3 threads | 4,252 (4,238-4,257) | 2,770 (2,728-2,817) | 445 (444-446) | 283 (280-283) |
| 5. 4-bit, 3 threads | 3,893 (3,890-3,902) | 2,946 (2,900-2,965) | 650 (648-651) | 387 (374-389) |

| | stories15M: weights | peak memory | loss per token | stories110M: weights | peak memory | loss per token |
|---|---|---|---|---|---|---|
| 32-bit | 61 MB | 68 MB | 0.8592 | 438 MB | 457 MB | 0.6067 |
| 8-bit | 15 MB | 23 MB | 0.8629 | 110 MB | 129 MB | 0.6076 |
| 4-bit | 9 MB | 16 MB | 0.9318 | 63 MB | 82 MB | 0.6163 |

- **llama.cpp is faster at every weight size, also with its best thread count next to ours.** On stories110M it leads by 6% with 32-bit, 51% with 8-bit and 42% with 4-bit weights; on stories15M by 13%, 53% and 90%.
- **At 32 bits, llama2.c and this engine are close with 1 thread each:** this engine is 5% faster on stories110M and 6% slower on stories15M. With 3 threads it is 44% and 22% faster.
- **Hot, 3 threads are slower than 1 with 32-bit weights,** on both models. Small weights stay the fastest: 4-bit ones lead on both models then. Each setting was heated once, for 10 minutes.
- **llama.cpp reads prompts 8.5 to 35 times as fast,** depending on the model and the weights, with its best thread count against 3 threads here. It reads the whole prompt at once; this engine still read one token at a time then.

<details>
<summary>The other engines with every setting, cold</summary>

| | stories15M | stories110M |
|---|---|---|
| llama.cpp, 32-bit, 1 thread | 1,039 (1,035-1,040) | 139 (139-140) |
| llama.cpp, 32-bit, 3 threads | 1,264 (1,263-1,266) | 158 (158-158) |
| llama.cpp, 32-bit, 4 threads | 1,236 (1,163-1,254) | 159 (159-159) |
| llama.cpp, 32-bit, 8 threads | 1,456 (1,453-1,461) | 220 (219-220) |
| llama.cpp, 32-bit, GPU | 798 (797-800) | 202 (201-202) |
| llama.cpp, 4-bit, 1 thread | 3,792 (3,786-3,799) | 500 (499-501) |
| llama.cpp, 4-bit, 3 threads | 7,386 (7,368-7,486) | 892 (888-895) |
| llama.cpp, 4-bit, 4 threads | 7,310 (7,270-7,323) | 918 (917-918) |
| llama.cpp, 4-bit, 8 threads | 4,148 (4,135-4,181) | 924 (920-929) |
| llama.cpp, 4-bit, GPU | 1,065 (1,061-1,069) | 612 (610-614) |
| llama.cpp, 8-bit, 1 thread | 3,904 (3,896-3,913) | 477 (476-477) |
| llama.cpp, 8-bit, 3 threads | 6,505 (6,410-6,514) | 528 (528-529) |
| llama.cpp, 8-bit, 4 threads | 6,438 (6,424-6,515) | 536 (536-537) |
| llama.cpp, 8-bit, 8 threads | 4,037 (4,007-4,049) | 673 (670-673) |
| llama.cpp, 8-bit, GPU | 996 (994-998) | 456 (456-457) |
| llama2.c, O3 | 209 (206-210) | 22.3 (22.2-22.6) |
| llama2.c, Ofast | 1,057 (1,052-1,057) | 145 (145-145) |

</details>

What to keep in mind:

- llama.cpp's own `llama-bench` feeds random tokens and does not pick the next one. This engine and llama2.c write real text and do pick it.
- "4-bit" is not the same thing in both: llama.cpp keeps the output matrix at more bits. Its files are also larger (19 against 9 MB, 83 against 63 MB), mostly because they store the table of words twice. How much worse its predictions get was not measured.
- llama.cpp ran with 1, 3, 4 and 8 threads. The thread counts of this engine are the best or nearly the best of the earlier sessions below. llama2.c ran with 1 thread, and its 8-bit program was not measured.
- One measurement restarts a program for at least 3 seconds and takes the median. That is one start of the slowest settings and up to 26 of the fastest, and each start of `llama-bench` is already the mean of 5 repeats, so the ranges are not equally smooth.
- Cold and hot are two sessions, one right after the other, so the difference between them is approximate. The other engines were not measured hot.
- llama.cpp may use more threads than asked, through Accelerate. Other programs using the GPU would not have been noticed.

Measured on 2026-12-29 at commit `abdc4cb` on a MacBook Air M4 (Mac16,12, 16 GB, macOS 27.3.1, Apple clang 21.0.0), on mains power with a full battery, in a random order. A cold measurement was repeated when other programs used more than a quarter of a core during it, whatever its speed; that happened twice. Hot ones were not repeated: others used a quarter of a core during 4-bit weights on stories15M, and half of that or less during the rest. The loss was measured with the same engine code. All values are in [results/](results/).

```bash
sh scripts/get-engines.sh                                              # builds llama2.c and llama.cpp
python3 tools/compare.py models/stories15M models/stories110M          # cold, about 1 hour
python3 tools/compare.py --hot models/stories15M models/stories110M    # about 2 hours
python3 tools/report.py cold.json hot.json docs/final-comparison.svg   # the speed tables and the chart
```

## The steps one by one

These come from earlier sessions, one per step. Compare numbers only within a table.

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
- Measured on 2026-12-26 at commit `8c074b0` on the same Mac, cold, on mains power with a full battery, thread counts in a random order.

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
- Measured on 2026-12-29 at commit `9ed3b58` on the same Mac, cold, on mains power with a full battery, thread counts in a random order. A setting was measured again when another program used more than half a core during it, whatever the speed; the table has the first run of each in which a check every 5 seconds saw no such program. Two of them had to wait until the others were done. Shorter disturbances can be missed, and the 10-thread row may contain one. The other runs of the day, disturbed or with the battery still charging, are in [results/](results/) too.

### Reading several tokens at once

The engine can read up to 16 tokens together, so that they share the work of loading the weights. Tokens per second for reading 128 tokens, 3 threads, cold. Median of 9 runs, with the lowest and highest in brackets.

| Weights | One by one | 5 at once | 5 at once against one by one | 16 at once |
|---|---|---|---|---|
| stories15M, 32-bit | 1,414 (1,400-1,454) | 3,295 (3,263-3,359) | 2.33 times | 6,452 (6,287-7,155) |
| stories15M, 8-bit | 6,950 (2,925-7,136) | 8,291 (6,633-8,406) | 1.19 times | 11,761 (8,799-12,039) |
| stories15M, 4-bit | 6,109 (6,072-6,159) | 6,879 (6,720-6,927) | 1.13 times | 10,739 (10,390-10,838) |
| stories110M, 32-bit | 215 (189-218) | 483 (481-488) | 2.24 times | 939 (929-945) |
| stories110M, 8-bit | 488 (483-494) | 1,342 (1,291-1,367) | 2.75 times | 1,776 (1,715-1,789) |
| stories110M, 4-bit | 741 (663-770) | 1,231 (1,178-1,239) | 1.66 times | 1,503 (1,310-1,520) |

- **On stories110M, reading 5 at once is 2.75 times as fast per token with 8-bit weights and 1.66 times with 4-bit weights.** A small model that guesses 4 tokens, so that the large one only checks them, needs at least 1.6 times to be worth trying, or nearer 1.7 when all its work is counted ([PLAN.md](PLAN.md)). So with 8-bit weights there is room, and with 4-bit weights a gain is doubtful.
- **Together, 8-bit weights are faster than 4-bit ones on stories110M too.** One by one it is the other way round. Probably 8-bit weights wait for memory then, and together they wait less, while 4-bit ones still have to be unpacked.
- One by one and 5 at once include the logits for every token. 16 at once is how a prompt is read, with only the last logits of each group, which is less work.
- Prompts are now read in groups, so the prompt speeds in the other sections are out of date. llama.cpp was not measured again.
- Measured on 2026-12-30 at commit `016aa43` on the same Mac, **on battery** (76 to 74%), low power mode off. The 8-bit and 4-bit weights ran in a random order, the 32-bit ones right after them in a session of their own. Other programs were checked every 5 seconds for about 9 minutes. In 14 checks some used more than a quarter of a core each, at worst about 1.9 cores together. No run was repeated or left out, and some of the lowest speeds may come from that.

### Guessing with a smaller model

With `-d` and `-t 0`, stories15M guesses the next tokens and stories110M checks them all at once. The text stays the same. Tokens per second when generating, 3 threads, cold. Median of 5 measurements, with the lowest and highest in brackets. A check is one reading of the large model; what it adds is the right guesses and one token of its own.

| Guesses | 8-bit | Tokens per check | 4-bit | Tokens per check |
|---|---|---|---|---|
| none | 444 (443-445) | 1 | 651 (645-655) | 1 |
| 1 | 558 (555-559) | 1.82 | **699 (696-700)** | 1.79 |
| 2 | 623 (621-626) | 2.53 | 683 (681-685) | 2.42 |
| 3 | **641 (639-643)** | 3.10 | 632 (629-633) | 2.93 |
| 4 (the default) | 621 (620-624) | 3.57 | 549 (545-549) | 3.33 |
| 8 | 523 (521-524) | 4.81 | 407 (404-407) | 4.21 |

- **With 8-bit weights it is up to 1.44 times as fast, with 3 guesses.** That is nearly the speed of 4-bit weights without guesses (651), with the lower loss of 8-bit weights: 0.6076 against 0.6163 per token. It needs the weights of both models, 125 MB against 63 MB.
- **With 4-bit weights the gain is small, 7% with 1 guess, and 3 or more guesses are slower than none.** Probably because reading several tokens at once saves less time there (see the section above).
- **More guesses help only up to a point.** A guess counts only if all before it were right, so each further one counts less often, while it still costs time.
- Both models have the same size of weights. The speeds are for 6 short prompts, with up to 200 tokens after each, always the likeliest token. Other texts are easier or harder to guess.
- Measured on 2027-01-01 at commit `8236dc8` on the same Mac, on mains power **while the battery was charging** (from about 60 to 84%), in a random order. `compare.py` normally asks for a full battery; a copy without that condition was used, with the owner's agreement. A measurement was repeated when other programs used more than a quarter of a core during it, whatever its speed. That happened 17 times; those runs are in [results/](results/) too.

### Commands

```bash
python3 tools/bench.py --kernel plain --threads 1 models/stories15M.bin models/stories110M.bin        # cold, about 5 minutes
python3 tools/bench.py --kernel accelerate --threads 3 models/stories15M.bin models/stories110M.bin   # the same for the other rows
make build/convert
./build/convert models/stories15M.bin models/stories15M.q8      # the same for stories110M
./build/convert models/stories15M.bin models/stories15M.q4 4    # 4-bit
python3 tools/bench.py --kernel neon --threads 3 models/stories15M.q8 models/stories110M.q8           # cold, about 2 minutes; .q4 for 4-bit
python3 tools/bench.py --kernel neon --threads 3 --runs 9 models/stories15M.q8 models/stories110M.q8 models/stories15M.q4 models/stories110M.q4   # reading several at once, about 8 minutes; for 32-bit: --kernel accelerate and the .bin files
python3 tools/compare.py --draft models/stories15M models/stories110M   # guesses, about 20 minutes on a quiet Mac
make build/loss
./build/loss models/stories15M.bin models/tokenizer.bin models/TinyStories-valid.txt 100 accelerate 3  # quality loss; neon for 8-bit and 4-bit
```

## Why another one

[llama2.c](https://github.com/karpathy/llama2.c) and [llama.cpp](https://github.com/ggml-org/llama.cpp) already do this, and llama.cpp does far more. Use them for real work. This project is for understanding where the time goes, so its product is the measured write-up. Their code is used only for comparison, never copied.

## Contributing

Read [AGENTS.md](AGENTS.md) (rules for people and coding agents) and [docs/slop-prevention.md](docs/slop-prevention.md). MIT licensed.
