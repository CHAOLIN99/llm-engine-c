# What made it faster, what it cost, and what did not work

This engine runs small language models on a MacBook Air M4 without a fan. It started as plain C loops and got four speed-ups, each checked and measured by itself. On the larger model, stories110M, it went from 22 to 650 tokens per second. llama.cpp is still faster.

All speeds are for generating text, in tokens per second, cold unless it says hot. They come from the [final comparison](../README.md#final-comparison), where the ranges, the conditions and the limits are; numbers from other sessions are marked.

## What each step gained

| Step | stories15M | against the step before | stories110M | against the step before |
|---|---|---|---|---|
| 1. Plain loops | 207 | | 21.9 | |
| 2. Accelerate, 1 thread | 999 | 4.8 times | 152 | 6.9 times |
| 3. 3 threads | 1,289 | 1.3 times | 208 | 1.4 times |
| 4. 8-bit weights | 4,252 | 3.3 times | 445 | 2.1 times |
| 5. 4-bit weights | 3,893 | 0.9 times | 650 | 1.5 times |

**Accelerate was the best deal.** Handing the matrix work to Apple's library took 46 new lines and changed nothing in the output: the same text, and the same loss to six decimals.

**Smaller weights came next, because of memory.** Every token needs all the weights once. Those of stories110M do not fit in the caches, so the processor waits for main memory. In separate tests, one core already read about 70 GB per second, and more cores together 73 to 114, depending on the code. So more cores help little there, but fewer bytes help a lot.

**Threads gained the least and needed the most care.** They took 191 new lines, for 1.3 to 1.4 times the speed.

## What each step cost

| Step | New lines of code | Weights, stories110M | More loss, stories15M | More loss, stories110M |
|---|---|---|---|---|
| 2. Accelerate | 46 | 438 MB | none | none |
| 3. Threads | 191 | 438 MB | none | none |
| 4. 8-bit weights | 402 | 110 MB | 0.4% | 0.1% |
| 5. 4-bit weights | 278 | 63 MB | 8.5% | 1.6% |

Loss says how badly the model predicts the next piece of real stories; more is worse, and the percentages are against the 32-bit weights. Lines are those added in `src/` and the converter, without tests.

- **8-bit weights are the safe choice:** a quarter of the size, and hardly any loss.
- **4-bit weights pay off only on the larger model.** On stories15M they are slower than 8-bit ones when cold, and predict clearly worse.
- **Small weights also cost certainty.** With 32 bits, the output can be checked against PyTorch to within 0.0001. With 8 bits, a difference of one part in ten million can tip one rounding, and that one changes thousands of later ones. So two correct builds give slightly different losses.

## What heat does

After 10 minutes of non-stop work, the order changes:

| Hot | stories15M | stories110M |
|---|---|---|
| Accelerate, 1 thread | 770 | 138 |
| Accelerate, 3 threads | 664 | 120 |
| 8-bit, 3 threads | 2,770 | 283 |
| 4-bit, 3 threads | 2,946 | 387 |

**With 32-bit weights, 3 threads are slower than 1 on a hot Mac.** The default is still 3, the best choice for a cool one. A benchmark that runs for a few seconds would never show this.

## What did not work

- **Accelerate's own threads.** The plan had a step for them. For this operation the library never used a second core, at any size tried, so the step was dropped.
- **Threads that sleep between jobs.** One multiplication takes microseconds, and waking a thread takes too long for that: 955 tokens per second with threads against 996 without (stories15M, an earlier session). They now keep watching for the next job for a while, which keeps the waiting cores busy.
- **More than 3 or 4 threads.** 6 or more were never the fastest choice, and all 10 cores were slower than 3 threads with every kind of weights (earlier sessions).
- **8-bit weights one row at a time.** Four rows together were faster in the cases that matter.
- **Searching harder for the best 4-bit levels.** Trying 20 more ranges for each group of weights improved the loss by only 0.002, so it is not in the code.
- **The first hot runs.** Two attempts disagreed, one with the charger unplugged for part of the time and one while the battery was charging. Only a third one, with a full battery, is used here.
- **Several speed runs next to other programs.** A browser or a malware scan was enough to spoil them. The final comparison therefore watches what other programs do, and repeats a cold measurement when they do too much, whatever its speed.

## Next to the others

- **llama.cpp is faster with every weight size:** by 6%, 51% and 42% on stories110M with 32, 8 and 4 bits, and by 13%, 53% and 90% on stories15M.
- **It reads prompts 8.5 to 35 times as fast,** because it reads the whole prompt at once. This engine reads one token at a time.
- **llama2.c is about equal with 1 thread.** This engine is 5% faster on stories110M and 6% slower on stories15M.

Part of the gap may be the work outside the matrix multiplications. It runs on one thread, and took over a quarter of the time with 8-bit weights on stories110M in an earlier test. That has not been looked into further.

## How the numbers were checked

- **Correct:** the 32-bit output stays within 0.0001 of PyTorch's, and the fast 8-bit and 4-bit code gives the same results as the plain loops, bit for bit.
- **Fair:** all engines ran in one session, in a random order, llama.cpp with four thread counts and its best one shown. Before that, only 4 threads were planned, and that would have made it look slower than it is.
- **Open:** every result file is in [results/](../results/), the disturbed ones too.

An AI agent, Claude Code, wrote the code, the measurements and this text. The owner made the decisions on formats, limits and scope, and a separate agent reviewed every change.
