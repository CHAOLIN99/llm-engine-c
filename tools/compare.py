"""The final comparison: every step of our engine, llama2.c and llama.cpp in one session, saved as one JSON file.

Usage: python3 tools/compare.py [--hot] [--quick] [--out FILE] model...

A model is a path without its ending, such as models/stories15M. Its 8-bit (.q8) and 4-bit (.q4) versions must be
next to it. llama2.c and llama.cpp come from scripts/get-engines.sh and are left out for a model it did not convert.

Cold: 5 rounds. Each measures every engine with every model once, in a new random order, after a pause of 10 seconds.
Hot: only our engine. Each setting runs for 10 minutes, then 5 times with no pauses.

Every run waits until the Mac is quiet. macOS counts the work of all cores; what is left after subtracting our own
is the work of other programs. A cold run is repeated later when they used more than DISTURBED cores on average,
whatever its speed. Hot runs cannot be repeated without heating up again, so their share is only saved.
"""

import argparse
import ctypes
import json
import os
import random
import re
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

import bench

ROUNDS = 5
PAUSE = 10
DISTURBED = 0.5
MARGIN = 0.5  # seconds watched before and after a run: macOS updates its count with a delay
LLAMA_BENCH = "engines/llama.cpp/build/bin/llama-bench"

OURS = [("plain", 1, "bin"), ("accelerate", 1, "bin"), ("accelerate", 3, "bin"), ("neon", 3, "q8"), ("neon", 3, "q4")]
LLAMA_CPP = [  # name, threads, file, GPU
    ("32-bit", 1, "gguf", False),
    ("32-bit", 4, "gguf", False),
    ("8-bit", 4, "Q8_0.gguf", False),
    ("4-bit", 4, "Q4_0.gguf", False),
    ("32-bit", 4, "gguf", True),
    ("8-bit", 4, "Q8_0.gguf", True),
    ("4-bit", 4, "Q4_0.gguf", True),
]


def our_commands(model, heat=0):
    return {
        f"ours, {kernel} {kind}, {threads} threads": ["build/bench", f"{model}.{kind}", str(heat), kernel, str(threads)]
        for kernel, threads, kind in OURS
    }


def other_commands(model):
    commands = {
        f"llama2.c, {flag}": [f"engines/run-{flag}", f"{model}.bin", "-z", "models/tokenizer.bin", "-t", "0", "-n", "256"]
        for flag in ("O3", "Ofast")
    }
    for name, threads, kind, gpu in LLAMA_CPP:
        where = ["-ngl", "99"] if gpu else ["-dev", "none", "-ngl", "0"]
        commands[f"llama.cpp, {name}, {'GPU' if gpu else f'{threads} threads'}"] = [
            LLAMA_BENCH, "-m", f"engines/{Path(model).name}.{kind}", "-p", "128", "-n", "200", "-r", "1",
            "-t", str(threads), "-o", "json", *where,
        ]  # fmt: skip
    return commands


def read_speeds(command, text, errors):
    if command[0] == "build/bench":
        return json.loads(text)
    if command[0] == LLAMA_BENCH:
        prompt, generated = (test["avg_ts"] for test in json.loads(text))
        return {"prompt_tokens_per_second": prompt, "generated_tokens_per_second": generated}
    return {"generated_tokens_per_second": float(re.search(r"achieved tok/s: ([\d.]+)", errors)[1])}


def busy_seconds():
    """The time all cores together have worked since the Mac started."""
    ticks = (ctypes.c_uint32 * 4)()  # user, system, idle, nice
    libc = ctypes.CDLL(None)
    if libc.host_statistics(libc.mach_host_self(), 3, ticks, ctypes.byref(ctypes.c_uint32(4))) != 0:
        sys.exit("macOS does not say how busy the cores are")
    return (ticks[0] + ticks[1] + ticks[3]) / os.sysconf("SC_CLK_TCK")


def own_seconds():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def wait_until_quiet():
    quiet = 0
    while quiet < 3:
        before = busy_seconds()
        time.sleep(2)
        quiet = quiet + 1 if (busy_seconds() - before) / 2 < DISTURBED else 0


def run(command):
    start, busy, own = time.monotonic(), busy_seconds(), own_seconds()
    time.sleep(MARGIN)
    done = subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    time.sleep(MARGIN)
    others = (busy_seconds() - busy) - (own_seconds() - own)
    speeds = read_speeds(command, done.stdout, done.stderr)
    return speeds | {"other_programs_cores": round(others / (time.monotonic() - start), 2)}


def cold(models, save, quick):
    commands = {}
    for model in models:
        others = other_commands(model) if Path(f"engines/{Path(model).name}.gguf").exists() else {}
        commands |= {(model, name): command for name, command in (our_commands(model) | others).items()}
    for _ in range(1 if quick else ROUNDS):
        todo = random.sample(list(commands), len(commands))
        while todo:
            model, name = todo.pop(0)
            if not quick:
                time.sleep(PAUSE)
                wait_until_quiet()
            result = run(commands[model, name])
            disturbed = not quick and result["other_programs_cores"] > DISTURBED
            save(model, name, result, "disturbed" if disturbed else "runs")
            if disturbed:
                todo.append((model, name))


def hot(models, save, quick):
    settings = [(model, name) for model in models for name in our_commands(model)]
    for model, name in random.sample(settings, len(settings)):
        if not quick:
            wait_until_quiet()
        heating = run(our_commands(model, 0 if quick else bench.HEAT_SECONDS)[name])
        save(model, name, heating, "heating")
        for _ in range(1 if quick else ROUNDS):
            save(model, name, run(our_commands(model)[name]), "runs")


def show(results):
    for model, settings in results.items():
        for name, groups in settings.items():
            speeds = [run["generated_tokens_per_second"] for run in groups["runs"]]
            others = max(run["other_programs_cores"] for run in groups["runs"])
            print(f"{Path(model).name:<12} {name:<34}{statistics.median(speeds):>8,.0f}"
                  f" ({min(speeds):,.0f}-{max(speeds):,.0f}), others at most {others} cores")  # fmt: skip


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+")
    parser.add_argument("--hot", action="store_true")
    parser.add_argument("--quick", action="store_true", help="one run each without waiting, only to test this script")
    parser.add_argument("--out")
    args = parser.parse_args()
    state = "hot" if args.hot else "cold"
    power = bench.output("pmset", "-g", "batt")
    if not args.quick and not ("AC Power" in power and "100%" in power):
        sys.exit("needs mains power and a full battery")

    subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])  # no sleep while this runs
    build, commit = bench.build_bench()
    path = Path(args.out or f"results/{time.strftime('%Y-%m-%d-%H%M')}-{commit}-compare-{state}.json")
    results = {}
    report = {"date": time.strftime("%Y-%m-%d %H:%M"), "command": sys.argv, "commit": commit, "build": build,
              "state": state, "machine": bench.machine(), "results": results}  # fmt: skip

    def save(model, name, result, group):
        results.setdefault(model, {}).setdefault(name, {}).setdefault(group, []).append(result)
        report["finished"] = time.strftime("%Y-%m-%d %H:%M")
        report["power_at_end"] = bench.output("pmset", "-g", "batt").splitlines()
        path.write_text(json.dumps(report) + "\n")  # after every run, so that a crash loses nothing

    (hot if args.hot else cold)(args.models, save, args.quick)
    show(results)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
