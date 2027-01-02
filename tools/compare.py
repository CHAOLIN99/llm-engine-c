"""The final comparison: every step of our engine, llama2.c and llama.cpp in one session, saved as one JSON file.

Usage: python3 tools/compare.py [--hot] [--quick] [--draft MODEL] [--out FILE] model...

A model is a path without its ending, such as models/stories15M. Its 8-bit (.q8) and 4-bit (.q4) versions must be
next to it. llama2.c and llama.cpp come from scripts/get-engines.sh; --hot, --quick and --draft do without them.

Cold: 5 rounds. Each measures every engine with every model once, in a new random order. One measurement starts the
program again and again for 3 seconds, because a single start is over before a disturbance shows; its result is the
median. Before it come at least 10 seconds of rest, until the Mac is quiet.
Hot: only our engine. Each setting runs for 10 minutes, then 5 times, with nothing in between but starting the program.

macOS counts the work of all cores; what is left after subtracting our own is the work of other programs. A cold
measurement is repeated later when they used more than DISTURBED cores on average, whatever its speed. Hot ones cannot
be repeated without heating up again, so there the number is only saved.

With --draft, only our engine with 8-bit and 4-bit weights, cold, while that smaller model guesses the next tokens.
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
REST = 10  # seconds
MEASURE = 3  # seconds
MARGIN = 0.5  # seconds watched before and after: macOS updates its count with a delay
DISTURBED = 0.25  # cores
MOST_REPEATS = 100
LONGEST_WAIT = 1800  # seconds
GUESSES = (0, 1, 2, 3, 4, 8)
LLAMA_BENCH = "engines/llama.cpp/build/bin/llama-bench"

OURS = [("plain", 1, "bin"), ("accelerate", 1, "bin"), ("accelerate", 3, "bin"), ("neon", 3, "q8"), ("neon", 3, "q4")]
LLAMA_CPP = {"32-bit": "gguf", "8-bit": "Q8_0.gguf", "4-bit": "Q4_0.gguf"}
LLAMA_CPP_THREADS = (1, 3, 4, 8)  # its best number differs between models, so its readers get to see all of them


def our_commands(model, heat=0):
    return {
        f"ours, {kernel} {kind}, {threads} threads": ["build/bench", f"{model}.{kind}", str(heat), kernel, str(threads)]
        for kernel, threads, kind in OURS
    }


def other_commands(model):
    commands = {
        f"llama2.c, {flag}": [f"engines/run-{flag}", f"{model}.bin", *"-z models/tokenizer.bin -t 0 -n 256".split()]
        for flag in ("O3", "Ofast")
    }
    # macOS checks llama-bench at every start, which counts as others' work. 5 repeats, its default, mean fewer starts.
    for bits, kind in LLAMA_CPP.items():
        file = f"engines/{Path(model).name}.{kind}"
        bench_model = [LLAMA_BENCH, "-m", file, *"-p 128 -n 200 -r 5 -o json".split()]
        commands[f"llama.cpp, {bits}, GPU"] = [*bench_model, "-ngl", "99"]
        for threads in LLAMA_CPP_THREADS:
            cpu = ["-dev", "none", "-ngl", "0", "-t", str(threads)]
            commands[f"llama.cpp, {bits}, {threads} threads"] = bench_model + cpu
    return commands


def draft_commands(model, draft, tokenizer):
    return {
        f"{kind}, guesses: {guesses}": ["build/draft", f"{model}.{kind}", f"{draft}.{kind}", tokenizer, str(guesses), "neon", "3"]
        for kind in ("q8", "q4")
        for guesses in GUESSES
    }  # fmt: skip


def read_speeds(command, text, errors):
    if command[0] in ("build/bench", "build/draft"):
        return json.loads(text)
    if command[0] == LLAMA_BENCH:
        prompt, generated = json.loads(text)
        return {"prompt_tokens_per_second": prompt["avg_ts"], "generated_tokens_per_second": generated["avg_ts"],
                "prompt_repeats": prompt["samples_ts"], "generated_repeats": generated["samples_ts"]}  # fmt: skip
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


def rest():
    """Waits for REST seconds, and then until the Mac has been quiet for 6."""
    start, quiet = time.monotonic(), 0
    while quiet < 3 or time.monotonic() - start < REST:
        before = busy_seconds()
        time.sleep(2)
        quiet = quiet + 1 if (busy_seconds() - before) / 2 < DISTURBED else 0
        if time.monotonic() - start > LONGEST_WAIT:
            sys.exit("other programs kept the Mac busy for too long; everything measured so far is saved")


def start(command):
    done = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if done.returncode != 0:
        sys.exit(f"{command} failed:\n{done.stderr}")
    return read_speeds(command, done.stdout, done.stderr)


def measure(commands):
    """Runs the commands one after the other and watches what other programs do meanwhile."""
    result = {"time": time.strftime("%H:%M:%S"), "power": [bench.output("pmset", "-g", "batt")]}
    begin, busy, own = time.monotonic(), busy_seconds(), own_seconds()
    time.sleep(MARGIN)
    result["starts"] = [start(command) for command in commands]
    time.sleep(MARGIN)
    others = (busy_seconds() - busy) - (own_seconds() - own)
    result["other_programs_cores"] = round(others / (time.monotonic() - begin), 2)
    result["power"].append(bench.output("pmset", "-g", "batt"))
    return result


def again_and_again(command, seconds):
    end = time.monotonic() + seconds
    yield command
    while time.monotonic() < end:
        yield command


def cold(commands, save, quick):
    repeats = 0
    for _ in range(1 if quick else ROUNDS):
        todo = random.sample(list(commands), len(commands))
        while todo:
            setting = todo.pop(0)
            if not quick:
                rest()
            result = measure(again_and_again(commands[setting], 0 if quick else MEASURE))
            disturbed = not quick and result["other_programs_cores"] > DISTURBED
            save(setting, "disturbed" if disturbed else "runs", result)
            if disturbed:
                todo.append(setting)
                repeats += 1
                if repeats > MOST_REPEATS:
                    sys.exit("other programs disturbed too many runs; everything measured so far is saved")


def hot(models, save, quick):
    settings = [(model, name) for model in models for name in our_commands(model)]
    for model, name in random.sample(settings, len(settings)):
        if not quick:
            rest()
        heating = our_commands(model, 0 if quick else bench.HEAT_SECONDS)[name]
        result = measure([heating] + [our_commands(model)[name]] * ROUNDS)
        result["heating"] = result["starts"].pop(0)
        save((model, name), "runs", result)


def speeds(runs):
    """One number per cold measurement, or the five of a hot one."""
    each = [[start["generated_tokens_per_second"] for start in run["starts"]] for run in runs]
    return each[0] if len(each) == 1 else [statistics.median(values) for values in each]


def show(results):
    for model, settings in results.items():
        for name, groups in sorted(settings.items()):
            values = speeds(groups["runs"])
            print(f"{Path(model).name:<12} {name:<34}{statistics.median(values):>8,.0f}"
                  f" ({min(values):,.0f}-{max(values):,.0f})")  # fmt: skip


def comparison(args):
    """The commands for every engine, and the versions of the other engines."""
    commands = {}
    engines = {}
    for model in args.models:
        others = {}
        if Path(f"engines/{Path(model).name}.gguf").exists():
            others = other_commands(model)
            for name in ("llama2.c", "llama.cpp"):
                engines[name] = bench.output("git", "-C", f"engines/{name}", "rev-parse", "HEAD")
        elif not args.quick and not args.hot:
            sys.exit(f"engines/ has no {Path(model).name}: run scripts/get-engines.sh")
        commands |= {(model, name): command for name, command in (our_commands(model) | others).items()}
    return commands, engines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+")
    parser.add_argument("--hot", action="store_true")
    parser.add_argument("--quick", action="store_true", help="one start each without waiting, only to test this script")
    parser.add_argument("--draft")
    parser.add_argument("--tokenizer", default="models/tokenizer.bin", help="for the prompts of --draft")
    parser.add_argument("--out")
    args = parser.parse_args()
    if args.draft and args.hot:
        parser.error("--draft is only measured cold")
    state = "hot" if args.hot else "cold"
    machine = bench.machine()
    if not args.quick and ("AC" not in machine["power"] or machine["low_power_mode"]
                           or "100%" not in bench.output("pmset", "-g", "batt")):  # fmt: skip
        sys.exit("needs mains power, a full battery and low power mode off")

    if args.draft:
        commands = {(model, name): command for model in args.models
                    for name, command in draft_commands(model, args.draft, args.tokenizer).items()}  # fmt: skip
        engines = {}
    else:
        commands, engines = comparison(args)

    subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])  # no sleep while this runs
    kind = "draft" if args.draft else "compare"
    build, commit = bench.build("build/draft" if args.draft else "build/bench")
    path = Path(args.out or f"results/{time.strftime('%Y-%m-%d-%H%M')}-{commit}-{kind}-{state}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    results = {}
    report = {"date": time.strftime("%Y-%m-%d %H:%M"), "command": sys.argv, "commit": commit, "build": build,
              "engines": engines, "state": state, "machine": machine, "results": results}  # fmt: skip

    def save(setting, group, result):
        model, name = setting
        groups = results.setdefault(model, {}).setdefault(name, {"command": commands[setting]})
        groups.setdefault(group, []).append(result)
        path.write_text(json.dumps(report) + "\n")  # every time, so that a crash loses little
        others = result["other_programs_cores"]
        print(f"{result['time']} {group}: {Path(model).name}, {name}, others {others} cores", flush=True)

    if args.hot:
        hot(args.models, save, args.quick)
    else:
        cold(commands, save, args.quick)
    show(results)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
