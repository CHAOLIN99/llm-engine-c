"""Measures speed and memory as PLAN.md section 5 describes, and saves one JSON file.

Usage: python3 tools/bench.py [--hot] [--kernel accelerate] [--threads 3] [--runs 5] [--pause 10] [--out FILE] model.bin...

Models with 8-bit or 4-bit weights need --kernel neon or plain.

Cold: the models take turns in a new random order each round, with a pause before every run.
Hot: each model first runs for 10 minutes, then is measured with no pauses.
"""

import argparse
import json
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

HEAT_SECONDS = 600


def output(*command):
    return subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True).stdout.strip()


def machine():
    return {
        "chip": output("sysctl", "-n", "machdep.cpu.brand_string"),
        "model": output("sysctl", "-n", "hw.model"),
        "macos": output("sw_vers", "-productVersion"),
        "compiler": output("cc", "--version").splitlines()[0],
        "power": output("pmset", "-g", "batt").splitlines()[0],
        "low_power_mode": "lowpowermode 1" in " ".join(output("pmset", "-g").split()),
        "load_average": output("sysctl", "-n", "vm.loadavg"),
    }


def build_bench():
    # -B: never measure a binary from other code or flags. An outer `make -s` would hide the build line.
    build = output("env", "-u", "MAKEFLAGS", "make", "-B", "build/bench").splitlines()[-1]
    return build, output("git", "describe", "--always", "--dirty")


def measure(model, how, heat=0):
    return json.loads(output("build/bench", model, str(heat), *how))


def cold(models, how, runs, pause):
    results = {model: [] for model in models}
    for _ in range(runs):
        for model in random.sample(models, len(models)):
            time.sleep(pause)
            results[model].append(measure(model, how))
    return results


def hot(models, how, runs):
    results = {}
    for model in models:
        measure(model, how, HEAT_SECONDS)
        results[model] = [measure(model, how) for _ in range(runs)]
    return results


def show(results):
    print(f"{'model':<20}{'measure':<30}{'median':>14}{'lowest':>14}{'highest':>14}")
    for model, runs in results.items():
        for name in runs[0]:
            values = [run[name] for run in runs]
            numbers = "".join(f"{f(values):>14,.0f}" for f in (statistics.median, min, max))
            print(f"{Path(model).stem:<20}{name:<30}{numbers}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+")
    parser.add_argument("--hot", action="store_true")
    parser.add_argument("--kernel", default="accelerate")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--pause", type=float, default=10)
    parser.add_argument("--out")
    args = parser.parse_args()

    subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])  # no sleep while this runs
    build, commit = build_bench()
    state = "hot" if args.hot else "cold"
    report = {
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "command": sys.argv,
        "commit": commit,
        "build": build,
        "state": state,
        "kernel": args.kernel,
        "threads": args.threads,
        "pause_seconds": 0 if args.hot else args.pause,
        "machine": machine(),
    }
    how = (args.kernel, str(args.threads))
    if args.hot:
        report["results"] = hot(args.models, how, args.runs)
    else:
        report["results"] = cold(args.models, how, args.runs, args.pause)

    path = Path(args.out or f"results/{time.strftime('%Y-%m-%d-%H%M')}-{commit}-{args.kernel}-{args.threads}-{state}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report) + "\n")
    show(report["results"])
    print(f"saved {path}")


if __name__ == "__main__":
    main()
