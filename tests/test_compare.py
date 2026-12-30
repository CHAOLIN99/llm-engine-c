"""Checks that tools/compare.py repeats disturbed measurements, and only those. Makes them up instead of running."""

import sys

sys.path.insert(0, "tools")
import compare

compare.rest = lambda: None
saved = []


def cold(loads):
    saved.clear()
    loads = iter(loads)
    compare.measure = lambda commands: {"other_programs_cores": next(loads)}
    compare.cold({"a": ["a"], "b": ["b"]}, lambda setting, group, result: saved.append((setting, group)), False)


cold([0.1, 0.9, 0.2, 0.9, 0.9] + [0.1] * 20)
assert [saved.count((setting, "runs")) for setting in "ab"] == [5, 5], saved
assert len([group for _, group in saved if group == "disturbed"]) == 3, saved

try:
    cold([0.9] * 1000)
except SystemExit:
    print("compare ok")
else:
    sys.exit("test_compare: it went on although every measurement was disturbed")
