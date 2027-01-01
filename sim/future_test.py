"""Does any forecast in the book know the future? Every forecast behind Lessons 19, 23 and 24 is made twice from the same
program: once with the record as it is, and once with everything after the moment of issue replaced by large random
numbers. The two must agree in every digit. Whatever is fitted, scaled, smoothed or chosen is worked out again each time
from the altered record, so a leak at any stage would show. Results go to data/future_test.txt.
    python3 sim/future_test.py        (about two minutes)"""
import csv
import re
from pathlib import Path
import numpy as np
from dsutil import DATA, Numbers
from learn import (DT, LENGTH, RES, RIDGE, Reservoir, estimate, fit_analogue, fit_equations, fit_linear, fit_reservoir, one_step,
                   record, true_rule)

SIM = Path(__file__).resolve().parent


def part(name, first, last, **given):
    """The definitions of another program, without the runs that follow them."""
    src = (SIM / name).read_text()
    space = {"__name__": "part", **given}
    exec(compile(src[: src.index(last)] if first is None else src[src.index(first) : src.index(last)], name, "exec"), space)
    return space


compare = part("l24_choosing.py", "def far_analogue", "GRID =", np=np, fit_equations=fit_equations, DT=DT)
sun = part("l24_sun.py", None, "E, S = {}, {}")
simple = part("l19_analogue.py", "def forecast", "# ---- 1. a picture", np=np, **{"delays": sun["delays"]})
rng = np.random.default_rng(2499)
lines, made, same = [], 0, 0


def test(what, forecaster, rec, starts, listen=200):
    """forecaster(record up to the end of the training part, readings just heard) -> forecast."""
    global made, same
    good = 0
    for now in starts:
        other = rec.copy()
        other[now:] = 1000 * rng.standard_normal(other[now:].shape)
        with np.errstate(all="ignore"):
            a, b = forecaster(rec, now), forecaster(other, now)
        good += np.array_equal(a, b, equal_nan=True)
    made += len(starts); same += good
    lines.append(f"{'ok ' if good == len(starts) else 'BAD'} {what:62s} {good} of {len(starts)} unchanged")
    print(lines[-1])


for name in ("rhythm", "pond", "storm"):
    n, dt = min(LENGTH[name], 1500), DT[name]
    full = record(name, n + 1300, rng)
    sd = full.std(axis=0)
    obs = full + 0.02 * sd * rng.standard_normal(full.shape)
    starts = (n, n + 250, n + 550, n + 1150)            # the first forecast begins right after the training part
    fits = {"long-run average": lambda tr: lambda past, k: np.tile(tr.mean(axis=0), (k, 1)), "analogues": fit_analogue,
            "straight-line rule": fit_linear, "found equations": lambda tr: fit_equations(tr, dt, is_map=name == "pond"),
            "reservoir": lambda tr: fit_reservoir(tr, np.random.default_rng(1), name, True), "the true rule": lambda tr: true_rule(name)}
    if name == "storm":
        fits["analogues with delays (48 settings)"] = lambda tr: compare["far_analogue"](tr, 2, 4, 8)
        fits["found equations (48 settings)"] = lambda tr: compare["set_equations"](tr, 2, 4, 0.05)
    for m, fit in fits.items():
        test(f"{name}: {m}", lambda rec, now: fit(rec[:n])(rec[now - 200 : now], 40), obs, starts)
    test(f"{name}: the true rule, start estimated",
         lambda rec, now: true_rule(name)(estimate(one_step(name), rec[now - 200 : now], 0.02 * rec[:n].std(axis=0))[None], 40), obs, starts)

s = np.array([float(q["number"]) for q in csv.DictReader(open(DATA / "sunspots.csv"))])
years = range(200, 298, 7)
test("Sun, Lesson 19: analogues", lambda rec, now: simple["forecast"](rec[:now], rec[:now], 5, 2, 11)[0], s, years)
for m, setting in (("mean", ()), ("last", ()), ("analogue", (8, 2, 12)), ("linear", (9,)), ("equations", ((1, 2, 9), 0.05)), ("reservoir", (0.8, 1.0, 1e-2))):
    f = sun["GRID"][m][0]
    test(f"Sun, Lesson 24: {m}", lambda rec, now: f(rec[:now], *setting), s, years)
# the same for the printed listing of the reservoir: its states from number 4000 on are altered
src = (SIM.parent / "code" / "reservoir.py").read_text()
def listing(shift):
    out = []
    code = src.replace("known = data[:4000]", "data[4000:] += shift; known = data[:4000]").replace("    r = listen(r, u)\n    if step", "    r = listen(r, u); out.append(u)\n    if step")
    exec(compile(code, "reservoir.py", "exec"), {"shift": shift, "out": out, "print": lambda *a: None})
    return np.array(out)
a, b = listing(0.0), listing(np.array([0.1, 0.2, 0.3]))
made += len(a); same += int((a == b).all(axis=1).sum())
lines.append(f"{'ok ' if np.array_equal(a, b) else 'BAD'} {'listing of the reservoir, Lesson 23':62s} {int((a == b).all(axis=1).sum())} of {len(a)} unchanged")
print(lines[-1])
lines.append(f"\n{made} forecasts made twice, {made - same} changed")
print(lines[-1])
(DATA / "future_test.txt").write_text("\n".join(lines) + "\n", newline="\n")
