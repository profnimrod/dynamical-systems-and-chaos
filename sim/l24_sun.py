"""Lesson 24. The yearly sunspot numbers from start to finish: settings chosen on the years before 1909, then one test on
the years after. Every forecast is made from earlier years only."""
import csv
import itertools
import numpy as np
from dsutil import DATA, Numbers, rows, snippet, table
from learn import Reservoir, delays, library, prune, terms

num = Numbers("sun")
D = list(csv.DictReader(open(DATA / "sunspots.csv")))
year, s = np.array([int(q["year"]) for q in D]), np.array([float(q["number"]) for q in D])
A, sd = 11, s.std()
TUNE = [p for p in range(len(s)) if 1839 <= year[p] and year[p] + A - 1 <= 1908]
TEST = [p for p in range(len(s)) if 1909 <= year[p] and p + A <= len(s)]


def average(x):
    return np.full(A, x.mean())

def last(x):
    return x[-11:]

def linear(x, m):
    """Next value from a weighted sum of the last m."""
    E = delays(x[:-1], m, 1)
    c = np.linalg.lstsq(np.column_stack([np.ones(len(E)), E]), x[m:], rcond=None)[0]
    h = list(x)
    for _ in range(A):
        h.append(c[0] + float(np.dot(c[1:], h[-1 : -m - 1 : -1])))
    return np.array(h[-A:])

def analogue(x, m, lag, k):
    E = delays(x[: len(x) - A], m, lag)
    d = np.sqrt(((E - x[len(x) - 1 - np.arange(m) * lag]) ** 2).sum(axis=1))
    i = np.argpartition(d, k)[:k]
    w = np.exp(-d[i] / d[i].min()); t = i + (m - 1) * lag
    return (w[:, None] * np.array([x[j + 1 : j + 1 + A] for j in t])).sum(axis=0) / w.sum()

def equation(x, back, cut):
    """Square root of the next value from products (up to degree 2) of the roots of a few earlier values, pruned."""
    z = np.sqrt(np.maximum(x, 0)) / 10
    P, g = terms(len(back), 2), max(back)
    X = np.column_stack([z[g - b : len(z) - b] for b in back])
    C = prune(library(X, P), z[g:, None], cut)
    h = list(z)
    for _ in range(A):
        h.append(float(np.clip((library(np.array([[h[-b] for b in back]]), P) @ C)[0, 0], 0, 1.6)))
    return np.square(10 * np.array(h[-A:]))

def reservoir(x, radius, gain, ridge, seeds=5):
    out = []
    for q in range(seeds):
        net = Reservoir(1, 50, np.random.default_rng([2402, q, len(x)]), radius=radius, gain=gain, ridge=ridge).fit(x[:, None], washout=30)
        with np.errstate(all="ignore"):
            out.append(np.nan_to_num(net(x[-60:, None], A)[:, 0], nan=1e3))
    return np.median(out, axis=0)

GRID = {
    "mean": (average, [()]),
    "last": (last, [()]),
    "analogue": (analogue, list(itertools.product((3, 5, 8), (1, 2), (3, 6, 12)))),
    "linear": (linear, [(m,) for m in (2, 3, 6, 9, 12, 15)]),
    "equations": (equation, list(itertools.product(((1, 2), (1, 2, 9), (1, 2, 11)), (0.05, 0.1, 0.2)))),
    "reservoir": (reservoir, list(itertools.product((0.4, 0.8), (0.1, 0.3, 1.0), (1e-2, 1e-1)))),
}

def errors(f, setting, starts):
    return np.array([f(s[:p], *setting) for p in starts]) - np.array([s[p : p + A] for p in starts])

def score(e):
    return np.sqrt(np.mean(e**2, axis=0)) / sd

E, S = {}, {}
for k, (f, settings) in GRID.items():
    early = [score(errors(f, q, TUNE))[:5].mean() for q in settings]      # mean scaled error over the first five years
    S[k] = settings[int(np.argmin(early))]
    E[k] = errors(f, S[k], TEST)
    print(k, S[k], "before 1909:", round(min(early), 3), "after:", np.round(score(E[k])[[0, 1, 2, 4, 9]], 2))
    num.set(f"early.{k}", min(early), ".2f"); num.set(f"late.{k}", score(E[k])[:5].mean(), ".2f")
    for q in (1, 2, 3, 5, 10):
        num.set(f"{k}{q}", score(E[k])[q - 1], ".2f")
num.set("nset", sum(len(v[1]) for k, v in GRID.items() if v[1] != [()]), "d"); num.set("n", len(TEST), "d"); num.set("ntune", len(TUNE), "d"); num.set("sd", sd, ".0f")
num.set("first", year[TEST[0]], "d"); num.set("lastyear", year[TEST[-1]], "d"); num.set("tune0", year[TUNE[0]], "d")
num.set("tune1", year[TUNE[-1]], "d")
num.set("lin.m", S["linear"][0], "d"); num.set("ana.m", S["analogue"][0], "d"); num.set("ana.lag", S["analogue"][1], "d")
num.set("ana.k", S["analogue"][2], "d"); num.set("eq.back", ", ".join(map(str, S["equations"][0])))
num.set("eq.cut", S["equations"][1], "g"); num.set("res.radius", S["reservoir"][0], "g"); num.set("res.gain", S["reservoir"][1], "g")
num.set("res.ridge", S["reservoir"][2], "g")
num.set("mean.early", s[: TEST[0]].mean(), ".0f"); num.set("mean.late", s[TEST[0] :].mean(), ".0f")
for k in ("linear", "last"):
    num.set(f"spots.{k}1", score(E[k])[0] * sd, ".1f"); num.set(f"spots.{k}5", score(E[k])[4] * sd, ".1f")
num.set("rms1", score(E["linear"])[0] * sd, ".0f")
TITLE = {"mean": "average of all earlier years", "last": "the value eleven years before", "analogue": "analogues", "linear": "straight-line rule",
         "equations": "found equation", "reservoir": "reservoir"}
rows("sun_rows", [TITLE[k] + " & " + " & ".join(f"${score(E[k])[q - 1]:.2f}$" for q in (1, 2, 3, 5, 10)) + r"\\" for k in GRID])
table("l24_sun", k=np.arange(1, A + 1), **{k: score(e) for k, e in E.items()})

# is a difference more than luck? squared errors compared start by start, in blocks of eleven years
def pair(a, b, lead):
    d = (E[a][:, lead - 1] ** 2 - E[b][:, lead - 1] ** 2) / sd**2
    m = d[: len(d) // 11 * 11].reshape(-1, 11).mean(axis=1)
    return m.mean(), m.std(ddof=1) / np.sqrt(len(m))
for lead in (1, 3):
    for a in ("mean", "last", "analogue", "equations", "reservoir"):
        d, e = pair(a, "linear", lead)
        num.set(f"d.{a}{lead}", d, "+.2f"); num.set(f"d.{a}{lead}a", abs(d), ".2f"); num.set(f"de.{a}{lead}", e, ".2f")
# is an honest range honest? the straight-line rule with a range from its own past errors
past = errors(linear, S["linear"], TUNE)
half = np.quantile(np.abs(past), 0.9, axis=0)
inside = (np.abs(E["linear"]) <= half).mean(axis=0)
for q in (1, 5):
    num.set(f"half{q}", half[q - 1], ".0f"); num.set(f"in{q}", 100 * inside[q - 1], ".0f")

snippet("rolling", """
import csv
import numpy as np

table = csv.DictReader(open("data/sunspots.csv"))
s = np.array([float(row["number"]) for row in table])
first = 209                                        # first year to forecast: 1909
m, far = 9, 5                                      # years looked back at, years ahead

def forecast(past):
    rows = [np.r_[1.0, past[i - m : i]] for i in range(m, len(past))]
    c = np.linalg.lstsq(np.array(rows), past[m:], rcond=None)[0]   # past only
    out = list(past)
    for _ in range(far):
        out.append(c @ np.r_[1.0, out[-m:]])
    return np.array(out[-far:])

wrong, lazy = [], []
for now in range(first, len(s) - far + 1):         # stand at each year in turn
    truth = s[now : now + far]
    wrong.append(forecast(s[:now]) - truth)
    lazy.append(s[now - 11 : now - 11 + far] - truth)
for name, e in (("straight-line rule", wrong), ("eleven years before", lazy)):
    rms = np.sqrt(np.mean(np.square(e), axis=0))
    print(f"{name:20s}", np.round(rms, 1))
""")
num.write()
