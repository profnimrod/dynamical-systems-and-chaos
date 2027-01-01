"""Lesson 22. Finding the equations: short lists of terms for the pond, the storm and a pendulum."""
import numpy as np
from dsutil import Numbers, lorenz, picture, rk4, rk4_step, rows, snippet, table
from learn import DT, LENGTH, _rk, fit_equations, library, prune, record, smooth_rates, terms, valid_time, whittle

num = Numbers("l22")
rng = np.random.default_rng(2201)

# ---- 1. the pond: constant, x and x^2 from a short noisy record
for tag, n, f in (("a", 5, 0.0), ("b", 50, 0.02), ("c", 1000, 0.02)):
    C = []
    for _ in range(300 if n < 1000 else 100):
        s = record("pond", n + 1, rng)[:, 0]
        o = s + f * 0.3 * rng.standard_normal(n + 1)
        C.append(np.linalg.lstsq(np.column_stack([np.ones(n), o[:-1], o[:-1] ** 2]), o[1:], rcond=None)[0])
    C = np.array(C)
    for j in range(3):
        num.set(f"pond.{tag}{j}", C[:, j].mean(), ".2f"); num.set(f"pond.{tag}s{j}", C[:, j].std(), ".2f")

# ---- 2. the storm: one clean record and one with 2 per cent of noise
names = {(0, 0, 0): "1", (1, 0, 0): "x", (0, 1, 0): "y", (0, 0, 1): "z", (2, 0, 0): "x^2", (1, 1, 0): "xy", (1, 0, 1): "xz",
         (0, 2, 0): "y^2", (0, 1, 1): "yz", (0, 0, 2): "z^2"}
P = terms(3, 2)
right = {(1, 0): -10, (2, 0): 10, (1, 1): 28, (2, 1): -1, (P.index((1, 0, 1)), 1): -1, (3, 2): -8 / 3, (P.index((1, 1, 0)), 2): 1}
true = np.zeros((10, 3))
for (i, j), v in right.items():
    true[i, j] = v
full = record("storm", LENGTH["storm"], rng)
sd = full.std(axis=0)
noise = rng.standard_normal(full.shape)
fits = {}
for tag, f in (("clean", 0.0), ("noisy", 0.02)):
    fits[tag] = fit_equations(full + f * sd * noise, DT["storm"], degree=2)
    print(tag, "half", fits[tag].half, "cut", fits[tag].cut, "terms", np.count_nonzero(fits[tag].C))
X, B = smooth_rates(full + 0.02 * sd * noise, DT["storm"], fits["noisy"].half)
plainn = np.linalg.lstsq(library(X, P), B, rcond=None)[0]
fmt = lambda v: "$\\cdot$" if v == 0 else f"${v:.2f}$"
out = []
for i, p in enumerate(P):
    out.append(f"${names[p]}$ & " + " & ".join([" & ".join("$\\cdot$" if true[i, j] == 0 else f"${true[i, j]:.3g}$" for j in range(3)),
                                               " & ".join(fmt(fits["noisy"].C[i, j]) for j in range(3)),
                                               " & ".join(fmt(np.round(plainn[i, j], 2)) if abs(plainn[i, j]) >= 0.005 else "$0.00$" for j in range(3))]) + r"\\")
rows("l22_storm_rows", out)
num.set("clean.err", np.abs(fits["clean"].C - true).max(), ".3f"); num.set("noisy.err", np.abs(fits["noisy"].C - true).max(), ".2f")
num.set("clean.half", 2 * fits["clean"].half + 1, "d"); num.set("noisy.half", 2 * fits["noisy"].half + 1, "d")

# ---- 3. rates of change from noisy readings
exact = np.array([lorenz(u) for u in full])
o = full + 0.02 * sd * noise
for half in (2, 4, 8, 16):
    _, B = smooth_rates(o, DT["storm"], half)
    e = B - exact[half : len(full) - half]
    num.set(f"rate.{half}", 100 * np.sqrt(np.mean((e / exact.std(axis=0)) ** 2)), ".0f")
raw = (o[2:] - o[:-2]) / (2 * DT["storm"]) - exact[1:-1]
num.set("rate.raw", 100 * np.sqrt(np.mean((raw / exact.std(axis=0)) ** 2)), ".0f")

# ---- 4. how often are exactly the right terms found?
for f in (0, 1, 2, 5, 10):
    ok, v = 0, []
    for _ in range(50):
        r = record("storm", LENGTH["storm"] + 1500, rng)
        o = r + 0.01 * f * sd * rng.standard_normal(r.shape)
        g = fit_equations(o[: LENGTH["storm"]], DT["storm"], degree=2)
        ok += np.array_equal(g.C != 0, true != 0)
        for q in (LENGTH["storm"] + 100, LENGTH["storm"] + 400):
            v.append(valid_time(g(r[: q + 1], 1000), r[q + 1 : q + 1001], sd, DT["storm"]))
    num.set(f"ok.{f}", 100 * ok / 50, ".0f"); num.set(f"vt.{f}", np.median(v), ".1f")

# ---- 5. a pendulum described with the wrong words
def pend(u): return np.array([u[1], -np.sin(u[0])])
def swing(a, n, h=0.05):
    return rk4(pend, [a, 0.0], h, n)
s = np.vstack([swing(a, 260) for a in (0.4, 0.8, 1.2)])
PP = terms(2, 3)
D = np.array([pend(u) for u in s])
C = prune(library(s, PP), D, 0.02)
print({PP[i]: C[i].round(3).tolist() for i in range(len(PP)) if np.any(C[i])})
num.set("pen.x", C[PP.index((1, 0)), 1], ".3f"); num.set("pen.x3", C[PP.index((3, 0)), 1], ".3f")
@np.errstate(all="ignore")
def period(f, a):
    q = rk4(f, [a, 0.0], 0.002, 15000)
    i = np.where((q[:-1, 0] > 0) & (q[1:, 0] <= 0))[0]
    return 0.002 * (i[1] - i[0]) if len(i) > 1 and np.all(np.abs(q[: i[1], 0]) < 10) else np.nan
found = lambda u: (library(u[None], PP) @ C)[0]
for a in (0.5, 1.0, 2.0, 2.6):
    k = str(a).replace(".", "")
    num.set(f"pen.t{k}", period(pend, a), ".2f"); q = period(found, a); num.set(f"pen.f{k}", "---" if np.isnan(q) else f"{q:.2f}")

# ---- 6. beyond the record: the pond with r among the variables
Q = terms(2, 3)
def restocked(rng):
    """Nine ponds with r from 2.6 to 3.4, each started afresh five times and followed for eight years."""
    X, Y = [], []
    for r in np.arange(2.6, 3.41, 0.1):
        for _ in range(5):
            s = [rng.uniform(0.05, 0.95)]
            for _ in range(8):
                s.append(r * s[-1] * (1 - s[-1]))
            o = np.array(s) + 0.005 * rng.standard_normal(9)
            X += [(a, r) for a in o[:-1]]; Y += list(o[1:])
    return np.array(X), np.array(Y)
want = {Q.index((1, 1)), Q.index((2, 1))}
hit = 0
for seed in range(100):
    X, Y = restocked(np.random.default_rng(22100 + seed))
    hit += set(np.flatnonzero(whittle(library(X, Q), Y))) == want
num.set("bey.hit", hit, "d")
X, Y = restocked(np.random.default_rng(2202))
C = whittle(library(X, Q), Y)
print({Q[i]: round(float(C[i]), 3) for i in range(len(Q)) if C[i]})
num.set("bey.n", len(Y), "d")
num.set("bey.a", C[Q.index((1, 1))], ".3f"); num.set("bey.b", C[Q.index((2, 1))], ".3f"); num.set("bey.k", int(np.count_nonzero(C)), "d")
r = np.linspace(2.6, 3.95, 1500)
def draw(step):
    x = np.full(len(r), 0.5); H = 800
    for _ in range(1000): x = step(x)
    c = np.zeros((H, len(r)))
    for _ in range(1200):
        x = step(x); i = np.clip(((1 - x) * H).astype(int), 0, H - 1); np.add.at(c, (i, np.arange(len(r))), 1)
    g = np.clip((c / 1200 * H / 6) ** 0.5, 0, 1); l = np.where(g > 0.95, g, 0)
    for s in (1, -1): g = np.maximum(g, np.roll(l, s, axis=0))
    return g
a, b = C[Q.index((1, 1))], C[Q.index((2, 1))]
picture("l22_beyond_raw", draw(lambda x: np.clip(a * r * x + b * r * x * x, 0, 1)))
table("l22_seen", r=X[:, 1], x=X[:, 0])

snippet("find_the_pond", '''
import numpy as np

rng = np.random.default_rng(4)
x = [0.3]
for year in range(200):
    x.append(3.9 * x[-1] * (1 - x[-1]))
x = np.array(x) + 0.005 * rng.standard_normal(201)       # a slightly noisy record

now, after = x[:-1], x[1:]
words = {"1": now ** 0, "x": now, "x^2": now ** 2, "x^3": now ** 3, "x^4": now ** 4}
kept = list(words)
while True:
    A = np.column_stack([words[w] for w in kept])
    size = np.sqrt((A * A).mean(axis=0))
    c = np.linalg.lstsq(A / size, after, rcond=None)[0]     # effect of each term
    print("  ".join(f"{v / s:+.2f} {w}" for v, s, w in zip(c, size, kept)))
    if abs(c).min() > 0.3:
        break
    kept.pop(int(abs(c).argmin()))                          # drop the least and refit
''')
num.write()
