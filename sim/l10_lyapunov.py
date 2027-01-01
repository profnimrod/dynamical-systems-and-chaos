"""Lesson 10. Measuring chaos: Lyapunov exponents of the pond and the prediction horizon."""
import numpy as np
from dsutil import Numbers, batch_se, pond, snippet, table

num = Numbers("l10")
rng = np.random.default_rng(1001)


def logs(r, n, x=0.3, skip=1000):
    """ln|f'(x)| along an orbit."""
    out = np.empty(n)
    for _ in range(skip):
        x = pond(x, r)
    for i in range(n):
        out[i] = np.log(max(abs(r * (1 - 2 * x)), 1e-300))
        x = pond(x, r)
    return out


for tag, r in (("35", 3.5), ("39", 3.9), ("383", 3.83), ("4", 4.0)):
    L = logs(r, 1_000_000)
    num.set(f"lam.{tag}", L.mean(), ".4f")
    num.set(f"se.{tag}", batch_se(L), ".4f")
lam39 = float(num.items["l10.lam.39"])
num.set("fac.39", np.exp(lam39), ".2f")
num.set("bits.39", lam39 / np.log(2), ".2f")
L = logs(3.9, 1000)
for n in (10, 100, 1000):
    num.set(f"run.{n}", L[:n].mean(), ".3f")

# ---- the exponent across r
r = np.linspace(2.8, 4.0, 1501)
x = np.full_like(r, 0.31)
for _ in range(2000):
    x = pond(x, r)
s = np.zeros_like(r)
for _ in range(20000):
    s += np.log(np.maximum(np.abs(r * (1 - 2 * x)), 1e-12))
    x = pond(x, r)
s /= 20000
table("l10_lam", r=r, l=np.maximum(s, -2.2))
rr = np.linspace(3.57, 4.0, 20001)
x = np.full_like(rr, 0.31)
for _ in range(5000):
    x = pond(x, rr)
s = np.zeros_like(rr)
for _ in range(20000):
    s += np.log(np.maximum(np.abs(rr * (1 - 2 * x)), 1e-12))
    x = pond(x, rr)
num.set("share", 100 * np.mean(s > 0), ".0f")

# ---- growth of the gap between pairs of orbits, r = 3.9
M = 2000
x = rng.uniform(0.2, 0.9, M)
for _ in range(500):
    x = pond(x, 3.9)
y = np.clip(x + 1e-10 * rng.choice([-1, 1], M), 0, 1)
G = []
one = []
for n in range(81):
    d = np.maximum(np.abs(x - y), 1e-17)
    G.append(np.log10(d).mean())
    one.append(np.log10(d[0]))
    x, y = pond(x, 3.9), pond(y, 3.9)
G = np.array(G)
n = np.arange(81)
table("l10_growth", n=n, g=G, one=np.array(one), line=-10 + n * lam39 / np.log(10))
k = np.polyfit(n[5:36], G[5:36], 1)[0] * np.log(10)
num.set("growth.fit", k, ".3f")
num.set("growth.sat", G[60:].mean(), ".2f")

# ---- horizons at tolerance 0.1: formula, and the median over many pairs
for p in (3, 6, 9, 12):
    e = 10.0**-p
    num.set(f"hor.f{p}", np.log(0.1 / e) / lam39, ".0f")
    x = rng.uniform(0.2, 0.9, M)
    for _ in range(500):
        x = pond(x, 3.9)
    y = np.clip(x + e * rng.choice([-1, 1], M), 0, 1)
    T = np.full(M, -1)
    for n in range(400):
        hit = (T < 0) & (np.abs(x - y) > 0.1)
        T[hit] = n
        x, y = pond(x, 3.9), pond(y, 3.9)
    num.set(f"hor.m{p}", np.median(T), ".0f")
    num.set(f"hor.lo{p}", np.quantile(T, 0.1), ".0f")
    num.set(f"hor.hi{p}", np.quantile(T, 0.9), ".0f")

snippet("lyapunov_pond", '''
from math import log

def exponent(r, years=100_000):
    x = 0.3
    for year in range(1000):                  # let the orbit settle
        x = r * x * (1 - x)
    total = 0.0
    for year in range(years):
        total += log(abs(r * (1 - 2 * x)))    # log of the stretching at this point
        x = r * x * (1 - x)
    return total / years

for r in (3.2, 3.5, 3.9, 4.0):
    print(r, f"{exponent(r):+.3f}")
''')
num.write()
