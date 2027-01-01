"""Lesson 11. The statistics of chaos: histograms, crowds of orbits, time averages and correlations."""
import numpy as np
from dsutil import Numbers, grouped, hist_steps, pond, snippet, table

num = Numbers("l11")
rng = np.random.default_rng(1101)
dens = lambda x: 1 / (np.pi * np.sqrt(x * (1 - x)))


def run(r, x, n, skip=1000):
    out = np.empty(n)
    for _ in range(skip):
        x = pond(x, r)
    for i in range(n):
        out[i] = x
        x = pond(x, r)
    return out


# ---- 1. histograms
N = 1_000_000
a = run(4.0, 0.123, N)
b = run(3.9, 0.123, N)
hist_steps("l11_h4", a, 100, 0, 1)
hist_steps("l11_h39", b, 200, 0, 1)
g = 0.5 * (1 - np.cos(np.linspace(0.06, np.pi - 0.06, 201)))
table("l11_dens", x=g, y=dens(g))
num.set("N", grouped(N))
num.set("mean4", a.mean(), ".4f"); num.set("var4", a.var(), ".4f")
num.set("mean39", b.mean(), ".4f"); num.set("var39", b.var(), ".4f")
num.set("below01", 100 * np.mean(a < 0.1), ".1f")
num.set("below01ex", 100 * 2 / np.pi * np.arcsin(np.sqrt(0.1)), ".1f")

# ---- 2. a crowd that starts in a narrow range (r = 4)
x = 0.2 + 0.05 * rng.random(400000)
for n in range(0, 9):
    if n in (0, 1, 2, 3, 5, 8):
        hist_steps(f"l11_push{n}", x, 80, 0, 1)
        num.set(f"push.m{n}", x.mean(), ".3f")
    x = pond(x, 4.0)

# ---- 3. time averages from many starts, and one that fails
starts = rng.random(1000)
x = starts.copy()
sums, marks = np.zeros(1000), {}
for n in range(1, 10001):
    sums += x
    x = pond(x, 4.0)
    if n in (100, 1000, 10000):
        marks[n] = (sums / n).std(ddof=1)
        num.set(f"sd.{n}", marks[n], ".4f")
        num.set(f"th.{n}", np.sqrt(0.125 / n), ".4f")
x = 0.75
for _ in range(1000):
    x = pond(x, 4.0)
num.set("stuck", x, ".2f")

# ---- 4. correlations
def corr(s, k):
    return np.corrcoef(s[:-k], s[k:])[0, 1]
for k in (1, 2, 3):
    num.set(f"c4.{k}", corr(a, k), ".4f")
    num.set(f"c39.{k}", corr(b, k), ".3f")
num.set("par", np.corrcoef(a[:-1] * (1 - a[:-1]), a[1:])[0, 1], ".4f")
sub = a[:1500]
table("l11_lag", x=sub[:-1], y=sub[1:])
u = rng.permutation(sub)
table("l11_lag_shuf", x=u[:-1], y=u[1:])

# ---- 5. two attractors: x -> 2.5 x - x^3
def cubic(x, n, skip=1000):
    s = 0.0
    for i in range(skip + n):
        if i >= skip:
            s += x
        x = 2.5 * x - x**3
    return s / n
num.set("cub.p", cubic(0.5, 200000), ".3f")
num.set("cub.m", cubic(-0.5, 200000), ".3f")

# ---- 6. the exponent as a space average
t = (np.arange(2_000_000) + 0.5) / 2_000_000
xx = np.sin(0.5 * np.pi * t) ** 2
num.set("lam.space", np.mean(np.log(np.abs(4 * (1 - 2 * xx)))), ".4f")
num.set("lam.time", np.mean(np.log(np.abs(4 * (1 - 2 * a)))), ".4f")
num.set("ln2", np.log(2), ".4f")

snippet("time_average", '''
def averages(x, years):
    total = squares = 0.0
    for year in range(years):
        total += x
        squares += x * x
        x = 4 * x * (1 - x)
    mean = total / years
    return mean, squares / years - mean * mean

for start in (0.1234, 0.5678, 0.9876, 0.75):
    mean, variance = averages(start, 100_000)
    print(start, f"mean {mean:.4f}  variance {variance:.4f}")
''')
num.write()
