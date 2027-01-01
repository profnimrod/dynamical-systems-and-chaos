"""Lesson 18. One measurement is enough: delay pictures, their lag and their dimension."""
import csv
import numpy as np
from dsutil import DATA, Numbers, lorenz, rk4, snippet, table
from learn import delays, record, two_rhythms

num = Numbers("l18")
rng = np.random.default_rng(1801)

# ---- 1. a sine wave against itself at three lags
t = 2 * np.pi * np.arange(41) / 40                          # 40 readings in each cycle, as in the listing; lags of 1, 10 and 20
table("l18_sine", a=np.sin(t), b=np.sin(t - 2 * np.pi / 40), c=np.sin(t - 2 * np.pi * 10 / 40), d=np.sin(t - 2 * np.pi * 20 / 40))

# ---- 2. Lorenz from x alone
S = rk4(lorenz, [1.0, 1.0, 20.0], 0.005, 130000, 4)[1000:]                # one reading every 0.02
x, y, z = S.T
L = 6                                                                      # lag of 0.12
table("l18_true", x=x[:2500], y=y[:2500])
table("l18_delay", x=x[L:2500], y=x[: 2500 - L])
r = np.array([np.corrcoef(x[: len(x) - k], x[k:])[0, 1] for k in range(1, 200)])


def mutual(a, b, bins=32):
    """Average mutual information of two series, in bits, from a table of counts."""
    q = lambda v: np.searchsorted(np.quantile(v, np.linspace(0, 1, bins + 1)[1:-1]), v)
    h = np.histogram2d(q(a), q(b), bins=bins, range=((-0.5, bins - 0.5),) * 2)[0] / len(a)
    px, py = h.sum(axis=1, keepdims=True), h.sum(axis=0, keepdims=True)
    m = h > 0
    return float((h[m] * np.log2(h[m] / (px @ py)[m])).sum())


I = np.array([mutual(x[: len(x) - k], x[k:]) for k in range(1, 60)])
k = 1 + int(np.argmax((I[1:-1] < I[:-2]) & (I[1:-1] <= I[2:]))) + 1
num.set("lag.mi", 0.02 * k, ".2f")
num.set("lag.acf", 0.02 * (1 + int(np.argmax(r < 1 / np.e))), ".2f")
table("l18_lag", t=0.02 * np.arange(1, 60), i=I, r=r[:59])


# ---- 3. false neighbours
def false_share(s, lag, dims, limit=15.0, n=3000):
    """Share of nearest neighbours in m dimensions that fly apart when one more delay is added."""
    out, sd = [], s.std()
    for m in dims:
        E = delays(s, m + 1, lag)
        pick = rng.permutation(len(E))[:n]
        lib = rng.permutation(len(E))[:12000]
        bad = used = 0
        for a in pick:
            d = ((E[lib, :m] - E[a, :m]) ** 2).sum(axis=1)
            d[np.abs(lib - a) < 60] = np.inf
            j = lib[int(np.argmin(d))]
            d0 = np.sqrt(((E[j, :m] - E[a, :m]) ** 2).sum())
            extra = abs(E[j, m] - E[a, m])
            used += 1
            bad += extra > limit * max(d0, 1e-12) or np.sqrt(d0**2 + extra**2) > 2 * sd
        out.append(100 * bad / used)
    return np.array(out)


dims = np.arange(1, 7)
clean = false_share(x, L, dims)
noisy = false_share(x + 0.05 * x.std() * rng.standard_normal(len(x)), L, dims)
white = false_share(rng.standard_normal(30000), 1, dims)
table("l18_false", m=dims, clean=clean, noisy=noisy, white=white)
for m in (1, 2, 3, 4):
    num.set(f"fnn.{m}", clean[m - 1], ".1f"); num.set(f"fnn.n{m}", noisy[m - 1], ".1f")


# ---- 4. recovering the hidden variables from the record of x (and failing to, from z)
def recover(source, target, m, lag=L, n=2000, lib=20000, k=4):
    E = delays(source, m, lag)
    T = target[(m - 1) * lag :]
    A, B = E[:lib], T[:lib]
    out = np.empty(n)
    q = lib + 200 + np.arange(n) * 4
    for i, a in enumerate(q):
        d = ((A - E[a]) ** 2).sum(axis=1)
        j = np.argpartition(d, k)[:k]
        out[i] = B[j].mean()
    return out, T[q]


for m in (1, 2, 3, 4):
    for nm, tg in (("y", y), ("z", z)):
        p, tr = recover(x, tg, m)
        num.set(f"rec.{nm}{m}", 100 * np.sqrt(np.mean((p - tr) ** 2)) / tg.std(), ".1f")
p, tr = recover(z, x, 4)
num.set("fromz.x", 100 * np.sqrt(np.mean((p - tr) ** 2)) / x.std(), ".0f")
p, tr = recover(z, np.sign(x), 4)
num.set("fromz.sign", 100 * np.mean((p > 0) == (tr > 0)), ".0f")
p, tr = recover(z, np.abs(x), 4)
num.set("fromz.absx", 100 * np.sqrt(np.mean((p - tr) ** 2)) / np.abs(x).std(), ".0f")
p, tr = recover(x, np.sign(x), 4)

# ---- two rhythms that never repeat: how many readings before the picture has no crossings?
w = two_rhythms(30000, np.random.default_rng(1802))
wf = false_share(w, 3, np.arange(1, 7))
for m in (1, 2, 3, 4):
    num.set(f"two.fnn{m}", wf[m - 1], ".1f")
table("l18_two", a=w[3:1503], b=w[:1500])

# ---- 5. the Sun
rowsun = list(csv.DictReader(open(DATA / "sunspots.csv")))
yr = np.array([int(q["year"]) for q in rowsun]); s = np.array([float(q["number"]) for q in rowsun])
table("l18_sun", y=yr, s=s)
table("l18_sundelay", a=s[3:], b=s[:-3])
c = np.array([np.corrcoef(s[:-k], s[k:])[0, 1] for k in range(1, 40)])
num.set("sun.n", len(s), "d"); num.set("sun.first", int(yr[0]), "d"); num.set("sun.last", int(yr[-1]), "d")
num.set("sun.mean", s.mean(), ".0f"); num.set("sun.sd", s.std(), ".0f"); num.set("sun.max", s.max(), ".0f")
num.set("sun.maxyr", int(yr[s.argmax()]), "d")
num.set("sun.r3", c[2], ".2f"); num.set("sun.r11", c[10], ".2f"); num.set("sun.r5", c[4], ".2f")
# a peak is the highest number within four years on either side of it
up = np.where((s[1:-1] > s[:-2]) & (s[1:-1] >= s[2:]))[0] + 1
pk = [i for i in up if s[i] == s[max(0, i - 4) : i + 5].max()]
gap = np.diff(yr[pk])
num.set("sun.gaplo", int(gap.min()), "d"); num.set("sun.gaphi", int(gap.max()), "d"); num.set("sun.gapmean", gap.mean(), ".1f")
num.set("sun.cycles", len(pk), "d"); num.set("sun.maxima", len(up), "d")

snippet("delay_picture", '''
from math import pi, sin

record = [sin(2 * pi * i / 40) for i in range(400)]        # 40 readings in each cycle

for lag in (1, 10, 20):
    pairs = [(record[i], record[i - lag]) for i in range(lag, 400)]
    widest = max(abs(a - b) for a, b in pairs)
    roundness = max(abs(a * a + b * b - 1) for a, b in pairs)
    print(f"lag {lag:2d}   furthest from the diagonal {widest:.2f}",
          f"  from a circle {roundness:.2f}")
''')
num.write()
