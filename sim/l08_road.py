"""Lesson 8. The road to chaos: period doubling, its universal ratio, and the bifurcation diagram."""
import numpy as np
from dsutil import Numbers, picture, pond, rows, snippet, table

num = Numbers("l08")


def diagram(r0, r1, x0, x1, w, h, skip=1000, keep=1500):
    """Grey picture of where the orbit goes, one column for each r."""
    r = np.linspace(r0, r1, w)
    x = np.full(w, 0.5)
    for _ in range(skip):
        x = pond(x, r)
    count = np.zeros((h, w))
    col = np.arange(w)
    for _ in range(keep):
        x = pond(x, r)
        row = ((x1 - x) / (x1 - x0) * h).astype(int)
        ok = (row >= 0) & (row < h) & (x <= x1)
        np.add.at(count, (row[ok], col[ok]), 1)
    g = np.clip((count / keep * h / 6.0) ** 0.5, 0, 1)
    line = np.where(g > 0.95, g, 0)                          # thicken the lines of short cycles
    for shift in (1, -1, 2, -2):
        g = np.maximum(g, np.roll(line, shift, axis=0) * (h > 900 or abs(shift) < 2))
    return g


picture("l08_bif_raw", diagram(2.8, 4.0, 0.0, 1.0, 1800, 1000))
picture("l08_zoom1_raw", diagram(3.4, 3.6, 0.32, 0.9, 900, 800))
picture("l08_zoom2_raw", diagram(3.54, 3.575, 0.44, 0.56, 900, 800, 4000, 3000))
picture("l08_window_raw", diagram(3.82, 3.87, 0.0, 1.0, 900, 800, 3000, 2500))

# ---- where each doubling happens
f = {"pond": (lambda x, r: r * x * (1 - x), lambda x, r: r * (1 - 2 * x), lambda x, r: x * (1 - x)),
     "sine": (lambda x, r: r * np.sin(np.pi * x), lambda x, r: r * np.pi * np.cos(np.pi * x), lambda x, r: np.sin(np.pi * x))}


def superstable(name, r, p):
    """The r near the guess at which x = 1/2 belongs to a cycle of period p (Newton's method)."""
    g, gx, gr = f[name]
    for _ in range(60):
        x, d = 0.5, 0.0
        for _ in range(p):
            x, d = g(x, r), gx(x, r) * d + gr(x, r)
        step = (x - 0.5) / d
        r -= step
        if abs(step) < 1e-15:
            break
    return r


ratios = {}
for name, start in (("pond", (2.0, 3.24)), ("sine", (0.5, 0.78))):
    R = [superstable(name, start[0], 1), superstable(name, start[1], 2)]
    gap = 4.7 if name == "pond" else 4.4
    for n in range(2, 11):
        R.append(superstable(name, R[-1] + (R[-1] - R[-2]) / gap, 2**n))
        if n >= 2:
            gap = (R[-2] - R[-3]) / (R[-1] - R[-2])
    ratios[name] = [(R[i] - R[i - 1]) / (R[i + 1] - R[i]) for i in range(1, len(R) - 1)]
    print(name, R[:5])
for i in range(7):
    num.set(f"d.pond{i + 1}", ratios["pond"][i], ".4f")
    num.set(f"d.sine{i + 1}", ratios["sine"][i], ".4f")


def cycle_slope(r, x, p):
    """Newton for a point of the cycle of period p near x; returns the point and the product of slopes."""
    for _ in range(80):
        y, s = x, 1.0
        for _ in range(p):
            s *= r * (1 - 2 * y)
            y = pond(y, r)
        step = (y - x) / (s - 1)
        x -= step
        if abs(step) < 1e-14:
            break
    return x, s


birth, Rp = [], [2.0, 1 + np.sqrt(5)]
for n in range(2, 8):
    Rp.append(superstable("pond", Rp[-1] + (Rp[-1] - Rp[-2]) / (4.7 if n > 2 else 4.7), 2**n))
for n in range(0, 7):                            # the cycle of period 2^n loses stability at slope -1
    lo, hi, x = Rp[n], Rp[n + 1], 0.5
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        x0 = 0.5
        for k in range(1, 41):                   # follow the cycle from its superstable value
            x0, s = cycle_slope(Rp[n] + (mid - Rp[n]) * k / 40, x0, 2**n)
        if s > -1:
            lo = mid
        else:
            hi = mid
    birth.append(mid)
for i, r in enumerate(birth):
    num.set(f"r{i + 1}", r, ".5f")
    if i:
        num.set(f"gap{i + 1}", r - birth[i - 1], ".5f")
    if 0 < i < len(birth) - 1:
        num.set(f"q{i + 1}", (r - birth[i - 1]) / (birth[i + 1] - r), ".2f")
num.set("rinf", Rp[-1] + (Rp[-1] - Rp[-2]) / 3.669, ".4f")
num.set("r2exact", 1 + np.sqrt(6), ".5f")
num.set("win3", 1 + np.sqrt(8), ".5f")

# ---- a second road: quiet spells just below the window of period three
rc = 1 + np.sqrt(8)
F3 = lambda x, r: pond(pond(pond(x, r), r), r)
x0, h = 0.514355, 1e-4
for _ in range(50):                                             # where three steps just touch the diagonal: slope 1
    s1 = (F3(x0 + h, rc) - F3(x0 - h, rc)) / (2 * h); s2 = (F3(x0 + h, rc) - 2 * F3(x0, rc) + F3(x0 - h, rc)) / h**2
    x0 -= (s1 - 1) / s2
bend, push = s2 / 2, (F3(x0, rc + h) - F3(x0, rc - h)) / (2 * h)
for tag, mu, n in (("3", 1e-3, 1_000_000), ("4", 1e-4, 1_000_000), ("5", 1e-5, 3_000_000)):
    r, x, X = rc - mu, 0.3, np.empty(n)
    for k in range(n):
        X[k] = x; x = r * x * (1 - x)
    calm = np.abs(X[3:] - X[:-3]) < 0.02                        # nearly the same as three years before
    e = np.flatnonzero(np.diff(np.r_[0, calm.astype(int), 0])); L = (e[1::2] - e[::2]); L = L[L >= 15]
    num.set(f"quiet.mean{tag}", L.mean(), ".0f"); num.set(f"quiet.max{tag}", int(L.max()), "d")
    num.set(f"quiet.est{tag}", 3 * np.pi / np.sqrt(abs(bend * push) * mu), ".0f"); num.set(f"quiet.share{tag}", 100 * L.sum() / n, ".0f")
    if tag == "4":
        table("l08_quiet", n=np.arange(500), x=X[1000:1500])

snippet("doubling_road", '''
def settled(r, n=16):
    x = 0.5
    for year in range(100_000):             # let the orbit settle
        x = r * x * (1 - x)
    seen = []
    for year in range(n):
        x = r * x * (1 - x)
        seen.append(round(x, 6))
    return sorted(set(seen))

for r in (2.9, 3.3, 3.5, 3.55, 3.566, 3.6, 3.83):
    s = settled(r)
    print(r, "period", len(s) if len(s) < 16 else "16 or more, or none")
''')
num.write()
