"""Lesson 13. Strange shapes: Cantor's set, Henon's map, dimensions, and a tangled border."""
import numpy as np
from dsutil import Numbers, colour_picture, grouped, lorenz, picture, rk4, snippet, table

num = Numbers("l13")
rng = np.random.default_rng(1301)

# ---- 1. Henon's map
def henon(n, x=0.1, y=0.1, skip=1000):
    out = np.empty((n, 2))
    for i in range(-skip, n):
        x, y = 1 - 1.4 * x * x + y, 0.3 * x
        if i >= 0:
            out[i] = x, y
    return out
H = henon(4_000_000)
def dots(name, box, n, w=900, h=800):
    """A picture of the points of the attractor that fall in a box."""
    x0, x1, y0, y1 = box
    m = (H[:, 0] > x0) & (H[:, 0] < x1) & (H[:, 1] > y0) & (H[:, 1] < y1)
    P = H[m][:n]
    g = np.zeros((h, w))
    i = ((y1 - P[:, 1]) / (y1 - y0) * h).astype(int); j = ((P[:, 0] - x0) / (x1 - x0) * w).astype(int)
    for a in (0, 1):
        for b in (0, 1):
            g[np.minimum(i + a, h - 1), np.minimum(j + b, w - 1)] = 1
    picture(name, g)
    print(name, len(P))
dots("l13_h0_raw", (-1.4, 1.4, -0.42, 0.42), 60000)
dots("l13_h1_raw", (0.55, 0.71, 0.15, 0.21), 60000)
dots("l13_h2_raw", (0.622, 0.64, 0.185, 0.191), 60000)
# exponents of Henon
v, L, x, y = np.array([1.0, 0.0]), [], 0.1, 0.1
for i in range(400_000):
    v = np.array([-2.8 * x * v[0] + v[1], 0.3 * v[0]])
    g = np.hypot(*v); v /= g
    L.append(np.log(g))
    x, y = 1 - 1.4 * x * x + y, 0.3 * x
L = np.array(L[1000:])
l1 = L.mean()
num.set("hen.l1", l1, ".3f"); num.set("hen.l2", np.log(0.3) - l1, ".3f")
num.set("hen.ky", 1 + l1 / abs(np.log(0.3) - l1), ".3f")

# ---- 2. box counting
def boxes(P, k):
    q = np.floor((P - P.min(axis=0)) / (P.max(axis=0) - P.min(axis=0)).max() * 2**k).astype(np.int64)
    return len(np.unique(q[:, 0] * (1 << 32) + q[:, 1]))
ks = np.arange(1, 11)
nb = np.array([boxes(H, k) for k in ks])
for k in (2, 4, 6, 8, 10):
    num.set(f"box.{k}", grouped(nb[k - 1]))
num.set("box.dim", np.polyfit(ks[3:9], np.log2(nb[3:9]), 1)[0], ".2f")

# ---- 3. correlation dimension
def corr_sum(P, r, pairs=4_000_000, gap=50):
    n = len(P)
    i = rng.integers(0, n, pairs); j = rng.integers(0, n, pairs)
    ok = np.abs(i - j) > gap
    d = np.sqrt(((P[i[ok]] - P[j[ok]]) ** 2).sum(axis=1))
    d.sort()
    return np.searchsorted(d, r) / len(d)
t = rng.random(200_000)
sets = {"line": np.column_stack([t, 0.4 * t]), "square": rng.random((200_000, 2)), "henon": H[:200_000]}
U = rk4(lorenz, [1.0, 1.0, 20.0], 0.01, 2_050_000, 10)[5000:]
sets["lorenz"] = U
cols = {}
r = np.logspace(-2.6, 0, 27)
for k, P in sets.items():
    P = (P - P.mean(axis=0)) / np.sqrt(P.var(axis=0).sum())
    C = corr_sum(P, r)
    cols[k] = np.log10(np.maximum(C, 1e-9))
    m = (r > 10**-2.05) & (r < 10**-0.95)
    num.set(f"cd.{k}", np.polyfit(np.log10(r[m]), cols[k][m], 1)[0], ".2f")
table("l13_corr", r=np.log10(r), **cols)
num.set("lor.ky", 2 + (0.906 - 0.0) / 14.572, ".2f")

# ---- 4. Newton's method for z^3 = 1: whose basin?
def newton_basin(z, n=60):
    for _ in range(n):
        z = z - (z**3 - 1) / (3 * z**2)
    roots = np.exp(2j * np.pi * np.arange(3) / 3)
    return np.argmin(np.abs(z[..., None] - roots), axis=-1)
def grid(x0, x1, y0, y1, n):
    X, Y = np.meshgrid(np.linspace(x0, x1, n) + 1.3e-7, np.linspace(y1, y0, n) + 1.1e-7)
    return newton_basin(X + 1j * Y)
with np.errstate(all="ignore"):
    picture("l13_newton_raw", grid(-1.5, 1.5, -1.5, 1.5, 1000) * 0.42)
    picture("l13_newtonz_raw", grid(-0.90, -0.70, -0.10, 0.10, 1000) * 0.42)
    z = rng.uniform(-1.5, 1.5, 400_000) + 1j * rng.uniform(-1.5, 1.5, 400_000)
    home = newton_basin(z)
    es = [1e-1, 1e-2, 1e-3, 1e-4]
    fr = []
    for e in es:
        other = newton_basin(z + e * np.exp(2j * np.pi * rng.random(len(z))))
        fr.append(np.mean(other != home))
for e, f in zip((1, 2, 3, 4), fr):
    num.set(f"unc.{e}", 100 * f, ".1f" if f > 0.01 else ".2f")
a = np.polyfit(np.log10(es[1:]), np.log10(fr[1:]), 1)[0]
num.set("unc.alpha", a, ".2f"); num.set("unc.dim", 2 - a, ".2f"); num.set("unc.fac", 10**a, ".1f")

# ---- 5. the struck rotor of the cover and the title page: which kind of motion?
# A rod on a pivot with a little friction is struck at regular intervals, always from the same direction.
# x is its angle at a blow and v the angle turned since the blow before:  v' = KEEP v - BLOW sin x,  x' = x + v'.
KEEP, BLOW, BLOWS, LONGEST, CLOSE = 0.95, 2.5, 4000, 12, 1e-6
def rotor(x, v):
    """For each start: the period of the settled motion, in blows, and the whole turns made in one period.
    Period 0 means that no rhythm of up to LONGEST blows was found after BLOWS blows."""
    x = np.array(x, dtype=float); v = np.array(v, dtype=float)
    hx, hv = [], []
    for n in range(BLOWS + 1):
        if n >= BLOWS - 2 * LONGEST:
            hx.append(x.copy()); hv.append(v.copy())
        if n == BLOWS:
            break
        v = KEEP * v - BLOW * np.sin(x)
        x = x + v
    X, V = np.array(hx), np.array(hv)
    period = np.zeros(x.size, dtype=int); turns = np.zeros(x.size, dtype=int)
    for p in range(1, LONGEST + 1):                 # the shortest p after which the motion repeats, twice running
        dx = X[-1] - X[-1 - p]; t = np.round(dx / (2 * np.pi))
        ok = (period == 0) & (np.abs(dx - 2 * np.pi * t) < CLOSE) & (np.abs(V[-1] - V[-1 - p]) < CLOSE) \
             & (np.abs(X[-1 - p] - X[-1 - 2 * p] - 2 * np.pi * t) < CLOSE)
        period[ok] = p; turns[ok] = t[ok].astype(int)
    return period, turns
def colour(period, turns):
    """0 at rest, 1 rocking, 2 and 3 once round between blows (the two directions), 4 and 5 round in a rhythm of
    several blows, 6 and 7 twice round or more between blows, 8 no rhythm found."""
    k = np.full(period.shape, 8)
    k[(period == 1) & (turns == 0)] = 0; k[(period >= 2) & (turns == 0)] = 1
    k[(period == 1) & (turns == 1)] = 2; k[(period == 1) & (turns == -1)] = 3
    k[(period >= 2) & (turns > 0)] = 4; k[(period >= 2) & (turns < 0)] = 5
    k[(period == 1) & (turns >= 2)] = 6; k[(period == 1) & (turns <= -2)] = 7
    return k
# the window of the picture, as on the cover: a little more than one turn of the angle, speeds up to about 3.6 pi
HALF_X, HALF_V = 3.95 / 6.4 * 2 * np.pi, 2.83 / 2.62 * 3.3 * np.pi
num.set("rotor.keep", KEEP, ".2f"); num.set("rotor.blow", BLOW, ".1f")
rng2 = np.random.default_rng(1302)
n = 200_000
x0, v0 = rng2.uniform(-HALF_X, HALF_X, n), rng2.uniform(-HALF_V, HALF_V, n)
home = rotor(x0, v0)
k = colour(*home)
num.set("rotor.n", grouped(n))
num.set("rotor.rest", 100 * np.mean(k == 0), ".0f"); num.set("rotor.rock", 100 * np.mean(k == 1), ".0f")
num.set("rotor.once", 100 * np.mean((k == 2) | (k == 3)), ".0f"); num.set("rotor.rhythm", 100 * np.mean((k == 4) | (k == 5)), ".0f")
twice = (home[0] == 1) & (np.abs(home[1]) == 2)
num.set("rotor.twice", 100 * np.mean(twice), ".0f")
print("rotor: rhythms of %s blows; %.3f%% of the starts end in none of the five kinds of motion named in the text"
      % (sorted(set(home[0][(k == 1) | (k == 4) | (k == 5)].tolist())), 100 * np.mean((k >= 6) & ~twice)))
fr = []
for e in es:
    a = rng2.uniform(0, 2 * np.pi, n)
    other = rotor(x0 + e * np.cos(a), v0 + e * np.sin(a))
    fr.append(np.mean((other[0] != home[0]) | (other[1] != home[1])))
for e, f in zip((1, 2, 3, 4), fr):
    num.set(f"rotor.unc.{e}", 100 * f, ".1f")
a = np.polyfit(np.log10(es[1:]), np.log10(fr[1:]), 1)[0]
num.set("rotor.alpha", a, ".3f"); num.set("rotor.dim", 2 - a, ".2f"); num.set("rotor.saved", 100 * (1 - fr[3] / fr[0]), ".0f")
num.set("rotor.halve", np.log10(2) / a, ".0f")              # the power of ten by which the error must shrink to halve the doubt
# the picture on the title page: every dot a start, coloured by its end, and thinned out towards the edges
w, h = 1140, 817
X, Y = np.meshgrid((np.arange(w) + 0.5) / w, (np.arange(h) + 0.5) / h)
k = np.empty(w * h, dtype=int)
xs, vs = ((2 * X - 1) * HALF_X).ravel(), ((1 - 2 * Y) * HALF_V).ravel()
for i in range(0, w * h, 250_000):
    k[i:i + 250_000] = colour(*rotor(xs[i:i + 250_000], vs[i:i + 250_000]))
ramp = lambda t: np.clip(t, 0, 1) ** 2 * (3 - 2 * np.clip(t, 0, 1))
keep = ramp(X / 0.108) * ramp((1 - X) / 0.108) * ramp(Y / 0.106) * ramp((1 - Y) / 0.106)
k = np.where(rng2.random((h, w)) < keep, k.reshape(h, w), 9)               # 9: the paper
colour_picture("l13_rotor_raw", k, [(31, 58, 95), (31, 122, 120), (226, 163, 46), (255, 255, 255), (143, 217, 196), (157, 184, 224),
                                    (201, 119, 44), (120, 146, 180), (122, 128, 136), (255, 255, 255)])

snippet("henon_boxes", '''
from math import floor, log

points, x, y = [], 0.1, 0.1
for n in range(300_000):
    x, y = 1 - 1.4 * x * x + y, 0.3 * x
    if n > 100:
        points.append((x, y))

last = None
for k in range(2, 9):                              # boxes of side 1/4, 1/8, ...
    size = 0.5 ** k
    filled = len({(floor(a / size), floor(b / size)) for a, b in points})
    slope = "" if last is None else f"{log(filled / last) / log(2):.2f}"
    print(f"1/{2 ** k:<4d} {filled:6d}  {slope}")
    last = filled
''')
num.write()
