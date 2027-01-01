"""Lesson 14. How far ahead? Ensembles, error growth and wrong models for Lorenz's equations."""
import numpy as np
from dsutil import Numbers, lorenz, pieces, rk4_step, snippet, table

num = Numbers("l14")
rng = np.random.default_rng(1401)
H = 0.01


def ahead(u, n, r=28.0, keep=None):
    """n steps ahead; returns every state (or every keep-th) along axis 0."""
    f = lambda v: lorenz(v, r=r)
    out = [u]
    for i in range(1, n + 1):
        u = rk4_step(f, u, H)
        if keep is None or i % keep == 0:
            out.append(u)
    return np.array(out)


def attractor(M):
    u = rng.normal(0, 5, (3, M)) + np.array([[0], [0], [25]])
    return ahead(u, 4000, keep=4000)[-1]


A = attractor(4000)
mean, sd = A.mean(axis=1, keepdims=True), A.std(axis=1, keepdims=True)
num.set("sdx", sd[0, 0], ".2f"); num.set("sdy", sd[1, 0], ".2f"); num.set("sdz", sd[2, 0], ".2f")
norm = lambda a, b: np.sqrt((((a - b) / sd[..., :]) ** 2).mean(axis=-2))     # 1 = as wrong as one spread

# ---- 1. error growth from three starting errors, and from a wrong model
M = 2000
u = attractor(M)
T = 1500
truth = ahead(u, T, keep=5)
t = 0.05 * np.arange(len(truth))
cols, valid = {}, {}
def first(e, a=0.4):
    hit = e > a
    return np.where(hit.any(axis=0), 0.05 * hit.argmax(axis=0), 0.05 * (len(e) - 1))
for tag, e0, r in (("e1", 1e-1, 28.0), ("e2", 1e-2, 28.0), ("e3", 1e-3, 28.0), ("mod", 0.0, 28.1), ("mod1", 0.0, 29.0), ("both", 1e-3, 28.1)):
    g = ahead(u + e0 * sd * rng.standard_normal(u.shape), T, r=r, keep=5)
    e = norm(g, truth)
    cols[tag] = np.median(e, axis=1)
    if tag == "e1": late = np.sqrt((e[-60:] ** 2).mean())                 # root mean square once all contact is lost
    valid[tag] = first(e)
    num.set(f"vt.{tag}", np.median(valid[tag]), ".1f")
    num.set(f"vt.{tag}lo", np.quantile(valid[tag], 0.1), ".1f")
    num.set(f"vt.{tag}hi", np.quantile(valid[tag], 0.9), ".1f")
table("l14_growth", t=t, **cols)
num.set("sat", late, ".2f")
lam = 0.906
num.set("lyap.e3", np.median(valid["e3"]) * lam, ".1f")
num.set("gain", np.median(valid["e3"]) - np.median(valid["e2"]), ".1f")
num.set("gainth", np.log(10) / lam, ".1f")

# ---- 2. ensembles: two starts, one easy and one hard
K = 60
C = attractor(400)
spread = []
for j in range(400):
    e = C[:, j : j + 1] + 0.02 * sd * rng.standard_normal((3, 200))
    spread.append(ahead(e, 300, keep=300)[-1][0].std())
order = np.argsort(spread)
easy, hard = order[8], order[-9]
for tag, j in (("easy", easy), ("hard", hard)):
    e = C[:, j : j + 1] + 0.02 * sd * rng.standard_normal((3, K))
    g = ahead(e, 600, keep=4)
    tr = ahead(C[:, j : j + 1], 600, keep=4)
    pieces(f"l14_{tag}", [(0.04 * np.arange(151), g[:, 0, k]) for k in range(K)])
    table(f"l14_{tag}t", x=0.04 * np.arange(151), y=tr[:, 0, 0])
    num.set(f"sp.{tag}", spread[j], ".1f")

# ---- 3. are the odds honest? 80 per cent ranges of 40-member ensembles, 1000 forecasts
F, K = 1000, 40
u = attractor(F)
obs = u + 0.05 * sd * rng.standard_normal(u.shape)                   # what the instruments say
truth = ahead(u, 800, keep=100)
ranks = {}
for tag, es, r in (("good", 0.05, 28.0), ("tight", 0.01, 28.0), ("wrong", 0.05, 30.0)):
    e = obs[:, :, None] + es * sd[:, :, None] * rng.standard_normal((3, F, K))
    g = ahead(e.reshape(3, -1), 800, r=r, keep=100).reshape(9, 3, F, K)
    for k, name in ((1, "1"), (2, "2"), (4, "4"), (8, "8")):
        lo, hi = np.quantile(g[k, 0], [0.1, 0.9], axis=1)
        inside = (truth[k, 0] >= lo) & (truth[k, 0] <= hi)
        num.set(f"cov.{tag}{name}", 100 * inside.mean(), ".0f")
        if tag == "good":
            num.set(f"wid.{name}", (hi - lo).mean(), ".1f")
        rank = (g[k, 0] < truth[k, 0][:, None]).sum(axis=1)         # how many members lie below the truth: 0 to K
        if name == "2":
            ranks[tag] = rank
        for part in (0.5, 0.95):                                    # the narrower and the wider range
            l2, h2 = np.quantile(g[k, 0], [0.5 - part / 2, 0.5 + part / 2], axis=1)
            num.set(f"cov{100 * part:.0f}.{tag}{name}", 100 * np.mean((truth[k, 0] >= l2) & (truth[k, 0] <= h2)), ".0f")
for part, key in ((0.8, "cov.exp"), (0.5, "cov50.exp"), (0.95, "cov95.exp")):
    num.set(key, 100 * part * (K - 1) / (K + 1), ".0f")
# rank histogram: the 41 places that the truth can have among the ordered members, in ten groups
part = np.array_split(np.arange(K + 1), 10)
for q in ("good", "tight", "wrong"):
    h = np.array([np.isin(ranks[q], c).mean() / (len(c) / (K + 1)) for c in part])
    table(f"l14_rank_{q}", r=np.append([c[0] for c in part], K + 1), h=np.append(h, h[-1]))
for q in ("good", "tight", "wrong"):
    num.set(f"rank.{q}", 100 * np.mean((ranks[q] == 0) | (ranks[q] == K)), ".0f")
num.set("rank.exp", 100 * 2 / (K + 1), ".0f")
num.set("wid.clim", np.subtract(*np.quantile(A[0], [0.9, 0.1])), ".1f")
# spread and error go together: split the good ensembles by spread at lead 3
e = obs[:, :, None] + 0.05 * sd[:, :, None] * rng.standard_normal((3, F, K))
g = ahead(e.reshape(3, -1), 300, keep=300)[-1].reshape(3, F, K)
tr = ahead(u, 300, keep=300)[-1]
s = g[0].std(axis=1)
err = np.abs(g[0].mean(axis=1) - tr[0])
q = np.argsort(s)
num.set("split.lo", np.sqrt((err[q[: F // 4]] ** 2).mean()), ".1f")
num.set("split.hi", np.sqrt((err[q[-F // 4 :]] ** 2).mean()), ".1f")

# ---- 4. what remains when the forecast is gone: share of time with x > 0 in runs of 100 units
v, pos = attractor(1000), np.zeros(1000)
for i in range(10000):
    v = rk4_step(lorenz, v, H)
    pos += v[0] > 0
num.set("clim.pos", 100 * (pos / 10000).mean(), ".1f")
num.set("clim.sd", 100 * (pos / 10000).std(ddof=1), ".1f")

# ---- 5. Project 14.P: ensembles for the pond at r = 3.9
pond = lambda x, r: r * x * (1 - x)
prng = np.random.default_rng(1402)
F, K = 1000, 50
x = prng.uniform(0.2, 0.9, F)
for _ in range(500):
    x = pond(x, 3.9)
long = prng.uniform(0.2, 0.9, 200000)
for _ in range(200):
    long = pond(long, 3.9)
full = np.subtract(*np.quantile(long, [0.9, 0.1]))
obs = x + 0.01 * prng.standard_normal(F)
def possible(obs, shape):
    """States that a reading allows: normal about the reading, and drawn again if outside the pond's range."""
    e = obs + 0.01 * prng.standard_normal(shape)
    while (out := (e < 0) | (e > 1)).any():
        e[out] = (np.broadcast_to(obs, shape) + 0.01 * prng.standard_normal(shape))[out]
    return e
free = obs[:, None] + 0.01 * np.random.default_rng(1403).standard_normal((F, K))       # what happens without that care
num.set("proj.over", 100 * np.mean((free > 1).any(axis=1)), ".1f")
for tag, r in (("ok", 3.9), ("bad", 3.85)):
    e = possible(obs[:, None], (F, K))
    y, cov, wid = x.copy(), [], []
    for n in range(15):
        e, y = pond(e, r), pond(y, 3.9)
        lo, hi = np.quantile(e, [0.1, 0.9], axis=1)
        cov.append(100 * np.mean((y >= lo) & (y <= hi))); wid.append((hi - lo).mean())
    if tag == "ok":
        num.set("proj.covlo", min(cov), ".0f"); num.set("proj.covhi", max(cov), ".0f")
        num.set("proj.lead", int(np.argmax(np.array(wid) > 0.9 * full)) + 1, "d")
    else:
        num.set("proj.bad1", cov[0], ".0f"); num.set("proj.bad3", cov[2], ".0f")
    if tag == "ok":
        num.set("proj.exp", 80 * (K - 1) / (K + 1), ".0f")
    print(tag, np.round(cov).astype(int), np.round(np.array(wid) / full, 2))

snippet("ensemble", '''
import numpy as np

def rates(u):
    x, y, z = u
    return np.array([10 * (y - x), x * (28 - z) - y, x * y - 8 / 3 * z])

def step(u, h=0.01):
    a = rates(u); b = rates(u + h / 2 * a)
    c = rates(u + h / 2 * b); d = rates(u + h * c)
    return u + h / 6 * (a + 2 * b + 2 * c + d)

rng = np.random.default_rng(3)
measured = np.array([[2.0], [3.0], [20.0]])
crowd = measured + 0.2 * rng.standard_normal((3, 1000))   # a thousand presents
for i in range(1, 1201):
    crowd = step(crowd)
    if i % 200 == 0:
        x = crowd[0]
        print(f"t={i / 100:4.0f}  middle 80%: {np.quantile(x, 0.1):6.1f} to "
              f"{np.quantile(x, 0.9):5.1f}   chance of x>0: {np.mean(x > 0):.2f}")
''')
num.write()
