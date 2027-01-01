"""Lesson 4. Tipping points: a harvested stock, a switch with memory, and warnings of a tip."""
import numpy as np
from dsutil import Numbers, table, wilson

num = Numbers("l04")

# ---- 1. Harvesting: dx/dt = x(1 - x) - h
g = np.linspace(0, 1, 101)
table("l04_rate", x=g, a=g * (1 - g) - 0.1, b=g * (1 - g) - 0.25, c=g * (1 - g) - 0.3)
h = np.linspace(0, 0.25, 101)
table("l04_branch", h=h, up=0.5 + np.sqrt(0.25 - h), lo=0.5 - np.sqrt(0.25 - h))
for hh in (0.16, 0.24):
    num.set(f"up.{int(100 * hh)}", 0.5 + np.sqrt(0.25 - hh), ".2f")
    num.set(f"lo.{int(100 * hh)}", 0.5 - np.sqrt(0.25 - hh), ".2f")


def crash(h, x0=0.75, dt=1e-3):
    """Time for the stock to fall from x0 to nothing, by small Runge-Kutta steps."""
    f = lambda x: x * (1 - x) - h
    x, t, xs = x0, 0.0, [x0]
    while x > 0:
        a = f(x); b = f(x + dt * a / 2); c = f(x + dt * b / 2); d = f(x + dt * c)
        x += dt * (a + 2 * b + 2 * c + d) / 6
        t += dt
        xs.append(x)
    return t, np.array(xs)


for hh, tag in ((0.26, "26"), (0.251, "251"), (0.2501, "2501")):
    T, xs = crash(hh)
    mu = hh - 0.25
    ex = (np.arctan(0.25 / np.sqrt(mu)) + np.arctan(0.5 / np.sqrt(mu))) / np.sqrt(mu)
    num.set(f"T.{tag}", T, ".1f")
    num.set(f"Tex.{tag}", ex, ".1f")
    num.set(f"Tpi.{tag}", np.pi / np.sqrt(mu), ".1f")
    if tag in ("26", "251"):
        k = max(1, len(xs) // 300)
        table(f"l04_crash_{tag}", t=1e-3 * np.arange(len(xs))[::k], x=xs[::k])

# ---- 2. A switch with memory: dx/dt = c + x - x^3
x = np.linspace(-1.6, 1.6, 321)
c = x**3 - x
e = 1 / np.sqrt(3)
for tag, m in (("lo", x <= -e), ("mid", (x > -e) & (x < e)), ("hi", x >= e)):
    table(f"l04_fold_{tag}", c=c[m], x=x[m])
num.set("fold.c", 2 / (3 * np.sqrt(3)), ".4f")
num.set("fold.x", e, ".4f")
# slow sweep up and down
dt, n = 0.01, 60000
for tag, c0, c1, x0 in (("up", -0.8, 0.8, -1.4), ("dn", 0.8, -0.8, 1.4)):
    cs = np.linspace(c0, c1, n)
    xx = np.empty(n)
    u = x0
    for i in range(n):
        u += dt * (cs[i] + u - u**3)
        xx[i] = u
    jump = cs[np.argmax(xx > 0)] if tag == "up" else cs[np.argmax(xx < 0)]
    num.set(f"sweep.{tag}", jump, ".2f")
    table(f"l04_sweep_{tag}", c=cs[::300], x=xx[::300])

# ---- 3. Warnings: the harvest is raised slowly in some runs and held in others.
rng = np.random.default_rng(401)
dt, per = 0.05, 20                       # one reading each unit of time
years, runs, sigma = 400, 1000, 0.01


def stock(h_of_year, runs):
    x = np.full(runs, 0.5 + np.sqrt(0.25 - h_of_year[0]))
    out = np.empty((len(h_of_year), runs))
    for y, hh in enumerate(h_of_year):
        for _ in range(per):
            x = x + dt * (x * (1 - x) - hh) + sigma * np.sqrt(dt) * rng.standard_normal(runs)
            x = np.maximum(x, 0.0)
        out[y] = x
    return out


ramp = np.linspace(0.10, 0.25, years)     # reaches the tipping point at the end
rising = stock(ramp, runs)
steady = stock(np.full(years, 0.10), runs)


def indicators(s, window=100, smooth=40):
    """Variance and lag-one correlation in a moving window, after removing a moving average."""
    k = np.ones(smooth) / smooth
    trend = np.convolve(np.pad(s, (smooth // 2, smooth - smooth // 2 - 1), "edge"), k, "valid")
    d = s - trend
    v, a = [], []
    for i in range(window, len(s) + 1, 10):
        w = d[i - window : i]
        w = w - w.mean()
        v.append(np.mean(w * w))
        a.append(np.sum(w[1:] * w[:-1]) / np.sum(w * w))
    return np.array(v), np.array(a)


def kendall(y):
    """Share of pairs that rise minus share that fall."""
    d = np.sign(y[None, :] - y[:, None])
    iu = np.triu_indices(len(y), 1)
    return d[iu].mean()


stop = 380                               # readings up to a little before the end
res = {}
for tag, S in (("rise", rising), ("flat", steady)):
    K = []
    for j in range(runs):
        v, a = indicators(S[:stop, j])
        K.append((kendall(v), kendall(a)))
    res[tag] = np.array(K)
num.set("warn.alive", int(np.sum(rising[stop - 1] > 0.3)), "d")
for i, nm in enumerate(("var", "cor")):
    cut = 0.5
    for tag in ("rise", "flat"):
        k = int(np.sum(res[tag][:, i] > cut))
        lo, hi = wilson(k, runs)
        num.set(f"warn.{nm}.{tag}", 100 * k / runs, ".0f")
        num.set(f"warn.{nm}.{tag}.lo", 100 * lo, ".0f")
        num.set(f"warn.{nm}.{tag}.hi", 100 * hi, ".0f")
    cut95 = np.quantile(res["flat"][:, i], 0.95)
    k = int(np.sum(res["rise"][:, i] > cut95))
    num.set(f"warn.{nm}.cut95", cut95, ".2f")
    num.set(f"warn.{nm}.hit95", 100 * k / runs, ".0f")
v, a = indicators(rising[:stop, 3])
table("l04_warn_s", y=np.arange(years), up=rising[:, 3], h=ramp, eq=0.5 + np.sqrt(np.maximum(0.25 - ramp, 0)))
table("l04_warn_i", y=np.arange(100, stop + 1, 10), v=1e4 * v, a=a)
num.set("rate.start", 2 * np.sqrt(0.15), ".2f")
num.set("rate.stop", 2 * np.sqrt(0.25 - ramp[stop - 1]), ".2f")
num.set("warn.hstop", ramp[stop - 1], ".3f")
num.write()
