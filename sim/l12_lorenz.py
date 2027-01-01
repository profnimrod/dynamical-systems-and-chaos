"""Lesson 12. Lorenz's three equations: the butterfly, its exponents, and the map of successive peaks."""
import numpy as np
from dsutil import Numbers, lorenz, rk4, rk4_step, sci, snippet, table

num = Numbers("l12")
rng = np.random.default_rng(1201)
S, R, B = 10.0, 28.0, 8 / 3

# ---- 1. rest points and their stability
c = np.sqrt(B * (R - 1))
num.set("c", c, ".3f")
J = np.array([[-S, S, 0], [1, -1, -c], [c, c, -B]])
w = np.linalg.eigvals(J)
w = w[np.argsort(w.real)]
num.set("fix.re", w[-1].real, ".3f"); num.set("fix.im", abs(w[-1].imag), ".2f"); num.set("fix.neg", w[0].real, ".2f")
num.set("bound", np.sqrt(B / 2) * (S + R), ".1f")            # radius of the ball that every orbit enters
num.set("rH", S * (S + B + 3) / (S - B - 1), ".2f")
num.set("div", -(S + 1 + B), ".2f")
num.set("shrink", sci(np.exp(-(S + 1 + B)), 1))

# ---- 2. one orbit, for the pictures
s = rk4(lorenz, [1.0, 1.0, 1.0], 0.005, 14000, 2)
table("l12_butterfly", x=s[2000:6000, 0], y=s[2000:6000, 1], z=s[2000:6000, 2])
table("l12_time", t=0.01 * np.arange(4001), x=s[2000:6001, 0])
for tag, r in (("05", 0.5), ("10", 10.0)):
    q = rk4(lambda u: lorenz(u, r=r), [3.0, 4.0, 5.0], 0.005, 6000)
    num.set(f"end{tag}", "(" + ",".join(f"{abs(v):.1f}" for v in q[-1]) + ")")

# ---- 3. a crowd on the attractor
M = 400
u = rng.normal(0, 1, (3, M)) * 5 + np.array([[0], [0], [25]])
for _ in range(5000):
    u = rk4_step(lorenz, u, 0.01)

# exponents: three tangent directions carried along and squared up every 10 steps
def tangent(uq):
    v, Q = uq[0], uq[1:]
    x, y, z = v
    dQ = np.empty_like(Q)
    for k in range(3):
        a, b, c_ = Q[k]
        dQ[k] = np.array([S * (b - a), (R - z) * a - b - x * c_, y * a + x * b - B * c_])
    return np.concatenate([lorenz(v)[None], dQ])
Q = np.array([np.tile(e[:, None], M) for e in np.eye(3)], dtype=float)
W = np.concatenate([u[None], Q])
L = np.zeros((3, M))
steps, h, every = 60000, 0.01, 10
for i in range(1, steps + 1):
    W = rk4_step(tangent, W, h)
    if i % every == 0:
        for k in range(3):
            v = W[1 + k]
            for j in range(k):
                v = v - (v * W[1 + j]).sum(axis=0) * W[1 + j]
            n = np.sqrt((v * v).sum(axis=0))
            L[k] += np.log(n)
            W[1 + k] = v / n
    if i == 2000:
        L[:] = 0.0
L /= h * (steps - 2000)
for k in range(3):
    num.set(f"lam{k + 1}", L[k].mean(), ".3f" if k < 2 else ".2f")
    num.set(f"se{k + 1}", L[k].std(ddof=1) / np.sqrt(M), ".4f" if k == 0 else ".3f")
print("sum", L.sum(axis=0).mean())
lam = L[0].mean()
num.set("lyaptime", 1 / lam, ".2f")

# ---- 4. two starts that differ by a little: time until they are 5 apart
for p in (2, 4, 6, 8):
    a = u.copy()
    d = rng.normal(size=(3, M)); d *= 10.0**-p / np.sqrt((d * d).sum(axis=0))
    b, T = a + d, np.full(M, np.nan)
    for i in range(1, 6001):
        a, b = rk4_step(lorenz, a, 0.01), rk4_step(lorenz, b, 0.01)
        far = np.sqrt(((a - b) ** 2).sum(axis=0)) > 5
        T[far & np.isnan(T)] = 0.01 * i
    num.set(f"part{p}", np.nanmedian(T), ".0f")
    num.set(f"partf{p}", np.log(5 / 10.0**-p) / lam, ".0f")
a = rk4(lorenz, s[2000], 0.005, 6000, 2)
b = rk4(lorenz, s[2000] + np.array([1e-5, 0, 0]), 0.005, 6000, 2)
table("l12_part", t=0.01 * np.arange(len(a)), a=a[:, 0], b=b[:, 0])

# ---- 5. two step lengths: the orbits part, the statistics agree
a = rk4(lorenz, [1.0, 1.0, 20.0], 0.01, 4000)
b = rk4(lorenz, [1.0, 1.0, 20.0], 0.005, 8000, 2)
num.set("step.t", 0.01 * np.argmax(np.sqrt(((a - b) ** 2).sum(axis=1)) > 5), ".1f")
for tag, h in (("a", 0.01), ("b", 0.005)):
    v = u.copy()
    sz, sz2, pos = np.zeros(M), np.zeros(M), np.zeros(M)
    n = int(200 / h)
    for i in range(n):
        v = rk4_step(lorenz, v, h)
        sz += v[2]; sz2 += v[2] ** 2; pos += v[0] > 0
    num.set(f"mz.{tag}", (sz / n).mean(), ".3f"); num.set(f"mz.se{tag}", (sz / n).std(ddof=1) / np.sqrt(M), ".3f")
    num.set(f"pos.{tag}", 100 * (pos / n).mean(), ".1f"); num.set(f"pos.se{tag}", 100 * (pos / n).std(ddof=1) / np.sqrt(M), ".1f")
    num.set(f"sd.{tag}", np.sqrt((sz2 / n).mean() - (sz / n).mean() ** 2), ".2f")

# ---- 6. successive peaks of z
z = rk4(lorenz, s[2000], 0.005, 400000)[:, 2]
i = np.where((z[1:-1] > z[:-2]) & (z[1:-1] >= z[2:]))[0] + 1
q = 0.5 * (z[i - 1] - z[i + 1]) / (z[i - 1] - 2 * z[i] + z[i + 1])       # top of the parabola through 3 points
pk = z[i] - 0.25 * (z[i - 1] - z[i + 1]) * q
table("l12_peaks", x=pk[:-1][:2000], y=pk[1:][:2000])
num.set("peaks.n", len(pk), "d")
num.set("peaks.gap", 2000 / len(pk), ".2f")
o = np.argsort(pk[:-1])
xs, ys = pk[:-1][o], pk[1:][o]
sl = []
for k in range(0, len(xs) - 25, 10):
    sl.append(np.polyfit(xs[k : k + 25], ys[k : k + 25], 1)[0])
num.set("peaks.minslope", np.min(np.abs(sl)), ".2f")
num.set("peaks.lam", np.mean(np.log(np.abs(np.interp(pk, xs[12:-13][::10][: len(sl)], sl[: len(xs[12:-13][::10])])))), ".2f")
num.set("peaks.lamt", lam * 2000 / len(pk), ".2f")

snippet("lorenz_run", '''
def rates(x, y, z):
    return 10 * (y - x), x * (28 - z) - y, x * y - 8 / 3 * z

def step(p, h):
    def move(k, s):
        return [a + s * b for a, b in zip(p, k)]
    k1 = rates(*p)
    k2 = rates(*move(k1, h / 2))
    k3 = rates(*move(k2, h / 2))
    k4 = rates(*move(k3, h))
    return [a + h / 6 * (b + 2 * c + 2 * d + e)
            for a, b, c, d, e in zip(p, k1, k2, k3, k4)]

a, b = [1.0, 1.0, 20.0], [1.0, 1.0, 20.000001]
for i in range(3001):
    if i % 500 == 0:
        print(f"t={i / 100:4.0f}   x={a[0]:8.3f}   x={b[0]:8.3f}")
    a, b = step(a, 0.01), step(b, 0.01)
''')
num.write()
