"""Lesson 7. Rhythms that keep themselves going: Van der Pol, the Brusselator, and a strobe."""
import numpy as np
from dsutil import Numbers, arrows, pieces, rk4, snippet, table, vdp

num = Numbers("l07")


def period(f, u0, h, n, skip):
    s = rk4(f, u0, h, n)[skip:]
    x = s[:, 0]
    i = np.where((x[:-1] < 0) & (x[1:] >= 0))[0]
    c = i - x[i] / (x[i + 1] - x[i])
    return h * (c[-1] - c[0]) / (len(c) - 1), np.abs(x).max()


# ---- 1. Van der Pol
for tag, mu, h, n in (("01", 0.1, 0.01, 60000), ("1", 1.0, 0.005, 60000), ("5", 5.0, 0.002, 100000), ("20", 20.0, 0.0005, 400000)):
    T, A = period(lambda u: vdp(u, mu), [0.5, 0.0], h, n, n // 3)
    num.set(f"vdp.T{tag}", T, ".2f")
    num.set(f"vdp.A{tag}", A, ".2f")
    num.set(f"vdp.big{tag}", (3 - 2 * np.log(2)) * mu, ".2f")
cur = []
for u0, n in (((0.1, 0.0), 6000), ((-3.0, 3.5), 2500), ((3.2, -2.8), 2500), ((2.8, 3.8), 2500)):
    s = rk4(vdp, u0, 0.005, n, 4)
    cur.append((s[:, 0], s[:, 1]))
pieces("l07_vdp", cur)
arrows("l07_vdp_arr", cur, (0.12, 0.3), 4)
s = rk4(vdp, [0.5, 0], 0.005, 8000)[-1400:]
table("l07_vdp_cycle", x=s[::5, 0], y=s[::5, 1])
for tag, mu, h in (("1", 1.0, 0.005), ("5", 5.0, 0.0025)):
    s = rk4(lambda u: vdp(u, mu), [0.1, 0], h, int(60 / h), int(0.05 / h))
    table(f"l07_vdp_t{tag}", t=0.05 * np.arange(len(s)), x=s[:, 0])

# ---- 2. Brusselator with a = 1: rhythm for b > 1 + a^2 = 2
a = 1.0
for tag, b in (("lo", 1.7), ("hi", 2.4)):
    f = lambda u: np.array([a + u[0] ** 2 * u[1] - (b + 1) * u[0], b * u[0] - u[0] ** 2 * u[1]])
    s = rk4(f, [1.4, 1.6], 0.005, 12000, 20)
    table(f"l07_brus_{tag}", t=0.1 * np.arange(len(s)), x=s[:, 0], y=s[:, 1])
amps, bs = [], np.array([2.01, 2.02, 2.04, 2.06, 2.08, 2.12, 2.16, 2.2])
for b in bs:
    f = lambda u: np.array([a + u[0] ** 2 * u[1] - (b + 1) * u[0], b * u[0] - u[0] ** 2 * u[1]])
    s = rk4(f, [1.0 + 2 * np.sqrt(b - 2), b], 0.02, int(60000 if b < 2.05 else 20000))[-1500:]
    amps.append(0.5 * (s[:, 0].max() - s[:, 0].min()))
amps = np.array(amps)
table("l07_hopf", b=bs, a=amps, m=bs - 2, s=np.sqrt(bs - 2))
sl = np.polyfit(np.log(bs[:5] - 2), np.log(amps[:5]), 1)[0]
num.set("hopf.slope", sl, ".2f")
num.set("hopf.a02", amps[1], ".3f")
num.set("hopf.a08", amps[4], ".3f")
num.set("hopf.ratio", amps[4] / amps[1], ".2f")

# ---- 3. the forced pendulum seen once per period of the force (a map in the plane)
F = lambda c, A, w: (lambda u, t: np.array([u[1], -np.sin(u[0]) - c * u[1] + A * np.cos(w * t)]))
def strobe(A, n, skip, c=0.5, w=2 / 3, m=200):
    f = F(c, A, w); T = 2 * np.pi / w; h = T / m
    u, t, out = np.array([0.2, 0.0]), 0.0, []
    for k in range(n):
        for i in range(m):
            t = i * h
            k1 = f(u, t); k2 = f(u + h / 2 * k1, t + h / 2); k3 = f(u + h / 2 * k2, t + h / 2); k4 = f(u + h * k3, t + h)
            u = u + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        u[0] = (u[0] + np.pi) % (2 * np.pi) - np.pi
        if k >= skip:
            out.append(u.copy())
    return np.array(out)
q = strobe(1.15, 3300, 300)
table("l07_strobe", x=q[:, 0], v=q[:, 1])
num.set("strobe.n", "3\\,000")
p = strobe(0.9, 400, 300)
num.set("strobe.regular", len(np.unique(np.round(p, 5), axis=0)), "d")

# one flash to the next for A = 0.9: the repeating state, and what happens to small errors in it
def flash(u, A=0.9, c=0.5, w=2 / 3, m=400):
    f = F(c, A, w); h = 2 * np.pi / w / m
    for i in range(m):
        t = i * h
        k1 = f(u, t); k2 = f(u + h / 2 * k1, t + h / 2); k3 = f(u + h / 2 * k2, t + h / 2); k4 = f(u + h * k3, t + h)
        u = u + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return u
u, eps = p[-1].copy(), 1e-5
for _ in range(20):                                              # Newton's method for flash(u) = u
    J = np.column_stack([(flash(u + eps * e) - flash(u - eps * e)) / (2 * eps) for e in np.eye(2)])
    u = u - np.linalg.solve(J - np.eye(2), flash(u) - u)
w = np.linalg.eigvals(J)
print("repeating state", u, "multipliers", w)
num.set("strobe.x", u[0], ".2f"); num.set("strobe.v", u[1], ".2f")
num.set("strobe.size", np.abs(w).max(), ".3f"); num.set("strobe.size2", np.abs(w).min(), ".3f")
num.set("strobe.det", np.linalg.det(J), ".4f"); num.set("strobe.detex", np.exp(-0.5 * 3 * np.pi), ".4f")

# ---- two rhythms whose rates are in the ratio 1 : sqrt(2), in turns
q2 = np.sqrt(2)
runs, a, b = [], 0.0, 0.1
while len(runs) < 26:                                            # straight pieces between the edges of the square
    s = min(1 - a, (1 - b) / q2)
    runs.append(((a, a + s), (b, b + q2 * s)))
    a, b = (0.0 if a + s > 1 - 1e-12 else a + s), (0.0 if b + q2 * s > 1 - 1e-12 else b + q2 * s)
pieces("l07_torus", runs)
sec = (0.1 + q2 * np.arange(400)) % 1
for n in (8, 40, 400):
    s = np.sort(sec[:n]); num.set(f"two.gap{n}", np.max(np.diff(np.r_[s, s[0] + 1])), ".3f")
table("l07_section", n=np.arange(1, 61), p=sec[:60])
t = np.linspace(0, 12, 1201)
table("l07_two", t=t, x=np.cos(2 * np.pi * t) + np.cos(2 * np.pi * (q2 * t + 0.1)))

# ---- 4. Project 7.P: knock the rhythm at a peak and watch it recover
def peaks(mu, x, h, n):
    s = rk4(lambda u: vdp(u, mu), [x, 0.0], h, n)
    i = np.where((s[:-1, 1] > 0) & (s[1:, 1] <= 0))[0]
    w = s[i, 1] / (s[i, 1] - s[i + 1, 1])
    return h * (i + w), s[i, 0] + w * (s[i + 1, 0] - s[i, 0])
for tag, mu in (("1", 1.0), ("01", 0.1)):
    A = peaks(mu, 2.0, 0.002, 200000)[1][-1]
    t0, p0 = peaks(mu, A, 0.002, 60000)
    t1, p1 = peaks(mu, A + 0.5, 0.002, 60000)
    e = p1 - A
    if tag == "1":
        num.set("proj.e1", e[0], ".4f")
        num.set("proj.f1", e[0] / 0.5, ".4f")
        sh = t1[-1] - t0[len(t1) - 1]
        num.set("proj.shift", abs(sh), ".2f")
        num.set("proj.dir", "behind" if sh > 0 else "ahead of")
    else:
        for k in range(3):
            num.set(f"proj.s{k + 1}", e[k], ".3f")
        num.set("proj.f01", e[6] / e[5], ".2f")

snippet("vanderpol", '''
def rates(x, v, mu=1.0):
    return v, mu * (1 - x * x) * v - x

for x, v in ((0.01, 0.0), (4.0, 0.0)):       # start almost at rest, and far out
    peaks, h = [], 0.001
    for i in range(60_000):
        a, b = rates(x, v)
        c, d = rates(x + h * a / 2, v + h * b / 2)
        e, f = rates(x + h * c / 2, v + h * d / 2)
        g, k = rates(x + h * e, v + h * f)
        x, was = x + h * (a + 2 * c + 2 * e + g) / 6, v
        v = v + h * (b + 2 * d + 2 * f + k) / 6
        if was > 0 >= v:                     # the speed changes sign at a peak
            peaks.append(x)
    print(" ".join(f"{p:.3f}" for p in peaks[:8]), "... last", f"{peaks[-1]:.3f}")
''')
num.write()
