"""Lesson 17. Falling into step: two clocks, a crowd of clocks, and two chaotic systems."""
import numpy as np
from dsutil import Numbers, grouped, lorenz, rk4_step, sci, snippet, table

num = Numbers("l17")
rng = np.random.default_rng(1701)

# ---- 1. two clocks: d(phi)/dt = D - K sin(phi)
t = np.arange(0, 40.001, 0.02)
def phase(D, K, phi=1.0):
    out = [phi]
    f = lambda p: D - K * np.sin(p)
    for _ in t[1:]:
        phi = rk4_step(f, phi, 0.02)
        out.append(phi)
    return np.array(out)
cols = {tag: phase(D, 1.0) / (2 * np.pi) for tag, D in (("a", 0.8), ("b", 1.05), ("c", 1.5))}
table("l17_adler", t=t[::5], **{k: v[::5] for k, v in cols.items()})
num.set("lock.phi", np.degrees(np.arcsin(0.8)), ".0f")
num.set("slip.T105", 2 * np.pi / np.sqrt(1.05**2 - 1), ".1f")
num.set("slip.T15", 2 * np.pi / np.sqrt(1.5**2 - 1), ".1f")
num.set("slip.free105", 2 * np.pi / 1.05, ".1f")

# ---- 2. a crowd (Kuramoto), rates spread as a Lorentzian of half-width g = 0.5: K_c = 2g = 1
def rates_even(N, g=0.5):
    return g * np.tan(np.pi * ((np.arange(N) + 0.5) / N - 0.5))
def crowd(N, K, T, h=0.05, burn=0.5, om=None, th=None, keep=False):
    om = rates_even(N) if om is None else om
    th = rng.uniform(0, 2 * np.pi, N) if th is None else th
    rec = []
    def f(a):
        z = np.exp(1j * a).mean()
        return om + K * np.abs(z) * np.sin(np.angle(z) - a)
    for i in range(int(T / h)):
        th = rk4_step(f, th, h)
        rec.append(np.abs(np.exp(1j * th).mean()))
    rec = np.array(rec)
    return rec if keep else rec[int(burn * len(rec)):].mean()
Ks = np.array([0.25, 0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0])
for N in (2000, 100):
    r = [np.mean([crowd(N, K, 120) for _ in range(3 if N == 2000 else 20)]) for K in Ks]
    table(f"l17_kur{N}", k=Ks, r=r)
    for K, v in zip(Ks, r):
        if K in (0.5, 1.5, 2.0, 3.0):
            num.set(f"r{N}.{str(K).replace('.', '')}", v, ".2f")
kk = np.linspace(1, 3.2, 111)
table("l17_kurth", k=kk, r=np.sqrt(1 - 1 / kk))
for K in (1.5, 2.0, 3.0):
    num.set(f"rth.{str(K).replace('.', '')}", np.sqrt(1 - 1 / K), ".2f")
num.set("noise100", np.sqrt(np.pi / (4 * 100)), ".2f")
# the crowd's own equation against 20 000 clocks, K = 2
N = 20000
om = rates_even(N)
r0 = 0.05
u = rng.permutation(N)
th = 2 * np.arctan((1 - r0) / (1 + r0) * np.tan(np.pi * ((np.arange(N) + 0.5) / N - 0.5)))     # density with |z| = r0
rec = crowd(N, 2.0, 25, om=om[u], th=th, keep=True)
f = lambda r: -0.5 * r + 1.0 * r * (1 - r * r)
r, oa = abs(np.exp(1j * th).mean()), []
num.set("oa.r0", r, ".3f")
for _ in range(len(rec)):
    r = rk4_step(f, r, 0.05)
    oa.append(r)
table("l17_oa", t=0.05 * np.arange(1, len(rec) + 1)[::4], sim=rec[::4], law=np.array(oa)[::4])
num.set("oa.err", np.max(np.abs(rec - np.array(oa))), ".3f")
num.set("oa.N", grouped(N))

# ---- 3. one Lorenz system driven by the x of another
def pair(w):
    u, v = w[:3], w[3:]
    x = u[0]
    return np.concatenate([lorenz(u), [x * (28 - v[1]) - v[0], x * v[0] - 8 / 3 * v[1]]])
w = np.array([1.0, 1.0, 20.0, 1.0, 20.0])
for _ in range(2000):
    w = rk4_step(pair, w, 0.01)
w[3:] = [-20.0, 45.0]
rec = [w]
for _ in range(1500):
    w = rk4_step(pair, w, 0.01)
    rec.append(w)
rec = np.array(rec)
gap = np.sqrt((rec[:, 1] - rec[:, 3]) ** 2 + (rec[:, 2] - rec[:, 4]) ** 2)
table("l17_pc", t=0.01 * np.arange(601)[::2], y=rec[:601:2, 1], yr=rec[:601:2, 3])
table("l17_pcgap", t=0.01 * np.arange(1501)[::10], g=np.log10(np.maximum(gap[::10], 1e-15)))
num.set("pc.start", gap[0], ".0f"); num.set("pc.t5", sci(gap[500], 1)); num.set("pc.t10", sci(gap[1000], 1))
k = np.polyfit(0.01 * np.arange(100, 1000), np.log(gap[100:1000]), 1)[0]
num.set("pc.rate", -k, ".1f")

snippet("fireflies", '''
import numpy as np

rng = np.random.default_rng(1)
N = 500
own = 0.5 * np.tan(np.pi * (rng.random(N) - 0.5))        # each clock's own rate
for K in (0.5, 1.5, 3.0):
    phase = 2 * np.pi * rng.random(N)
    together = []
    for i in range(6000):
        z = np.exp(1j * phase).mean()                    # the crowd's average hand
        phase = phase + 0.02 * (own + K * abs(z) * np.sin(np.angle(z) - phase))
        together.append(abs(z))
    print(f"K={K}:  start {together[0]:.2f}   later {np.mean(together[3000:]):.2f}")
''')
num.write()
