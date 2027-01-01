"""Lesson 21. The best straight-line rule: a swinging deck, its failures, and a change of variables."""
import numpy as np
from dsutil import Numbers, pieces, rk4, snippet, table
from learn import AHEAD, DT, LENGTH, fit_linear, record, valid_time

num = Numbers("l21")
rng = np.random.default_rng(2101)

# ---- 1. a deck that swings after a gust: x'' = -x - 0.1 x', read every 0.2 for 40 time units
h, n, g = 0.2, 200, 0.1
deck = lambda u: np.array([u[1], -u[0] - g * u[1]])
S = rk4(deck, [1.0, 0.0], 0.02, n * 10, 10)
true_period, true_fade = 2 * np.pi / np.sqrt(1 - g * g / 4), 2 / g
num.set("true.T", true_period, ".2f"); num.set("true.F", true_fade, ".0f")


def rhythm(A, step):
    """Period and fading time of the rule u -> A u that advances time by step."""
    w = np.linalg.eigvals(A)
    w = w[np.argmax(w.imag)]
    return 2 * np.pi * step / np.angle(w), -step / np.log(np.abs(w))


A = np.linalg.lstsq(S[:-1], S[1:], rcond=None)[0].T
for i in range(2):
    for j in range(2):
        num.set(f"A{i + 1}{j + 1}", A[i, j], ".4f")
num.set("tau", np.trace(A), ".4f"); num.set("det", np.linalg.det(A), ".4f")
T0, F0 = rhythm(A, h)
num.set("fit.T", T0, ".2f"); num.set("fit.F", F0, ".1f")
for f in (1, 5, 10):
    for k in (1, 8):
        out = []
        for _ in range(1000):
            Y = S + 0.01 * f * S.std(axis=0) * rng.standard_normal(S.shape)
            out.append(rhythm(np.linalg.lstsq(Y[:-k], Y[k:], rcond=None)[0].T, k * h))
        out = np.array(out)
        num.set(f"n{f}.T{k}", out[:, 0].mean(), ".2f"); num.set(f"n{f}.Ts{k}", out[:, 0].std(), ".2f")
        num.set(f"n{f}.F{k}", out[:, 1].mean(), ".1f"); num.set(f"n{f}.Fs{k}", out[:, 1].std(), ".1f")
Y = S + 0.10 * S.std(axis=0) * rng.standard_normal(S.shape)
m = 120
P = {}
for k in (1, 8):
    B = np.linalg.lstsq(Y[: m - k], Y[k:m], rcond=None)[0].T
    u, out = Y[m - 8 : m].copy() if k == 8 else Y[m - 1].copy(), []
    if k == 1:
        for _ in range(n - m):
            u = B @ u; out.append(u[0])
    else:
        q = [v for v in u]
        for _ in range(n - m):
            q.append(B @ q[-8]); out.append(q[-1][0])
    P[k] = np.array(out)
t = h * np.arange(n + 1)
table("l21_deck", t=t[:m], y=Y[:m, 0]); table("l21_deckf", t=t[m:n], a=P[1], b=P[8], x=S[m:n, 0])
# one sensor and two delays, by hand
x = S[:, 0]
c = np.linalg.lstsq(np.column_stack([x[1:-1], x[:-2]]), x[2:], rcond=None)[0]
num.set("two.a", c[0], ".4f"); num.set("two.b", c[1], ".4f")
for i in range(5):
    num.set(f"two.x{i}", x[i], ".4f")

# ---- 2. failures
p = record("pond", 100000, rng)[:, 0]
a, b = np.polyfit(p[:-1], p[1:], 1)
num.set("pond.slope", a, ".2f"); num.set("pond.icpt", b, ".2f"); num.set("pond.err", np.std(p[1:] - a * p[:-1] - b) / p.std(), ".2f")
sub = p[:1200]
table("l21_pond", x=sub[:-1], y=sub[1:])
for name in ("rhythm", "storm"):
    r = record(name, LENGTH[name], rng)
    f = fit_linear(r)
    w = np.linalg.eigvals(f.C[1:].T)
    num.set(f"{name}.big", np.abs(w).max(), ".3f")
    q = f(r[:1], 3000)
    if name == "rhythm":
        table("l21_vdp", x=r[:400, 0], y=r[:400, 1]); s = f(np.array([[2.0, 0.0]]), 400); table("l21_vdpl", x=s[:, 0], y=s[:, 1])

# ---- 3. a change of variables that makes a curved rule straight: x' = -0.1x, y' = -(y - x^2)
curved = lambda u: np.array([-0.1 * u[0], -(u[1] - u[0] ** 2)])
paths, lift = [], []
fit = []
for x0, y0 in ((2, 3), (-2, 1), (1.6, -0.5), (-1.2, 3.4), (2, -0.6), (-2, 3.9)):
    s = rk4(curved, [x0, y0], 0.01, 3000, 10)
    paths.append((s[:, 0], s[:, 1])); lift.append((s[:, 0] ** 2, s[:, 1])); fit.append(s)
pieces("l21_curved", paths); pieces("l21_lifted", lift)
def error(fs):
    A = np.vstack([fs(s)[:-1] for s in fit]); B = np.vstack([fs(s)[1:] for s in fit])
    M = np.linalg.lstsq(A, B, rcond=None)[0]
    s = rk4(curved, [1.0, 2.5], 0.01, 3000, 10)
    u, e = fs(s)[0], []
    for k in range(1, len(s)):
        u = u @ M; e.append(u[1] - s[k, 1])
    return M, np.sqrt(np.mean(np.square(e))), np.sort(np.log(np.abs(np.linalg.eigvals(M))) / 0.1)
M, e1, _ = error(lambda s: s)
M, e2, w = error(lambda s: np.column_stack([s, s[:, 0] ** 2]))
num.set("lift.e1", e1, ".2f"); num.set("lift.e2", f"{e2:.0e}")
for i in range(3):
    num.set(f"lift.w{i + 1}", w[i], ".3f")
from dsutil import sci
num.set("lift.e2", sci(e2, 1))
# the pond in more and more powers
rec, fresh = record("pond", 5000, rng)[:, 0], record("pond", 3100, rng)[:, 0]        # one to fit, another to test
for D in (1, 2, 4, 8):
    X = np.column_stack([rec**k for k in range(D + 1)])
    M = np.linalg.lstsq(X[:-1], X[1:], rcond=None)[0]
    v = []
    for q in range(300):
        s = fresh[10 * q : 10 * q + 21]
        u, out = np.array([s[0] ** k for k in range(D + 1)]), []
        for _ in range(20):
            u = u @ M; out.append(u[1])
        v.append(valid_time(np.array(out)[:, None], s[1:, None], rec.std(), 1.0))
    num.set(f"pow.{D}", np.mean(v) - 1, ".1f")

snippet("swinging_deck", '''
import numpy as np

t = 0.2 * np.arange(200)                                      # readings every 0.2 s
w, fade = np.sqrt(1 - 0.05**2), np.exp(-0.05 * t)             # x'' = -x - 0.1 x'
position = fade * (np.cos(w * t) + 0.05 * np.sin(w * t) / w)  # let go from rest at 1
speed = -fade * np.sin(w * t) / w                             # its rate of change
record = np.column_stack((position, speed))
before, after = record[:-1], record[1:]
A = np.linalg.lstsq(before, after, rcond=None)[0].T           # the best rule
trace, det = A[0, 0] + A[1, 1], A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]
size = det ** 0.5                                             # factor per reading
turn = np.arccos(trace / 2 / size)                            # angle per reading
print(A.round(4))
print(f"period {2 * np.pi * 0.2 / turn:.3f}",
      f"  fades by a factor e in {-0.2 / np.log(size):.1f}")
''')
num.write()
