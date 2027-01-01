"""Lesson 23. A machine that learns to run by itself: a reservoir on the storm, its climate and its limits."""
import numpy as np
from dsutil import Numbers, lorenz, rk4, rk4_step, snippet, table, vdp, wilson
from learn import AHEAD, DT, LENGTH, RES, RIDGE, Reservoir, fit_analogue, fit_equations, fit_reservoir, record, valid_time

num = Numbers("l23")
rng = np.random.default_rng(2301)
dt, n, A = DT["storm"], LENGTH["storm"], AHEAD["storm"]
LAM = 0.906


def tests(full, k, first=300, gap=300):
    return [n + first + q * gap for q in range(k)]


# ---- 1. one run, for the picture
full = record("storm", n + 2600, rng)
sd = full.std(axis=0)
net = fit_reservoir(full[:n], rng, "storm", False)
p = n + 700
f = net(full[p - 200 : p], 800)
table("l23_run", t=dt * np.arange(1, 801), x=full[p : p + 800, 0], f=f[:, 0])
num.set("run.vt", valid_time(f, full[p : p + 800], sd, dt), ".1f")

# ---- 2. size of the reservoir
for N in (30, 100, 300, 1000):
    v = []
    for rep in range(10):
        full = record("storm", n + 3600 + A, rng)
        net = fit_reservoir(full[:n], rng, "storm", False, N=N)
        with np.errstate(all="ignore"):
            v += [valid_time(net(full[p - 200 : p], A), full[p : p + A], sd, dt) for p in tests(full, 10)]
    num.set(f"size.{N}", np.median(v), ".1f"); num.set(f"size.lo{N}", np.quantile(v, 0.1), ".1f"); num.set(f"size.hi{N}", np.quantile(v, 0.9), ".1f")
    num.set(f"size.ly{N}", np.median(v) * LAM, ".1f")

# ---- 3. left to run for a long time: does it keep the storm's climate?
def peaks(z):
    i = np.where((z[1:-1] > z[:-2]) & (z[1:-1] >= z[2:]))[0] + 1
    return z[i]
good, runs, kept, means, share = 0, 100, None, [], []
for rep in range(runs):
    full = record("storm", n, rng)
    net = fit_reservoir(full, rng, "storm", False)
    with np.errstate(all="ignore"):
        g = net(full[-200:], 5000)                              # 100 time units, about ninety Lyapunov times
    z = g[1000:, 2]
    ok = np.isfinite(g).all() and abs(z.mean() - 23.55) < 2 and abs(z.std() - 8.62) < 1.5 and 0.15 < np.mean(g[1000:, 0] > 0) < 0.85
    good += ok
    if ok:
        means.append(z.mean()); share.append(np.mean(g[:, 0] > 0))
        if kept is None:
            kept = net(full[-200:], 40000)
lo, hi = wilson(good, runs)
num.set("clim.good", 100 * good / runs, ".0f"); num.set("clim.lo", 100 * lo, ".0f"); num.set("clim.hi", 100 * hi, ".0f")
num.set("clim.mean", np.mean(means), ".2f"); num.set("clim.sd", np.std(means), ".2f")
q = peaks(kept[:, 2])
table("l23_peaks", x=q[:-1][:1000], y=q[1:][:1000])
q = peaks(record("storm", 40000, rng)[:, 2])
table("l23_peakst", x=q[:-1][:1000], y=q[1:][:1000])
num.set("clim.keptmean", kept[:, 2].mean(), ".2f")

# ---- 4. memory: the storm from x alone
for rad in (0.0, 0.4, 0.9):
    v = []
    for rep in range(10):
        full = record("storm", n + 3600 + A, rng)
        x = full[:, :1]
        net = Reservoir(1, 300, rng, radius=max(rad, 1e-9), gain=0.5, ridge=1e-8).fit(x[:n])
        with np.errstate(all="ignore"):
            v += [valid_time(net(x[p - 200 : p], A), x[p : p + A], sd[:1], dt) for p in tests(full, 10)]
    num.set(f"mem.{str(rad).replace('.', '')}", np.median(v), ".1f")

# ---- 5. half a theory: a wrong rule (r = 26) as an extra input to the read-out
class Hybrid(Reservoir):
    def model(self, u):
        s = u * self.sd + self.mu
        for _ in range(2):
            s = rk4_step(lambda q: lorenz(q, r=26.0), s, 0.01)
        return (s - self.mu) / self.sd
    def fit(self, rec, washout=100):
        self.mu, self.sd = rec.mean(axis=0), rec.std(axis=0)
        U = (rec - self.mu) / self.sd
        r, R = np.zeros(self.N), np.empty((len(U) - 1, self.N + 4))
        S = rec.T.copy()
        for _ in range(2):
            S = rk4_step(lambda q: lorenz(q, r=26.0), S, 0.01)
        S = (S.T - self.mu) / self.sd
        for t in range(len(U) - 1):
            r = self.step(r, U[t])
            R[t] = np.concatenate([[1.0], r, S[t]])
        a, b = R[washout:], U[washout + 1 :]
        self.O = np.linalg.solve(a.T @ a + self.ridge * len(a) * np.eye(self.N + 4), a.T @ b)
        return self
    def __call__(self, past, k):
        r = np.zeros(self.N)
        U = (past - self.mu) / self.sd
        for u in U:
            r = self.step(r, u)
        out = np.empty((k, 3))
        for t in range(k):
            u = np.concatenate([[1.0], r, self.model(u)]) @ self.O
            out[t] = u
            r = self.step(r, u)
        return out * self.sd + self.mu
V = {"theory": [], "machine": [], "both": []}
short = 1000
for rep in range(15):
    full = record("storm", n + 3600 + A, rng)
    kw = dict(RES["storm"], ridge=RIDGE["clean"])
    a = Reservoir(3, 100, rng, **kw).fit(full[n - short : n])
    b = Hybrid(3, 100, rng, **kw).fit(full[n - short : n])
    for p in tests(full, 10):
        past, tr = full[p - 200 : p], full[p : p + A]
        with np.errstate(all="ignore"):
            V["theory"].append(valid_time(rk4(lambda q: lorenz(q, r=26.0), past[-1], 0.01, 2 * A, 2)[1:], tr, sd, dt))
            V["machine"].append(valid_time(a(past, A), tr, sd, dt)); V["both"].append(valid_time(b(past, A), tr, sd, dt))
for k, v in V.items():
    num.set(f"hyb.{k}", np.median(v), ".1f"); num.set(f"hyb.{k}lo", np.quantile(v, 0.1), ".1f"); num.set(f"hyb.{k}hi", np.quantile(v, 0.9), ".1f")

# ---- 6. where it has never been: the rhythm, trained on its cycle, asked about starts off the cycle
rec = record("rhythm", LENGTH["rhythm"], rng)
sdr = rec.std(axis=0)
eq = fit_equations(rec, DT["rhythm"])
ana = fit_analogue(rec)
nets = [fit_reservoir(rec, rng, "rhythm", False) for _ in range(20)]
starts = {"on": rec[500], "in": np.array([0.5, 0.0]), "out": np.array([3.5, 0.0])}
for tag, u0 in starts.items():
    tr = rk4(vdp, u0, 0.02, 5 * 400, 5)
    past = tr[:1]
    with np.errstate(all="ignore"):
        num.set(f"off.eq.{tag}", valid_time(eq(past, 400), tr[1:], sdr, 0.1), ".1f")
        num.set(f"off.ana.{tag}", valid_time(ana(past, 400), tr[1:], sdr, 0.1), ".1f")
        num.set(f"off.res.{tag}", np.median([valid_time(m(past, 400), tr[1:], sdr, 0.1) for m in nets]), ".1f")

# ---- 7. the project: how far back does a reservoir remember?
def recall(N, radius, gain, far=60, n=6000):
    """Share of the variance of the input k steps back that a fitted read-out recovers, on unused data."""
    u = rng.uniform(-1, 1, (n, 1))
    net = Reservoir(1, N, rng, radius=radius, gain=gain, ridge=1e-8)
    r, R = np.zeros(N), np.empty((n, N + 1))
    for t in range(n):
        r = net.step(r, u[t]); R[t] = net.features(r)
    a, b = np.arange(200, 4000), np.arange(4000, n)
    out = []
    for k in range(far):
        c = np.linalg.solve(R[a].T @ R[a] + 1e-9 * len(a) * np.eye(N + 1), R[a].T @ u[a - k, 0])
        out.append(max(0.0, 1 - np.mean((R[b] @ c - u[b - k, 0]) ** 2) / np.var(u[b - k, 0])))
    return np.array(out)
for rad in (0.3, 0.6, 0.9):
    for g in (0.1, 1.0):
        q = np.mean([recall(50, rad, g) for _ in range(5)], axis=0)
        k = f"{rad}.{g}".replace(".", "")
        num.set(f"rec.sum{k}", q.sum(), ".0f"); num.set(f"rec.half{k}", int(np.argmax(q < 0.5)), "d")

snippet("reservoir", '''
import numpy as np

rng = np.random.default_rng(7)

def storm(n, u=np.array([1.0, 1.0, 20.0]), h=0.02):          # Lorenz's equations
    def f(u):
        x, y, z = u
        return np.array([10 * (y - x), x * (28 - z) - y, x * y - 8 / 3 * z])
    out = []
    for i in range(n):
        a = f(u); b = f(u + h / 2 * a); c = f(u + h / 2 * b); d = f(u + h * c)
        u = u + h / 6 * (a + 2 * b + 2 * c + d)
        out.append(u)
    return np.array(out)

data = storm(5000)[500:]
known = data[:4000]                                           # the rest is hidden
mean, spread = known.mean(axis=0), known.std(axis=0)
known = (known - mean) / spread                               # a common scale
N = 300
links = rng.uniform(-1, 1, (N, N)) * (rng.random((N, N)) < 0.02)
links *= 0.8 / max(abs(np.linalg.eigvals(links)))             # fading memory
ears, bias = 0.15 * rng.uniform(-1, 1, (N, 3)), rng.uniform(-1, 1, N)

def listen(r, u):
    return np.tanh(links @ r + ears @ u + bias)

r, seen = np.zeros(N), []
for u in known:
    r = listen(r, u)
    seen.append(np.r_[1.0, r])
X, Y = np.array(seen[100:-1]), known[101:]                    # units -> next reading
mouth = np.linalg.solve(X.T @ X + 1e-7 * np.eye(N + 1), X.T @ Y)

for step in range(1, 401):                                    # it hears only itself
    u = np.r_[1.0, r] @ mouth
    r = listen(r, u)
    if step % 50 == 0:
        x = u[0] * spread[0] + mean[0]
        print(f"t={0.02 * step:.0f}   machine x={x:7.2f}",
              f"  storm x={data[3999 + step, 0]:7.2f}")
''')
num.write()
