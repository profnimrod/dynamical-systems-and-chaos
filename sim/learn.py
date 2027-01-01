"""The methods of Parts VI and VII, shared by the programs of Lessons 18 to 24.

Records are arrays with one row for each moment and one column for each measured quantity.
Every method has the form   fit(record) -> forecaster,   forecaster(past, n) -> n future rows,
where `past` is a stretch of the record that ends at the present.
"""
import itertools
import numpy as np
from dsutil import lorenz, rk4, vdp

DT = {"rhythm": 0.1, "pond": 1.0, "storm": 0.02}
LENGTH = {"rhythm": 1000, "pond": 1000, "storm": 4000}
AHEAD = {"rhythm": 400, "pond": 40, "storm": 1000}
RULE = {"rhythm": lambda u: vdp(u, 1.0), "storm": lorenz}


def record(name, n, rng):
    """n readings of one of the three invented systems, from a random start, once it has settled."""
    if name == "pond":
        x = rng.uniform(0.1, 0.9)
        for _ in range(500):
            x = 3.9 * x * (1 - x)
        out = np.empty((n, 1))
        for i in range(n):
            out[i] = x
            x = 3.9 * x * (1 - x)
        return out
    h, every = (0.02, 5) if name == "rhythm" else (0.01, 2)
    u0 = rng.normal(0, 1, 2) if name == "rhythm" else rng.normal(0, 5, 3) + np.array([0, 0, 25])
    skip = 4000
    s = rk4(RULE[name], u0, h, skip + int(rng.integers(0, 2000)) + n * every)
    return s[-n * every :: every]


def true_rule(name):
    """Forecaster that knows the rule and is given only the present."""
    def run(past, n):
        x = past[-1]
        if name == "pond":
            out = []
            x = np.clip(x, 0, 1)
            for _ in range(n):
                x = 3.9 * x * (1 - x)
                out.append(x)
            return np.array(out)
        h, every = (0.02, 5) if name == "rhythm" else (0.01, 2)
        return rk4(RULE[name], x, h, n * every, every)[1:]
    return run


def one_step(name):
    """The true rule from one reading to the next, for a row of the record."""
    if name == "pond":
        return lambda x: 3.9 * x * (1 - x)
    h, every = (0.02, 5) if name == "rhythm" else (0.01, 2)
    return lambda x: rk4(RULE[name], x, h, every, every)[-1]


def estimate(step, past, sigma, trust=1.02):
    """The state at the end of `past`, from all of its noisy readings and a rule (the extended Kalman filter).

    The estimate is carried forward by the rule and its table of doubts P by the matrix of partial derivatives.
    Then each new reading, whose error has standard deviation sigma, moves the estimate part of the way towards
    itself: far if the estimate is in doubt, and little if it is not. `trust` widens the doubts by two per cent a
    step, so that a rule that is not quite right is not believed for ever. Only `past` is used.
    """
    d = past.shape[1]
    R = np.diag(np.broadcast_to(np.asarray(sigma, dtype=float) ** 2, (d,)))
    u, P = past[0].copy(), R.copy()
    e = 1e-5 * np.sqrt(np.diag(R)) + 1e-9
    for y in past[1:]:
        J = np.column_stack([(step(u + e * k) - step(u - e * k)) / (2 * e[i]) for i, k in enumerate(np.eye(d))])
        u, P = step(u), trust * J @ P @ J.T + 1e-4 * R
        G = P @ np.linalg.inv(P + R)
        u, P = u + G @ (y - u), (np.eye(d) - G) @ P
        P = 0.5 * (P + P.T)
    return u


def two_rhythms(n, rng, period=11.0):
    """Two regular rhythms added together, with rates in the ratio 1 : sqrt(2), so that the sum never repeats."""
    a, b = rng.uniform(0, 2 * np.pi, 2)
    t = 2 * np.pi * np.arange(n) / period
    return np.cos(t + a) + np.cos(np.sqrt(2) * t + b)


def valid_time(pred, truth, sd, dt, limit=0.4):
    """Lead at which the scaled error first exceeds the limit (Lesson 14)."""
    with np.errstate(all="ignore"):
        e = np.sqrt((((pred - truth) / sd) ** 2).mean(axis=1))
    bad = ~(e <= limit)
    return dt * (np.argmax(bad) + 1 if bad.any() else len(e))


def delays(x, m, lag):
    """Rows (x_t, x_{t-lag}, ..., x_{t-(m-1)lag}); the first row belongs to t = (m-1)lag."""
    x = np.asarray(x)
    n = len(x) - (m - 1) * lag
    return np.column_stack([x[(m - 1 - k) * lag : (m - 1 - k) * lag + n] for k in range(m)])


# ---------------------------------------------------------------- 1. analogues (Lesson 19)
def fit_analogue(rec, k=None):
    """Follow the k most similar moments of the past, with weights that fall with the distance."""
    sd = rec.std(axis=0)
    k = k or rec.shape[1] + 1
    def run(past, n):
        lib = rec[: len(rec) - n]
        d = np.sqrt((((lib - past[-1]) / sd) ** 2).sum(axis=1))
        i = np.argpartition(d, k)[:k]
        w = np.exp(-d[i] / max(d[i].min(), 1e-12)) + 1e-12
        w /= w.sum()
        return np.einsum("i,ijk->jk", w, np.array([rec[j + 1 : j + 1 + n] for j in i]))
    return run


# ---------------------------------------------------------------- 2. the best straight-line rule (Lesson 21)
def fit_linear(rec):
    A = np.column_stack([np.ones(len(rec) - 1), rec[:-1]])
    C = np.linalg.lstsq(A, rec[1:], rcond=None)[0]
    def run(past, n):
        x, out = past[-1], []
        for _ in range(n):
            x = C[0] + x @ C[1:]
            out.append(x)
        return np.array(out)
    run.C = C
    return run


# ---------------------------------------------------------------- 3. finding the equations (Lesson 22)
def terms(d, degree):
    """Exponents of all products of d variables up to the given degree, the constant first."""
    out = []
    for g in range(degree + 1):
        for c in itertools.combinations_with_replacement(range(d), g):
            out.append(tuple(c.count(i) for i in range(d)))
    return out


def library(X, powers):
    X = np.atleast_2d(X)
    return np.column_stack([np.prod(X ** np.array(p), axis=1) for p in powers])


def smooth_rates(rec, dt, half):
    """Smoothed values and rates of change from cubics fitted to 2*half+1 readings at a time."""
    t = np.arange(-half, half + 1)
    P = np.linalg.pinv(np.vander(t, 4, increasing=True))
    n = len(rec) - 2 * half
    W = np.lib.stride_tricks.sliding_window_view(rec, 2 * half + 1, axis=0)       # (n, d, 2half+1)
    return W @ P[0], (W @ P[1]) / dt


def prune(A, B, cut, rounds=12):
    """Least squares, then drop terms whose share is below `cut` of the largest, and repeat."""
    scale = np.sqrt((A * A).mean(axis=0))
    A1 = A / scale
    C = np.linalg.lstsq(A1, B, rcond=None)[0]
    for _ in range(rounds):
        small = np.abs(C) < cut * np.sqrt((B * B).mean(axis=0))
        C[small] = 0
        for j in range(B.shape[1]):
            keep = ~small[:, j]
            if keep.any():
                C[keep, j] = np.linalg.lstsq(A1[:, keep], B[:, j], rcond=None)[0]
    return C / scale[:, None]


def whittle(A, b, tolerance=0.05):
    """Drop, one at a time, the term whose loss does least harm. Return the shortest list that foresees unused data
    nearly as well as the best list does. (Coefficients are no guide when terms nearly repeat each other.)"""
    test = np.arange(len(b)) % 4 == 3
    S = A / np.sqrt((A * A).mean(axis=0))
    fit = lambda k: np.linalg.lstsq(S[~test][:, k], b[~test], rcond=None)[0]
    keep, lists, errors = list(range(A.shape[1])), [], []
    while keep:
        lists.append(list(keep)); errors.append(np.sqrt(np.mean((S[test][:, keep] @ fit(keep) - b[test]) ** 2)))
        harm = [np.sum((S[~test][:, k] @ fit(k) - b[~test]) ** 2) for k in ([q for q in keep if q != d] for d in keep)]
        keep.pop(int(np.argmin(harm)))
    good = max((k for k in range(len(lists)) if errors[k] <= min(errors) * (1 + tolerance)))
    out = np.zeros(A.shape[1])
    out[lists[good]] = np.linalg.lstsq(A[:, lists[good]], b, rcond=None)[0]
    return out


def fit_equations(rec, dt, degree=3, halves=(2, 4, 8, 16), cuts=(0.02, 0.05, 0.1, 0.2), is_map=False):
    """Try several widths of smoothing and several cuts; keep the pair that foresees unused data best."""
    powers = terms(rec.shape[1], degree)
    n = len(rec)
    cut_at = int(0.8 * n)
    sd = rec.std(axis=0)
    best = (np.inf, None, None, None)
    lead = 1 if is_map else max(1, int(round(0.2 / dt)))
    starts = np.arange(cut_at, n - lead)[:: max(1, (n - cut_at) // 150)]
    for half in (0,) if is_map else halves:
        X, B = (rec[: cut_at - 1], rec[1:cut_at]) if is_map else smooth_rates(rec[:cut_at], dt, half)
        for cut in cuts:
            C = prune(library(X, powers), B, cut)
            with np.errstate(all="ignore"):
                u = rec[starts]
                if is_map:
                    u = library(u, powers) @ C
                else:
                    for _ in range(lead):
                        u = _rk(u, C, powers, dt)
                e = np.sqrt(np.mean(((u - rec[starts + lead]) / sd) ** 2))
            count = np.count_nonzero(C)
            if e < best[0] * 0.98 or (e < best[0] * 1.02 and best[1] is not None and count < np.count_nonzero(best[1])):
                best = (e, C, half, cut)
    _, _, half, cut = best
    X, B = (rec[:-1], rec[1:]) if is_map else smooth_rates(rec, dt, half)
    C = prune(library(X, powers), B, cut)
    def run(past, n):
        u, out = past[-1:].copy(), []
        with np.errstate(all="ignore"):
            for _ in range(n):
                u = library(u, powers) @ C if is_map else _rk(u, C, powers, dt)
                out.append(u[0])
        return np.array(out)
    run.C, run.powers, run.half, run.cut = C, powers, half, cut
    return run


def _rk(u, C, powers, h):
    f = lambda v: library(v, powers) @ C
    a = f(u); b = f(u + h / 2 * a); c = f(u + h / 2 * b); d = f(u + h * c)
    return u + h / 6 * (a + 2 * b + 2 * c + d)


# ---------------------------------------------------------------- 4. a reservoir (Lesson 23)
# settings chosen by a search over trial records with a seed of their own (Appendix D)
RES = {"rhythm": dict(radius=0.1, gain=0.5), "pond": dict(radius=0.1, gain=0.5), "storm": dict(radius=0.8, gain=0.15)}
RIDGE = {"clean": 1e-10, "noisy": 1e-6}


class Reservoir:
    """N units with fixed random connections; only the read-out is fitted."""

    def __init__(self, d, N, rng, radius, gain, ridge, links=6):
        W = np.zeros((N, N))
        for i in range(N):
            W[i, rng.permutation(N)[:links]] = rng.uniform(-1, 1, links)
        self.W = W * radius / np.abs(np.linalg.eigvals(W)).max()
        self.V = gain * rng.uniform(-1, 1, (N, d))
        self.b = rng.uniform(-1, 1, N)
        self.ridge, self.N = ridge, N

    def step(self, r, u):
        return np.tanh(self.W @ r + self.V @ u + self.b)

    def features(self, r):
        return np.concatenate([[1.0], r])

    def fit(self, rec, washout=100):
        self.mu, self.sd = rec.mean(axis=0), rec.std(axis=0)
        U = (rec - self.mu) / self.sd
        r = np.zeros(self.N)
        R = np.empty((len(U) - 1, self.N + 1))
        for t in range(len(U) - 1):
            r = self.step(r, U[t])
            R[t] = self.features(r)
        A, B = R[washout:], U[washout + 1 :]
        self.O = np.linalg.solve(A.T @ A + self.ridge * len(A) * np.eye(self.N + 1), A.T @ B)
        return self

    def __call__(self, past, n):
        r = np.zeros(self.N)
        for u in (past - self.mu) / self.sd:
            r = self.step(r, u)
        out = np.empty((n, past.shape[1]))
        for t in range(n):
            u = self.features(r) @ self.O
            out[t] = u
            r = self.step(r, u)
        return out * self.sd + self.mu


def fit_reservoir(rec, rng, name, noisy, N=300, **over):
    p = dict(RES[name], ridge=RIDGE["noisy" if noisy else "clean"])
    p.update(over)
    return Reservoir(rec.shape[1], N, rng, **p).fit(rec)


# ---------------------------------------------------------------- surrogate records (Lesson 20)
def ar2(n, rng, period=11.0, damp=0.95):
    """A noisy rhythm made by a straight-line rule: each value from the last two and a random kick."""
    a, b = 2 * damp * np.cos(2 * np.pi / period), -damp * damp
    x = np.zeros(n + 500)
    e = rng.standard_normal(n + 500)
    for i in range(2, n + 500):
        x[i] = a * x[i - 1] + b * x[i - 2] + e[i]
    return x[500:]


def surrogate(x, rng, rounds=100):
    """A record with the same values and nearly the same rhythms as x, and otherwise random."""
    x = np.asarray(x, dtype=float)
    size = np.abs(np.fft.rfft(x))
    order = np.sort(x)
    y = rng.permutation(x)
    for _ in range(rounds):
        f = np.fft.rfft(y)
        y = np.fft.irfft(size * np.exp(1j * np.angle(f)), len(x))        # the right rhythms
        y = order[np.argsort(np.argsort(y))]                              # the right values
    return y


def ruled(x, rng, order=6):
    """A record made by the straight-line rule (last `order` values, plus chance) that fits x best.

    The values of x are first replaced by normal scores with the same ranks, and at the end the
    simulated values are replaced by those of x with the same ranks, so that the record made has
    exactly the values of x even if they are not normally distributed.
    """
    from scipy.special import ndtri
    x = np.asarray(x, dtype=float)
    n = len(x)
    g = ndtri((np.argsort(np.argsort(x)) + 0.5) / n)
    A = np.column_stack([g[order - 1 - k : n - 1 - k] for k in range(order)])
    c = np.linalg.lstsq(A, g[order:], rcond=None)[0]
    e = g[order:] - A @ c
    y = list(rng.standard_normal(order))
    kick = rng.choice(e, n + 200)
    for t in range(n + 200):
        y.append(float(np.dot(c, y[-1 : -order - 1 : -1])) + kick[t])
        if abs(y[-1]) > 1e6:
            y[-1] = 0.0
    y = np.array(y[-n:])
    return np.sort(x)[np.argsort(np.argsort(y))]


def one_step_error(x, m=3, lag=1, k=4):
    """Scaled error of one-step forecasts from the k most similar moments, leaving each moment out."""
    x = np.asarray(x, dtype=float)
    E = delays(x[:-1], m, lag)
    y = x[1:][-len(E):]
    D = ((E[:, None, :] - E[None, :, :]) ** 2).sum(axis=2)
    i = np.arange(len(E))
    D[np.abs(i[:, None] - i[None, :]) <= m * lag] = np.inf
    near = np.argpartition(D, k, axis=1)[:, :k]
    return np.sqrt(np.mean((y[near].mean(axis=1) - y) ** 2)) / x.std()
