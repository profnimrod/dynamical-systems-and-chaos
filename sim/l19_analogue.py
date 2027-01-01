"""Lesson 19. Forecasting by analogy: similar pasts, how much record is needed, and how skill fades."""
import csv
import numpy as np
from dsutil import DATA, Numbers, grouped, pieces, snippet, table
from learn import delays, record, two_rhythms

num = Numbers("l19")
rng = np.random.default_rng(1901)


def forecast(train, past, m, lag, ahead, k=None):
    """Direct forecasts at leads 1..ahead of a single series from its k most similar pasts."""
    k = k or m + 1
    E = delays(train[: len(train) - ahead], m, lag)
    now = past[len(past) - 1 - np.arange(m) * lag]
    d = np.sqrt(((E - now) ** 2).sum(axis=1))
    i = np.argpartition(d, k)[:k]
    w = np.exp(-d[i] / max(d[i].min(), 1e-12)) + 1e-12
    t = i + (m - 1) * lag
    return (w[:, None] * np.array([train[j + 1 : j + 1 + ahead] for j in t])).sum(axis=0) / w.sum(), t


# ---- 1. a picture: the storm, x only
full = record("storm", 9000, rng)[:, 0]
tr, L = full[:6000], 6
now = 7100
f, t = forecast(tr, full[: now + 1], 4, L, 150, k=3)
table("l19_now", t=0.02 * np.arange(-60, 151), x=full[now - 60 : now + 151])
table("l19_fore", t=0.02 * np.arange(1, 151), x=f)
pieces("l19_like", [(0.02 * np.arange(-60, 151), tr[j - 60 : j + 151]) for j in t], ("t", "x"))

# ---- 2. one-step error of the pond against the length of the record
for tag, noise in (("clean", 0.0), ("noisy", 0.02)):
    E = []
    ns = np.array([30, 100, 300, 1000, 3000, 10000])
    for n in ns:
        e = []
        for rep in range(40 if n < 3000 else 10):
            s = record("pond", n + 200, rng)[:, 0]
            sd = s.std()
            o = s + noise * sd * rng.standard_normal(len(s))
            for q in range(n, n + 199):
                d = np.abs(o[: n - 1] - o[q])
                i = np.argpartition(d, 1)[:1] if noise == 0 else np.argpartition(d, 8)[:8]
                e.append((o[i + 1].mean() - s[q + 1]) / sd)
        E.append(np.sqrt(np.mean(np.square(e))))
        num.set(f"pond.{tag}{n}", E[-1], ".4f" if E[-1] < 0.01 else ".3f")
    table(f"l19_pond_{tag}", n=ns, e=np.array(E))
    num.set(f"pond.{tag}slope", np.polyfit(np.log(ns), np.log(E), 1)[0], ".2f")

# ---- 3. the storm from x alone: valid time against the length of the record
def valid(e, limit=0.4):
    bad = np.abs(e) > limit
    return 0.02 * (np.argmax(bad) + 1 if bad.any() else len(e))
sdx = 7.92
for n in (500, 2000, 8000, 32000):
    v, near = [], []
    for rep in range(10):
        s = record("storm", n + 6500, rng)[:, 0]
        for q in range(20):
            p = n + 300 + q * 300
            f, t = forecast(s[:n], s[: p + 1], 4, L, 300)
            v.append(valid((f - s[p + 1 : p + 301]) / sdx))
            E = delays(s[:n], 4, L); near.append(np.sqrt(((E - s[p - np.arange(4) * L]) ** 2).sum(axis=1)).min() / sdx)
    num.set(f"storm.v{n}", np.median(v), ".1f"); num.set(f"storm.lo{n}", np.quantile(v, 0.1), ".1f"); num.set(f"storm.hi{n}", np.quantile(v, 0.9), ".1f")
    num.set(f"storm.d{n}", np.median(near), ".3f"); num.set(f"storm.t{n}", grouped(0.02 * n))

# ---- 4. how skill fades with the lead: chaos, a noisy rhythm, and noise
def skill(series, m=3, lag=1, ahead=12):
    P, T = [], []
    n = len(series) // 2
    for p in range(n + 10, len(series) - ahead - 1):
        P.append(forecast(series[:n], series[: p + 1], m, lag, ahead)[0]); T.append(series[p + 1 : p + 1 + ahead])
    P, T = np.array(P), np.array(T)
    return np.array([np.corrcoef(P[:, k], T[:, k])[0, 1] for k in range(ahead)])
R = {k: [] for k in ("pond", "wave", "two", "noise")}
for rep in range(20):
    s = record("pond", 1000, rng)[:, 0]; R["pond"].append(skill(s + 0.05 * s.std() * rng.standard_normal(1000)))
    t = np.arange(1000); R["wave"].append(skill(np.sin(2 * np.pi * t / 11.3 + rng.uniform(0, 6)) + 0.35 * rng.standard_normal(1000)))
    v = two_rhythms(1000, rng); R["two"].append(skill(v + 0.35 * v.std() * rng.standard_normal(1000), m=5, lag=3))
    R["noise"].append(skill(rng.standard_normal(1000)))
M = {k: np.mean(v, axis=0) for k, v in R.items()}
table("l19_skill", k=np.arange(1, 13), **M)
for k in M:
    num.set(f"sk.{k}1", M[k][0], ".2f"); num.set(f"sk.{k}8", M[k][7], ".2f")

# ---- 5. how rare is a good analogue? the chance that a past day is within a tenth, in D directions
for D in (1, 2, 5, 10, 20):
    num.set(f"rare.{D}", grouped(10**D) if D < 6 else f"10^{{{D}}}")

# ---- 6. the Sun: forecasts from the first 200 years
s = np.array([float(q["number"]) for q in csv.DictReader(open(DATA / "sunspots.csv"))])
n0, A, sd = 200, 11, s.std()
P, T, C, B = [], [], [], []
for p in range(n0, len(s) - A + 1):
    P.append(forecast(s[:p], s[:p], 5, 2, A)[0]); T.append(s[p : p + A]); C.append(np.full(A, s[:p].mean())); B.append(s[p - 11 : p])
P, T, C, B = map(np.array, (P, T, C, B))
rms = lambda q: np.sqrt(((q - T) ** 2).mean(axis=0)) / sd
table("l19_sun", k=np.arange(1, A + 1), ana=rms(P), mean=rms(C), last=rms(B))
for k in (1, 2, 4, 8):
    num.set(f"sun.ana{k}", rms(P)[k - 1], ".2f"); num.set(f"sun.mean{k}", rms(C)[k - 1], ".2f"); num.set(f"sun.last{k}", rms(B)[k - 1], ".2f")
num.set("sun.tests", len(P), "d"); num.set("sun.from", 1700 + n0, "d"); num.set("sun.to", 1700 + len(s) - A, "d")

snippet("honest", '''
import numpy as np

def forecast(record, now, ahead):
    past = record[:now]                          # readings 0 to now-1, and no others
    scale = past.std()                           # even the scale comes from the past
    ends = np.arange(1, now - ahead)             # moments whose sequel is known by now
    unlike = np.hypot(past[ends] - past[-1], past[ends - 1] - past[-2]) / scale
    best = ends[np.argsort(unlike)[:4]]          # the four most similar moments
    return np.array([past[best + k].mean() for k in range(1, ahead + 1)])

rng = np.random.default_rng(11)
t = np.arange(400)
record = np.sin(2 * np.pi * t / 11.3) + 0.2 * rng.standard_normal(400)
issued = forecast(record, now=300, ahead=5)

other = record.copy()
other[300:] = 1000 * rng.standard_normal(100)    # a wildly different future
print("issued now:         ", issued.round(3))
print("with another future:", forecast(other, 300, 5).round(3))
print("the same forecast:  ", np.array_equal(issued, forecast(other, 300, 5)))
''')

snippet("analogue", '''
def pond(n, x=0.3):
    out = []
    for year in range(n):
        out.append(x)
        x = 3.9 * x * (1 - x)
    return out

record = pond(3010)
past, future = record[:3000], record[3000:]
now = past[-3:]                                    # the last three years

def unlike(i):                                     # how far the years up to i differ
    return sum((a - b) ** 2 for a, b in zip(past[i - 2 : i + 1], now))

best = sorted(range(2, 2989), key=unlike)[:4]      # the four most similar stretches
for lead in range(1, 11):
    guess = sum(past[i + lead] for i in best) / 4  # what followed them, on average
    print(lead, f"forecast {guess:.3f}   truth {future[lead - 1]:.3f}")
''')
num.write()
