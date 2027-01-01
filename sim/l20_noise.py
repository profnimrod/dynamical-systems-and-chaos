"""Lesson 20. Chaos or noise? Surrogate records, false alarms, and exponents from data."""
import csv
import numpy as np
from dsutil import DATA, Numbers, snippet, table, wilson
from learn import ar2, delays, one_step_error, record, ruled, surrogate, two_rhythms

num = Numbers("l20")
rng = np.random.default_rng(2001)

# ---- 1. twins: the pond at r = 4 and shuffled values of it
s = np.empty(1200); x = 0.37
for i in range(1200):
    s[i] = x; x = 4 * x * (1 - x)
u = rng.permutation(s)
table("l20_twins", n=np.arange(80), a=s[:80], b=u[:80])
num.set("twin.a", np.corrcoef(s[:-1], s[1:])[0, 1], ".2f"); num.set("twin.b", np.corrcoef(u[:-1], u[1:])[0, 1], ".2f")
num.set("twin.ea", one_step_error(s[:400], 1), ".2f"); num.set("twin.eb", one_step_error(u[:400], 1), ".2f")

# ---- 2. a record and its surrogate
st = record("storm", 7 * 600, rng)[::7, 0]                       # one reading every 0.14
st = st + 0.05 * st.std() * rng.standard_normal(len(st))
sg = surrogate(st, rng)
table("l20_surr", n=np.arange(200), a=st[:200], b=sg[:200])

# ---- 3. how often each kind of record is called "not just rhythms and chance"
n = 300
def noisy(a, f): return a + f * a.std() * rng.standard_normal(len(a))
def van(n):
    a = record("rhythm", 7 * n, rng)[::7, 0]
    return a
kinds = {"pond": lambda: noisy(record("pond", n, rng)[:, 0], 0.10),
         "storm": lambda: noisy(record("storm", 7 * n, rng)[::7, 0], 0.10),
         "rhythm": lambda: noisy(van(n), 0.10),
         "two": lambda: noisy(two_rhythms(n, rng), 0.10),
         "weak": lambda: ar2(n, rng, damp=0.7),
         "ar": lambda: ar2(n, rng),
         "bent": lambda: (lambda a: np.sign(a) * np.abs(a) ** 1.5)(ar2(n, rng)),
         "drift": lambda: ar2(n, rng) * np.linspace(0.3, 2.0, n)}
runs = 200
for k, make in kinds.items():
    hits = {"shuf": 0, "surr": 0}
    for _ in range(runs):
        a = make()
        e = one_step_error(a)
        hits["shuf"] += e < min(one_step_error(rng.permutation(a)) for _ in range(19))
        hits["surr"] += e < min(one_step_error(surrogate(a, rng, 30)) for _ in range(19))
    for q in hits:
        num.set(f"rej.{k}.{q}", 100 * hits[q] / runs, ".0f")
lo, hi = wilson(10, 200)
num.set("rej.lo", 100 * lo, ".0f"); num.set("rej.hi", 100 * hi, ".0f")

# ---- 4. exponents from a record: how fast do neighbours part?
def parting(s, m, lag, dt, ahead=100, theiler=60, n=2000):
    E = delays(s, m, lag)
    N = len(E) - ahead
    pick = rng.permutation(N)[: min(n, N)]
    L, c = np.zeros(ahead), np.zeros(ahead)
    for a in pick:
        d = ((E[:N] - E[a]) ** 2).sum(axis=1)
        d[max(0, a - theiler) : a + theiler] = np.inf
        j = int(np.argmin(d))
        g = np.sqrt(((E[a : a + ahead] - E[j : j + ahead]) ** 2).sum(axis=1))
        ok = g > 0
        L[ok] += np.log(g[ok]); c[ok] += 1
    return dt * np.arange(ahead), L / c
x = record("storm", 20000, rng)[:, 0]
cols = {}
for tag, f in (("clean", 0.0), ("n1", 0.01), ("n5", 0.05)):
    t, cols[tag] = parting(x + f * x.std() * rng.standard_normal(len(x)), 5, 6, 0.02, 200)
    k = (t > 0.6) & (t < 2.2)
    num.set(f"ros.{tag}", np.polyfit(t[k], cols[tag][k], 1)[0], ".2f")
# how much does the slope depend on choices that nobody can defend? other lags, stretches of time and exclusions
for tag, f in (("clean", 0.0), ("n5", 0.05)):
    y, sl = x + f * x.std() * rng.standard_normal(len(x)), []
    for lag in (4, 6, 9):
        for near in (60, 150):
            tg, g = parting(y, 5, lag, 0.02, 200, near, 1000)
            for a, b in ((0.3, 1.2), (0.6, 2.2), (1.0, 2.6)):
                k = (tg > a) & (tg < b)
                sl.append(np.polyfit(tg[k], g[k], 1)[0])
    num.set(f"ros.{tag}.lo", min(sl), ".2f"); num.set(f"ros.{tag}.hi", max(sl), ".2f"); num.set("ros.ways", len(sl), "d")
tw, cw = parting(two_rhythms(20000, rng), 5, 3, 1.0, 60, 40)
num.set("ros.two", np.polyfit(tw[1:41], cw[1:41], 1)[0], ".3f")
z = ar2(20000, rng)
t2, cz = parting(z, 5, 2, 1.0, 60, 40)
k = (t2 >= 1) & (t2 <= 8)
num.set("ros.ar", np.polyfit(t2[k], cz[k], 1)[0], ".2f")
table("l20_ros", t=t, **{k: v for k, v in cols.items()})
table("l20_rosar", t=t2, g=cz, w=cw)

# ---- 5. the Sun
s = np.array([float(q["number"]) for q in csv.DictReader(open(DATA / "sunspots.csv"))])
for tag, v in (("raw", s), ("root", np.sqrt(s))):
    e = one_step_error(v)
    es = np.array([one_step_error(surrogate(v, rng)) for _ in range(99)])
    num.set(f"sun.{tag}.e", e, ".3f"); num.set(f"sun.{tag}.med", np.median(es), ".3f"); num.set(f"sun.{tag}.min", es.min(), ".3f")
    num.set(f"sun.{tag}.rank", int(np.sum(es <= e)) + 1, "d")
es = np.array([one_step_error(ruled(s, rng)) for _ in range(99)])
num.set("sun.ruled.med", np.median(es), ".3f"); num.set("sun.ruled.min", es.min(), ".3f")
up = np.mean(np.diff(s) > 0)
num.set("sun.up", 100 * up, ".0f")
ups = np.array([np.mean(np.diff(surrogate(s, rng)) > 0) for _ in range(99)])
num.set("sun.upmed", 100 * np.median(ups), ".0f"); num.set("sun.uplo", 100 * ups.min(), ".0f")
num.set("sun.rises", int(np.sum(np.diff(s) > 0)), "d"); num.set("sun.falls", int(np.sum(np.diff(s) < 0)), "d")
num.set("sun.changes", len(s) - 1, "d")
upr = np.array([np.mean(np.diff(ruled(s, rng)) > 0) for _ in range(99)])
num.set("sun.ruled.uplo", 100 * upr.min(), ".0f")
# the same two tests on records for which the answer is known: the straight-line rule fitted to the Sun, run with chance
false = {"surr": 0, "ruled": 0}
for _ in range(200):
    v = ruled(s, rng)
    e = one_step_error(v)
    false["surr"] += e < min(one_step_error(surrogate(v, rng)) for _ in range(19))
    false["ruled"] += e < min(one_step_error(ruled(v, rng)) for _ in range(19))
for k, h in false.items():
    num.set(f"sun.false.{k}", 100 * h / 200, ".0f")
# a straight-line rule with lopsided kicks: how often does it rise?
q = rng.exponential(1.0, 1_000_003)
num.set("lop.up", 100 * np.mean(np.diff(q[3:] + 0.75 * q[2:-1] + 0.5 * q[1:-2] + 0.25 * q[:-3]) > 0), ".1f")
table("l20_sunsur", y=np.arange(1700, 2009), a=s, b=surrogate(s, rng))

# ---- 6. Project 20.P: false alarms for three straight-line rules
rng = np.random.default_rng(2002)
def ar1(a, kick, n=200):
    e = kick(n + 300); x = np.zeros(n + 300)
    for i in range(1, n + 300):
        x[i] = a * x[i - 1] + e[i]
    return x[300:]
for tag, a, kick in (("a", 0.5, rng.standard_normal), ("b", 0.98, rng.standard_normal), ("c", 0.5, lambda k: rng.exponential(1.0, k) - 1.0)):
    h = 0
    for _ in range(200):
        v = ar1(a, kick)
        h += one_step_error(v) < min(one_step_error(surrogate(v, rng, 30)) for _ in range(19))
    num.set(f"proj.{tag}", 100 * h / 200, ".0f")

snippet("shuffle_test", '''
import random

def error(x):                                # forecast each from the most similar one
    total = 0.0
    for i in range(len(x) - 1):
        others = (k for k in range(len(x) - 1) if k != i)
        j = min(others, key=lambda k: abs(x[k] - x[i]))
        total += (x[j + 1] - x[i + 1]) ** 2
    return (total / (len(x) - 1)) ** 0.5

random.seed(5)
x, record = 0.37, []
for year in range(200):
    record.append(x + random.gauss(0, 0.03))      # a pond at r = 4, badly measured
    x = 4 * x * (1 - x)

mine = error(record)
others = sorted(error(random.sample(record, 200)) for i in range(19))
print(f"record {mine:.3f}   shuffled copies from {others[0]:.3f} to {others[-1]:.3f}")
print("better than all 19" if mine < others[0] else "not out of the ordinary")
''')
num.write()
