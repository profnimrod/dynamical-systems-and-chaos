"""Recomputes a selection of the numbers printed in the course by a second route: exact formulas, other algorithms, or
SciPy's own solvers, with no use of dsutil.py or learn.py. Compares them with the files data/num_*.tex and
writes the result to data/checks.txt.
    python3 sim/checks.py        (about two minutes)"""
import itertools
import re
from math import acos, asin, cos, exp, log, log10, pi, sin, sqrt
from pathlib import Path
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq
from scipy.special import comb, ellipk

ROOT = Path(__file__).resolve().parents[1]
Q = {}
for f in (ROOT / "data").glob("num_*.tex"):
    for line in f.read_text().splitlines():
        m = re.match(r"\\dsset\{(.*?)\}\{(.*)\}$", line)
        Q[m[1]] = m[2].replace("\\,", "").replace(">", "")
done, bad, lines = 0, [], []


def num(k):
    s = Q[k]
    m = re.match(r"(-?[\d.]*)\\times10\^\{(-?\d+)\}", s)
    return float(m[1]) * 10 ** int(m[2]) if m else float(re.sub(r"^10\^\{(\d+)\}$", lambda t: "1e" + t[1], s))


def check(what, printed, value, tol):
    """`printed` is a key or a number typed in the text; tol is the largest difference allowed."""
    global done
    p = num(printed) if isinstance(printed, str) else printed
    done += 1
    ok = abs(p - value) <= tol
    if not ok:
        bad.append(what)
    lines.append(f"{'ok ' if ok else 'BAD'} {what:66s} printed {p:<12.6g} here {value:.6g}")
    print(lines[-1])


flow = lambda f, u, T, t=None, **k: solve_ivp(lambda s, q: f(q), (0, T), u, method="DOP853", rtol=1e-10, atol=1e-12, t_eval=t, **k)
pond = lambda r: (lambda x: r * x * (1 - x))
def iterate(f, x, n):
    for _ in range(n):
        x = f(x)
    return x

# ---- Part I
check("1  drug, day 3", "l01.dose.3", 250 * (1 - 0.6**3), 0.05)
check("1  answer 7, steps from 1e-12", 48, 11 * 22 / 5, 0.5)
check("2  fixed point of the cosine", "l02.cos.star", brentq(lambda x: cos(x) - x, 0, 1), 1e-6)
check("2  two-cycle at r = 3.2, product of slopes", "l02.two.prod", 4 + 2 * 3.2 - 3.2**2, 0.005)
check("2  answer 4, Newton's third step", 1.709976, iterate(lambda x: (2 * x + 5 / x**2) / 3, 2.0, 3), 6e-7)
check("3  one Runge-Kutta step by hand", "l03.rkhand.x", 0.1 + (0.09 + 2 * 0.124 + 2 * 0.1357 + 0.1802) / 6, 6e-5)
check("3  logistic growth at t = 1 from 0.1", "l03.hand.t", 1 / (1 + 9 * exp(-1)), 6e-5)
for k, h in (("26", 0.26), ("251", 0.251), ("2501", 0.2501)):
    check(f"4  time from 0.75 to 0 with harvest {h}", f"l04.T.{k}", quad(lambda x: 1 / (h - x * (1 - x)), 0, 0.75, points=[0.5], limit=400)[0], 0.06)
check("4  end of the lower branch of the switch", "l04.fold.c", 2 / (3 * sqrt(3)), 6e-5)

# ---- Part II
for k, a in (("T2", 2.0), ("T02", 0.2)):
    check(f"5  pendulum of size {a}: elliptic integral", f"l05.pend.{k}", 4 * ellipk(sin(a / 2) ** 2), 0.006)
lv = lambda u: [u[0] * (1 - u[1]), u[1] * (u[0] - 1)]
s = flow(lv, [num("l05.max.x"), 1.0], 40, dense_output=True)
y = lambda t: s.sol(t)[1] - 1
g = np.linspace(0.5, 39, 4000); z = np.array([y(t) for t in g]); up = [brentq(y, g[i], g[i + 1]) for i in np.flatnonzero((z[:-1] < 0) & (z[1:] >= 0))]
check("5  period of the large predator-prey cycle", "l05.T.big", float(np.mean(np.diff(up))), 0.02)
check("6  answer 7", 0.9, sqrt(0.81), 1e-12)
for mu, k in ((0.1, "01"), (1.0, "1"), (5.0, "5"), (20.0, "20")):
    r = solve_ivp(lambda t, q: [q[1], mu * (1 - q[0] ** 2) * q[1] - q[0]], (0, 260), [2, 0], method="LSODA", rtol=1e-10, atol=1e-12,
                  events=lambda t, q: q[0]).t_events[0]
    check(f"7  Van der Pol, period for mu = {mu}", f"l07.vdp.T{k}", float((r[-1] - r[-5]) / 2), 0.006)

# ---- Part III
def cyc(r, k):                                              # product of slopes round the stable cycle, by Newton's method
    x = iterate(pond(r), 0.5, 4000)
    for _ in range(60):
        v, d = x, 1.0
        for _ in range(k):
            d *= r * (1 - 2 * v); v = r * v * (1 - v)
        x -= (v - x) / (d - 1)
    d = 1.0
    for _ in range(k):
        d *= r * (1 - 2 * x); x = r * x * (1 - x)
    return d
check("8  second doubling", "l08.r2", 1 + sqrt(6), 6e-6)
for k, key, lo, hi in ((4, "l08.r3", 3.47, 3.5440), (8, "l08.r4", 3.5500, 3.5644)):
    r = brentq(lambda r: cyc(r, k) + 0.99, lo, hi)              # just before the doubling, then carried to -1 by a straight line
    r2 = brentq(lambda r: cyc(r, k) + 0.98, lo, hi)
    check(f"8  end of period {k}", key, r + (r - r2), 2e-5)
check("8  start of the window of period three", "l08.win3", 1 + sqrt(8), 6e-6)
check("9  exact orbit at r = 4, fifth step", "l09.exact.5", sin(2**5 * asin(sqrt(num("l09.exact.0")))) ** 2, 0.02)
rng = np.random.default_rng(1)
for r, k in ((3.9, "l10.lam.39"), (3.83, "l10.lam.383"), (3.5, "l10.lam.35")):
    x = iterate(pond(r), rng.random(2000), 2000); a = 0
    for _ in range(4000):                                   # two copies a tiny distance apart, brought back at every step
        a = a + np.log(np.abs(pond(r)(x + 1e-9) - pond(r)(x)) / 1e-9); x = pond(r)(x)
    check(f"10 exponent at r = {r}, from the gap of two copies", k, float(np.mean(a)) / 4000, 0.002)
p4 = lambda x: 1 / (pi * sqrt(x * (1 - x)))
check("11 time below 0.1 at r = 4", "l11.below01", 200 / pi * asin(sqrt(0.1)), 0.06)
check("11 answer 2, above 0.9", 0.205, quad(p4, 0.9, 1)[0], 6e-4)
check("11 variance at r = 4", "l11.var4", quad(lambda x: (x - 0.5) ** 2 * p4(x), 0, 1)[0], 3e-4)
c = lambda x: 2.5 * x - x**3
x = iterate(c, rng.uniform(0.1, 1.5, 4000), 500); t = 0
for _ in range(2000):
    x = c(x); t = t + x
assert (x > 0).all()
check("11 average in the right-hand half of the cubic", "l11.cub.p", float(np.mean(t)) / 2000, 0.003)

# ---- Part IV
L = lambda q: [10 * (q[1] - q[0]), q[0] * (28 - q[2]) - q[1], q[0] * q[1] - 8 / 3 * q[2]]
J = lambda q: np.array([[-10, 10, 0], [28 - q[2], -1, -q[0]], [q[1], q[0], -8 / 3]])
u = flow(L, [1, 1, 20.0], 40).y[:, -1]
W, S = np.eye(3), np.zeros(3)
T, dT = 1500, 0.5
for _ in range(int(T / dT)):                                # the equations of small differences, with Gram-Schmidt
    s = solve_ivp(lambda t, v: np.concatenate([L(v[:3]), (J(v[:3]) @ v[3:].reshape(3, 3)).ravel()]), (0, dT), np.concatenate([u, W.ravel()]),
                  method="DOP853", rtol=1e-8, atol=1e-10)
    u = s.y[:3, -1]; W, R = np.linalg.qr(s.y[3:, -1].reshape(3, 3)); S += np.log(np.abs(np.diag(R)))
check("12 largest exponent of Lorenz's equations", "l12.lam1", S[0] / T, 0.01)
check("12 smallest exponent", "l12.lam3", S[2] / T, 0.02)
check("12 onset of instability", "l12.rH", 10 * (10 + 8 / 3 + 3) / (10 - 8 / 3 - 1), 0.006)
check("12 answer 5", 12.7, log(1e5) / 0.906, 0.05)
v = np.array([0.1, 0.1]); M, S2 = np.eye(2), np.zeros(2)
for k in range(200000):
    M, R = np.linalg.qr(np.array([[-2.8 * v[0], 1], [0.3, 0]]) @ M); S2 += np.log(np.abs(np.diag(R))); v = np.array([1 - 1.4 * v[0] ** 2 + v[1], 0.3 * v[0]])
S2 /= 200000
check("13 exponents of Henon's map: the larger", "l13.hen.l1", S2[0], 0.004)
check("13 their sum is ln 0.3", num("l13.hen.l1") + num("l13.hen.l2"), log(0.3), 0.0012)
check("13 dimension from them", "l13.hen.ky", 1 + S2[0] / -S2[1], 0.003)
check("13 answer 6", 0.222, -log10(0.6), 5e-4)
# the struck rotor of the cover, by another route: 60 000 starts of its own, and the kind of motion read from the average
# turning over the last 240 of 3000 blows and from the spread of the speed, in place of a search for a repeat
def rotor_kind(x, v):
    x, v = x.copy(), v.copy(); vs = []
    for i in range(3000):
        if i == 2760: xa = x.copy()
        v = 0.95 * v - 2.5 * np.sin(x); x = x + v
        if i >= 2760: vs.append(v)
    return np.round((x - xa) / (2 * pi)).astype(int), np.std(vs, axis=0) < 1e-6          # turns in 240 blows; the same speed at every blow?
g13 = np.random.default_rng(41); hx13, hv13 = 3.95 / 6.4 * 2 * pi, 2.83 / 2.62 * 3.3 * pi
x13, v13 = g13.uniform(-hx13, hx13, 60000), g13.uniform(-hv13, hv13, 60000)
tn, st = rotor_kind(x13, v13)
check("13 struck rotor: per cent of starts that end at rest", "l13.rotor.rest", 100 * np.mean((tn == 0) & st), 1.3)
check("13 struck rotor: per cent that end rocking", "l13.rotor.rock", 100 * np.mean((tn == 0) & ~st), 1.3)
check("13 struck rotor: per cent that go round once between blows", "l13.rotor.once", 100 * np.mean((abs(tn) == 240) & st), 1.3)
check("13 struck rotor: per cent that go round in a rhythm of several blows", "l13.rotor.rhythm", 100 * np.mean((tn != 0) & ~st), 1.0)
check("13 struck rotor: per cent that go round twice between blows", "l13.rotor.twice", 100 * np.mean((abs(tn) == 480) & st), 0.7)
f13 = {}
for key, e in (("1", 0.1), ("2", 0.01), ("3", 0.001), ("4", 0.0001)):
    a13 = g13.uniform(0, 2 * pi, 60000); t2, s2 = rotor_kind(x13 + e * np.cos(a13), v13 + e * np.sin(a13))
    f13[key] = np.mean((t2 != tn) | (s2 != st))
    check(f"13 struck rotor: per cent whose kind changes when moved by {e:g}", f"l13.rotor.unc.{key}", 100 * f13[key], 1.2)
check("13 struck rotor: its power, from the three smaller errors", "l13.rotor.alpha", log10(f13["2"] / f13["4"]) / 2, 0.006)
check("13 struck rotor: per cent of the doubt removed by 1000 times the precision", "l13.rotor.saved", 100 * (1 - f13["4"] / f13["1"]), 2.0)

# ---- Part V
def rule(n, row):
    b = f"{n:08b}"
    return "".join(b[7 - int(row[i - 1] + row[i] + row[(i + 1) % len(row)], 2)] for i in range(len(row)))
r90 = "0" * 60 + "1" + "0" * 60
for _ in range(40):
    r90 = rule(90, r90)
check("15 rule 90 after 40 steps is Pascal's triangle mod 2", sum(map(int, r90)), sum(comb(40, k, exact=True) % 2 for k in range(41)), 0)
def longest(n, w):
    f, best = {"".join(s): rule(n, "".join(s)) for s in itertools.product("01", repeat=w)}, 0
    seen = set()
    for s in f:
        path = {}
        while s not in seen and s not in path:
            path[s] = len(path); s = f[s]
        if s in path:
            best = max(best, len(path) - path[s])
        seen.update(path)
    return best
for n in (30, 90, 184):
    check(f"15 longest cycle of rule {n} on 14 cells", f"l15.cyc.{n}.14", longest(n, 14), 0)
row = "".join(rng.permutation(list("1" * 700 + "0" * 300)))
for _ in range(1000):
    row = rule(184, row)
check("15 flow of traffic at density 0.7", 0.3, sum(a == "1" and b == "0" for a, b in zip(row, row[1:] + row[0])) / 1000, 1e-9)
for K in (3, 4):
    check(f"16 damage for K = {K}, fixed point of the average rule", f"l16.dam.th{K}", 100 * iterate(lambda d: (1 - (1 - d) ** K) / 2, 0.5, 200), 0.1)
src = (ROOT / "sim" / "l16_boolean.py").read_text()         # the list of arrows is data; everything done with it here is separate
box = {}
exec(src[src.index("plus = ["): src.index("A = np.zeros((11, 11)")], box)
nodes = sorted({q for e in box["plus"] + box["minus"] for q in e})
def nxt(on):
    f = {n: sum(a in on for a, b in box["plus"] if b == n) - sum(a in on for a, b in box["minus"] if b == n) for n in nodes}
    return frozenset(n for n in nodes if f[n] > 0 or (f[n] == 0 and n in on))
end = {}
for k in range(12):
    for on in itertools.combinations(nodes, k):
        s = frozenset(on)
        for _ in range(60):
            s = nxt(s)
        end[s] = end.get(s, 0) + 1
B = sorted(end.values(), reverse=True)
check("16 yeast: number of end states", "l16.yeast.n", len(B), 0)
check("16 yeast: largest basin", "l16.yeast.big", B[0], 0)
check("16 yeast: the other basins (as a sum of squares)", 151**2 + 109**2 + 81 + 49 + 49 + 1, sum(b * b for b in B[1:]), 0)
check("17 time between slips at 1.05", "l17.slip.T105", quad(lambda p: 1 / (1.05 - sin(p)), 0, 2 * pi, limit=300)[0], 0.06)
check("17 lead when locked at 0.8, degrees", "l17.lock.phi", asin(0.8) * 180 / pi, 0.5)
w = np.tan(pi * (rng.permutation(4000) + 0.5) / 4000 - pi / 2) * 0.5; th = rng.uniform(0, 2 * pi, 4000); R = []
for k in range(6000):                                       # small Euler steps in place of Runge-Kutta
    m = np.mean(np.exp(1j * th)); th = th + 0.02 * (w + 2.0 * np.abs(m) * np.sin(np.angle(m) - th))
    if k > 3000: R.append(abs(m))
check("17 order of 4000 clocks at K = 2", "l17.rth.20", float(np.mean(R)), 0.02)

# ---- Parts VI and VII
sun = np.array([float(l.split(",")[1]) for l in (ROOT / "data" / "sunspots.csv").read_text().split()[1:]])
check("18 sunspots: mean", "l18.sun.mean", sun.mean(), 0.5)
check("18 sunspots: correlation at 11 years", "l18.sun.r11", float(np.corrcoef(sun[11:], sun[:-11])[0, 1]), 0.03)
check("20 share of years in which the number rises", "l20.sun.up", 100 * np.mean(np.diff(sun) > 0), 0.6)
check("20 answer 2", 0.87, 1 - 0.95**40, 0.006)
A = np.array([8, 6, 4.6, 3.4]); check("21 answer 1", 0.754, A @ [6, 4.6, 3.4, 2.6] / (A @ A), 5e-4)
check("21 answer 2, period", 5.5, 2 * pi * 0.5 / acos(1.6 / (2 * sqrt(0.9))), 0.05)
for a, k in ((0.5, "05"), (1.0, "10"), (2.0, "20"), (2.6, "26")):
    check(f"22 pendulum of size {a}: elliptic integral", f"l22.pen.t{k}", 4 * ellipk(sin(a / 2) ** 2), 0.006)
    if a < 2.5:
        p, q = num("l22.pen.x"), num("l22.pen.x3")          # from energy: v^2/2 = p(x^2 - a^2)/2 + q(x^4 - a^4)/4 at speed v
        v2 = lambda x: p * (x * x - a * a) + q * (x**4 - a**4) / 2
        T = 4 * quad(lambda s: a * cos(s) / sqrt(v2(a * sin(s))), 0, pi / 2)[0]
        check(f"22 the same swing under the equation found", f"l22.pen.f{k}", T, 0.03)
check("23 answer 4, starting error in ten-thousandths", 2.6, 1e4 * 0.4 * exp(-0.906 * num("l23.size.300")), 0.06)
check("23 answer 5", 1.65, 9.9 / 6, 1e-9)
m, first, far = int(num("sun.lin.m")), int(num("sun.first")) - 1700, 5
err, eleven = [], []
for now in range(first, first + int(num("sun.n"))):          # the straight-line rule by the normal equations
    X = np.array([np.r_[1, sun[i - m : i]] for i in range(m, now)]); b = np.linalg.solve(X.T @ X, X.T @ sun[m:now]); h = list(sun[:now])
    for _ in range(far):
        h.append(b @ np.r_[1, h[-m:]])
    err.append(np.array(h[-far:]) - sun[now : now + far]); eleven.append(sun[now - 11 : now - 11 + far] - sun[now : now + far])
rms = lambda e: np.sqrt(np.mean(np.square(e), axis=0)) / sun.std()
for q in (1, 3, 5):
    check(f"24 straight-line rule for the Sun, {q} years ahead", f"sun.linear{q}", rms(err)[q - 1], 0.006)
check("24 eleven years before, 1 year ahead", "sun.last1", rms(eleven)[0], 0.006)
check("24 answer 4", 3.2, 0.1 / sqrt(0.09 / 90), 0.05)
assert Q["sun.eq.back"] == "1, 2, 9"                          # typed in a table of Lesson 24

# ---- added in the revision: the corrected statements, their counterexamples and their exercises
def pair(r, a, b, n):
    for _ in range(n):
        a, b = r * a * (1 - a), r * b * (1 - b)
    return a, b
a42, b42 = pair(3.9, 0.2, 0.200001, 42)
check("1  year 42 of the first pond", "l01.part.a42", a42, 0.006); check("1  year 42 of the second pond", "l01.part.b42", b42, 0.006)
check("1  from 200 mg, days to 5 per cent of the final level", 3, np.ceil(log(12.5 / 50) / log(0.6)), 0)
check("2  the pond at r = 3 after 10 000 years", 0.0024, abs(iterate(pond(3.0), 2 / 3 + 0.1, 10000) - 2 / 3), 6e-5)
for e in (0.01, -0.07):
    check(f"2  two steps at r = 3 from an error of {e}", e - 18 * e**3 - 27 * e**4, iterate(pond(3.0), 2 / 3 + e, 2) - 2 / 3, 1e-14)
sim = np.random.default_rng(40)
x = np.zeros((4000, 400))
for i in range(1, 400):
    x[:, i] = 0.6 * x[:, i - 1] + sqrt(1 - 0.36) * sim.standard_normal(4000)
check("4  answer 8, standard error of 100 linked readings", 0.010, 0.05 * x[:, 300:].mean(axis=1).std(), 0.0006)
M = np.array([[0.5, -2], [0.28, 0.5]])
check("6  size of the eigenvalues in the warning", 0.9, abs(np.linalg.eigvals(M)[0]), 1e-12); check("6  what that matrix does to (0, 1)", 2.06, np.linalg.norm(M @ [0, 1]), 0.005)
check("6  answer 7, c = 0.7483", 0.9, np.hypot(0.7483, 0.5), 1e-4)
f9 = lambda t, q: [q[1], -sin(q[0]) - 0.5 * q[1] + 0.9 * cos(2 * t / 3), q[3], -cos(q[0]) * q[2] - 0.5 * q[3], q[5], -cos(q[0]) * q[4] - 0.5 * q[5]]
u = [num("l07.strobe.x"), num("l07.strobe.v")]
for _ in range(30):                                          # settle, then carry two small arrows round one period of the force
    u = solve_ivp(f9, (0, 3 * pi), [*u, 1, 0, 0, 1], method="DOP853", rtol=1e-11, atol=1e-12).y[:, -1]; M, u = u[2:].reshape(2, 2).T, u[:2]
check("7  multipliers of the driven pendulum", "l07.strobe.size", abs(np.linalg.eigvals(M)[0]), 6e-4); check("7  their product", "l07.strobe.det", np.linalg.det(M), 6e-5)
from fractions import Fraction
root = Fraction(665857, 470832)                              # sqrt(2) to twelve figures
for n in (400,):
    s = sorted(k * root % 1 for k in range(n)); check("7  largest gap after 400 turns", f"l07.two.gap{n}", float(max(q - p for p, q in zip(s, s[1:] + [s[0] + 1]))), 6e-4)
check("7  answer 7, turns before 1.4142 repeats", 5000, Fraction(14142, 10000).denominator, 0)
P = np.polynomial.Polynomial
def third(r):
    x = P([0, 1])
    for _ in range(3):
        x = r * x * (1 - x)
    return x
rc = 1 + sqrt(8); F = third(rc); at = min((z.real for z in (F.deriv() - 1).roots() if abs(z.imag) < 1e-6 and abs(F(z.real) - z.real) < 1e-6), key=lambda z: abs(z - 0.51))
turn, push = F.deriv(2)(at) / 2, (third(rc + 1e-6)(at) - third(rc - 1e-6)(at)) / 2e-6
for tag, mu in (("3", 1e-3), ("4", 1e-4), ("5", 1e-5)):
    check(f"8  passage of the bottleneck, {mu:g} below the window", f"l08.quiet.est{tag}", 3 * pi / sqrt(abs(turn * push) * mu), 0.6)
check("8  last step of the figure of doublings", 0.0044, num("l08.gap5"), 6e-5)
least = lambda k, n: next(j for j in range(1, n + 1) if (k * 2**j - k) % (2**n - 1) == 0)
check("9  answer 4, points of least period ten", 990, sum(least(k, 10) == 10 for k in range(1023)), 0)
check("10 digits in a rare yes", 0.081, -0.01 * log(0.01, 2) - 0.99 * log(0.99, 2), 5e-4)
g = (np.arange(4096) + 0.5) / 4096
lev = [np.sin(pi * 2**j * g) ** 2 - 0.5 for j in range(6)]
check("11 largest covariance between years, lags 1 to 5", 0, max(abs(np.mean(lev[0] * q)) for q in lev[1:]), 1e-12)
check("11 variance of an average of six years", 1 / 48, np.mean(np.mean(lev, axis=0) ** 2), 1e-12)
check("11 answer 8", 3, 1 + 2 * sum((1 - k / 1e6) * 0.5**k for k in range(1, 60)), 1e-4)
check("12 radius of the ball", "l12.bound", 38 * sqrt(4 / 3), 0.06)
L = lambda q: np.array([10 * (q[1] - q[0]), q[0] * (28 - q[2]) - q[1], q[0] * q[1] - 8 / 3 * q[2]])
far = []
for s in sim.normal(0, 60, (12, 3)):
    o = flow(L, s, 12, np.linspace(6, 12, 600)).y; far.append(np.sqrt(o[0] ** 2 + o[1] ** 2 + (o[2] - 38) ** 2).max())
check("12 all of twelve far starts are inside it from t = 6 on", 1, float(max(far) < 44), 0)
def rk(q, h, n):
    out = [q]
    for _ in range(n):
        a = L(q); b = L(q + h / 2 * a); c = L(q + h / 2 * b); d = L(q + h * c); q = q + h / 6 * (a + 2 * b + 2 * c + d); out.append(q)
    return np.array(out)
q0 = np.array([1.0, 1.0, 20.0]); g = np.linalg.norm(rk(q0, 0.01, 1500) - rk(q0, 0.005, 3000)[::2], axis=1)
check("12 steps of 0.01 and 0.005 part", "l12.step.t", 0.01 * np.argmax(g > 5), 0.06)
q = sim.normal(0, 5, (2, 100000)); c = np.cos(sim.uniform(0, 7, 100000)); E = q[0] ** 2 + q[0] * q[1] + q[1] ** 2
check("12 answer 8, rate less its bound is never positive", 1, float(np.all((2 * q[0] + q[1]) * q[1] + (q[0] + 2 * q[1]) * (-q[0] - q[1] + c) <= -E + 2 * np.sqrt(E) + 1e-9)), 0)
z = [iterate(lambda x: 1 - 1.4 * x * x, 0.1, 4000)]
for _ in range(32): z.append(1 - 1.4 * z[-1] ** 2)
check("13 answer 4, after 16 steps", 0.0026, abs(z[16] - z[0]), 6e-5); check("13 answer 4, after 32 steps", 0, abs(z[32] - z[0]), 1e-12)
check("13 answer 4, slopes round the cycle", 0.417, abs(np.prod([2.8 * v for v in z[:32]])), 6e-4)
check("14 chance that 100 members miss an event of 1 per cent", 0.37, 0.99**100, 0.005); check("14 answer 3(c)", 36, 100 * 0.98**50, 0.5)
u = np.sort(sim.uniform(size=(40000, 40)), axis=1); v = sim.uniform(size=40000)
check("14 ranks 5 to 36 of 40", 76, 100 * np.mean((v > u[:, 4]) & (v < u[:, 35])), 1.0)
for part, key in ((0.8, "l14.cov.exp"), (0.5, "l14.cov50.exp"), (0.95, "l14.cov95.exp")):
    lo, hi = np.quantile(u, [0.5 - part / 2, 0.5 + part / 2], axis=1); check(f"14 honest score of the {100 * part:.0f} per cent range", key, 100 * np.mean((v > lo) & (v < hi)), 1.1)
row, ok = {0}, True
for n in range(1, 65):                                       # rule 90 on an endless row, against Pascal's triangle
    row = {i for i in {j + d for j in row for d in (-1, 1)} if (i - 1 in row) != (i + 1 in row)}
    ok &= row == {2 * k - n for k in range(n + 1) if comb(n, k, exact=True) % 2}
check("15 rule 90 and Pascal's triangle, 64 steps", 1, float(ok), 0)
before = num("l16.proj.before"); check("16 project, five leaves", "l16.proj.after", (10 * before + 5) / 15, 0.008); check("16 project, knocks on the first ten", "l16.proj.same", before, 1e-9)
check("17 answer 3", 2 * pi / sqrt(0.44), quad(lambda x: 1 / (1.2 - sin(x)), 0, 2 * pi)[0], 1e-6)
near = lambda i, w: sun[max(0, i - w) : i + w + 1].max()
check("18 peaks of the Sun", "l18.sun.cycles", sum(sun[i] == near(i, 4) for i in range(1, 308)), 0); check("18 local maxima of the Sun", "l18.sun.maxima", sum(sun[i - 1] < sun[i] >= sun[i + 1] for i in range(1, 308)), 0)
check("20 share of rises with lopsided kicks", "l20.lop.up", 100 * 0.8**4, 0.2); check("20 the Sun rises in 127 years", 127, int(np.sum(np.diff(sun) > 0)), 0)
A = np.array([[0, 1], [-1, -0.1]]); from scipy.linalg import expm; A = expm(0.2 * A)
for i in range(2):
    for j in range(2):
        check(f"21 the bridge, entry {i + 1}{j + 1}", f"l21.A{i + 1}{j + 1}", A[i, j], 6e-5)
o = flow(lambda q: np.array([-0.1 * q[0], -q[1] + q[0] ** 2]), [2.0, 1.25 * 4], 10).y; check("21 the slow curve y = 1.25 x^2", 0, float(np.abs(o[1] - 1.25 * o[0] ** 2).max()), 1e-7)
x = sim.standard_normal(400000); y = x + sqrt(0.1) * sim.standard_normal(400000); w = 0.95 * x + sqrt(0.1) * sim.standard_normal(400000)
check("21 answer 4", 0.95 / 1.1, float(y @ w / (y @ y)), 0.004)
text = (ROOT / "code" / "find_the_pond.py").read_text().split("words =")[0]; space = {}; exec(text, space)
words = [space["now"] ** k for k in range(5)]
def path(all_small):
    kept, out = list(range(5)), []
    while True:
        out.append(len(kept)); S = np.column_stack([words[k] for k in kept]); size = np.sqrt((S * S).mean(axis=0)); c = np.abs(np.linalg.lstsq(S / size, space["after"], rcond=None)[0])
        if c.min() > 0.3: return out, kept
        kept = [k for k, v in zip(kept, c) if v > 0.3] if all_small else [k for i, k in enumerate(kept) if i != c.argmin()]
check("22 all small terms at once: 5, 3, 2 terms", 1, float(path(True) == ([5, 3, 2], [1, 2])), 0); check("22 one at a time: 5, 4, 3, 2 terms", 1, float(path(False) == ([5, 4, 3, 2], [1, 2])), 0)
h = lambda z: 4 * np.tanh(z) - 2 * np.tanh(2 * z)
check("23 a radius of zero", 0, float(np.abs(np.linalg.matrix_power(np.array([[4.0, -2], [8, -4]]), 2)).max()), 0); check("23 its second fixed point", 1.78, brentq(lambda z: h(z) - z, 1, 2), 0.005)
from scipy.optimize import least_squares
err = []
for k in range(12):                                          # the start of the noisy storm from 100 readings, by least squares
    s = flow(L, [*sim.normal(0, 5, 2), 25], 40, 20 + 0.02 * np.arange(100)).y; sd = np.array([7.9, 9.0, 8.6])[:, None]; y = s + 0.02 * sd * sim.standard_normal(s.shape)
    def miss(p, m): return ((flow(L, p, 0.02 * (m - 1) + 1e-9, 0.02 * np.arange(m)).y - y[:, :m]) / sd).ravel()
    p = y[:, 0]
    for m in (10, 30, 60, 100): p = least_squares(miss, p, args=(m,), x_scale=sd[:, 0]).x
    err.append(np.sqrt(np.mean(((flow(L, p, 1.98).y[:, -1] - s[:, -1]) / sd[:, 0]) ** 2)))
check("24 error of the estimated start, per cent of the spread", "l24.start.est", 100 * np.median(err), 0.12)

lines.append(f"\n{done} checks, {len(bad)} failed")
print(lines[-1], *bad, sep="\n   ")
(ROOT / "data" / "checks.txt").write_text("\n".join(lines) + "\n", newline="\n")
