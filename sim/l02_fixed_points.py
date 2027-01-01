"""Lesson 2. Fixed points, cobwebs, and how fast an orbit comes home."""
import numpy as np
from dsutil import Numbers, orbit, pieces, pond, sci, snippet, table

num = Numbers("l02")


def web(f, x0, n):
    """Corners of the cobweb diagram that starts on the axis at x0."""
    xs, ys, x = [x0], [0.0], x0
    for _ in range(n):
        y = f(x)
        xs += [x, y]
        ys += [y, y]
        x = y
    return np.array(xs), np.array(ys)


for tag, r, n in (("a", 2.8, 30), ("b", 3.2, 30)):
    pieces(f"l02_web_{tag}", [web(lambda x: pond(x, r), 0.1, n)])
g = np.linspace(0, 1, 101)
table("l02_curves", x=g, a=pond(g, 2.8), b=pond(g, 3.2))

# ---- four slopes at a fixed point placed at 0.5
for tag, a, x0, n in (("p", 0.6, 0.06, 9), ("m", -0.7, 0.06, 12), ("q", 1.5, 0.47, 6), ("w", -1.3, 0.44, 8)):
    pieces(f"l02_slope_{tag}", [web(lambda x: 0.5 + a * (x - 0.5), x0, n)])

# ---- the cosine key
c = orbit(np.cos, 1.0, 100)
star = c[-1]
num.set("cos.star", star, ".6f")
num.set("cos.slope", -np.sin(star), ".4f")
num.set("cos.perdigit", np.log(10) / -np.log(np.sin(star)), ".1f")
err = np.abs(c - star)
for n in (0, 1, 2, 3, 10, 20):
    num.set(f"cos.x{n}", c[n], ".4f")
    num.set(f"cos.e{n}", err[n], ".4f" if err[n] > 1e-3 else ".1e")
num.set("cos.e20s", sci(err[20], 2))
num.set("cos.e10s", sci(err[10], 2))
pieces("l02_cos", [web(np.cos, 0.1, 25)])
table("l02_coscurve", x=np.linspace(0, 1.2, 61), y=np.cos(np.linspace(0, 1.2, 61)))

# ---- the square root of two
s = [1.0]
for _ in range(5):
    s.append(0.5 * (s[-1] + 2 / s[-1]))
for n, v in enumerate(s):
    num.set(f"root.x{n}", v, ".10f")
    e = abs(v - np.sqrt(2))
    num.set(f"root.e{n}", sci(e, 1) if e > 1e-15 else "0")

# ---- slope exactly one: x -> x - x^3
x = 0.5
for n in range(1, 10001):
    x = x - x**3
    if n in (10, 100, 1000, 10000):
        num.set(f"slow.{n}", x, ".4f")
        num.set(f"slow.t{n}", 1 / np.sqrt(2 * n), ".4f")

# ---- the pond at 2.8 and at 3.2
r = 2.8
z = orbit(lambda x: pond(x, r), 0.15, 200)
num.set("p28.star", 1 - 1 / r, ".4f")
r = 3.2
A = (r + 1 + np.sqrt((r + 1) * (r - 3))) / (2 * r)
B = (r + 1 - np.sqrt((r + 1) * (r - 3))) / (2 * r)
num.set("two.hi", A, ".4f")
num.set("two.lo", B, ".4f")
num.set("two.sa", r * (1 - 2 * A), ".3f")
num.set("two.sb", r * (1 - 2 * B), ".3f")
num.set("two.prod", r * r * (1 - 2 * A) * (1 - 2 * B), ".2f")
num.set("p32.star", 1 - 1 / r, ".4f")

snippet("cosine_key", '''
from math import cos

x = 1.0
for press in range(1, 61):
    x = cos(x)
    if press in (1, 2, 3, 10, 20, 40, 60):
        print(press, f"{x:.10f}")
''')
num.write()
