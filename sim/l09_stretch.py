"""Lesson 9. Stretch and fold: the doubling map, binary digits, coin tosses, and rounding."""
from fractions import Fraction
import numpy as np
from dsutil import Numbers, grouped, hist_steps, orbit, pond, snippet, table

num = Numbers("l09")
rng = np.random.default_rng(901)

# ---- a crowd of starting points inside a thousandth of the interval
x = 0.3 + 0.001 * rng.random(20000)
for n in range(0, 13):
    if n in (0, 5, 8, 12):
        hist_steps(f"l09_crowd{n}", x, 100, 0, 1)
        num.set(f"crowd.w{n}", x.max() - x.min(), ".3f")
    x = (2 * x) % 1.0

# ---- the pond at r = 4 as a coin
N = 1_000_000
x, heads = 0.123456789, np.empty(N, dtype=np.int8)
for i in range(N):
    heads[i] = x > 0.5
    x = 4 * x * (1 - x)
num.set("coin.n", grouped(N))
num.set("coin.heads", 100 * heads.mean(), ".2f")
code = heads[:-2] * 4 + heads[1:-1] * 2 + heads[2:]
c = np.bincount(code, minlength=8) / len(code)
num.set("coin.min3", 100 * c.min(), ".2f")
num.set("coin.max3", 100 * c.max(), ".2f")
num.set("coin.first", "".join("H" if h else "T" for h in heads[:20]))

# ---- exact formula for the pond at 4
t = 0.11
y = np.sin(np.pi * t) ** 2
z = orbit(lambda x: pond(x, 4.0), y, 5)
for n in range(6):
    num.set(f"exact.{n}", z[n], ".4f")

# ---- rounding: how long two computations of the same orbit agree (double and extended by fractions)
d, e = 0.3, Fraction(3, 10)
n = 0
from decimal import Decimal, getcontext
getcontext().prec = 120
e = Decimal("0.3")
gap = []
for n in range(120):
    gap.append(abs(d - float(e)))
    d = 4 * d * (1 - d)
    e = 4 * e * (1 - e)
gap = np.array(gap)
num.set("round.n", int(np.argmax(gap > 0.1)), "d")

g = np.linspace(0, 1, 201)
table("l09_tent", x=g, y=1 - np.abs(1 - 2 * g), p=4 * g * (1 - g))

snippet("doubling_map", '''
from fractions import Fraction

x = 0.1                              # an ordinary computer number
y = Fraction(1, 10)                  # the exact fraction one tenth
for n in range(61):
    if n in (0, 1, 2, 3, 4, 20, 40, 50, 55, 60):
        print(n, x, y)
    x = (2 * x) % 1.0
    y = (2 * y) % 1
''')
num.write()
