"""Lesson 3. Flows on a line: logistic growth, blow-up, and what small steps do to an answer."""
import numpy as np
from dsutil import Numbers, orbit, sci, snippet, table

num = Numbers("l03")
f = lambda x: x * (1 - x)
exact = lambda x0, t: x0 * np.exp(t) / (1 - x0 + x0 * np.exp(t))

t = np.linspace(0, 8, 161)
table("l03_growth", t=t, a=exact(0.02, t), b=exact(0.2, t), c=exact(0.6, t), d=exact(1.6, t), e=exact(1.3, t))
g = np.linspace(-0.25, 1.35, 81)
table("l03_f", x=g, y=f(g))
num.set("half", np.log(0.9 / 0.1), ".2f")

# ---- cooling cup
num.set("cup.10", 20 + 70 * np.exp(-0.5), ".1f")
num.set("cup.20", 20 + 70 * np.exp(-1.0), ".1f")
num.set("cup.60", 20 + 70 * np.exp(-3.0), ".1f")


def euler(x, h, n):
    for _ in range(n):
        x = x + h * f(x)
    return x


def rk4(x, h, n):
    for _ in range(n):
        a = f(x)
        b = f(x + h * a / 2)
        c = f(x + h * b / 2)
        d = f(x + h * c)
        x = x + h * (a + 2 * b + 2 * c + d) / 6
    return x


x0, T = 0.1, 2.0
num.set("true", exact(x0, T), ".6f")
for h in (0.5, 0.25, 0.125, 0.0625):
    n = int(round(T / h))
    k = str(h).replace(".", "")
    num.set(f"eu.{k}", sci(abs(euler(x0, h, n) - exact(x0, T)), 2))
    num.set(f"rk.{k}", sci(abs(rk4(x0, h, n) - exact(x0, T)), 2))
# two Euler steps by hand, h = 0.5
a = x0 + 0.5 * f(x0)
b = a + 0.5 * f(a)
num.set("hand.1", a, ".4f")
num.set("hand.2", b, ".4f")
num.set("hand.t", exact(x0, 1.0), ".4f")
# one Runge-Kutta step, h = 1
k1 = f(x0); k2 = f(x0 + k1 / 2); k3 = f(x0 + k2 / 2); k4 = f(x0 + k3)
for i, k in enumerate((k1, k2, k3, k4), 1):
    num.set(f"rkhand.k{i}", k, ".4f")
num.set("rkhand.x", x0 + (k1 + 2 * k2 + 2 * k3 + k4) / 6, ".4f")

# ---- steps that are too large invent chaos
for tag, h in (("a", 0.5), ("b", 2.2), ("c", 2.8)):
    z = orbit(lambda x: x + h * f(x), 0.1, 40)
    table(f"l03_big_{tag}", t=h * np.arange(41), x=z)
    num.set(f"big.max{tag}", z[5:].max(), ".2f")
    num.set(f"big.min{tag}", z[5:].min(), ".2f")

snippet("euler_growth", '''
def f(x):
    return x * (1 - x)              # rate of change: logistic growth

for h in (0.5, 2.2, 2.8):           # length of a time step
    x = 0.1
    for step in range(200):         # let it settle
        x = x + h * f(x)
    line = []
    for step in range(6):
        x = x + h * f(x)
        line.append(f"{x:.3f}")
    print(h, " ".join(line))
''')
num.write()
