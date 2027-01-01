"""Lesson 5. The phase plane: predators and prey, a pendulum, and Euler's method on a loop."""
import numpy as np
from dsutil import Numbers, arrows, pieces, rk4, snippet, table

num = Numbers("l05")
lv = lambda u: np.array([u[0] * (1 - u[1]), u[1] * (u[0] - 1)])
E = lambda x, y: x - np.log(x) + y - np.log(y)

# ---- 1. loops
curves = []
for x0 in (1.25, 1.6, 2.1, 2.8):
    s = rk4(lv, [x0, 1.0], 0.005, 2000, 10)
    back = np.where((s[1:-1, 1] < 1) & (s[2:, 1] >= 1))[0]
    curves.append((s[: back[0] + 4, 0], s[: back[0] + 4, 1]))
pieces("l05_loops", curves)
s = rk4(lv, [2.1, 1.0], 0.005, 4000, 10)
table("l05_time", t=0.05 * np.arange(len(s)), x=s[:, 0], y=s[:, 1])
# period and averages on the loop through (2.1, 1)
h = 0.0005
s = rk4(lv, [2.1, 1.0], h, 60000)
up = np.where((s[:-1, 1] < 1) & (s[1:, 1] >= 1))[0]
cross = [i + (1 - s[i, 1]) / (s[i + 1, 1] - s[i, 1]) for i in up]
T = h * (cross[-1] - cross[0]) / (len(cross) - 1)
num.set("T.big", T, ".2f")
a, b = up[0], up[-1]
num.set("avg.x", s[a:b, 0].mean(), ".3f")
num.set("avg.y", s[a:b, 1].mean(), ".3f")
num.set("max.x", s[:, 0].max(), ".2f")
num.set("min.x", s[:, 0].min(), ".2f")
s2 = rk4(lv, [1.02, 1.0], h, 60000)
up = np.where((s2[:-1, 1] < 1) & (s2[1:, 1] >= 1))[0]
num.set("T.small", h * (up[-1] - up[0]) / (len(up) - 1), ".2f")
num.set("E.start", E(2.1, 1.0), ".6f")
num.set("E.end", E(*s[-1]), ".6f")

# ---- 2. the same loop by Euler's method
for tag, hh in (("a", 0.05), ("b", 0.01)):
    u = np.array([2.1, 1.0])
    path = [u]
    for _ in range(int(round(40 / hh))):
        u = u + hh * lv(u)
        path.append(u)
    path = np.array(path)
    num.set(f"euler.{tag}", E(*path[-1]), ".3f")
    if tag == "a":
        table("l05_euler", x=path[:, 0], y=path[:, 1])

# ---- 3. crowding among the prey: dx/dt = x(1 - 0.1x - y)
crowd = lambda u: np.array([u[0] * (1 - 0.1 * u[0] - u[1]), u[1] * (u[0] - 1)])
s = rk4(crowd, [2.1, 1.0], 0.005, 20000, 10)
table("l05_crowd", x=s[:, 0], y=s[:, 1])

# ---- 4. pendulum portraits
g = 0.1
pend = lambda c: (lambda u: np.array([u[1], -np.sin(u[0]) - c * u[1]]))
flat, damp = [], []
for E0 in (-0.7, -0.2, 0.4):
    th = np.arccos(-E0)
    s = rk4(pend(0), [th, 0.0], 0.01, 1300, 4)
    for sh in (-2 * np.pi, 0, 2 * np.pi):
        flat.append((s[:, 0] + sh, s[:, 1]))
x = np.linspace(-3 * np.pi, 3 * np.pi, 601)
sep = 2 * np.abs(np.cos(x / 2))
for E0 in (1.6, 2.6):
    v = np.sqrt(2 * (E0 + np.cos(x)))
    flat += [(x, v), (x, -v)]
pieces("l05_pend_flat", flat, ("x", "v"))
pieces("l05_pend_sep", [(x, sep), (x, -sep)], ("x", "v"))
for x0, v0 in ((-3 * np.pi, 1.3), (-3 * np.pi, 2.6), (3 * np.pi, -1.0), (3 * np.pi, -2.4)):
    s = rk4(pend(g), [x0, v0], 0.01, 6000, 5)
    damp.append((s[:, 0], s[:, 1]))
pieces("l05_pend_damp", damp, ("x", "v"))
arrows("l05_pend_arr", damp, (0.03,), 4)
print([float(np.round(d[0][-1] / np.pi, 2)) for d in damp])
s = rk4(pend(0), [2.0, 0.0], 0.001, 40000)
z = np.where((s[:-1, 1] < 0) & (s[1:, 1] >= 0))[0]
num.set("pend.T2", 0.001 * (z[-1] - z[0]) / (len(z) - 1), ".2f")
s = rk4(pend(0), [0.2, 0.0], 0.001, 40000)
z = np.where((s[:-1, 1] < 0) & (s[1:, 1] >= 0))[0]
num.set("pend.T02", 0.001 * (z[-1] - z[0]) / (len(z) - 1), ".2f")
num.set("pend.T0", 2 * np.pi, ".2f")

snippet("predator_prey", '''
def rates(x, y):
    return x * (1 - y), y * (x - 1)        # prey, predators

def step(x, y, h):                         # one Runge-Kutta step
    a, b = rates(x, y)
    c, d = rates(x + h * a / 2, y + h * b / 2)
    e, f = rates(x + h * c / 2, y + h * d / 2)
    g, k = rates(x + h * e, y + h * f)
    return x + h * (a + 2 * c + 2 * e + g) / 6, y + h * (b + 2 * d + 2 * f + k) / 6

x, y = 2.1, 1.0
for i in range(701):
    if i % 100 == 0:
        print(f"t={i / 100:.0f}  prey {x:.3f}  predators {y:.3f}")
    x, y = step(x, y, 0.01)
''')
num.write()
