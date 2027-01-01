"""Lesson 6. Near a rest point: straight-line systems in the plane and two competing species."""
import numpy as np
from dsutil import Numbers, arrows, pieces, rk4, table

num = Numbers("l06")


def flow(A, starts, T, h=0.01, box=1.0):
    out = []
    for u0 in starts:
        for sgn in (1, -1):
            s = rk4(lambda u: sgn * (A @ u), u0, h, int(T / h), 3)
            ok = np.max(np.abs(s), axis=1) <= box * 1.001
            k = len(s) if ok.all() else np.argmin(ok)
            if k > 2:
                out.append((s[:k, 0], s[:k, 1]))
    return out


A = {"saddle": np.array([[0.5, 0.75], [0.75, 0.5]]), "node": np.array([[-1.5, 0.5], [0.5, -1.5]]),
     "spiral": np.array([[-0.2, -1.0], [1.0, -0.2]]), "centre": np.array([[0.0, -1.0], [1.0, 0.0]])}
c = np.cos(np.linspace(0, 2 * np.pi, 13)[:-1] + 0.13)
s = np.sin(np.linspace(0, 2 * np.pi, 13)[:-1] + 0.13)
pieces("l06_saddle", flow(A["saddle"], [(a, b) for a, b in ((0.35, -0.2), (0.2, -0.35), (-0.35, 0.2), (-0.2, 0.35), (0.55, -0.5), (0.5, -0.55), (-0.55, 0.5), (-0.5, 0.55))], 6))
pieces("l06_node", flow(A["node"], [(0.98 * a / max(abs(a), abs(b)), 0.98 * b / max(abs(a), abs(b))) for a, b in zip(c, s)], 8))
pieces("l06_spiral", [(p[0], p[1]) for p in flow(A["spiral"], [(0.98, 0), (-0.98, 0)], 25)[::1]])
pieces("l06_centre", flow(A["centre"], [(0.3, 0), (0.6, 0), (0.9, 0)], 6.32)[::2])
for k, M in A.items():
    t, d = np.trace(M), np.linalg.det(M)
    num.set(f"{k}.tau", t, ".2f"); num.set(f"{k}.det", d, ".2f")
    print(k, np.round(np.linalg.eigvals(M), 4))

# ---- pendulum with friction 0.1, at the bottom
g = 0.1
num.set("pend.om", np.sqrt(1 - g * g / 4), ".4f")
num.set("pend.top1", (-g + np.sqrt(g * g + 4)) / 2, ".3f")
num.set("pend.top2", (-g - np.sqrt(g * g + 4)) / 2, ".3f")

# ---- the roads into and out of the pendulum's saddles, friction 0.5
g = 0.5
pend = lambda u: np.array([u[1], -np.sin(u[0]) - g * u[1]])
up, down = (-g + np.sqrt(g * g + 4)) / 2, (-g - np.sqrt(g * g + 4)) / 2
num.set("road.out", up, ".3f"); num.set("road.in", down, ".3f")
roads = {"in": [], "out": []}
for top in (-3 * np.pi, -np.pi, np.pi, 3 * np.pi):
    for side in (1, -1):
        for tag, w, sgn in (("in", down, -1), ("out", up, 1)):   # the road in is followed backwards in time
            q = rk4(lambda u: sgn * pend(u), np.array([top, 0.0]) + side * 1e-4 * np.array([1.0, w]), 0.01, 3200 if tag == "out" else 1800, 4)
            ok = (np.abs(q[:, 0]) < 3.2 * np.pi) & (np.abs(q[:, 1]) < 4.5)
            k = len(q) if ok.all() else int(np.argmin(ok))
            if k > 5:
                roads[tag].append((q[:k, 0], q[:k, 1]))
for tag in roads:
    pieces(f"l06_road_{tag}", roads[tag])
def heads(name, curves, level, back=False):
    """One arrow on each curve, where the speed first has the given size. `back`: the curve was followed backwards in time."""
    out = []
    for x, y in curves:
        i = int(np.argmin(np.abs(np.abs(y[: 1 + int(np.argmax(np.abs(y)))]) - level)))
        s = -1 if back else 1
        out.append((x[i : i + 5][::s], y[i : i + 5][::s]))
    arrows(name, [c for c in out if len(c[0]) == 5 and np.abs(c[0]).max() < 9.4], (0.0,), 4)
heads("l06_road_arr_in", [r for r in roads["in"] if np.abs(r[1]).max() > 1], 2.0, back=True)
heads("l06_road_arr_out", [r for r in roads["out"] if len(r[0]) > 60], 0.8)

# ---- competition between two equal species: x' = x(1 - x - 1.5y), y' = y(1 - y - 1.5x)
comp = lambda u: np.array([u[0] * (1 - u[0] - 1.5 * u[1]), u[1] * (1 - u[1] - 1.5 * u[0])])
J = lambda x, y: np.array([[1 - 2 * x - 1.5 * y, -1.5 * x], [-1.5 * y, 1 - 2 * y - 1.5 * x]])
for nm, p in (("00", (0, 0)), ("10", (1, 0)), ("in", (0.4, 0.4))):
    w = np.sort(np.real(np.linalg.eigvals(J(*p))))
    num.set(f"comp.{nm}a", w[0], ".2f")
    num.set(f"comp.{nm}b", w[1], ".2f")
half = [(0.06, 0.03), (0.2, 0.03), (0.5, 0.35), (0.9, 0.7), (1.15, 1.02), (1.2, 0.55), (1.2, 0.15)]
paths = []
for u0 in half + [(b, a) for a, b in half]:
    q = rk4(comp, u0, 0.01, 4000, 10)
    paths.append((q[:, 0], q[:, 1]))
pieces("l06_comp", paths)
arrows("l06_comp_arr", paths, (0.04, 0.1))
for tag, u0 in (("a", (0.31, 0.30)), ("b", (0.30, 0.31))):
    q = rk4(comp, u0, 0.01, 6000)
    num.set(f"comp.end{tag}", f"({q[-1][0]:.0f},{q[-1][1]:.0f})")
    lead = np.abs(q[:, 0] - q[:, 1])
    num.set(f"comp.t{tag}", 0.01 * np.argmax(lead > 0.5), ".0f")
num.write()
