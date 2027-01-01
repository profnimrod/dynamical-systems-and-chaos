"""Lesson 16. Networks of switches: every state listed, damage, simplification, and a living cell."""
import itertools
import numpy as np
from dsutil import Numbers, batch_se, grouped, pieces, snippet, table

num = Numbers("l16")
rng = np.random.default_rng(1601)

# ---- 1. damage in random networks with K inputs
theory = lambda d, K: 0.5 * (1 - (1 - d) ** K)
g = np.linspace(0, 1, 101)
table("l16_derrida", d=g, k1=theory(g, 1), k2=theory(g, 2), k3=theory(g, 3), k4=theory(g, 4))


class Net:
    """N nodes; node i reads the K nodes in inp[i] and looks its next state up in tab[i]."""

    def __init__(self, N, K, p=0.5):
        self.inp = np.array([rng.permutation(N)[:K] for _ in range(N)]) if N < 200 else rng.integers(0, N, (N, K))
        self.tab = (rng.random((N, 1 << K)) < p).astype(np.int8)
        self.w = 1 << np.arange(K)

    def step(self, x):
        return self.tab[np.arange(len(self.tab)), x[self.inp] @ self.w]


N = 5000
dots = {K: [] for K in (1, 2, 3, 4)}
for K in (1, 2, 3, 4):
    longrun = []
    for d0 in (0.1, 0.3, 0.5, 0.7, 0.9):
        out = []
        for _ in range(10):
            net = Net(N, K)
            x = rng.integers(0, 2, N)
            y = np.where(rng.random(N) < d0, 1 - x, x)
            a, b = net.step(x), net.step(y)
            out.append(np.mean(a != b))
        dots[K].append(np.mean(out))
    for _ in range(20):
        net = Net(N, K)
        x = rng.integers(0, 2, N)
        y = np.where(rng.random(N) < 0.01, 1 - x, x)
        rec = []
        for t in range(300):
            x, y = net.step(x), net.step(y)
            if t >= 200:
                rec.append(np.mean(x != y))
        longrun.append(np.mean(rec))
    num.set(f"dam.k{K}", 100 * np.mean(longrun), ".1f")
    num.set(f"dam.se{K}", 100 * np.std(longrun, ddof=1) / np.sqrt(len(longrun)), ".1f")
    d = 0.5
    for _ in range(20000):
        d = theory(d, K)
    num.set(f"dam.th{K}", 100 * d, ".1f")
table("l16_dots", d=[0.1, 0.3, 0.5, 0.7, 0.9], **{f"k{K}": dots[K] for K in dots})


# ---- 2. small networks: every state followed to its attractor
def successor(inp, tab, N):
    """Next state, as a number, of each of the 2^N states. inp and tab are lists over the nodes."""
    s = np.arange(1 << N)
    out = np.zeros_like(s)
    for i in range(N):
        idx = np.zeros_like(s)
        for k, j in enumerate(inp[i]):
            idx |= ((s >> j) & 1) << k
        out |= np.asarray(tab[i], dtype=s.dtype)[idx] << i
    return out


def attractors(f):
    """List of cycles, and for each state the number of the cycle that it ends on."""
    home = np.full(len(f), -1)
    cycles = []
    for s in range(len(f)):
        path = []
        while home[s] == -1:
            home[s] = -2
            path.append(s)
            s = f[s]
        if home[s] == -2:                          # a new cycle has been closed
            c = path[path.index(s):]
            cycles.append(c)
            label = len(cycles) - 1
        else:
            label = home[s]
        home[path] = label
    return cycles, home


def simplify(inp, tab):
    """Remove constants, inputs that make no difference, and nodes that nobody listens to.
    Returns the wiring and the tables of what is left, and the numbers that its nodes had."""
    inp = [list(map(int, a)) for a in inp]
    tab = [np.array(t) for t in tab]
    alive = set(range(len(inp)))
    const = {}
    changed = True
    while changed:
        changed = False
        for i in sorted(alive):
            k = 0
            while k < len(inp[i]):
                t = tab[i].reshape([2] * len(inp[i]))          # axis 0 is the LAST input
                ax = len(inp[i]) - 1 - k
                lo, hi = np.take(t, 0, ax), np.take(t, 1, ax)
                j = inp[i][k]
                if j in const:
                    tab[i] = (hi if const[j] else lo).reshape(-1)
                elif np.array_equal(lo, hi):
                    tab[i] = lo.reshape(-1)
                else:
                    k += 1
                    continue
                inp[i].pop(k)
                changed = True
            if not inp[i]:
                const[i] = int(tab[i][0])
                alive.discard(i)
                changed = True
        heard = {j for i in alive for j in inp[i]}
        for i in list(alive):
            if i not in heard:
                alive.discard(i)
                changed = True
    order = {j: n for n, j in enumerate(sorted(alive))}
    return [[order[j] for j in inp[i]] for i in sorted(alive)], [tab[i] for i in sorted(alive)], sorted(alive)


def robustness(f, home, N, nodes=None):
    """Share of single flips, over all states and nodes (or the nodes named), after which the attractor is the same."""
    s = np.arange(1 << N)
    return np.mean([np.mean(home[s ^ (1 << i)] == home) for i in (range(N) if nodes is None else nodes)])


N, runs = 12, 2000
size, same, rob, rob2, rob3, rob4, multi, nat, changed_b = [], 0, [], [], [], [], 0, [], 0
for _ in range(runs):
    net = Net(N, 2)
    f = successor(net.inp, net.tab, N)
    cyc, home = attractors(f)
    i2, t2, kept = simplify(net.inp, net.tab)
    n2 = len(i2)
    size.append(n2)
    nat.append(len(cyc))
    if n2:
        f2 = successor(i2, t2, n2)
        cyc2, home2 = attractors(f2)
    else:
        cyc2, home2 = [[0]], np.zeros(1, dtype=int)
    same += sorted(map(len, cyc)) == sorted(map(len, cyc2))
    if len(cyc) > 1:
        multi += 1
        rob.append(robustness(f, home, N))
        rob2.append(robustness(f2, home2, n2))
        rob3.append(robustness(f, home, N, kept))              # the whole network, knocked on a node of its core
        if n2 < N:
            rob4.append(robustness(f, home, N, sorted(set(range(N)) - set(kept))))
rob, rob2, rob3, size = np.array(rob), np.array(rob2), np.array(rob3), np.array(size)
num.set("rob.same", rob3.mean(), ".2f"); num.set("rob.idle", np.mean(rob4), ".2f")
num.set("rob.samediff", (rob3 - rob2).mean(), ".3f"); num.set("rob.samese", (rob3 - rob2).std(ddof=1) / np.sqrt(multi), ".3f")
num.set("rob.samemax", np.abs(rob3 - rob2).max(), ".2f")
num.set("sim.runs", grouped(runs)); num.set("sim.same", grouped(same))
num.set("sim.mean", size.mean(), ".1f"); num.set("sim.zero", 100 * np.mean(size == 0), ".0f")
num.set("sim.large", int(size.max()), "d"); num.set("sim.multi", grouped(multi))
num.set("sim.nat", np.mean(nat), ".1f")
num.set("rob.full", rob.mean(), ".2f"); num.set("rob.core", rob2.mean(), ".2f")
num.set("rob.drop", (rob - rob2).mean(), ".2f"); num.set("rob.se", (rob - rob2).std(ddof=1) / np.sqrt(multi), ".3f")
num.set("rob.worse", 100 * np.mean(rob2 < rob - 1e-12), ".0f")
num.set("rob.better", 100 * np.mean(rob2 > rob + 1e-12), ".0f")

# ---- Project 16.P
rng = np.random.default_rng(1602)
core, before, after, same10 = {}, [], [], []
for K in (2, 3):
    sizes = []
    for _ in range(200):
        net = Net(10, K)
        sizes.append(len(simplify(net.inp, net.tab)[0]))
        if K == 2:
            f = successor(net.inp, net.tab, 10)
            cyc, home = attractors(f)
            if len(cyc) > 1:
                before.append(robustness(f, home, 10))
                inp = [list(a) for a in net.inp] + [[int(j)] for j in rng.integers(0, 10, 5)]
                tab = [np.array(t) for t in net.tab] + [np.array([0, 1])] * 5
                f = successor(inp, tab, 15)
                home = attractors(f)[1]
                after.append(robustness(f, home, 15)); same10.append(robustness(f, home, 15, range(10)))
    core[K] = np.mean(sizes)
num.set("proj.before", np.mean(before), ".2f"); num.set("proj.after", np.mean(after), ".2f"); num.set("proj.same", np.mean(same10), ".2f")
num.set("proj.k2", core[2], ".1f"); num.set("proj.k3", core[3], ".1f")

# ---- 3. the yeast cell cycle (Li and others, 2004)
names = ["Cln3", "MBF", "SBF", "Cln1,2", "Cdh1", "Swi5", "Cdc20", "Clb5,6", "Sic1", "Clb1,2", "Mcm1"]
ix = {n: i for i, n in enumerate(names)}
plus = [("Cln3", "MBF"), ("Cln3", "SBF"), ("SBF", "Cln1,2"), ("MBF", "Clb5,6"), ("Clb5,6", "Clb1,2"), ("Clb5,6", "Mcm1"),
        ("Clb1,2", "Cdc20"), ("Clb1,2", "Mcm1"), ("Mcm1", "Clb1,2"), ("Mcm1", "Cdc20"), ("Mcm1", "Swi5"), ("Cdc20", "Swi5"),
        ("Cdc20", "Sic1"), ("Cdc20", "Cdh1"), ("Swi5", "Sic1")]
minus = [("Cln1,2", "Sic1"), ("Cln1,2", "Cdh1"), ("Clb5,6", "Sic1"), ("Clb5,6", "Cdh1"), ("Sic1", "Clb5,6"), ("Sic1", "Clb1,2"),
         ("Cdh1", "Clb1,2"), ("Clb1,2", "Cdh1"), ("Clb1,2", "Sic1"), ("Clb1,2", "SBF"), ("Clb1,2", "MBF"), ("Clb1,2", "Swi5"),
         ("Cdc20", "Clb5,6"), ("Cdc20", "Clb1,2")] + [(n, n) for n in ("Cln3", "Cln1,2", "Swi5", "Cdc20", "Mcm1")]
A = np.zeros((11, 11), dtype=int)
for a, b in plus:
    A[ix[b], ix[a]] += 1
for a, b in minus:
    A[ix[b], ix[a]] -= 1
S = np.array(list(itertools.product((0, 1), repeat=11)))
field = S @ A.T
nxt = np.where(field > 0, 1, np.where(field < 0, 0, S))
code = 1 << np.arange(10, -1, -1)
f = nxt @ code
cyc, home = attractors(f)
sizes = sorted(np.bincount(home), reverse=True)
print("yeast basins", sizes, "cycles", sorted(map(len, cyc)))
big = int(np.argmax(np.bincount(home)))
num.set("yeast.n", len(cyc), "d"); num.set("yeast.big", grouped(sizes[0]))
num.set("yeast.share", 100 * sizes[0] / 2048, ".0f"); num.set("yeast.second", int(sizes[1]), "d")
num.set("yeast.on", " and ".join(n for n, v in zip(names, S[cyc[big][0]]) if v))
s = S[cyc[big][0]].copy(); s[0] = 1                         # the signal to divide: Cln3 is switched on
k, c = 0, int(s @ code)
walk = [c]
while c != cyc[big][0]:
    c = int(f[c]); k += 1; walk.append(c)
num.set("yeast.steps", k, "d")
num.set("yeast.rob", robustness(f, home, 11), ".2f")
# random networks with the same numbers of arrows
rng = np.random.default_rng(1603)
rb = []
for _ in range(1000):
    B = np.zeros(121, dtype=int)
    B[rng.permutation(121)[: len(plus) + len(minus)]] = rng.permutation([1] * len(plus) + [-1] * len(minus))
    fld = S @ B.reshape(11, 11).T
    fr = np.where(fld > 0, 1, np.where(fld < 0, 0, S)) @ code
    hm = attractors(fr)[1]
    rb.append(np.bincount(hm).max() / 2048)
num.set("yeast.randmed", 100 * np.median(rb), ".0f")
num.set("yeast.randbig", 100 * np.mean(np.array(rb) >= sizes[0] / 2048), ".0f")

# a drawing of the largest basin: every state a dot, joined to its successor, the attractor at the centre
kids = {}
for a, b in enumerate(f):
    if a != b:
        kids.setdefault(int(b), []).append(a)
def leaves(s):
    return sum(leaves(c) for c in kids.get(s, [])) or 1
pos, edges = {}, []
def place(s, a0, a1, depth):
    a = 0.5 * (a0 + a1)
    r = 0 if depth == 0 else depth
    pos[s] = (r * np.cos(a), r * np.sin(a))
    tot, a = leaves(s), a0
    for c in sorted(kids.get(s, []), key=leaves):
        w = (a1 - a0) * leaves(c) / tot
        place(c, a, a + w, depth + 1)
        edges.append((s, c))
        a += w
place(int(cyc[big][0]), 0, 2 * np.pi, 0)
print("drawn", len(pos), "depth", max(np.hypot(*p) for p in pos.values()))
pieces("l16_yeast", [((pos[a][0], pos[b][0]), (pos[a][1], pos[b][1])) for a, b in edges])
P = np.array(list(pos.values()))
table("l16_yeastdots", x=P[:, 0], y=P[:, 1])
W = np.array([pos[c] for c in walk])
table("l16_yeastwalk", x=W[:, 0], y=W[:, 1])

snippet("switches", '''
from itertools import product

def rule(a, b, c):
    return b, a, a or c              # A copies B, B copies A, C is on if A or C is on

seen = {}
for start in product((0, 1), repeat=3):
    path, state = [], start
    while state not in path:         # go on until a state comes back
        path.append(state)
        state = tuple(int(v) for v in rule(*state))
    cycle = path[path.index(state):]
    seen.setdefault(frozenset(cycle), []).append(start)

for cycle, basin in seen.items():
    print("attractor", sorted(cycle), " reached from", len(basin), "states")
''')
num.write()
