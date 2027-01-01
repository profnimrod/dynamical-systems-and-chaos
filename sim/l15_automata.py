"""Lesson 15. Cellular automata: pictures, damage, cycles on a ring, traffic, and two ways of looking."""
import numpy as np
from dsutil import Numbers, grouped, picture, snippet, table

num = Numbers("l15")
rng = np.random.default_rng(1501)


def step(x, rule):
    """One step of an elementary rule on a ring; the last axis is the row of cells."""
    code = 4 * np.roll(x, 1, -1) + 2 * x + np.roll(x, -1, -1)
    return (rule >> code) & 1


def history(x, rule, n):
    out = [x]
    for _ in range(n):
        out.append(step(out[-1], rule))
    return np.array(out)


def enlarge(a, k):
    return np.kron(a, np.ones((k, k)))


# ---- 1. gallery
W, T = 160, 130
one = np.zeros(2 * T + 41, dtype=int); one[len(one) // 2] = 1
c = slice(len(one) // 2 - W // 2, len(one) // 2 + W // 2)
for r in (90, 30):
    picture(f"l15_r{r}_raw", enlarge(history(one, r, T - 1)[:, c], 6))      # 6 dots to a cell: over 300 to the inch in print
x = rng.integers(0, 2, W)
for r in (110, 184):
    picture(f"l15_r{r}_raw", enlarge(history(x if r == 110 else (rng.random(W) < 0.6).astype(int), r, T - 1), 6))

# ---- 2. damage: flip one cell in a random row
N, runs, n = 1601, 200, 400
for r in (232, 184, 110, 90, 30):
    a = rng.integers(0, 2, (runs, N))
    for _ in range(300):
        a = step(a, r)
    b = a.copy(); b[:, N // 2] ^= 1
    for _ in range(n):
        a, b = step(a, r), step(b, r)
    d = a != b
    cnt = d.sum(axis=1)
    alive = cnt > 0
    wid = np.where(alive, N - d[:, ::-1].argmax(axis=1) - d.argmax(axis=1), 0)
    num.set(f"dam.{r}.n", cnt.mean(), ".0f" if cnt.mean() > 5 else ".1f")
    num.set(f"dam.{r}.w", wid.mean() / n, ".2f")

# ---- 3. every cycle on a small ring
def functional(N, rule):
    s = np.arange(1 << N)
    left = ((s >> 1) | ((s & 1) << (N - 1)))
    right = (((s << 1) & ((1 << N) - 1)) | (s >> (N - 1)))
    out = np.zeros_like(s)
    for p in range(8):
        if rule >> p & 1:
            a = right if p & 4 else ~right
            b = s if p & 2 else ~s
            c_ = left if p & 1 else ~left
            out |= a & b & c_
    return out & ((1 << N) - 1)
def longest(f):
    alive = f.copy()
    img = np.arange(len(f))
    while True:                                   # shrink to the states that lie on cycles
        new = np.unique(f[img])
        if len(new) == len(img):
            break
        img = new
    seen, best = np.zeros(len(f), dtype=bool), 0
    for s in img:
        k = 0
        while not seen[s]:
            seen[s] = True; s = f[s]; k += 1
        best = max(best, k)
    return best, len(img)
for N in (6, 10, 14, 17, 19):
    for r in (30, 90, 184):
        L, m = longest(functional(N, r))
        num.set(f"cyc.{r}.{N}", grouped(L))
    num.set(f"cyc.all.{N}", grouped(2**N))

# ---- 4. rule 184 as traffic
N = 1000
rho = np.arange(0.05, 1.0, 0.05)
flow = []
for p in rho:
    x = np.zeros((20, N), dtype=int)
    for j in range(20):
        x[j, rng.permutation(N)[: int(round(p * N))]] = 1
    for _ in range(1000):
        x = step(x, 184)
    flow.append(np.mean((x == 1) & (np.roll(x, -1, -1) == 0)))
table("l15_flow", d=rho, q=np.array(flow), m=np.minimum(rho, 1 - rho))
num.set("flow.err", np.max(np.abs(np.array(flow) - np.minimum(rho, 1 - rho))), ".3f")

# ---- 5. rule 18 seen in three ways
N, T = 360, 270
H = history(rng.integers(0, 2, N), 18, T + 19)[20:]
picture("l15_look_a_raw", enlarge(H, 3))
B = 15
blur = H.reshape(T // B, B, N // B, B).mean(axis=(1, 3))
picture("l15_look_b_raw", np.kron(blur * 2.0, np.ones((3 * B, 3 * B))))
def phase(h, t):
    """For each cell the parity (place + time) of the nearest black cell to its left."""
    out = np.zeros(len(h), dtype=int)
    on = np.where(h)[0]
    if len(on):
        lab = (on + t) % 2
        idx = (np.searchsorted(on, np.arange(len(h)), side="right") - 1) % len(on)
        out = lab[idx]
    return out
picture("l15_look_c_raw", enlarge(np.array([phase(h, t) for t, h in enumerate(H)]) * 0.45, 3))
num.set("blur.sd", blur.std(), ".3f"); num.set("blur.mean", blur.mean(), ".3f")
# number of walls against time
N, runs = 4000, 40
x = rng.integers(0, 2, (runs, N))
ts, ws = [], []
for t in range(1, 3001):
    x = step(x, 18)
    if t in (10, 30, 100, 300, 1000, 3000):
        w = 0
        for h in x:
            on = np.where(h)[0]
            w += np.sum((np.diff(np.r_[on, on[0] + N]) % 2) == 1)
        ts.append(t); ws.append(w / runs / N * 1000)
        num.set(f"wall.{t}", ws[-1], ".1f" if ws[-1] < 10 else ".0f")
num.set("wall.slope", np.polyfit(np.log(ts[2:]), np.log(ws[2:]), 1)[0], ".2f")

snippet("automaton", '''
def step(row, rule):
    n = len(row)
    return [(rule >> (4 * row[i - 1] + 2 * row[i] + row[(i + 1) % n])) & 1
            for i in range(n)]

for rule in (90, 30):
    row = [0] * 41
    row[20] = 1
    for t in range(12):
        print("".join(".#"[c] for c in row))
        row = step(row, rule)
    print()
''')
num.write()
