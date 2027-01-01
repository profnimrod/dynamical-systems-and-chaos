"""Lesson 24. Every method on the same records with the same score. (The Sun is in l24_sun.py.)"""
import csv
import itertools
import numpy as np
from dsutil import DATA, Numbers, rows, table
from learn import (AHEAD, DT, LENGTH, estimate, fit_analogue, fit_equations, fit_linear, fit_reservoir, one_step, record,
                   true_rule, valid_time)

num = Numbers("l24")
rng = np.random.default_rng(2401)
METHODS = ("mean", "analogue", "linear", "equations", "reservoir", "equations+", "true", "true+")
TITLE = {"mean": "long-run average", "analogue": "analogues", "linear": "straight-line rule", "equations": "found equations",
         "reservoir": "reservoir", "equations+": "found equations, start estimated", "true": "the true rule, from the last reading",
         "true+": "the true rule, start estimated"}
REPS, STARTS, LISTEN, NOISE = 20, 10, 200, 0.02


# ---- the storm once more, each method with a search over 48 settings (the reservoir's was made by tune_reservoir.py)
def far_analogue(rec, m, lag, k):
    """Analogues with m delays of the whole state."""
    sd = rec.std(axis=0)
    back = np.arange(m) * lag
    def run(past, n):
        t = np.arange(back[-1], len(rec) - n)
        d = np.sqrt(((np.concatenate([rec[t - b] - past[len(past) - 1 - b] for b in back], axis=1) / np.tile(sd, m)) ** 2).sum(axis=1))
        i = np.argpartition(d, k)[:k]
        w = np.exp(-d[i] / max(d[i].min(), 1e-12)) + 1e-12
        return np.einsum("i,ijk->jk", w / w.sum(), np.array([rec[j + 1 : j + 1 + n] for j in t[i]]))
    return run


def set_equations(rec, degree, half, cut):
    return fit_equations(rec, DT["storm"], degree=degree, halves=(half,), cuts=(cut,))


GRID = {"analogue": (far_analogue, list(itertools.product((1, 2, 4, 8), (1, 4), (1, 2, 4, 8, 16, 32)))),
        "equations": (set_equations, list(itertools.product((2, 3), (2, 3, 4, 6, 8, 12), (0.02, 0.05, 0.1, 0.2))))}
num.set("tuned.grid", "/".join(str(len(g)) for _, g in GRID.values()))
chosen = {}
for tag, noise in (("clean", 0.0), ("noisy", NOISE)):
    trial = np.random.default_rng(2404)                      # records of their own, used for nothing else
    n, A, dt = LENGTH["storm"], 400, DT["storm"]
    recs = []
    for _ in range(4):
        full = record("storm", n + 8 * 300 + A + 300, trial); sd = full.std(axis=0)
        recs.append((full, full + noise * sd * trial.standard_normal(full.shape), sd))
    for m, (fit, grid) in GRID.items():
        best = (-1.0, None)
        for setting in grid:
            v = []
            for full, obs, sd in recs:
                f = fit(obs[:n], *setting)
                for q in range(8):
                    p = n + 300 + q * 300
                    with np.errstate(all="ignore"):
                        v.append(valid_time(f(obs[p - LISTEN : p], A), full[p : p + A], sd, dt))
            g = np.exp(np.mean(np.log(np.maximum(v, dt))))
            if g > best[0]:
                best = (g, setting)
        chosen[tag, m] = best[1]
        print("chosen", tag, m, best)
        num.set(f"tuned.{tag}.{m}.set", ", ".join(map(str, best[1])))

# ---- the comparison
store, log = {}, []
for name in ("rhythm", "pond", "storm"):
    n, A, dt, gap = LENGTH[name], AHEAD[name], DT[name], 300
    for tag, noise in (("clean", 0.0), ("noisy", NOISE)):
        V = {m: [] for m in METHODS + (("analogue*", "equations*") if name == "storm" else ())}
        for rep in range(REPS):
            full = record(name, n + STARTS * gap + A + 10, rng)
            sd = full.std(axis=0)                            # a unit for the score; no forecaster is given it
            obs = full + noise * sd * rng.standard_normal(full.shape)
            tr = obs[:n]
            mu = tr.mean(axis=0)
            F = {"mean": lambda past, k: np.tile(mu, (k, 1)), "analogue": fit_analogue(tr), "linear": fit_linear(tr),
                 "equations": fit_equations(tr, dt, is_map=name == "pond"), "reservoir": fit_reservoir(tr, rng, name, noise > 0), "true": true_rule(name)}
            if name == "storm":
                F |= {"analogue*": far_analogue(tr, *chosen[tag, "analogue"]), "equations*": set_equations(tr, *chosen[tag, "equations"])}
            if noise:                                        # the same rules, started from all the readings just heard
                s = noise * tr.std(axis=0)
                F["equations+"] = lambda past, k, f=F["equations"]: f(estimate(lambda u: f(u[None], 1)[0], past, s)[None], k)
                F["true+"] = lambda past, k, f=F["true"]: f(estimate(one_step(name), past, s)[None], k)
            else:                                            # a perfect last reading cannot be improved
                F["equations+"], F["true+"] = F["equations"], F["true"]
            for q in range(STARTS):
                p = n + (q + 1) * gap - 50
                for m, f in F.items():
                    with np.errstate(all="ignore"):
                        v = valid_time(f(obs[p - LISTEN : p], A), full[p : p + A], sd, dt)
                    V[m].append(v)
                    log.append((name, tag, m, rep + 1, n, p, f"{v:g}", int(v >= dt * A - 1e-9)))
        for m in V:
            v = np.array(V[m])
            store[name, tag, m] = v
            cap = dt * A
            d = ".0f" if name != "storm" else ".1f"
            txt = lambda q: (">" if q >= cap - 1e-9 else "") + format(min(q, cap), "g" if q >= cap - 1e-9 else d)
            num.set(f"{name}.{tag}.{m}", txt(np.median(v)))
            num.set(f"{name}.{tag}.{m}.r", f"{txt(np.quantile(v, 0.1))}--{txt(np.quantile(v, 0.9))}")
            print(name, tag, m, txt(np.median(v)), "still good at the end", np.mean(v >= cap - 1e-9))
with open(DATA / "l24_forecasts.csv", "w", newline="") as f:     # one line for every forecast made
    w = csv.writer(f, lineterminator="\n")
    w.writerow(("system", "readings", "method", "record", "readings_fitted", "first_reading_forecast", "valid_time", "still_good_at_end"))
    w.writerows(log)
out = []
for m in METHODS:
    if m == "equations+":
        out.append(r"\midrule")
    cells = []
    for name in ("rhythm", "pond", "storm"):
        for tag in ("clean", "noisy"):
            cells.append("--" if m.endswith("+") and tag == "clean" else "$" + num.items[f"l24.{name}.{tag}.{m}"] + "$")
    out.append(TITLE[m] + " & " + " & ".join(cells) + r"\\")
rows("l24_rows", out)
lead = 0.1 * np.arange(1, 121)
for tag in ("clean", "noisy"):                                   # the share of forecasts still good at each lead
    table(f"l24_still_{tag}", t=lead, **{m.replace("+", "p").replace("*", "s"): np.array([np.mean(store["storm", tag, m] >= x - 1e-9) for x in lead]) for m in METHODS})
for tag, x in (("clean", 5.0), ("noisy", 3.0)):
    for m in METHODS + ("analogue*", "equations*"):
        num.set(f"still.{tag}.{m}", 100 * np.mean(store["storm", tag, m] >= x - 1e-9), ".0f")

# ---- the noisy storm: how often would a few forecasts mislead, and which differences are more than luck?
b = np.random.default_rng(2403)
W = {m: store["storm", "noisy", m].reshape(REPS, STARTS) for m in METHODS}
i = b.integers(0, REPS * STARTS, (100000, 4))
num.set("mislead", 1 / np.mean(W["reservoir"].ravel()[i].mean(axis=1) < W["equations"].ravel()[i].mean(axis=1)), ".0f")
i = b.integers(0, REPS, (20000, REPS))                           # whole records drawn again, the same ones for both methods
def gap95(key, a, c):
    d = np.median(W[a][i].reshape(len(i), -1), axis=1) - np.median(W[c][i].reshape(len(i), -1), axis=1)
    num.set(f"{key}.lo", np.quantile(d, 0.025), ".1f"); num.set(f"{key}.hi", np.quantile(d, 0.975), ".1f")
    num.set(f"{key}.pair", np.median(W[a] - W[c]), ".1f"); num.set(f"{key}.won", 100 * np.mean(W[a] > W[c]), ".0f")
gap95("beat", "reservoir", "true"); gap95("fair", "true+", "reservoir"); gap95("eqfair", "equations+", "reservoir")

# ---- the storm again with less record: which method gives out first?
name = "storm"
for n in (250, 500, 1000, 2000):
    V = {m: [] for m in ("analogue", "equations", "reservoir")}
    for rep in range(10):
        full = record(name, n + 3000 + 1100, rng); sd = full.std(axis=0)
        tr = full[:n]
        F = {"equations": fit_equations(tr, DT[name], degree=2), "reservoir": fit_reservoir(tr, rng, name, False, N=min(300, n // 2))}
        for q in range(10):
            p = n + (q + 1) * 300 - 50
            for m, f in F.items():
                with np.errstate(all="ignore"):
                    V[m].append(valid_time(f(full[max(0, p - 200) : p], 1000), full[p : p + 1000], sd, DT[name]))
            k = min(200, n // 3)
            V["analogue"].append(valid_time(fit_analogue(tr)(full[p - 1 : p], k), full[p : p + k], sd, DT[name]))
    for m, v in V.items():
        num.set(f"less.{m}.{n}", np.median(v), ".1f")

# ---- how well is the present of the noisy storm known, from the last reading and from two hundred?
own = np.random.default_rng(2405)
e = {"last": [], "est": []}
for rep in range(REPS):
    full = record("storm", 200 + STARTS * 300, own); sd = full.std(axis=0)
    obs = full + NOISE * sd * own.standard_normal(full.shape)
    for q in range(STARTS):
        p = 200 + (q + 1) * 300 - 50
        for tag, u in (("last", obs[p - 1]), ("est", estimate(one_step("storm"), obs[p - LISTEN : p], NOISE * sd))):
            e[tag].append(np.sqrt(np.mean(((u - full[p - 1]) / sd) ** 2)))
num.set("start.last", 100 * np.median(e["last"]), ".1f"); num.set("start.est", 100 * np.median(e["est"]), ".2f")
num.set("start.times", np.median(e["last"]) / np.median(e["est"]), ".0f")

num.write()
