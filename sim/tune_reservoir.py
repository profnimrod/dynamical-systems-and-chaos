"""The search behind the reservoir settings RES and RIDGE in learn.py. It uses records of its own (seed 99), and supplies
no number to the text. Results go to data/tune_reservoir.txt. About fifteen minutes on two processors."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from dsutil import DATA
from learn import AHEAD, DT, LENGTH, Reservoir, record, valid_time


def job(a):
    name, noise, radius, gain, ridge = a
    rng = np.random.default_rng(99)
    dt, n, A, v = DT[name], LENGTH[name], AHEAD[name], []
    for _ in range(4):
        full = record(name, n + 8 * 300 + A + 300, rng)
        sd = full.std(axis=0)
        obs = full + noise * sd * rng.standard_normal(full.shape)
        with np.errstate(all="ignore"):
            f = Reservoir(full.shape[1], 300, rng, radius=radius, gain=gain, ridge=ridge).fit(obs[:n])
            for q in range(8):
                p = n + 300 + q * 300
                v.append(valid_time(f(obs[p - 200 : p], A), full[p : p + A], sd, dt))
    return a, np.exp(np.mean(np.log(np.maximum(v, dt)))), np.median(v)


if __name__ == "__main__":
    jobs = [(name, noise, radius, gain, ridge) for name in ("rhythm", "pond", "storm") for noise in (0, 0.02)
            for radius in (0.1, 0.4, 0.8, 1.2) for gain in (0.05, 0.15, 0.5, 1.5)
            for ridge in ((1e-10, 1e-8, 1e-6) if noise == 0 else (1e-6, 1e-4, 1e-3))]
    with ProcessPoolExecutor(2) as ex:
        res = list(ex.map(job, jobs, chunksize=4))
    with open(DATA / "tune_reservoir.txt", "w", newline="\n") as f:
        for name in ("rhythm", "pond", "storm"):
            for noise in (0, 0.02):
                f.write(f"{name}, noise {noise}: radius, gain, ridge, geometric mean and median valid time\n")
                for a, g, m in sorted((r for r in res if r[0][:2] == (name, noise)), key=lambda r: -r[1])[:6]:
                    f.write(f"   {a[2]:<5g}{a[3]:<6g}{a[4]:<8g}{g:8.2f}{m:8.2f}\n")
