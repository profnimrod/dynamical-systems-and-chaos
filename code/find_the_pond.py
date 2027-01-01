import numpy as np

rng = np.random.default_rng(4)
x = [0.3]
for year in range(200):
    x.append(3.9 * x[-1] * (1 - x[-1]))
x = np.array(x) + 0.005 * rng.standard_normal(201)       # a slightly noisy record

now, after = x[:-1], x[1:]
words = {"1": now ** 0, "x": now, "x^2": now ** 2, "x^3": now ** 3, "x^4": now ** 4}
kept = list(words)
while True:
    A = np.column_stack([words[w] for w in kept])
    size = np.sqrt((A * A).mean(axis=0))
    c = np.linalg.lstsq(A / size, after, rcond=None)[0]     # effect of each term
    print("  ".join(f"{v / s:+.2f} {w}" for v, s, w in zip(c, size, kept)))
    if abs(c).min() > 0.3:
        break
    kept.pop(int(abs(c).argmin()))                          # drop the least and refit
