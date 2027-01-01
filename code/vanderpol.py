def rates(x, v, mu=1.0):
    return v, mu * (1 - x * x) * v - x

for x, v in ((0.01, 0.0), (4.0, 0.0)):       # start almost at rest, and far out
    peaks, h = [], 0.001
    for i in range(60_000):
        a, b = rates(x, v)
        c, d = rates(x + h * a / 2, v + h * b / 2)
        e, f = rates(x + h * c / 2, v + h * d / 2)
        g, k = rates(x + h * e, v + h * f)
        x, was = x + h * (a + 2 * c + 2 * e + g) / 6, v
        v = v + h * (b + 2 * d + 2 * f + k) / 6
        if was > 0 >= v:                     # the speed changes sign at a peak
            peaks.append(x)
    print(" ".join(f"{p:.3f}" for p in peaks[:8]), "... last", f"{peaks[-1]:.3f}")
