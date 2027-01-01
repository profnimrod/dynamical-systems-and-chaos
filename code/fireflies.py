import numpy as np

rng = np.random.default_rng(1)
N = 500
own = 0.5 * np.tan(np.pi * (rng.random(N) - 0.5))        # each clock's own rate
for K in (0.5, 1.5, 3.0):
    phase = 2 * np.pi * rng.random(N)
    together = []
    for i in range(6000):
        z = np.exp(1j * phase).mean()                    # the crowd's average hand
        phase = phase + 0.02 * (own + K * abs(z) * np.sin(np.angle(z) - phase))
        together.append(abs(z))
    print(f"K={K}:  start {together[0]:.2f}   later {np.mean(together[3000:]):.2f}")
