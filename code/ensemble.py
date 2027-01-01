import numpy as np

def rates(u):
    x, y, z = u
    return np.array([10 * (y - x), x * (28 - z) - y, x * y - 8 / 3 * z])

def step(u, h=0.01):
    a = rates(u); b = rates(u + h / 2 * a)
    c = rates(u + h / 2 * b); d = rates(u + h * c)
    return u + h / 6 * (a + 2 * b + 2 * c + d)

rng = np.random.default_rng(3)
measured = np.array([[2.0], [3.0], [20.0]])
crowd = measured + 0.2 * rng.standard_normal((3, 1000))   # a thousand presents
for i in range(1, 1201):
    crowd = step(crowd)
    if i % 200 == 0:
        x = crowd[0]
        print(f"t={i / 100:4.0f}  middle 80%: {np.quantile(x, 0.1):6.1f} to "
              f"{np.quantile(x, 0.9):5.1f}   chance of x>0: {np.mean(x > 0):.2f}")
