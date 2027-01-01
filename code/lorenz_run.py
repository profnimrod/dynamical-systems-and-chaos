def rates(x, y, z):
    return 10 * (y - x), x * (28 - z) - y, x * y - 8 / 3 * z

def step(p, h):
    def move(k, s):
        return [a + s * b for a, b in zip(p, k)]
    k1 = rates(*p)
    k2 = rates(*move(k1, h / 2))
    k3 = rates(*move(k2, h / 2))
    k4 = rates(*move(k3, h))
    return [a + h / 6 * (b + 2 * c + 2 * d + e)
            for a, b, c, d, e in zip(p, k1, k2, k3, k4)]

a, b = [1.0, 1.0, 20.0], [1.0, 1.0, 20.000001]
for i in range(3001):
    if i % 500 == 0:
        print(f"t={i / 100:4.0f}   x={a[0]:8.3f}   x={b[0]:8.3f}")
    a, b = step(a, 0.01), step(b, 0.01)
