def rates(x, y):
    return x * (1 - y), y * (x - 1)        # prey, predators

def step(x, y, h):                         # one Runge-Kutta step
    a, b = rates(x, y)
    c, d = rates(x + h * a / 2, y + h * b / 2)
    e, f = rates(x + h * c / 2, y + h * d / 2)
    g, k = rates(x + h * e, y + h * f)
    return x + h * (a + 2 * c + 2 * e + g) / 6, y + h * (b + 2 * d + 2 * f + k) / 6

x, y = 2.1, 1.0
for i in range(701):
    if i % 100 == 0:
        print(f"t={i / 100:.0f}  prey {x:.3f}  predators {y:.3f}")
    x, y = step(x, y, 0.01)
