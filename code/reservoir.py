import numpy as np

rng = np.random.default_rng(7)

def storm(n, u=np.array([1.0, 1.0, 20.0]), h=0.02):          # Lorenz's equations
    def f(u):
        x, y, z = u
        return np.array([10 * (y - x), x * (28 - z) - y, x * y - 8 / 3 * z])
    out = []
    for i in range(n):
        a = f(u); b = f(u + h / 2 * a); c = f(u + h / 2 * b); d = f(u + h * c)
        u = u + h / 6 * (a + 2 * b + 2 * c + d)
        out.append(u)
    return np.array(out)

data = storm(5000)[500:]
known = data[:4000]                                           # the rest is hidden
mean, spread = known.mean(axis=0), known.std(axis=0)
known = (known - mean) / spread                               # a common scale
N = 300
links = rng.uniform(-1, 1, (N, N)) * (rng.random((N, N)) < 0.02)
links *= 0.8 / max(abs(np.linalg.eigvals(links)))             # fading memory
ears, bias = 0.15 * rng.uniform(-1, 1, (N, 3)), rng.uniform(-1, 1, N)

def listen(r, u):
    return np.tanh(links @ r + ears @ u + bias)

r, seen = np.zeros(N), []
for u in known:
    r = listen(r, u)
    seen.append(np.r_[1.0, r])
X, Y = np.array(seen[100:-1]), known[101:]                    # units -> next reading
mouth = np.linalg.solve(X.T @ X + 1e-7 * np.eye(N + 1), X.T @ Y)

for step in range(1, 401):                                    # it hears only itself
    u = np.r_[1.0, r] @ mouth
    r = listen(r, u)
    if step % 50 == 0:
        x = u[0] * spread[0] + mean[0]
        print(f"t={0.02 * step:.0f}   machine x={x:7.2f}",
              f"  storm x={data[3999 + step, 0]:7.2f}")
