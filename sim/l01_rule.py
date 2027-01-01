"""Lesson 1. A rule and a starting point: a daily dose, the pond, and two starts a millionth apart."""
import numpy as np
from dsutil import Numbers, orbit, pond, snippet, table

num = Numbers("l01")

# ---- 1. A daily dose: 40 per cent is cleared each day, then 100 mg is added.
x = orbit(lambda x: 0.6 * x + 100, 0.0, 14)
y = orbit(lambda x: 0.6 * x + 100, 500.0, 14)
table("l01_dose", n=np.arange(15), a=x, b=y)
for n in range(1, 7):
    num.set(f"dose.{n}", x[n], ".1f")
num.set("dose.10", x[10], ".1f")
num.set("dose.high1", y[1], ".0f")

# ---- 2. The pond at three settings.
for tag, r in (("a", 2.0), ("b", 3.2), ("c", 3.9)):
    z = orbit(lambda x: pond(x, r), 0.2, 60)
    table(f"l01_pond_{tag}", n=np.arange(61), x=z)
    for n in range(0, 9):
        num.set(f"pond.{tag}{n}", z[n], ".3f")
z = orbit(lambda x: pond(x, 3.2), 0.2, 400)
num.set("two.lo", min(z[-2:]), ".4f")
num.set("two.hi", max(z[-2:]), ".4f")

# ---- 3. Two starts that differ by one part in a million.
a = orbit(lambda x: pond(x, 3.9), 0.2, 60)
b = orbit(lambda x: pond(x, 3.9), 0.200001, 60)
table("l01_part", n=np.arange(61), a=a, b=b, d=np.abs(a - b))
gap = np.abs(a - b)
num.set("part.n", int(np.argmax(gap > 0.1)), "d")
for n in (5, 10, 15, 20, 25):
    num.set(f"part.d{n}", gap[n], ".1e")
c = orbit(lambda x: pond(x, 3.9), 0.2 + 1e-12, 100)
a = orbit(lambda x: pond(x, 3.9), 0.2, 100)
num.set("part.a42", a[42], ".2f"); num.set("part.b42", b[42], ".2f")
num.set("part.n12", int(np.argmax(np.abs(a - c) > 0.1)), "d")

snippet("pond", '''
def pond(x, r):
    return r * x * (1 - x)

for r in (2.0, 3.2, 3.9):
    x = 0.2
    line = []
    for year in range(10):
        line.append(f"{x:.3f}")
        x = pond(x, r)
    print(r, " ".join(line))
''')
num.write()
