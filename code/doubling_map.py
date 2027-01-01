from fractions import Fraction

x = 0.1                              # an ordinary computer number
y = Fraction(1, 10)                  # the exact fraction one tenth
for n in range(61):
    if n in (0, 1, 2, 3, 4, 20, 40, 50, 55, 60):
        print(n, x, y)
    x = (2 * x) % 1.0
    y = (2 * y) % 1
