from math import floor, log

points, x, y = [], 0.1, 0.1
for n in range(300_000):
    x, y = 1 - 1.4 * x * x + y, 0.3 * x
    if n > 100:
        points.append((x, y))

last = None
for k in range(2, 9):                              # boxes of side 1/4, 1/8, ...
    size = 0.5 ** k
    filled = len({(floor(a / size), floor(b / size)) for a, b in points})
    slope = "" if last is None else f"{log(filled / last) / log(2):.2f}"
    print(f"1/{2 ** k:<4d} {filled:6d}  {slope}")
    last = filled
