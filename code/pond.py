def pond(x, r):
    return r * x * (1 - x)

for r in (2.0, 3.2, 3.9):
    x = 0.2
    line = []
    for year in range(10):
        line.append(f"{x:.3f}")
        x = pond(x, r)
    print(r, " ".join(line))
