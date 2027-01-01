def settled(r, n=16):
    x = 0.5
    for year in range(100_000):             # let the orbit settle
        x = r * x * (1 - x)
    seen = []
    for year in range(n):
        x = r * x * (1 - x)
        seen.append(round(x, 6))
    return sorted(set(seen))

for r in (2.9, 3.3, 3.5, 3.55, 3.566, 3.6, 3.83):
    s = settled(r)
    print(r, "period", len(s) if len(s) < 16 else "16 or more, or none")
