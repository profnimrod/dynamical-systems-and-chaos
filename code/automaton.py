def step(row, rule):
    n = len(row)
    return [(rule >> (4 * row[i - 1] + 2 * row[i] + row[(i + 1) % n])) & 1
            for i in range(n)]

for rule in (90, 30):
    row = [0] * 41
    row[20] = 1
    for t in range(12):
        print("".join(".#"[c] for c in row))
        row = step(row, rule)
    print()
