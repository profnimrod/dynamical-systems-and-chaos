def f(x):
    return x * (1 - x)              # rate of change: logistic growth

for h in (0.5, 2.2, 2.8):           # length of a time step
    x = 0.1
    for step in range(200):         # let it settle
        x = x + h * f(x)
    line = []
    for step in range(6):
        x = x + h * f(x)
        line.append(f"{x:.3f}")
    print(h, " ".join(line))
