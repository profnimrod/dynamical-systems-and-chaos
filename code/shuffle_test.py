import random

def error(x):                                # forecast each from the most similar one
    total = 0.0
    for i in range(len(x) - 1):
        others = (k for k in range(len(x) - 1) if k != i)
        j = min(others, key=lambda k: abs(x[k] - x[i]))
        total += (x[j + 1] - x[i + 1]) ** 2
    return (total / (len(x) - 1)) ** 0.5

random.seed(5)
x, record = 0.37, []
for year in range(200):
    record.append(x + random.gauss(0, 0.03))      # a pond at r = 4, badly measured
    x = 4 * x * (1 - x)

mine = error(record)
others = sorted(error(random.sample(record, 200)) for i in range(19))
print(f"record {mine:.3f}   shuffled copies from {others[0]:.3f} to {others[-1]:.3f}")
print("better than all 19" if mine < others[0] else "not out of the ordinary")
