from math import log

def exponent(r, years=100_000):
    x = 0.3
    for year in range(1000):                  # let the orbit settle
        x = r * x * (1 - x)
    total = 0.0
    for year in range(years):
        total += log(abs(r * (1 - 2 * x)))    # log of the stretching at this point
        x = r * x * (1 - x)
    return total / years

for r in (3.2, 3.5, 3.9, 4.0):
    print(r, f"{exponent(r):+.3f}")
