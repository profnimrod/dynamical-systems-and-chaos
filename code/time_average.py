def averages(x, years):
    total = squares = 0.0
    for year in range(years):
        total += x
        squares += x * x
        x = 4 * x * (1 - x)
    mean = total / years
    return mean, squares / years - mean * mean

for start in (0.1234, 0.5678, 0.9876, 0.75):
    mean, variance = averages(start, 100_000)
    print(start, f"mean {mean:.4f}  variance {variance:.4f}")
