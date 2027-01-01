def pond(n, x=0.3):
    out = []
    for year in range(n):
        out.append(x)
        x = 3.9 * x * (1 - x)
    return out

record = pond(3010)
past, future = record[:3000], record[3000:]
now = past[-3:]                                    # the last three years

def unlike(i):                                     # how far the years up to i differ
    return sum((a - b) ** 2 for a, b in zip(past[i - 2 : i + 1], now))

best = sorted(range(2, 2989), key=unlike)[:4]      # the four most similar stretches
for lead in range(1, 11):
    guess = sum(past[i + lead] for i in best) / 4  # what followed them, on average
    print(lead, f"forecast {guess:.3f}   truth {future[lead - 1]:.3f}")
