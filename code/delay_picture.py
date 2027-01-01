from math import pi, sin

record = [sin(2 * pi * i / 40) for i in range(400)]        # 40 readings in each cycle

for lag in (1, 10, 20):
    pairs = [(record[i], record[i - lag]) for i in range(lag, 400)]
    widest = max(abs(a - b) for a, b in pairs)
    roundness = max(abs(a * a + b * b - 1) for a, b in pairs)
    print(f"lag {lag:2d}   furthest from the diagonal {widest:.2f}",
          f"  from a circle {roundness:.2f}")
