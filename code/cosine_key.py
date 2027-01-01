from math import cos

x = 1.0
for press in range(1, 61):
    x = cos(x)
    if press in (1, 2, 3, 10, 20, 40, 60):
        print(press, f"{x:.10f}")
