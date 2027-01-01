import numpy as np

t = 0.2 * np.arange(200)                                      # readings every 0.2 s
w, fade = np.sqrt(1 - 0.05**2), np.exp(-0.05 * t)             # x'' = -x - 0.1 x'
position = fade * (np.cos(w * t) + 0.05 * np.sin(w * t) / w)  # let go from rest at 1
speed = -fade * np.sin(w * t) / w                             # its rate of change
record = np.column_stack((position, speed))
before, after = record[:-1], record[1:]
A = np.linalg.lstsq(before, after, rcond=None)[0].T           # the best rule
trace, det = A[0, 0] + A[1, 1], A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]
size = det ** 0.5                                             # factor per reading
turn = np.arccos(trace / 2 / size)                            # angle per reading
print(A.round(4))
print(f"period {2 * np.pi * 0.2 / turn:.3f}",
      f"  fades by a factor e in {-0.2 / np.log(size):.1f}")
