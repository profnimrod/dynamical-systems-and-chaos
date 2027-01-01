import numpy as np

def forecast(record, now, ahead):
    past = record[:now]                          # readings 0 to now-1, and no others
    scale = past.std()                           # even the scale comes from the past
    ends = np.arange(1, now - ahead)             # moments whose sequel is known by now
    unlike = np.hypot(past[ends] - past[-1], past[ends - 1] - past[-2]) / scale
    best = ends[np.argsort(unlike)[:4]]          # the four most similar moments
    return np.array([past[best + k].mean() for k in range(1, ahead + 1)])

rng = np.random.default_rng(11)
t = np.arange(400)
record = np.sin(2 * np.pi * t / 11.3) + 0.2 * rng.standard_normal(400)
issued = forecast(record, now=300, ahead=5)

other = record.copy()
other[300:] = 1000 * rng.standard_normal(100)    # a wildly different future
print("issued now:         ", issued.round(3))
print("with another future:", forecast(other, 300, 5).round(3))
print("the same forecast:  ", np.array_equal(issued, forecast(other, 300, 5)))
