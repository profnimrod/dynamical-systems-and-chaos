import csv
import numpy as np

table = csv.DictReader(open("data/sunspots.csv"))
s = np.array([float(row["number"]) for row in table])
first = 209                                        # first year to forecast: 1909
m, far = 9, 5                                      # years looked back at, years ahead

def forecast(past):
    rows = [np.r_[1.0, past[i - m : i]] for i in range(m, len(past))]
    c = np.linalg.lstsq(np.array(rows), past[m:], rcond=None)[0]   # past only
    out = list(past)
    for _ in range(far):
        out.append(c @ np.r_[1.0, out[-m:]])
    return np.array(out[-far:])

wrong, lazy = [], []
for now in range(first, len(s) - far + 1):         # stand at each year in turn
    truth = s[now : now + far]
    wrong.append(forecast(s[:now]) - truth)
    lazy.append(s[now - 11 : now - 11 + far] - truth)
for name, e in (("straight-line rule", wrong), ("eleven years before", lazy)):
    rms = np.sqrt(np.mean(np.square(e), axis=0))
    print(f"{name:20s}", np.round(rms, 1))
