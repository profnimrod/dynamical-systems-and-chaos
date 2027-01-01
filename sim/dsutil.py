"""Shared helpers for the programs of the course "Dynamical Systems and Chaos".

Every program in this folder is self-contained apart from this module. Each one writes plain-text
tables to ../data (read by the figures) and a file of quoted numbers, ../data/num_<tag>.tex (read
by the text), so that every number printed in the course comes from a run that can be repeated.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # one thread: the same rounding on every run
import contextlib
import io
import runpy
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA, CODE, FIGS = ROOT / "data", ROOT / "code", ROOT / "figures"
for folder in (DATA, CODE, FIGS):
    folder.mkdir(exist_ok=True)


# ---------------------------------------------------------------- output for the text and figures
def table(name, **cols):
    """Write equal-length columns to data/<name>.dat with a header row."""
    keys = list(cols)
    arr = np.column_stack([np.asarray(cols[k], dtype=float) for k in keys])
    with open(DATA / f"{name}.dat", "w", newline="\n") as f:
        f.write(" ".join(keys) + "\n")
        for row in arr:
            f.write(" ".join(f"{v:.6g}" for v in row) + "\n")


def pieces(name, curves, cols=("x", "y")):
    """Write several curves to one file, with a row of nan between them."""
    with open(DATA / f"{name}.dat", "w", newline="\n") as f:
        f.write(" ".join(cols) + "\n")
        for c in curves:
            for row in np.column_stack(c):
                f.write(" ".join(f"{v:.6g}" for v in row) + "\n")
            f.write(" ".join(["nan"] * len(cols)) + "\n")


def hist_steps(name, x, bins, lo, hi):
    """Density histogram for a step plot: columns x (bin edges) and y, relative to all samples."""
    h, edges = np.histogram(x, bins=bins, range=(lo, hi))
    dens = h / (len(x) * (edges[1] - edges[0]))
    table(name, x=edges, y=np.append(dens, dens[-1]))


def arrows(name, curves, at=(0.5,), span=3):
    """Short arrows along curves, for a quiver plot: a point and the displacement from it."""
    with open(DATA / f"{name}.dat", "w", newline="\n") as f:
        f.write("x y u v\n")
        for x, y in curves:
            for q in at:
                i = min(int(q * (len(x) - 1)), len(x) - 1 - span)
                f.write(f"{x[i]:.5g} {y[i]:.5g} {x[i + span] - x[i]:.4g} {y[i + span] - y[i]:.4g}\n")


def rows(name, lines):
    """Rows of a LaTeX table, read by \\rowsfrom."""
    (DATA / f"{name}.tex").write_text("\n".join(lines) + "\n", newline="\n")


def picture(name, grey):
    """Save a 2-D array of values from 0 (white) to 1 (navy) as figures/<name>.png."""
    from PIL import Image
    g = np.clip(np.asarray(grey, dtype=float), 0, 1)[..., None]
    rgb = 255 * (1 - g) + np.array([31, 58, 95]) * g
    Image.fromarray(rgb.round().astype(np.uint8)).save(FIGS / f"{name}.png", optimize=True)


def colour_picture(name, index, palette):
    """Save a 2-D array of whole numbers as figures/<name>.png; palette[k] is the colour (red, green, blue) of the value k."""
    from PIL import Image
    Image.fromarray(np.asarray(palette, dtype=np.uint8)[np.asarray(index)]).save(FIGS / f"{name}.png", optimize=True)


def sci(x, digits=2):
    """LaTeX scientific notation, e.g. 3.2\\times10^{-5}."""
    if x == 0:
        return "0"
    e = int(np.floor(np.log10(abs(x))))
    m = round(x / 10.0**e, digits - 1)
    if abs(m) >= 10:
        m, e = m / 10, e + 1
    return f"{m:.{digits - 1}f}\\times10^{{{e}}}"


def grouped(n):
    """Integer with thin-space thousands separators, e.g. 12\\,400."""
    return f"{int(round(n)):,}".replace(",", "\\,")


class Numbers:
    """Collects the numbers a lesson quotes and writes them as LaTeX macros."""

    def __init__(self, tag):
        self.tag, self.items = tag, {}

    def set(self, key, value, fmt=".4g"):
        s = value if isinstance(value, str) else format(value, fmt)
        if s.startswith("-") and not s.strip("-0."):          # no "-0.00"
            s = s[1:]
        self.items[f"{self.tag}.{key}"] = s
        return s

    def write(self, show=True):
        with open(DATA / f"num_{self.tag}.tex", "w", newline="\n") as f:
            for k, v in self.items.items():
                f.write(f"\\dsset{{{k}}}{{{v}}}\n")
        if show:
            print("  ".join(f"{k.split('.', 1)[1]}={v}" for k, v in self.items.items()))


def snippet(name, text):
    """Save a listing as code/<name>.py, run it, and save what it prints as code/<name>.out."""
    (CODE / f"{name}.py").write_text(text.strip("\n") + "\n", newline="\n")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        runpy.run_path(str(CODE / f"{name}.py"), run_name="__main__")
    (CODE / f"{name}.out").write_text(buf.getvalue(), newline="\n")
    print(f"--- {name}\n{buf.getvalue()}", end="")


# ---------------------------------------------------------------- systems used in several lessons
def pond(x, r):
    """The pond (the logistic map)."""
    return r * x * (1 - x)


def orbit(f, x0, n):
    """x0 and its n successors under the rule f."""
    out = np.empty((n + 1,) + np.shape(x0))
    out[0] = x0
    for i in range(n):
        out[i + 1] = f(out[i])
    return out


def lorenz(u, sigma=10.0, r=28.0, b=8 / 3):
    """Rates of change for Lorenz's equations; u has shape (3, ...)."""
    x, y, z = u
    return np.array([sigma * (y - x), x * (r - z) - y, x * y - b * z])


def vdp(u, mu=1.0):
    """Rates of change for Van der Pol's oscillator."""
    x, y = u
    return np.array([y, mu * (1 - x * x) * y - x])


def rk4_step(f, u, h):
    k1 = f(u)
    k2 = f(u + 0.5 * h * k1)
    k3 = f(u + 0.5 * h * k2)
    k4 = f(u + h * k3)
    return u + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def rk4(f, u0, h, n, every=1):
    """Fourth-order Runge-Kutta: the state after 0, every, 2*every, ... steps, along axis 0."""
    u = np.array(u0, dtype=float)
    out = np.empty((n // every + 1,) + u.shape)
    out[0] = u
    for i in range(1, n + 1):
        u = rk4_step(f, u, h)
        if i % every == 0:
            out[i // every] = u
    return out


def batch_se(x, batches=50):
    """Standard error of the mean of a correlated series, from the means of long batches."""
    m = len(x) // batches
    means = np.asarray(x[: m * batches]).reshape(batches, m).mean(axis=1)
    return means.std(ddof=1) / np.sqrt(batches)


def wilson(k, n, z=1.96):
    """A 95 per cent interval for a proportion k/n (Wilson's)."""
    p = k / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return mid - half, mid + half
