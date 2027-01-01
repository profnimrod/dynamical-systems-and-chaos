"""Appendix D. For every program: the seeds of its random number generators and the listings it writes, read from the
programs themselves, and the versions of the software that ran them. Run it after the others:  python3 sim/repro_table.py"""
import platform
import re
from pathlib import Path
import numpy as np
import scipy
from dsutil import DATA, Numbers

SIM = Path(__file__).resolve().parent
tex = lambda s: s.replace("_", r"\_")
rows = []
for f in sorted(SIM.glob("l[0-9][0-9]_*.py")):
    src = f.read_text()
    body = re.sub(r'snippet\(\s*"\w+",\s*(\'\'\'|""").*?\1\)', "", src, flags=re.S)      # the listings have seeds of their own
    exprs = [e.strip() for e in re.findall(r"default_rng\(([^()]*(?:\([^()]*\))?[^()]*)\)", body)]
    fixed = list(dict.fromkeys(e for e in exprs if e.isdigit()))
    derived = any(not e.isdigit() for e in exprs)
    listings = list(dict.fromkeys(re.findall(r'snippet\(\s*"(\w+)"', src)))
    tag = re.search(r'Numbers\("(\w+)"\)', src).group(1)
    keys = (DATA / f"num_{tag}.tex").read_text().count(r"\dsset")
    fixed = fixed or [re.search(r"\d+", e).group() for e in exprs[:1]]
    seeds = ", ".join(fixed) + ("$^\\ast$" if derived else "") if exprs else "none"
    rows.append(f"{int(f.name[1:3])} & \\code{{{tex(f.name)}}} & {seeds} & {', '.join(tex(x) for x in listings) or '--'} & {keys}\\\\")
(DATA / "repro_rows.tex").write_text("\n".join(rows) + "\n", newline="\n")

num = Numbers("repro")
num.set("python", platform.python_version()); num.set("numpy", np.__version__); num.set("scipy", scipy.__version__)
num.set("bitgen", type(np.random.default_rng(0).bit_generator).__name__); num.set("scripts", len(rows), "d")
grid = [m.count(",") + 1 for m in re.findall(r"for (?:radius|gain) in \(([^)]*)\)", (SIM / "tune_reservoir.py").read_text())]
num.set("grid", 3 * grid[0] * grid[1], "d")                  # three penalties for each
num.set("future", re.search(r"(\d+) forecasts made twice, 0 changed", (DATA / "future_test.txt").read_text()).group(1))
num.set("checks", re.search(r"(\d+) checks, 0 failed", (DATA / "checks.txt").read_text()).group(1))
num.write()
print("\n".join(rows))
