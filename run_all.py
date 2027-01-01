#!/usr/bin/env python3
"""Run the programs of "Dynamical Systems and Chaos", or check that they still write what is here.

  python run_all.py                 every program in sim/, then the checks: about fifty minutes
  python run_all.py 5 12            the programs of Lessons 5 and 12 only
  python run_all.py --jobs 2        two programs at a time (they do not depend on one another)
  python run_all.py --check         the same in a temporary copy, compared with the files here
  python run_all.py --check 12      the same for single lessons

A program writes the numbers quoted in its lesson to data/num_lNN.tex, the tables behind its
figures to data/, its pictures to figures/ and its printed listings, with their output, to code/.
With --check nothing here is changed. The programs run in a copy in a temporary folder, and
every file they write is compared with the one here: text byte for byte, pictures dot for dot.

Lesson 24 has two programs and takes about twenty minutes. Lessons 20, 22 and 23 take from
three to nine minutes each. sim/tune_reservoir.py (ten minutes more) is not run: the book
uses the settings it found, which are written in sim/learn.py.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
AFTER = ["checks.py", "future_test.py", "repro_table.py"]      # these read what the others wrote, in this order
INPUTS = ["data/sunspots.csv"]                                 # the one file that no program here writes


def programs(root, lessons):
    found = sorted(p.name for p in (root / "sim").glob("l[0-9][0-9]_*.py"))
    if lessons:
        missing = [n for n in lessons if not any(int(p[1:3]) == n for p in found)]
        if missing:
            sys.exit("no program for lesson " + ", ".join(map(str, missing)))
        found = [p for p in found if int(p[1:3]) in lessons]
    return found


def run(root, name):
    start = time.time()
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    done = subprocess.run([sys.executable, str(root / "sim" / name)], cwd=root, env=env, capture_output=True, text=True)
    return name, done.returncode, time.time() - start, done.stdout, done.stderr


def run_all(root, lessons, jobs, show):
    failed = []
    names = programs(root, lessons)
    with ThreadPoolExecutor(max(1, jobs)) as pool:
        for name, code, seconds, out, err in pool.map(lambda n: run(root, n), names):
            print("-- %-22s %6.1f s%s" % (name, seconds, "" if code == 0 else "   FAILED"), flush=True)
            if show and out:
                print(out.rstrip())
            if code:
                failed.append(name); print(err.rstrip()[-1500:])
    if not lessons and not failed:
        for name in AFTER:                                      # one after another: each reads the last one's file
            name, code, seconds, out, err = run(root, name)
            print("-- %-22s %6.1f s%s" % (name, seconds, "" if code == 0 else "   FAILED"), flush=True)
            if out:
                print("   " + out.rstrip().splitlines()[-1] if name != "repro_table.py" else "   table of Appendix D written")
            if code:
                failed.append(name); print(err.rstrip()[-1500:])
    return failed


def same(a, b):
    if a.suffix == ".png":
        try:
            from PIL import Image
            with Image.open(a) as p, Image.open(b) as q:
                return p.size == q.size and p.convert("RGB").tobytes() == q.convert("RGB").tobytes()
        except ImportError:
            pass
    return a.read_bytes() == b.read_bytes()


def check(lessons, jobs):
    with tempfile.TemporaryDirectory(prefix="dsbook_check_") as tmp:
        root = Path(tmp)
        shutil.copytree(HERE / "sim", root / "sim", ignore=shutil.ignore_patterns("__pycache__"))
        for f in INPUTS:
            (root / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(HERE / f, root / f)
        failed = run_all(root, lessons, jobs, show=False)
        made = sorted(p.relative_to(root) for d in ("data", "code", "figures") for p in (root / d).rglob("*")
                      if p.is_file() and p.relative_to(root).as_posix() not in INPUTS)
        differ = [str(p) for p in made if (HERE / p).exists() and not same(root / p, HERE / p)]
        new = [str(p) for p in made if not (HERE / p).exists()]
        kept = sorted(str(p.relative_to(HERE)) for d in ("data", "code", "figures") for p in (HERE / d).glob("*")
                      if p.is_file() and p.suffix in (".tex", ".dat", ".csv", ".txt", ".py", ".out", ".png")
                      and not (root / p.relative_to(HERE)).exists()) if not lessons else []
    print("%d files written and compared; %d differ, %d are not here%s"
          % (len(made), len(differ), len(new), "; %d programs failed" % len(failed) if failed else ""))
    for label, names in (("differs", differ), ("not here", new), ("here, and not written by this run", kept)):
        for n in names:
            print("   %s: %s" % (label, n))
    return 1 if failed or differ or new else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("lessons", nargs="*", type=int, help="lesson numbers; none means all of them")
    ap.add_argument("--check", action="store_true", help="run in a temporary copy and compare with the files here")
    ap.add_argument("--jobs", type=int, default=1, help="programs to run at a time (default 1)")
    args = ap.parse_args()
    if args.check:
        sys.exit(check(args.lessons, args.jobs))
    sys.exit(1 if run_all(HERE, args.lessons, args.jobs, show=False) else 0)
