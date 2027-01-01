# Dynamical Systems and Chaos: programs and data

The programs behind every computed number and every figure made from data in

> Kurt A. Richardson, *Dynamical Systems and Chaos: From Simple Rules to Laws Learned from Data*.
> The Shape of Chance, Volume X.
> Emergent Publications, 2027. ISBN 979-8-955605-19-7 (paperback), 979-8-955605-20-3 (e-book).

The book explains the ideas. This repository lets a reader run the programs, change them and check
the results. It does not contain the text of the book.

## Getting started

Python 3 is needed, with NumPy, SciPy and Pillow. The published files were made with
Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1 and Pillow 13.0.0. No graphics processor is used.

```
git clone https://github.com/profnimrod/dynamical-systems-and-chaos.git
cd dynamical-systems-and-chaos

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python code/pond.py                # a short listing, as printed in the book
python run_all.py 12               # everything behind Lesson 12, in 20 seconds
python run_all.py                  # every program, then the checks: about fifty minutes
python run_all.py --jobs 2         # the same, two programs at a time
python run_all.py --check 12       # Lesson 12 again, in a temporary copy, compared with the files here
python run_all.py --check          # the same for every lesson
```

Run everything from the top folder. Each listing in `code/` is complete and needs only NumPy. It
prints what is in the file of the same name that ends in `.out`.

## What is here

| folder or file | contents |
|---|---|
| `sim/` | one program for each lesson and a second for Lesson 24. They share `dsutil.py` (the systems used throughout, and the writing of tables and numbers) and `learn.py` (every forecasting method of Parts VI and VII) |
| `code/` | the 23 short listings printed in the book, each with the output that is printed under it (`.out`) |
| `data/` | everything the programs wrote. `num_lNN.tex` holds the numbers quoted in Lesson NN, and `num_sun.tex` those of the Sun in Lesson 24: 1,200 in all. The 139 `.dat` files are the tables behind the figures. `l24_forecasts.csv` has one line for every forecast in the comparison of Lesson 24. `sunspots.csv` is the one file here that no program wrote |
| `figures/` | the 18 pictures that the programs draw dot by dot: the settled pond for each value of *r* (Lessons 8 and 22), Hénon's attractor, the basins of Newton's method and the struck rotor of the cover (Lesson 13), and the rows of cells (Lesson 15) |
| `run_all.py` | runs the programs in order, or with `--check` compares what they write with the files here |
| `requirements.txt` | the packages needed, and the versions used for the book |

## Lessons, programs and listings

| lesson | title | program | listings |
|---|---|---|---|
| | **Part I. Rules That Run** | | |
| 1 | A Rule and a Starting Point | [`l01_rule.py`](sim/l01_rule.py) | [`pond.py`](code/pond.py) |
| 2 | Fixed Points and Cobwebs | [`l02_fixed_points.py`](sim/l02_fixed_points.py) | [`cosine_key.py`](code/cosine_key.py) |
| 3 | Flows on a Line | [`l03_flows.py`](sim/l03_flows.py) | [`euler_growth.py`](code/euler_growth.py) |
| 4 | Tipping Points | [`l04_tipping.py`](sim/l04_tipping.py) |  |
| | **Part II. Two Quantities at Once** | | |
| 5 | The Phase Plane | [`l05_plane.py`](sim/l05_plane.py) | [`predator_prey.py`](code/predator_prey.py) |
| 6 | Near a Resting Point | [`l06_linear.py`](sim/l06_linear.py) |  |
| 7 | Rhythms That Keep Themselves Going | [`l07_cycles.py`](sim/l07_cycles.py) | [`vanderpol.py`](code/vanderpol.py) |
| | **Part III. Chaos** | | |
| 8 | The Road to Chaos | [`l08_road.py`](sim/l08_road.py) | [`doubling_road.py`](code/doubling_road.py) |
| 9 | Stretch and Fold | [`l09_stretch.py`](sim/l09_stretch.py) | [`doubling_map.py`](code/doubling_map.py) |
| 10 | Measuring Chaos | [`l10_lyapunov.py`](sim/l10_lyapunov.py) | [`lyapunov_pond.py`](code/lyapunov_pond.py) |
| 11 | The Statistics of Chaos | [`l11_statistics.py`](sim/l11_statistics.py) | [`time_average.py`](code/time_average.py) |
| | **Part IV. Strange Attractors and Forecasts** | | |
| 12 | Lorenz's Weather | [`l12_lorenz.py`](sim/l12_lorenz.py) | [`lorenz_run.py`](code/lorenz_run.py) |
| 13 | Strange Shapes | [`l13_fractals.py`](sim/l13_fractals.py) | [`henon_boxes.py`](code/henon_boxes.py) |
| 14 | How Far Ahead? | [`l14_forecast.py`](sim/l14_forecast.py) | [`ensemble.py`](code/ensemble.py) |
| | **Part V. Many Parts, Simple Rules** | | |
| 15 | Rows of Cells | [`l15_automata.py`](sim/l15_automata.py) | [`automaton.py`](code/automaton.py) |
| 16 | Networks of Switches | [`l16_boolean.py`](sim/l16_boolean.py) | [`switches.py`](code/switches.py) |
| 17 | Falling into Step | [`l17_sync.py`](sim/l17_sync.py) | [`fireflies.py`](code/fireflies.py) |
| | **Part VI. Reading the Record** | | |
| 18 | One Measurement Is Enough | [`l18_delay.py`](sim/l18_delay.py) | [`delay_picture.py`](code/delay_picture.py) |
| 19 | Forecasting by Analogy | [`l19_analogue.py`](sim/l19_analogue.py) | [`analogue.py`](code/analogue.py), [`honest.py`](code/honest.py) |
| 20 | Chaos or Noise? | [`l20_noise.py`](sim/l20_noise.py) | [`shuffle_test.py`](code/shuffle_test.py) |
| | **Part VII. Learning the Rule** | | |
| 21 | The Best Straight-Line Rule | [`l21_linear.py`](sim/l21_linear.py) | [`swinging_deck.py`](code/swinging_deck.py) |
| 22 | Finding the Equations | [`l22_equations.py`](sim/l22_equations.py) | [`find_the_pond.py`](code/find_the_pond.py) |
| 23 | Machines That Learn to Run | [`l23_reservoir.py`](sim/l23_reservoir.py) | [`reservoir.py`](code/reservoir.py) |
| 24 | Choosing, and a Real Record | [`l24_choosing.py`](sim/l24_choosing.py), [`l24_sun.py`](sim/l24_sun.py) | [`rolling.py`](code/rolling.py) |

## The checks

`python run_all.py` ends with three more programs, which can also be run one at a time.

| program | what it does |
|---|---|
| `sim/checks.py` | computes 138 of the printed numbers a second time without the routines of the lessons: by exact formulas where there are any, by other algorithms where there are not, and with SciPy's solvers in place of fixed steps. The results are in `data/checks.txt` |
| `sim/future_test.py` | makes 590 forecasts twice, the second time from a record in which everything after the moment of the forecast has been replaced by large random numbers. No forecast may change. The list is in `data/future_test.txt` |
| `sim/repro_table.py` | writes the table of Appendix D: the seeds and listings of every program, and the versions of the software |

`sim/tune_reservoir.py` is the search behind the reservoir's settings (`data/tune_reservoir.txt`). It
takes about ten minutes and is not needed for anything else: the settings it found are written in
`sim/learn.py`.

## Will the numbers come out the same?

Every random number comes from a generator with a fixed seed, and Appendix D of the book lists the seeds.
With the versions above, on the machine that made these files, `python run_all.py --check` reports no file
that differs. With other versions, or on another machine, some may. There are two reasons. NumPy allows
the stream of numbers for a given seed to change from one release to the next. And computers that round
one sum differently will follow a chaotic orbit together for a while and then part for good, which is the
subject of the book. Averages, exponents and success rates are not affected in that way, and should agree
with the printed ones within the errors quoted beside them. Single orbits may not. `data/num_repro.tex`
records the versions of the software, so it differs whenever yours do.

## The record of the Sun

`data/sunspots.csv` holds the yearly sunspot numbers from 1700 to 2008, as compiled by the National
Geophysical Data Center of the United States. They are in the public domain, and were taken from the copy
distributed with the Python library statsmodels (version 0.15.0). No value has been changed. The
international record was revised in 2015 and put on a different scale, so a present-day table will not
agree with this one.

## Licence and citation

The programs are under the MIT licence (see `LICENSE`). If you use them, please cite the book.
`CITATION.cff` has the details.
