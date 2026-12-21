# Assignment 1: finding roots numerically

This Python program implements six numerical methods for the four assigned problems. The configured problem data is for set F. Run outputs are saved in `outputs/`.

## Requirements

Use Python 3.9 or newer. Create and activate a virtual environment, then install the required packages:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run the program

Generate the results and step histories:

```sh
python -m src.run_experiment --set F
```

Check the converged results against library solvers:

```sh
python -m src.verify --set F
```

Validate the CSV and write the summary table:

```sh
python -m src.consistency outputs/results.csv --write-table outputs/summary_table.md
```

Create the four step-size plots:

```sh
python -m src.plotting
```

Replace `F` with another set letter from `A` to `F` when needed.

## Work distribution

| Team member | Work |
| --- | --- |
| Olzhas Assemgazy | Bisection and Secant; shared stopping, counting, status, and CSV output rules |
| Alisher Alimbaev | False Position and Newton-Raphson with an analytical derivative; experiment runner and library-solver checks |
| Abilmansur Berikzhan | Fixed-Point and Muller's method with complex arithmetic; step-size plots and CSV/table checks |

## Proposed peer scores

| Team member | Score |
| --- | ---: |
| Olzhas Assemgazy | 10/10 |
| Alisher Alimbaev | 10/10 |
| Abilmansur Berikzhan | 10/10 |

These are proposed team scores. Each member should confirm the scores before they are submitted.
