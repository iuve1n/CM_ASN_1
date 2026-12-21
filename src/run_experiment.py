import argparse
import csv
import json

import numpy as np

from .problems import build_problems
from .types import SolverResult
from .bisection import bisection
from .secant import secant
from .methods_p2 import false_position, newton

try:
    from .methods_p3 import fixed_point, muller
    USING_P3_STUBS = False
except ImportError:
    USING_P3_STUBS = True

    def fixed_point(f, g, x0, problem=""):
        return SolverResult("fixed_point", problem, None, 0, None, None, "failed", [])

    def muller(f, x0, x1, x2, problem=""):
        return SolverResult("muller", problem, None, 0, None, None, "failed", [])


METHODS = ["bisection", "false_position", "fixed_point", "secant", "newton", "muller"]
HEADER = ["problem", "method", "final_approximation", "iterations", "final_step", "residual", "status"]


def run_method(method, pname, pb):
    f, df, g = pb["f"], pb["df"], pb["g"]
    a, b = pb["ab"]
    if method == "bisection":
        return bisection(f, a, b, problem=pname)
    if method == "false_position":
        return false_position(f, a, b, problem=pname)
    if method == "fixed_point":
        return fixed_point(f, g, pb["x0"], problem=pname)
    if method == "secant":
        return secant(f, a, b, problem=pname)
    if method == "newton":
        return newton(f, df, pb["x0"], problem=pname)
    if method == "muller":
        return muller(f, a, (a + b) / 2, b, problem=pname)
    raise ValueError(method)


def fmt_x(x):
    if x is None:
        return "-"
    z = complex(x)
    if z.imag == 0:
        return f"{z.real:.15g}"
    return f"{z.real:.15g}{z.imag:+.15g}j"


def fmt_num(v, spec):
    return "-" if v is None else format(float(v), spec)


def to_row(problem, method, res: SolverResult):
    return [
        problem,
        method,
        fmt_x(res.approximation),
        res.iterations,
        fmt_num(res.final_step, ".6e"),
        fmt_num(res.residual, ".6e"),
        res.status,
    ]


def run_all(set_letter):
    probs = build_problems(set_letter)
    runs = []
    with np.errstate(all="ignore"):
        for pname in ["P1", "P2", "P3", "P4"]:
            for m in METHODS:
                runs.append((pname, m, run_method(m, pname, probs[pname])))
        pb = probs["P1"]
        runs.append(("P1", "muller_extra", muller(pb["f"], *pb["extra"], problem="P1")))
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=list("ABCDEF"))
    ap.add_argument("--out", default="results.csv")
    ap.add_argument("--hist", default="histories.json")
    args = ap.parse_args()

    runs = run_all(args.set)
    assert len(runs) == 25, len(runs)

    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(HEADER)
        for p, m, r in runs:
            w.writerow(to_row(p, m, r))

    with open(args.hist, "w", encoding="utf-8") as fh:
        json.dump({f"{p}|{m}": r.steps for p, m, r in runs}, fh)

    msg = f"set {args.set}: wrote {len(runs)} runs to {args.out}"
    if USING_P3_STUBS:
        msg += "  [WARNING: methods_p3 not found, fixed_point/muller returned failed stubs]"
    print(msg)


if __name__ == "__main__":
    main()