import argparse
import json
from pathlib import Path

import numpy as np

from .problems import build_problems
from .consistency import check_results_vs_csv, validate_csv
from .bisection import bisection
from .secant import secant
from .methods_p2 import false_position, newton
from .results import write_results
from .types import SolverResult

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
    ap.add_argument("--out", default="outputs/results.csv")
    ap.add_argument("--hist", default="outputs/histories.json")
    args = ap.parse_args()

    runs = run_all(args.set)
    assert len(runs) == 25, len(runs)

    labelled_results = [
        SolverResult(
            m,
            p,
            result.approximation,
            result.iterations,
            result.final_step,
            result.residual,
            result.status,
            result.steps,
        )
        for p, m, result in runs
    ]
    write_results(labelled_results, args.out)
    errors = validate_csv(args.out) + check_results_vs_csv(labelled_results, args.out)
    if errors:
        raise ValueError("Invalid results CSV: " + "; ".join(errors))

    history_path = Path(args.hist)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with history_path.open("w", encoding="utf-8") as fh:
        json.dump({f"{p}|{m}": r.steps for p, m, r in runs}, fh)

    msg = f"set {args.set}: wrote {len(runs)} runs to {args.out}"
    if USING_P3_STUBS:
        msg += "  [WARNING: methods_p3 not found, fixed_point/muller returned failed stubs]"
    print(msg)


if __name__ == "__main__":
    main()
