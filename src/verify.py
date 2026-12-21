import argparse

import numpy as np
from scipy.optimize import brentq, newton as sp_newton

from .problems import P1_DATA, P234_DATA, build_problems
from .run_experiment import run_all

TOL_X = 1e-6


def reference_roots(set_letter):
    probs = build_problems(set_letter)
    refs = {}
    c2, c1, c0 = P1_DATA[set_letter]["c"]
    refs["P1"] = np.roots([1, c2, c1, c0])
    a, b = probs["P2"]["ab"]
    refs["P2"] = [brentq(probs["P2"]["f"], a, b, xtol=1e-14)]
    r = P234_DATA[set_letter]["r"]
    refs["P3"] = [float(r)]
    s = P234_DATA[set_letter]["s"]
    a, b = probs["P4"]["ab"]
    refs["P4"] = [brentq(probs["P4"]["f"], a, b, xtol=1e-14)]
    return refs, probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=list("ABCDEF"))
    args = ap.parse_args()

    refs, probs = reference_roots(args.set)
    runs = run_all(args.set)

    bad = 0
    print(f"Library reference roots, set {args.set}:")
    for p, roots in refs.items():
        print(f"  {p}: {np.round(roots, 10)}")

    for p in ["P1", "P2", "P3", "P4"]:
        pb = probs[p]
        mine = [r for q, m, r in runs if q == p and m == "newton"][0]
        if mine.status == "converged" and mine.approximation is not None:
            try:
                lib = sp_newton(pb["f"], pb["x0"], fprime=pb["df"], tol=1e-12, maxiter=500)
                ok = abs(complex(mine.approximation) - complex(lib)) < TOL_X
                print(f"  Newton {p}: mine={mine.approximation} scipy={lib} {'OK' if ok else 'MISMATCH'}")
                bad += (not ok)
            except RuntimeError:
                print(f"  Newton {p}: scipy did not converge (mine={mine.approximation})")

    print("\nCheck of every converged run against library roots:")
    for p, m, r in runs:
        if r.status != "converged" or r.approximation is None:
            print(f"  {p:2s} {m:15s} status={r.status:10s} (not checked)")
            continue
        err = min(abs(complex(r.approximation) - complex(z)) for z in refs[p])
        ok = err < TOL_X
        bad += (not ok)
        print(f"  {p:2s} {m:15s} x={complex(r.approximation):.10g} |x-root|={err:.2e} {'OK' if ok else 'MISMATCH'}")

    print("\nALL CONVERGED RUNS MATCH THE LIBRARY" if bad == 0 else f"\n{bad} PROBLEM(S) FOUND")


if __name__ == "__main__":
    main()