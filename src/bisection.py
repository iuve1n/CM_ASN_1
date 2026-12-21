import math
from typing import Callable, List

from .types import MAX_ITER, SolverResult, TOL, is_diverged, step_is_small, value_status


def bisection(
    f: Callable[[float], float],
    a: float,
    b: float,
    problem: str = "",
    tol: float = TOL,
    max_iter: int = MAX_ITER,
) -> SolverResult:
    try:
        fa = f(a)
        fb = f(b)
    except ZeroDivisionError:
        return SolverResult("bisection", problem, None, 0, None, None, "failed", [])

    if fa == 0.0:
        return SolverResult("bisection", problem, a, 0, None, 0.0, "converged", [])
    if fb == 0.0:
        return SolverResult("bisection", problem, b, 0, None, 0.0, "converged", [])
    if not math.isfinite(fa) or not math.isfinite(fb):
        return SolverResult("bisection", problem, None, 0, None, None, "diverged", [])
    if (fa > 0) == (fb > 0):
        return SolverResult("bisection", problem, None, 0, None, None, "no_bracket", [])

    steps: List[float] = []
    previous = None
    midpoint = a
    fmid = fa

    for iteration in range(1, max_iter + 1):
        midpoint = (a + b) / 2
        step = None if previous is None else abs(midpoint - previous)
        if is_diverged(midpoint):
            if step is not None:
                steps.append(step)
            return SolverResult("bisection", problem, midpoint, iteration, step, None, "diverged", steps)
        try:
            fmid = f(midpoint)
        except ZeroDivisionError:
            return SolverResult("bisection", problem, midpoint, iteration, None, None, "failed", steps)

        status = value_status(midpoint, fmid)
        if status == "diverged":
            return SolverResult("bisection", problem, midpoint, iteration, None, None, status, steps)

        if step is not None:
            steps.append(step)
        if status == "converged" or step_is_small(step, tol):
            return SolverResult("bisection", problem, midpoint, iteration, step, abs(fmid), "converged", steps)

        if (fa > 0) != (fmid > 0):
            b, fb = midpoint, fmid
        else:
            a, fa = midpoint, fmid
        previous = midpoint

    return SolverResult(
        "bisection",
        problem,
        midpoint,
        max_iter,
        steps[-1] if steps else None,
        abs(fmid),
        "max_iter",
        steps,
    )
