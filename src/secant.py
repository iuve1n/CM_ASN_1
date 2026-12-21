import math
from typing import Callable, List

from .types import MAX_ITER, SolverResult, TOL, is_diverged, step_is_small, value_status


def secant(
    f: Callable[[float], float],
    x0: float,
    x1: float,
    problem: str = "",
    tol: float = TOL,
    max_iter: int = MAX_ITER,
) -> SolverResult:
    try:
        f0 = f(x0)
        f1 = f(x1)
    except ZeroDivisionError:
        return SolverResult("secant", problem, x1, 0, None, None, "failed", [])

    if is_diverged(x0) or is_diverged(x1):
        return SolverResult("secant", problem, x1, 0, None, None, "diverged", [])
    if not math.isfinite(f0) or not math.isfinite(f1):
        return SolverResult("secant", problem, x1, 0, None, None, "diverged", [])
    if f0 == 0.0:
        return SolverResult("secant", problem, x0, 0, None, 0.0, "converged", [])
    if f1 == 0.0:
        return SolverResult("secant", problem, x1, 0, None, 0.0, "converged", [])

    steps: List[float] = []
    current = x1
    for iteration in range(1, max_iter + 1):
        denominator = f1 - f0
        if not math.isfinite(denominator):
            return SolverResult("secant", problem, current, iteration - 1, steps[-1] if steps else None, abs(f1), "diverged", steps)
        if denominator == 0.0:
            return SolverResult("secant", problem, current, iteration - 1, steps[-1] if steps else None, abs(f1), "failed", steps)

        try:
            next_x = x1 - f1 * (x1 - x0) / denominator
        except ZeroDivisionError:
            return SolverResult("secant", problem, current, iteration - 1, steps[-1] if steps else None, abs(f1), "failed", steps)

        if is_diverged(next_x):
            return SolverResult("secant", problem, next_x, iteration, None, None, "diverged", steps)

        step = abs(next_x - x1)
        steps.append(step)
        current = next_x
        try:
            next_f = f(next_x)
        except ZeroDivisionError:
            return SolverResult("secant", problem, current, iteration, step, None, "failed", steps)

        status = value_status(next_x, next_f)
        if status == "diverged":
            return SolverResult("secant", problem, current, iteration, step, None, status, steps)
        if status == "converged" or step_is_small(step, tol):
            return SolverResult("secant", problem, current, iteration, step, abs(next_f), "converged", steps)

        x0, f0 = x1, f1
        x1, f1 = next_x, next_f

    return SolverResult(
        "secant",
        problem,
        current,
        max_iter,
        steps[-1] if steps else None,
        abs(f1),
        "max_iter",
        steps,
    )
