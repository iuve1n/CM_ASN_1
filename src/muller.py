import cmath
import math
from typing import Callable, List

from .types import MAX_ITER, Number, SolverResult, TOL, is_diverged, step_is_small, value_status


def _is_finite(val: Number) -> bool:
    if isinstance(val, complex):
        return math.isfinite(val.real) and math.isfinite(val.imag)
    return math.isfinite(val)


def _clean(val: Number) -> Number:
    if hasattr(val, "item"):
        val = val.item()
    return float(val.real) if isinstance(val, complex) and val.imag == 0.0 else val


def muller(
    f: Callable[[Number], Number],
    x0: Number,
    x1: Number,
    x2: Number,
    problem: str = "",
    tol: float = TOL,
    max_iter: int = MAX_ITER,
    method: str = "muller",
) -> SolverResult:
    p0, p1, p2 = _clean(x0), _clean(x1), _clean(x2)
    if is_diverged(p0) or is_diverged(p1) or is_diverged(p2):
        return SolverResult(method, problem, p2, 0, None, None, "diverged", [])

    try:
        f0, f1, f2 = _clean(f(p0)), _clean(f(p1)), _clean(f(p2))
    except ZeroDivisionError:
        return SolverResult(method, problem, p2, 0, None, None, "failed", [])
    except (OverflowError, ValueError):
        return SolverResult(method, problem, p2, 0, None, None, "diverged", [])

    if not (_is_finite(f0) and _is_finite(f1) and _is_finite(f2)):
        return SolverResult(method, problem, p2, 0, None, None, "diverged", [])
    for pt, fv in ((p0, f0), (p1, f1), (p2, f2)):
        if fv == 0:
            return SolverResult(method, problem, pt, 0, None, 0.0, "converged", [])

    steps: List[float] = []

    for iteration in range(1, max_iter + 1):
        h1, h2 = p1 - p0, p2 - p1
        if h1 == 0 or h2 == 0 or h1 + h2 == 0:
            return SolverResult(method, problem, p2, iteration - 1, steps[-1] if steps else None, abs(f2), "failed", steps)

        try:
            d1 = (f1 - f0) / h1
            d2 = (f2 - f1) / h2
            a = (d2 - d1) / (h1 + h2)
            b = a * h2 + d2
            c = f2
            disc = cmath.sqrt(b * b - 4 * a * c)
            denom = b + disc if abs(b + disc) >= abs(b - disc) else b - disc
            if not _is_finite(denom):
                return SolverResult(method, problem, p2, iteration, None, None, "diverged", steps)
            if denom == 0:
                return SolverResult(method, problem, p2, iteration - 1, steps[-1] if steps else None, abs(f2), "failed", steps)
            next_x = _clean(p2 - 2 * c / denom)
        except ZeroDivisionError:
            return SolverResult(method, problem, p2, iteration - 1, steps[-1] if steps else None, abs(f2), "failed", steps)
        except OverflowError:
            return SolverResult(method, problem, float("inf"), iteration, None, None, "diverged", steps)

        if is_diverged(next_x):
            return SolverResult(method, problem, next_x, iteration, None, None, "diverged", steps)

        step = abs(next_x - p2)
        steps.append(step)

        try:
            next_f = _clean(f(next_x))
        except ZeroDivisionError:
            return SolverResult(method, problem, next_x, iteration, step, None, "failed", steps)
        except (OverflowError, ValueError):
            return SolverResult(method, problem, next_x, iteration, step, None, "diverged", steps)

        status = value_status(next_x, next_f)
        if status == "diverged":
            return SolverResult(method, problem, next_x, iteration, step, None, "diverged", steps)
        if status == "converged" or step_is_small(step, tol):
            return SolverResult(method, problem, next_x, iteration, step, abs(next_f), "converged", steps)

        p0, f0 = p1, f1
        p1, f1 = p2, f2
        p2, f2 = next_x, next_f

    return SolverResult(method, problem, p2, max_iter, steps[-1] if steps else None, abs(f2), "max_iter", steps)
