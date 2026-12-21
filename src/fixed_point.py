from typing import Callable, List

from .types import MAX_ITER, SolverResult, TOL, is_diverged, step_is_small, value_status


def _to_num(val):
    return val.item() if hasattr(val, "item") else val


def fixed_point(
    f: Callable[[float], float],
    g: Callable[[float], float],
    x0: float,
    problem: str = "",
    tol: float = TOL,
    max_iter: int = MAX_ITER,
) -> SolverResult:
    if is_diverged(x0):
        return SolverResult("fixed_point", problem, x0, 0, None, None, "diverged", [])

    try:
        fx = _to_num(f(x0))
    except ZeroDivisionError:
        return SolverResult("fixed_point", problem, x0, 0, None, None, "failed", [])
    except (OverflowError, ValueError):
        return SolverResult("fixed_point", problem, x0, 0, None, None, "diverged", [])

    status = value_status(x0, fx)
    if status == "diverged":
        return SolverResult("fixed_point", problem, x0, 0, None, None, "diverged", [])
    if status == "converged":
        return SolverResult("fixed_point", problem, x0, 0, None, 0.0, "converged", [])

    steps: List[float] = []
    x = x0

    for iteration in range(1, max_iter + 1):
        try:
            next_x = _to_num(g(x))
        except ZeroDivisionError:
            return SolverResult("fixed_point", problem, x, iteration - 1, steps[-1] if steps else None, abs(fx), "failed", steps)
        except (OverflowError, ValueError):
            return SolverResult("fixed_point", problem, float("inf"), iteration, None, None, "diverged", steps)

        if is_diverged(next_x):
            return SolverResult("fixed_point", problem, next_x, iteration, None, None, "diverged", steps)

        step = abs(next_x - x)
        steps.append(step)
        x = next_x

        try:
            fx = _to_num(f(x))
        except ZeroDivisionError:
            return SolverResult("fixed_point", problem, x, iteration, step, None, "failed", steps)
        except (OverflowError, ValueError):
            return SolverResult("fixed_point", problem, x, iteration, step, None, "diverged", steps)

        status = value_status(x, fx)
        if status == "diverged":
            return SolverResult("fixed_point", problem, x, iteration, step, None, "diverged", steps)
        if status == "converged" or step_is_small(step, tol):
            return SolverResult("fixed_point", problem, x, iteration, step, abs(fx), "converged", steps)

    return SolverResult("fixed_point", problem, x, max_iter, steps[-1] if steps else None, abs(fx), "max_iter", steps)
