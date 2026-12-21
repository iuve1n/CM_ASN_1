from .types import MAX_ITER, Number, SolverResult, TOL, is_diverged, step_is_small, value_status


def false_position(f, a, b, problem="", tol=TOL, max_iter=MAX_ITER):
    fa, fb = f(a), f(b)
    if fa == 0.0:
        return SolverResult("false_position", problem, a, 0, None, 0.0, "converged", [])
    if fb == 0.0:
        return SolverResult("false_position", problem, b, 0, None, 0.0, "converged", [])
    if (fa > 0) == (fb > 0):
        return SolverResult("false_position", problem, None, 0, None, None, "no_bracket", [])

    steps, c_prev, c, fc = [], None, None, None
    for n in range(1, max_iter + 1):
        denom = fb - fa
        if denom == 0.0:
            res = None if c_prev is None else abs(f(c_prev))
            return SolverResult("false_position", problem, c_prev, n - 1, steps[-1] if steps else None, res, "failed", steps)
        c = b - fb * (b - a) / denom
        step = None if c_prev is None else abs(c - c_prev)
        if step is not None:
            steps.append(step)
        if is_diverged(c):
            return SolverResult("false_position", problem, c, n, step, None, "diverged", steps)
        fc = f(c)
        status = value_status(c, fc)
        if status == "diverged" or status == "converged" or step_is_small(step, tol):
            out_status = "diverged" if status == "diverged" else "converged"
            res = None if out_status == "diverged" else abs(fc)
            return SolverResult("false_position", problem, c, n, step, res, out_status, steps)
        if (fa > 0) != (fc > 0):
            b, fb = c, fc
        else:
            a, fa = c, fc
        c_prev = c
    return SolverResult("false_position", problem, c, max_iter, steps[-1] if steps else None, None if fc is None else abs(fc), "max_iter", steps)


def newton(f, df, x0: Number, problem="", tol=TOL, max_iter=MAX_ITER):
    x, steps = x0, []
    try:
        fx = f(x)
    except ZeroDivisionError:
        return SolverResult("newton", problem, x, 0, None, None, "failed", [])

    status = value_status(x, fx)
    if status == "diverged":
        return SolverResult("newton", problem, x, 0, None, None, "diverged", [])
    if status == "converged":
        return SolverResult("newton", problem, x, 0, None, 0.0, "converged", [])

    for n in range(1, max_iter + 1):
        d = df(x)
        if d == 0:
            return SolverResult("newton", problem, x, n - 1, steps[-1] if steps else None, abs(fx), "failed", steps)
        x_new = x - fx / d
        step = abs(x_new - x)
        steps.append(step)
        if is_diverged(x_new):
            return SolverResult("newton", problem, x_new, n, step, None, "diverged", steps)
        fx_new = f(x_new)
        status = value_status(x_new, fx_new)
        if status == "diverged" or status == "converged" or step_is_small(step, tol):
            out_status = "diverged" if status == "diverged" else "converged"
            res = None if out_status == "diverged" else abs(fx_new)
            return SolverResult("newton", problem, x_new, n, step, res, out_status, steps)
        x = x_new
        fx = fx_new
    return SolverResult("newton", problem, x, max_iter, steps[-1] if steps else None, abs(fx), "max_iter", steps)
