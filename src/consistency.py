import argparse
import csv
import math
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Tuple, Union

from .results import CSV_FIELDS
from .types import MAX_ITER, Number, SolverResult, TOL

PROBLEMS = ("P1", "P2", "P3", "P4")
METHODS = ("bisection", "false_position", "fixed_point", "secant", "newton", "muller")
VALID_STATUSES = {"converged", "max_iter", "diverged", "failed", "no_bracket"}
VALID_HEADERS = (
    CSV_FIELDS,
    ["problem", "method", "final_approximation", "iterations", "final_step", "residual", "status"],
)


def _parse_num(raw: str) -> Optional[Number]:
    text = raw.strip()
    if not text or text == "-":
        return None
    try:
        return float(text)
    except ValueError:
        z = complex(text.replace(" ", ""))
        return float(z.real) if z.imag == 0.0 else z


def _row_key(problem: str, method: str) -> Tuple[str, str]:
    base = problem.strip().upper()[:2]
    m = method.strip().lower()
    if "extra" in problem.lower() or "extra" in m:
        return base, "muller_extra"
    return base, m


def read_results(csv_path: Union[str, Path] = "results.csv") -> Tuple[List[str], List[Dict[str, str]]]:
    with Path(csv_path).open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), list(reader)


def validate_csv(csv_path: Union[str, Path] = "results.csv") -> List[str]:
    """Return a list of validation errors for results.csv (empty if valid)."""
    errors: List[str] = []
    fieldnames, rows = read_results(csv_path)
    if fieldnames not in VALID_HEADERS:
        errors.append(f"Header mismatch: got {fieldnames}")

    seen = set()
    for i, row in enumerate(rows, start=2):
        key = _row_key(row["problem"], row["method"])
        if key in seen:
            errors.append(f"Row {i}: duplicate run {key}")
        seen.add(key)

        status = row["status"].strip()
        if status not in VALID_STATUSES:
            errors.append(f"Row {i} {key}: invalid status '{status}'")

        iters = int(row["iterations"])
        if not (0 <= iters <= MAX_ITER):
            errors.append(f"Row {i} {key}: iterations {iters} out of range")

        step_raw = row["final_step"].strip()
        if (iters == 0 or status == "no_bracket") and step_raw != "-":
            errors.append(f"Row {i} {key}: expected '-' for final_step, got '{step_raw}'")
        if status == "max_iter" and iters != MAX_ITER:
            errors.append(f"Row {i} {key}: max_iter must have {MAX_ITER} iterations")
        if status == "converged":
            res = _parse_num(row["residual"])
            step = _parse_num(step_raw)
            if res is None or not (res == 0 or (step is not None and abs(step) < TOL)):
                errors.append(f"Row {i} {key}: converged without exact zero or step < {TOL}")

    expected = {(p, m) for p in PROBLEMS for m in METHODS} | {("P1", "muller_extra")}
    missing = sorted(expected - seen)
    if missing:
        errors.append(f"Missing runs: {missing}")
    if len(rows) != 25:
        errors.append(f"Expected 25 rows, found {len(rows)}")
    return errors


def check_results_vs_csv(results: Iterable[SolverResult], csv_path: Union[str, Path] = "results.csv") -> List[str]:
    """Verify in-memory SolverResult objects match results.csv."""
    _, rows = read_results(csv_path)
    by_key = {_row_key(r["problem"], r["method"]): r for r in rows}
    errors: List[str] = []

    for res in results:
        key = _row_key(res.problem, res.method)
        row = by_key.get(key)
        if row is None:
            errors.append(f"{key}: missing from CSV")
            continue
        if row["status"].strip() != res.status:
            errors.append(f"{key}: status {res.status} != CSV {row['status']}")
        if int(row["iterations"]) != res.iterations:
            errors.append(f"{key}: iterations {res.iterations} != CSV {row['iterations']}")
        csv_step = _parse_num(row["final_step"])
        if (res.final_step is None) != (csv_step is None) or (
            res.final_step is not None and not math.isclose(res.final_step, float(csv_step), rel_tol=1e-5, abs_tol=1e-12)
        ):
            errors.append(f"{key}: final_step {res.final_step} != CSV {row['final_step']}")
        csv_res = _parse_num(row["residual"])
        if (res.residual is None) != (csv_res is None) or (
            res.residual is not None and not math.isclose(res.residual, float(csv_res), rel_tol=1e-5, abs_tol=1e-12)
        ):
            errors.append(f"{key}: residual {res.residual} != CSV {row['residual']}")
    return errors


def check_table_vs_csv(
    table: Mapping[Tuple[str, str], Tuple[int, Optional[float], str]],
    csv_path: Union[str, Path] = "results.csv",
    rel_tol: float = 5e-2,
) -> List[str]:
    """Verify summary table entries {(problem, method): (iterations, residual, status)} against results.csv."""
    _, rows = read_results(csv_path)
    by_key = {_row_key(r["problem"], r["method"]): r for r in rows}
    errors: List[str] = []

    for key, (t_iter, t_res, t_status) in table.items():
        row = by_key.get(_row_key(*key))
        if row is None:
            errors.append(f"{key}: missing from CSV")
            continue
        if t_iter != int(row["iterations"]):
            errors.append(f"{key}: table iterations {t_iter} != CSV {row['iterations']}")
        if t_status != row["status"].strip():
            errors.append(f"{key}: table status {t_status} != CSV {row['status']}")
        csv_res = _parse_num(row["residual"])
        if (t_res is None) != (csv_res is None) or (
            t_res is not None and not math.isclose(t_res, float(csv_res), rel_tol=rel_tol, abs_tol=1e-12)
        ):
            errors.append(f"{key}: table residual {t_res} != CSV {row['residual']}")
    return errors


def build_summary_table(csv_path: Union[str, Path] = "results.csv", output_path: Optional[Union[str, Path]] = None) -> str:
    """Build the 4x6 Markdown summary table and extra P1 Müller comparison from results.csv."""
    _, rows = read_results(csv_path)
    by_key = {_row_key(r["problem"], r["method"]): r for r in rows}

    lines = [
        "| Problem | " + " | ".join(METHODS) + " |",
        "| --- | " + " | ".join(["---"] * len(METHODS)) + " |",
    ]
    for p in PROBLEMS:
        cells = []
        for m in METHODS:
            r = by_key.get((p, m))
            if not r:
                cells.append("-")
            else:
                res_val = _parse_num(r["residual"])
                res_str = "-" if res_val is None else ("0" if res_val == 0 else f"{float(res_val):.2e}")
                cells.append(f"{r['iterations']} / {res_str} / {r['status']}")
        lines.append(f"| {p} | " + " | ".join(cells) + " |")

    lines.append("")
    lines.append("| Run | Approximation | Iterations | Residual | Status |")
    lines.append("| --- | --- | --- | --- | --- |")
    for label, key in (("P1 Müller", ("P1", "muller")), ("P1 Müller (extra)", ("P1", "muller_extra"))):
        r = by_key.get(key)
        if r:
            approx = r.get("approximation", r.get("final_approximation", ""))
            lines.append(f"| {label} | {approx} | {r['iterations']} | {r['residual']} | {r['status']} |")

    text = "\n".join(lines) + "\n"
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    return text


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path", nargs="?", default="results.csv")
    parser.add_argument("--write-table", "--table", dest="table_path")
    args = parser.parse_args()

    errors = validate_csv(args.csv_path)
    if errors:
        for error in errors:
            print(error)
        return 1

    print(f"Validated 25 runs in {args.csv_path}")
    if args.table_path:
        build_summary_table(args.csv_path, args.table_path)
        print(f"Wrote summary table to {args.table_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
