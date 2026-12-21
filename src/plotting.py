import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .types import SolverResult, TOL

PROBLEMS = ("P1", "P2", "P3", "P4")
BRACKETING = {"bisection", "false_position"}

LABELS = {
    "bisection": "Bisection",
    "false_position": "False Position",
    "fixed_point": "Fixed-Point",
    "secant": "Secant",
    "newton": "Newton-Raphson",
    "muller": "Müller",
    "muller_extra": "Müller (extra)",
}


def extract_step_series(result: SolverResult) -> Tuple[List[int], List[float]]:
    start = 2 if result.method.lower() in BRACKETING else 1
    xs, ys = [], []
    for i, step in enumerate(result.steps):
        if step is not None and math.isfinite(step) and step > 0:
            xs.append(start + i)
            ys.append(step)
    return xs, ys


def plot_problem_steps(
    problem: str,
    results: Sequence[SolverResult],
    output_path: Union[str, Path],
    tol: float = TOL,
) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    has_data = False

    for res in results:
        xs, ys = extract_step_series(res)
        if not xs:
            continue
        has_data = True
        key = "muller_extra" if "extra" in res.problem.lower() else res.method.lower()
        label = LABELS.get(key, res.method)
        if res.status != "converged":
            label = f"{label} ({res.status})"
        style = "--" if key == "muller_extra" else "-"
        ax.plot(xs, ys, linestyle=style, marker="o", markersize=4, markevery=max(1, len(xs) // 15), label=label)

    ax.set_yscale("log")
    ax.axhline(tol, color="gray", linestyle=":", linewidth=1, label=f"tol = {tol:.0e}")
    ax.set_xlabel("Iteration")
    ax.set_ylabel(r"Step size $|x_n - x_{n-1}|$")
    ax.set_title(f"{problem}: Step Size vs. Iteration")
    ax.grid(True, which="both", alpha=0.3)
    if has_data:
        ax.legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def plot_all_problems(
    results: Iterable[SolverResult],
    output_dir: Union[str, Path] = "outputs",
    tol: float = TOL,
) -> Dict[str, Path]:
    grouped: Dict[str, List[SolverResult]] = {p: [] for p in PROBLEMS}
    for res in results:
        base = res.problem.upper()[:2]
        if base in grouped:
            grouped[base].append(res)

    out_dir = Path(output_dir)
    return {
        problem: plot_problem_steps(problem, grouped[problem], out_dir / f"{problem}_steps.png", tol=tol)
        for problem in PROBLEMS
    }


def plot_from_histories(
    histories_path: Union[str, Path] = "histories.json",
    csv_path: Union[str, Path] = "results.csv",
    output_dir: Union[str, Path] = "outputs",
    tol: float = TOL,
) -> Dict[str, Path]:
    with Path(histories_path).open("r", encoding="utf-8") as fh:
        histories = json.load(fh)
    statuses = {}
    if Path(csv_path).exists():
        with Path(csv_path).open("r", newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                statuses[f"{row['problem']}|{row['method']}"] = row["status"].strip()

    results = []
    for key, steps in histories.items():
        problem, method = key.split("|", 1)
        results.append(SolverResult(method, problem, None, len(steps), None, None, statuses.get(key, "converged"), steps))
    return plot_all_problems(results, output_dir=output_dir, tol=tol)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hist", default="outputs/histories.json")
    parser.add_argument("--csv", default="outputs/results.csv")
    parser.add_argument("--out-dir", default="outputs")
    args = parser.parse_args()

    paths = plot_from_histories(args.hist, args.csv, args.out_dir)
    for problem, path in paths.items():
        print(f"Wrote {problem} plot to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
