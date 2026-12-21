import csv
from pathlib import Path
from typing import Iterable

from .types import SolverResult

CSV_FIELDS = ["problem", "method", "final_approximation", "iterations", "final_step", "residual", "status"]


def format_approximation(value):
    if value is None:
        return "-"
    number = complex(value)
    if number.imag == 0:
        return f"{number.real:.15g}"
    return f"{number.real:.15g}{number.imag:+.15g}j"


def format_number(value) -> str:
    return "-" if value is None else f"{float(value):.6e}"


def write_results(results: Iterable[SolverResult], path="results.csv") -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        for result in results:
            writer.writerow({
                "problem": result.problem,
                "method": result.method,
                "final_approximation": format_approximation(result.approximation),
                "iterations": result.iterations,
                "final_step": format_number(result.final_step),
                "residual": format_number(result.residual),
                "status": result.status,
            })
