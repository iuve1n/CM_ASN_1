import csv
from pathlib import Path
from typing import Iterable

from .types import SolverResult

CSV_FIELDS = ["problem", "method", "approximation", "iterations", "final_step", "residual", "status"]


def write_results(results: Iterable[SolverResult], path="results.csv") -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for result in results:
            writer.writerow({
                "problem": result.problem,
                "method": result.method,
                "approximation": "" if result.approximation is None else result.approximation,
                "iterations": result.iterations,
                "final_step": "-" if result.final_step is None else result.final_step,
                "residual": "" if result.residual is None else result.residual,
                "status": result.status,
            })
