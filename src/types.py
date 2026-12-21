import math
from dataclasses import dataclass, field
from typing import List, Optional, Union

Number = Union[float, complex]
TOL = 1e-9
MAX_ITER = 200
DIVERGE_LIMIT = 1e12


@dataclass
class SolverResult:
    method: str
    problem: str
    approximation: Optional[Number]
    iterations: int
    final_step: Optional[float]
    residual: Optional[float]
    status: str
    steps: List[float] = field(default_factory=list)


def is_diverged(value: Number) -> bool:
    if isinstance(value, complex):
        return not math.isfinite(value.real) or not math.isfinite(value.imag) or abs(value) > DIVERGE_LIMIT
    return not math.isfinite(value) or abs(value) > DIVERGE_LIMIT


def value_status(approximation: Number, function_value: Number) -> Optional[str]:
    if isinstance(function_value, complex):
        invalid_function_value = not math.isfinite(function_value.real) or not math.isfinite(function_value.imag)
    else:
        invalid_function_value = not math.isfinite(function_value)
    if is_diverged(approximation) or invalid_function_value:
        return "diverged"
    if function_value == 0:
        return "converged"
    return None


def step_is_small(step: Optional[float], tol: float = TOL) -> bool:
    return step is not None and step < tol


