"""Optimization routines shared across the package.

:mod:`.levenberg_marquardt` solves linear least squares problems by conjugate gradients
and fits the parameters of a residual by Levenberg-Marquardt steps.
:mod:`.line_search_optimizers` minimizes a cost by nonlinear conjugate gradients or by
L-BFGS. Both take their steps from the approximate Wolfe line search of Hager and Zhang
(2006) in :mod:`.line_search`.
"""

from __future__ import annotations

from .levenberg_marquardt import LevenbergMarquardt, solve_linear_least_squares
from .line_search_optimizers import (
    LimitedMemoryBFGS,
    LineSearchOptimizer,
    NonlinearConjugateGradient,
    SearchStopReason,
)

__all__ = [
    "solve_linear_least_squares",
    "LevenbergMarquardt",
    "LineSearchOptimizer",
    "NonlinearConjugateGradient",
    "LimitedMemoryBFGS",
    "SearchStopReason",
]
