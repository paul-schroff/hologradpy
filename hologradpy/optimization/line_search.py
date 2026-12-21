"""The approximate Wolfe line search of Hager and Zhang (2006, Sec. 3)."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass


# The parameters of the line search of Hager and Zhang (2006, Sec. 4), at the
# values of their experiments. Its update rules bisect, with their theta = 1/2.
# delta, of the sufficient decrease in the Wolfe and approximate Wolfe
# conditions.
_SUFFICIENT_DECREASE = 0.1
# sigma, of the curvature condition in both.
_CURVATURE = 0.9
# gamma, the fraction a double secant step shrinks the bracket to, at the most,
# before a bisection follows.
_REQUIRED_BRACKET_SHRINK = 0.66
# rho, the growth of the trial step while the bracket is found.
_BRACKET_EXPANSION = 5.0


@dataclass(frozen=True)
class _TrialStep:
    """The cost, its slope along the search direction, and the largest gradient
    magnitude, at one step along the direction.
    """

    step: float
    cost: float
    slope: float
    largest_gradient: float

    @property
    def is_finite(self) -> bool:
        """Whether the cost and the gradient are finite."""
        return (
            math.isfinite(self.cost)
            and math.isfinite(self.slope)
            and math.isfinite(self.largest_gradient)
        )


class _StepAccepted(Exception):
    """A trial step met the Wolfe or the approximate Wolfe conditions."""

    def __init__(self, trial: _TrialStep) -> None:
        super().__init__()
        self.trial = trial


class _BracketCollapsed(Exception):
    """The bracket narrowed to the resolution of the parameters without an
    acceptable step.
    """


class _ApproximateWolfeLineSearch:
    """The line search of Hager and Zhang (2006, Sec. 3) along one direction.

    The search ends at the first trial step that meets the Wolfe conditions
    (T1), or the approximate Wolfe conditions with a cost at most
    ``cost_error`` above the cost at step zero (T2). It brackets a step between
    a lower end and an upper end. The lower end has a negative slope and a cost
    within that limit, and the upper end has a slope of zero or more. The
    bracket narrows by double secant steps, with a bisection whenever one
    shrinks it by less than ``_REQUIRED_BRACKET_SHRINK``. A trial step with a
    non-finite cost or gradient is treated as a step with a cost above the
    limit, so the bracket narrows towards the last finite step.

    The search fails once the bracket is narrower than the resolution of the
    parameters at its upper end or at the first trial step, the larger of the
    two. Trial steps inside such a bracket move the parameters by less than
    their rounding.
    """

    def __init__(
        self,
        evaluate: Callable[[float], _TrialStep],
        origin: _TrialStep,
        cost_error: float,
        resolution: float,
    ) -> None:
        """
        Args:
            evaluate: The trial step at a given step along the direction, from
                one evaluation of the objective.
            origin: The trial step at step zero, with a negative slope.
            cost_error: The error of the cost, ``epsilon_k``.
            resolution: The machine epsilon of the parameters' dtype.
        """
        self._evaluate_at = evaluate
        self.origin = origin
        self.cost_limit = origin.cost + cost_error
        self.resolution = resolution
        # The trial step with the lowest finite cost, and whether any trial
        # step was not finite.
        self.lowest = origin
        self.met_non_finite = False
        self._first_step = 0.0

    def run(self, first: _TrialStep) -> _TrialStep:
        """The accepted trial step (Hager and Zhang 2006, L0 to L3).

        Args:
            first: The first trial step, evaluated.

        Returns:
            _TrialStep: The first trial step that meets T1 or T2.

        Raises:
            _BracketCollapsed: The bracket narrowed to the resolution of the
                parameters without an acceptable step.
        """
        self._first_step = first.step
        try:
            self._note(first)
            lower, upper = self._bracket(first)
            while True:
                self._check_width(lower, upper)
                width = upper.step - lower.step
                lower, upper = self._secant_squared(lower, upper)
                if upper.step - lower.step > _REQUIRED_BRACKET_SHRINK * width:
                    lower, upper = self._update(
                        lower, upper, (lower.step + upper.step) / 2.0
                    )
        except _StepAccepted as accepted:
            return accepted.trial

    def _evaluate(self, step: float) -> _TrialStep:
        trial = self._evaluate_at(step)
        self._note(trial)
        return trial

    def _note(self, trial: _TrialStep) -> None:
        """Keep the lowest finite cost, and end the search at an acceptable
        step.
        """
        if not trial.is_finite:
            self.met_non_finite = True
            return
        if trial.cost < self.lowest.cost:
            self.lowest = trial
        if self._is_acceptable(trial):
            raise _StepAccepted(trial)

    def _is_acceptable(self, trial: _TrialStep) -> bool:
        """Whether ``trial`` meets T1 or T2 (Hager and Zhang 2006, Eqs. 22, 23
        and 27).
        """
        origin = self.origin
        if trial.slope < _CURVATURE * origin.slope:
            return False
        if (
            trial.cost - origin.cost
            <= _SUFFICIENT_DECREASE * trial.step * origin.slope
        ):
            return True
        return (
            trial.slope <= (2.0 * _SUFFICIENT_DECREASE - 1.0) * origin.slope
            and trial.cost <= self.cost_limit
        )

    def _bracket(self, first: _TrialStep) -> tuple[_TrialStep, _TrialStep]:
        """The first bracket, found by growing the trial step (B0 to B3)."""
        lower, trial = self.origin, first
        while True:
            if trial.is_finite and trial.slope >= 0.0:
                return lower, trial
            if not trial.is_finite or trial.cost > self.cost_limit:
                return self._contract(self.origin, trial)
            lower = trial
            trial = self._evaluate(_BRACKET_EXPANSION * trial.step)

    def _update(
        self, lower: _TrialStep, upper: _TrialStep, step: float
    ) -> tuple[_TrialStep, _TrialStep]:
        """The bracket narrowed by a trial at ``step``, when the step lies
        inside it (U0 to U3).
        """
        if not lower.step < step < upper.step:
            return lower, upper
        trial = self._evaluate(step)
        if trial.is_finite and trial.slope >= 0.0:
            return lower, trial
        if trial.is_finite and trial.cost <= self.cost_limit:
            return trial, upper
        return self._contract(lower, trial)

    def _contract(
        self, lower: _TrialStep, upper: _TrialStep
    ) -> tuple[_TrialStep, _TrialStep]:
        """A bracket between ``lower`` and an ``upper`` end with a cost above
        the limit, found by bisection (U3a to U3c).
        """
        while True:
            self._check_width(lower, upper)
            trial = self._evaluate((lower.step + upper.step) / 2.0)
            if trial.is_finite and trial.slope >= 0.0:
                return lower, trial
            if trial.is_finite and trial.cost <= self.cost_limit:
                lower = trial
            else:
                upper = trial

    def _secant_squared(
        self, lower: _TrialStep, upper: _TrialStep
    ) -> tuple[_TrialStep, _TrialStep]:
        """The bracket after a double secant step (S1 to S4)."""
        step = _secant(lower, upper)
        new_lower, new_upper = self._update(lower, upper, step)
        if step == new_upper.step:
            return self._update(
                new_lower, new_upper, _secant(upper, new_upper)
            )
        if step == new_lower.step:
            return self._update(
                new_lower, new_upper, _secant(lower, new_lower)
            )
        return new_lower, new_upper

    def _check_width(self, lower: _TrialStep, upper: _TrialStep) -> None:
        if upper.step - lower.step <= self.resolution * max(
            upper.step, self._first_step
        ):
            raise _BracketCollapsed


def _secant(lower: _TrialStep, upper: _TrialStep) -> float:
    """The step where the slope, interpolated linearly between two trial steps,
    vanishes. NaN for two equal slopes.
    """
    slope_change = upper.slope - lower.slope
    if slope_change == 0.0:
        return math.nan
    return (lower.step * upper.slope - upper.step * lower.slope) / slope_change
