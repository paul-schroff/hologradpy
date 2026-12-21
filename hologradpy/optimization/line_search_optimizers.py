"""Nonlinear conjugate gradients and L-BFGS, each with the approximate Wolfe
line search of Hager and Zhang (2006).
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from typing import Literal, overload

import torch
from torch import Tensor

from .line_search import (
    _ApproximateWolfeLineSearch,
    _BracketCollapsed,
    _TrialStep,
)


SearchStopReason = Literal[
    "iterations",
    "gradient",
    "step",
    "callback",
    "line search",
    "direction",
    "non-finite",
]
"""Why a :class:`LineSearchOptimizer` search stopped."""

# The parameters of Hager and Zhang (2006, Sec. 4) for the error of the cost,
# the conjugate gradient direction and the first trial step, at the values of
# their experiments.
# epsilon, the error of the cost as a fraction of its average magnitude.
_RELATIVE_COST_ERROR = 1e-6
# Delta, the decay of the weights of that average.
_COST_AVERAGE_DECAY = 0.7
# eta, the cap on the gradient norm in the lower bound of beta.
_GRADIENT_NORM_CAP = 0.01
# psi_0, the largest parameter change of the first step I0, as a fraction of
# the largest parameter magnitude.
_FIRST_STEP_FRACTION = 0.01
# psi_1, the probe step of the quadratic first trial step, as a fraction of the
# reference step.
_QUADRATIC_PROBE_FRACTION = 0.1
# psi_2, the first trial step without a convex quadratic, as a multiple of the
# reference step.
_REFERENCE_STEP_GROWTH = 2.0


def _float64_vectors(tensors: Sequence[Tensor]) -> list[Tensor]:
    """The tensors of a list as flat float64 vectors, so several products share
    one cast.
    """
    return [tensor.reshape(-1).double() for tensor in tensors]


def _dot(first: Sequence[Tensor], second: Sequence[Tensor]) -> Tensor:
    """The sum of the products of two lists of tensors, element by element, by
    one fused product per tensor of their float64 casts.
    """
    products = [
        torch.dot(a, b)
        for a, b in zip(_float64_vectors(first), _float64_vectors(second))
    ]
    return products[0] if len(products) == 1 else torch.stack(products).sum()


def _fused_dot(first: Sequence[Tensor], second: Sequence[Tensor]) -> Tensor:
    """The sum of the products of two lists of tensors, element by element, by
    one fused product per tensor in their dtype.
    """
    products = [
        torch.dot(a.reshape(-1), b.reshape(-1)) for a, b in zip(first, second)
    ]
    return products[0] if len(products) == 1 else torch.stack(products).sum()


def _largest_magnitude(tensors: Sequence[Tensor]) -> Tensor:
    """The largest magnitude in a list of tensors, NaN when one holds a NaN."""
    norms = [torch.linalg.vector_norm(tensor, math.inf) for tensor in tensors]
    return norms[0] if len(norms) == 1 else torch.stack(norms).max()


def _read(values: Sequence[Tensor]) -> list[float]:
    """Scalars on the device, read on the host as float64 in one transfer."""
    return torch.stack(
        [value.reshape(()).to(torch.float64) for value in values]
    ).tolist()


class LineSearchOptimizer(torch.optim.Optimizer, ABC):
    """A search that minimizes a cost along one direction per iteration.

    Each iteration chooses a direction, then moves the parameters in place by
    the step the approximate Wolfe line search of Hager and Zhang (2006,
    Sec. 3) accepts along it. The direction and the gradient of the last
    iteration are held per parameter. Each evaluation of the objective reads
    the cost, its slope along the direction and the largest gradient magnitude
    from the device in one transfer, as float64. The first evaluation along a
    new direction reads the slope at step zero in the same transfer. The slopes
    are summed in float64. The line search, the first trial steps and the
    stopping tests run on these values.

    The first line search begins with a step that changes the largest parameter
    by ``_FIRST_STEP_FRACTION`` of the largest parameter magnitude (Hager and
    Zhang 2006, I0). For parameters at zero, the magnitude is one, the default
    typical size of the algorithms of Dennis and Schnabel (1983, Appendix A).
    The line search accepts a step that meets the Wolfe conditions, or the
    approximate Wolfe conditions with a cost at most ``epsilon_k = 1e-6 C_k``
    above the cost at its start. ``C_k`` is an average of the cost magnitudes
    of the iterations so far, with weights that decay by 0.7 per iteration
    (Hager and Zhang 2006, Eqs. 26 to 28).

    When a line search along another direction than the negative gradient finds
    no acceptable step, the search moves to the lowest finite cost evaluated by
    that line search and restarts there along the negative gradient, as a
    search starts. The first line search after a restart begins with the step
    I0 as well. The restart takes no iteration from ``max_iterations`` and
    calls no ``iteration_callback``. The L-BFGS-B code also clears its pairs
    and restarts after a failed line search (Zhu et al. 1997).

    A search stops:
        - after ``max_iterations`` iterations
        - once the largest gradient magnitude falls to ``gradient_tolerance``
        - once no parameter changes by more than ``step_tolerance`` in an
          iteration
        - when ``iteration_callback`` returns True
        - when the direction is not a descent direction, at the parameters it
          started from
        - when the line search along the negative gradient finds no acceptable
          step, at the lowest finite cost it evaluated
        - when a line search finds no acceptable step after a non-finite trial
          step, at the lowest finite cost it evaluated
        - when the cost or the gradient at the starting parameters is not
          finite

    A trial step with a non-finite cost or gradient is treated as a step that
    is too long, so the line search narrows towards the last finite step.
    :attr:`stop_reason` says why the last search stopped, and :attr:`restarts`
    counts its restarts.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        objective: Callable[[], Tensor],
        max_iterations: int,
        gradient_tolerance: float = 1e-5,
        step_tolerance: float = 0.0,
        iteration_callback: Callable[[float], bool | None] | None = None,
        evaluation_callback: Callable[[float], None] | None = None,
    ) -> None:
        """
        Args:
            params: The real parameters to optimize.
            objective: Evaluates the cost at the current parameters, leaves its
                gradient in their ``.grad``, and returns the cost, as a torch
                closure does. It can be replaced between searches.
            max_iterations: The most iterations of a search.
            gradient_tolerance: The largest gradient magnitude a search stops
                at.
            step_tolerance: The largest parameter change of an iteration a
                search stops at. Zero never stops it.
            iteration_callback: Called after every iteration with the cost at
                the new parameters. Returning True stops the search.
            evaluation_callback: Called after every evaluation of the objective
                with the cost.

        Raises:
            ValueError: A parameter is complex.
        """
        super().__init__(params, {})
        self.objective: Callable[[], Tensor] = objective
        self.max_iterations: int = max_iterations
        self.gradient_tolerance: float = gradient_tolerance
        self.step_tolerance: float = step_tolerance
        self.iteration_callback: Callable[[float], bool | None] | None = (
            iteration_callback
        )
        self.evaluation_callback: Callable[[float], None] | None = (
            evaluation_callback
        )
        self.stop_reason: SearchStopReason | None = None
        self.restarts: int = 0
        self._parameters: list[Tensor] = [
            parameter
            for group in self.param_groups
            for parameter in group["params"]
        ]
        if any(parameter.is_complex() for parameter in self._parameters):
            raise ValueError(
                f"{type(self).__name__} optimizes real parameters. Pass the "
                "real and imaginary parts of a complex parameter as real "
                "parameters."
            )
        # The parameters, the gradient and the direction at the start of the
        # current line search.
        self._starts: list[Tensor] = []
        self._previous_gradients: list[Tensor] = []
        self._directions: list[Tensor] = []
        # The slope at step zero and the largest direction magnitude of a new
        # direction, on the device until the next evaluation reads them.
        self._pending: list[Tensor] = []
        self._origin_slope = 0.0
        self._largest_direction = 0.0

    @overload
    def step(self, closure: None = None) -> None: ...
    @overload
    def step(self, closure: Callable[[], float]) -> float: ...
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        """Run a search from the current parameters. Each search starts afresh.

        Args:
            closure: Evaluates the model and returns the loss, as for any torch
                optimizer. It is called before the search.

        Returns:
            float | None: The loss ``closure`` returned, or None without a
            closure.
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self._search()
        return loss

    def _search(self) -> None:
        self.stop_reason = None
        self.restarts = 0
        start = self._start_along_negative_gradient()
        if start is None:
            return
        cost, largest_gradient, step = start
        previous_cost = cost
        resolution = max(
            torch.finfo(parameter.dtype).eps for parameter in self._parameters
        )
        # The average cost magnitude, C_k, and the sum of its weights, Q_k.
        cost_average = abs(cost)
        weight_sum = 1.0
        # Whether the line search is the first of the search or of a restart,
        # along the direction a restart begins with.
        at_start = True
        iterations = 0

        while iterations < self.max_iterations:
            first = (
                self._first_trial_without_previous_step(cost, step)
                if at_start
                else self._first_trial(cost, previous_cost, step)
            )
            if not self._origin_slope < 0.0:
                self._move_to(0.0)
                self.stop_reason = "direction"
                return
            line_search = _ApproximateWolfeLineSearch(
                self._evaluate,
                _TrialStep(0.0, cost, self._origin_slope, largest_gradient),
                _RELATIVE_COST_ERROR * cost_average,
                resolution,
            )
            try:
                accepted = line_search.run(first)
            except _BracketCollapsed:
                self._move_to(line_search.lowest.step)
                if line_search.met_non_finite:
                    self.stop_reason = "non-finite"
                    return
                # A restart repeats a line search at the start.
                if at_start:
                    self.stop_reason = "line search"
                    return
                self.restarts += 1
                start = self._start_along_negative_gradient()
                if start is None:
                    return
                cost, largest_gradient, step = start
                at_start = True
                continue
            iterations += 1
            at_start = False
            previous_cost = cost
            cost, largest_gradient, step = (
                accepted.cost,
                accepted.largest_gradient,
                accepted.step,
            )
            if self.iteration_callback is not None and self.iteration_callback(
                cost
            ):
                self.stop_reason = "callback"
                return
            if largest_gradient <= self.gradient_tolerance:
                self.stop_reason = "gradient"
                return
            if step * self._largest_direction <= self.step_tolerance:
                self.stop_reason = "step"
                return
            weight_sum = 1.0 + _COST_AVERAGE_DECAY * weight_sum
            cost_average += (abs(cost) - cost_average) / weight_sum

            with torch.no_grad():
                gradients = self._gradients()
                self._update_directions(gradients, accepted)
                for start, parameter in zip(self._starts, self._parameters):
                    start.copy_(parameter)
                for previous, gradient in zip(
                    self._previous_gradients, gradients
                ):
                    previous.copy_(gradient)
                self._pending = [
                    _dot(self._previous_gradients, self._directions),
                    _largest_magnitude(self._directions),
                ]
        self.stop_reason = "iterations"

    def _start_along_negative_gradient(
        self,
    ) -> tuple[float, float, float] | None:
        """Evaluate the objective at the current parameters and point the
        direction along the negative gradient, as a search starts or restarts.

        Returns:
            tuple[float, float, float] | None: The cost, the largest gradient
            magnitude and the step I0. None when the search stops here, with
            :attr:`stop_reason` set.
        """
        self._start_search()
        self._pending = []
        with torch.enable_grad():
            loss = self.objective()
        with torch.no_grad():
            gradients = self._gradients()
            values = _read(
                [
                    loss.detach(),
                    _largest_magnitude(gradients),
                    _largest_magnitude(self._parameters),
                    _dot(gradients, gradients),
                ]
            )
        cost, largest_gradient, largest_parameter, gradient_norm_squared = (
            values
        )
        if self.evaluation_callback is not None:
            self.evaluation_callback(cost)
        if not all(math.isfinite(value) for value in values):
            self.stop_reason = "non-finite"
            return None
        if largest_gradient <= self.gradient_tolerance:
            self.stop_reason = "gradient"
            return None

        with torch.no_grad():
            self._starts = [
                parameter.detach().clone() for parameter in self._parameters
            ]
            self._previous_gradients = [
                gradient.clone() for gradient in gradients
            ]
            self._directions = [-gradient for gradient in gradients]
        self._origin_slope = -gradient_norm_squared
        self._largest_direction = largest_gradient
        typical_magnitude = (
            largest_parameter if largest_parameter > 0.0 else 1.0
        )
        step = _FIRST_STEP_FRACTION * typical_magnitude / largest_gradient
        return cost, largest_gradient, step

    def _start_search(self) -> None:
        """Forget the directions of earlier iterations, as a search starts or
        restarts.
        """

    def _first_trial_without_previous_step(
        self, cost: float, step: float
    ) -> _TrialStep:
        """The first trial step of the first line search of a search or of a
        restart, evaluated. No previous step sets its length, so it is the step
        I0.

        Args:
            cost: The cost at step zero.
            step: The step I0.
        """
        return self._evaluate(step)

    @abstractmethod
    def _first_trial(
        self, cost: float, previous_cost: float, previous_step: float
    ) -> _TrialStep:
        """The first trial step of a line search after an accepted iteration,
        evaluated. The slope at step zero is read with it.

        Args:
            cost: The cost at step zero.
            previous_cost: The cost at the start of the previous line search.
            previous_step: The step the previous line search accepted.
        """

    @abstractmethod
    def _update_directions(
        self, gradients: list[Tensor], accepted: _TrialStep
    ) -> None:
        """Replace the directions with the next ones, on the device.

        Args:
            gradients: The gradients at the new parameters. The gradients at
                the previous ones are in ``_previous_gradients``.
            accepted: The trial step the line search accepted.
        """

    def _evaluate(self, step: float | Tensor) -> _TrialStep:
        """The trial step at ``step`` along the direction, from one evaluation
        of the objective. A step on the device is read with the evaluation.
        """
        self._move_to(step)
        with torch.enable_grad():
            loss = self.objective()
        with torch.no_grad():
            gradients = self._gradients()
            step_on_device = [step] if isinstance(step, Tensor) else []
            values = _read(
                [
                    loss.detach(),
                    _dot(gradients, self._directions),
                    _largest_magnitude(gradients),
                    *self._pending,
                    *step_on_device,
                ]
            )
        if self._pending:
            self._origin_slope, self._largest_direction = values[3:5]
            self._pending = []
        if self.evaluation_callback is not None:
            self.evaluation_callback(values[0])
        return _TrialStep(
            values[-1] if step_on_device else float(step),
            values[0],
            values[1],
            values[2],
        )

    def _move_to(self, step: float | Tensor) -> None:
        """Move the parameters to ``step`` along the direction, from the start
        of the line search, so every trial step is rounded once.
        """
        with torch.no_grad():
            for parameter, start, direction in zip(
                self._parameters, self._starts, self._directions
            ):
                if isinstance(step, Tensor):
                    torch.addcmul(start, direction, step, out=parameter)
                elif step == 0.0:
                    parameter.copy_(start)
                else:
                    torch.add(start, direction, alpha=step, out=parameter)

    def _gradients(self) -> list[Tensor]:
        """The gradient of every parameter, zero for a parameter without
        one.
        """
        return [
            torch.zeros_like(parameter)
            if parameter.grad is None
            else parameter.grad
            for parameter in self._parameters
        ]


class NonlinearConjugateGradient(LineSearchOptimizer):
    """The nonlinear conjugate gradient method CG_DESCENT of Hager and Zhang
    (2005).

    The first direction is the negative gradient, ``d_0 = -g_0``. Every later
    direction is ``d_{k+1} = -g_{k+1} + beta_k d_k``, with
    ``y_k = g_{k+1} - g_k`` and::

        beta_k = max(beta^N_k, -1 / (|d_k| min(0.01, |g_k|)))
        beta^N_k = (y_k - 2 d_k |y_k|^2 / (d_k^T y_k))^T g_{k+1} / (d_k^T y_k)

    (Hager and Zhang 2006, Eq. 7). Every direction is a descent direction. The
    scalars stay on the device, so a new direction costs no transfer.

    The first trial step of every line search is the minimizer of a quadratic
    in the step. The quadratic matches the cost and the slope at step zero and
    the cost at a probe step. It is used when that cost is no higher than the
    cost at step zero and the quadratic is convex.

    In the first line search, and in the first after a restart, the probe step
    is the step I0, and the first trial step is I0 itself without a convex
    quadratic. Hager and Zhang (2006) take I0 as the first trial step.

    In a later line search, the probe step is a tenth of a reference step, and
    the first trial step is twice the reference step without a convex quadratic
    (Hager and Zhang 2006, I1 and I2, with the previous step as their
    reference). The reference step is ``2 (f_k - f_{k-1}) / phi'(0)`` (Nocedal
    and Wright 2006, Eq. 3.60). It is the minimizer of a quadratic with the
    cost and the slope at step zero and a minimum lower by the decrease of the
    previous iteration, so it follows the size of the direction. When the cost
    did not fall, the reference step is the previous step. The reference step
    is computed on the device, from the slope at step zero, and read with the
    first evaluation.
    """

    def _first_trial(
        self, cost: float, previous_cost: float, previous_step: float
    ) -> _TrialStep:
        decrease = previous_cost - cost
        reference: float | Tensor = (
            2.0 * decrease / -self._pending[0]
            if decrease > 0.0
            else previous_step
        )
        probe = self._evaluate(_QUADRATIC_PROBE_FRACTION * reference)
        if not self._origin_slope < 0.0:
            return probe
        minimizer = self._quadratic_minimizer(cost, probe)
        if minimizer is not None:
            return self._evaluate(minimizer)
        return self._evaluate(
            _REFERENCE_STEP_GROWTH * probe.step / _QUADRATIC_PROBE_FRACTION
        )

    def _first_trial_without_previous_step(
        self, cost: float, step: float
    ) -> _TrialStep:
        probe = self._evaluate(step)
        minimizer = self._quadratic_minimizer(cost, probe)
        return probe if minimizer is None else self._evaluate(minimizer)

    def _quadratic_minimizer(
        self, cost: float, probe: _TrialStep
    ) -> float | None:
        """The minimizer of the quadratic in the step with the cost and the
        slope at step zero and the cost at the probe step. None when the cost
        at the probe step is not finite or above the cost at step zero, or when
        the quadratic is not convex.

        Args:
            cost: The cost at step zero.
            probe: The probe step, evaluated.
        """
        if not (probe.is_finite and probe.cost <= cost):
            return None
        curvature = (
            probe.cost - cost - self._origin_slope * probe.step
        ) / probe.step**2
        if curvature <= 0.0:
            return None
        return -self._origin_slope / (2.0 * curvature)

    def _update_directions(
        self, gradients: list[Tensor], accepted: _TrialStep
    ) -> None:
        previous, directions = self._previous_gradients, self._directions
        changes = [
            gradient - before for gradient, before in zip(gradients, previous)
        ]
        # d_k, y_k, g_{k+1} and g_k in float64, each cast once for the five
        # products.
        d, y, g, g_k = (
            _float64_vectors(tensors)
            for tensors in (directions, changes, gradients, previous)
        )
        direction_change = _dot(d, y)
        beta = (
            _dot(y, g) - 2.0 * _dot(y, y) * accepted.slope / direction_change
        ) / direction_change
        lower_bound = -1.0 / (
            _dot(d, d).sqrt()
            * _dot(g_k, g_k).sqrt().clamp(max=_GRADIENT_NORM_CAP)
        )
        beta = torch.maximum(beta, lower_bound)
        for direction, gradient in zip(directions, gradients):
            direction.mul_(beta).sub_(gradient)


class LimitedMemoryBFGS(LineSearchOptimizer):
    """The limited-memory BFGS method of Liu and Nocedal (1989).

    The direction is ``d = -H g``. ``H`` is the inverse Hessian estimate of the
    BFGS update from the steps ``s`` and gradient changes ``y`` of the last
    ``number_of_pairs`` iterations. It is applied by the two-loop recursion
    (Nocedal and Wright 2006, Algorithm 7.4). The update starts from
    ``gamma I``, with ``gamma = s^T y / y^T y`` of the latest pair (Liu and
    Nocedal 1989, Eq. 4.1), and the first direction is the negative gradient. A
    restart clears the pairs, so the first direction after it is the negative
    gradient as well. Every pair has ``s^T y > 0``, since each accepted step
    meets the curvature condition. The scalars stay on the device, so a new
    direction costs no transfer.

    The first trial step of a later line search is one (Liu and Nocedal 1989,
    Sec. 2).
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        objective: Callable[[], Tensor],
        max_iterations: int,
        gradient_tolerance: float = 1e-5,
        step_tolerance: float = 1e-8,
        number_of_pairs: int = 100,
        iteration_callback: Callable[[float], bool | None] | None = None,
        evaluation_callback: Callable[[float], None] | None = None,
    ) -> None:
        """
        Args:
            params: The real parameters to optimize.
            objective: Evaluates the cost at the current parameters, leaves its
                gradient in their ``.grad``, and returns the cost, as a torch
                closure does. It can be replaced between searches.
            max_iterations: The most iterations of a search.
            gradient_tolerance: The largest gradient magnitude a search stops
                at.
            step_tolerance: The largest parameter change of an iteration a
                search stops at. Zero never stops it.
            number_of_pairs: The pairs ``(s, y)`` the update keeps, ``m``.
            iteration_callback: Called after every iteration with the cost at
                the new parameters. Returning True stops the search.
            evaluation_callback: Called after every evaluation of the objective
                with the cost.

        Raises:
            ValueError: A parameter is complex.
        """
        super().__init__(
            params,
            objective,
            max_iterations,
            gradient_tolerance,
            step_tolerance,
            iteration_callback,
            evaluation_callback,
        )
        self.number_of_pairs: int = number_of_pairs
        # The steps, the gradient changes and the inverse of their products,
        # newest last.
        self._pairs: deque[tuple[list[Tensor], list[Tensor], Tensor]] = deque()

    def _start_search(self) -> None:
        self._pairs = deque(maxlen=self.number_of_pairs)

    def _first_trial(
        self, cost: float, previous_cost: float, previous_step: float
    ) -> _TrialStep:
        return self._evaluate(1.0)

    def _update_directions(
        self, gradients: list[Tensor], accepted: _TrialStep
    ) -> None:
        steps = [
            direction.mul_(accepted.step) for direction in self._directions
        ]
        changes = [
            gradient - before
            for gradient, before in zip(gradients, self._previous_gradients)
        ]
        # y_k in float64, cast once for the two products.
        y = _float64_vectors(changes)
        curvature = _dot(y, steps)
        self._pairs.append((steps, changes, 1.0 / curvature))

        directions = [gradient.clone() for gradient in gradients]
        coefficients = []
        for pair_steps, pair_changes, inverse_curvature in reversed(
            self._pairs
        ):
            coefficient = inverse_curvature * _fused_dot(
                pair_steps, directions
            )
            for direction, change in zip(directions, pair_changes):
                direction.addcmul_(change, coefficient, value=-1.0)
            coefficients.append(coefficient)
        scale = curvature / _dot(y, y)
        for direction in directions:
            direction.mul_(scale)
        for (pair_steps, pair_changes, inverse_curvature), coefficient in zip(
            self._pairs, reversed(coefficients)
        ):
            correction = coefficient - inverse_curvature * _fused_dot(
                pair_changes, directions
            )
            for direction, pair_step in zip(directions, pair_steps):
                direction.addcmul_(pair_step, correction)
        for direction in directions:
            direction.neg_()
        self._directions = directions
