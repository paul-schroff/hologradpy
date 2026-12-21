"""Tests for the line-search optimizers of :mod:`hologradpy.optimization`.

The searches run on costs with known minimizers, in float32 and float64. The
tests check the minimizer a search reaches, the conditions every accepted step
meets, the reads from the device, the first trial step, and the reason a search
stops. The last tests run a phase retrieval with each line-search method.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch
from torch.overrides import TorchFunctionMode

from hologradpy.holography.phase_retrieval import PixelwisePhaseRetriever
from hologradpy.holography.phase_retrieval.abstract import (
    LINE_SEARCH_OPTIMIZERS,
)
from hologradpy.optics.complex_amplitude import ComplexAmplitude, FieldGeometry
from hologradpy.optics.modules.slm_fields import PixelwiseSLMField
from hologradpy.optics.modules.virtual_slms import VirtualSLM
from hologradpy.optics.systems import SLMFFT
from hologradpy.optimization import (
    LimitedMemoryBFGS,
    LineSearchOptimizer,
    NonlinearConjugateGradient,
)
from hologradpy.profiles.amplitude import gaussian_beam_intensity

OPTIMIZERS = [NonlinearConjugateGradient, LimitedMemoryBFGS]
PROBLEMS = ["quadratic", "ill-conditioned quadratic", "Rosenbrock"]
SIZE = 100
# The parameters of the Wolfe and approximate Wolfe conditions of Hager and
# Zhang (2006), delta, sigma and epsilon.
SUFFICIENT_DECREASE = 0.1
CURVATURE = 0.9
RELATIVE_COST_ERROR = 1e-6
# The tensor methods that copy a value from the device to the host.
HOST_READS = {
    "item",
    "tolist",
    "numpy",
    "__bool__",
    "__float__",
    "__int__",
    "__index__",
}


def _quadratic(scales: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
    """Half the sum of ``scales`` times the squared distance from one."""

    def cost(x: torch.Tensor) -> torch.Tensor:
        return 0.5 * (scales * (x - 1.0) ** 2).sum()

    return cost


def _rosenbrock(x: torch.Tensor) -> torch.Tensor:
    """The extended Rosenbrock function, with its minimum at one."""
    return (100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2).sum()


def _problem(
    name: str, dtype: torch.dtype
) -> tuple[Callable[[torch.Tensor], torch.Tensor], torch.Tensor]:
    """A cost with its minimum at one, and the start of its search."""
    zeros = torch.zeros(SIZE, dtype=dtype)
    if name == "quadratic":
        return _quadratic(torch.linspace(1.0, 10.0, SIZE, dtype=dtype)), zeros
    if name == "ill-conditioned quadratic":
        return _quadratic(torch.logspace(0.0, 4.0, SIZE, dtype=dtype)), zeros
    return _rosenbrock, torch.tensor([-1.2, 1.0] * 5, dtype=dtype)


def _objective(
    cost: Callable[[torch.Tensor], torch.Tensor], parameter: torch.nn.Parameter
) -> Callable[[], torch.Tensor]:
    """Evaluates ``cost`` at the parameter and leaves its gradient in
    ``.grad``.
    """

    def objective() -> torch.Tensor:
        parameter.grad = None
        loss = cost(parameter)
        loss.backward()
        return loss

    return objective


class _Search:
    """A search on ``cost`` from ``start``.

    It records the cost and the parameters at every evaluation, and the
    parameters, the gradient and the cost at the start and after every
    iteration, with the index of their evaluation.
    """

    def __init__(
        self,
        optimizer_class: type[LineSearchOptimizer],
        cost: Callable[[torch.Tensor], torch.Tensor],
        start: torch.Tensor,
        max_iterations: int = 1000,
        **options: float,
    ) -> None:
        self.parameter = torch.nn.Parameter(start.clone())
        self.costs: list[float] = []
        self.evaluated_parameters: list[torch.Tensor] = []
        self.iterates: list[tuple[torch.Tensor, torch.Tensor, float]] = []
        self.iterate_evaluations: list[int] = []
        self.optimizer = optimizer_class(
            [self.parameter],
            _objective(cost, self.parameter),
            max_iterations,
            iteration_callback=self._record_iterate,
            evaluation_callback=self._record_evaluation,
            **options,
        )

    def run(self) -> _Search:
        self.optimizer.step()
        return self

    def _record_evaluation(self, cost: float) -> None:
        self.costs.append(cost)
        self.evaluated_parameters.append(self.parameter.detach().clone())
        if len(self.costs) == 1:
            self._record_iterate(cost)

    def _record_iterate(self, cost: float) -> None:
        gradient = self.parameter.grad
        assert gradient is not None
        self.iterate_evaluations.append(len(self.costs) - 1)
        self.iterates.append(
            (self.parameter.detach().clone(), gradient.detach().clone(), cost)
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("problem", PROBLEMS)
@pytest.mark.parametrize("optimizer_class", OPTIMIZERS)
def test_a_search_reaches_the_minimizer(optimizer_class, problem, dtype):
    """In float64, every search stops at the gradient tolerance. In float32, a
    search can stop earlier, once a line search along the negative gradient
    reaches the resolution of the parameters.
    """
    cost, start = _problem(problem, dtype)

    # The longest search, the float32 conjugate gradient search on the
    # ill-conditioned quadratic, took 1175 iterations with torch 2.16.
    search = _Search(optimizer_class, cost, start, max_iterations=2000).run()

    if dtype == torch.float64:
        assert search.optimizer.stop_reason == "gradient"
    else:
        assert search.optimizer.stop_reason in {"gradient", "line search"}
    # The largest errors on these problems were 7.5e-6 in float64 and 5.3e-5 in
    # float32, with torch 2.7.1, 2.14.1 and 2.16.
    tolerance = 1e-4 if dtype == torch.float64 else 1e-3
    assert float((search.parameter.detach() - 1.0).abs().max()) < tolerance


@pytest.mark.parametrize("problem", PROBLEMS)
@pytest.mark.parametrize("optimizer_class", OPTIMIZERS)
def test_every_accepted_step_meets_the_wolfe_or_approximate_wolfe_conditions(
    optimizer_class, problem
):
    """The conditions are checked on the moves of the parameters,
    ``s = x_{k+1} - x_k``. The cost error of the approximate Wolfe conditions,
    ``epsilon_k``, is at most a millionth of the largest cost magnitude so far.
    The test runs in float64, since a float32 move rounds the parameters by
    more than the slopes resolve near the minimizer.
    """
    cost, start = _problem(problem, torch.float64)

    search = _Search(optimizer_class, cost, start).run()

    largest_cost = 0.0
    for (x, gradient, f), (x_next, gradient_next, f_next) in zip(
        search.iterates, search.iterates[1:]
    ):
        largest_cost = max(largest_cost, abs(f))
        move = x_next - x
        slope = float(gradient @ move)
        slope_next = float(gradient_next @ move)
        # The optimizer sums the slopes in another order.
        rounding = 1e-9 * abs(slope)
        meets_curvature = slope_next >= CURVATURE * slope - rounding
        meets_wolfe = f_next - f <= SUFFICIENT_DECREASE * slope + rounding
        meets_approximate_wolfe = (
            slope_next <= (2.0 * SUFFICIENT_DECREASE - 1.0) * slope + rounding
            and f_next <= f + RELATIVE_COST_ERROR * largest_cost
        )
        assert meets_curvature and (meets_wolfe or meets_approximate_wolfe)


class _HostReadCounter(TorchFunctionMode):
    """Counts the tensor values copied to the host while it is active."""

    def __init__(self) -> None:
        super().__init__()
        self.reads = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if getattr(func, "__name__", "") in HOST_READS:
            self.reads += 1
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("problem", ["quadratic", "between floats"])
@pytest.mark.parametrize("optimizer_class", OPTIMIZERS)
def test_a_search_reads_the_device_once_per_evaluation(
    optimizer_class, problem
):
    """The cost, the slope and the largest gradient magnitude of an evaluation
    reach the host in one transfer, with the slope at step zero of a new
    direction. A search on a GPU therefore waits for the device once per
    evaluation. The float32 search on the cost between floats restarts, so the
    evaluations of a restart are counted as well.
    """
    if problem == "quadratic":
        cost, start = _problem("quadratic", torch.float64)
    else:
        cost, start = _quadratic_between_floats, torch.zeros(SIZE)
    search = _Search(optimizer_class, cost, start)
    counter = _HostReadCounter()

    with counter:
        search.run()

    assert counter.reads == len(search.costs)


@pytest.mark.parametrize("optimizer_class", OPTIMIZERS)
def test_a_float32_search_descends_on_a_cost_of_billions(optimizer_class):
    """A float32 cost of 3e9, as at the flat start of an SLMCZT search,
    resolves 256. The line search runs on float64 copies of the cost and of the
    slopes summed in float64, so the search still reaches the minimizer.
    """
    centres = torch.linspace(-1.0, 1.0, 1000)

    def cost(x: torch.Tensor) -> torch.Tensor:
        return 1e10 * ((x - centres) ** 2).mean()

    search = _Search(optimizer_class, cost, torch.zeros(1000)).run()

    assert search.optimizer.stop_reason in {"gradient", "line search"}
    assert search.costs[-1] <= 1e-6 * search.costs[0]


@pytest.mark.parametrize("offset", [0.0, 1e9])
@pytest.mark.parametrize("optimizer_class", OPTIMIZERS)
def test_from_parameters_at_zero_the_first_step_changes_one_by_a_hundredth(
    optimizer_class, offset
):
    """The first step a search evaluates changes the largest parameter by a
    hundredth of the largest parameter magnitude (Hager and Zhang 2006, I0). At
    parameters of zero, the magnitude is one. The step follows the gradient
    alone, so a constant added to the cost leaves it unchanged.
    """
    quadratic, start = _problem("quadratic", torch.float64)

    def cost(x: torch.Tensor) -> torch.Tensor:
        return offset + quadratic(x)

    search = _Search(optimizer_class, cost, start, max_iterations=1).run()

    first_step = search.evaluated_parameters[1]
    assert float(first_step.abs().max()) == pytest.approx(0.01, rel=1e-12)


def test_the_first_cg_trial_step_minimizes_the_quadratic_with_the_cost_at_i0():
    """The CG evaluates the step I0 as a probe, then the minimizer of the
    quadratic with the cost and the slope at step zero and the cost at I0. On a
    quadratic cost with equal scales, the negative gradient points at the
    minimizer and the quadratic is exact, so the first iteration ends at the
    minimizer after three evaluations.
    """
    cost = _quadratic(torch.full((SIZE,), 4.0, dtype=torch.float64))
    start = torch.zeros(SIZE, dtype=torch.float64)

    search = _Search(
        NonlinearConjugateGradient, cost, start, max_iterations=1
    ).run()

    assert len(search.costs) == 3
    probe = search.evaluated_parameters[1]
    assert float(probe.abs().max()) == pytest.approx(0.01, rel=1e-12)
    torch.testing.assert_close(
        search.parameter.detach(), torch.ones_like(start)
    )


@pytest.mark.parametrize("optimizer_class", OPTIMIZERS)
def test_a_search_stops_after_its_iterations(optimizer_class):
    cost, start = _problem("Rosenbrock", torch.float64)

    search = _Search(optimizer_class, cost, start, max_iterations=3).run()

    assert search.optimizer.stop_reason == "iterations"
    assert len(search.iterates) == 1 + 3


@pytest.mark.parametrize("optimizer_class", OPTIMIZERS)
def test_a_search_from_the_minimizer_stops_at_its_first_evaluation(
    optimizer_class,
):
    cost, _ = _problem("quadratic", torch.float64)
    minimizer = torch.ones(SIZE, dtype=torch.float64)

    search = _Search(optimizer_class, cost, minimizer).run()

    assert search.optimizer.stop_reason == "gradient"
    assert len(search.costs) == 1
    assert torch.equal(search.parameter.detach(), minimizer)


@pytest.mark.parametrize("optimizer_class", OPTIMIZERS)
def test_a_search_stops_at_the_first_iteration_within_the_step_tolerance(
    optimizer_class,
):
    """The search stops at the first iteration that moves no parameter by more
    than the step tolerance.
    """
    cost, start = _problem("quadratic", torch.float64)

    search = _Search(
        optimizer_class,
        cost,
        start,
        gradient_tolerance=0.0,
        step_tolerance=1e-6,
    ).run()

    largest_moves = [
        float((after[0] - before[0]).abs().max())
        for before, after in zip(search.iterates, search.iterates[1:])
    ]
    assert search.optimizer.stop_reason == "step"
    assert largest_moves[-1] <= 1e-6 < min(largest_moves[:-1])


@pytest.mark.parametrize("optimizer_class", OPTIMIZERS)
def test_an_iteration_callback_that_returns_true_stops_the_search(
    optimizer_class,
):
    cost, start = _problem("Rosenbrock", torch.float64)
    parameter = torch.nn.Parameter(start.clone())
    costs = []

    def stop_after_two_iterations(cost: float) -> bool:
        costs.append(cost)
        return len(costs) == 2

    optimizer = optimizer_class(
        [parameter],
        _objective(cost, parameter),
        100,
        iteration_callback=stop_after_two_iterations,
    )
    optimizer.step()

    assert optimizer.stop_reason == "callback"
    assert len(costs) == 2


# The minimizers of the float32 searches lie a third of the way between two
# integers, between two float32 values.
MINIMIZERS_BETWEEN_FLOATS = torch.arange(SIZE, dtype=torch.float64) + 1.0 / 3.0


def _quadratic_between_floats(x: torch.Tensor) -> torch.Tensor:
    """The cost of the float32 searches, evaluated in float64. Its scale keeps
    the gradient at the nearest float32 values above the tolerance.
    """
    return 1e6 * ((x.double() - MINIMIZERS_BETWEEN_FLOATS) ** 2).sum()


@pytest.mark.parametrize("optimizer_class", OPTIMIZERS)
def test_a_float32_search_stops_at_the_resolution_of_the_parameters(
    optimizer_class,
):
    """The gradient stays above the tolerance at every float32 point. A line
    search along a later direction can narrow its bracket below the resolution
    of the parameters, and the search then restarts along the negative
    gradient. The search ends once a line search along the negative gradient
    narrows its bracket below the resolution, at the lowest cost evaluated from
    its last iteration on.
    """
    cost = _quadratic_between_floats
    search = _Search(optimizer_class, cost, torch.zeros(SIZE)).run()

    assert search.optimizer.stop_reason == "line search"
    assert search.optimizer.restarts >= 1
    from_the_last_iteration = search.costs[search.iterate_evaluations[-1] :]
    assert float(cost(search.parameter.detach())) == min(
        from_the_last_iteration
    )


@pytest.mark.parametrize("optimizer_class", OPTIMIZERS)
def test_a_restart_takes_no_iteration(optimizer_class):
    """The float32 search on the cost between floats restarts after its last
    iteration. A budget of one iteration more than the search accepted covers
    the line search after its last iteration. The search then restarts and
    stops as with the default budget.
    """
    cost = _quadratic_between_floats
    full = _Search(optimizer_class, cost, torch.zeros(SIZE)).run()
    # The start is the first entry, so the count of iterations is one less.
    accepted = len(full.iterates) - 1

    limited = _Search(
        optimizer_class, cost, torch.zeros(SIZE), max_iterations=accepted + 1
    ).run()

    assert full.optimizer.restarts >= 1
    assert limited.optimizer.stop_reason == "line search"
    assert limited.optimizer.restarts == full.optimizer.restarts
    assert torch.equal(limited.parameter.detach(), full.parameter.detach())


def test_a_float32_conjugate_gradient_search_reaches_the_resolution():
    """Every parameter ends within the float32 resolution of its minimizer.
    L-BFGS reaches the resolution as well, and then takes steps that the
    approximate Wolfe conditions accept within the cost error, so the float32
    values it stops at depend on the rounding of the platform.
    """
    cost = _quadratic_between_floats
    search = _Search(NonlinearConjugateGradient, cost, torch.zeros(SIZE)).run()

    error = (
        search.parameter.detach().double() - MINIMIZERS_BETWEEN_FLOATS
    ).abs()
    resolution = torch.finfo(torch.float32).eps * MINIMIZERS_BETWEEN_FLOATS
    assert bool((error <= resolution).all())


class _AscentAfterTheFirstIteration(NonlinearConjugateGradient):
    """Conjugate gradient with every later direction along the gradient."""

    def _update_directions(self, gradients, accepted):
        for direction, gradient in zip(self._directions, gradients):
            direction.copy_(gradient)


def test_a_search_along_an_ascent_direction_stops_where_the_direction_starts():
    cost, start = _problem("quadratic", torch.float64)

    search = _Search(_AscentAfterTheFirstIteration, cost, start).run()

    assert search.optimizer.stop_reason == "direction"
    after_the_first_iteration = search.iterates[1][0]
    assert torch.equal(search.parameter.detach(), after_the_first_iteration)


@pytest.mark.parametrize("optimizer_class", OPTIMIZERS)
def test_a_search_from_a_non_finite_cost_stops_where_it_starts(
    optimizer_class,
):
    start = torch.ones(3)

    search = _Search(
        optimizer_class, lambda x: (x * torch.nan).sum(), start
    ).run()

    assert search.optimizer.stop_reason == "non-finite"
    assert len(search.costs) == 1
    assert torch.equal(search.parameter.detach(), start)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("optimizer_class", OPTIMIZERS)
def test_a_search_towards_a_non_finite_cost_stops_at_the_lowest_finite_cost(
    optimizer_class, dtype
):
    """The cost falls as the parameters grow, and it turns NaN once one passes
    one. The line search narrows onto that limit, and the search stops at the
    lowest finite cost it evaluated, within the resolution of the parameters
    below the limit.
    """

    def cost(x: torch.Tensor) -> torch.Tensor:
        return torch.where(x.detach().max() > 1.0, torch.nan, -x.sum())

    search = _Search(optimizer_class, cost, torch.zeros(5, dtype=dtype)).run()

    largest = float(search.parameter.detach().max())
    assert search.optimizer.stop_reason == "non-finite"
    assert 1.0 - 2.0 * torch.finfo(dtype).eps <= largest <= 1.0


@pytest.mark.parametrize("optimizer_class", OPTIMIZERS)
def test_a_complex_parameter_is_refused(optimizer_class):
    parameter = torch.nn.Parameter(torch.zeros(3, dtype=torch.complex64))

    with pytest.raises(ValueError, match="real parameters"):
        optimizer_class([parameter], lambda: parameter.abs().sum(), 1)


RESOLUTION = (32, 32)
PADDED = (64, 64)


def _spot_retriever() -> PixelwisePhaseRetriever:
    """A retriever that focuses a Gaussian beam on a small SLM into one
    spot.
    """
    geometry = FieldGeometry(
        resolution=RESOLUTION,
        pixel_size=torch.tensor([12.5e-6, 12.5e-6]),
        wavelength=torch.tensor(780e-9),
    )
    x, y = geometry.get_spatial_grid()
    beam = ComplexAmplitude.from_geometry(
        geometry,
        data=gaussian_beam_intensity(x, y, beam_radius_major=1e-4).sqrt() + 0j,
    )
    model = SLMFFT(
        input_geometry=geometry,
        virtual_slm=VirtualSLM(full_scale_cycles=1.0),
        slm_field=PixelwiseSLMField(beam),
        focal_length=0.25,
        padded_resolution=PADDED,
    )
    model()  # Builds the parameters of the virtual SLM.
    target = torch.zeros(PADDED)
    target[20, 40] = 1.0
    return PixelwisePhaseRetriever(model, target)


@pytest.mark.parametrize("method", sorted(LINE_SEARCH_OPTIMIZERS))
def test_a_retrieval_with_each_line_search_method_lowers_its_cost(method):
    retriever = _spot_retriever()

    retriever.retrieve_phase(5, method=method, verbose=False)

    history = retriever.run.loss_history
    assert isinstance(retriever.optimizer, LINE_SEARCH_OPTIMIZERS[method])
    assert retriever.iteration == 5
    assert history[-1] < history[0]


def test_a_retriever_refuses_an_unknown_optimizer_method():
    retriever = _spot_retriever()

    with pytest.raises(ValueError, match="Unknown optimizer method 'bfgs'"):
        retriever.retrieve_phase(1, method="bfgs", verbose=False)
