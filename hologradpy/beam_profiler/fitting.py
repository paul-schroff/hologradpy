"""The beam profiler's fits of a Gaussian beam, a top hat, a line or a function
of the user's, in a box around the beam.
"""

from __future__ import annotations

import inspect
import math
import warnings
from collections.abc import Callable, Collection, Mapping
from dataclasses import astuple, dataclass, field, fields, replace
from numbers import Real

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.ndimage import label, uniform_filter
from scipy.optimize import OptimizeWarning, curve_fit

from ..analysis.error_metrics import rmse
from ..analysis.uncertainties import propagate_covariance
from ..calibration.spot_detection import brightest_pixel
from ..grids import metres_to_pixel, pixel_to_metres
from ..profiles.amplitude import top_hat_1D, top_hat_2D
from ..profiles.gaussian import Gaussian, GaussianBeam
from ..profiles.masks import rectangular_mask
from ..roi import ROI

# The window's fits, as the Fit box names them, the default first.
_FITS = ("Gaussian", "Top hat", "Line")
# Default half side of a Gaussian beam's box in beam radii, as in
# find_camera_focus.
_BOX_RADII = 4.0
# Smallest half side of a box in pixels.
_SMALLEST_HALF_SIDE = 10
# Smallest start radius in pixels without a beam from the last frame, as in
# find_camera_focus.
_START_RADIUS = 10.0
# A Gaussian beam's full width half maximum in radii.
_FWHM_PER_RADIUS = math.sqrt(2 * math.log(2))
# Approximate square blocks of pixels per beam radius in the Gaussian fit.
_BLOCKS_PER_RADIUS = 10
# Default least rise of a beam's peak above the background, as a fraction of
# full scale, as in has_prominent_peak.
_PEAK_FRACTION = 0.1
# Step between the pixels of the background's median, odd to mix even and odd
# rows.
_BACKGROUND_STEP = 5
# Reach of a top hat or a line past its plateau, in shoulder radii.
_EDGE_SHOULDERS = 2.0
# Reach of a line across its axis, in its radii.
_ACROSS_RADII = 2.0
# Half sides of a top hat's or a line's box, in half sides of the shape's
# bounding box.
_SHAPE_MARGIN = 1.5
# A shape fit's start plateau, in radii of the Gaussian beam it starts from.
_PLATEAU_PER_RADIUS = 1.27
# Shoulder radius in pixels that a shape's fit starts at.
_START_SHOULDER = 2.0
# Minor over major radius under which a top hat's fit starts at the beam's
# angle.
_ELONGATED = 0.9
# Most evaluations in a top hat's or a line's fit, about 4 times the most on
# simulated frames.
_MAX_EVALUATIONS = 400
# Points on the drawn ellipse.
_ELLIPSE_POINTS = 100
# The numbers that the Gaussian, top hat and line fits all record.
_COMMON_KEYS = ("centre_x", "centre_y", "peak", "power")
# The numbers a fit of the user's records before its parameters.
_OWN_KEYS = ("centre_x", "centre_y", "power")
# The period of each fit's angle in degrees.
_PERIODS = {"Gaussian": 180.0, "Top hat": 90.0, "Line": 180.0}


@dataclass(frozen=True)
class _GaussianFields:
    """A Gaussian beam with 1/e^2 radii along and across an axis turned by
    ``angle_degrees``, in metres on the sensor, on top of ``offset`` counts.
    """

    shift_x: float
    shift_y: float
    beam_radius_along: float
    beam_radius_across: float
    angle_degrees: float
    intensity: float
    offset: float

    @classmethod
    def from_beam(cls, beam: GaussianBeam) -> _GaussianFields:
        """Return ``beam`` with its major radius along the turned axis."""
        return cls(
            beam.shift_x,
            beam.shift_y,
            beam.beam_radius_major,
            beam._minor,
            beam.angle_degrees,
            beam.intensity,
            beam.offset,
        )

    def evaluate(self, x: NDArray, y: NDArray) -> NDArray:
        """Return the beam's counts at the points ``x`` and ``y``."""
        along, across = _turned(
            x - self.shift_x, y - self.shift_y, self.angle_degrees
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            exponent = (along / self.beam_radius_along) ** 2 + (
                across / self.beam_radius_across
            ) ** 2
            return self.intensity * np.exp(-2 * exponent) + self.offset

    def normalised(self) -> _GaussianFields:
        """Return the same beam with positive radii, each on its own axis, and
        an angle from -90 to 90 degrees.
        """
        return replace(
            self,
            beam_radius_along=abs(self.beam_radius_along),
            beam_radius_across=abs(self.beam_radius_across),
            angle_degrees=_within_half_turn(self.angle_degrees),
        )

    @property
    def beam(self) -> GaussianBeam:
        """The same beam, with its major radius along its long axis and an
        angle from -90 to 90 degrees.
        """
        along, across = (
            abs(self.beam_radius_along),
            abs(self.beam_radius_across),
        )
        angle = self.angle_degrees
        if across > along:
            along, across, angle = across, along, angle + 90.0
        return GaussianBeam(
            along,
            across,
            self.shift_x,
            self.shift_y,
            self.intensity,
            self.offset,
            _within_half_turn(angle),
        )


@dataclass(frozen=True)
class _TopHat:
    """A top hat on axes turned by ``angle_degrees``, in metres on the sensor,
    on top of ``offset`` counts.
    """

    shift_x: float
    shift_y: float
    plateau_width_x: float
    plateau_width_y: float
    shoulder_radius_x: float
    shoulder_radius_y: float
    intensity: float
    offset: float
    angle_degrees: float

    def evaluate(self, x: NDArray, y: NDArray) -> NDArray:
        """Return the top hat's counts at the points ``x`` and ``y``."""
        along_x, along_y = _turned(
            x - self.shift_x, y - self.shift_y, self.angle_degrees
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            top_hat = top_hat_2D(
                along_x,
                along_y,
                0.0,
                0.0,
                abs(self.plateau_width_x),
                abs(self.plateau_width_y),
                abs(self.shoulder_radius_x),
                abs(self.shoulder_radius_y),
                self.intensity,
            )
        return top_hat + self.offset

    @property
    def half_extents(self) -> tuple[float, float]:
        """The top hat's half extents along its turned axes: half the plateau,
        and 2 shoulder radii.
        """
        edge_x = _EDGE_SHOULDERS * abs(self.shoulder_radius_x)
        edge_y = _EDGE_SHOULDERS * abs(self.shoulder_radius_y)
        return (
            abs(self.plateau_width_x) / 2 + edge_x,
            abs(self.plateau_width_y) / 2 + edge_y,
        )

    def normalised(self, held: Collection[str] = ()) -> _TopHat:
        """Return the same top hat with positive widths and radii, and an angle
        from -45 to 45 degrees.

        - If ``held`` names a width, a shoulder or the angle, keep the widths
          and the radii on their axes, with an angle from -90 to 90 degrees.
        """
        widths = (abs(self.plateau_width_x), abs(self.plateau_width_y))
        radii = (abs(self.shoulder_radius_x), abs(self.shoulder_radius_y))
        if any(key in held for key in _TOP_HAT_AXES):
            angle = _within_half_turn(self.angle_degrees)
        else:
            quarter_turns, angle = divmod(self.angle_degrees + 45.0, 90.0)
            angle -= 45.0
            if quarter_turns % 2:
                widths, radii = widths[::-1], radii[::-1]
        return _TopHat(
            self.shift_x,
            self.shift_y,
            *widths,
            *radii,
            self.intensity,
            self.offset,
            angle,
        )


@dataclass(frozen=True)
class _Line:
    """A line along an axis turned by ``angle_degrees``, in metres on the
    sensor, on top of ``offset`` counts.
    """

    shift_x: float
    shift_y: float
    plateau_width: float
    shoulder_radius: float
    beam_radius: float
    intensity: float
    offset: float
    angle_degrees: float

    def evaluate(self, x: NDArray, y: NDArray) -> NDArray:
        """Return the line's counts at the points ``x`` and ``y``."""
        with np.errstate(divide="ignore", invalid="ignore"):
            line = top_hat_1D(
                x,
                y,
                abs(self.plateau_width),
                abs(self.shoulder_radius),
                self.beam_radius,
                axis="x",
                shift_x=self.shift_x,
                shift_y=self.shift_y,
                intensity=self.intensity,
                angle_degrees=self.angle_degrees,
            )
        return line + self.offset

    @property
    def half_extents(self) -> tuple[float, float]:
        """The line's half extents: half the plateau and 2 shoulder radii along
        it, and 2 of its radii across it.
        """
        return (
            abs(self.plateau_width) / 2
            + _EDGE_SHOULDERS * abs(self.shoulder_radius),
            _ACROSS_RADII * abs(self.beam_radius),
        )

    def normalised(self) -> _Line:
        """Return the same line with a positive length and radii, and an angle
        from 0 to 180 degrees.
        """
        return _Line(
            self.shift_x,
            self.shift_y,
            abs(self.plateau_width),
            abs(self.shoulder_radius),
            abs(self.beam_radius),
            self.intensity,
            self.offset,
            self.angle_degrees % 180.0,
        )


# The shape each fit but the Gaussian fits.
_SHAPES = {"Top hat": _TopHat, "Line": _Line}
# The numbers a recording keeps for each fit, by their keys, in the Plot box's
# order.
_FIT_KEYS = {
    "Gaussian": _COMMON_KEYS
    + (
        "beam_radius_major",
        "beam_radius_minor",
        "beam_radius_x",
        "beam_radius_y",
        "angle_degrees",
    ),
    "Top hat": _COMMON_KEYS
    + (
        "plateau_width_x",
        "plateau_width_y",
        "shoulder_radius_x",
        "shoulder_radius_y",
        "angle_degrees",
        "rms_error",
    ),
    "Line": _COMMON_KEYS
    + (
        "plateau_width",
        "shoulder_radius",
        "beam_radius",
        "angle_degrees",
        "rms_error",
    ),
}
# The numbers measured on the frame, with no fit error.
_UNFITTED = ("power", "rms_error")
# The attribute of a fitted beam that holds a number, where it isn't the
# number's key.
_ATTRIBUTES = {
    "centre_x": "shift_x",
    "centre_y": "shift_y",
    "peak": "intensity",
}
# The parameters of each of the window's own fits, in the Parameters table's
# order.
_PARAMETERS = {
    "Gaussian": (
        "centre_x",
        "centre_y",
        "beam_radius_along",
        "beam_radius_across",
        "angle_degrees",
        "peak",
        "offset",
    ),
    "Top hat": (
        "centre_x",
        "centre_y",
        "plateau_width_x",
        "plateau_width_y",
        "shoulder_radius_x",
        "shoulder_radius_y",
        "angle_degrees",
        "peak",
        "offset",
    ),
    "Line": (
        "centre_x",
        "centre_y",
        "plateau_width",
        "shoulder_radius",
        "beam_radius",
        "angle_degrees",
        "peak",
        "offset",
    ),
}
# A top hat's parameters that keep its axes from swapping while one is held.
_TOP_HAT_AXES = (
    "plateau_width_x",
    "plateau_width_y",
    "shoulder_radius_x",
    "shoulder_radius_y",
    "angle_degrees",
)


@dataclass(frozen=True, eq=False)
class _FitFunction:
    """The user's fit function ``function`` of x and y, in micrometres from the
    Gaussian beam's centre, and of its parameters, which start at ``starts``.
    """

    name: str
    function: Callable[..., ArrayLike]
    starts: dict[str, float]

    @property
    def parameters(self) -> tuple[str, ...]:
        """The names of the function's parameters, in its order."""
        return tuple(self.starts)

    def evaluate(
        self, x: NDArray[np.float64], y: NDArray[np.float64], values: ArrayLike
    ) -> NDArray[np.float64]:
        """Return the function at the points ``x`` and ``y``, with its
        parameters at ``values``, in the points' shape.
        """
        named = dict(
            zip(self.parameters, np.asarray(values, dtype=np.float64))
        )
        with np.errstate(all="ignore"):
            counts = self.function(x, y, **named)
        return np.broadcast_to(
            np.asarray(counts, dtype=np.float64), np.shape(x)
        )


def _fit_function(
    name: str, function: Callable[..., ArrayLike]
) -> _FitFunction:
    """Check the user's fit ``function``, and return it as a ``_FitFunction``
    named ``name``.
    """
    if name in _FITS:
        raise ValueError(f"{name} is already a fit. Choose another name.")
    signature = inspect.signature(function)
    kinds = inspect.Parameter
    parameters = list(signature.parameters.values())
    if any(
        parameter.kind in (kinds.VAR_POSITIONAL, kinds.VAR_KEYWORD)
        for parameter in parameters
    ):
        raise ValueError(
            f"The function of {name} may not take *args or **kwargs."
        )
    if len(parameters) < 3 or any(
        parameter.kind is kinds.KEYWORD_ONLY for parameter in parameters[:2]
    ):
        raise ValueError(
            f"The function of {name} must take x and y first, then at least "
            "one parameter."
        )
    recorded = {key for keys in _FIT_KEYS.values() for key in keys}
    starts = {}
    for parameter in parameters[2:]:
        if parameter.kind is kinds.POSITIONAL_ONLY:
            raise ValueError(
                f"The parameter {parameter.name} of {name} must be passable "
                "by its name."
            )
        if parameter.name in recorded:
            raise ValueError(
                f"The parameter {parameter.name} of {name} has the name of a "
                "number that the window records. Rename it."
            )
        start = parameter.default
        if start is kinds.empty:
            start = 1.0
        if isinstance(start, bool) or not isinstance(start, Real):
            raise ValueError(
                f"The default of {parameter.name} in {name} is not a number."
            )
        if not math.isfinite(start):
            raise ValueError(
                f"The default of {parameter.name} in {name} is not a finite "
                f"number."
            )
        starts[parameter.name] = float(start)
    return _FitFunction(name, function, starts)


@dataclass(frozen=True, eq=False)
class _Analysis:
    """What :func:`_analyse` found in a frame.

    Attributes:
        box: The box on the sensor that was searched.
        x: The x of each of the box's columns, in metres.
        y: The y of each of the box's rows, in metres.
        profile_x: The box summed over its rows, less the background.
        profile_y: The box summed over its columns, less the background.
        background: The frame's background, in counts.
        beam: The fitted beam in metres on the sensor, or None without a beam.
            A user's function and a failed fit keep the tracked Gaussian beam.
        fitted: The fit over the box, less the background, or None without a
            fit.
        fitted_x: The fit summed as ``profile_x`` is, or None without a fit.
        fitted_y: The fit summed as ``profile_y`` is, or None without a fit.
        plateau_rms: The plateau's RMS error, or None without a top hat or a
            line.
        numbers: The fit's numbers with their errors, by their keys, empty
            without a beam.
        parameters: The fitted value of each parameter in the Parameters table,
            by its key, or None without a fit of the chosen fit.
    """

    box: ROI
    x: NDArray[np.float64]
    y: NDArray[np.float64]
    profile_x: NDArray[np.float64]
    profile_y: NDArray[np.float64]
    background: float
    beam: GaussianBeam | _TopHat | _Line | None = None
    fitted: NDArray[np.float64] | None = None
    fitted_x: NDArray[np.float64] | None = None
    fitted_y: NDArray[np.float64] | None = None
    plateau_rms: float | None = None
    numbers: dict[str, tuple[float, float]] = field(default_factory=dict)
    parameters: dict[str, float] | None = None


def _analyse(
    frame: NDArray[np.float64],
    pixel_size: tuple[float, float],
    full_scale: float,
    start: tuple[float, float] | None,
    previous: GaussianBeam | _TopHat | _Line | None,
    fit: str | _FitFunction = _FITS[0],
    rms_width: float | None = None,
    *,
    peak_fraction: float = _PEAK_FRACTION,
    box_radii: float = _BOX_RADII,
    values: Mapping[str, float] | None = None,
    held: Collection[str] = (),
) -> _Analysis:
    """Search ``frame`` for the beam in a box, and fit ``fit`` to it. A top
    hat, a line and a user's function start from a Gaussian fit.

    Raises:
        ValueError: ``held`` names parameters of the window's own fit, and
            ``values`` is None.
    """
    background = _background(frame)
    least_peak = peak_fraction * full_scale
    own = fit if isinstance(fit, _FitFunction) else None
    kind = None if own is not None else _SHAPES.get(fit)
    fixed: dict[str, float] = {}
    if own is None and held:
        if values is None:
            raise ValueError(
                f"Parameters held without values: {', '.join(sorted(held))}."
            )
        fixed = {key: values[key] for key in held}
    if kind is not None and isinstance(previous, kind):
        shape = _fit_shape(
            frame,
            pixel_size,
            least_peak,
            background,
            previous,
            rms_width,
            fixed,
        )
        if shape is not None and shape.beam is not None:
            return shape
    gaussian = previous if isinstance(previous, GaussianBeam) else None
    analysis = _track_gaussian(
        frame,
        pixel_size,
        least_peak,
        background,
        start,
        gaussian,
        box_radii,
        fixed if fit == "Gaussian" else {},
    )
    beam = analysis.beam
    # _track_gaussian finds a Gaussian beam or none.
    if not isinstance(beam, GaussianBeam):
        return analysis
    if own is not None:
        return _fit_own(frame, analysis, beam, own, values or own.starts, held)
    if kind is None:
        return analysis
    pitch = (float(pixel_size[0]) + float(pixel_size[1])) / 2
    shape = _fit_shape(
        frame,
        pixel_size,
        least_peak,
        background,
        _shape_from(kind, beam, pitch, background),
        rms_width,
        fixed,
    )
    if shape is None or shape.beam is None:
        return _without_fit(analysis)
    return shape


def _background(frame: NDArray[np.float64]) -> float:
    """Return the median of every 5th pixel of ``frame`` along x and y."""
    return float(np.median(frame[::_BACKGROUND_STEP, ::_BACKGROUND_STEP]))


def _unfitted(
    frame: NDArray[np.float64], pixel_size: tuple[float, float]
) -> _Analysis:
    """Return the analysis of the whole sensor, without a fit."""
    height, width = frame.shape
    return _summed(
        frame, ROI(0, 0, height, width), pixel_size, _background(frame)
    )


def _summed(
    frame: NDArray[np.float64],
    box: ROI,
    pixel_size: tuple[float, float],
    background: float,
) -> _Analysis:
    """Return the analysis of ``box`` without a beam."""
    top, bottom, left, right = box.to_bounds()
    x, y = pixel_to_metres(
        (np.arange(left, right), np.arange(top, bottom)),
        pixel_size,
        frame.shape,
    )
    signal = box.crop(frame) - background
    return _Analysis(
        box, x, y, signal.sum(axis=0), signal.sum(axis=1), background
    )


def _without_fit(analysis: _Analysis) -> _Analysis:
    """Return ``analysis`` without its fit, after a fit failed."""
    return replace(
        analysis,
        fitted=None,
        fitted_x=None,
        fitted_y=None,
        numbers={"power": analysis.numbers["power"]},
        parameters=None,
    )


def _searched(
    frame: NDArray[np.float64],
    box: ROI,
    pixel_size: tuple[float, float],
    least_peak: float,
    background: float,
) -> tuple[_Analysis, NDArray[np.float64] | None]:
    """Return the analysis of ``box`` without a beam, as :func:`_summed` gives
    it, and the box's counts.
    """
    searched = _summed(frame, box, pixel_size, background)
    crop = box.crop(frame)
    if uniform_filter(crop - background, size=3).max() < least_peak:
        return searched, None
    return searched, crop


def _track_gaussian(
    frame: NDArray[np.float64],
    pixel_size: tuple[float, float],
    least_peak: float,
    background: float,
    start: tuple[float, float] | None,
    previous: GaussianBeam | None,
    box_radii: float,
    held: Mapping[str, float],
) -> _Analysis:
    """Fit a Gaussian beam to ``frame`` in a box around ``previous``, else
    around ``start``, else around the brightest pixel.
    """
    pitch_y, pitch_x = (float(value) for value in pixel_size)
    pitch = (pitch_x + pitch_y) / 2
    if previous is None:
        centre = brightest_pixel(frame) if start is None else start
        radius_x = radius_y = _start_radius(
            frame, least_peak, background, centre
        )
        radius = radius_x * pitch
    else:
        centre = metres_to_pixel(
            (previous.shift_x, previous.shift_y), pixel_size, frame.shape
        )
        radius_x = previous.beam_radius_x / pitch_x
        radius_y = previous.beam_radius_y / pitch_y
        radius = previous.mean_radius
    half_x = max(math.ceil(box_radii * radius_x), _SMALLEST_HALF_SIDE)
    half_y = max(math.ceil(box_radii * radius_y), _SMALLEST_HALF_SIDE)
    box = ROI.centered(centre, (2 * half_y + 1, 2 * half_x + 1)).trimmed_to(
        frame.shape
    )
    searched, crop = _searched(frame, box, pixel_size, least_peak, background)
    if crop is None:
        return searched

    side = max(1, int(min(radius_x, radius_y) // _BLOCKS_PER_RADIUS))
    rows, columns = crop.shape[0] // side, crop.shape[1] // side
    blocks = (
        crop[: rows * side, : columns * side]
        .reshape(rows, side, columns, side)
        .mean(axis=(1, 3))
    )
    block_pitch = (side * pitch_y, side * pitch_x)
    # The fit's peak search blurs over half the radius, as find_camera_focus
    # does.
    blur = radius / (side * pitch) / 2
    try:
        fit = Gaussian(blocks.shape, block_pitch).fit(
            blocks, radius, blur_sigma=blur
        )
    except (RuntimeError, ValueError):
        return searched
    # The fit's grid centres on its middle block. A block's centre lies
    # (side - 1) / 2 pixels past its first pixel.
    block_column, block_row = metres_to_pixel(
        (fit.beam.shift_x, fit.beam.shift_y), block_pitch, blocks.shape
    )
    column = box.left_column + side * block_column + (side - 1) / 2
    row = box.top_row + side * block_row + (side - 1) / 2
    longer_side = _longer_side(pixel_size, frame.shape)
    if not (
        _lies_in(box, column, row)
        and fit.beam.beam_radius_major <= longer_side
    ):
        return searched
    shift_x, shift_y = pixel_to_metres((column, row), pixel_size, frame.shape)
    beam = replace(fit.beam, shift_x=shift_x, shift_y=shift_y)
    fitted = beam.evaluate(*np.meshgrid(searched.x, searched.y)) - background
    numbers = _fit_numbers(
        lambda parameters: replace(fit, parameters=parameters).beam,
        fit.parameters,
        fit.covariance,
        "Gaussian",
    )
    # The fit's centre lies in the blocks' grid. Moving it onto the sensor
    # leaves its errors unchanged.
    numbers["centre_x"] = (shift_x, numbers["centre_x"][1])
    numbers["centre_y"] = (shift_y, numbers["centre_y"][1])
    numbers["power"] = (float(searched.profile_x.sum()), math.nan)
    analysis = replace(
        searched,
        beam=beam,
        fitted=fitted,
        fitted_x=fitted.sum(axis=0),
        fitted_y=fitted.sum(axis=1),
        numbers=numbers,
        parameters=_parameters(_GaussianFields.from_beam(beam), "Gaussian"),
    )
    if not held:
        return analysis
    return _refit_gaussian(
        analysis, beam, blocks, side, pixel_size, frame.shape, held
    )


def _refit_gaussian(
    analysis: _Analysis,
    tracked: GaussianBeam,
    blocks: NDArray[np.float64],
    side: int,
    pixel_size: tuple[float, float],
    resolution: tuple[int, int],
    held: Mapping[str, float],
) -> _Analysis:
    """Fit the ``tracked`` Gaussian beam of ``analysis`` again, with the
    parameters ``held`` at their values.
    """
    top, left = analysis.box.top_row, analysis.box.left_column
    rows, columns = np.indices(blocks.shape)
    # A block's centre lies (side - 1) / 2 pixels past its first pixel.
    block_x, block_y = pixel_to_metres(
        (
            left + side * columns + (side - 1) / 2,
            top + side * rows + (side - 1) / 2,
        ),
        pixel_size,
        resolution,
    )
    attributes = {
        _ATTRIBUTES.get(key, key): value for key, value in held.items()
    }
    start = replace(_GaussianFields.from_beam(tracked), **attributes)

    def model(
        points: NDArray[np.float64], values: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        return _GaussianFields(*values).evaluate(points[0], points[1])

    fit = _fit_parameters(
        model,
        np.array(astuple(start), dtype=np.float64),
        np.array(
            [field.name in attributes for field in fields(_GaussianFields)]
        ),
        np.stack((block_x.ravel(), block_y.ravel())),
        blocks.ravel(),
    )
    failed = _without_fit(analysis)
    if fit is None:
        return failed
    values, covariance = fit
    shape = _GaussianFields(*(float(value) for value in values))
    beam = shape.beam
    column, row = metres_to_pixel(
        (beam.shift_x, beam.shift_y), pixel_size, resolution
    )
    if not _lies_in(analysis.box, column, row) or beam.beam_radius_minor == 0:
        return failed
    if beam.beam_radius_major > _longer_side(pixel_size, resolution):
        return failed
    fitted = (
        beam.evaluate(*np.meshgrid(analysis.x, analysis.y))
        - analysis.background
    )
    numbers = _fit_numbers(
        lambda stepped: _GaussianFields(*stepped).beam,
        values,
        covariance,
        "Gaussian",
        held,
    )
    numbers["power"] = analysis.numbers["power"]
    return replace(
        analysis,
        beam=beam,
        fitted=fitted,
        fitted_x=fitted.sum(axis=0),
        fitted_y=fitted.sum(axis=1),
        numbers=numbers,
        parameters=_parameters(shape.normalised(), "Gaussian"),
    )


def _start_radius(
    frame: NDArray[np.float64],
    least_peak: float,
    background: float,
    centre: tuple[float, float],
) -> float:
    """Return the radius in pixels of the beam that a search without a last fit
    starts at, from the 3x3 mean at the ``(column, row)`` pixel ``centre``.

    - If the mean rises less than ``least_peak`` above ``background``, or
      ``centre`` lies below halfway to it, return 10 pixels.
    - Otherwise return the size of the region around ``centre`` above halfway,
      divided by 1.18, and at least 10 pixels.
    """
    column, row = (int(round(value)) for value in centre)
    peak = frame[
        max(row - 1, 0) : row + 2, max(column - 1, 0) : column + 2
    ].mean()
    if peak - background < least_peak:
        return _START_RADIUS
    regions, _ = label(frame >= (peak + background) / 2)
    region = regions[row, column]
    if region == 0:
        return _START_RADIUS
    rows, columns = np.nonzero(regions == region)
    width = max(np.ptp(rows), np.ptp(columns)) + 1
    return max(_START_RADIUS, width / _FWHM_PER_RADIUS)


def _shape_from(
    kind: type[_TopHat] | type[_Line],
    beam: GaussianBeam,
    pitch: float,
    background: float,
) -> _TopHat | _Line:
    """Return the top hat or the line, as ``kind`` says, that a fit starts at
    from the Gaussian ``beam``.
    """
    major, minor = beam.beam_radius_major, beam._minor
    shoulder = _START_SHOULDER * pitch
    if kind is _Line:
        return _Line(
            beam.shift_x,
            beam.shift_y,
            _PLATEAU_PER_RADIUS * major,
            shoulder,
            minor,
            beam.intensity,
            background,
            beam.angle_degrees,
        )
    if minor < _ELONGATED * major:
        radii, angle = (major, minor), beam.angle_degrees
    else:
        radii, angle = (beam.beam_radius_x, beam.beam_radius_y), 0.0
    return _TopHat(
        beam.shift_x,
        beam.shift_y,
        _PLATEAU_PER_RADIUS * radii[0],
        _PLATEAU_PER_RADIUS * radii[1],
        shoulder,
        shoulder,
        beam.intensity,
        background,
        angle,
    )


def _fit_shape(
    frame: NDArray[np.float64],
    pixel_size: tuple[float, float],
    least_peak: float,
    background: float,
    start: _TopHat | _Line,
    rms_width: float | None,
    held: Mapping[str, float],
) -> _Analysis | None:
    """Fit a top hat or a line to ``frame`` in a box around ``start``, starting
    at ``start``, with the parameters ``held`` at their values.

    - If the box lies off the sensor, as a held centre can put it, return None.
    """
    attributes = {
        _ATTRIBUTES.get(key, key): value for key, value in held.items()
    }
    start = replace(start, **attributes)
    box = _shape_box(start, pixel_size, frame.shape, rms_width)
    if box is None:
        return None
    searched, crop = _searched(frame, box, pixel_size, least_peak, background)
    if crop is None:
        return searched
    grid_x, grid_y = np.meshgrid(searched.x, searched.y)
    kind = type(start)
    fit = "Top hat" if kind is _TopHat else "Line"

    def model(
        points: NDArray[np.float64], values: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        return kind(*values).evaluate(points[0], points[1])

    def shape_of(values: NDArray[np.float64]) -> _TopHat | _Line:
        shape = kind(*(float(value) for value in values))
        if isinstance(shape, _TopHat):
            return shape.normalised(held)
        return shape.normalised()

    fitted_parameters = _fit_parameters(
        model,
        np.array(astuple(start), dtype=np.float64),
        np.array([field.name in attributes for field in fields(kind)]),
        np.stack((grid_x.ravel(), grid_y.ravel())),
        crop.ravel(),
    )
    if fitted_parameters is None:
        return searched
    parameters, covariance = fitted_parameters
    shape = shape_of(parameters)
    column, row = metres_to_pixel(
        (shape.shift_x, shape.shift_y), pixel_size, frame.shape
    )
    longer_side = _longer_side(pixel_size, frame.shape)
    if not (
        _lies_in(box, column, row)
        and 2 * max(shape.half_extents) <= longer_side
    ):
        return searched
    fitted = shape.evaluate(grid_x, grid_y) - background
    plateau_rms = _plateau_rms(
        crop - background, searched.x, searched.y, shape, rms_width
    )
    numbers = _fit_numbers(shape_of, parameters, covariance, fit, held)
    numbers["power"] = (float(searched.profile_x.sum()), math.nan)
    numbers["rms_error"] = (
        math.nan if plateau_rms is None else plateau_rms,
        math.nan,
    )
    return replace(
        searched,
        beam=shape,
        fitted=fitted,
        fitted_x=fitted.sum(axis=0),
        fitted_y=fitted.sum(axis=1),
        plateau_rms=plateau_rms,
        numbers=numbers,
        parameters=_parameters(shape, fit),
    )


def _fit_parameters(
    model: Callable[
        [NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]
    ],
    start: NDArray[np.float64],
    held: NDArray[np.bool_],
    points: NDArray[np.float64],
    data: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
    """Fit ``model`` to ``data`` at ``points``, and return every parameter's
    value and their covariance.

    - If every parameter is held, return ``start`` without a fit.
    - If the fit raises a RuntimeError or a ValueError, or a fitted value isn't
      finite, return None.
    """
    size = start.size
    free = ~held
    model(points, start)
    if not free.any():
        return start.copy(), np.zeros((size, size))

    def free_model(
        points: NDArray[np.float64], *free_values: float
    ) -> NDArray:
        values = start.copy()
        values[free] = free_values
        return model(points, values)

    with warnings.catch_warnings():
        # A parameter that the data don't depend on leaves the covariance
        # unknown. Its error is then infinite.
        warnings.simplefilter("ignore", OptimizeWarning)
        try:
            fitted, covariance = curve_fit(
                free_model,
                points,
                data,
                p0=start[free],
                maxfev=_MAX_EVALUATIONS,
            )
        except (RuntimeError, ValueError):
            return None
    if not np.isfinite(fitted).all():
        return None
    values = start.copy()
    values[free] = fitted
    full = np.zeros((size, size))
    full[np.ix_(free, free)] = covariance
    return values, full


def _fit_own(
    frame: NDArray[np.float64],
    analysis: _Analysis,
    tracked: GaussianBeam,
    function: _FitFunction,
    values: Mapping[str, float],
    held: Collection[str],
) -> _Analysis:
    """Fit the user's ``function`` to the box of ``analysis``, which holds the
    ``tracked`` Gaussian beam.

    - If the fit fails, or the function isn't finite at the fitted values,
      return the beam's centre and the box's power, without a fit.
    """
    grid_x, grid_y = np.meshgrid(
        (analysis.x - tracked.shift_x) / 1e-6,
        (analysis.y - tracked.shift_y) / 1e-6,
    )
    signal = analysis.box.crop(frame) - analysis.background
    names = function.parameters

    def model(
        points: NDArray[np.float64], parameters: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        return function.evaluate(points[0], points[1], parameters)

    fit = _fit_parameters(
        model,
        np.array([values[name] for name in names], dtype=np.float64),
        np.array([name in held for name in names]),
        np.stack((grid_x.ravel(), grid_y.ravel())),
        signal.ravel(),
    )
    numbers = {key: analysis.numbers[key] for key in _OWN_KEYS}
    failed = replace(
        analysis,
        fitted=None,
        fitted_x=None,
        fitted_y=None,
        numbers=numbers,
        parameters=None,
    )
    if fit is None:
        return failed
    fitted_values, covariance = fit
    fitted = function.evaluate(grid_x, grid_y, fitted_values)
    if not np.isfinite(fitted).all():
        return failed
    with np.errstate(invalid="ignore"):
        errors = np.sqrt(np.diag(covariance))
    fitted_numbers = dict(numbers)
    for name, value, error in zip(names, fitted_values, errors):
        fitted_numbers[name] = (
            float(value),
            math.nan if name in held else float(error),
        )
    return replace(
        analysis,
        fitted=fitted,
        fitted_x=fitted.sum(axis=0),
        fitted_y=fitted.sum(axis=1),
        numbers=fitted_numbers,
        parameters={name: fitted_numbers[name][0] for name in names},
    )


def _fit_numbers(
    shape_of: Callable[[NDArray[np.float64]], GaussianBeam | _TopHat | _Line],
    parameters: NDArray[np.float64],
    covariance: NDArray[np.float64],
    fit: str,
    held: Collection[str] = (),
) -> dict[str, tuple[float, float]]:
    """Return the fitted numbers of the fit ``fit``, by their keys, each with
    its standard deviation.
    """
    keys = [key for key in _FIT_KEYS[fit] if key not in _UNFITTED]
    lengths = [key for key in keys if key != "angle_degrees"]

    def read(
        chosen: list[str],
    ) -> Callable[[NDArray[np.float64]], list[float]]:
        def values(stepped: NDArray[np.float64]) -> list[float]:
            shape = shape_of(stepped)
            return [
                getattr(shape, _ATTRIBUTES.get(key, key)) for key in chosen
            ]

        return values

    variances = np.concatenate(
        (
            np.diag(
                propagate_covariance(read(lengths), parameters, covariance)
            ),
            np.diag(
                propagate_covariance(
                    read(["angle_degrees"]),
                    parameters,
                    covariance,
                    _PERIODS[fit],
                )
            ),
        )
    )
    ordered = lengths + ["angle_degrees"]
    return {
        key: (
            float(value),
            math.sqrt(variance)
            if variance >= 0 and key not in held
            else math.nan,
        )
        for key, value, variance in zip(
            ordered, read(ordered)(parameters), variances
        )
    }


def _shape_box(
    shape: _TopHat | _Line,
    pixel_size: tuple[float, float],
    resolution: tuple[int, int],
    rms_width: float | None,
) -> ROI | None:
    """Return the box a top hat's or a line's fit runs in, trimmed to the
    sensor.

    - If no part of the box lies on the sensor, return None.
    """
    extents = shape.half_extents
    plateau = _rms_half_sides(shape, rms_width)
    half_along, half_across = (max(pair) for pair in zip(extents, plateau))
    angle = math.radians(shape.angle_degrees)
    cos, sin = abs(math.cos(angle)), abs(math.sin(angle))
    pitch_y, pitch_x = (float(value) for value in pixel_size)
    reach_x = _SHAPE_MARGIN * (half_along * cos + half_across * sin) / pitch_x
    reach_y = _SHAPE_MARGIN * (half_along * sin + half_across * cos) / pitch_y
    half_x = max(math.ceil(reach_x), _SMALLEST_HALF_SIDE)
    half_y = max(math.ceil(reach_y), _SMALLEST_HALF_SIDE)
    centre = metres_to_pixel(
        (shape.shift_x, shape.shift_y), pixel_size, resolution
    )
    box = ROI.centered(centre, (2 * half_y + 1, 2 * half_x + 1))
    try:
        return box.trimmed_to(resolution)
    except ValueError:  # No part of the box lies on the sensor.
        return None


def _rms_half_sides(
    shape: _TopHat | _Line, rms_width: float | None
) -> tuple[float, float]:
    """Return the half sides of the plateau that the RMS error covers, along
    the shape's turned axes.
    """
    if isinstance(shape, _TopHat):
        if rms_width is None:
            return shape.plateau_width_x / 2, shape.plateau_width_y / 2
        return rms_width / 2, rms_width / 2
    length = shape.plateau_width if rms_width is None else rms_width
    return length / 2, shape.beam_radius


def _plateau_rms(
    signal: NDArray[np.float64],
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    shape: _TopHat | _Line,
    rms_width: float | None,
) -> float | None:
    """Return the RMS error of the plateau in ``signal`` from a flat top, or
    None if the plateau holds no value.
    """
    half_along, half_across = _rms_half_sides(shape, rms_width)
    angle = math.radians(shape.angle_degrees)
    cos, sin = math.cos(angle), math.sin(angle)
    if isinstance(shape, _TopHat):
        along_x, along_y = _turned(
            x[np.newaxis, :] - shape.shift_x,
            y[:, np.newaxis] - shape.shift_y,
            shape.angle_degrees,
        )
        on_plateau = rectangular_mask(
            along_x, along_y, 2 * half_along, 2 * half_across
        )
        values = signal[on_plateau]
    elif abs(sin) >= abs(cos):
        along = (y - shape.shift_y) / sin
        values = signal.sum(axis=1)[np.abs(along) <= half_along]
    else:
        along = (x - shape.shift_x) / cos
        values = signal.sum(axis=0)[np.abs(along) <= half_along]
    if values.size == 0:
        return None
    # Against a flat target, rmse is the values' standard deviation over their
    # mean.
    flat = np.ones_like(values)
    return float(rmse(flat, flat, values))


def _within_half_turn(angle_degrees: float) -> float:
    """Return ``angle_degrees`` plus or less whole half turns, from -90 to 90
    degrees, as :meth:`~hologradpy.profiles.gaussian.Gaussian.fit` gives a
    beam's angle.
    """
    return 90.0 - (90.0 - angle_degrees) % 180.0


def _parameters(
    shape: _GaussianFields | _TopHat | _Line, fit: str
) -> dict[str, float]:
    """Return the value of each parameter that the Parameters table lists for
    the fit ``fit``, from its ``shape``, by its key.
    """
    return {
        key: float(getattr(shape, _ATTRIBUTES.get(key, key)))
        for key in _PARAMETERS[fit]
    }


def _lies_in(box: ROI, column: float, row: float) -> bool:
    """Return whether the pixel position ``(column, row)`` lies within
    ``box``'s outer edge.
    """
    top, bottom, left, right = box.to_bounds()
    return (
        left - 0.5 <= column <= right - 0.5
        and top - 0.5 <= row <= bottom - 0.5
    )


def _longer_side(
    pixel_size: tuple[float, float], resolution: tuple[int, int]
) -> float:
    """Return the longer side of a sensor of ``resolution`` pixels, in
    metres.
    """
    pitch_y, pitch_x = (float(value) for value in pixel_size)
    return max(resolution[0] * pitch_y, resolution[1] * pitch_x)


def _turned(
    x: NDArray[np.float64], y: NDArray[np.float64], angle_degrees: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the positions ``x`` and ``y`` on axes turned counterclockwise by
    ``angle_degrees``: first along the axis turned from x, then along the axis
    turned from y.
    """
    angle = math.radians(angle_degrees)
    cos, sin = math.cos(angle), math.sin(angle)
    return x * cos + y * sin, y * cos - x * sin


def _outline(
    box: ROI, pixel_size: tuple[float, float], resolution: tuple[int, int]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the ``(x, y)`` corners of ``box``'s outer edge in metres,
    closed.
    """
    top, bottom, left, right = box.to_bounds()
    columns = np.array([left, right, right, left, left]) - 0.5
    rows = np.array([top, top, bottom, bottom, top]) - 0.5
    return pixel_to_metres((columns, rows), pixel_size, resolution)


def _plateau_outline(
    shape: _TopHat | _Line, rms_width: float | None
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the ``(x, y)`` corners of the plateau that the RMS error covers
    in metres, closed.
    """
    half_along, half_across = _rms_half_sides(shape, rms_width)
    along = half_along * np.array([-1.0, 1.0, 1.0, -1.0, -1.0])
    across = half_across * np.array([-1.0, -1.0, 1.0, 1.0, -1.0])
    # Turning back by the shape's angle gives the positions along x and y.
    x, y = _turned(along, across, -shape.angle_degrees)
    return shape.shift_x + x, shape.shift_y + y


def _ellipse(
    beam: GaussianBeam,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return ``(x, y)`` points on the 1/e^2 ellipse of ``beam`` in metres,
    closed.
    """
    return _ellipse_outline(
        beam.shift_x,
        beam.shift_y,
        beam.beam_radius_major,
        beam._minor,
        beam.angle_degrees,
    )


def _ellipse_outline(
    centre_x: float,
    centre_y: float,
    major: float,
    minor: float,
    angle_degrees: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return ``(x, y)`` points on the ellipse with the radii ``major`` and
    ``minor``, closed. The major axis lies at ``angle_degrees``
    counterclockwise from x.
    """
    turn = np.linspace(0.0, 2 * np.pi, _ELLIPSE_POINTS)
    # Turning back by the angle gives the positions along x and y.
    x, y = _turned(major * np.cos(turn), minor * np.sin(turn), -angle_degrees)
    return centre_x + x, centre_y + y


def _residual(
    frame: NDArray[np.float64], analysis: _Analysis
) -> NDArray[np.float64]:
    """Return ``frame`` less the analysis' background, and within its box less
    the fit too.

    - If the analysis holds no beam, return ``frame`` less the background.
    """
    residual = frame - analysis.background
    if analysis.fitted is not None:
        box = analysis.box
        residual[box.rows, box.columns] -= analysis.fitted
    return residual


def _sample_numbers(
    analysis: _Analysis, fit: str
) -> dict[str, tuple[float, float]]:
    """Return the numbers a recording keeps from one update, each with its
    error.
    """
    numbers = analysis.numbers
    return (
        numbers
        if isinstance(analysis.beam, _SHAPES.get(fit, GaussianBeam))
        else {}
    )
