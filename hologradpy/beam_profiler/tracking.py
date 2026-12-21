"""The fit that the beam profiler's window tracks the beam with: the chosen
fit, each fit's parameters, and where the next fit starts.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..hardware import Camera, CameraOrientation
from ..hardware.camera import CameraData
from ..profiles.gaussian import GaussianBeam
from ..roi import ROI
from .fitting import (
    _FIT_KEYS,
    _FITS,
    _OWN_KEYS,
    _PARAMETERS,
    _analyse,
    _Analysis,
    _fit_function,
    _FitFunction,
    _Line,
    _TopHat,
    _unfitted,
    _within_half_turn,
)
from .markers import _reoriented_points


@dataclass(frozen=True)
class _FitLimits:
    """The limits of a fit, which No beam below, the Gaussian box and the RMS
    plateau set.

    Attributes:
        peak_fraction: The least a beam's peak rises above the background, as a
            fraction of full scale.
        box_radii: How far a Gaussian beam's box reaches from its centre, in
            the beam's radii.
        rms_width: The width of the plateau that the RMS error covers, in
            metres, or None for the fitted plateau.
    """

    peak_fraction: float
    box_radii: float
    rms_width: float | None


class _BeamTracker:
    """The fit that the profiler's window tracks the beam with: the chosen fit,
    each fit's parameters, and the state that a fit carries from one frame to
    the next.

    Attributes:
        functions: The user's fit functions, by name.
        values: Each fit's parameters' values by their keys, by the fit's name.
            The window's own fits have no values until they find a beam. A
            function starts at its defaults.
        held: The keys of the parameters that the Parameters table holds, by
            the fit's name.
        fit: The chosen fit's name.
        start: The pixel ``(column, row)`` that Track spot started the fit at,
            or None for the brightest spot.
        fit_switch_start: The box's centre at a change of fit, where the fit
            starts until it finds the beam, or None.
        beam: The last fit's beam, or None.
        box: The last fit's box, or None.
    """

    def __init__(
        self, fits: Mapping[str, Callable[..., ArrayLike]] | None
    ) -> None:
        """Start with the Gaussian fit.

        Args:
            fits: The user's fit functions, by their names in the Fit box, or
                None.

        Raises:
            ValueError: A function of ``fits`` fails its check, for example
                with a parameter named ``peak``.
        """
        self.functions: dict[str, _FitFunction] = {
            name: _fit_function(name, function)
            for name, function in (fits or {}).items()
        }
        self.values: dict[str, dict[str, float]] = {fit: {} for fit in _FITS}
        self.values.update(
            (name, dict(function.starts))
            for name, function in self.functions.items()
        )
        self.held: dict[str, set[str]] = {fit: set() for fit in self.values}
        self.fit = _FITS[0]
        self.start: tuple[float, float] | None = None
        self.fit_switch_start: tuple[float, float] | None = None
        self.beam: GaussianBeam | _TopHat | _Line | None = None
        self.box: ROI | None = None

    @property
    def fit_names(self) -> tuple[str, ...]:
        """The names of the fits in the Fit box's order, the window's own
        first.
        """
        return _FITS + tuple(self.functions)

    @property
    def function(self) -> _FitFunction | None:
        """The chosen fit's function, if the fit is the user's, or None."""
        return self.functions.get(self.fit)

    def analyse(
        self,
        frame: NDArray[np.float64],
        geometry: CameraData,
        fitting: bool,
        limits: _FitLimits,
    ) -> _Analysis:
        """Fit the chosen fit to ``frame``, with the pixel pitch and the full
        scale of ``geometry``, and return the analysis. Keep the fitted beam,
        its box and the fitted values of the parameters that aren't held.

        - If ``fitting`` is False, don't fit the frame.
        - Once the fit finds the beam, forget where a change of fit started it.
        """
        function = self.function
        if fitting:
            analysis = _analyse(
                frame,
                geometry.pixel_size,
                geometry.adu_levels - 1,
                self.fit_switch_start or self.start,
                self.beam,
                self.fit if function is None else function,
                limits.rms_width,
                peak_fraction=limits.peak_fraction,
                box_radii=limits.box_radii,
                values=self.values[self.fit],
                held=self.held[self.fit],
            )
        else:
            analysis = _unfitted(frame, geometry.pixel_size)
        if analysis.beam is not None:
            self.fit_switch_start = None
        if analysis.parameters is not None:
            held = self.held[self.fit]
            self.values[self.fit].update(
                (key, value)
                for key, value in analysis.parameters.items()
                if key not in held
            )
        self.beam, self.box = analysis.beam, analysis.box
        return analysis

    def choose(self, fit: str) -> None:
        """Choose ``fit``, and start it at the box's centre.

        - If the last fit or ``fit`` is a function of the user's, keep tracking
          the last Gaussian beam.
        - If there is no box, leave the start as it is.
        """
        own = fit in self.functions or self.fit in self.functions
        self.fit = fit
        if not (own and isinstance(self.beam, GaussianBeam)):
            if self.box is not None:
                top, bottom, left, right = self.box.to_bounds()
                self.fit_switch_start = (
                    (left + right - 1) / 2,
                    (top + bottom - 1) / 2,
                )
            self.beam = None

    def start_at(self, column: float, row: float) -> None:
        """Start the next fit at the spot at the pixel ``(column, row)``, and
        forget the last beam.
        """
        self.start = (column, row)
        self.fit_switch_start = self.beam = None

    def restart(self) -> None:
        """Start the next fit at the brightest spot, and forget the last beam
        and its box.
        """
        self.start = self.fit_switch_start = self.beam = self.box = None

    def reorient(
        self,
        camera: Camera,
        before: CameraOrientation,
        after: CameraOrientation,
    ) -> None:
        """Move the centres and the angles of the window's own fits with the
        image of ``camera`` from orientation ``before`` to ``after``.

        - If the turn swaps x and y, and a fit holds one coordinate of its
          centre, hold the other coordinate.
        """
        swapped = before.swaps_axes() != after.swaps_axes()
        for fit in _FITS:
            self.values[fit] = _reoriented_values(
                self.values[fit], fit, camera, before, after
            )
            held = self.held[fit]
            if swapped and ("centre_x" in held) != ("centre_y" in held):
                held ^= {"centre_x", "centre_y"}

    def parameter_keys(self, fit: str | None = None) -> tuple[str, ...]:
        """Return the keys of the parameters of ``fit``, in the Parameters
        table's order.

        - If ``fit`` is None, return those of the chosen fit.
        """
        fit = self.fit if fit is None else fit
        function = self.functions.get(fit)
        return _PARAMETERS[fit] if function is None else function.parameters

    def fixed(self) -> dict[str, float]:
        """Return the values of the chosen fit's held parameters by their keys,
        in the Parameters table's order. The window's own fits hold them in SI
        units.
        """
        values, held = self.values[self.fit], self.held[self.fit]
        return {
            key: values[key] for key in self.parameter_keys() if key in held
        }

    def recorded_keys(self) -> tuple[str, ...]:
        """Return the keys of the numbers that a record of the chosen fit
        keeps.
        """
        function = self.function
        if function is not None:
            return _OWN_KEYS + function.parameters
        return _FIT_KEYS[self.fit]

    def hold(self, key: str, held: bool) -> None:
        """Hold the chosen fit's parameter ``key`` at its value, or let the fit
        set it.
        """
        if held:
            self.held[self.fit].add(key)
        else:
            self.held[self.fit].discard(key)

    def set_value(self, key: str, value: float) -> None:
        """Set the chosen fit's parameter ``key`` to ``value``."""
        self.values[self.fit][key] = value

    def load(self, fit: str, fixed: Mapping[str, float]) -> None:
        """Hold the parameters of ``fit`` at the values ``fixed``, by their
        keys, and let the fit set the others.
        """
        self.held[fit] = set(fixed)
        self.values[fit].update(fixed)


def _reoriented_values(
    values: dict[str, float],
    fit: str,
    camera: Camera,
    before: CameraOrientation,
    after: CameraOrientation,
) -> dict[str, float]:
    """Return the parameter ``values`` of the window's fit ``fit``, with the
    centre and the angle moved with the image of ``camera`` from orientation
    ``before`` to ``after``. The angle is taken from -90 to 90 degrees, and a
    line's from 0 to 180 degrees.

    - If ``values`` lacks a coordinate of the centre, take it as the sensor's
      centre.
    """
    moved = dict(values)
    centre = (values.get("centre_x", 0.0), values.get("centre_y", 0.0))
    points = [centre]
    angle = values.get("angle_degrees")
    if angle is not None:
        # A point a pixel along the angle, which turns and flips with the
        # centre.
        step = float(min(camera.pixel_size))
        x = centre[0] + step * math.cos(math.radians(angle))
        y = centre[1] + step * math.sin(math.radians(angle))
        points.append((x, y))
    (centre_x, centre_y), *along = _reoriented_points(
        points, camera, before, after
    )
    if "centre_x" in values or "centre_y" in values:
        moved["centre_x"], moved["centre_y"] = centre_x, centre_y
    if along:
        along_x, along_y = along[0]
        turned = math.degrees(
            math.atan2(along_y - centre_y, along_x - centre_x)
        )
        moved["angle_degrees"] = (
            turned % 180.0 if fit == "Line" else _within_half_turn(turned)
        )
    return moved
