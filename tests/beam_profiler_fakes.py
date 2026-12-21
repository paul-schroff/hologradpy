"""Fake cameras and simulated frames for the beam profiler's tests."""

from __future__ import annotations

import os
import sys
from collections.abc import Callable

# Before the Qt application starts, so no window ever appears on screen.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# Offscreen Qt on Windows finds no fonts unless it is told their folder.
# Without fonts, the colorbar draws only its first label.
if sys.platform == "win32":
    os.environ.setdefault(
        "QT_QPA_FONTDIR",
        os.path.join(os.environ.get("WINDIR", "C:\\Windows"), "Fonts"),
    )

import numpy as np
from numpy.typing import NDArray
from pyqtgraph.Qt import QtCore

from hologradpy.beam_profiler.fitting import _Line, _TopHat
from hologradpy.grids import pixel_to_metres
from hologradpy.hardware import CameraOrientation
from hologradpy.profiles.gaussian import GaussianBeam
from hologradpy.roi import ROI
from tests.native_camera_fakes import CroppingCamera

SENSOR = (120, 160)  # (height, width)
FULL_SCALE = 1023
# The (column, row) of the fake camera's second spot.
SECOND_SPOT = (30.4, 25.7)
# A Zelux sensor, for the analysis tests.
ZELUX = (1080, 1440)
PIXEL = 3.45e-6
ZELUX_PITCH = (PIXEL, PIXEL)
# rydberg_1039's first order lies (-234, +156) um from the zeroth order, 81 px
# away.
FIRST_ORDER = GaussianBeam(12e-6, 10e-6, -184e-6, 186e-6, 800.0, 0.0, 10.0)
ZEROTH_ORDER = GaussianBeam(15e-6, 15e-6, 50e-6, 30e-6, 300.0)
# The plateau width and the centre of the top hats and the lines.
PLATEAU = 200e-6
TOP_HAT_CENTRE = (30e-6, -20e-6)


class CameraFailure(Exception):
    """The error the fake camera raises when told to fail."""


class SpotCamera(CroppingCamera):
    """A camera that sees a round Gaussian spot, and a second one if asked.

    The spot's peak is ``counts_per_second`` times the equivalent exposure,
    capped at full scale. Its 1/e^2 radius is 8 px. The second spot, at
    :data:`SECOND_SPOT`, has a radius of 5 px and ``second_spot`` times the
    first spot's peak.

    After its n-th frame, the camera runs ``actions[n]``, once the update that
    captured the frame has finished. Its ``fail_at``-th frame raises
    :class:`CameraFailure`. Each frame records the exposure and the region of
    interest it was taken with. ``closes`` counts the calls of ``close()``. The
    sensor has :data:`SENSOR` pixels, or ``sensor``, and the spot stays at the
    same pixel. ``options``, such as ``gain_bounds``, go to
    :class:`CroppingCamera`.
    """

    def __init__(
        self,
        counts_per_second: float = 1e5,
        actions: dict[int, Callable[[], None]] | None = None,
        fail_at: int | None = None,
        second_spot: float = 0.0,
        sensor: tuple[int, int] = SENSOR,
        **options,
    ) -> None:
        super().__init__(sensor, max_pixel_value=FULL_SCALE, **options)
        self._counts_per_second = counts_per_second
        self._actions = dict(actions or {})
        self._fail_at = fail_at
        self.closes = 0
        rows, columns = np.mgrid[0 : sensor[0], 0 : sensor[1]]
        second_column, second_row = SECOND_SPOT
        self._spot = np.exp(
            -2 * ((columns - 80.3) ** 2 + (rows - 60.6) ** 2) / 8.0**2
        ) + second_spot * np.exp(
            -2
            * ((columns - second_column) ** 2 + (rows - second_row) ** 2)
            / 5.0**2
        )
        self.exposures: list[float] = []
        self.regions: list[ROI] = []

    def render_sensor_frame(self) -> NDArray[np.uint16]:
        number = self.captured_frames + 1
        if number == self._fail_at:
            raise CameraFailure(f"Frame {number} failed.")
        action = self._actions.pop(number, None)
        if action is not None:
            QtCore.QTimer.singleShot(0, action)
        self.exposures.append(self.get_exposure())
        self.regions.append(self.roi)
        counts = (
            self._counts_per_second
            * self.get_equivalent_exposure()
            * self._spot
        )
        return np.clip(np.rint(counts), 0, FULL_SCALE).astype(np.uint16)

    def close(self) -> None:
        self.closes += 1


class TopHatCamera(SpotCamera):
    """A camera that sees a square top hat at the sensor's centre.

    The top hat is 40 um wide, with 3 um shoulders, and turned by 10 degrees.
    Its plateau is ``counts_per_second`` times the equivalent exposure.
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        grid_x, grid_y = _grid(SENSOR, (1e-6, 1e-6))
        top_hat = _TopHat(0.0, 0.0, 40e-6, 40e-6, 3e-6, 3e-6, 1.0, 0.0, 10.0)
        self._spot = top_hat.evaluate(grid_x, grid_y)


class RingCamera(SpotCamera):
    """A camera that sees a ring at the sensor's centre.

    The ring's crest has a radius of 30 um, and the ring falls to 1/e^2 of the
    crest 8 um either side of it. Its crest is ``counts_per_second`` times the
    equivalent exposure.
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        grid_x, grid_y = _grid(SENSOR, (1e-6, 1e-6))
        distance = np.hypot(grid_x, grid_y) / 1e-6
        self._spot = np.exp(-2 * ((distance - 30.0) / 8.0) ** 2)


class TurningCamera(SpotCamera):
    """A :class:`SpotCamera` that can be reoriented, as a ThorlabsCamera can.
    Each frame is the raw frame in the orientation set.
    """

    def _set_orientation(
        self, orientation: CameraOrientation, raw_shape: tuple[int, int]
    ) -> None:
        swapped = orientation.swaps_axes()
        self._sensor_resolution = raw_shape[::-1] if swapped else raw_shape
        self.transform = orientation.transformation()

    def render_sensor_frame(self) -> NDArray[np.uint16]:
        return self.transform(super().render_sensor_frame())


def _grid(
    shape: tuple[int, int] = ZELUX,
    pixel_size: tuple[float, float] = ZELUX_PITCH,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The ``(x, y)`` of each pixel in metres, as the sensor grid places
    them.
    """
    x, _ = pixel_to_metres((np.arange(shape[1]), 0), pixel_size, shape)
    _, y = pixel_to_metres((0, np.arange(shape[0])), pixel_size, shape)
    return np.meshgrid(x, y)


def _square(
    width: float = PLATEAU, angle: float = 0.0, background: float = 20.0
) -> _TopHat:
    """A square top hat ``width`` wide at :data:`TOP_HAT_CENTRE`, turned by
    ``angle`` degrees, with 10 um shoulders and an 800-count plateau.
    """
    shoulder = 10e-6
    return _TopHat(
        *TOP_HAT_CENTRE,
        width,
        width,
        shoulder,
        shoulder,
        800.0,
        background,
        angle,
    )


def _line(angle: float) -> _Line:
    """A :data:`PLATEAU` long line at :data:`TOP_HAT_CENTRE`, at ``angle``
    degrees from x, with 10 um shoulders, an 8 um radius across and an
    800-count plateau.
    """
    return _Line(*TOP_HAT_CENTRE, PLATEAU, 10e-6, 8e-6, 800.0, 20.0, angle)
