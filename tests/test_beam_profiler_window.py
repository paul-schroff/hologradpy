"""Tests for profile_beam's window, its look and its panel's texts.

The window's tests draw offscreen, and some close the window from the fake
camera after a given frame. They are skipped without pyqtgraph and a Qt
binding.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import re
import runpy
import sys
import time
from collections.abc import Callable
from ctypes import wintypes
from datetime import datetime
from pathlib import Path

# Before pyqtgraph is imported, so no window ever appears on screen.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
import torch

# The beam profiler needs pyqtgraph 0.14 or later. Without a Qt binding,
# pyqtgraph raises ImportError.
pytest.importorskip("pyqtgraph", minversion="0.14", exc_type=ImportError)

import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

from hologradpy.beam_profiler import BeamCapture, TimedSeries, profile_beam
from hologradpy.beam_profiler.fitting import (
    _FIT_KEYS,
    _OWN_KEYS,
    _PARAMETERS,
    _analyse,
    _residual,
)
from hologradpy.beam_profiler.look import _dark_look
from hologradpy.beam_profiler.markers import _Marker
from hologradpy.beam_profiler.panel_text import (
    _beam_text,
    _counts_text,
    _line_text,
    _top_hat_text,
)
from hologradpy.beam_profiler.timed_series import _SeriesPage
from hologradpy.beam_profiler.window import _ProfilerWindow
from hologradpy.datasets import CaptureStore
from hologradpy.grids import pixel_to_metres
from hologradpy.hardware import CameraOrientation
from hologradpy.hardware.camera import CameraData
from hologradpy.profiles.gaussian import GaussianBeam
from hologradpy.roi import ROI
from tests.beam_profiler_fakes import (
    FIRST_ORDER,
    FULL_SCALE,
    SECOND_SPOT,
    SENSOR,
    CameraFailure,
    RingCamera,
    SpotCamera,
    TopHatCamera,
    TurningCamera,
    _line,
    _square,
)

# The states of a marker's box in the table.
_TICKED = QtCore.Qt.CheckState.Checked
_UNTICKED = QtCore.Qt.CheckState.Unchecked


@pytest.fixture(autouse=True)
def _working_folder(tmp_path_factory, monkeypatch):
    """Run each test in a new folder, where a window without a data folder
    makes its subfolders.
    """
    monkeypatch.chdir(tmp_path_factory.mktemp("working"))


class _LeftClick:
    """A left click at a scene position, as pyqtgraph's scene reports it."""

    def __init__(self, position: QtCore.QPointF) -> None:
        self._position = position

    def button(self) -> QtCore.Qt.MouseButton:
        return QtCore.Qt.MouseButton.LeftButton

    def scenePos(self) -> QtCore.QPointF:
        return self._position


class _LeftDrag:
    """A left drag between two points of a view box, in the view box's own
    coordinates, as pyqtgraph sends it to the view box. The drag has ended,
    unless ``finished`` is False.
    """

    def __init__(
        self, start: QtCore.QPointF, end: QtCore.QPointF, finished: bool = True
    ) -> None:
        self._start = start
        self._end = end
        self._finished = finished

    def accept(self) -> None:
        pass

    def button(self) -> QtCore.Qt.MouseButton:
        return QtCore.Qt.MouseButton.LeftButton

    def isFinish(self) -> bool:
        return self._finished

    def pos(self) -> QtCore.QPointF:
        return self._end

    def lastPos(self) -> QtCore.QPointF:
        return self._end

    def buttonDownPos(self, button=None) -> QtCore.QPointF:
        return self._start


class _WheelTurn:
    """One notch of the mouse wheel, which zooms in, at a point of a view box,
    in the view box's own coordinates, as pyqtgraph sends it to the view box.
    """

    def __init__(self, position: QtCore.QPointF) -> None:
        self._position = position

    def delta(self) -> int:
        return 120

    def pos(self) -> QtCore.QPointF:
        return self._position

    def accept(self) -> None:
        pass

    def ignore(self) -> None:
        pass


def _profiler() -> QtWidgets.QWidget:
    """The open profiler window."""
    for widget in QtWidgets.QApplication.topLevelWidgets():
        if widget.windowTitle() == "Beam profiler" and widget.isVisible():
            return widget
    raise AssertionError("No profiler window is open.")


def _close() -> None:
    _profiler().close()


def _click_button(text: str) -> None:
    for button in _profiler().findChildren(QtWidgets.QPushButton):
        if button.text() == text:
            button.click()


def _click_autoexpose() -> None:
    _click_button("Autoexpose")


def test_the_window_shows_frames_until_it_is_closed():
    camera = SpotCamera(actions={5: _close})

    profile_beam(camera)

    assert camera.captured_frames >= 5


def test_an_exception_from_the_camera_closes_the_window_and_is_raised():
    camera = SpotCamera(fail_at=5)

    with pytest.raises(CameraFailure, match="Frame 5 failed"):
        profile_beam(camera)

    assert camera.captured_frames == 4
    assert not any(
        widget.windowTitle() == "Beam profiler" and widget.isVisible()
        for widget in QtWidgets.QApplication.topLevelWidgets()
    )


def test_an_exception_behind_a_file_dialog_closes_the_window_after_the_dialog(
    monkeypatch,
):
    returned = []
    save_dialog = QtWidgets.QFileDialog.getSaveFileName

    def ask(parent, title, folder, file_filter):
        # The camera fails at the second update behind the dialog, and the
        # dialog is cancelled half a second after it opens.
        camera._fail_at = camera.captured_frames + 2
        QtCore.QTimer.singleShot(
            500, lambda: QtWidgets.QApplication.activeModalWidget().reject()
        )
        answer = save_dialog(
            parent,
            title,
            folder,
            file_filter,
            options=QtWidgets.QFileDialog.Option.DontUseNativeDialog,
        )
        returned.append(answer)
        return answer

    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", ask)
    camera = SpotCamera(
        actions={
            3: lambda: _click_button("Save settings\N{HORIZONTAL ELLIPSIS}")
        }
    )

    with pytest.raises(CameraFailure, match="Frame 5 failed"):
        profile_beam(camera)

    assert returned == [("", "")]
    # The updates stopped at the failure.
    assert camera.captured_frames == 4


class _UnclosableCamera(SpotCamera):
    """A :class:`SpotCamera` that raises on closing, as an unplugged camera
    does.
    """

    def close(self) -> None:
        raise CameraFailure("Camera 14942 is gone.")


def test_an_error_closing_the_camera_keeps_the_windows_error_as_its_context():
    camera = _UnclosableCamera(fail_at=3)

    with pytest.raises(CameraFailure, match="is gone") as raised:
        profile_beam({"spot": lambda: camera})

    assert str(raised.value.__context__) == "Frame 3 failed."


def test_the_window_reads_the_whole_sensor_and_puts_the_camera_back():
    camera = SpotCamera(actions={3: _click_autoexpose, 8: _close})
    region = ROI(10, 20, 50, 60)
    camera.set_roi(region)
    camera.set_exposure(2e-3)

    profile_beam(camera)

    assert all(seen == ROI(0, 0, *SENSOR) for seen in camera.regions)
    # Autoexpose raised the exposure from 2 ms towards 90 % of full scale at
    # 9.2 ms.
    assert max(camera.exposures) > 5e-3
    assert camera.roi == region
    assert camera.get_exposure() == pytest.approx(2e-3)


def test_saturated_pixels_turn_red_and_the_status_says_so():
    camera = SpotCamera(counts_per_second=1e7)
    window = _ProfilerWindow(camera)
    try:
        window._update()

        assert window._image.saturation.isVisible()
        assert "Saturated" in window._controls.status.text()
    finally:
        window._widget.close()


def test_an_unsaturated_frame_shows_no_red_and_no_warning():
    camera = SpotCamera(counts_per_second=1e5)
    window = _ProfilerWindow(camera)
    try:
        window._update()

        assert not window._image.saturation.isVisible()
        assert "Saturated" not in window._controls.status.text()
        # The brightest pixel lies 0.5 px from the spot's centre: 99.2 counts.
        assert "Peak 99 of 1023" in window._controls.status.text()
    finally:
        window._widget.close()


def test_the_window_fits_the_spot_and_shows_its_numbers():
    camera = SpotCamera(counts_per_second=5e5)
    window = _ProfilerWindow(camera)
    try:
        window._update()
        window._update()

        assert window._tracker.beam.beam_radius_major == pytest.approx(
            8e-6, rel=0.01
        )
        assert "Major radius" in window._controls.numbers.text()
        assert "8.0 \N{MICRO SIGN}m" in window._controls.numbers.text()
        assert len(window._image.ellipse.getData()[0]) > 0
        assert len(window._image.outline.getData()[0]) == 5
    finally:
        window._widget.close()


def test_show_ellipse_hides_and_shows_the_fitted_ellipse_1_px_wide():
    window = _ProfilerWindow(SpotCamera(counts_per_second=5e5))
    try:
        window._update()
        assert window._controls.ellipse_shown.isChecked()
        assert window._image.ellipse.isVisible()
        assert window._image.ellipse.opts["pen"].widthF() == 1

        window._controls.ellipse_shown.setChecked(False)
        window._update()

        assert not window._image.ellipse.isVisible()
        assert "Major radius" in window._controls.numbers.text()

        window._controls.ellipse_shown.setChecked(True)

        assert window._image.ellipse.isVisible()
        assert len(window._image.ellipse.getData()[0]) > 0
    finally:
        window._widget.close()


def test_diameters_show_at_once_in_the_panel_and_on_the_timed_series_page():
    window = _ProfilerWindow(SpotCamera(counts_per_second=5e5))
    page = window._series_page
    try:
        window._update()
        window._update()
        major = window._tracker.beam.beam_radius_major / 1e-6  # um

        # The panel changes without another frame.
        window._controls.diameters.setChecked(True)

        numbers = window._controls.numbers.text()
        assert (
            f"<td>Major diameter</td><td align='right'>{2 * major:.1f} "
            f"\N{MICRO SIGN}m" in numbers
        )
        assert page.plot_box.findText("Major diameter") >= 0

        window._controls.diameters.setChecked(False)

        numbers = window._controls.numbers.text()
        assert (
            f"<td>Major radius</td><td align='right'>{major:.1f} "
            f"\N{MICRO SIGN}m" in numbers
        )
        assert page.plot_box.findText("Major radius") >= 0
    finally:
        window._widget.close()


def test_diameters_give_twice_a_gaussians_radii_and_a_lines_radius_across():
    beam, line = FIRST_ORDER, _line(30.0)

    gaussian = _beam_text(beam, (), diameters=True)
    across = _line_text(line, 0.01, (), diameters=True)

    def row(name: str, length: float) -> str:
        return (
            f"<tr><td>{name}</td><td align='right'>{length / 1e-6:.1f} "
            "\N{MICRO SIGN}m</td></tr>"
        )

    assert gaussian.startswith(
        "<b>Gaussian fit, 1/e\N{SUPERSCRIPT TWO} diameters</b>"
    )
    for name, radius in (
        ("Major diameter", beam.beam_radius_major),
        ("Minor diameter", beam.beam_radius_minor),
        ("Diameter along x", beam.beam_radius_x),
        ("Diameter along y", beam.beam_radius_y),
    ):
        assert row(name, 2 * radius) in gaussian
    # 10 um over 12 um, as with the radii.
    assert "<td>Minor / major</td><td align='right'>0.83</td>" in gaussian
    assert (
        row("Diameter across (1/e\N{SUPERSCRIPT TWO})", 2 * line.beam_radius)
        in across
    )
    assert row("Shoulder", line.shoulder_radius) in across


@pytest.mark.parametrize("fit", ["Gaussian", "Top hat", "Line"])
def test_the_rows_per_ms_follow_the_fitted_peak_in_each_fits_table(fit):
    rows = (
        (
            "Peak per ms",
            "8 \N{MULTIPLICATION SIGN} 10\N{SUPERSCRIPT THREE} counts",
        ),
        (
            "Power per ms",
            "1.18 \N{MULTIPLICATION SIGN} 10\N{SUPERSCRIPT SIX} counts",
        ),
    )

    if fit == "Gaussian":
        text = _beam_text(FIRST_ORDER, rows)
    elif fit == "Top hat":
        text = _top_hat_text(_square(), 0.01, rows)
    else:
        text = _line_text(_line(30.0), 0.01, rows)

    assert text.endswith(
        "<tr><td>Fitted peak</td><td align='right'>800 counts</td></tr>"
        "<tr><td>Peak per ms</td><td align='right'>"
        "8 \N{MULTIPLICATION SIGN} 10\N{SUPERSCRIPT THREE} counts</td></tr>"
        "<tr><td>Power per ms</td><td align='right'>"
        "1.18 \N{MULTIPLICATION SIGN} 10\N{SUPERSCRIPT SIX} counts</td></tr>"
        "</table>"
    )


@pytest.mark.parametrize(
    ("counts", "text"),
    [
        (0.0, "0 counts"),
        (818.0, "818 counts"),
        (999.4, "999 counts"),
        (999.7, "1 \N{MULTIPLICATION SIGN} 10\N{SUPERSCRIPT THREE} counts"),
        (8000.0, "8 \N{MULTIPLICATION SIGN} 10\N{SUPERSCRIPT THREE} counts"),
        (
            -1500.0,
            "-1.5 \N{MULTIPLICATION SIGN} 10\N{SUPERSCRIPT THREE} counts",
        ),
        (
            1.1824e6,
            "1.18 \N{MULTIPLICATION SIGN} 10\N{SUPERSCRIPT SIX} counts",
        ),
        (
            0.5,
            "5 \N{MULTIPLICATION SIGN} "
            "10\N{SUPERSCRIPT MINUS}\N{SUPERSCRIPT ONE} counts",
        ),
    ],
)
def test_counts_read_to_3_figures_plain_from_1_to_999_otherwise_with_a_power(
    counts, text
):
    assert _counts_text(counts) == text


# Each superscript digit, and the superscript minus, as a plain character.
_PLAIN_DIGITS = str.maketrans(
    "\N{SUPERSCRIPT MINUS}\N{SUPERSCRIPT ZERO}\N{SUPERSCRIPT ONE}"
    "\N{SUPERSCRIPT TWO}\N{SUPERSCRIPT THREE}\N{SUPERSCRIPT FOUR}"
    "\N{SUPERSCRIPT FIVE}\N{SUPERSCRIPT SIX}\N{SUPERSCRIPT SEVEN}"
    "\N{SUPERSCRIPT EIGHT}\N{SUPERSCRIPT NINE}",
    "-0123456789",
)


def _counts_value(text: str) -> float:
    """Return the counts that ``text`` gives, such as 2010 for "2.01 x 10^3
    counts".
    """
    match = re.fullmatch(
        r"(\S+)(?: \N{MULTIPLICATION SIGN} 10(\S+))? counts", text
    )
    power = 0 if match[2] is None else int(match[2].translate(_PLAIN_DIGITS))
    return float(match[1]) * 10.0**power


def _per_ms(window: _ProfilerWindow) -> tuple[float, float]:
    """The panel's Peak per ms and Power per ms, in counts."""
    text = window._controls.numbers.text()
    values = []
    for name in ("Peak per ms", "Power per ms"):
        cell = re.search(
            f"<td>{name}</td><td align='right'>([^<]+)</td>", text
        )
        values.append(_counts_value(cell[1]))
    return values[0], values[1]


def test_the_peak_and_power_per_ms_divide_by_the_frames_equivalent_exposure():
    # The spot peaks at 200 counts per ms. Its power is the peak times pi / 2
    # times its radius squared, 8 px: 2.01 x 10^4 counts per ms.
    per_ms = pytest.approx((200, 200 * math.pi / 2 * 8**2), rel=0.01)
    camera = SpotCamera(counts_per_second=2e5, gain_bounds=(0.0, 24.0))
    window = _ProfilerWindow(camera)
    try:
        # 1 ms at 6.02 dB counts as much as 2 ms at 0 dB.
        for milliseconds, gain in (
            (2.0, 0.0),
            (1.0, 0.0),
            (1.0, 20 * math.log10(2)),
        ):
            window._set_exposure(milliseconds)
            window._set_gain(gain)
            window._update()

            assert _per_ms(window) == per_ms

        # Continuous autoexposure takes the peak from 400 counts to 921, so the
        # exposure from 2 ms to about 4.6 ms, after the frame. The frame's
        # numbers divide by the exposure it was taken with.
        window._controls.continuous.setChecked(True)
        window._update()

        assert camera.get_equivalent_exposure() > 3e-3
        assert _per_ms(window) == per_ms
    finally:
        window._widget.close()


def test_without_a_beam_the_panel_says_so():
    # The spot peaks at 10 counts, below 10 % of full scale.
    camera = SpotCamera(counts_per_second=1e4)
    window = _ProfilerWindow(camera)
    try:
        window._update()

        assert window._tracker.beam is None
        assert "No beam" in window._controls.numbers.text()
    finally:
        window._widget.close()


def test_a_click_tracks_a_dimmer_spot_and_autoexpose_meters_it():
    camera = SpotCamera(counts_per_second=5e5, second_spot=0.4)
    window = _ProfilerWindow(camera)
    window._widget.show()
    try:
        window._update()
        QtWidgets.QApplication.processEvents()
        # Without a click, the window tracks the brighter spot, at column 80.3.
        assert window._tracker.beam.shift_x == pytest.approx(
            0.3e-6, abs=0.1e-6
        )

        x, y = pixel_to_metres(SECOND_SPOT, camera.pixel_size, SENSOR)
        point = window._image.plot.vb.mapViewToScene(
            QtCore.QPointF(x / 1e-6, y / 1e-6)
        )
        window._controls.track_button.click()
        window._clicked(_LeftClick(point))
        window._update()
        window._update()

        assert window._tracker.beam.shift_x == pytest.approx(x, abs=0.1e-6)
        assert window._tracker.beam.shift_y == pytest.approx(y, abs=0.1e-6)

        _click_autoexpose()
        window._update()

        # Autoexpose meters the fit's box, so the dimmer spot peaks at 90 % of
        # full scale.
        assert window.error is None
        beam = window._tracker.beam
        assert beam.intensity == pytest.approx(0.9 * FULL_SCALE, rel=0.1)
    finally:
        window._widget.close()


def test_after_a_change_of_fit_a_lost_beam_is_found_again_anywhere():
    camera = SpotCamera(counts_per_second=5e5)
    window = _ProfilerWindow(camera)
    try:
        window._update()
        # Each change of fit starts the fit at the centre of the last box.
        window._controls.fits.setCurrentText("Top hat")
        window._controls.fits.setCurrentText("Gaussian")
        window._update()
        camera._spot = np.zeros(SENSOR)
        window._update()
        assert window._controls.numbers.text() == "<b>No beam</b>"

        # The beam comes back 60 px left of where it was lost.
        rows, columns = np.mgrid[0 : SENSOR[0], 0 : SENSOR[1]]
        camera._spot = np.exp(
            -2 * ((columns - 20.3) ** 2 + (rows - 60.6) ** 2) / 8.0**2
        )
        window._update()

        x, y = pixel_to_metres((20.3, 60.6), camera.pixel_size, SENSOR)
        beam = window._tracker.beam
        assert (beam.shift_x, beam.shift_y) == pytest.approx(
            (x, y), abs=0.1e-6
        )
    finally:
        window._widget.close()


def test_the_top_hat_fit_shows_its_numbers_and_outlines_its_plateau():
    camera = TopHatCamera(counts_per_second=5e5)
    window = _ProfilerWindow(camera)
    try:
        window._update()
        assert not window._controls.rms_width.isEnabled()

        window._controls.fits.setCurrentText("Top hat")
        for _ in range(3):
            window._update()

        assert "<b>Top hat fit</b>" in window._controls.numbers.text()
        assert "RMS error" in window._controls.numbers.text()
        assert window._tracker.beam.angle_degrees == pytest.approx(
            10.0, abs=0.3
        )
        assert window._controls.rms_width.isEnabled()
        assert len(window._image.ellipse.getData()[0]) == 0
        assert window._image.plateau.isVisible()
        # The plateau is 40 um wide, turned by 10 degrees, so it spans
        # 40 (cos 10 + sin 10) = 46.3 um along x.
        x, _ = window._image.plateau.getData()
        assert x.max() - x.min() == pytest.approx(46.3, abs=0.3)

        window._controls.rms_width.setValue(20.0)
        window._update()

        x, _ = window._image.plateau.getData()
        assert x.max() - x.min() == pytest.approx(23.2, abs=0.1)
        edges = sorted(edge.value() for edge in window._image.edges_x)
        assert edges == pytest.approx([x.min(), x.max()])
    finally:
        window._widget.close()


def test_unticking_fit_beam_stops_the_fit_until_it_is_ticked_again():
    camera = TopHatCamera(counts_per_second=5e5)
    # Shown, the image shows the whole sensor.
    window = _shown(_ProfilerWindow(camera))
    needs_a_fit = (
        window._controls.fits,
        window._controls.rms_width,
        window._controls.track_button,
        window._controls.follow,
        window._series_page.record,
    )
    try:
        window._controls.fits.setCurrentText("Top hat")
        for _ in range(3):
            window._update()
        window._controls.track_button.click()

        window._controls.fit_beam.setChecked(False)
        window._update()
        # The view fits the sensor as Qt draws the frame.
        QtWidgets.QApplication.processEvents()

        assert window._tracker.beam is None
        assert window._controls.numbers.text() == "<b>Fitting off</b>"
        assert len(window._image.outline.getData()[0]) == 0
        assert len(window._image.inset_box.getData()[0]) == 0
        assert window._image.inset_centre.getData()[0].size == 0
        assert not window._image.plateau.isVisible()
        # The profiles sum the 160 columns and 120 rows in view, with no fit.
        signal = (
            window._last_frame.frame - window._last_frame.analysis.background
        )
        for profile, summed in (
            (window._image.profile_x.getData()[1], signal.sum(0)),
            (window._image.profile_y.getData()[0], signal.sum(1)),
        ):
            np.testing.assert_allclose(profile, summed, atol=1e-6)
        assert window._image.fitted_x.getData()[0] is None
        assert not window._controls.track_button.isChecked()
        assert not any(control.isEnabled() for control in needs_a_fit)

        window._controls.fit_beam.setChecked(True)
        for _ in range(3):
            window._update()

        # The Fit box kept the top hat.
        assert "<b>Top hat fit</b>" in window._controls.numbers.text()
        assert window._tracker.beam.angle_degrees == pytest.approx(
            10.0, abs=0.3
        )
        assert window._image.plateau.isVisible()
        assert len(window._image.outline.getData()[0]) == 5
        assert all(control.isEnabled() for control in needs_a_fit)
    finally:
        window._widget.close()


def test_without_the_fit_autoexpose_meters_the_whole_sensor():
    camera = SpotCamera(counts_per_second=5e5, second_spot=0.4)
    window = _ProfilerWindow(camera)
    window._widget.show()
    try:
        window._update()
        QtWidgets.QApplication.processEvents()
        # The fit's box holds the dimmer spot, and leaves out the brighter one.
        x, y = pixel_to_metres(SECOND_SPOT, camera.pixel_size, SENSOR)
        point = window._image.plot.vb.mapViewToScene(
            QtCore.QPointF(x / 1e-6, y / 1e-6)
        )
        window._controls.track_button.click()
        window._clicked(_LeftClick(point))
        window._update()
        assert window._tracker.beam.shift_x == pytest.approx(x, abs=0.1e-6)

        window._controls.fit_beam.setChecked(False)
        _click_autoexpose()
        window._update()

        # Without the fit, Autoexpose meters the whole sensor, so the brighter
        # spot peaks at 90 % of full scale.
        assert window.error is None
        assert window._last_frame.frame.max() == pytest.approx(
            0.9 * FULL_SCALE, rel=0.1
        )
    finally:
        window._widget.close()


class _StuckPixelCamera(SpotCamera):
    """A :class:`SpotCamera` with a pixel stuck at full scale, at row 10 and
    column 15, and that pixel in its :attr:`excluded_pixels`.
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.excluded_pixels = [(10, 15)]

    def render_sensor_frame(self) -> np.ndarray:
        frame = super().render_sensor_frame()
        frame[10, 15] = FULL_SCALE
        return frame


def test_continuous_autoexposure_leaves_out_the_cameras_excluded_pixels():
    window = _ProfilerWindow(_StuckPixelCamera())
    try:
        # Without the fit, the autoexposure meters the whole sensor and its
        # stuck pixel.
        window._controls.fit_beam.setChecked(False)
        window._controls.continuous.setChecked(True)

        for _ in range(4):
            window._update()

        # The spot's brightest pixel, which peaked at 10 % of full scale at 1
        # ms.
        assert (
            abs(window._last_frame.frame[61, 80] - 0.9 * FULL_SCALE)
            <= 0.05 * FULL_SCALE
        )
    finally:
        window._widget.close()


def _assert_the_view_fits(
    window: _ProfilerWindow, rectangle: QtCore.QRectF | None = None
) -> None:
    """Assert that the image shows ``rectangle``, in micrometres, with no
    margin.

    The image keeps x and y at the same scale. So the view is ``rectangle``
    widened along one axis to the image's shape, centred.

    - If ``rectangle`` is None, it is the whole sensor.
    """
    # The view fits itself as Qt draws it, after the "A" button.
    QtWidgets.QApplication.processEvents()
    if rectangle is None:
        image = window._image.image
        rectangle = image.mapRectToParent(image.boundingRect())
    view = window._image.plot.vb
    shown = view.viewRect()
    assert (shown.center().x(), shown.center().y()) == pytest.approx(
        (rectangle.center().x(), rectangle.center().y()), abs=1e-6
    )
    # The view widens the rectangle along one axis, and cuts it along neither.
    assert min(
        shown.width() / rectangle.width(), shown.height() / rectangle.height()
    ) == pytest.approx(1.0)
    scale_x, scale_y = view.viewPixelSize()
    assert scale_x == pytest.approx(scale_y)
    # The axes' numbers follow the view.
    for name, shown in zip(("bottom", "left"), view.viewRange()):
        axis = window._image.plot.getAxis(name)
        assert sorted(axis.range) == pytest.approx(sorted(shown))


def test_a_left_drag_zooms_onto_the_rectangle():
    camera = SpotCamera(counts_per_second=5e5)
    window = _ProfilerWindow(camera)
    window._widget.show()
    try:
        window._update()
        QtWidgets.QApplication.processEvents()
        view = window._image.plot.vb
        rectangle = QtCore.QRectF(-30.0, -20.0, 40.0, 35.0)  # um

        view.mouseDragEvent(
            _LeftDrag(
                view.mapFromView(rectangle.topLeft()),
                view.mapFromView(rectangle.bottomRight()),
            )
        )

        _assert_the_view_fits(window, rectangle)
    finally:
        window._widget.close()


def _profile_view(window: _ProfilerWindow, axis: int):
    """Return the view box of the x profile for ``axis`` 0, or of the y profile
    for 1, with the profile of a frame drawn.
    """
    window._widget.show()
    window._update()
    QtWidgets.QApplication.processEvents()
    return (window._image.profile_plot_x, window._image.profile_plot_y)[
        axis
    ].vb


@pytest.mark.parametrize("axis", [0, 1])
def test_a_drag_on_a_profile_zooms_its_positions_and_leaves_its_counts(axis):
    window = _ProfilerWindow(SpotCamera(counts_per_second=5e5))
    try:
        view = _profile_view(window, axis)
        (low, high), counts = (
            view.viewRange()[axis],
            view.viewRange()[1 - axis],
        )
        # The drag runs over the middle half of the positions, and the lower
        # half of the counts.
        start, end = low + (high - low) / 4, high - (high - low) / 4
        corners = ((start, counts[0]), (end, (counts[0] + counts[1]) / 2))
        if axis == 1:
            corners = tuple(corner[::-1] for corner in corners)
        points = [
            view.mapFromView(QtCore.QPointF(*corner)) for corner in corners
        ]

        view.mouseDragEvent(_LeftDrag(*points, finished=False))

        # While the button is down, the box is a band across all the counts.
        box = view.rbScaleBox
        assert box.isVisible()
        band = box.mapRectToParent(box.rect())
        spans = ((band.left(), band.right()), (band.top(), band.bottom()))
        assert spans[axis] == pytest.approx((start, end))
        assert spans[1 - axis] == pytest.approx(tuple(counts))

        view.mouseDragEvent(_LeftDrag(*points))

        assert view.viewRange()[axis] == pytest.approx([start, end])
        assert view.viewRange()[1 - axis] == pytest.approx(counts)
        assert view.autoRangeEnabled()[1 - axis]
        # The image zooms with the profile.
        assert window._image.plot.vb.viewRange()[axis] == pytest.approx(
            [start, end]
        )
    finally:
        window._widget.close()


@pytest.mark.parametrize("axis", [0, 1])
def test_a_profile_zooms_to_a_rectangle_with_the_padding_it_is_given(axis):
    window = _ProfilerWindow(SpotCamera(counts_per_second=5e5))
    try:
        view = _profile_view(window, axis)
        (low, high), counts = (
            view.viewRange()[axis],
            view.viewRange()[1 - axis],
        )
        start, end = low + (high - low) / 4, high - (high - low) / 4
        corners = ((start, counts[0]), (end, (counts[0] + counts[1]) / 2))
        if axis == 1:
            corners = tuple(corner[::-1] for corner in corners)

        view.showAxRect(
            QtCore.QRectF(
                QtCore.QPointF(*corners[0]), QtCore.QPointF(*corners[1])
            ),
            padding=0.1,
        )

        margin = 0.1 * (end - start)
        assert view.viewRange()[axis] == pytest.approx(
            [start - margin, end + margin]
        )
        assert view.viewRange()[1 - axis] == pytest.approx(counts)
    finally:
        window._widget.close()


@pytest.mark.parametrize("axis", [0, 1])
def test_the_wheel_zooms_a_profile_along_its_positions_only(axis):
    window = _ProfilerWindow(SpotCamera(counts_per_second=5e5))
    try:
        view = _profile_view(window, axis)
        (low, high), counts = (
            view.viewRange()[axis],
            view.viewRange()[1 - axis],
        )

        view.wheelEvent(_WheelTurn(view.mapFromView(view.viewRect().center())))

        zoomed_low, zoomed_high = view.viewRange()[axis]
        assert zoomed_high - zoomed_low < 0.9 * (high - low)
        assert view.viewRange()[1 - axis] == pytest.approx(counts)
        # The image zooms with the profile.
        assert window._image.plot.vb.viewRange()[axis] == pytest.approx(
            [zoomed_low, zoomed_high]
        )
    finally:
        window._widget.close()


def _assert_the_profiles_follow_the_image(window: _ProfilerWindow) -> None:
    """Assert that the x profile shows the image's x range, and the y profile
    its y range.
    """
    x_range, y_range = window._image.plot.vb.viewRange()
    assert window._image.profile_plot_x.vb.viewRange()[0] == pytest.approx(
        x_range
    )
    assert window._image.profile_plot_y.vb.viewRange()[1] == pytest.approx(
        y_range
    )


def test_the_profiles_share_the_images_positions_and_line_up_with_it():
    window = _shown(_ProfilerWindow(SpotCamera(counts_per_second=5e5)))
    image = window._image.plot.vb
    try:
        window._update()
        # The second view's y axis writes longer numbers, such as -55.20.
        for zoom in (
            QtCore.QRectF(-30.0, -20.0, 40.0, 35.0),
            QtCore.QRectF(-40.0, -55.3, 0.3, 0.3),
        ):
            image.setRange(rect=zoom, padding=0)
            # An axis that grows as Qt draws it resizes the plots in the next
            # round of events.
            for _ in range(2):
                QtWidgets.QApplication.processEvents()

            _assert_the_profiles_follow_the_image(window)
            # Each profile's plot spans the image's, to a pixel.
            shown = image.sceneBoundingRect()
            below = window._image.profile_plot_x.vb.sceneBoundingRect()
            beside = window._image.profile_plot_y.vb.sceneBoundingRect()
            assert (below.left(), below.right()) == pytest.approx(
                (shown.left(), shown.right()), abs=1.0
            )
            assert (beside.top(), beside.bottom()) == pytest.approx(
                (shown.top(), shown.bottom()), abs=1.0
            )
        # The image's axes give the positions, so the profiles show none.
        assert not window._image.profile_plot_x.getAxis("bottom").isVisible()
        assert not window._image.profile_plot_y.getAxis("left").isVisible()
        # Each counts axis centres its title, which grew with the power of ten.
        plots = window._image.profile_plot_x, window._image.profile_plot_y
        for name, along in (("left", 1), ("bottom", 0)):
            axis = plots[along].getAxis(name)
            title = axis.label.mapRectToScene(
                axis.label.boundingRect()
            ).center()
            centre = axis.sceneBoundingRect().center()
            assert (title.x(), title.y())[along] == pytest.approx(
                (centre.x(), centre.y())[along], abs=1.0
            )
    finally:
        window._widget.close()


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize(
    "view_all", [False, True], ids=["a_button", "view_all"]
)
def test_a_profiles_a_button_or_view_all_shows_the_whole_sensor_in_all_three(
    axis, view_all
):
    window = _shown(_ProfilerWindow(SpotCamera(counts_per_second=5e5)))
    try:
        window._update()
        window._image.plot.vb.setRange(
            rect=QtCore.QRectF(-40.0, -30.0, 30.0, 20.0), padding=0
        )
        profile = (window._image.profile_plot_x, window._image.profile_plot_y)[
            axis
        ]

        if view_all:
            profile.vb.autoRange()  # As View All in the profile's menu does.
        else:
            profile.autoBtnClicked()
        for _ in range(2):
            QtWidgets.QApplication.processEvents()
            window._update()

        _assert_the_view_fits(window)
        _assert_the_profiles_follow_the_image(window)
        assert profile.vb.autoRangeEnabled()[1 - axis]
    finally:
        window._widget.close()


def test_the_x_profile_sums_the_rows_in_view():
    # The first spot is at y = -0.6 um, and the second, 0.4 times as bright, at
    # y = 34.3 um, in column 30.
    camera = SpotCamera(counts_per_second=5e5, second_spot=0.4)
    window = _shown(_ProfilerWindow(camera))
    try:
        window._update()
        column = round(SECOND_SPOT[0])
        profile = window._image.profile_x

        # Rows round the first spot only.
        window._image.plot.vb.setRange(
            rect=QtCore.QRectF(-20.0, -20.0, 40.0, 35.0), padding=0
        )
        first_only = profile.getData()[1]
        # Rows round both spots.
        window._image.plot.vb.setRange(
            rect=QtCore.QRectF(-70.0, -20.0, 80.0, 65.0), padding=0
        )
        both = profile.getData()[1]

        assert first_only.size == both.size == SENSOR[1]
        assert abs(first_only[column]) < 0.01 * first_only.max()
        assert both[column] > 0.1 * both.max()
    finally:
        window._widget.close()


def test_the_profiles_counts_axes_name_a_power_of_ten_from_1000_counts():
    # The spot peaks at 500 counts, with a radius of 8 px. So the box's sums
    # peak at 500 * sqrt(pi / 2) * 8 counts, 5.0e3, and a row of the frame at
    # 500 counts.
    window = _ProfilerWindow(SpotCamera(counts_per_second=5e5))
    try:
        _profile_view(window, 0)
        axes = (
            window._image.profile_plot_x.getAxis("left"),
            window._image.profile_plot_y.getAxis("bottom"),
        )
        for axis, name in zip(axes, ("Sum over y", "Sum over x")):
            assert (
                f"{name} (\N{MULTIPLICATION SIGN}10\N{SUPERSCRIPT THREE} "
                f"counts)" in axis.labelString()
            )
            assert axis.autoSIPrefixScale == pytest.approx(1e-3)
            ticks = [float(label) for label in _drawn_labels(axis)]
            assert 4 <= max(ticks) < 10
        # The y profile's narrow axis spaces its ticks as if for twice the
        # range.
        (wide, _), *_ = pg.AxisItem("bottom").tickSpacing(0.0, 6e3, 120.0)
        (narrow, _), *_ = axes[1].tickSpacing(0.0, 6e3, 120.0)
        assert narrow >= 2 * wide

        window._controls.lines_button.click()
        QtWidgets.QApplication.processEvents()

        for axis, name in zip(axes, ("Row", "Column")):
            assert f"{name} (counts)" in axis.labelString()
            assert axis.autoSIPrefixScale == 1.0
        # The y profile's narrow axis labels only 0 here, so only the x
        # profile's is read.
        ticks = [float(label) for label in _drawn_labels(axes[0])]
        assert 400 <= max(ticks) <= 500
    finally:
        window._widget.close()


@pytest.mark.parametrize("follow", [True, False])
def test_follow_beam_moves_the_zoomed_view_onto_a_clicked_spot(follow):
    camera = SpotCamera(counts_per_second=5e5, second_spot=0.4)
    window = _ProfilerWindow(camera)
    window._widget.show()
    try:
        window._update()
        QtWidgets.QApplication.processEvents()
        view = window._image.plot.vb
        # A view round the second spot, at (-49.6, 34.3) um. Centred on the
        # spot, the view stays clear of the sensor's edges, so the edges don't
        # stop it.
        view.setRange(rect=QtCore.QRectF(-75.0, 15.0, 40.0, 30.0), padding=0)
        window._controls.follow.setChecked(follow)

        x, y = pixel_to_metres(SECOND_SPOT, camera.pixel_size, SENSOR)
        point = view.mapViewToScene(QtCore.QPointF(x / 1e-6, y / 1e-6))
        window._controls.track_button.click()
        window._clicked(_LeftClick(point))
        window._update()
        window._update()

        target = view.targetRect()
        assert (target.width(), target.height()) == pytest.approx((40.0, 30.0))
        centre = (target.center().x(), target.center().y())
        if follow:
            assert centre == pytest.approx((x / 1e-6, y / 1e-6), abs=0.1)
        else:
            assert centre == pytest.approx((-55.0, 30.0))
        _assert_the_profiles_follow_the_image(window)
    finally:
        window._widget.close()


def test_zooming_out_stops_at_the_whole_sensor():
    window = _shown(_ProfilerWindow(SpotCamera(counts_per_second=5e5)))
    try:
        window._update()
        view = window._image.plot.vb
        # A marker typed in past the sensor's right edge. The view stops at the
        # sensor.
        window._marker_list.markers = [_Marker("typed in", 100e-6, 0.0)]
        window._draw_markers()

        view.autoRange()  # As View All does.
        _assert_the_view_fits(window)
        view.scaleBy((3.0, 3.0))  # As the mouse wheel does.
        _assert_the_view_fits(window)
        view.setRange(rect=QtCore.QRectF(-40.0, -30.0, 30.0, 20.0), padding=0)
        view.scaleBy((50.0, 50.0))
        _assert_the_view_fits(window)
    finally:
        window._widget.close()


def test_after_the_a_button_follow_beam_leaves_the_whole_sensor_in_view():
    # The second spot, made the brighter one, is the beam.
    camera = SpotCamera(counts_per_second=5e5, second_spot=1.5)
    window = _shown(_ProfilerWindow(camera))
    try:
        window._update()
        window._image.plot.vb.setRange(
            rect=QtCore.QRectF(-40.0, -30.0, 30.0, 20.0), padding=0
        )
        window._controls.follow.setChecked(True)
        window._update()

        window._image.plot.autoBtnClicked()
        for _ in range(2):
            QtWidgets.QApplication.processEvents()
            window._update()

        x, y = pixel_to_metres(SECOND_SPOT, camera.pixel_size, SENSOR)
        beam = window._tracker.beam
        assert (beam.shift_x, beam.shift_y) == pytest.approx(
            (x, y), abs=0.1e-6
        )
        _assert_the_view_fits(window)
    finally:
        window._widget.close()


@pytest.mark.parametrize(
    "view_all", [False, True], ids=["a_button", "view_all"]
)
def test_after_the_a_button_or_view_all_a_resize_still_shows_the_whole_sensor(
    view_all,
):
    window = _shown(_ProfilerWindow(SpotCamera(counts_per_second=5e5)))
    try:
        window._update()
        view = window._image.plot.vb
        view.setRange(rect=QtCore.QRectF(-40.0, -30.0, 30.0, 20.0), padding=0)
        if view_all:
            view.autoRange()  # The view keeps this range through a resize.
        else:
            # The view fits itself after a resize.
            window._image.plot.autoBtnClicked()

        for size in ((1600, 600), (900, 900)):
            window._widget.resize(*size)
            QtWidgets.QApplication.processEvents()
            window._update()
            _assert_the_view_fits(window)
    finally:
        window._widget.close()


# --- The window's tabs, inset, markers and recordings ------------------------


def _run(
    window: _ProfilerWindow, actions: dict[float, Callable[[], None]]
) -> None:
    """Run ``window`` until it closes. Each action runs its number of seconds
    after the start.
    """
    for seconds, action in actions.items():
        QtCore.QTimer.singleShot(round(1000 * seconds), action)
    window.run()


def _shown(window: _ProfilerWindow) -> _ProfilerWindow:
    """``window``, shown and laid out, so a click lands where it is aimed."""
    window._widget.show()
    QtWidgets.QApplication.processEvents()
    return window


def _click_at(window: _ProfilerWindow, x: float, y: float) -> None:
    """Left-click the image at ``(x, y)`` in metres."""
    point = window._image.plot.vb.mapViewToScene(
        QtCore.QPointF(x / 1e-6, y / 1e-6)
    )
    window._clicked(_LeftClick(point))


def _answer_save(monkeypatch, path: Path | None) -> list[tuple]:
    """Make each save dialog choose ``path``, or cancel for None. Return the
    list that collects each dialog's arguments.
    """
    asked = []

    def ask(*args):
        asked.append(args)
        return ("" if path is None else str(path), "")

    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", ask)
    return asked


def _answer_open(monkeypatch, path: Path | None) -> list[tuple]:
    """Make each open dialog choose ``path``, or cancel for None. Return the
    list that collects each dialog's arguments.
    """
    asked = []

    def ask(*args):
        asked.append(args)
        return ("" if path is None else str(path), "")

    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", ask)
    return asked


def _answer_description(monkeypatch, text: str | None) -> list[tuple]:
    """Make the marker dialog answer ``text``, or cancel for None. Return the
    list that collects each dialog's arguments.
    """
    asked = []

    def ask(*args):
        asked.append(args)
        return ("" if text is None else text, text is not None)

    monkeypatch.setattr(QtWidgets.QInputDialog, "getText", ask)
    return asked


def test_the_exposure_and_gain_boxes_set_the_camera():
    camera = SpotCamera(gain_bounds=(0.0, 24.0))
    window = _ProfilerWindow(camera)
    try:
        assert window._controls.exposure.value() == pytest.approx(1.0)  # ms

        window._controls.exposure.setValue(5.0)
        window._controls.gain.setValue(6.0)

        assert camera.get_exposure() == pytest.approx(5e-3)
        assert camera.get_gain() == pytest.approx(6.0)
        assert window._controls.gain.isVisibleTo(window._widget)
    finally:
        window._widget.close()


def test_a_camera_whose_gain_cant_be_set_has_no_gain_row():
    window = _ProfilerWindow(SpotCamera())
    try:
        assert not window._controls.gain.isVisibleTo(window._widget)
    finally:
        window._widget.close()


# At 1 ms, the dim spot peaks at 10 % of full scale, and the bright one
# saturates.
@pytest.mark.parametrize(
    "counts_per_second", [1e5, 2e6], ids=["dim", "saturated"]
)
def test_continuous_autoexposure_brings_the_peak_to_90_percent(
    counts_per_second,
):
    camera = SpotCamera(counts_per_second=counts_per_second)
    window = _ProfilerWindow(camera)
    try:
        window._controls.continuous.setChecked(True)
        assert not window._controls.exposure.isEnabled()

        for _ in range(4):
            window._update()

        assert (
            abs(window._last_frame.frame.max() - 0.9 * FULL_SCALE)
            <= 0.05 * FULL_SCALE
        )
        assert window._controls.exposure.value() == pytest.approx(
            camera.get_exposure() / 1e-3, abs=1e-3
        )
        window._controls.continuous.setChecked(False)
        assert window._controls.exposure.isEnabled()
    finally:
        window._widget.close()


def test_stop_halts_the_updates():
    stopped = {}

    def stop() -> None:
        _click_button("Stop")
        stopped["frames"] = camera.captured_frames
        QtCore.QTimer.singleShot(300, _close)

    camera = SpotCamera(actions={3: stop})

    profile_beam(camera)

    assert camera.captured_frames == stopped["frames"]


def _camera_controls(window: _ProfilerWindow) -> tuple[QtWidgets.QWidget, ...]:
    """The controls that act on the camera, which Stop greys out when it closes
    it.
    """
    return (
        window._controls.exposure,
        window._controls.gain,
        window._controls.autoexpose_button,
        window._controls.camera_box,
        window._controls.turn,
        window._controls.flip_lr,
        window._controls.flip_ud,
        window._series_page.record,
        window._controls.load_settings_button,
    )


def test_stop_closes_the_windows_camera_and_start_opens_it_as_the_boxes_say():
    cameras: list[TurningCamera] = []

    def open_camera() -> TurningCamera:
        camera = TurningCamera(counts_per_second=5e5)
        camera.set_exposure(2e-3)
        cameras.append(camera)
        return camera

    window = _shown(_ProfilerWindow({"spot": open_camera}))
    try:
        window._controls.turn.setCurrentIndex(1)  # 90 degrees
        window._controls.exposure.setValue(1.5)  # ms
        window._marker_list.markers.append(
            _Marker("zeroth order", 50e-6, 30e-6)
        )
        window._show_markers()
        markers, beam = list(window._marker_list.markers), window._tracker.beam
        window._image.plot.vb.setRange(
            xRange=(-30, 30), yRange=(-20, 20), padding=0
        )
        QtWidgets.QApplication.processEvents()
        view = window._image.plot.vb.viewRange()
        window._timer.start(0)  # As run() does.

        window._controls.run_button.click()  # Stop

        first = cameras[0]
        assert first.closes == 1
        assert first.orientation == CameraOrientation()
        assert first.get_exposure() == pytest.approx(2e-3)
        assert not any(
            control.isEnabled() for control in _camera_controls(window)
        )

        window._controls.run_button.click()  # Start
        # No updates, so that only Start could move the view.
        window._timer.stop()
        QtWidgets.QApplication.processEvents()

        assert window.error is None
        second = cameras[1]
        assert window._cameras.camera is second
        assert second.orientation == CameraOrientation("90")
        assert second.get_exposure() == pytest.approx(1.5e-3)
        assert all(control.isEnabled() for control in _camera_controls(window))
        np.testing.assert_allclose(window._image.plot.vb.viewRange(), view)
        assert window._tracker.beam is beam
        assert window._marker_list.markers == markers
    finally:
        window._widget.close()
        # As run() does, so the camera turns back before its region is put
        # back.
        window._cameras.closing.close()


def test_a_camera_failing_to_open_on_start_gives_a_warning_and_stays_stopped(
    monkeypatch,
):
    opened = []

    def open_camera() -> SpotCamera:
        opened.append(None)
        if len(opened) == 2:
            raise CameraFailure("Camera 14942 is in use.")
        return SpotCamera()

    warnings = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        lambda *args: warnings.append(args[2]),
    )
    window = _ProfilerWindow({"spot": open_camera})
    try:
        window._timer.start(0)  # As run() does.
        window._controls.run_button.click()  # Stop

        # Start, while the camera is in use.
        window._controls.run_button.click()

        assert window.error is None
        assert warnings == ["spot failed to open: Camera 14942 is in use."]
        assert not window._timer.isActive()
        assert window._controls.run_button.text() == "Start"
        assert not any(
            control.isEnabled() for control in _camera_controls(window)
        )

        window._controls.run_button.click()  # Start, once the camera is free.

        assert window._timer.isActive()
        assert window._controls.run_button.text() == "Stop"
        assert window._controls.exposure.isEnabled()
    finally:
        window._widget.close()


def test_stop_leaves_a_camera_passed_in_open():
    camera = SpotCamera()
    window = _ProfilerWindow(camera)
    try:
        window._timer.start(0)  # As run() does.

        window._controls.run_button.click()  # Stop

        assert camera.closes == 0
        assert window._controls.exposure.isEnabled()
        window._controls.run_button.click()  # Start
        assert window._cameras.camera is camera
        assert window._timer.isActive()
    finally:
        window._widget.close()


def test_after_stop_the_profile_lines_cross_where_clicked_on_a_turned_frame():
    # Stop turns the camera back to how it opened, 160 px wide, while the frame
    # shown stays turned, 120 px wide.
    window = _shown(
        _ProfilerWindow({"spot": lambda: TurningCamera(counts_per_second=5e5)})
    )
    try:
        window._controls.turn.setCurrentIndex(1)  # 90 degrees
        # The view takes in the turned sensor, so that the click lands on it.
        QtWidgets.QApplication.processEvents()
        beam = window._tracker.beam
        window._controls.lines_button.click()
        window._timer.start(0)  # As run() does.
        window._controls.run_button.click()  # Stop

        _click_at(window, beam.shift_x + 10e-6, beam.shift_y + 5e-6)

        # rot90 takes the spot at (80.3, 60.6) to (60.6, 160 - 1 - 80.3) =
        # (60.6, 78.7). 10 um right and 5 um up of it lies the pixel (70.6,
        # 73.7).
        assert window._image.cross == (71, 74)
    finally:
        window._widget.close()


class _GlowingCamera(SpotCamera):
    """A :class:`SpotCamera` with pixels that each read 20 counts more, so its
    frames have a background of 20 counts.
    """

    def render_sensor_frame(self) -> np.ndarray:
        return super().render_sensor_frame() + 20


def _capture_to(
    window: _ProfilerWindow, path: Path, monkeypatch
) -> list[tuple]:
    """Press Capture image, and choose ``path`` in the save dialog. Return the
    list that holds the dialog's arguments.
    """
    asked = _answer_save(monkeypatch, path)
    window._capture()
    return asked


def _read_capture(path: Path) -> tuple[BeamCapture, np.ndarray]:
    """Return the record and the frame of the capture at ``path``."""
    with CaptureStore.open(path) as store:
        assert len(store) == 1
        return store.record(), store.read(0)["camera_image"]


def test_capture_saves_the_frame_its_fit_and_a_picture_of_the_window(
    tmp_path, monkeypatch
):
    window = _ProfilerWindow(_GlowingCamera(counts_per_second=5e5))
    try:
        before = datetime.now()
        window._update()
        after = datetime.now()
        # Windows' clock ticks every 15.6 ms. After the next tick, a time read
        # at the capture lies after the frame's.
        while datetime.now() <= after:
            time.sleep(0.001)

        asked = _capture_to(window, tmp_path / "spot.asdf", monkeypatch)

        capture, frame = _read_capture(tmp_path / "spot.asdf")
        assert isinstance(capture, BeamCapture)
        assert frame.dtype == np.float32
        np.testing.assert_array_equal(
            frame, window._last_frame.frame.astype(np.float32)
        )
        assert capture.fit == "Gaussian"
        assert capture.values["centre_x"] == pytest.approx(
            window._tracker.beam.shift_x
        )
        numbers = window._last_frame.analysis.numbers
        assert capture.values == pytest.approx(
            {key: value for key, (value, _) in numbers.items()}
        )
        assert capture.errors == pytest.approx(
            {key: error for key, (_, error) in numbers.items()}, nan_ok=True
        )
        assert capture.box == window._tracker.box
        assert capture.background == 20.0
        assert before <= capture.time <= after
        assert (capture.camera_data.exposure, capture.camera_data.gain) == (
            1e-3,
            0.0,
        )
        assert (tmp_path / "spot.png").stat().st_size > 0
        # The dialog offered a name with the date and time.
        offered = Path(asked[0][2])
        assert offered.name.startswith("beam_") and offered.suffix == ".asdf"

        _answer_save(monkeypatch, None)
        window._capture()

        assert sorted(path.name for path in tmp_path.iterdir()) == [
            "spot.asdf",
            "spot.png",
        ]
    finally:
        window._widget.close()


def _answer_replace(monkeypatch, replace: bool) -> list[str]:
    """Make each question whether to replace a file answer Yes if ``replace``
    is True, and No otherwise. Return the list that collects each question's
    text.
    """
    asked = []
    buttons = QtWidgets.QMessageBox.StandardButton

    def ask(*args):
        asked.append(args[2])
        return buttons.Yes if replace else buttons.No

    monkeypatch.setattr(QtWidgets.QMessageBox, "question", ask)
    return asked


@pytest.mark.parametrize("replace", [True, False], ids=["replace", "keep"])
def test_a_name_without_its_suffix_asks_before_replacing_a_file(
    tmp_path, monkeypatch, replace
):
    path = tmp_path / "markers.json"
    path.write_text("An earlier file", encoding="utf-8")
    questions = _answer_replace(monkeypatch, replace)
    window = _ProfilerWindow(SpotCamera())
    try:
        window._marker_list.markers = [_Marker("zeroth order", 50e-6, 30e-6)]
        _answer_save(monkeypatch, tmp_path / "markers")

        window._save_markers()

        assert questions == ["markers.json already exists. Replace it?"]
        replaced = path.read_text(encoding="utf-8") != "An earlier file"
        assert replaced == replace
    finally:
        window._widget.close()


def test_a_new_capture_asks_before_replacing_a_picture_of_its_name(
    tmp_path, monkeypatch
):
    picture = tmp_path / "spot.png"
    picture.write_bytes(b"An earlier picture")
    window = _ProfilerWindow(SpotCamera(counts_per_second=5e5))
    try:
        window._update()

        questions = _answer_replace(monkeypatch, False)
        _capture_to(window, tmp_path / "spot.asdf", monkeypatch)

        assert questions == ["spot.png already exists. Replace it?"]
        assert picture.read_bytes() == b"An earlier picture"
        assert not (tmp_path / "spot.asdf").exists()

        _answer_replace(monkeypatch, True)
        _capture_to(window, tmp_path / "spot.asdf", monkeypatch)

        assert picture.read_bytes() != b"An earlier picture"
        assert (tmp_path / "spot.asdf").exists()

        # Replacing the capture replaces its picture without a second question.
        questions = _answer_replace(monkeypatch, False)
        _capture_to(window, tmp_path / "spot.asdf", monkeypatch)

        assert questions == []
    finally:
        window._widget.close()


def test_a_capture_keeps_the_windows_settings(tmp_path, monkeypatch):
    window = _ProfilerWindow(
        {"spot": lambda: TurningCamera(counts_per_second=5e5)}
    )
    try:
        # Each turn or flip shows a frame of the turned sensor, 160 x 120 px.
        window._controls.turn.setCurrentIndex(1)  # 90 degrees
        window._controls.flip_lr.setChecked(True)
        window._controls.fits.setCurrentText("Top hat")
        window._controls.rms_width.setValue(20.0)  # um
        window._controls.colormaps.setCurrentText("magma")
        window._controls.log_levels.setChecked(True)
        window._controls.diameters.setChecked(True)
        window._controls.ellipse_shown.setChecked(False)
        window._controls.follow.setChecked(True)
        window._controls.averaging.setValue(3)
        window._controls.peak_fraction.setValue(20)  # % of full scale
        window._controls.box_radii.setValue(5.0)
        window._controls.set_fraction.setValue(60)  # % of full scale
        placed = datetime(2026, 12, 18, 14, 30, 5)
        window._marker_list.markers.extend(
            [
                _Marker("zeroth order", 50e-6, 30e-6, time=placed),
                _Marker("ghost", -20e-6, 40e-6, shown=False),
            ]
        )
        window._show_markers()
        window._markers_tab.offset_from.setCurrentIndex(2)  # ghost
        window._markers_tab.markers_shown.setChecked(False)
        window._update()
        # The lines cross at the beam's centre.
        window._controls.lines_button.click()

        _capture_to(window, tmp_path / "spot.asdf", monkeypatch)

        capture, _ = _read_capture(tmp_path / "spot.asdf")
        settings = {
            name: getattr(capture, name)
            for name in (
                "fit",
                "camera",
                "frames_averaged",
                "continuous_autoexposure",
                "autoexpose_fraction",
                "turn",
                "peak_fraction",
                "box_radii",
                "fit_beam",
                "diameters",
                "residual",
                "ellipse_shown",
                "colormap",
                "auto_colour_range",
                "log_colours",
                "follow_beam",
                "markers",
                "markers_shown",
                "offset_from",
            )
        }
        assert settings == {
            "fit": "Top hat",
            "camera": "spot",
            "frames_averaged": 3,
            "continuous_autoexposure": False,
            "autoexpose_fraction": 0.6,
            "turn": CameraOrientation("90", fliplr=True),
            "peak_fraction": 0.2,
            "box_radii": 5.0,
            "fit_beam": True,
            "diameters": True,
            "residual": False,
            "ellipse_shown": False,
            "colormap": "magma",
            "auto_colour_range": False,
            "log_colours": True,
            "follow_beam": True,
            "markers": [
                {
                    "description": "zeroth order",
                    "x": 50e-6,
                    "y": 30e-6,
                    "shown": True,
                    "time": placed,
                },
                {
                    "description": "ghost",
                    "x": -20e-6,
                    "y": 40e-6,
                    "shown": False,
                    "time": None,
                },
            ],
            "markers_shown": False,
            "offset_from": 1,
        }
        camera_data = capture.camera_data
        assert (camera_data.pixel_size, camera_data.resolution) == (
            (1e-6, 1e-6),
            (160, 120),
        )
        assert camera_data.adu_levels == FULL_SCALE + 1
        assert capture.rms_width == pytest.approx(20e-6)
        # The lines cross at the pixel nearest the beam's centre, 1 um wide.
        beam = window._tracker.beam
        assert capture.profile_lines == pytest.approx(
            (beam.shift_x, beam.shift_y), abs=0.5e-6
        )
    finally:
        window._widget.close()
        # As run() does, so the camera turns back before its region is put
        # back.
        window._cameras.closing.close()


def test_a_capture_after_stop_keeps_the_frozen_frame_and_its_exposure(
    tmp_path, monkeypatch
):
    def open_camera() -> TurningCamera:
        camera = TurningCamera(counts_per_second=5e5)
        camera.set_exposure(2e-3)
        return camera

    window = _shown(_ProfilerWindow({"spot": open_camera}))
    try:
        # 90 degrees, so the frames are 160 x 120 px.
        window._controls.turn.setCurrentIndex(1)
        window._controls.exposure.setValue(1.5)  # ms
        window._update()
        window._image.plot.vb.setRange(
            xRange=(-30, 30), yRange=(-20, 20), padding=0
        )
        QtWidgets.QApplication.processEvents()
        frame, view = window._last_frame.frame, window._image.view_region()
        window._timer.start(0)  # As run() does.
        # Stop turns the camera back to 120 x 160 px and puts its 2 ms back.
        window._controls.run_button.click()

        _capture_to(window, tmp_path / "stopped.asdf", monkeypatch)

        capture, stored = _read_capture(tmp_path / "stopped.asdf")
        assert window._cameras.camera.get_exposure() == pytest.approx(2e-3)
        np.testing.assert_array_equal(stored, frame.astype(np.float32))
        assert capture.camera_data.exposure == pytest.approx(1.5e-3)
        assert capture.camera_data.resolution == (160, 120)
        # The view lies in the frozen frame's pixels, as it did before Stop.
        assert capture.view == view
        assert view.height < 160 and view.width < 120
    finally:
        window._widget.close()
        window._cameras.closing.close()


def test_with_continuous_autoexposure_a_capture_keeps_the_frames_exposure(
    tmp_path, monkeypatch
):
    # At 1 ms and 6 dB, the spot peaks at 400 counts. After the frame,
    # continuous autoexposure multiplies the equivalent exposure by about 2.3,
    # to bring the peak to 921 counts. It sets 4.6 ms at 0 dB.
    camera = SpotCamera(counts_per_second=2e5, gain_bounds=(0.0, 24.0))
    window = _ProfilerWindow(camera)
    try:
        window._set_gain(6.0)
        window._controls.continuous.setChecked(True)
        window._update()

        _capture_to(window, tmp_path / "spot.asdf", monkeypatch)

        capture, _ = _read_capture(tmp_path / "spot.asdf")
        assert (camera.get_exposure(), camera.get_gain()) == pytest.approx(
            (4.6e-3, 0.0), abs=0.1e-3
        )
        camera_data = capture.camera_data
        assert (camera_data.exposure, camera_data.gain) == pytest.approx(
            (1e-3, 6.0)
        )
        assert capture.continuous_autoexposure
    finally:
        window._widget.close()


def test_with_fit_beam_unticked_a_capture_holds_nan_for_each_number(
    tmp_path, monkeypatch
):
    window = _ProfilerWindow(SpotCamera(counts_per_second=5e5))
    try:
        window._controls.fit_beam.setChecked(False)
        window._update()

        _capture_to(window, tmp_path / "spot.asdf", monkeypatch)

        capture, _ = _read_capture(tmp_path / "spot.asdf")
        assert not capture.fit_beam
        # The file keeps the keys in its own order.
        assert set(capture.values) == set(_FIT_KEYS["Gaussian"])
        assert all(math.isnan(value) for value in capture.values.values())
        assert all(math.isnan(error) for error in capture.errors.values())
        assert capture.box == ROI(0, 0, *SENSOR)
    finally:
        window._widget.close()


def test_the_inset_outlines_the_view_and_marks_the_fits_centre():
    window = _shown(_ProfilerWindow(SpotCamera(counts_per_second=5e5)))
    try:
        window._update()
        # The view takes the first frame's range once Qt draws.
        QtWidgets.QApplication.processEvents()
        x, y = window._image.inset_view.getData()
        # Zoomed out, the image shows the whole sensor, 160 x 120 um.
        assert (x.max() - x.min(), y.max() - y.min()) == pytest.approx(
            (160.0, 120.0)
        )

        zoom = QtCore.QRectF(-15.0, -10.0, 30.0, 20.0)  # um
        window._image.plot.vb.setRange(rect=zoom, padding=0)
        window._update()

        x, y = window._image.inset_view.getData()
        outline = QtCore.QRectF(
            x.min(), y.min(), x.max() - x.min(), y.max() - y.min()
        )
        assert outline.contains(zoom)
        assert x.max() - x.min() < 60.0
        centre_x, centre_y = window._image.inset_centre.getData()
        beam = window._tracker.beam
        assert (centre_x[0], centre_y[0]) == pytest.approx(
            (beam.shift_x / 1e-6, beam.shift_y / 1e-6)
        )
        assert window._image.inset_image.image.shape == SENSOR
        assert not any(window._image.inset.state["mouseEnabled"])
    finally:
        window._widget.close()


def test_the_fits_box_shows_for_2_s_after_a_change_of_the_gaussian_box():
    window = _ProfilerWindow(SpotCamera(counts_per_second=5e5))
    try:
        window._update()
        boxes = window._image.outline, window._image.inset_box
        # Each update sets the box's corners, on the image and in the inset.
        assert all(len(box.getData()[0]) == 5 for box in boxes)
        assert not any(box.isVisible() for box in boxes)

        window._controls.box_radii.setValue(5.0)

        assert all(box.isVisible() for box in boxes)
        timer = window._image.box_timer
        assert timer.isActive()
        assert (timer.isSingleShot(), timer.interval()) == (True, 2000)

        timer.timeout.emit()  # As the timer does 2 s after the change.

        assert not any(box.isVisible() for box in boxes)
    finally:
        window._widget.close()


def test_the_profile_lines_show_the_frames_row_and_column_where_clicked():
    camera = SpotCamera(counts_per_second=5e5)
    window = _shown(_ProfilerWindow(camera))
    try:
        window._update()
        QtWidgets.QApplication.processEvents()
        zoom = QtCore.QRectF(-40.0, -20.0, 80.0, 60.0)  # um
        window._image.plot.vb.setRange(rect=zoom, padding=0)
        shown = window._image.plot.vb.viewRect()
        window._controls.lines_button.click()

        # The lines first cross at the pixel nearest the spot's centre, (80.3,
        # 60.6).
        assert window._image.cross == (80, 61)
        assert (
            window._image.line_x.isVisible()
            and window._image.line_y.isVisible()
        )

        x, y = pixel_to_metres((50, 30), camera.pixel_size, SENSOR)
        _click_at(window, x, y)
        window._update()
        QtWidgets.QApplication.processEvents()

        # The image keeps its view, and the x profile follows it, not the
        # sensor's 160 um.
        view = window._image.plot.vb.viewRect()
        assert (view.left(), view.right()) == pytest.approx(
            (shown.left(), shown.right())
        )
        left, right = window._image.profile_plot_x.vb.viewRange()[0]
        assert right - left < 120.0
        assert window._image.cross == (50, 30)
        assert window._image.line_y.value() == pytest.approx(x / 1e-6)
        assert window._image.line_x.value() == pytest.approx(y / 1e-6)
        np.testing.assert_array_equal(
            window._image.profile_x.getData()[1], window._last_frame.frame[30]
        )
        np.testing.assert_array_equal(
            window._image.profile_y.getData()[0],
            window._last_frame.frame[:, 50],
        )
        assert window._image.fitted_x.getData()[0] is None
        # The click moved the lines only: the window still tracks the spot.
        assert window._tracker.beam.shift_x == pytest.approx(
            0.3e-6, abs=0.1e-6
        )

        window._controls.lines_button.click()
        window._update()

        # The x profile sums the rows in view again, at every column of the
        # sensor.
        assert not window._image.line_x.isVisible()
        _, (bottom, top) = window._image.plot.vb.viewRange()
        in_view = (window._image.sensor_y >= bottom) & (
            window._image.sensor_y <= top
        )
        signal = (
            window._last_frame.frame[in_view]
            - window._last_frame.analysis.background
        )
        np.testing.assert_allclose(
            window._image.profile_x.getData()[1], signal.sum(0), atol=1e-6
        )
        assert len(window._image.fitted_x.getData()[0]) > 0
        assert (
            window._image.profile_plot_x.vb.state["mouseMode"]
            == pg.ViewBox.RectMode
        )
    finally:
        window._widget.close()


def test_a_click_adds_a_marker_with_the_typed_description(monkeypatch):
    camera = SpotCamera(counts_per_second=5e5)
    window = _shown(_ProfilerWindow(camera))
    try:
        window._update()
        QtWidgets.QApplication.processEvents()
        asked = _answer_description(monkeypatch, "zeroth order")
        window._controls.marker_button.click()
        x, y = pixel_to_metres(SECOND_SPOT, camera.pixel_size, SENSOR)
        before = datetime.now().replace(microsecond=0)

        _click_at(window, x, y)

        after = datetime.now()
        assert not window._controls.marker_button.isChecked()
        (marker,) = window._marker_list.markers
        assert marker.description == "zeroth order"
        assert (marker.x, marker.y) == pytest.approx((x, y), abs=1e-9)
        # The marker keeps the time of the click, to the second.
        assert before <= marker.time <= after
        assert marker.time.microsecond == 0
        assert asked[0][-1] == "Beam 1"
        table = window._markers_tab.marker_table
        assert table.item(0, 0).text() == "zeroth order"
        cell = table.item(0, 3)
        assert cell.text() == f"{marker.time:%H:%M:%S}"
        assert cell.toolTip() == f"{marker.time:%Y-%m-%d %H:%M:%S}"
        assert not cell.flags() & QtCore.Qt.ItemFlag.ItemIsEditable
        for crosses in (
            window._image.marker_crosses,
            window._image.inset_markers,
        ):
            assert crosses.getData()[0] == pytest.approx([x / 1e-6])
        assert [
            label.toPlainText() for label in window._image.marker_labels
        ] == ["zeroth order"]
        assert len(window._image.inset_labels) == 1
    finally:
        window._widget.close()


def test_the_dialog_offers_the_first_beam_n_that_no_marker_holds(monkeypatch):
    window = _ProfilerWindow(SpotCamera())
    try:
        window._marker_list.markers = [
            _Marker(f"Beam {n}", 0.0, 0.0) for n in (1, 2, 3)
        ]
        window._show_markers()
        asked = _answer_description(monkeypatch, None)

        window._add_marker(0.0, 0.0)
        window._markers_tab.marker_table.selectRow(0)
        window._remove_markers()
        window._add_marker(0.0, 0.0)
        window._markers_tab.marker_table.item(0, 0).setText("Beam 1")
        window._add_marker(0.0, 0.0)

        # Beam 1, 2 and 3, then Beam 2 and 3, then Beam 1 and 3.
        assert [args[-1] for args in asked] == ["Beam 4", "Beam 1", "Beam 2"]
    finally:
        window._widget.close()


def test_a_click_does_nothing_until_track_spot_arms_it_for_one_click(
    monkeypatch,
):
    camera = SpotCamera(counts_per_second=5e5, second_spot=0.4)
    window = _shown(_ProfilerWindow(camera))
    try:
        window._update()
        QtWidgets.QApplication.processEvents()
        asked = _answer_description(monkeypatch, "never")
        dimmer = pixel_to_metres(SECOND_SPOT, camera.pixel_size, SENSOR)

        _click_at(window, *dimmer)
        window._update()

        # With no button pressed, the window still tracks the brighter spot, at
        # (0.3, -0.6) um, and asks for no marker.
        assert window._tracker.beam.shift_x == pytest.approx(
            0.3e-6, abs=0.1e-6
        )
        assert (window._marker_list.markers, asked) == ([], [])

        window._controls.track_button.click()
        _click_at(window, *dimmer)
        window._update()
        window._update()

        assert not window._controls.track_button.isChecked()
        assert window._tracker.beam.shift_x == pytest.approx(
            dimmer[0], abs=0.1e-6
        )

        # Track spot armed one click only.
        _click_at(window, 0.3e-6, -0.6e-6)
        window._update()

        assert window._tracker.beam.shift_x == pytest.approx(
            dimmer[0], abs=0.1e-6
        )
    finally:
        window._widget.close()


def test_an_armed_button_takes_one_click_from_the_profile_lines():
    camera = SpotCamera(counts_per_second=5e5, second_spot=0.4)
    window = _shown(_ProfilerWindow(camera))
    try:
        window._update()
        QtWidgets.QApplication.processEvents()
        window._controls.lines_button.click()
        window._controls.track_button.click()
        window._controls.marker_button.click()

        # Add marker... released Track spot. Profile lines stays pressed.
        assert not window._controls.track_button.isChecked()
        assert window._controls.lines_button.isChecked()

        window._controls.track_button.click()

        assert not window._controls.marker_button.isChecked()

        dimmer = pixel_to_metres(SECOND_SPOT, camera.pixel_size, SENSOR)
        _click_at(window, *dimmer)
        window._update()
        window._update()

        # Track spot took the click. The lines stay where they first crossed,
        # at the pixel nearest the brighter spot's centre.
        assert window._tracker.beam.shift_x == pytest.approx(
            dimmer[0], abs=0.1e-6
        )
        assert window._image.cross == (80, 61)

        # The next click moves the lines, to the pixel nearest (30.4, 25.7).
        _click_at(window, *dimmer)

        assert window._image.cross == (30, 26)
        assert window._controls.lines_button.isChecked()
    finally:
        window._widget.close()


@pytest.mark.parametrize("answer", ["beam", None], ids=["typed", "cancelled"])
def test_mark_beam_adds_a_marker_at_the_fits_centre(monkeypatch, answer):
    window = _ProfilerWindow(SpotCamera(counts_per_second=5e5))
    try:
        window._update()
        _answer_description(monkeypatch, answer)

        window._markers_tab.mark_beam.click()

        if answer is None:
            assert window._marker_list.markers == []
        else:
            beam = window._tracker.beam
            (marker,) = window._marker_list.markers
            assert marker.time is not None
            assert marker == _Marker(
                "beam", beam.shift_x, beam.shift_y, time=marker.time
            )
    finally:
        window._widget.close()


def test_without_a_beam_mark_beam_is_greyed_out():
    window = _ProfilerWindow(SpotCamera(counts_per_second=1e4))
    try:
        window._update()

        assert not window._markers_tab.mark_beam.isEnabled()
    finally:
        window._widget.close()


def test_saved_markers_load_back(tmp_path, monkeypatch):
    path = tmp_path / "markers.json"
    placed = datetime(2026, 12, 18, 14, 30, 5)
    markers = [
        _Marker("zeroth order", 50e-6, 30e-6, time=placed),
        _Marker("2", -184e-6, 186.5e-6, shown=False),
    ]
    window = _ProfilerWindow(SpotCamera())
    try:
        window._marker_list.markers = list(markers)
        window._show_markers()
        _answer_save(monkeypatch, path)
        window._save_markers()
        window._marker_list.markers = []
        window._show_markers()
        _answer_open(monkeypatch, path)

        window._load_markers()

        loaded = window._marker_list.markers
        assert [
            (m.description, m.x, m.y, m.shown, m.time) for m in loaded
        ] == [
            (
                m.description,
                pytest.approx(m.x),
                pytest.approx(m.y),
                m.shown,
                m.time,
            )
            for m in markers
        ]
        saved = json.loads(path.read_text(encoding="utf-8"))["markers"]
        assert saved[0] == {
            "description": "zeroth order",
            "x_micrometres": pytest.approx(50.0),
            "y_micrometres": pytest.approx(30.0),
            "shown": True,
            "time": "2026-12-18T14:30:05",
        }
        assert saved[1]["shown"] is False
        assert saved[1]["time"] is None
        table = window._markers_tab.marker_table
        assert table.rowCount() == 2
        assert table.item(1, 0).checkState() == _UNTICKED
        assert [table.item(row, 3).text() for row in range(2)] == [
            "14:30:05",
            "",
        ]
        assert _drawn_markers(window) == ["zeroth order"]
    finally:
        window._widget.close()


def test_a_marker_without_shown_or_time_loads_ticked_and_without_a_time(
    tmp_path, monkeypatch
):
    path = tmp_path / "markers.json"
    entry = {
        "description": "zeroth order",
        "x_micrometres": 50.0,
        "y_micrometres": 30.0,
    }
    path.write_text(json.dumps({"markers": [entry]}), encoding="utf-8")
    warnings = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        lambda *args: warnings.append(args[2]),
    )
    window = _ProfilerWindow(SpotCamera())
    try:
        _answer_open(monkeypatch, path)

        window._load_markers()

        assert warnings == []
        (marker,) = window._marker_list.markers
        assert (marker.description, marker.shown) == ("zeroth order", True)
        assert (marker.x, marker.y) == pytest.approx((50e-6, 30e-6))
        assert marker.time is None
        assert (
            window._markers_tab.marker_table.item(0, 0).checkState() == _TICKED
        )
        assert window._markers_tab.marker_table.item(0, 3).text() == ""
        assert _drawn_markers(window) == ["zeroth order"]
    finally:
        window._widget.close()


def test_a_marker_time_that_cant_be_read_gives_a_warning_and_keeps_the_markers(
    tmp_path, monkeypatch
):
    path = tmp_path / "markers.json"
    entry = {
        "description": "zeroth order",
        "x_micrometres": 50.0,
        "y_micrometres": 30.0,
        "time": "yesterday",
    }
    path.write_text(json.dumps({"markers": [entry]}), encoding="utf-8")
    warnings = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        lambda *args: warnings.append(args[2]),
    )
    window = _ProfilerWindow(SpotCamera())
    try:
        kept = [_Marker("first order", -184e-6, 186e-6)]
        window._marker_list.markers = list(kept)
        window._show_markers()
        _answer_open(monkeypatch, path)

        window._load_markers()

        (warning,) = warnings
        assert warning.startswith("markers.json holds no markers: ")
        assert "yesterday" in warning
        assert window._marker_list.markers == kept
    finally:
        window._widget.close()


@pytest.mark.parametrize(
    ("entries", "problem"),
    [
        ('["Beam 1"]', "a marker isn't a JSON object"),
        ("[null]", "a marker isn't a JSON object"),
        (
            '[{"description": "far", "x_micrometres": Infinity, '
            '"y_micrometres": 0}]',
            "a marker's position isn't finite",
        ),
        (
            '[{"description": "far", "x_micrometres": 1'
            + 309 * "0"
            + ', "y_micrometres": 0}]',
            "int too large to convert to float",
        ),
    ],
    ids=["text", "null", "infinite", "309 digits"],
)
def test_a_bad_markers_file_gives_a_warning_and_keeps_the_markers(
    tmp_path, monkeypatch, entries, problem
):
    path = tmp_path / "markers.json"
    path.write_text(f'{{"markers": {entries}}}', encoding="utf-8")
    warnings = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        lambda *args: warnings.append(args[2]),
    )
    window = _ProfilerWindow(SpotCamera())
    try:
        kept = [_Marker("first order", -184e-6, 186e-6)]
        window._marker_list.markers = list(kept)
        _answer_open(monkeypatch, path)

        window._load_markers()

        assert window.error is None
        assert warnings == [f"markers.json holds no markers: {problem}"]
        assert window._marker_list.markers == kept
    finally:
        window._widget.close()


def test_markers_save_as_on_the_unturned_image_and_load_onto_the_turned_one(
    tmp_path, monkeypatch
):
    path = tmp_path / "markers.json"
    camera = TurningCamera(counts_per_second=5e5)
    window = _ProfilerWindow(camera)
    try:
        x, y = pixel_to_metres((100.0, 70.0), camera.pixel_size, SENSOR)
        window._marker_list.markers = [_Marker("spot", x, y)]
        window._controls.turn.setCurrentIndex(1)  # 90 degrees
        # rot90 takes the pixel at (column, row) to (row, width - 1 - column).
        turned = pixel_to_metres(
            (70.0, SENSOR[1] - 1 - 100.0), camera.pixel_size, SENSOR[::-1]
        )
        (marker,) = window._marker_list.markers
        assert (marker.x, marker.y) == pytest.approx(turned)
        _answer_save(monkeypatch, path)

        window._save_markers()
        window._marker_list.markers = []
        _answer_open(monkeypatch, path)
        window._load_markers()

        (saved,) = json.loads(path.read_text(encoding="utf-8"))["markers"]
        assert (
            saved["x_micrometres"],
            saved["y_micrometres"],
        ) == pytest.approx((x / 1e-6, y / 1e-6))
        (loaded,) = window._marker_list.markers
        assert (loaded.x, loaded.y) == pytest.approx(turned)
    finally:
        window._widget.close()
        # As run() does, so the camera turns back before its region is put
        # back.
        window._cameras.closing.close()


def _drawn_markers(window: _ProfilerWindow) -> list[str]:
    """The descriptions of the markers that the image draws. The inset must
    draw the same markers, and each label needs its cross.
    """
    descriptions = [
        label.toPlainText() for label in window._image.marker_labels
    ]
    assert [
        label.toPlainText() for label in window._image.inset_labels
    ] == descriptions
    for crosses in (window._image.marker_crosses, window._image.inset_markers):
        assert crosses.getData()[0].size == len(descriptions)
    return descriptions


def test_each_markers_box_shows_or_hides_it_and_show_markers_hides_them_all():
    window = _ProfilerWindow(SpotCamera())
    try:
        window._marker_list.markers = [
            _Marker("zeroth order", 50e-6, 30e-6),
            _Marker("first order", -184e-6, 186e-6),
        ]
        window._show_markers()
        box = window._markers_tab.marker_table.item(0, 0)
        assert box.checkState() == _TICKED

        box.setCheckState(_UNTICKED)

        assert not window._marker_list.markers[0].shown
        assert _drawn_markers(window) == ["first order"]
        assert window._image.marker_crosses.getData()[0] == pytest.approx(
            [-184.0]
        )
        # A renamed marker keeps its box.
        box.setText("zeroth")
        renamed = window._marker_list.markers[0]
        assert renamed == _Marker("zeroth", 50e-6, 30e-6, shown=False)

        # Unticked, Show markers hides every marker, and leaves their boxes
        # alone.
        window._markers_tab.markers_shown.setChecked(False)
        assert _drawn_markers(window) == []
        window._markers_tab.markers_shown.setChecked(True)
        assert _drawn_markers(window) == ["first order"]
        assert box.checkState() == _UNTICKED

        box.setCheckState(_TICKED)
        assert _drawn_markers(window) == ["zeroth", "first order"]
    finally:
        window._widget.close()


def _pixels(image: QtGui.QImage) -> np.ndarray:
    """``image``'s colours as floats, indexed by row, then column, then
    channel.
    """
    image = image.convertToFormat(QtGui.QImage.Format.Format_RGB32)
    return pg.imageToArray(image, copy=True, transpose=False)[:, :, :3].astype(
        float
    )


def _inside_of_box(checkbox: QtWidgets.QCheckBox) -> np.ndarray:
    """The pixels inside ``checkbox``'s box, 3 device pixels in from its
    edge.
    """
    option = QtWidgets.QStyleOptionButton()
    checkbox.initStyleOption(option)
    box = checkbox.style().subElementRect(
        QtWidgets.QStyle.SubElement.SE_CheckBoxIndicator, option, checkbox
    )
    image = checkbox.grab().toImage()
    ratio = image.devicePixelRatio()
    top, left = round(box.top() * ratio), round(box.left() * ratio)
    bottom, right = (
        round((box.bottom() + 1) * ratio),
        round((box.right() + 1) * ratio),
    )
    return _pixels(image)[top + 3 : bottom - 3, left + 3 : right - 3]


def _best_difference(area: np.ndarray, patch: np.ndarray) -> float:
    """The mean difference, of 255, between ``patch`` and the part of ``area``
    that it matches best.
    """
    height, width = patch.shape[:2]
    return min(
        np.abs(area[y : y + height, x : x + width] - patch).mean()
        for y in range(area.shape[0] - height + 1)
        for x in range(area.shape[1] - width + 1)
    )


def test_the_markers_boxes_look_like_the_show_markers_box():
    graphite = QtGui.QColor(110, 110, 115)
    with _dark_look():
        window = _shown(_ProfilerWindow(SpotCamera()))
        try:
            window._marker_list.markers = [
                _Marker("zeroth order", 50e-6, 30e-6),
                _Marker("ghost", 150e-6, 200e-6, shown=False),
                _Marker("first order", -184e-6, 186e-6),
                _Marker("reference", -100e-6, -50e-6, shown=False),
            ]
            window._show_markers()
            table = window._markers_tab.marker_table
            tabs = window._widget.findChild(QtWidgets.QTabWidget, "panel_tabs")
            tabs.setCurrentWidget(table.parentWidget())
            # The last two rows are selected, so they are graphite.
            rows = QtWidgets.QTableWidgetSelectionRange(2, 0, 3, 2)
            table.setRangeSelected(rows, True)
            QtWidgets.QApplication.processEvents()
            # The inside of the Show markers box, ticked and unticked.
            insides = {}
            for ticked in (True, False):
                window._markers_tab.markers_shown.setChecked(ticked)
                insides[ticked] = _inside_of_box(
                    window._markers_tab.markers_shown
                )

            # The grab counts device pixels. A marker's box is in the left end
            # of its description's cell, 30 px wide.
            image = table.viewport().grab().toImage()
            ratio = image.devicePixelRatio()
            pixels = _pixels(image)
            for row, marker in enumerate(window._marker_list.markers):
                cell = table.visualRect(table.model().index(row, 0))
                top, left = (
                    round(cell.top() * ratio),
                    round(cell.left() * ratio),
                )
                bottom = round((cell.bottom() + 1) * ratio)
                end = pixels[top:bottom, left : left + round(30 * ratio)]
                assert (image.pixelColor(left + 1, top + 1) == graphite) == (
                    row >= 2
                )
                assert _best_difference(end, insides[marker.shown]) < 5
                assert _best_difference(end, insides[not marker.shown]) > 5
        finally:
            window._widget.close()


def test_an_edited_cell_renames_or_moves_its_marker():
    window = _ProfilerWindow(SpotCamera())
    try:
        placed = datetime(2026, 12, 18, 14, 30, 5)
        window._marker_list.markers = [_Marker("1", 10e-6, 20e-6, time=placed)]
        window._show_markers()
        table = window._markers_tab.marker_table

        table.item(0, 0).setText("spot")
        table.item(0, 1).setText("12.5")
        table.item(0, 2).setText("not a number")

        marker = window._marker_list.markers[0]
        assert marker.description == "spot"
        assert (marker.x, marker.y) == pytest.approx((12.5e-6, 20e-6))
        assert marker.time == placed
        assert table.item(0, 2).text() == "20.0"
        assert window._image.marker_labels[0].toPlainText() == "spot"
    finally:
        window._widget.close()


def test_show_markers_hides_the_markers_and_the_table_keeps_them():
    window = _ProfilerWindow(SpotCamera())
    try:
        window._marker_list.markers = [_Marker("zeroth order", 50e-6, 30e-6)]
        window._show_markers()

        window._markers_tab.markers_shown.setChecked(False)

        for crosses in (
            window._image.marker_crosses,
            window._image.inset_markers,
        ):
            assert crosses.getData()[0].size == 0
        assert window._image.marker_labels == window._image.inset_labels == []
        assert window._markers_tab.marker_table.rowCount() == 1
        # A marker added while the box is unticked shows once the box is
        # ticked.
        window._marker_list.markers.append(
            _Marker("first order", -184e-6, 186e-6)
        )
        window._show_markers()
        assert window._image.marker_labels == []
        window._markers_tab.markers_shown.setChecked(True)
        assert [
            label.toPlainText() for label in window._image.marker_labels
        ] == [
            "zeroth order",
            "first order",
        ]
        assert len(window._image.inset_labels) == 2
    finally:
        window._widget.close()


def test_the_panel_gives_the_fits_offset_from_the_chosen_marker():
    window = _ProfilerWindow(SpotCamera(counts_per_second=5e5))
    try:
        window._marker_list.markers = [
            _Marker("zeroth order", 0.0, 0.0),
            _Marker("<spot>", 10e-6, -5e-6),
        ]
        window._show_markers()
        window._update()
        assert "Offset from" not in window._controls.numbers.text()

        window._markers_tab.offset_from.setCurrentIndex(2)

        beam = window._tracker.beam
        text = window._controls.numbers.text()
        # The description shows as typed, not as HTML.
        assert "<b>Offset from &lt;spot&gt;</b>" in text
        x, y = (beam.shift_x - 10e-6) / 1e-6, (beam.shift_y + 5e-6) / 1e-6
        assert (
            f"<td>x</td><td align='right'>{x:.1f} \N{MICRO SIGN}m</td>" in text
        )
        assert (
            f"<td>y</td><td align='right'>{y:.1f} \N{MICRO SIGN}m</td>" in text
        )
    finally:
        window._widget.close()


def test_the_offset_keeps_its_marker_until_the_marker_goes():
    window = _ProfilerWindow(SpotCamera())
    box = window._markers_tab.offset_from
    try:
        window._marker_list.markers = [
            _Marker(name, 0.0, 0.0) for name in ("a", "b", "c")
        ]
        window._show_markers()
        box.setCurrentIndex(3)

        window._markers_tab.marker_table.selectRow(0)
        window._remove_markers()
        assert box.currentText() == "c"
        window._markers_tab.marker_table.item(1, 0).setText("c renamed")
        assert box.currentText() == "c renamed"

        window._markers_tab.marker_table.clearSelection()
        window._markers_tab.marker_table.selectRow(1)
        window._remove_markers()
        assert box.currentText() == "None"
        assert [box.itemText(index) for index in range(box.count())] == [
            "None",
            "b",
        ]
    finally:
        window._widget.close()


def test_a_recording_samples_at_its_rate_and_keeps_the_views_frames(
    tmp_path, monkeypatch
):
    path = tmp_path / "series.asdf"
    _answer_save(monkeypatch, path)
    camera = SpotCamera(counts_per_second=5e5)
    window = _ProfilerWindow(camera)
    page = window._series_page
    page.rate.setValue(4.0)
    page.duration.setValue(2.0)
    window._controls.peak_fraction.setValue(20)  # %
    window._controls.box_radii.setValue(3.0)
    shows = []
    show = page.show
    page.show = lambda series: (shows.append(series), show(series))
    seen = {}

    def record() -> None:
        # A view round the spot.
        zoom = QtCore.QRectF(-15.0, -10.0, 30.0, 20.0)  # um
        window._image.plot.vb.setRange(rect=zoom, padding=0)
        page.record.click()
        seen["while"] = (
            window._controls.camera_box.isEnabled(),
            window._controls.turn.isEnabled(),
            window._controls.peak_fraction.isEnabled(),
            window._controls.fits.isEnabled(),
            window._controls.exposure.isEnabled(),
            window._controls.fit_beam.isEnabled(),
            window._controls.load_settings_button.isEnabled(),
        )

    def after() -> None:
        seen["after"] = (window._controls.fits.isEnabled(), page.record.text())

    _run(window, {0.3: record, 3.3: after, 3.5: window._widget.close})

    assert window.error is None
    with CaptureStore.open(path) as store:
        series = store.record()
        frames = [
            store.read(index)["camera_image"] for index in range(len(store))
        ]
    assert series.times.size == 8
    # Each sample is the first update after its step of 0.25 s from the start.
    # A late update delays its sample alone, and the next sample keeps its
    # step.
    steps = 0.25 * np.arange(8)
    assert np.all(series.times >= steps)
    assert np.all(series.times < steps + 0.25)
    region = series.region
    assert region.width < SENSOR[1]
    assert all(
        frame.shape == (region.height, region.width) for frame in frames
    )
    x, y = pixel_to_metres((80.3, 60.6), camera.pixel_size, SENSOR)
    assert series.values["centre_x"] == pytest.approx(x, abs=0.1e-6)
    assert series.values["centre_y"] == pytest.approx(y, abs=0.1e-6)
    assert set(series.values) == set(_FIT_KEYS["Gaussian"])
    assert (series.peak_fraction, series.box_radii) == (0.2, 3.0)
    assert not (tmp_path / "series.part.asdf").exists()
    assert seen["while"] == (False, False, False, False, False, False, False)
    assert seen["after"] == (True, "Record")
    # With the Beam profiler page open, the Timed series page drew only at the
    # start and at the end.
    assert len(shows) == 2


def test_stop_saves_the_samples_so_far_and_cancel_records_nothing(
    tmp_path, monkeypatch
):
    path = tmp_path / "series.asdf"
    window = _ProfilerWindow(SpotCamera(counts_per_second=5e5))
    page = window._series_page
    page.rate.setValue(4.0)
    page.duration.setValue(60.0)
    seen = {}

    def cancel() -> None:
        _answer_save(monkeypatch, None)
        page.record.click()
        seen["cancelled"] = window._recording is None

    def record() -> None:
        _answer_save(monkeypatch, path)
        page.record.click()

    def stop() -> None:
        seen["samples"] = window._recording.samples
        page.record.click()
        seen["status"] = page.status.text()

    _run(
        window,
        {0.2: cancel, 0.4: record, 1.4: stop, 1.6: window._widget.close},
    )

    assert seen["cancelled"]
    # How many samples come before Stop depends on the PC's speed: 4 or 5 on an
    # idle PC. The file holds every one of them.
    assert seen["samples"] >= 1
    with CaptureStore.open(path) as store:
        assert len(store) == seen["samples"]
    assert seen["status"].startswith(
        f"Saved series.asdf: {seen['samples']} sample"
    )
    assert sorted(item.name for item in tmp_path.iterdir()) == ["series.asdf"]


def test_closing_the_window_ends_a_recording_as_stop_does(
    tmp_path, monkeypatch
):
    path = tmp_path / "series.asdf"
    _answer_save(monkeypatch, path)
    window = _ProfilerWindow(SpotCamera(counts_per_second=5e5))
    window._series_page.rate.setValue(10.0)

    # A second of recording gives 4 samples even at 4 updates/s.
    _run(
        window,
        {0.2: window._series_page.record.click, 1.2: window._widget.close},
    )

    with CaptureStore.open(path) as store:
        assert len(store) >= 4
        assert store.record().times.size == len(store)
    assert not (tmp_path / "series.part.asdf").exists()


def test_a_recording_failing_to_save_still_shows_its_series_and_where_it_is(
    tmp_path, monkeypatch
):
    path = tmp_path / "series.asdf"
    _answer_save(monkeypatch, path)
    warnings = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        lambda *args: warnings.append(args[2]),
    )
    window = _ProfilerWindow(SpotCamera(counts_per_second=5e5))
    page = window._series_page
    try:
        page.record.click()
        window._update()

        def held_open(*args):
            raise PermissionError("series.asdf is open in another program")

        monkeypatch.setattr(
            "hologradpy.beam_profiler.timed_series.os.replace", held_open
        )
        page.record.click()

        assert window.error is None
        (warning,) = warnings
        assert warning.startswith(
            "Saving the recording failed: series.asdf is open in another "
            "program. The whole recording is kept in "
        )
        assert page.status.text() == "Saving series.asdf failed."
        assert window._series.times.size == 1
        with CaptureStore.open(tmp_path / "series.new.asdf") as kept:
            assert len(kept) == 1
        assert not path.exists()
    finally:
        window._widget.close()


def test_a_new_recording_makes_both_zoomed_plots_follow_its_samples(
    tmp_path, monkeypatch
):
    window = _ProfilerWindow(SpotCamera(counts_per_second=5e5))
    page = window._series_page
    page.rate.setValue(10.0)
    plots = (page.time_plot, page.scatter_plot)
    seen = {}

    def record(name: str) -> None:
        _answer_save(monkeypatch, tmp_path / name)
        page.record.click()

    def zoom_and_stop() -> None:
        # Zoom each plot away from the samples, as a drag does.
        for plot in plots:
            plot.vb.setRange(
                xRange=(100.0, 101.0), yRange=(100.0, 101.0), padding=0
            )
        seen["zoomed"] = [any(plot.vb.autoRangeEnabled()) for plot in plots]
        page.record.click()

    def record_again() -> None:
        record("second.asdf")
        seen["following"] = [all(plot.vb.autoRangeEnabled()) for plot in plots]

    _run(
        window,
        {
            0.2: lambda: record("first.asdf"),
            0.6: zoom_and_stop,
            0.8: record_again,
            1.0: window._widget.close,
        },
    )

    assert window.error is None
    assert seen["zoomed"] == [False, False]
    assert seen["following"] == [True, True]


def test_the_page_plots_the_chosen_number_against_time(tmp_path, monkeypatch):
    _answer_save(monkeypatch, tmp_path / "series.asdf")
    window = _ProfilerWindow(SpotCamera(counts_per_second=5e5))
    page = window._series_page
    page.rate.setValue(10.0)
    page.duration.setValue(1.0)
    seen = {}

    def look() -> None:
        window._pages.setCurrentIndex(1)
        page.plot_box.setCurrentIndex(page.plot_box.findText("Major radius"))
        box = page.plot_box
        seen["labels"] = [box.itemText(index) for index in range(box.count())]
        seen["plotted"] = page._time_curve.getData()[1]
        seen["radii"] = window._series.values["beam_radius_major"] / 1e-6
        seen["samples"] = window._series.times.size
        seen["axis"] = page.time_plot.getAxis("left").labelText
        seen["statistics"] = page._statistics.text()

    _run(
        window, {0.2: page.record.click, 2.0: look, 2.2: window._widget.close}
    )

    assert seen["labels"] == [
        "Centre x",
        "Centre y",
        "Peak",
        "Power",
        "Major radius",
        "Minor radius",
        "Radius along x",
        "Radius along y",
        "Angle",
    ]
    np.testing.assert_allclose(seen["plotted"], seen["radii"])
    assert seen["axis"] == "Major radius (\N{MICRO SIGN}m)"
    # 10 samples if the window updates at least 10 times a second. An update
    # that comes late takes one sample for two steps, so a busy PC gives fewer.
    assert 2 <= seen["samples"] <= 10
    assert seen["statistics"].startswith(f"<b>{seen['samples']} samples</b>")


def test_the_page_draws_the_centres_one_sigma_ellipse():
    pg.mkQApp()
    page = _SeriesPage()
    page.set_keys(_FIT_KEYS["Gaussian"])
    rng = np.random.default_rng(2)
    centres = rng.multivariate_normal(
        [10.0, -5.0], [[1.0, 0.6], [0.6, 0.5]], 50
    )  # um
    series = TimedSeries(
        fit="Gaussian",
        start=datetime(2026, 12, 16, 14, 30, 0),
        rate=5.0,
        camera_data=CameraData.from_camera(SpotCamera()),
        frames_averaged=1,
        peak_fraction=0.1,
        box_radii=4.0,
        region=ROI(0, 0, 6, 8),
        times=0.2 * np.arange(50),
        values={
            "centre_x": centres[:, 0] * 1e-6,
            "centre_y": centres[:, 1] * 1e-6,
        },
        errors={"centre_x": np.full(50, 2e-8), "centre_y": np.full(50, 3e-8)},
    )

    page.show(series)

    x, y = page._scatter_ellipse.getData()
    offsets = np.stack([x, y]) - centres.mean(axis=0)[:, None]
    inverse = np.linalg.inv(np.cov(centres.T))
    # The squared Mahalanobis distance of each point of the ellipse from the
    # mean.
    distances = np.einsum("in,ij,jn->n", offsets, inverse, offsets)
    np.testing.assert_allclose(distances, 1.0)
    statistics = page._statistics.text()
    assert "<td>1\N{GREEK SMALL LETTER SIGMA} ellipse</td>" in statistics
    assert (
        "<td>Fit error</td><td align='right'>0.020 and 0.030 "
        "\N{MICRO SIGN}m</td>" in statistics
    )
    page.show(None)
    assert page._scatter_ellipse.getData()[0].size == 0


def test_with_diameters_the_page_plots_and_states_twice_the_radius():
    pg.mkQApp()
    page = _SeriesPage()
    page.set_keys(_FIT_KEYS["Gaussian"])
    page.plot_box.setCurrentIndex(page.plot_box.findData("beam_radius_major"))
    samples = 5
    keys = ("centre_x", "centre_y", "beam_radius_major")
    values = (np.zeros(samples), np.zeros(samples), np.full(samples, 8e-6))
    series = TimedSeries(
        fit="Gaussian",
        start=datetime(2026, 12, 17, 15, 0, 0),
        rate=5.0,
        camera_data=CameraData.from_camera(SpotCamera()),
        frames_averaged=1,
        peak_fraction=0.1,
        box_radii=4.0,
        region=ROI(0, 0, 6, 8),
        times=0.2 * np.arange(samples),
        values=dict(zip(keys, values)),
        errors={key: np.full(samples, 1e-8) for key in keys},
    )

    page.set_diameters(True)
    page.show(series)

    assert page.plot_box.currentText() == "Major diameter"
    assert (
        page.time_plot.getAxis("left").labelText
        == "Major diameter (\N{MICRO SIGN}m)"
    )
    np.testing.assert_allclose(page._time_curve.getData()[1], 16.0)
    assert "<td>Major diameter</td>" in page._statistics.text()
    # Another fit's numbers come as diameters too.
    page.set_keys(_FIT_KEYS["Line"])
    assert page.plot_box.findText("Diameter across") >= 0


# --- Fits of the user's ------------------------------------------------------


def _spot(x, y, amplitude=400.0, radius=6.0):
    """A round Gaussian spot at the beam's centre, in um and counts."""
    return amplitude * np.exp(-2 * (x**2 + y**2) / radius**2)


def _spot_window() -> _ProfilerWindow:
    """A window on a spot that peaks at 500 counts, with a radius of 8 um,
    fitted with :func:`_spot` under the name "Spot".
    """
    window = _ProfilerWindow(
        SpotCamera(counts_per_second=5e5), {"Spot": _spot}
    )
    window._controls.fits.setCurrentText("Spot")
    return window


def _parameter_rows(window: _ProfilerWindow) -> list[tuple[str, str, bool]]:
    """Each row of the Parameters table: the parameter, its value as shown, and
    whether its Fit box is ticked.
    """
    table = window._controls.parameter_table
    return [
        (
            table.item(row, 0).text(),
            table.item(row, 1).text(),
            table.item(row, 2).checkState() == _TICKED,
        )
        for row in range(table.rowCount())
    ]


def _no_convergence(*args, **kwargs):
    raise RuntimeError("Optimal parameters not found.")


class _Mistake(Exception):
    """The error of a fit function with a mistake in it."""


def _choose_fit(name: str) -> None:
    """Choose the fit ``name`` in the open window's Fit box."""
    for box in _profiler().findChildren(QtWidgets.QComboBox):
        if box.findText(name) >= 0:
            box.setCurrentText(name)


def test_the_users_fits_are_offered_in_the_fit_box_with_their_parameters():
    window = _ProfilerWindow(
        SpotCamera(counts_per_second=5e5), {"Spot": _spot}
    )
    fits, table = window._controls.fits, window._controls.parameter_table
    try:
        assert [fits.itemText(index) for index in range(fits.count())] == [
            "Gaussian",
            "Top hat",
            "Line",
            "Spot",
        ]
        assert table.rowCount() == len(_PARAMETERS["Gaussian"])

        fits.setCurrentText("Spot")

        # Before the first fit, the table shows the defaults.
        assert _parameter_rows(window) == [
            ("amplitude", "400", True),
            ("radius", "6", True),
        ]

        window._update()
        window._update()

        (_, amplitude, _), (_, radius, _) = _parameter_rows(window)
        assert float(amplitude) == pytest.approx(500.0, rel=0.01)
        assert float(radius) == pytest.approx(8.0, rel=0.01)
        window._controls.fit_beam.setChecked(False)
        assert not table.isEnabled()
        window._controls.fit_beam.setChecked(True)
        assert table.isEnabled()

        fits.setCurrentText("Gaussian")

        assert table.rowCount() == len(_PARAMETERS["Gaussian"])

        # The fit keeps its values while the window is open.
        fits.setCurrentText("Spot")

        assert _parameter_rows(window)[1][1] == radius
    finally:
        window._widget.close()


def test_a_change_to_or_from_the_users_fit_keeps_tracking_the_gaussian_beam():
    def ring(x, y, amplitude=400.0, radius=35.0, width=10.0):
        return amplitude * np.exp(
            -2 * ((np.hypot(x, y) - radius) / width) ** 2
        )

    window = _ProfilerWindow(RingCamera(counts_per_second=5e5), {"Ring": ring})
    try:
        window._update()
        window._update()
        gaussian = window._tracker.beam

        window._controls.fits.setCurrentText("Ring")
        window._update()

        # The ring's centre is dark, and a search there finds no beam.
        numbers = window._last_frame.analysis.numbers
        assert numbers["radius"][0] == pytest.approx(30.0, abs=0.1)
        assert numbers["width"][0] == pytest.approx(8.0, abs=0.1)

        window._controls.fits.setCurrentText("Gaussian")
        window._update()

        beam = window._tracker.beam
        assert beam.shift_x == pytest.approx(gaussian.shift_x, abs=0.1e-6)
        assert beam.mean_radius == pytest.approx(
            gaussian.mean_radius, rel=0.01
        )
    finally:
        window._widget.close()


def test_the_users_fit_gives_its_parameters_and_power_and_draws_no_ellipse():
    window = _spot_window()
    page = window._series_page
    try:
        window._update()
        window._update()

        analysis = window._last_frame.analysis
        text = window._controls.numbers.text()
        assert text.startswith("<b>Spot fit</b>")
        for name in ("amplitude", "radius"):
            value = analysis.numbers[name][0]
            assert (
                f"<td>{name}</td><td align='right'>{value:#.4g}</td>" in text
            )
        assert "Power per ms" in text
        assert "Peak per ms" not in text
        assert len(window._image.ellipse.getData()[0]) == 0
        np.testing.assert_array_equal(
            window._image.fitted_x.getData()[1], analysis.fitted_x
        )
        box = page.plot_box
        assert [box.itemText(index) for index in range(box.count())] == [
            "Centre x",
            "Centre y",
            "Power",
            "amplitude",
            "radius",
        ]

        window._controls.residual_shown.setChecked(True)

        inside = analysis.box.crop(window._image.image.image)
        assert np.abs(inside).max() < 0.01 * window._last_frame.frame.max()
    finally:
        window._widget.close()


def test_unticking_a_parameter_holds_it_at_a_value_that_can_be_typed():
    window = _spot_window()
    table = window._controls.parameter_table
    editable = QtCore.Qt.ItemFlag.ItemIsEditable
    try:
        window._update()
        radius = window._last_frame.analysis.numbers["radius"][0]

        table.item(1, 2).setCheckState(_UNTICKED)

        # The radius holds at the value shown, the last fit's.
        assert _parameter_rows(window)[1] == ("radius", f"{radius:.6g}", False)
        assert table.item(1, 1).flags() & editable
        assert not table.item(0, 1).flags() & editable

        table.item(1, 1).setText("7")
        window._update()

        numbers = window._last_frame.analysis.numbers
        assert numbers["radius"][0] == 7.0
        assert math.isnan(numbers["radius"][1])
        assert window._tracker.fixed() == {"radius": 7.0}
        # A spot with a radius of 7 um matches the 8 um one best at
        # 2 x 8^2 / (8^2 + 7^2) of its peak: 566 counts.
        assert numbers["amplitude"][0] == pytest.approx(566.4, rel=0.005)

        # A typed value that isn't a number gives way to the held one.
        table.item(1, 1).setText("seven")

        assert table.item(1, 1).text() == "7"

        table.item(1, 2).setCheckState(_TICKED)
        window._update()
        window._update()

        assert window._last_frame.analysis.numbers["radius"][
            0
        ] == pytest.approx(8.0, rel=0.01)
        assert window._tracker.fixed() == {}
    finally:
        window._widget.close()


def test_a_failed_fit_says_so_and_the_gaussian_still_tracks_the_beam(
    monkeypatch,
):
    monkeypatch.setattr(
        "hologradpy.beam_profiler.fitting.curve_fit", _no_convergence
    )
    window = _spot_window()
    try:
        window._update()

        assert window._controls.numbers.text() == "<b>Fit failed</b>"
        assert window._tracker.beam is not None
        assert window._image.fitted_x.getData()[0] is None
        assert _parameter_rows(window) == [
            ("amplitude", "400", True),
            ("radius", "6", True),
        ]
    finally:
        window._widget.close()


def test_a_failed_top_hat_fit_says_so_and_the_gaussian_still_tracks_the_beam(
    monkeypatch,
):
    window = _ProfilerWindow(TopHatCamera(counts_per_second=5e5))
    try:
        window._update()
        window._controls.fits.setCurrentText("Top hat")
        window._update()
        assert "<b>Top hat fit</b>" in window._controls.numbers.text()

        monkeypatch.setattr(
            "hologradpy.beam_profiler.fitting.curve_fit", _no_convergence
        )
        window._update()

        assert window._controls.numbers.text() == "<b>Fit failed</b>"
        assert not window._image.plateau.isVisible()
        assert len(window._image.ellipse.getData()[0]) == 0
        assert window._image.fitted_x.getData()[0] is None
        assert isinstance(window._tracker.beam, GaussianBeam)

        monkeypatch.undo()
        window._update()

        assert "<b>Top hat fit</b>" in window._controls.numbers.text()
        assert window._image.plateau.isVisible()
    finally:
        window._widget.close()


@pytest.mark.parametrize("fit", ["Top hat", "Line"])
def test_a_held_centre_off_the_sensor_says_the_fit_failed(fit):
    window = _ProfilerWindow(TopHatCamera(counts_per_second=5e5))
    try:
        window._controls.fits.setCurrentText(fit)
        window._update()
        # 500 um right of the sensor's centre, and the sensor is 160 um wide.
        window._tracker.values[fit]["centre_x"] = 500e-6
        window._tracker.held[fit].add("centre_x")

        window._update()

        assert window.error is None
        assert window._controls.numbers.text() == "<b>Fit failed</b>"
    finally:
        window._widget.close()


def test_an_error_in_the_users_fit_closes_the_window_and_is_raised():
    def mistaken(x, y, amplitude=1.0):
        raise _Mistake

    # Without the error, the window closes after 10 frames.
    camera = SpotCamera(
        counts_per_second=5e5,
        actions={2: lambda: _choose_fit("Mistaken"), 10: _close},
    )

    with pytest.raises(_Mistake):
        profile_beam(camera, fits={"Mistaken": mistaken})

    # Choosing the fit fits it to the shown frame, the second.
    assert camera.captured_frames == 2


def test_after_stop_a_change_of_fit_fits_the_frozen_frame():
    camera = SpotCamera(counts_per_second=5e5)
    window = _ProfilerWindow({"spot": lambda: camera}, {"Spot": _spot})
    try:
        window._update()
        window._update()
        frame = window._last_frame.frame
        window._timer.start(0)
        # Stop, which closes the camera the window opened.
        window._controls.run_button.click()
        assert camera.closes == 1

        window._controls.fits.setCurrentText("Spot")
        window._controls.diameters.setChecked(True)

        assert window.error is None
        assert window._last_frame.frame is frame
        assert camera.captured_frames == 2
        assert window._controls.numbers.text().startswith("<b>Spot fit</b>")
        radius, _ = window._last_frame.analysis.numbers["radius"]
        assert radius == pytest.approx(8.0, rel=0.01)
    finally:
        window._widget.close()


def test_a_fit_the_window_cant_take_raises_before_the_window_opens():
    camera = SpotCamera()

    with pytest.raises(ValueError, match="Gaussian is already a fit"):
        profile_beam(camera, fits={"Gaussian": _spot})

    assert camera.captured_frames == 0


def test_a_capture_of_the_users_fit_keeps_its_numbers_and_the_held_values(
    tmp_path, monkeypatch
):
    window = _spot_window()
    try:
        window._controls.parameter_table.item(1, 2).setCheckState(_UNTICKED)
        window._update()

        _capture_to(window, tmp_path / "spot.asdf", monkeypatch)

        capture, _ = _read_capture(tmp_path / "spot.asdf")
        assert capture.fit == "Spot"
        # The radius held at its default.
        assert capture.fixed == {"radius": 6.0}
        numbers = window._last_frame.analysis.numbers
        assert set(numbers) == set(_OWN_KEYS) | {"amplitude", "radius"}
        assert capture.values == pytest.approx(
            {key: value for key, (value, _) in numbers.items()}
        )
        assert capture.errors == pytest.approx(
            {key: error for key, (_, error) in numbers.items()}, nan_ok=True
        )
        assert math.isnan(capture.errors["radius"])
    finally:
        window._widget.close()


def test_a_recording_of_the_users_fit_keeps_its_parameters_and_the_held_values(
    tmp_path, monkeypatch
):
    path = tmp_path / "series.asdf"
    _answer_save(monkeypatch, path)
    window = _spot_window()
    page = window._series_page
    page.rate.setValue(10.0)
    page.duration.setValue(1.0)
    table = window._controls.parameter_table
    table.item(1, 2).setCheckState(_UNTICKED)
    table.item(1, 1).setText("8")
    seen = {}

    def record() -> None:
        page.record.click()
        seen["while"] = table.isEnabled()

    def look() -> None:
        window._pages.setCurrentIndex(1)
        page.plot_box.setCurrentIndex(page.plot_box.findText("radius"))
        seen["axis"] = page.time_plot.getAxis("left").labelText
        seen["after"] = table.isEnabled()

    _run(window, {0.2: record, 2.0: look, 2.2: window._widget.close})

    assert window.error is None
    assert seen == {"while": False, "axis": "radius", "after": True}
    with CaptureStore.open(path) as store:
        series = store.record()
    assert series.fit == "Spot"
    assert series.fixed == {"radius": 8.0}
    assert set(series.values) == set(_OWN_KEYS) | {"amplitude", "radius"}
    np.testing.assert_array_equal(series.values["radius"], 8.0)
    assert np.isnan(series.errors["radius"]).all()
    np.testing.assert_allclose(series.values["amplitude"], 500.0, rtol=0.01)
    assert np.all(series.errors["amplitude"] > 0)


# --- The Parameters table of the window's own fits ---------------------------


def _checkable(window: _ProfilerWindow) -> list[bool]:
    """Whether each row's Fit box in the Parameters table can be unticked."""
    table = window._controls.parameter_table
    checkable = QtCore.Qt.ItemFlag.ItemIsUserCheckable
    return [
        bool(table.item(row, 2).flags() & checkable)
        for row in range(table.rowCount())
    ]


def test_each_fits_table_lists_its_parameters_filled_once_a_beam_is_found():
    window = _ProfilerWindow(SpotCamera(counts_per_second=5e5))
    try:
        # Before the first beam, the values are empty, and no box can be
        # unticked.
        assert _parameter_rows(window) == [
            ("Centre x (\N{MICRO SIGN}m)", "", True),
            ("Centre y (\N{MICRO SIGN}m)", "", True),
            ("Radius along (\N{MICRO SIGN}m)", "", True),
            ("Radius across (\N{MICRO SIGN}m)", "", True),
            ("Angle (\N{DEGREE SIGN})", "", True),
            ("Peak (counts)", "", True),
            ("Offset (counts)", "", True),
        ]
        assert not any(_checkable(window))

        window._update()

        # The spot has a radius of 8 um and peaks at 500 counts.
        rows = _parameter_rows(window)
        assert float(rows[2][1]) == pytest.approx(8.0, rel=0.01)
        assert float(rows[3][1]) == pytest.approx(8.0, rel=0.01)
        assert float(rows[5][1]) == pytest.approx(500.0, rel=0.01)
        assert all(_checkable(window))

        window._controls.fits.setCurrentText("Top hat")

        assert _parameter_rows(window) == [
            (label, "", True)
            for label in (
                "Centre x (\N{MICRO SIGN}m)",
                "Centre y (\N{MICRO SIGN}m)",
                "Plateau along x (\N{MICRO SIGN}m)",
                "Plateau along y (\N{MICRO SIGN}m)",
                "Shoulder along x (\N{MICRO SIGN}m)",
                "Shoulder along y (\N{MICRO SIGN}m)",
                "Angle (\N{DEGREE SIGN})",
                "Peak (counts)",
                "Offset (counts)",
            )
        ]
        assert not any(_checkable(window))

        window._controls.fits.setCurrentText("Line")

        assert [label for label, _, _ in _parameter_rows(window)] == [
            "Centre x (\N{MICRO SIGN}m)",
            "Centre y (\N{MICRO SIGN}m)",
            "Plateau length (\N{MICRO SIGN}m)",
            "Shoulder (\N{MICRO SIGN}m)",
            "Radius across (\N{MICRO SIGN}m)",
            "Angle (\N{DEGREE SIGN})",
            "Peak (counts)",
            "Offset (counts)",
        ]
    finally:
        window._widget.close()


def test_with_diameters_the_table_shows_and_takes_twice_the_radii():
    window = _ProfilerWindow(SpotCamera(counts_per_second=5e5))
    table = window._controls.parameter_table
    try:
        window._update()
        (_, along, _), (_, across, _) = _parameter_rows(window)[2:4]

        window._controls.diameters.setChecked(True)

        rows = _parameter_rows(window)
        assert rows[0][0] == "Centre x (\N{MICRO SIGN}m)"
        assert rows[2][0] == "Diameter along (\N{MICRO SIGN}m)"
        assert rows[3][0] == "Diameter across (\N{MICRO SIGN}m)"
        assert float(rows[2][1]) == pytest.approx(2 * float(along), rel=1e-5)
        assert float(rows[3][1]) == pytest.approx(2 * float(across), rel=1e-5)

        table.item(2, 2).setCheckState(_UNTICKED)
        table.item(2, 1).setText("20")

        assert window._tracker.fixed() == pytest.approx(
            {"beam_radius_along": 10e-6}
        )

        window._controls.diameters.setChecked(False)

        assert _parameter_rows(window)[2] == (
            "Radius along (\N{MICRO SIGN}m)",
            "10",
            False,
        )

        window._controls.fits.setCurrentText("Line")
        window._controls.diameters.setChecked(True)

        labels = [label for label, _, _ in _parameter_rows(window)]
        assert labels[2:5] == [
            "Plateau length (\N{MICRO SIGN}m)",
            "Shoulder (\N{MICRO SIGN}m)",
            "Diameter across (\N{MICRO SIGN}m)",
        ]
    finally:
        window._widget.close()


def test_unticking_the_gaussians_angle_holds_it_at_a_value_that_can_be_typed():
    window = _ProfilerWindow(SpotCamera(counts_per_second=5e5))
    table = window._controls.parameter_table
    editable = QtCore.Qt.ItemFlag.ItemIsEditable
    try:
        window._update()
        angle = window._last_frame.analysis.parameters["angle_degrees"]

        table.item(4, 2).setCheckState(_UNTICKED)

        # The angle holds at the value shown, the last fit's.
        assert _parameter_rows(window)[4] == (
            "Angle (\N{DEGREE SIGN})",
            f"{angle:.6g}",
            False,
        )
        assert table.item(4, 1).flags() & editable
        assert not table.item(2, 1).flags() & editable

        # A half turn gives the same axis, so 180 holds the radii along x and
        # y, as 0 does.
        table.item(4, 1).setText("180")
        window._update()

        assert window._tracker.fixed() == {"angle_degrees": 180.0}
        assert _parameter_rows(window)[4] == (
            "Angle (\N{DEGREE SIGN})",
            "180",
            False,
        )
        analysis = window._last_frame.analysis
        assert analysis.parameters["angle_degrees"] == 0.0
        # The beam's major radius lies along x or along y, whichever is larger.
        assert analysis.beam.angle_degrees in (0.0, 90.0)
        assert math.isnan(analysis.numbers["angle_degrees"][1])
        assert len(window._image.ellipse.getData()[0]) > 0

        table.item(4, 2).setCheckState(_TICKED)
        window._update()

        assert window._tracker.fixed() == {}
        fitted = window._last_frame.analysis.parameters["angle_degrees"]
        assert _parameter_rows(window)[4] == (
            "Angle (\N{DEGREE SIGN})",
            f"{fitted:.6g}",
            True,
        )
    finally:
        window._widget.close()


def test_a_gaussian_fit_holding_a_radius_of_0_fails_and_draws_no_ellipse():
    window = _ProfilerWindow(SpotCamera(counts_per_second=5e5))
    table = window._controls.parameter_table
    try:
        window._update()
        table.item(2, 2).setCheckState(_UNTICKED)
        table.item(2, 1).setText("0")

        window._update()

        assert window._controls.numbers.text() == "<b>Fit failed</b>"
        assert len(window._image.ellipse.getData()[0]) == 0
        assert window._image.fitted_x.getData()[0] is None
        # The window still tracks the beam.
        assert window._tracker.beam.beam_radius_major == pytest.approx(
            8e-6, rel=0.01
        )

        table.item(2, 2).setCheckState(_TICKED)
        window._update()

        assert "Major radius" in window._controls.numbers.text()
    finally:
        window._widget.close()


def test_a_capture_of_a_gaussian_fit_keeps_the_held_values_in_si_units(
    tmp_path, monkeypatch
):
    window = _ProfilerWindow(SpotCamera(counts_per_second=5e5))
    table = window._controls.parameter_table
    try:
        window._update()
        table.item(2, 2).setCheckState(_UNTICKED)
        table.item(2, 1).setText("9")
        table.item(4, 2).setCheckState(_UNTICKED)
        table.item(4, 1).setText("0")
        window._update()

        _capture_to(window, tmp_path / "held.asdf", monkeypatch)

        capture, _ = _read_capture(tmp_path / "held.asdf")
        assert capture.fixed == pytest.approx(
            {"beam_radius_along": 9e-6, "angle_degrees": 0.0}
        )
        # At 0 degrees, the radius along lies along x.
        assert capture.values["beam_radius_x"] == pytest.approx(9e-6)
        assert math.isnan(capture.errors["angle_degrees"])
    finally:
        window._widget.close()


# --- The Settings tab --------------------------------------------------------


def _unplugged() -> SpotCamera:
    """Fail to open a camera, as pylablib does for one that isn't plugged
    in.
    """
    raise CameraFailure("No camera 14942.")


def test_choosing_a_camera_restores_and_closes_the_open_camera_first():
    first = SpotCamera()
    first.set_exposure(2e-3)
    second = SpotCamera(sensor=(90, 200), exposure_bounds=(1e-5, 0.5))
    window = _ProfilerWindow(
        {"first": lambda: first, "second": lambda: second}
    )
    try:
        window._controls.exposure.setValue(5.0)  # ms

        window._controls.camera_box.setCurrentText("second")

        assert window.error is None
        assert (first.closes, second.closes) == (1, 0)
        assert first.get_exposure() == pytest.approx(2e-3)
        image = window._image.image.mapRectToParent(
            window._image.image.boundingRect()
        )
        assert (image.width(), image.height()) == pytest.approx(
            (200.0, 90.0)
        )  # um
        # The inset shows the whole sensor, with a margin of 2 % on each side.
        (left, right), (bottom, top) = window._image.inset.targetRange()
        assert (right - left, top - bottom) == pytest.approx((208.0, 93.6))
        assert window._controls.exposure.maximum() == pytest.approx(
            500.0
        )  # ms
        assert window._controls.device_line.text() == (
            "SpotCamera\n90 \N{MULTIPLICATION SIGN} 200 pixels of 1 "
            "\N{MICRO SIGN}m\nFull scale 1023"
        )
    finally:
        window._widget.close()


def test_a_camera_failing_to_open_gives_a_warning_and_the_open_camera_stays(
    monkeypatch,
):
    camera = SpotCamera()
    warnings = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        lambda *args: warnings.append(args[2]),
    )
    window = _ProfilerWindow(
        {"first": lambda: camera, "unplugged": _unplugged}
    )
    try:
        window._controls.camera_box.setCurrentText("unplugged")

        assert window.error is None
        assert warnings == ["unplugged failed to open: No camera 14942."]
        assert window._cameras.camera is camera
        assert window._controls.camera_box.currentText() == "first"
        assert window._last_frame.frame.shape == SENSOR
    finally:
        window._widget.close()


def test_a_first_camera_that_fails_to_open_is_raised_before_the_window_opens():
    with pytest.raises(CameraFailure, match="No camera 14942."):
        profile_beam({"unplugged": _unplugged, "second": SpotCamera})

    assert not any(
        widget.windowTitle() == "Beam profiler" and widget.isVisible()
        for widget in QtWidgets.QApplication.topLevelWidgets()
    )


def test_each_camera_keeps_its_markers():
    window = _ProfilerWindow({"first": SpotCamera, "second": SpotCamera})
    try:
        window._marker_list.markers.append(
            _Marker("zeroth order", 50e-6, 30e-6)
        )
        window._show_markers()

        window._controls.camera_box.setCurrentText("second")
        on_second = (
            window._markers_tab.marker_table.rowCount(),
            len(window._image.marker_labels),
        )
        window._controls.camera_box.setCurrentText("first")

        assert on_second == (0, 0)
        assert window._markers_tab.marker_table.rowCount() == 1
        assert [
            label.toPlainText() for label in window._image.marker_labels
        ] == ["zeroth order"]
    finally:
        window._widget.close()


def test_markers_come_back_on_their_points_of_the_sensor_after_a_camera_switch(
    monkeypatch,
):
    approx = pytest.approx
    window = _ProfilerWindow(
        {
            "turning": lambda: TurningCamera(counts_per_second=5e5),
            "spot": SpotCamera,
        }
    )
    try:
        _answer_description(monkeypatch, "far")
        window._add_marker(100e-6, -60e-6)
        window._controls.turn.setCurrentIndex(1)  # 90 degrees
        turned = window._marker_list.markers[0]
        assert (turned.x, turned.y) != approx((100e-6, -60e-6), abs=1e-6)
        # A second marker, added on the turned image at the same point of the
        # sensor.
        _answer_description(monkeypatch, "again")
        window._add_marker(turned.x, turned.y)

        times = [marker.time for marker in window._marker_list.markers]

        window._controls.camera_box.setCurrentText("spot")
        window._controls.camera_box.setCurrentText("turning")

        assert window._controls.turn.currentIndex() == 0
        assert [(m.x, m.y) for m in window._marker_list.markers] == [
            approx((100e-6, -60e-6)),
            approx((100e-6, -60e-6)),
        ]
        assert None not in times
        assert [marker.time for marker in window._marker_list.markers] == times
    finally:
        window._widget.close()
        # As run() does, so the camera turns back before its region is put
        # back.
        window._cameras.closing.close()


def test_closing_the_window_closes_a_camera_it_opened_and_not_one_passed_in():
    passed = SpotCamera(actions={3: _close})
    opened = SpotCamera(actions={3: _close})

    profile_beam(passed)
    profile_beam({"opened": lambda: opened})

    assert (passed.closes, opened.closes) == (0, 1)


def test_a_quarter_turn_turns_the_frame_and_the_markers_move_with_the_spot():
    camera = TurningCamera(counts_per_second=5e5)
    window = _ProfilerWindow(camera)
    try:
        window._update()
        beam = window._tracker.beam
        placed = datetime(2026, 12, 18, 14, 30, 5)
        spot = _Marker("spot", beam.shift_x, beam.shift_y, time=placed)
        window._marker_list.markers.append(spot)

        window._controls.turn.setCurrentIndex(1)  # 90 degrees

        assert window.error is None
        assert window._last_frame.frame.shape == SENSOR[::-1]
        # rot90 takes the pixel at (column, row) to (row, width - 1 - column).
        spot = (60.6, SENSOR[1] - 1 - 80.3)
        x, y = pixel_to_metres(spot, camera.pixel_size, SENSOR[::-1])
        beam, marker = window._tracker.beam, window._marker_list.markers[0]
        assert (beam.shift_x, beam.shift_y) == pytest.approx(
            (x, y), abs=0.1e-6
        )
        assert (marker.x, marker.y) == pytest.approx((x, y), abs=0.1e-6)
        assert marker.time == placed
    finally:
        window._widget.close()
        # As run() does, so the camera turns back before its region is put
        # back.
        window._cameras.closing.close()


def test_a_quarter_turn_moves_the_held_centres_and_angles_with_the_image():
    camera = TurningCamera(counts_per_second=5e5)
    window = _ProfilerWindow(camera)
    try:
        x, y = pixel_to_metres((100.0, 70.0), camera.pixel_size, SENSOR)
        values, held = window._tracker.values, window._tracker.held
        values["Line"].update(centre_x=x, centre_y=y, angle_degrees=30.0)
        held["Line"].update({"centre_x", "angle_degrees"})
        values["Gaussian"]["angle_degrees"] = 30.0
        held["Gaussian"].add("angle_degrees")

        window._controls.turn.setCurrentIndex(1)  # 90 degrees

        assert window.error is None
        line = values["Line"]
        # rot90 takes the pixel at (column, row) to (row, width - 1 - column).
        turned = pixel_to_metres(
            (70.0, SENSOR[1] - 1 - 100.0), camera.pixel_size, SENSOR[::-1]
        )
        assert (line["centre_x"], line["centre_y"]) == pytest.approx(turned)
        assert line["angle_degrees"] == pytest.approx(120.0)
        # The held x of the centre lies along y on the turned image.
        assert held["Line"] == {"centre_y", "angle_degrees"}
        # The Gaussian's angle runs from -90 to 90 degrees.
        assert values["Gaussian"]["angle_degrees"] == pytest.approx(-60.0)
    finally:
        window._widget.close()
        # As run() does, so the camera turns back before its region is put
        # back.
        window._cameras.closing.close()


def test_a_camera_that_cant_be_reoriented_gives_a_warning_and_stays_as_it_was(
    monkeypatch,
):
    warnings = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        lambda *args: warnings.append(args[2]),
    )
    window = _ProfilerWindow(SpotCamera())
    try:
        window._controls.flip_lr.setChecked(True)

        assert window.error is None
        assert warnings == [
            "SpotCamera can't be reoriented: SpotCamera does not support "
            "being reoriented."
        ]
        assert not window._controls.flip_lr.isChecked()
        assert window._cameras.camera.sensor_resolution == SENSOR
    finally:
        window._widget.close()


def test_closing_the_window_gives_the_camera_its_orientation_and_region_back():
    camera = TurningCamera()
    setup = CameraOrientation("270", fliplr=True)
    camera.set_orientation(setup)
    region = ROI(10, 20, 50, 60)
    camera.set_roi(region)
    window = _ProfilerWindow(camera)
    turned = {}

    def turn() -> None:
        # 90 degrees, on top of the setup's 270 degrees.
        window._controls.turn.setCurrentIndex(1)
        turned["shape"] = window._last_frame.frame.shape

    _run(window, {0.2: turn, 0.5: window._widget.close})

    assert window.error is None
    assert turned["shape"] == SENSOR
    assert camera.orientation == setup
    assert camera.roi == region


def test_continuous_autoexposure_brings_the_peak_to_autoexpose_to():
    window = _ProfilerWindow(SpotCamera())
    try:
        window._controls.set_fraction.setValue(50)  # %
        window._controls.continuous.setChecked(True)

        for _ in range(4):
            window._update()

        assert (
            abs(window._last_frame.frame.max() - 0.5 * FULL_SCALE)
            <= 0.05 * FULL_SCALE
        )
    finally:
        window._widget.close()


# --- The data folder and the settings files ----------------------------------


def _press(window: _ProfilerWindow, text: str) -> None:
    """Click the button of ``window`` that shows ``text``."""
    (button,) = [
        button
        for button in window._widget.findChildren(QtWidgets.QPushButton)
        if button.text() == text
    ]
    button.click()


@pytest.mark.parametrize(
    ("button", "subfolder", "stem", "suffix"),
    [
        ("Capture image", "captures", "beam", ".asdf"),
        ("Record", "timed_series", "series", ".asdf"),
        ("Save\N{HORIZONTAL ELLIPSIS}", "markers", "markers", ".json"),
        ("Load\N{HORIZONTAL ELLIPSIS}", "markers", None, None),
        (
            "Save settings\N{HORIZONTAL ELLIPSIS}",
            "settings",
            "settings",
            ".json",
        ),
        ("Load settings\N{HORIZONTAL ELLIPSIS}", "settings", None, None),
    ],
    ids=[
        "capture",
        "record",
        "save markers",
        "load markers",
        "save settings",
        "load settings",
    ],
)
def test_each_file_dialog_opens_in_its_subfolder_of_the_data_folder(
    tmp_path, monkeypatch, button, subfolder, stem, suffix
):
    data_folder = tmp_path / "data"
    saves = _answer_save(monkeypatch, None)
    opens = _answer_open(monkeypatch, None)
    window = _ProfilerWindow(
        SpotCamera(counts_per_second=5e5), data_folder=data_folder
    )
    try:
        window._update()

        _press(window, button)

        assert window.error is None
        folder = data_folder / subfolder
        # The dialog made its subfolder, and no other.
        assert [path.name for path in data_folder.iterdir()] == [subfolder]
        assert folder.is_dir()
        if stem is None:
            (asked,) = opens
            assert Path(asked[2]) == folder
        else:
            (asked,) = saves
            offered = Path(asked[2])
            assert offered.parent == folder
            # The name holds the date and time, such as
            # beam_20261218_143000.asdf.
            assert re.fullmatch(
                rf"{stem}_\d{{8}}_\d{{6}}{re.escape(suffix)}", offered.name
            )
    finally:
        window._widget.close()


def test_without_a_data_folder_the_dialogs_open_in_the_working_folder(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    asked = _answer_save(monkeypatch, None)
    window = _ProfilerWindow(SpotCamera(counts_per_second=5e5))
    try:
        window._update()

        window._capture()

        assert Path(asked[0][2]).parent == tmp_path / "captures"
        assert (tmp_path / "captures").is_dir()
    finally:
        window._widget.close()


def test_failing_to_make_the_data_folder_gives_a_warning_and_the_dialog_opens(
    tmp_path, monkeypatch
):
    blocker = tmp_path / "blocker.txt"
    blocker.write_text("A file, not a folder.", encoding="utf-8")
    data_folder = blocker / "data"
    warnings = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        lambda *args: warnings.append(args[2]),
    )
    asked = _answer_save(monkeypatch, None)
    window = _ProfilerWindow(SpotCamera(), data_folder=data_folder)
    try:
        window._save_markers()

        assert window.error is None
        (warning,) = warnings
        folder = data_folder / "markers"
        assert warning.startswith(f"The folder {folder} can't be made: ")
        assert Path(asked[0][2]).parent == folder
    finally:
        window._widget.close()


def test_saved_settings_load_into_a_new_window(tmp_path, monkeypatch):
    path = tmp_path / "settings.json"
    cameras: list[TurningCamera] = []

    def open_camera() -> TurningCamera:
        camera = TurningCamera(counts_per_second=5e5, gain_bounds=(0.0, 24.0))
        cameras.append(camera)
        return camera

    first = _ProfilerWindow({"spot": open_camera})
    try:
        # Each setting but the camera differs from a new window's.
        first._controls.turn.setCurrentIndex(1)  # 90 degrees
        first._controls.flip_ud.setChecked(True)
        first._controls.exposure.setValue(2.5)  # ms
        first._controls.gain.setValue(6.0)  # dB
        first._controls.averaging.setValue(3)
        first._controls.set_fraction.setValue(60)  # % of full scale
        first._controls.peak_fraction.setValue(20)  # % of full scale
        first._controls.box_radii.setValue(5.0)
        first._controls.fits.setCurrentText("Top hat")
        first._tracker.values["Top hat"]["angle_degrees"] = 10.0
        first._tracker.held["Top hat"].add("angle_degrees")
        first._controls.rms_width.setValue(20.0)  # um
        first._controls.colormaps.setCurrentText("magma")
        for box in (
            first._controls.continuous,
            first._controls.diameters,
            first._controls.residual_shown,
            first._controls.follow,
            first._controls.auto_levels,
            first._controls.log_levels,
        ):
            box.setChecked(True)
        for box in (
            first._controls.fit_beam,
            first._controls.ellipse_shown,
            first._markers_tab.markers_shown,
        ):
            box.setChecked(False)
        settings = first._settings()
        _answer_save(monkeypatch, path)

        _press(first, "Save settings\N{HORIZONTAL ELLIPSIS}")
    finally:
        first._widget.close()
        # As run() does, so the camera turns back before its region is put
        # back.
        first._cameras.closing.close()

    assert first.error is None
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "camera": "spot",
        "turn": {"rot": "90", "fliplr": False, "flipud": True},
        "exposure_milliseconds": 2.5,
        "gain_decibels": 6.0,
        "frames_averaged": 3,
        "continuous_autoexposure": True,
        "autoexpose_fraction": 0.6,
        "peak_fraction": 0.2,
        "box_radii": 5.0,
        "fit_beam": False,
        "fit": "Top hat",
        "fixed": {"angle_degrees": 10.0},
        "rms_width_micrometres": 20.0,
        "diameters": True,
        "residual": True,
        "ellipse_shown": False,
        "follow_beam": True,
        "colormap": "magma",
        "auto_colour_range": True,
        "log_colours": True,
        "markers_shown": False,
    }
    second = _ProfilerWindow({"spot": open_camera})
    try:
        _answer_open(monkeypatch, path)

        _press(second, "Load settings\N{HORIZONTAL ELLIPSIS}")

        assert second.error is None
        assert second._settings() == settings
        camera = cameras[-1]
        # Turned by 90 degrees and flipped up-down is turned by 270 degrees and
        # flipped left-right, as the camera keeps it.
        assert camera.orientation == CameraOrientation("270", fliplr=True)
        assert camera.get_exposure() == pytest.approx(2.5e-3)
        assert camera.get_gain() == pytest.approx(6.0)
        # The table shows the held angle, with its Fit box unticked.
        row = _PARAMETERS["Top hat"].index("angle_degrees")
        table = second._controls.parameter_table
        assert table.item(row, 1).text() == "10"
        assert table.item(row, 2).checkState() == _UNTICKED
    finally:
        second._widget.close()
        second._cameras.closing.close()


def test_a_settings_file_opens_its_camera_and_turns_it(tmp_path, monkeypatch):
    path = tmp_path / "settings.json"
    cameras = {
        "spot": SpotCamera,
        "turning": lambda: TurningCamera(counts_per_second=5e5),
    }
    first = _ProfilerWindow(cameras)
    try:
        first._controls.camera_box.setCurrentText("turning")
        first._controls.turn.setCurrentIndex(1)  # 90 degrees
        _answer_save(monkeypatch, path)
        first._save_settings()
    finally:
        first._widget.close()
        first._cameras.closing.close()
    second = _ProfilerWindow(cameras)
    try:
        _answer_open(monkeypatch, path)

        second._load_settings()

        assert second.error is None
        assert second._controls.camera_box.currentText() == "turning"
        assert second._cameras.camera.orientation == CameraOrientation("90")
        assert second._controls.turn.currentIndex() == 1

        # The same file again leaves the camera, its turn and the fit as they
        # are.
        second._update()
        camera, beam = second._cameras.camera, second._tracker.beam
        second._load_settings()

        assert second._cameras.camera is camera
        assert second._tracker.beam is beam
    finally:
        second._widget.close()
        second._cameras.closing.close()


# A settings file's entries for a window with one camera that can be turned,
# called "spot". Each entry but the camera and the gain differs from a new
# window's.
_OTHER_SETTINGS = {
    "camera": "spot",
    "turn": {"rot": "180", "fliplr": True, "flipud": False},
    "exposure_milliseconds": 3.0,
    "gain_decibels": 0.0,
    "frames_averaged": 4,
    "continuous_autoexposure": True,
    "autoexpose_fraction": 0.5,
    "peak_fraction": 0.3,
    "box_radii": 6.0,
    "fit_beam": False,
    "fit": "Line",
    "fixed": {"angle_degrees": 30.0},
    "rms_width_micrometres": 10.0,
    "diameters": True,
    "residual": True,
    "ellipse_shown": False,
    "follow_beam": True,
    "colormap": "gray",
    "auto_colour_range": True,
    "log_colours": True,
    "markers_shown": False,
}


def _settings_text(**changes) -> str:
    """Return :data:`_OTHER_SETTINGS` with ``changes``, as a settings file's
    text. A change to None leaves its entry out.
    """
    settings = {**_OTHER_SETTINGS, **changes}
    return json.dumps(
        {key: value for key, value in settings.items() if value is not None}
    )


def test_settings_of_a_camera_that_fails_to_open_change_nothing(
    tmp_path, monkeypatch
):
    path = tmp_path / "settings.json"
    path.write_text(_settings_text(camera="unplugged"), encoding="utf-8")
    warnings = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        lambda *args: warnings.append(args[2]),
    )
    window = _ProfilerWindow({"spot": SpotCamera, "unplugged": _unplugged})
    try:
        before = window._settings()
        _answer_open(monkeypatch, path)

        window._load_settings()

        assert window.error is None
        assert warnings == ["unplugged failed to open: No camera 14942."]
        assert window._settings() == before
    finally:
        window._widget.close()


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ("{not json", "Expecting property name enclosed in double quotes"),
        (
            _settings_text(camera="unplugged"),
            "the Camera box has no 'unplugged'",
        ),
        (
            _settings_text(
                turn={"rot": "45", "fliplr": False, "flipud": False}
            ),
            "the Turn box has no '45'",
        ),
        (_settings_text(fit="Ring"), "the Fit box has no 'Ring'"),
        (
            _settings_text(fixed={"waist": 1.0}),
            "Line has no parameter 'waist'",
        ),
        (
            _settings_text(colormap="rainbow"),
            "the Colormap box has no 'rainbow'",
        ),
        (_settings_text(box_radii=math.inf), "a number isn't finite"),
        (
            _settings_text(fixed={"angle_degrees": math.inf}),
            "a number isn't finite",
        ),
        (_settings_text(fit_beam=None), "'fit_beam'"),
        (
            _settings_text(frames_averaged=math.inf),
            "cannot convert float infinity to integer",
        ),
        (
            _settings_text(exposure_milliseconds=10**309),
            "int too large to convert to float",
        ),
        (
            _settings_text(peak_fraction=5.0),
            "peak_fraction lies outside 0 to 1",
        ),
        (
            _settings_text(frames_averaged=1000),
            "the window averages 1 to 100 frames",
        ),
    ],
    ids=[
        "not JSON",
        "camera",
        "turn",
        "fit",
        "parameter",
        "colormap",
        "infinite",
        "infinite held value",
        "missing",
        "infinite frames averaged",
        "309 digits",
        "fraction",
        "frames averaged",
    ],
)
def test_a_bad_settings_file_gives_a_warning_and_changes_nothing(
    tmp_path, monkeypatch, text, problem
):
    path = tmp_path / "settings.json"
    path.write_text(text, encoding="utf-8")
    warnings = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        lambda *args: warnings.append(args[2]),
    )
    window = _ProfilerWindow(
        {"spot": lambda: TurningCamera(counts_per_second=5e5)}
    )
    try:
        before = window._settings()
        _answer_open(monkeypatch, path)

        window._load_settings()

        assert window.error is None
        (warning,) = warnings
        assert warning.startswith(
            "settings.json holds no settings for this window: "
        )
        assert problem in warning
        assert window._settings() == before
    finally:
        window._widget.close()
        window._cameras.closing.close()


# --- The colours -------------------------------------------------------------


def _levels(window: _ProfilerWindow) -> list[tuple[float, float]]:
    """The ``(low, high)`` counts the colours span, on the image and on the
    inset.
    """
    images = window._image.image, window._image.inset_image
    return [tuple(image.getLevels()) for image in images]


def _drawn_labels(axis: pg.AxisItem) -> list[str]:
    """The tick labels that ``axis`` draws, from its low end up."""
    # The painter needs a device to measure the text on. The image must outlive
    # it.
    image = QtGui.QImage(1, 1, QtGui.QImage.Format.Format_ARGB32)
    painter = QtGui.QPainter(image)
    try:
        _, _, texts = axis.generateDrawSpecs(painter)
    finally:
        painter.end()
    return [text for _, _, text in texts]


def _grey(colour: QtGui.QColor) -> bool:
    """Return whether ``colour`` is a grey: equal red, green and blue, below
    white.
    """
    return colour.red() == colour.green() == colour.blue() < 255


def _white(colour: QtGui.QColor) -> bool:
    """Return whether ``colour`` is white."""
    return colour.getRgb()[:3] == (255, 255, 255)


def test_the_colours_span_full_scale_or_with_auto_the_brightest_pixel():
    # The spot peaks at about 100 counts, a tenth of full scale.
    window = _ProfilerWindow(SpotCamera())
    try:
        window._update()
        assert _levels(window) == [(0, FULL_SCALE)] * 2

        window._controls.auto_levels.setChecked(True)
        window._update()
        peak = window._last_frame.frame.max()
        assert peak < 0.2 * FULL_SCALE
        assert _levels(window) == [(0, peak)] * 2

        window._controls.auto_levels.setChecked(False)
        assert _levels(window) == [(0, FULL_SCALE)] * 2
    finally:
        window._widget.close()


def test_log_shows_the_counts_on_a_log_scale_until_it_is_unticked():
    # The spot peaks at about 100 counts, and most pixels read 0. The test
    # sensor is small enough that the inset shows every pixel. On a window this
    # tall, pyqtgraph's default labels the ticks between the powers of ten too.
    window = _shown(_ProfilerWindow(SpotCamera()))
    try:
        window._update()
        frame = window._last_frame.frame
        images = window._image.image, window._image.inset_image
        assert window._image.colorbar.axis.geometry().height() > 540
        window._controls.log_levels.setChecked(True)

        for image in images:
            np.testing.assert_allclose(
                image.image, np.log10(np.maximum(frame, 1.0))
            )
        assert (
            _levels(window) == [(0, pytest.approx(math.log10(FULL_SCALE)))] * 2
        )
        assert window._image.colorbar.axis.logMode
        assert _drawn_labels(window._image.colorbar.axis) == [
            "1",
            "10\N{SUPERSCRIPT ONE}",
            "10\N{SUPERSCRIPT TWO}",
            "10\N{SUPERSCRIPT THREE}",
        ]

        window._controls.auto_levels.setChecked(True)
        peak = frame.max()
        assert _levels(window) == [(0, pytest.approx(math.log10(peak)))] * 2

        window._controls.log_levels.setChecked(False)
        for image in images:
            np.testing.assert_array_equal(image.image, frame)
        assert _levels(window) == [(0, peak)] * 2
        axis = window._image.colorbar.axis
        assert not axis.logMode
        assert all(label.isdigit() for label in _drawn_labels(axis))
    finally:
        window._widget.close()


def test_residual_shows_the_frame_less_the_fit_with_0_as_the_middle_colour():
    # The spot peaks at 500 counts. The second spot peaks at 100, outside the
    # box.
    window = _ProfilerWindow(
        SpotCamera(counts_per_second=5e5, second_spot=0.2)
    )
    try:
        window._controls.residual_shown.setChecked(True)
        window._update()
        frame, analysis = window._last_frame.frame, window._last_frame.analysis

        residual = window._image.image.image
        np.testing.assert_array_equal(residual, _residual(frame, analysis))
        inside = analysis.box.crop(residual)
        assert np.abs(inside).max() < 0.01 * frame.max()
        column, row = (round(value) for value in SECOND_SPOT)
        assert residual[row, column] == pytest.approx(100, rel=0.05)
        largest = max(np.abs(inside).max(), 1.0)
        assert _levels(window) == [(-largest, largest), (0, FULL_SCALE)]
        np.testing.assert_array_equal(window._image.inset_image.image, frame)

        # While Residual is ticked, Log acts on the inset alone.
        window._controls.log_levels.setChecked(True)
        np.testing.assert_array_equal(window._image.image.image, residual)
        np.testing.assert_allclose(
            window._image.inset_image.image, np.log10(np.maximum(frame, 1.0))
        )
        top = pytest.approx(math.log10(FULL_SCALE))
        assert _levels(window) == [(-largest, largest), (0, top)]
        assert not window._image.colorbar.axis.logMode
        window._controls.log_levels.setChecked(False)

        window._controls.residual_shown.setChecked(False)
        np.testing.assert_array_equal(window._image.image.image, frame)
        assert _levels(window) == [(0, FULL_SCALE)] * 2

        window._controls.residual_shown.setChecked(True)
        np.testing.assert_array_equal(window._image.image.image, residual)
        assert _levels(window) == [(-largest, largest), (0, FULL_SCALE)]
    finally:
        window._widget.close()


def test_a_colormap_colours_the_image_the_inset_and_the_colorbar():
    window = _ProfilerWindow(SpotCamera())
    try:
        window._image.set_colormap("gray")

        colormap = window._image.colorbar.colorMap()
        assert colormap.name == "gray"
        assert window._image.image.getColorMap() is colormap
        assert window._image.inset_image.getColorMap() is colormap
    finally:
        window._widget.close()


def test_both_pages_take_the_windows_background_and_text_colours():
    window = _ProfilerWindow(SpotCamera())
    try:
        palette = window._widget.palette()
        background = palette.color(QtGui.QPalette.ColorRole.Window)
        text = palette.color(QtGui.QPalette.ColorRole.WindowText)
        for plot in (window._image.plot, window._series_page.time_plot):
            graphics = plot.scene().views()[0]
            assert graphics.backgroundBrush().color() == background
            axes = [
                item.getAxis(name)
                for item in graphics.ci.items
                if isinstance(item, pg.PlotItem)
                for name in ("left", "bottom", "right", "top")
            ]
            assert axes
            assert all(axis.pen().color() == text for axis in axes)
            assert all(axis.textPen().color() == text for axis in axes)
    finally:
        window._widget.close()


def test_the_fit_and_the_inset_show_in_grey_and_white():
    window = _ProfilerWindow(SpotCamera())
    try:
        assert _grey(window._image.inset_view.opts["pen"].color())
        for fitted in (window._image.fitted_x, window._image.fitted_y):
            pen = fitted.opts["pen"]
            assert _grey(pen.color())
            assert pen.style() == QtCore.Qt.PenStyle.DashLine
        assert _white(window._image.inset_centre.opts["brush"].color())
        page = window._series_page
        for dots in (page._time_points, page._scatter_points):
            assert _white(dots.opts["brush"].color())
    finally:
        window._widget.close()


def test_the_box_a_drag_draws_is_grey_on_every_plot():
    window = _ProfilerWindow(SpotCamera())
    try:
        page = window._series_page
        plots = (
            window._image.plot,
            window._image.profile_plot_x,
            window._image.profile_plot_y,
            page.time_plot,
            page.scatter_plot,
        )
        for plot in plots:
            box = plot.vb.rbScaleBox
            assert _grey(box.pen().color())
            # The fill lets the image show through.
            fill = box.brush().color()
            assert _grey(fill)
            assert 0 < fill.alpha() < 255
    finally:
        window._widget.close()


def test_the_dark_look_lasts_while_the_window_is_open():
    app = pg.mkQApp()
    style, palette = app.style().objectName(), app.palette()
    font, sheet = app.font(), app.styleSheet()
    role = QtGui.QPalette.ColorRole
    almost_black, light_grey = (
        QtGui.QColor(30, 30, 30),
        QtGui.QColor(230, 230, 230),
    )
    # A style other than Fusion, so the test sees the style come back.
    app.setStyle("Windows")
    try:
        with _dark_look():
            # Qt wraps the application's style in one for the style sheet, and
            # the wrapper holds the style as its child.
            assert (
                app.style().findChild(QtWidgets.QStyle).objectName()
                == "fusion"
            )
            assert app.palette().color(role.Window) == almost_black
            assert app.palette().color(role.WindowText) == light_grey
            assert (app.font().family(), app.font().pointSize()) == (
                "Segoe UI",
                9,
            )
            assert "QPushButton" in app.styleSheet()
            window = _shown(_ProfilerWindow(SpotCamera()))
            try:
                for plot in (
                    window._image.plot,
                    window._series_page.time_plot,
                ):
                    graphics = plot.scene().views()[0]
                    assert graphics.backgroundBrush().color() == almost_black
                    assert (
                        plot.getAxis("bottom").textPen().color() == light_grey
                    )
                # Below its last row, the panel shows the window's colour, as
                # the image's plots do around their edge. The grab counts
                # device pixels.
                image = window._widget.grab().toImage()
                panel = window._controls.numbers.parentWidget()
                graphics = window._image.plot.scene().views()[0]
                for widget, x, y in (
                    (panel, 5, panel.height() - 5),
                    (graphics, 2, 2),
                ):
                    point = widget.mapTo(window._widget, QtCore.QPoint(x, y))
                    pixel = point * image.devicePixelRatio()
                    assert image.pixelColor(pixel) == almost_black
            finally:
                window._widget.close()

        assert app.style().objectName() == "windows"
        assert app.palette().color(role.Window) == palette.color(role.Window)
        assert app.font() == font
        assert app.styleSheet() == sheet
    finally:
        app.setStyle(style)
        app.setPalette(palette)


def test_the_style_sheet_finds_its_icons():
    app = pg.mkQApp()
    with _dark_look():
        icons = re.findall(r"url\((.+?)\)", app.styleSheet())

        assert icons
        assert all(QtCore.QFile.exists(icon) for icon in icons)


def test_the_window_shows_the_profilers_logo():
    window = _ProfilerWindow(SpotCamera())
    try:
        # The offscreen screen's device pixel ratio is 1.04, so the image can
        # be a pixel wider than asked.
        image = window._widget.windowIcon().pixmap(32, 32).toImage()

        # The beam's peak is bright, and the corner lies outside the rounded
        # square.
        centre = image.pixelColor(image.width() // 2, image.height() // 2)
        assert centre.value() > 200
        assert image.pixelColor(0, 0).alpha() == 0
    finally:
        window._widget.close()


@pytest.mark.skipif(
    sys.platform != "win32", reason="the taskbar is Windows' own"
)
def test_the_window_sends_its_icon_again_once_its_taskbar_button_exists():
    button_made = ctypes.windll.user32.RegisterWindowMessageW(
        "TaskbarButtonCreated"
    )
    sent = []

    def make_buttons() -> None:
        widget = _profiler()
        widget.setWindowIcon = sent.append
        window = int(widget.winId())
        # Windows' message for the window's button, then for another window's
        # button, then another message for the window.
        messages = (
            (window, button_made),
            (window + 1, button_made),
            (window, 1),
        )
        for hwnd, message in messages:
            native = wintypes.MSG(hWnd=hwnd, message=message)
            QtCore.QAbstractEventDispatcher.instance().filterNativeEvent(
                QtCore.QByteArray(b"windows_generic_MSG"),
                ctypes.addressof(native),
            )
        widget.close()

    profile_beam(SpotCamera(actions={1: make_buttons}))

    assert len(sent) == 1


def test_a_pressed_click_button_turns_graphite():
    camera = SpotCamera(counts_per_second=5e5, second_spot=0.4)
    graphite = QtGui.QColor(110, 110, 115)
    with _dark_look():
        window = _shown(_ProfilerWindow(camera))

        def graphite_buttons() -> list[bool]:
            # A pixel left of each button's text, halfway down.
            controls = window._controls
            buttons = (
                controls.track_button,
                controls.marker_button,
                controls.lines_button,
            )
            images = [button.grab().toImage() for button in buttons]
            return [
                image.pixelColor(4, image.height() // 2) == graphite
                for image in images
            ]

        try:
            window._update()
            QtWidgets.QApplication.processEvents()
            window._controls.lines_button.click()
            window._controls.track_button.click()

            assert graphite_buttons() == [True, False, True]

            # Track spot pops out after its click.
            _click_at(
                window,
                *pixel_to_metres(SECOND_SPOT, camera.pixel_size, SENSOR),
            )

            assert graphite_buttons() == [False, False, True]

            window._controls.lines_button.click()

            assert graphite_buttons() == [False] * 3
        finally:
            window._widget.close()


# --- The simulated camera ----------------------------------------------------


def _run_main(monkeypatch, run_name: str | None = None) -> dict[str, object]:
    """Run the module that ``python -m hologradpy.beam_profiler`` runs, and
    return its globals.

    - If ``run_name`` is "__main__", the module opens the profiler, as python
      -m does.
    - If ``run_name`` is None, the module runs under its own name, and opens no
      window.

    runpy compiles the module through the tests' jaxtyping import hook, but
    caches the code where Python looks outside the tests too. Outside the
    tests, that code raises a KeyError, so the run caches nothing.
    """
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    return runpy.run_module("hologradpy.beam_profiler", run_name=run_name)


def test_the_simulated_camera_sees_the_gratings_first_order(monkeypatch):
    # The pointing jitter and the shot noise both draw torch's random numbers.
    torch.manual_seed(0)
    camera = _run_main(monkeypatch)["_simulated_camera"]()
    frame = camera.get_averaged_image()
    beam = None
    for _ in range(2):  # Each time from the last fit, as the window does.
        beam = _analyse(
            frame, camera.pixel_size, camera.max_pixel_value, None, beam
        ).beam

    # The pointing jitters by 2 um, so the centre lies within 5 of its standard
    # deviations.
    assert (beam.shift_x, beam.shift_y) == pytest.approx(
        (-200e-6, 150e-6), abs=10e-6
    )
    # The radius is wavelength * focal length / (pi * 0.8 mm) = 41.3 um. The
    # SLM's edge cuts the beam off at twice its radius, and widens the spot by
    # 0.9 %.
    assert beam.beam_radius_major == pytest.approx(41.3e-6, rel=0.02)
    assert 0.5 < beam.intensity / camera.max_pixel_value < 0.8


def test_the_simulated_beams_centre_jitters_by_2_um_from_frame_to_frame(
    monkeypatch,
):
    torch.manual_seed(0)
    camera = _run_main(monkeypatch)["_simulated_camera"]()
    beam = None
    centres = []
    for _ in range(30):  # Each frame from the last fit, as the window does.
        frame = camera.get_averaged_image()
        beam = _analyse(
            frame, camera.pixel_size, camera.max_pixel_value, None, beam
        ).beam
        centres.append((beam.shift_x, beam.shift_y))

    # 30 frames give a standard deviation to about 13 %, so 1.2 to 2.8 um is
    # about 3 standard errors. A still beam's centre scatters by 0.02 um.
    spread_x, spread_y = np.std(centres, axis=0, ddof=1)
    assert 1.2e-6 < spread_x < 2.8e-6
    assert 1.2e-6 < spread_y < 2.8e-6


def test_python_m_opens_the_profiler_on_the_simulated_camera(monkeypatch):
    pg.mkQApp()
    labels = []

    def read_and_close() -> None:
        labels.extend(
            label.text()
            for label in _profiler().findChildren(QtWidgets.QLabel)
        )
        _close()

    # The reading waits 1.5 s from the window's start, not from the bench's
    # build.
    QtCore.QTimer.singleShot(
        0, lambda: QtCore.QTimer.singleShot(1500, read_and_close)
    )

    _run_main(monkeypatch, "__main__")

    assert (
        "Simulated camera\n300 \N{MULTIPLICATION SIGN} 400 pixels of 3.45 "
        "\N{MICRO SIGN}m\nFull scale 1023" in labels
    )
    assert any("Gaussian fit" in text for text in labels)
