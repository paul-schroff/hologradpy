"""Timed series of a beam's fits, recorded by
:func:`~hologradpy.beam_profiler.window.profile_beam`.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from numpy.typing import NDArray
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

from ..datasets.stores import CaptureStore
from ..grids import metres_to_pixel
from ..hardware.camera import CameraData
from ..roi import ROI
from ..serialization import SaveableRecord, record_type
from .fitting import (
    _FIT_KEYS,
    _OWN_KEYS,
    _SHAPES,
    _Analysis,
    _ellipse_outline,
    _sample_numbers,
    _within_half_turn,
)
from .panel_text import _table

# Each number a recording keeps, by key: label, unit on the page, and the unit's size
# in SI units.
_NUMBERS = {
    "centre_x": ("Centre x", "\N{MICRO SIGN}m", 1e-6),
    "centre_y": ("Centre y", "\N{MICRO SIGN}m", 1e-6),
    "peak": ("Peak", "counts", 1.0),
    "power": ("Power", "counts", 1.0),
    "beam_radius_major": ("Major radius", "\N{MICRO SIGN}m", 1e-6),
    "beam_radius_minor": ("Minor radius", "\N{MICRO SIGN}m", 1e-6),
    "beam_radius_x": ("Radius along x", "\N{MICRO SIGN}m", 1e-6),
    "beam_radius_y": ("Radius along y", "\N{MICRO SIGN}m", 1e-6),
    "angle_degrees": ("Angle", "\N{DEGREE SIGN}", 1.0),
    "plateau_width_x": ("Plateau along x", "\N{MICRO SIGN}m", 1e-6),
    "plateau_width_y": ("Plateau along y", "\N{MICRO SIGN}m", 1e-6),
    "shoulder_radius_x": ("Shoulder along x", "\N{MICRO SIGN}m", 1e-6),
    "shoulder_radius_y": ("Shoulder along y", "\N{MICRO SIGN}m", 1e-6),
    "plateau_width": ("Plateau length", "\N{MICRO SIGN}m", 1e-6),
    "shoulder_radius": ("Shoulder", "\N{MICRO SIGN}m", 1e-6),
    "beam_radius": ("Radius across", "\N{MICRO SIGN}m", 1e-6),
    "rms_error": ("RMS error", "%", 1e-2),
}
# Labels of the 1/e^2 radii as diameters, while Diameters is ticked.
_DIAMETERS = {
    "beam_radius_major": "Major diameter",
    "beam_radius_minor": "Minor diameter",
    "beam_radius_x": "Diameter along x",
    "beam_radius_y": "Diameter along y",
    "beam_radius": "Diameter across",
}
# Least time between the page's redraws during a recording, in seconds.
_REDRAW_INTERVAL = 1.0
# Fraction of the asked rate below which the status names the asked rate.
_SHORT_RATE = 0.95
# The width of the page's controls, in screen pixels.
_SERIES_CONTROLS_WIDTH = 290
# The outline and the fill of the box that a drag draws on a plot.
_DRAG_OUTLINE = (180, 180, 180)
_DRAG_FILL = (180, 180, 180, 60)


@record_type("timed_series")
@dataclass(frozen=True, eq=False)
class TimedSeries(SaveableRecord):
    """A beam's fits over a recording of
    :func:`~hologradpy.beam_profiler.window.profile_beam`.

    ``values`` and ``errors`` hold one array per number of the fit, with one entry per
    sample, in SI units. A sample without a beam holds NaN. The numbers' keys are:

    - Every fit: ``centre_x`` and ``centre_y`` from the sensor's centre with y up, and
      ``peak`` and ``power`` in counts.
    - Gaussian: ``beam_radius_major``, ``beam_radius_minor``, ``beam_radius_x``,
      ``beam_radius_y`` and ``angle_degrees``.
    - Top hat: ``plateau_width_x``, ``plateau_width_y``, ``shoulder_radius_x``,
      ``shoulder_radius_y``, ``angle_degrees`` and ``rms_error``.
    - Line: ``plateau_width``, ``shoulder_radius``, ``beam_radius``, ``angle_degrees``
      and ``rms_error``.
    - A fit of the user's: ``centre_x``, ``centre_y`` and ``power``, then each parameter
      by its name, in the function's units.

    Attributes:
        fit: "Gaussian", "Top hat", "Line" or the name of a fit of the user's.
        start: When the recording started.
        rate: The samples per second that were asked for.
        camera_data: The camera's geometry, exposure and gain.
        frames_averaged: The frames each sample averages.
        peak_fraction: No beam below, as a fraction of full scale.
        box_radii: The Gaussian box, in the beam's radii.
        region: The part of the sensor that each stored frame shows.
        times: Each sample's time from the start, in seconds.
        values: Each number's values, by its key.
        errors: Each number's standard deviations from the fit, by its key. ``power``,
            ``rms_error`` and held numbers have NaN.
        rms_width: The width of the plateau the RMS error covered, in metres, or None
            for the fitted plateau.
        fixed: The value of each parameter that the Parameters table held, by its key.
    """

    fit: str
    start: datetime
    rate: float
    camera_data: CameraData
    frames_averaged: int
    peak_fraction: float
    box_radii: float
    region: ROI
    times: NDArray[np.float64]
    values: dict[str, NDArray[np.float64]]
    errors: dict[str, NDArray[np.float64]]
    rms_width: float | None = None
    fixed: dict[str, float] = field(default_factory=dict)


class _Recording:
    """A recording in progress."""

    def __init__(
        self,
        path: Path,
        duration: float,
        keys: tuple[str, ...],
        series: TimedSeries,
    ) -> None:
        self.path = Path(path)
        self.duration = float(duration)
        self.keys = keys
        self._series = series
        self._next = 0.0
        self._times: list[float] = []
        self._values: dict[str, list[float]] = {key: [] for key in keys}
        self._errors: dict[str, list[float]] = {key: [] for key in keys}
        self._part = self.path.with_suffix(".part" + self.path.suffix)
        region = series.region
        self._store = CaptureStore.capture(
            self._part, series, frame_shape=(region.height, region.width)
        )
        self._started = time.perf_counter()

    @property
    def rate(self) -> float:
        """The samples per second that were asked for."""
        return self._series.rate

    @property
    def samples(self) -> int:
        """The number of samples so far."""
        return len(self._times)

    def elapsed(self, clock: float) -> float:
        """Return the seconds from the start to ``clock``."""
        return clock - self._started

    def ended(self, clock: float) -> bool:
        """Return whether the recording's duration has passed at ``clock``."""
        return self.elapsed(clock) >= self.duration

    def due(self, clock: float) -> bool:
        """Return whether an update at ``clock`` is sampled."""
        return self.elapsed(clock) >= self._next

    def add(
        self,
        clock: float,
        frame: NDArray,
        numbers: dict[str, tuple[float, float]],
    ) -> None:
        """Keep a sample of the stored part of ``frame`` and of ``numbers``, with NaN
        for each number that ``numbers`` lacks.
        """
        elapsed = self.elapsed(clock)
        self._store.append(self._series.region.crop(frame))
        self._times.append(elapsed)
        for key in self.keys:
            value, error = numbers.get(key, (math.nan, math.nan))
            self._values[key].append(float(value))
            self._errors[key].append(float(error))
        self._next = (math.floor(elapsed * self.rate) + 1) / self.rate

    def rate_reached(self) -> float | None:
        """Return the samples per second so far, or None before two samples."""
        return _samples_per_second(self._times)

    def series(self) -> TimedSeries:
        """Return the samples so far as a :class:`TimedSeries`."""
        return replace(
            self._series,
            times=np.array(self._times, dtype=np.float64),
            values={key: np.array(self._values[key]) for key in self.keys},
            errors={key: np.array(self._errors[key]) for key in self.keys},
        )

    def finish(self) -> TimedSeries | None:
        """Write the file at ``path``, delete the temporary file, and return the series.

        - If the recording holds no sample, write nothing, and return None.
        """
        self._store.close()
        series = self.series()
        if self.samples:
            region = series.region
            with CaptureStore.open(self._part) as part, CaptureStore.capture(
                self.path, series, frame_shape=(region.height, region.width)
            ) as final:
                for index in range(len(part)):
                    final.append(part.read(index)["camera_image"])
        self._part.unlink()
        return series if self.samples else None


def _recording_text(recording: _Recording, clock: float) -> str:
    """Return the status of ``recording`` at ``clock``: its time so far, and the rate
    it reaches.

    - If the rate reached falls below 95 % of the rate asked for, add the rate asked
      for.
    """
    elapsed = min(recording.elapsed(clock), recording.duration)
    text = f"Recording: {elapsed:.0f} s of {recording.duration:.0f}"
    rate = recording.rate_reached()
    if rate is not None:
        text += f", {rate:.2f} samples/s"
        if rate < _SHORT_RATE * recording.rate:
            text += f" ({recording.rate:g} asked)"
    return text


def _saved_text(path: Path, series: TimedSeries | None) -> str:
    """Return the status after a recording ends: the file and its samples.

    - If ``series`` is None, return that nothing was recorded.
    """
    if series is None:
        return "Nothing recorded: no update came before the end."
    count = series.times.size
    rate = _samples_per_second(series.times)
    if rate is not None:
        return f"Saved {path.name}: {count} samples at {rate:.2f} samples/s."
    return f"Saved {path.name}: {count} sample."


def _samples_per_second(times: Sequence[float] | NDArray[np.float64]) -> float | None:
    """Return the samples per second of the sample ``times`` in seconds.

    - If the times span no time, return None.
    """
    if len(times) < 2 or times[-1] <= times[0]:
        return None
    return (len(times) - 1) / (times[-1] - times[0])


def _decimals(value: float) -> int:
    """Return how many decimals round ``value`` at its second significant digit.

    - If ``value`` is 0, return 0.
    """
    if value == 0:
        return 0
    return max(0, 1 - math.floor(math.log10(abs(value))))


def _mean_and_deviation(values: NDArray[np.float64], unit: str) -> str:
    """Return the mean and the standard deviation of the finite ``values`` with
    ``unit``, rounded at the deviation's second significant digit.

    - If one value is finite, return it alone.
    - If no value is finite, return "no beam".
    """
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return "no beam"
    mean = float(finite.mean())
    if finite.size == 1:
        return f"{mean:.4g} {unit}".strip()
    deviation = float(finite.std(ddof=1))
    if deviation == 0:
        return f"{mean:.4g} \N{PLUS-MINUS SIGN} 0 {unit}".strip()
    decimals = _decimals(deviation)
    return (
        f"{mean:.{decimals}f} \N{PLUS-MINUS SIGN} {deviation:.{decimals}f} {unit}"
    ).strip()


@dataclass(frozen=True)
class _Spread:
    """The 1 sigma ellipse of a scatter of points, with its long axis at
    ``angle_degrees`` from x.
    """

    centre_x: float
    centre_y: float
    major: float
    minor: float
    angle_degrees: float

    def outline(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return ``(x, y)`` points on the ellipse, closed."""
        return _ellipse_outline(
            self.centre_x, self.centre_y, self.major, self.minor, self.angle_degrees
        )


def _spread(x: NDArray[np.float64], y: NDArray[np.float64]) -> _Spread | None:
    """Return the 1 sigma ellipse of the points ``(x, y)`` with finite x and y.

    - If fewer than two points are finite, return None.
    """
    finite = np.isfinite(x) & np.isfinite(y)
    if np.count_nonzero(finite) < 2:
        return None
    x, y = x[finite], y[finite]
    variances, axes = np.linalg.eigh(np.cov(x, y))
    # eigh sorts the variances from the smallest, so the long axis comes last. Rounding
    # can leave a zero variance slightly negative.
    minor, major = np.sqrt(np.clip(variances, 0.0, None))
    along_x, along_y = axes[:, 1]
    angle = math.degrees(math.atan2(along_y, along_x))
    return _Spread(
        float(x.mean()),
        float(y.mean()),
        float(major),
        float(minor),
        _within_half_turn(angle),
    )


def _rounded(value: float) -> str:
    """Return ``value`` rounded at its second significant digit, like the +/- values."""
    return f"{value:.{_decimals(value)}f}"


def _number(key: str, diameters: bool) -> tuple[str, str, float]:
    """Return the label of the number ``key``, its unit on the page, and the SI units in
    one of that unit.

    - If ``_NUMBERS`` lacks ``key``, return the key, no unit and 1.
    - If ``diameters`` is True and the number is a radius, return the diameter's label
      and half the SI units.
    """
    label, unit, scale = _NUMBERS.get(key, (key, "", 1.0))
    if diameters and key in _DIAMETERS:
        return _DIAMETERS[key], unit, scale / 2
    return label, unit, scale


def _statistics_text(
    series: TimedSeries, key: str, spread: _Spread | None, diameters: bool
) -> str:
    """Return the statistics of ``series`` as HTML: the samples, Centre x and Centre y,
    the centres' 1 sigma ellipse ``spread`` and mean fit errors, and ``key``.

    - If ``spread`` is None, leave out the ellipse's row.
    - If no sample has fit errors of its centre, leave out the fit errors' row.
    - If ``diameters`` is True and ``key`` is a radius, give its diameter.
    """
    count = series.times.size
    missing = int(np.count_nonzero(~np.isfinite(series.values["centre_x"])))
    rows = []
    for name in dict.fromkeys(("centre_x", "centre_y", key)):
        label, unit, scale = _number(name, diameters)
        rows.append((label, _mean_and_deviation(series.values[name] / scale, unit)))
    centre_rows = []
    if spread is not None:
        text = (
            f"{_rounded(spread.major)} and {_rounded(spread.minor)} \N{MICRO SIGN}m, "
            f"{round(spread.angle_degrees)}\N{DEGREE SIGN}"
        )
        centre_rows.append(("1\N{GREEK SMALL LETTER SIGMA} ellipse", text))
    errors = [series.errors[name] / 1e-6 for name in ("centre_x", "centre_y")]
    if all(np.isfinite(error).any() for error in errors):
        error_x, error_y = (float(np.nanmean(error)) for error in errors)
        centre_rows.append(
            (
                "Fit error",
                f"{_rounded(error_x)} and {_rounded(error_y)} \N{MICRO SIGN}m",
            )
        )
    # After Centre x and Centre y, the first two rows.
    rows[2:2] = centre_rows
    return (
        f"<b>{count} samples</b>, {missing} without a beam"
        f"{_table(None, tuple(rows))}"
        "\N{PLUS-MINUS SIGN} is the standard deviation over the samples."
    )


def _match_window(graphics) -> None:
    """Draw the pyqtgraph ``graphics`` in the window's colours."""
    palette = graphics.palette()
    graphics.setBackground(palette.color(QtGui.QPalette.ColorRole.Window))
    text = palette.color(QtGui.QPalette.ColorRole.WindowText)
    for item in graphics.ci.items:
        if isinstance(item, pg.PlotItem):
            for name in ("left", "bottom", "right", "top"):
                axis = item.getAxis(name)
                axis.setPen(text)
                axis.setTextPen(text)
            box = item.vb.rbScaleBox
            box.setPen(pg.mkPen(_DRAG_OUTLINE))
            box.setBrush(pg.mkBrush(_DRAG_FILL))


class _SeriesPage:
    """The Timed series page of the profiler's window."""

    def __init__(self) -> None:
        self.widget = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(self.widget)
        graphics = pg.GraphicsLayoutWidget()
        layout.addWidget(graphics, stretch=1)
        self.time_plot = graphics.addPlot(row=0, col=0)
        self.time_plot.setLabel("bottom", "Time from the start (s)")
        self.scatter_plot = graphics.addPlot(row=1, col=0)
        self.scatter_plot.setAspectLocked(True)
        self.scatter_plot.setLabel("bottom", "Centre x (\N{MICRO SIGN}m)")
        self.scatter_plot.setLabel("left", "Centre y (\N{MICRO SIGN}m)")
        for plot in (self.time_plot, self.scatter_plot):
            plot.vb.setMouseMode(pg.ViewBox.RectMode)
            plot.showGrid(x=True, y=True, alpha=0.2)
        bars = pg.mkPen((150, 150, 150), width=1)
        dots = pg.mkBrush("w")
        self._time_bars = pg.ErrorBarItem(pen=bars)
        self._time_curve = pg.PlotCurveItem(
            pen=pg.mkPen("w", width=1), connect="finite"
        )
        self._time_points = pg.ScatterPlotItem(size=5, pen=None, brush=dots)
        self._scatter_bars = pg.ErrorBarItem(pen=bars)
        self._scatter_points = pg.ScatterPlotItem(size=6, pen=None, brush=dots)
        # In solid white, to show on the dark background.
        self._scatter_ellipse = pg.PlotCurveItem(pen=pg.mkPen("w", width=2))
        for item in (self._time_bars, self._time_curve, self._time_points):
            self.time_plot.addItem(item)
        for item in (self._scatter_bars, self._scatter_points, self._scatter_ellipse):
            self.scatter_plot.addItem(item)
        _match_window(graphics)

        self.rate = QtWidgets.QDoubleSpinBox()
        self.rate.setRange(0.001, 100.0)
        self.rate.setDecimals(3)
        self.rate.setValue(1.0)
        self.rate.setSuffix(" /s")
        self.rate.setStepType(
            QtWidgets.QAbstractSpinBox.StepType.AdaptiveDecimalStepType
        )
        self.duration = QtWidgets.QDoubleSpinBox()
        self.duration.setRange(1.0, 86400.0)
        self.duration.setDecimals(0)
        self.duration.setValue(60.0)
        self.duration.setSuffix(" s")
        self.duration.setStepType(
            QtWidgets.QAbstractSpinBox.StepType.AdaptiveDecimalStepType
        )
        self.record = QtWidgets.QPushButton("Record")
        self.plot_box = QtWidgets.QComboBox()
        # The window's Diameters box sets this through set_diameters().
        self._diameters = False
        self._statistics = QtWidgets.QLabel()
        self._statistics.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self._statistics.setWordWrap(True)
        self.status = QtWidgets.QLabel()
        self.status.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.status.setWordWrap(True)
        controls = QtWidgets.QFormLayout()
        controls.addRow("Rate", self.rate)
        controls.addRow("Duration", self.duration)
        controls.addRow(self.record)
        controls.addRow("Plot", self.plot_box)
        panel = QtWidgets.QWidget()
        panel.setFixedWidth(_SERIES_CONTROLS_WIDTH)
        panel_layout = QtWidgets.QVBoxLayout(panel)
        panel_layout.addLayout(controls)
        panel_layout.addWidget(self._statistics)
        panel_layout.addWidget(self.status)
        panel_layout.addStretch(1)
        layout.addWidget(panel)

    def set_keys(self, keys: tuple[str, ...]) -> None:
        """Offer the numbers ``keys`` in the Plot box. Keep the chosen number if it is
        among them.
        """
        chosen = self.plot_box.currentData()
        self.plot_box.blockSignals(True)
        self.plot_box.clear()
        for key in keys:
            self.plot_box.addItem(_number(key, self._diameters)[0], key)
        self.plot_box.setCurrentIndex(max(self.plot_box.findData(chosen), 0))
        self.plot_box.blockSignals(False)

    def set_diameters(self, diameters: bool) -> None:
        """Give a beam's 1/e^2 diameters, twice its radii, or its radii."""
        self._diameters = diameters
        box = self.plot_box
        for index in range(box.count()):
            box.setItemText(index, _number(box.itemData(index), diameters)[0])

    def show(self, series: TimedSeries | None) -> None:
        """Draw ``series``: the chosen number against time with its errors, the
        centres with their errors and their 1 sigma ellipse, and the statistics.

        - If ``series`` is None or lacks the chosen number, clear the plots.
        - If fewer than two samples have a beam, draw no ellipse.
        """
        key = self.plot_box.currentData()
        if series is None or key not in series.values:
            for item in (
                self._time_curve,
                self._time_points,
                self._scatter_points,
                self._scatter_ellipse,
            ):
                item.setData([], [])
            for bars in (self._time_bars, self._scatter_bars):
                bars.setVisible(False)
            self._statistics.setText("")
            return
        label, unit, scale = _number(key, self._diameters)
        self.time_plot.setLabel("left", f"{label} ({unit})" if unit else label)
        times = series.times
        values = series.values[key] / scale
        errors = series.errors[key] / scale
        finite = np.isfinite(values)
        self._time_curve.setData(times, values)
        self._time_points.setData(times[finite], values[finite])
        barred = finite & np.isfinite(errors)
        self._time_bars.setVisible(bool(barred.any()))
        if barred.any():
            self._time_bars.setData(
                x=times[barred],
                y=values[barred],
                top=errors[barred],
                bottom=errors[barred],
            )
        x, y = (series.values[name] / 1e-6 for name in ("centre_x", "centre_y"))
        error_x, error_y = (
            series.errors[name] / 1e-6 for name in ("centre_x", "centre_y")
        )
        finite = np.isfinite(x) & np.isfinite(y)
        self._scatter_points.setData(x[finite], y[finite])
        barred = finite & np.isfinite(error_x) & np.isfinite(error_y)
        self._scatter_bars.setVisible(bool(barred.any()))
        if barred.any():
            self._scatter_bars.setData(
                x=x[barred],
                y=y[barred],
                left=error_x[barred],
                right=error_x[barred],
                top=error_y[barred],
                bottom=error_y[barred],
            )
        spread = _spread(x, y)
        ellipse = ([], []) if spread is None else spread.outline()
        self._scatter_ellipse.setData(*ellipse)
        self._statistics.setText(
            _statistics_text(series, key, spread, self._diameters)
        )


class _TimedSeriesMixin:
    """The timed series of the profiler's window: recording, sampling and showing
    them.

    Its methods read these attributes from the window's other parts:

    - The open camera: ``_camera`` and ``_camera_data``.
    - The chosen fit: ``_fit`` and ``_functions``.
    - The pages: ``_pages`` and ``_series_page``.
    - The image's ``_plot``, and the widgets of the controls.
    """

    def _sample(
        self, clock: float, frame: NDArray[np.float64], analysis: _Analysis
    ) -> None:
        """Keep the update at ``clock`` as a sample of the recording if one is due.

        - If the recording's duration has passed, stop it instead.
        """
        recording = self._recording
        if recording.ended(clock):
            self._stop_recording()
        elif recording.due(clock):
            numbers = _sample_numbers(analysis, self._fit)
            recording.add(clock, frame, numbers)

    def _keys(self) -> tuple[str, ...]:
        """The numbers that a recording of the chosen fit keeps."""
        function = self._functions.get(self._fit)
        if function is not None:
            return _OWN_KEYS + function.parameters
        return _FIT_KEYS[self._fit]

    def _offer_keys(self) -> None:
        """Offer the chosen fit's numbers in the Plot box, unless the page shows a
        recorded series.
        """
        if self._series is None and self._recording is None:
            self._series_page.set_keys(self._keys())

    def _record(self, *_) -> None:
        """Start a recording into a file that a save dialog chooses, or stop the one
        that runs.

        - If the dialog is cancelled, record nothing.
        """
        if self._recording is not None:
            self._stop_recording()
            return
        path = self._ask_save(
            "Record a timed series", "timed_series", "series", ".asdf", "asdf (*.asdf)"
        )
        if path is None:
            return
        keys = self._keys()
        empty = np.zeros(0)
        width = self._rms_width.value() * 1e-6
        series = TimedSeries(
            fit=self._fit,
            start=datetime.now(),
            rate=self._series_page.rate.value(),
            camera_data=CameraData.from_camera(self._camera),
            frames_averaged=self._averaging.value(),
            peak_fraction=self._peak_fraction.value() / 100,
            box_radii=self._box_radii.value(),
            region=self._view_region(),
            times=empty,
            values={key: empty for key in keys},
            errors={key: empty for key in keys},
            rms_width=width if self._fit in _SHAPES and width > 0 else None,
            fixed=self._fixed(),
        )
        try:
            recording = _Recording(
                path, self._series_page.duration.value(), keys, series
            )
        except OSError as error:
            self._warn(f"Recording failed: {error}")
            return
        self._recording = recording
        self._series = None
        self._redrawn = -math.inf
        self._series_page.set_keys(keys)
        self._series_page.show(None)
        for plot in (self._series_page.time_plot, self._series_page.scatter_plot):
            plot.enableAutoRange()
        self._series_page.status.setText(
            _recording_text(recording, time.perf_counter())
        )
        self._set_controls_enabled()

    def _stop_recording(self) -> None:
        """End the recording, write its file, and show its series on the Timed series
        page.
        """
        recording, self._recording = self._recording, None
        self._series = recording.finish()
        self._series_page.status.setText(_saved_text(recording.path, self._series))
        self._series_page.show(self._series)
        self._set_controls_enabled()

    def _view_region(self) -> ROI:
        """Return the pixels of the shown frame with centres in the view's rectangle,
        within the sensor.
        """
        view = self._plot.vb.viewRect()
        camera_data = self._camera_data
        corners = (
            metres_to_pixel(
                (x * 1e-6, y * 1e-6),
                camera_data.pixel_size,
                camera_data.resolution,
            )
            for x, y in ((view.left(), view.top()), (view.right(), view.bottom()))
        )
        (first_column, first_row), (last_column, last_row) = corners
        height, width = camera_data.resolution
        left, right = sorted((first_column, last_column))
        top, bottom = sorted((first_row, last_row))
        left = min(max(math.ceil(left), 0), width - 1)
        top = min(max(math.ceil(top), 0), height - 1)
        right = min(max(math.floor(right), left), width - 1)
        bottom = min(max(math.floor(bottom), top), height - 1)
        return ROI.from_bounds(top, bottom + 1, left, right + 1)

    def _show_series(self, *_) -> None:
        """Draw the series that is recorded, or the last one, if the Timed series page
        is open.
        """
        if self._pages.currentIndex() != 1:
            return
        recording = self._recording
        series = self._series if recording is None else recording.series()
        self._series_page.show(series)
