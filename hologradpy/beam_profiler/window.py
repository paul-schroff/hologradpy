"""The beam profiler's window, which :func:`profile_beam` opens."""

from __future__ import annotations

import html
import math
import os
import sys
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from numpy.typing import ArrayLike, NDArray
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

from ..grids import metres_to_pixel
from ..hardware import Camera, as_camera
from ..hardware.camera import CameraData
from ..profiles.gaussian import GaussianBeam
from ..roi import ROI
from ..visualizer import INTENSITY_CMAP
from .camera_settings import _CameraMixin
from .capture import _CaptureMixin
from .controls import _ControlsMixin
from .fitting import (
    _FITS,
    _analyse,
    _Analysis,
    _fit_function,
    _FitFunction,
    _Line,
    _TopHat,
    _unfitted,
)
from .image_view import _ImageViewMixin
from .look import _LOOK, _dark_look, _taskbar_icon_filter
from .markers import _Marker, _MarkersMixin, _offset_text
from .panel_text import _beam_text, _counts_text, _line_text, _own_text, _top_hat_text
from .timed_series import (
    _REDRAW_INTERVAL,
    TimedSeries,
    _Recording,
    _recording_text,
    _samples_per_second,
    _SeriesPage,
    _TimedSeriesMixin,
)

# Updates the update rate is measured over.
_RATE_UPDATES = 10


def profile_beam(
    camera: Camera | Mapping[str, Callable[[], Camera]],
    fits: Mapping[str, Callable[..., ArrayLike]] | None = None,
    data_folder: str | os.PathLike | None = None,
) -> None:
    """Show ``camera`` live in a window, track the beam, and return when the window is
    closed.

    Args:
        camera: The camera, or a mapping of names to functions that each open a camera.
            The window opens the mapping's first camera. A driver that
            :func:`~hologradpy.hardware.as_native.as_camera` wraps is accepted.
        fits: The user's fit functions, by their names in the Fit box. Each takes x and
            y in micrometres from the Gaussian fit's centre, then its parameters by
            their names, and returns the counts above the background. A parameter
            starts at its default, or at 1. For example, a ring::

                from hologradpy.profiles.amplitude import gaussian_ring

                def ring(x, y, amplitude=500.0, radius=100.0, width=20.0):
                    return gaussian_ring(x, y, 0.0, 0.0, radius, width, amplitude)

                profile_beam(camera, fits={"Ring": ring})

        data_folder: The folder that the file dialogs open in, each in its own
            subfolder: Capture image in captures, Record in timed_series, the Markers
            tab in markers and the Settings tab in settings. A dialog makes its
            subfolder. If None, the working folder.

    Raises:
        ValueError: ``camera`` is an empty mapping, or a function of ``fits`` fails
            its check, for example with a parameter named ``peak``.
    """
    with _dark_look():
        window = _ProfilerWindow(camera, fits, data_folder)
        window.run()
    if window.error is not None:
        raise window.error


class _ProfilerWindow(
    _ImageViewMixin,
    _ControlsMixin,
    _MarkersMixin,
    _CameraMixin,
    _CaptureMixin,
    _TimedSeriesMixin,
):
    """The window of :func:`profile_beam`. An exception in an update or a control closes
    the window, and :attr:`error` keeps it.
    """

    def __init__(
        self,
        camera: Camera | Mapping[str, Callable[[], Camera]],
        fits: Mapping[str, Callable[..., ArrayLike]] | None = None,
        data_folder: str | os.PathLike | None = None,
    ) -> None:
        # The user's fit functions, by name.
        self._functions: dict[str, _FitFunction] = {
            name: _fit_function(name, function)
            for name, function in (fits or {}).items()
        }
        # Each fit's parameters' values, and the keys of those that the Parameters
        # table holds, by the fit's name. The window's own fits have no values until
        # they find a beam. A function starts at its defaults.
        self._values: dict[str, dict[str, float]] = {fit: {} for fit in _FITS}
        self._values.update(
            (name, dict(function.starts)) for name, function in self._functions.items()
        )
        self._held: dict[str, set[str]] = {fit: set() for fit in self._values}
        pg.mkQApp()
        self.error: Exception | None = None
        # The functions that open each camera, by name. The window closes the cameras
        # of a mapping, and leaves a camera passed in open.
        if isinstance(camera, Mapping):
            self._openers = dict(camera)
            self._owned = True
        else:
            camera = as_camera(camera)
            name = getattr(camera, "name", type(camera).__name__)
            self._openers = {name: lambda: camera}
            self._owned = False
        if not self._openers:
            raise ValueError("profile_beam got an empty mapping, and no camera.")
        self._fit = _FITS[0]
        self._update_times: deque[float] = deque(maxlen=_RATE_UPDATES + 1)
        self._start: tuple[float, float] | None = None
        self._beam: GaussianBeam | _TopHat | _Line | None = None
        self._box: ROI | None = None
        self._frame: NDArray[np.float64] | None = None
        self._analysis: _Analysis | None = None
        # When the last frame was taken, and the camera with the frame's exposure and
        # gain.
        self._frame_time: datetime | None = None
        self._frame_camera_data: CameraData | None = None
        # The sensor's rectangle in micrometres, once a camera is shown.
        self._sensor: QtCore.QRectF | None = None
        # The open camera's markers, and the markers of each camera by name.
        self._markers: list[_Marker] = []
        self._camera_markers: dict[str, list[_Marker]] = {}
        self._recording: _Recording | None = None
        self._series: TimedSeries | None = None
        # False while Stop has closed the camera.
        self._camera_open = False
        self._redrawn = -math.inf
        # The folder that the file dialogs open in, with a subfolder per kind of file.
        self._data_folder = Path.cwd() if data_folder is None else Path(data_folder)
        self._message = ""

        self._widget = QtWidgets.QWidget()
        self._widget.setWindowTitle("Beam profiler")
        self._widget.setWindowIcon(QtGui.QIcon(str(_LOOK / "logo.svg")))
        self._widget.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
        self._widget.resize(1350, 900)
        self._pages = QtWidgets.QTabWidget()
        QtWidgets.QVBoxLayout(self._widget).addWidget(self._pages)
        profiler = QtWidgets.QWidget()
        profiler_layout = QtWidgets.QHBoxLayout(profiler)
        profiler_layout.addWidget(self._build_graphics(), stretch=1)
        profiler_layout.addWidget(self._build_panel())
        self._pages.addTab(profiler, "Beam profiler")
        self._series_page = _SeriesPage()
        self._pages.addTab(self._series_page.widget, "Timed series")
        self._series_page.set_keys(self._keys())
        self._pages.currentChanged.connect(self._guarded(self._show_series))
        self._series_page.plot_box.currentIndexChanged.connect(
            self._guarded(self._show_series)
        )
        self._series_page.record.clicked.connect(self._guarded(self._record))
        self._set_colormap(INTENSITY_CMAP)

        self._timer = QtCore.QTimer(self._widget)
        self._timer.timeout.connect(self._guarded(self._update))
        self._open_camera(next(iter(self._openers)))

    def run(self) -> None:
        """Show the window, and update it until it is closed."""
        # A loop of its own, which ends when the window is deleted on closing, so a
        # figure left open elsewhere doesn't keep this function waiting.
        loop = QtCore.QEventLoop()
        self._widget.destroyed.connect(loop.quit)
        self._widget.show()
        app = QtCore.QCoreApplication.instance()
        icon_filter = None
        if sys.platform == "win32":
            icon_filter = _taskbar_icon_filter(self._widget)
            app.installNativeEventFilter(icon_filter)
        self._timer.start(0)
        try:
            loop.exec()
        finally:
            if icon_filter is not None:
                app.removeNativeEventFilter(icon_filter)
            try:
                if self._recording is not None:
                    recording, self._recording = self._recording, None
                    recording.finish()
            finally:
                self._closing.close()

    def _guarded(self, slot: Callable[..., None]) -> Callable[..., None]:
        """Return ``slot`` wrapped for Qt. An exception closes the window, and
        :attr:`error` keeps it.
        """

        def run(*args) -> None:
            if self.error is not None:
                return
            try:
                slot(*args)
            except Exception as error:  # profile_beam raises it again.
                self.error = error
                self._widget.close()

        return run

    def _update(self) -> None:
        """Take a new frame, fit it, take a step of the continuous autoexposure, keep a
        sample of the recording, and draw the open page.

        - If Fit beam is unticked, don't fit the frame.
        """
        camera = self._camera
        # Continuous autoexposure changes the exposure and the gain after the frame. So
        # the frame keeps the exposure and the gain read before it.
        exposure, gain = camera.get_exposure(), camera.get_gain()
        frame = camera.get_averaged_image(averaging=self._averaging.value())
        taken = datetime.now()
        clock = time.perf_counter()
        width = self._rms_width.value() * 1e-6
        rms_width = width if width > 0 else None
        function = self._functions.get(self._fit)
        if self._fit_beam.isChecked():
            analysis = _analyse(
                frame,
                camera.pixel_size,
                camera.max_pixel_value,
                self._start,
                self._beam,
                self._fit if function is None else function,
                rms_width,
                peak_fraction=self._peak_fraction.value() / 100,
                box_radii=self._box_radii.value(),
                values=self._values[self._fit],
                held=self._held[self._fit],
            )
        else:
            analysis = _unfitted(frame, camera.pixel_size)
        if analysis.parameters is not None:
            held = self._held[self._fit]
            self._values[self._fit].update(
                (key, value)
                for key, value in analysis.parameters.items()
                if key not in held
            )
        self._frame, self._analysis = frame, analysis
        self._frame_time = taken
        self._frame_camera_data = replace(
            self._camera_data, exposure=float(exposure), gain=float(gain)
        )
        self._beam, self._box = analysis.beam, analysis.box
        self._update_times.append(clock)
        if self._continuous.isChecked() and self._recording is None:
            self._expose_continuously(frame, analysis.box)
        if self._recording is not None:
            self._sample(clock, frame, analysis)
        if self._pages.currentIndex() == 0:
            self._show_frame(frame, analysis, rms_width)
        elif self._recording is not None and clock - self._redrawn >= _REDRAW_INTERVAL:
            self._redrawn = clock
            self._show_series()
            self._series_page.status.setText(_recording_text(self._recording, clock))

    def _show_numbers(self, *_) -> None:
        """Show the last frame's numbers in the panel. Before the first frame, show
        none.
        """
        if self._analysis is not None:
            self._numbers.setText(self._numbers_text(self._analysis))

    def _show_sizes(self, diameters: bool) -> None:
        """Give the beam's 1/e^2 diameters, twice its radii, or its radii, in the panel,
        the Parameters table and on the Timed series page.
        """
        self._show_numbers()
        self._show_parameters()
        self._series_page.set_diameters(diameters)
        self._show_series()

    def _numbers_text(self, analysis: _Analysis) -> str:
        """Return the panel's numbers: the fit's numbers, "No beam", "Fit failed" or
        "Fitting off".

        - If the Offset from box holds a marker, add the fit's centre less the marker's
          position.
        - If Diameters is ticked, give the beam's 1/e^2 diameters.
        - If Fit beam is unticked, return "Fitting off".
        - If the fit failed after the window found the beam, return "Fit failed".
        """
        if not self._fit_beam.isChecked():
            return "<b>Fitting off</b>"
        beam = analysis.beam
        if beam is None:
            return "<b>No beam</b>"
        if analysis.fitted is None:
            return "<b>Fit failed</b>"
        function = self._functions.get(self._fit)
        milliseconds = self._frame_camera_data.equivalent_exposure * 1e3
        power, _ = analysis.numbers["power"]
        per_ms = (
            ("Peak per ms", _counts_text(beam.intensity / milliseconds)),
            ("Power per ms", _counts_text(power / milliseconds)),
        )
        diameters = self._diameters.isChecked()
        if function is not None:
            # A function of the user's has no peak of its own.
            text = _own_text(
                function.name, analysis.numbers, function.parameters, per_ms[1:]
            )
        elif isinstance(beam, _TopHat):
            text = _top_hat_text(beam, analysis.plateau_rms, per_ms)
        elif isinstance(beam, _Line):
            text = _line_text(beam, analysis.plateau_rms, per_ms, diameters)
        else:
            text = _beam_text(beam, per_ms, diameters)
        marker = self._offset_marker()
        if marker is not None:
            text += _offset_text(beam, marker)
        return text

    def _status_text(self, frame: NDArray) -> str:
        """Return the status line: the peak, the update rate, a warning for a saturated
        frame, the recording's progress, and the last file saved.
        """
        camera = self._camera
        lines = [f"Peak {float(np.max(frame)):.0f} of {camera.max_pixel_value}"]
        rate = _samples_per_second(self._update_times)
        if rate is not None:
            lines.append(f"{rate:.1f} updates/s")
        if camera.overexposed:
            lines.append('<span style="color: red">Saturated</span>')
        if self._recording is not None:
            lines.append(_recording_text(self._recording, time.perf_counter()))
        if self._message:
            lines.append(html.escape(self._message))
        return "<br>".join(lines)

    def _clicked(self, event) -> None:
        """Act on a left click on the sensor, by the pressed click button.

        - If Track spot is pressed, release it, and start at the spot under the click.
        - If Add marker... is pressed, release it, and add a marker at the click.
        - If Profile lines is pressed, cross the lines at the click.
        - If no button is pressed, do nothing.
        """
        view = self._plot.vb
        position = event.scenePos()
        if event.button() != QtCore.Qt.MouseButton.LeftButton:
            return
        if not view.sceneBoundingRect().contains(position):
            return
        point = view.mapSceneToView(position)
        x, y = point.x() * 1e-6, point.y() * 1e-6
        camera_data = self._camera_data
        column, row = metres_to_pixel(
            (x, y), camera_data.pixel_size, camera_data.resolution
        )
        height, width = camera_data.resolution
        if not (-0.5 <= column < width - 0.5 and -0.5 <= row < height - 0.5):
            return
        if self._track_button.isChecked():
            self._track_button.setChecked(False)
            self._start = (column, row)
            self._beam = None
        elif self._marker_button.isChecked():
            # Out before the dialog opens, so that Cancel leaves it out too.
            self._marker_button.setChecked(False)
            self._add_marker(x, y)
        elif self._lines_button.isChecked():
            self._place_cross(column, row)
            self._show_profiles()

    def _release_other(self, pressed: bool, other) -> None:
        """Release ``other`` if its partner was ``pressed``. Track spot and Add
        marker... each arm one click, and a click does one thing.
        """
        if pressed:
            other.setChecked(False)

    def _set_fit(self, fit: str) -> None:
        """Fit ``fit`` from the next update on, starting at the box's centre.

        - If the last fit or ``fit`` is a function of the user's, keep tracking the last
          Gaussian beam.
        """
        own = fit in self._functions or self._fit in self._functions
        self._fit = fit
        if not (own and isinstance(self._beam, GaussianBeam)):
            if self._box is not None:
                top, bottom, left, right = self._box.to_bounds()
                self._start = ((left + right - 1) / 2, (top + bottom - 1) / 2)
            self._beam = None
        self._show_parameters()
        self._set_controls_enabled()
        self._offer_keys()

    def _set_fitting(self, fitting: bool) -> None:
        """Start fitting at the brightest spot from the next update on, or stop fitting,
        and forget the last fit and its box.

        - If ``fitting`` is False, release Track spot.
        """
        self._start = self._beam = self._box = None
        if not fitting:
            self._track_button.setChecked(False)
        self._set_controls_enabled()

    def _ask_save(
        self, title: str, subfolder: str, stem: str, suffix: str, file_filter: str
    ) -> Path | None:
        """Return the file a save dialog chooses, starting in ``subfolder`` of the data
        folder with the date and time after ``stem``.

        - If the chosen name doesn't end in ``suffix``, add it.
        - If the dialog is cancelled, return None.
        """
        folder = self._data_subfolder(subfolder)
        default = folder / f"{stem}_{datetime.now():%Y%m%d_%H%M%S}{suffix}"
        name, _ = QtWidgets.QFileDialog.getSaveFileName(
            self._widget, title, str(default), file_filter
        )
        if not name:
            return None
        path = Path(name)
        if path.suffix.lower() != suffix:
            path = path.with_name(path.name + suffix)
        return path

    def _ask_open(self, title: str, subfolder: str, file_filter: str) -> Path | None:
        """Return the file an open dialog chooses, starting in ``subfolder`` of the data
        folder.

        - If the dialog is cancelled, return None.
        """
        folder = self._data_subfolder(subfolder)
        name, _ = QtWidgets.QFileDialog.getOpenFileName(
            self._widget, title, str(folder), file_filter
        )
        return Path(name) if name else None

    def _data_subfolder(self, name: str) -> Path:
        """Make the data folder's subfolder ``name``, and return it.

        - If the subfolder can't be made, show a warning, and return it all the same.
        """
        folder = self._data_folder / name
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            self._warn(f"The folder {folder} can't be made: {error}")
        return folder

    def _warn(self, text: str) -> None:
        """Show ``text`` in a warning box."""
        QtWidgets.QMessageBox.warning(self._widget, "Beam profiler", text)
