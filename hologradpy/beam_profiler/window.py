"""The beam profiler's window, which :func:`profile_beam` opens."""

from __future__ import annotations

import math
import os
import sys
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from numpy.typing import ArrayLike, NDArray
from pyqtgraph.GraphicsScene import GraphicsScene
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets, isQObjectAlive

from ..datasets.stores import CaptureStore
from ..grids import metres_to_pixel, pixel_to_metres
from ..hardware import Camera, CameraOrientation
from ..hardware.camera import CameraData
from .cameras import _Cameras
from .capture import BeamCapture
from .controls import _Controls
from .fitting import _SHAPES, _Analysis, _longer_side, _sample_numbers
from .image_view import _ImagePlots
from .look import _LOOK, _dark_look, _taskbar_icon_filter
from .markers import (
    _Marker,
    _MarkerList,
    _markers_json,
    _read_markers,
    _reoriented,
)
from .markers_tab import _MarkersTab
from .panel_text import _device_text, _numbers_text, _status_text
from .settings import _read_settings, _settings_json, _WindowSettings
from .timed_series import (
    _REDRAW_INTERVAL,
    TimedSeries,
    _Recording,
    _recording_text,
    _samples_per_second,
    _saved_text,
    _SeriesPage,
)
from .tracking import _BeamTracker, _FitLimits

# Updates the update rate is measured over.
_RATE_UPDATES = 10


def profile_beam(
    camera: Camera | Mapping[str, Callable[[], Camera]],
    fits: Mapping[str, Callable[..., ArrayLike]] | None = None,
    data_folder: str | os.PathLike | None = None,
) -> None:
    """Show ``camera`` live in a window, track the beam, and return when the
    window is closed.

    Args:
        camera: The camera, or a mapping of names to functions that each open a
            camera. The window opens the mapping's first camera. A driver that
            :func:`~hologradpy.hardware.as_native.as_camera` wraps is accepted.
        fits: The user's fit functions, by their names in the Fit box. Each
            takes x and y in micrometres from the Gaussian fit's centre, then
            its parameters by their names, and returns the counts above the
            background. A parameter starts at its default, or at 1. For
            example, a ring::

                from hologradpy.profiles.amplitude import gaussian_ring

                def ring(x, y, amplitude=500.0, radius=100.0, width=20.0):
                    return gaussian_ring(
                        x, y, 0.0, 0.0, radius, width, amplitude
                    )

                profile_beam(camera, fits={"Ring": ring})

        data_folder: The folder that the file dialogs open in, each in its own
            subfolder: Capture image in captures, Record in timed_series, the
            Markers tab in markers and the Settings tab in settings. A dialog
            makes its subfolder. If None, the working folder.

    Raises:
        ValueError: ``camera`` is an empty mapping, or a function of ``fits``
            fails its check, for example with a parameter named ``peak``.
    """
    with _dark_look():
        window = _ProfilerWindow(camera, fits, data_folder)
        window.run()


@dataclass(frozen=True, eq=False)
class _AnalysedFrame:
    """A frame that the window took, with its analysis.

    Attributes:
        frame: The frame, averaged over the number of frames in Frames
            averaged.
        analysis: What the fit found in the frame.
        time: When the frame was taken.
        camera_data: The geometry of the frames shown, at the frame's exposure
            and gain.
    """

    frame: NDArray[np.float64]
    analysis: _Analysis
    time: datetime
    camera_data: CameraData


class _ProfilerWindow:
    """The window of :func:`profile_beam`. An exception in an update or a
    control closes the window. :attr:`error` keeps it, and :meth:`run` raises
    it.
    """

    def __init__(
        self,
        camera: Camera | Mapping[str, Callable[[], Camera]],
        fits: Mapping[str, Callable[..., ArrayLike]] | None = None,
        data_folder: str | os.PathLike | None = None,
    ) -> None:
        self._tracker = _BeamTracker(fits)
        self._app = pg.mkQApp()
        self.error: Exception | None = None
        # The loop that run() updates the window in, while it runs.
        self._loop: QtCore.QEventLoop | None = None
        self._cameras = _Cameras(camera)
        self._update_times: deque[float] = deque(maxlen=_RATE_UPDATES + 1)
        self._last_frame: _AnalysedFrame | None = None
        self._marker_list = _MarkerList()
        self._recording: _Recording | None = None
        self._series: TimedSeries | None = None
        self._redrawn = -math.inf
        # The folder that the file dialogs open in, with a subfolder per kind
        # of file.
        self._data_folder = (
            Path.cwd() if data_folder is None else Path(data_folder)
        )
        self._message = ""

        self._widget = QtWidgets.QWidget()
        self._widget.setWindowTitle("Beam profiler")
        self._widget.setWindowIcon(QtGui.QIcon(str(_LOOK / "logo.svg")))
        self._widget.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
        self._widget.resize(1350, 900)
        # Before the controls, since an exception in a control stops the timer.
        self._timer = QtCore.QTimer(self._widget)
        self._timer.timeout.connect(self._guarded(self._update))
        self._image = _ImagePlots(self._guarded)
        scene = self._image.graphics.scene()
        # A GraphicsView makes its pyqtgraph scene when it is made.
        assert isinstance(scene, GraphicsScene)
        scene.sigMouseClicked.connect(self._guarded(self._clicked))
        self._markers_tab = _MarkersTab()
        markers_tab = self._markers_tab
        for signal, slot in (
            (markers_tab.mark_beam.clicked, self._mark_beam_centre),
            (markers_tab.markers_shown.toggled, self._draw_markers),
            (markers_tab.marker_table.itemChanged, self._edit_marker),
            (markers_tab.remove_button.clicked, self._remove_markers),
            (markers_tab.save_button.clicked, self._save_markers),
            (markers_tab.load_button.clicked, self._load_markers),
            (markers_tab.offset_from.currentIndexChanged, self._choose_offset),
        ):
            signal.connect(self._guarded(slot))
        self._controls = _Controls(
            self._guarded,
            markers_tab.widget,
            list(self._cameras.openers),
            self._tracker.fit_names,
        )
        controls = self._controls
        for signal, slot in (
            (controls.lines_button.toggled, self._show_lines),
            (controls.colormaps.currentTextChanged, self._image.set_colormap),
            (controls.auto_levels.toggled, self._show_levels),
            (controls.log_levels.toggled, self._redraw_frame),
            (controls.exposure.valueChanged, self._set_exposure),
            (controls.gain.valueChanged, self._set_gain),
            (controls.continuous.toggled, self._set_controls_enabled),
            (controls.autoexpose_button.clicked, self._autoexpose),
            (controls.run_button.clicked, self._stop_or_start),
            (controls.capture_button.clicked, self._capture),
            (controls.fit_beam.toggled, self._set_fitting),
            (controls.fits.currentTextChanged, self._set_fit),
            (controls.parameter_table.itemChanged, self._edit_parameter),
            (controls.diameters.toggled, self._show_sizes),
            (controls.residual_shown.toggled, self._redraw_frame),
            (controls.ellipse_shown.toggled, self._image.ellipse.setVisible),
            (controls.camera_box.currentTextChanged, self._choose_camera),
            (controls.turn.currentIndexChanged, self._reorient),
            (controls.flip_lr.toggled, self._reorient),
            (controls.flip_ud.toggled, self._reorient),
            (controls.box_radii.valueChanged, self._image.show_box),
            (controls.save_settings_button.clicked, self._save_settings),
            (controls.load_settings_button.clicked, self._load_settings),
        ):
            signal.connect(self._guarded(slot))
        self._show_parameters()
        self._pages = QtWidgets.QTabWidget()
        QtWidgets.QVBoxLayout(self._widget).addWidget(self._pages)
        profiler = QtWidgets.QWidget()
        profiler_layout = QtWidgets.QHBoxLayout(profiler)
        profiler_layout.addWidget(self._image.graphics, stretch=1)
        profiler_layout.addWidget(controls.widget)
        self._pages.addTab(profiler, "Beam profiler")
        self._series_page = _SeriesPage()
        self._pages.addTab(self._series_page.widget, "Timed series")
        self._series_page.set_keys(self._tracker.recorded_keys())
        self._pages.currentChanged.connect(self._guarded(self._show_series))
        self._series_page.plot_box.currentIndexChanged.connect(
            self._guarded(self._show_series)
        )
        self._series_page.record.clicked.connect(self._guarded(self._record))
        self._open_camera(self._cameras.name)

    def run(self) -> None:
        """Show the window, and update it until it is closed.

        Raises:
            Exception: The exception from an update or a control that closed
                the window. If the clean-up fails after it, the clean-up's
                exception is raised, with this one as its context.
        """
        # A loop of its own, which ends when the window is deleted on closing,
        # so a figure left open elsewhere doesn't keep this function waiting.
        loop = QtCore.QEventLoop()
        self._widget.destroyed.connect(loop.quit)
        self._widget.show()
        icon_filter = None
        if sys.platform == "win32":
            icon_filter = _taskbar_icon_filter(self._widget)
            self._app.installNativeEventFilter(icon_filter)
        self._timer.start(0)
        self._loop = loop
        try:
            loop.exec()
            if self.error is not None:
                raise self.error
        finally:
            self._loop = None
            # An exception ends the loop with the window still open.
            if isQObjectAlive(self._widget):
                self._widget.close()
            if icon_filter is not None:
                self._app.removeNativeEventFilter(icon_filter)
            try:
                if self._recording is not None:
                    recording, self._recording = self._recording, None
                    recording.finish()
            finally:
                # Exited as a with block exits, so an exception from the
                # clean-up has the exception raised above as its context.
                self._cameras.closing.__exit__(*sys.exc_info())

    def _guarded(self, slot: Callable[..., None]) -> Callable[..., None]:
        """Return ``slot`` wrapped for Qt. An exception stops the updates and
        closes the window, and :attr:`error` keeps the first one.

        - If :meth:`run` is updating the window, end its loop, and let it close
          the window. Qt deletes a window's dialogs with the window, so the
          window closes after any dialog open over it has returned.
        """

        def run(*args) -> None:
            if self.error is not None:
                return
            try:
                slot(*args)
            except Exception as error:  # run() raises it again.
                if self.error is None:
                    self.error = error
                self._timer.stop()
                if self._loop is None:
                    self._widget.close()
                else:
                    self._loop.quit()

        return run

    # The update, and the drawing of the Beam profiler page.
    def _update(self) -> None:
        """Take a new frame, fit it, take a step of the continuous
        autoexposure, keep a sample of the recording, and draw the open page.

        - If Fit beam is unticked, don't fit the frame.
        """
        frame, camera_data = self._cameras.take_frame(
            self._controls.averaging.value()
        )
        taken = datetime.now()
        clock = time.perf_counter()
        limits = self._controls.fit_limits
        analysis = self._analyse_frame(frame, limits)
        self._last_frame = _AnalysedFrame(frame, analysis, taken, camera_data)
        self._update_times.append(clock)
        if self._controls.continuous.isChecked() and self._recording is None:
            set_fraction = self._controls.set_fraction.value() / 100
            if self._cameras.camera.adjust_exposure(
                frame, set_fraction=set_fraction, roi=analysis.box
            ):
                self._show_exposure()
        if self._recording is not None:
            self._sample(self._recording, clock, frame, analysis)
        if self._pages.currentIndex() == 0:
            self._show_frame(frame, analysis, limits.rms_width)
        elif (
            self._recording is not None
            and clock - self._redrawn >= _REDRAW_INTERVAL
        ):
            self._redrawn = clock
            self._show_series()
            self._series_page.status.setText(
                _recording_text(self._recording, clock)
            )

    def _analyse_frame(
        self, frame: NDArray[np.float64], limits: _FitLimits
    ) -> _Analysis:
        """Fit the chosen fit to ``frame`` within ``limits``, and return the
        analysis. The fit reads the camera's geometry as the window shows it,
        so a closed camera's last frame can be fitted again.

        - If Fit beam is unticked, don't fit the frame.
        """
        return self._tracker.analyse(
            frame,
            self._cameras.geometry,
            self._controls.fit_beam.isChecked(),
            limits,
        )

    def _show_frame(
        self,
        frame: NDArray[np.float64],
        analysis: _Analysis,
        rms_width: float | None,
    ) -> None:
        """Draw the Beam profiler page: the frame, its fit and the status."""
        self._show_analysis(frame, analysis, rms_width)
        self._show_status(frame)

    def _show_analysis(
        self,
        frame: NDArray[np.float64],
        analysis: _Analysis,
        rms_width: float | None,
    ) -> None:
        """Draw ``frame`` and its fit on the image, and show the fit's values
        in the Parameters table and its numbers in the panel. Enable Mark beam
        if the fit found a beam.

        - If Follow beam is ticked, centre the view on the beam.
        """
        # A function of the user's keeps the Gaussian beam that tracks it,
        # undrawn, as does a failed fit.
        ellipse_drawn = (
            analysis.fitted is not None and self._tracker.function is None
        )
        self._image.show_frame(
            frame,
            analysis,
            self._controls.image_options,
            rms_width,
            ellipse_drawn,
        )
        self._show_parameter_values()
        beam = analysis.beam
        self._markers_tab.mark_beam.setEnabled(beam is not None)
        self._show_numbers()
        if beam is not None and self._controls.follow.isChecked():
            self._image.centre_on(beam)

    def _redraw_frame(self, *_) -> None:
        """Redraw the shown frame in the image and the inset, and span their
        colours.
        """
        self._image.redraw(self._controls.image_options)

    def _show_levels(self, *_) -> None:
        """Span the colours of the image and of the inset."""
        self._image.show_levels(self._controls.image_options)

    def _show_lines(self, lines: bool) -> None:
        """Show the profile ``lines``, or hide them, and draw the profiles.

        - If ``lines`` is True, cross the lines at the beam's centre, or at the
          sensor's centre without a beam.
        """
        beam = self._tracker.beam
        centre = (0.0, 0.0) if beam is None else (beam.shift_x, beam.shift_y)
        self._image.show_lines(lines, centre)

    def _draw_markers(self, *_) -> None:
        """Draw each ticked marker on the image and in the inset.

        - If the Show markers box is unticked, draw none.
        """
        shown = self._markers_tab.markers_shown.isChecked()
        self._image.show_markers(
            [
                marker
                for marker in self._marker_list.markers
                if shown and marker.shown
            ]
        )

    def _show_numbers(self, *_) -> None:
        """Show the last frame's numbers in the panel. Before the first frame,
        show none.
        """
        last = self._last_frame
        if last is not None:
            self._controls.numbers.setText(
                _numbers_text(
                    last.analysis,
                    self._controls.fit_beam.isChecked(),
                    self._tracker.function,
                    last.camera_data.equivalent_exposure,
                    self._controls.diameters.isChecked(),
                    self._marker_list.offset_marker,
                )
            )

    def _show_status(self, frame: NDArray[np.float64]) -> None:
        """Show the status line of ``frame`` below the numbers."""
        camera = self._cameras.camera
        progress = None
        if self._recording is not None:
            progress = _recording_text(self._recording, time.perf_counter())
        self._controls.status.setText(
            _status_text(
                float(np.max(frame)),
                camera.max_pixel_value,
                _samples_per_second(self._update_times),
                camera.overexposed,
                progress,
                self._message,
            )
        )

    def _show_sizes(self, diameters: bool) -> None:
        """Give the beam's 1/e^2 diameters, twice its radii, or its radii, in
        the panel, the Parameters table and on the Timed series page.
        """
        self._show_numbers()
        self._show_parameters()
        self._series_page.set_diameters(diameters)
        self._show_series()

    # A click on the image.
    def _clicked(self, event) -> None:
        """Act on a left click on the sensor, by the pressed click button.

        - If Track spot is pressed, release it, and start at the spot under the
          click.
        - If Add marker... is pressed, release it, and add a marker at the
          click.
        - If Profile lines is pressed, cross the lines at the click.
        - If no button is pressed, do nothing.
        """
        point = self._image.sensor_point(event)
        if point is None:
            return
        geometry = self._cameras.geometry
        column, row = metres_to_pixel(
            point, geometry.pixel_size, geometry.resolution
        )
        if self._controls.track_button.isChecked():
            self._controls.track_button.setChecked(False)
            self._tracker.start_at(column, row)
        elif self._controls.marker_button.isChecked():
            # Out before the dialog opens, so that Cancel leaves it out too.
            self._controls.marker_button.setChecked(False)
            self._add_marker(*point)
        elif self._controls.lines_button.isChecked():
            self._image.place_cross(column, row)
            self._image.show_profiles()

    # The fit.
    def _set_fit(self, fit: str) -> None:
        """Fit ``fit`` to the shown frame and from the next update on, starting
        at the box's centre.

        - If the last fit or ``fit`` is a function of the user's, keep tracking
          the last Gaussian beam.
        - Before the first frame, fit nothing until the next update.
        """
        self._tracker.choose(fit)
        self._show_parameters()
        self._set_controls_enabled()
        self._offer_keys()
        last = self._last_frame
        if last is not None:
            # After Stop no update follows, so the shown frame is fitted here.
            limits = self._controls.fit_limits
            analysis = self._analyse_frame(last.frame, limits)
            self._last_frame = replace(last, analysis=analysis)
            self._show_analysis(last.frame, analysis, limits.rms_width)

    def _set_fitting(self, fitting: bool) -> None:
        """Start fitting at the brightest spot from the next update on, or stop
        fitting, and forget the last fit and its box.

        - If ``fitting`` is False, release Track spot.
        """
        self._tracker.restart()
        if not fitting:
            self._controls.track_button.setChecked(False)
        self._set_controls_enabled()

    def _show_parameters(self) -> None:
        """List the chosen fit's parameters in the Parameters table, with their
        values and Fit boxes.
        """
        tracker = self._tracker
        self._controls.show_parameters(
            tracker.parameter_keys(),
            tracker.function is not None,
            tracker.values[tracker.fit],
            tracker.held[tracker.fit],
        )

    def _show_parameter_values(self) -> None:
        """Show the last fit's values of the fitted parameters in the
        Parameters table.
        """
        tracker = self._tracker
        self._controls.show_parameter_values(
            tracker.values[tracker.fit], tracker.held[tracker.fit]
        )

    def _edit_parameter(self, item: QtWidgets.QTableWidgetItem) -> None:
        """Take a change of the Parameters table's ``item``: a Fit box, or a
        typed value.
        """
        row, column = item.row(), item.column()
        key, _, scale = self._controls.table_rows[row]
        if column == 2:
            held = item.checkState() != QtCore.Qt.CheckState.Checked
            self._tracker.hold(key, held)
        elif column == 1:
            try:
                value = float(item.text())
            except ValueError:
                value = math.nan
            if math.isfinite(value):
                self._tracker.set_value(key, value * scale)
        self._show_parameters()

    def _set_controls_enabled(self, *_) -> None:
        """Grey out the controls that a recording holds fixed while it runs,
        and the exposure and the gain while continuous autoexposure runs.
        """
        free = self._recording is None
        controls = self._controls
        camera_open = self._cameras.is_open
        controls.set_enabled(
            not free,
            camera_open,
            self._cameras.opened is not None,
            self._tracker.fit in _SHAPES,
        )
        page = self._series_page
        page.rate.setEnabled(free)
        page.duration.setEnabled(free)
        fitting = controls.fit_beam.isChecked()
        page.record.setEnabled((camera_open and fitting) or not free)
        page.record.setText("Record" if free else "Stop")

    # The camera.
    def _open_camera(self, name: str) -> None:
        """Open the camera called ``name``, and fit the window to it, with its
        markers, the Turn box at 0 degrees and the flips unticked.

        - If the camera or the window fails, close the camera, and raise the
          error.
        """
        self._cameras.open(name)
        try:
            self._marker_list.take(name)
            self._controls.set_turn_boxes(CameraOrientation())
            self._show_camera()
            self._set_controls_enabled()
        except BaseException:
            self._cameras.close()
            raise

    def _reopen_camera(self) -> None:
        """Open the camera that Stop closed, with the turn and the flips of the
        Settings tab and the exposure and the gain of the Camera tab. Keep the
        view, the fit and the markers.

        - If the camera or the window fails, close the camera, and raise the
          error.
        """
        controls = self._controls
        self._cameras.reopen(
            controls.turn_box_orientation,
            controls.exposure.value() / 1e3,
            controls.gain.value(),
        )
        try:
            self._show_exposure()
            self._set_controls_enabled()
        except BaseException:
            self._cameras.close()
            raise

    def _choose_camera(self, name: str) -> None:
        """Close the open camera, open the camera called ``name``, and show a
        frame of it.

        - If ``name`` fails to open, open the old camera again, and show a
          warning.
        """
        old = self._cameras.name
        self._marker_list.keep(old, self._unturned_markers())
        self._cameras.close()
        try:
            self._open_camera(name)
        except Exception as error:
            # Before the warning, since the window keeps updating behind it.
            self._open_camera(old)
            self._warn(f"{name} failed to open: {error}")
        self._update()

    def _reorient(self, *_) -> None:
        """Mount the open camera with the turn and the flips of the Settings
        tab, counted from the orientation it opened in. Move the markers, and
        the centres and the angles of the window's own fits, with the image.
        Fit the window to the camera, and show a frame.

        - If the camera can't be reoriented, show a warning, set the Turn box
          to 0 degrees and untick the flips.
        - If the turn swaps x and y, and a fit holds one coordinate of its
          centre, hold the other coordinate.
        """
        try:
            before, after = self._cameras.reorient(
                self._controls.turn_box_orientation
            )
        except NotImplementedError as error:
            self._controls.set_turn_boxes(CameraOrientation())
            self._warn(f"{self._cameras.name} can't be reoriented: {error}")
            return
        camera = self._cameras.camera
        self._marker_list.reorient(camera, before, after)
        self._tracker.reorient(camera, before, after)
        self._show_camera()
        self._update()

    def _show_camera(self) -> None:
        """Fit the window to the open camera, and start the fit again at the
        brightest spot.
        """
        camera = self._cameras.camera
        # The last frame has the old camera's geometry.
        self._last_frame = None
        self._image.set_geometry(
            self._cameras.geometry,
            camera.max_pixel_value,
            camera.saturation_level,
        )
        self._controls.show_camera(
            self._cameras.name,
            _device_text(camera),
            camera.exposure_bounds or camera.exposure_search_bounds,
            camera.gain_bounds,
            _longer_side(camera.pixel_size, camera.resolution),
        )
        self._tracker.restart()
        self._update_times.clear()
        self._show_lines(self._controls.lines_button.isChecked())
        self._show_levels()
        self._show_markers()
        self._show_exposure()

    def _set_exposure(self, milliseconds: float) -> None:
        """Set the camera's exposure, and show the exposure it applied."""
        self._cameras.camera.set_exposure(milliseconds / 1e3)
        self._show_exposure()

    def _set_gain(self, gain: float) -> None:
        """Set the camera's gain in dB, and show the gain it applied."""
        self._cameras.camera.set_gain(gain)
        self._show_exposure()

    def _show_exposure(self) -> None:
        """Show the camera's exposure and gain in their boxes."""
        camera = self._cameras.camera
        self._controls.show_exposure(camera.get_exposure(), camera.get_gain())

    def _autoexpose(self, *_) -> None:
        """Bring the peak in the fit's box to the Autoexpose to fraction of
        full scale.

        - If the window has no box, bring the whole frame's peak there.
        """
        self._cameras.camera.autoexpose(
            set_fraction=self._controls.set_fraction.value() / 100,
            roi=self._tracker.box,
            raise_on_rail=False,
        )
        self._show_exposure()

    def _stop_or_start(self, *_) -> None:
        """Halt the updates, or resume them.

        - If the window opened the camera, close it on Stop, and open it again
          on Start.
        - If the camera fails to open again, show a warning, and stay stopped.
        """
        if self._timer.isActive():
            self._timer.stop()
            self._controls.run_button.setText("Start")
            if self._cameras.owned:
                self._cameras.close()
                self._set_controls_enabled()
            return
        if not self._cameras.is_open:
            try:
                self._reopen_camera()
            except Exception as error:
                self._warn(f"{self._cameras.name} failed to open: {error}")
                return
        # The update rate counts from here.
        self._update_times.clear()
        self._timer.start(0)
        self._controls.run_button.setText("Stop")

    # The markers.
    def _unturned_markers(self) -> list[_Marker]:
        """Return the open camera's markers as they show in the orientation the
        camera opened in, with the Turn box at 0 degrees and the flips
        unticked.

        - If the camera can't be reoriented, return the markers as they are.
        """
        markers = self._marker_list.markers
        opened = self._cameras.opened
        if opened is None:
            return list(markers)
        shown = self._controls.turn_box_orientation.compose(opened)
        if shown == opened:
            return list(markers)
        return _reoriented(markers, self._cameras.camera, shown, opened)

    def _mark_beam_centre(self, *_) -> None:
        """Ask for a description, and add a marker at the beam's centre as it
        was when the button was pressed.
        """
        beam = self._tracker.beam
        if beam is not None:
            self._add_marker(beam.shift_x, beam.shift_y)

    def _add_marker(self, x: float, y: float) -> None:
        """Ask for a description, and add a marker with it at ``(x, y)`` in
        metres, with the time the dialog opened. The dialog offers the first
        "Beam N" that no marker holds.

        - If the dialog is cancelled, add nothing.
        """
        time = datetime.now().replace(microsecond=0)
        description, accepted = QtWidgets.QInputDialog.getText(
            self._widget,
            "New marker",
            "Description",
            QtWidgets.QLineEdit.EchoMode.Normal,
            self._marker_list.default_description,
        )
        if accepted:
            self._marker_list.add(_Marker(description, x, y, time=time))
            self._show_markers()

    def _show_markers(self) -> None:
        """List the markers in the Markers tab, and draw them."""
        marker_list = self._marker_list
        self._markers_tab.show(marker_list.markers, marker_list.offset_row)
        self._draw_markers()
        self._show_numbers()

    def _choose_offset(self, *_) -> None:
        """Measure the beam's offset from the marker that the Offset from box
        chooses, and show the numbers.
        """
        self._marker_list.offset_row = self._markers_tab.offset_row
        self._show_numbers()

    def _edit_marker(self, item: QtWidgets.QTableWidgetItem) -> None:
        """Take the edited ``item`` of the table into its marker, and draw the
        markers. The description's item holds the marker's box.

        - If an edited position isn't a finite number, put the old one back.
        """
        row, column = item.row(), item.column()
        marker = self._marker_list.markers[row]
        if column == 0:
            shown = item.checkState() == QtCore.Qt.CheckState.Checked
            marker = replace(marker, description=item.text(), shown=shown)
        else:
            try:
                value = float(item.text()) * 1e-6
            except ValueError:
                value = math.nan
            if math.isfinite(value):
                marker = replace(
                    marker, **{"x" if column == 1 else "y": value}
                )
        self._marker_list.replace(row, marker)
        self._markers_tab.show_marker(row, marker)
        self._draw_markers()
        self._show_numbers()

    def _remove_markers(self, *_) -> None:
        """Delete the markers selected in the table."""
        self._marker_list.remove(self._markers_tab.selected_rows)
        self._show_markers()

    def _save_markers(self, *_) -> None:
        """Save the markers' descriptions, positions, boxes and times as JSON,
        to the file that a save dialog chooses. The positions are in
        micrometres from the sensor's centre, with y up, where the markers show
        with the Turn box at 0 degrees and the flips unticked.
        """
        path = self._ask_save(
            "Save the markers", "markers", "markers", ".json", "JSON (*.json)"
        )
        if path is None:
            return
        try:
            path.write_text(
                _markers_json(self._unturned_markers()), encoding="utf-8"
            )
        except OSError as error:
            self._warn(f"Saving the markers failed: {error}")

    def _load_markers(self, *_) -> None:
        """Replace the markers with those of a JSON file that an open dialog
        chooses, and set the Offset from box to None. The file's positions are
        where the markers show with the Turn box at 0 degrees and the flips
        unticked, and the markers move with the image to the turn and the flips
        shown.

        - If a marker has no "shown", tick its box.
        - If a marker's "time" is missing or null, give it no time.
        - If the file holds no markers, show a warning, and keep the markers.
        """
        path = self._ask_open("Load markers", "markers", "JSON (*.json)")
        if path is None:
            return
        try:
            markers = _read_markers(path)
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            OverflowError,
        ) as error:
            self._warn(f"{path.name} holds no markers: {error}")
            return
        opened = self._cameras.opened
        if opened is not None:
            shown = self._controls.turn_box_orientation.compose(opened)
            if shown != opened:
                markers = _reoriented(
                    markers, self._cameras.camera, opened, shown
                )
        self._marker_list.load(markers)
        self._show_markers()

    # The recording.
    def _sample(
        self,
        recording: _Recording,
        clock: float,
        frame: NDArray[np.float64],
        analysis: _Analysis,
    ) -> None:
        """Keep the update at ``clock`` as a sample of ``recording`` if one is
        due.

        - If the recording's duration has passed, stop it instead.
        """
        if recording.ended(clock):
            self._stop_recording(recording)
        elif recording.due(clock):
            numbers = _sample_numbers(analysis, self._tracker.fit)
            recording.add(clock, frame, numbers)

    def _offer_keys(self) -> None:
        """Offer the chosen fit's numbers in the Plot box, unless the page
        shows a recorded series.
        """
        if self._series is None and self._recording is None:
            self._series_page.set_keys(self._tracker.recorded_keys())

    def _record(self, *_) -> None:
        """Start a recording into a file that a save dialog chooses, or stop
        the one that runs.

        - If the dialog is cancelled, record nothing.
        """
        if self._recording is not None:
            self._stop_recording(self._recording)
            return
        path = self._ask_save(
            "Record a timed series",
            "timed_series",
            "series",
            ".asdf",
            "asdf (*.asdf)",
        )
        if path is None:
            return
        tracker = self._tracker
        keys = tracker.recorded_keys()
        empty = np.zeros(0)
        limits = self._controls.fit_limits
        series = TimedSeries(
            fit=tracker.fit,
            start=datetime.now(),
            rate=self._series_page.rate.value(),
            camera_data=CameraData.from_camera(self._cameras.camera),
            frames_averaged=self._controls.averaging.value(),
            peak_fraction=limits.peak_fraction,
            box_radii=limits.box_radii,
            region=self._image.view_region(),
            times=empty,
            values={key: empty for key in keys},
            errors={key: empty for key in keys},
            rms_width=limits.rms_width if tracker.fit in _SHAPES else None,
            fixed=tracker.fixed(),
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
        for plot in (
            self._series_page.time_plot,
            self._series_page.scatter_plot,
        ):
            plot.enableAutoRange()
        self._series_page.status.setText(
            _recording_text(recording, time.perf_counter())
        )
        self._set_controls_enabled()

    def _stop_recording(self, recording: _Recording) -> None:
        """End ``recording``, write its file, and show its series on the Timed
        series page.

        - If the file can't be written, show the series all the same, and show
          a warning.
        """
        self._recording = None
        failure = None
        try:
            self._series = recording.finish()
            status = _saved_text(recording.path, self._series)
        except OSError as error:
            failure = error
            self._series = recording.series()
            status = f"Saving {recording.path.name} failed."
        self._series_page.status.setText(status)
        self._series_page.show(self._series)
        self._set_controls_enabled()
        if failure is not None:
            self._warn(f"Saving the recording failed: {failure}")

    def _show_series(self, *_) -> None:
        """Draw the series that is recorded, or the last one, if the Timed
        series page is open.
        """
        if self._pages.currentIndex() != 1:
            return
        recording = self._recording
        series = self._series if recording is None else recording.series()
        self._series_page.show(series)

    # The Capture image button.
    def _capture(self, *_) -> None:
        """Save the shown frame, its fit and the window's settings to an asdf
        file that a save dialog chooses, with a .png picture of the window
        beside it.

        - If the dialog is cancelled, save nothing.
        - If the asdf file is new and a picture of its name exists, ask before
          replacing the picture, and save nothing if it isn't to be replaced.
        """
        last = self._last_frame
        if last is None:
            return
        record = self._capture_record(last)
        picture = self._widget.grab()
        path = self._ask_save(
            "Capture image", "captures", "beam", ".asdf", "asdf (*.asdf)"
        )
        if path is None:
            return
        picture_path = path.with_suffix(".png")
        # Replacing a capture replaces its picture without a second question.
        if (
            not path.exists()
            and picture_path.exists()
            and not self._confirm_replace(picture_path)
        ):
            return
        try:
            CaptureStore.write(path, record, camera_images=[last.frame])
            if not picture.save(str(picture_path)):
                raise OSError(
                    f"The picture could not be written to {picture_path}."
                )
        except OSError as error:
            self._warn(f"Capture image failed: {error}")
            return
        self._message = f"Saved {path.name} and {picture_path.name}."

    def _capture_record(self, last: _AnalysedFrame) -> BeamCapture:
        """Return the record of ``last``, with its fit and the window's
        settings.
        """
        tracker = self._tracker
        analysis, fit, keys = (
            last.analysis,
            tracker.fit,
            tracker.recorded_keys(),
        )
        numbers = _sample_numbers(analysis, fit)
        missing = (math.nan, math.nan)
        limits = self._controls.fit_limits
        cross = None
        if self._controls.lines_button.isChecked():
            camera_data = self._cameras.geometry
            x, y = pixel_to_metres(
                self._image.cross,
                camera_data.pixel_size,
                camera_data.resolution,
            )
            cross = (float(x), float(y))
        marker_list = self._marker_list
        offset_from = None
        if marker_list.offset_marker is not None:
            offset_from = marker_list.offset_row
        return BeamCapture(
            time=last.time,
            fit=fit,
            values={key: float(numbers.get(key, missing)[0]) for key in keys},
            errors={key: float(numbers.get(key, missing)[1]) for key in keys},
            box=analysis.box,
            background=float(analysis.background),
            camera=self._cameras.name,
            camera_data=last.camera_data,
            frames_averaged=self._controls.averaging.value(),
            continuous_autoexposure=self._controls.continuous.isChecked(),
            autoexpose_fraction=self._controls.set_fraction.value() / 100,
            turn=self._controls.turn_box_orientation,
            peak_fraction=limits.peak_fraction,
            box_radii=limits.box_radii,
            fit_beam=self._controls.fit_beam.isChecked(),
            rms_width=limits.rms_width if fit in _SHAPES else None,
            diameters=self._controls.diameters.isChecked(),
            residual=self._controls.residual_shown.isChecked(),
            colormap=self._controls.colormaps.currentText(),
            auto_colour_range=self._controls.auto_levels.isChecked(),
            log_colours=self._controls.log_levels.isChecked(),
            follow_beam=self._controls.follow.isChecked(),
            view=self._image.view_region(),
            profile_lines=cross,
            markers=[
                {
                    "description": marker.description,
                    "x": marker.x,
                    "y": marker.y,
                    "shown": marker.shown,
                    "time": marker.time,
                }
                for marker in marker_list.markers
            ],
            markers_shown=self._markers_tab.markers_shown.isChecked(),
            offset_from=offset_from,
            fixed=tracker.fixed(),
            ellipse_shown=self._controls.ellipse_shown.isChecked(),
        )

    # The settings file.
    def _settings(self) -> _WindowSettings:
        """Return the window's settings."""
        controls = self._controls
        return _WindowSettings(
            camera=self._cameras.name,
            turn=controls.turn_box_orientation,
            exposure_milliseconds=controls.exposure.value(),
            gain_decibels=controls.gain.value(),
            frames_averaged=controls.averaging.value(),
            continuous_autoexposure=controls.continuous.isChecked(),
            autoexpose_fraction=controls.set_fraction.value() / 100,
            peak_fraction=controls.peak_fraction.value() / 100,
            box_radii=controls.box_radii.value(),
            fit_beam=controls.fit_beam.isChecked(),
            fit=self._tracker.fit,
            fixed=self._tracker.fixed(),
            rms_width_micrometres=controls.rms_width.value(),
            diameters=controls.diameters.isChecked(),
            residual=controls.residual_shown.isChecked(),
            ellipse_shown=controls.ellipse_shown.isChecked(),
            follow_beam=controls.follow.isChecked(),
            colormap=controls.colormaps.currentText(),
            auto_colour_range=controls.auto_levels.isChecked(),
            log_colours=controls.log_levels.isChecked(),
            markers_shown=self._markers_tab.markers_shown.isChecked(),
        )

    def _save_settings(self, *_) -> None:
        """Save the window's settings as JSON, to the file that a save dialog
        chooses.
        """
        # Before the dialog, since the window keeps updating behind it.
        settings = self._settings()
        path = self._ask_save(
            "Save the settings",
            "settings",
            "settings",
            ".json",
            "JSON (*.json)",
        )
        if path is None:
            return
        try:
            path.write_text(_settings_json(settings), encoding="utf-8")
        except OSError as error:
            self._warn(f"Saving the settings failed: {error}")

    def _load_settings(self, *_) -> None:
        """Set the window to the settings of a JSON file that an open dialog
        chooses. Open the file's camera first, then turn it, then set its
        exposure and gain and the other controls.

        - If the file holds no settings for this window, show a warning, and
          change nothing.
        - If the file's camera fails to open, keep the open camera, and change
          nothing else.
        - If the camera can't be reoriented, leave its Turn box at 0 degrees.
        """
        path = self._ask_open("Load settings", "settings", "JSON (*.json)")
        if path is None:
            return
        tracker = self._tracker
        parameters = {
            fit: tracker.parameter_keys(fit) for fit in tracker.fit_names
        }
        try:
            settings = _read_settings(path, self._cameras.openers, parameters)
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            OverflowError,
        ) as error:
            self._warn(
                f"{path.name} holds no settings for this window: {error}"
            )
            return
        if settings.camera != self._cameras.name:
            self._choose_camera(settings.camera)
            if self._cameras.name != settings.camera:
                return
        controls = self._controls
        turn = settings.turn
        if (
            self._cameras.opened is not None
            and turn != controls.turn_box_orientation
        ):
            controls.set_turn_boxes(turn)
            self._reorient()
        controls.exposure.setValue(settings.exposure_milliseconds)
        # A camera without gain has a gain box from 0 to 0, so its gain stays
        # at 0.
        controls.gain.setValue(settings.gain_decibels)
        controls.averaging.setValue(settings.frames_averaged)
        controls.set_fraction.setValue(
            round(100 * settings.autoexpose_fraction)
        )
        controls.peak_fraction.setValue(round(100 * settings.peak_fraction))
        controls.box_radii.setValue(settings.box_radii)
        controls.rms_width.setValue(settings.rms_width_micrometres)
        controls.colormaps.setCurrentText(settings.colormap)
        for box, ticked in (
            (controls.continuous, settings.continuous_autoexposure),
            (controls.fit_beam, settings.fit_beam),
            (controls.diameters, settings.diameters),
            (controls.residual_shown, settings.residual),
            (controls.ellipse_shown, settings.ellipse_shown),
            (controls.follow, settings.follow_beam),
            (controls.auto_levels, settings.auto_colour_range),
            (controls.log_levels, settings.log_colours),
            (self._markers_tab.markers_shown, settings.markers_shown),
        ):
            box.setChecked(ticked)
        controls.fits.setCurrentText(settings.fit)
        self._tracker.load(settings.fit, settings.fixed)
        self._show_parameters()

    # The dialogs.
    def _ask_save(
        self,
        title: str,
        subfolder: str,
        stem: str,
        suffix: str,
        file_filter: str,
    ) -> Path | None:
        """Return the file a save dialog chooses, starting in ``subfolder`` of
        the data folder with the date and time after ``stem``.

        - If the chosen name doesn't end in ``suffix``, add it, and ask before
          replacing a file of that name.
        - If the dialog is cancelled, or the file isn't to be replaced, return
          None.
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
            if path.exists() and not self._confirm_replace(path):
                return None
        return path

    def _confirm_replace(self, path: Path) -> bool:
        """Ask whether to replace the file at ``path``, and return the
        answer.
        """
        buttons = QtWidgets.QMessageBox.StandardButton
        answer = QtWidgets.QMessageBox.question(
            self._widget,
            "Beam profiler",
            f"{path.name} already exists. Replace it?",
            buttons.Yes | buttons.No,
            buttons.No,
        )
        return answer == buttons.Yes

    def _ask_open(
        self, title: str, subfolder: str, file_filter: str
    ) -> Path | None:
        """Return the file an open dialog chooses, starting in ``subfolder`` of
        the data folder.

        - If the dialog is cancelled, return None.
        """
        folder = self._data_subfolder(subfolder)
        name, _ = QtWidgets.QFileDialog.getOpenFileName(
            self._widget, title, str(folder), file_filter
        )
        return Path(name) if name else None

    def _data_subfolder(self, name: str) -> Path:
        """Make the data folder's subfolder ``name``, and return it.

        - If the subfolder can't be made, show a warning, and return it all the
          same.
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
