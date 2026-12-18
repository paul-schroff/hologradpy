"""The camera of the beam profiler's window: its orientation, exposure and gain."""

from __future__ import annotations

import math
from contextlib import ExitStack

import numpy as np
from numpy.typing import NDArray
from pyqtgraph.Qt import QtCore

from ..grids import pixel_to_metres
from ..hardware import Camera, CameraOrientation, as_camera
from ..hardware.camera import CameraData
from ..roi import ROI
from .fitting import _longer_side, _outline
from .markers import _reoriented
from .panel_text import _device_text

# The Turn box's counterclockwise turns, in degrees, as CameraOrientation names them.
_TURNS = ("0", "90", "180", "270")
# Autoexposure dead band fraction of full scale.
_DEAD_BAND = 0.05
# Decimals of the exposure box in milliseconds, to the microsecond.
_EXPOSURE_DECIMALS = 3
# Most pixels along each side of the downsampled inset.
_INSET_PIXELS = 240


class _CameraMixin:
    """The camera of the profiler's window: opening, choosing and showing it, its
    orientation, exposure and gain, autoexposure, and Stop and Start.

    Its methods read these attributes from the window's other parts:

    - The cameras: ``_openers``, ``_owned`` and ``_camera_markers``.
    - The update: ``_timer`` and ``_update_times``.
    - The image's items: ``_plot``, ``_image``, ``_saturation``, ``_inset`` and
      ``_inset_image``.
    - The widgets of the controls.
    """

    def _open_camera(self, name: str, again: bool = False) -> None:
        """Open the camera called ``name``, and fit the window to it. Later,
        ``_closing`` puts the camera back as it opened, and closes it if the window
        opened it.

        - If ``again`` is True, open the camera that Stop closed, with the turn and the
          flips of the Settings tab and the exposure and the gain of the Camera tab.
          Keep the view, the fit and the markers.
        - If the camera or the window fails, close the camera in the same way, and raise
          the error.
        """
        with ExitStack() as stack:
            camera = as_camera(self._openers[name]())
            if self._owned:
                stack.callback(camera.close)
            stack.enter_context(camera.preserve_exposure_gain_and_roi(full_sensor=True))
            # The orientation the Turn box and the flips count from.
            self._opened = camera.orientation
            stack.callback(_remount, camera, self._opened)
            self._camera, self._camera_name = camera, name
            if again:
                if self._opened is not None:
                    _remount(camera, self._turn_box_orientation().compose(self._opened))
                camera.set_exposure(self._exposure.value() / 1e3)
                if camera.gain_bounds is not None:
                    camera.set_gain(self._gain.value())
                self._show_exposure()
            else:
                self._markers = self._camera_markers.get(name, [])
                self._choose_offset(None)
                self._set_turn_boxes(CameraOrientation())
                self._show_camera()
            self._camera_open = True
            self._set_controls_enabled()
            self._closing = stack.pop_all()

    def _choose_camera(self, name: str) -> None:
        """Close the open camera, open the camera called ``name``, and show a frame of
        it.

        - If ``name`` fails to open, open the old camera again, and show a warning.
        """
        old = self._camera_name
        self._camera_markers[old] = self._unturned_markers()
        self._closing.close()
        try:
            self._open_camera(name)
        except Exception as error:
            # Before the warning, since the window keeps updating behind it.
            self._open_camera(old)
            self._warn(f"{name} failed to open: {error}")
        self._update()

    def _reorient(self, *_) -> None:
        """Mount the open camera with the turn and the flips of the Settings tab,
        counted from the orientation it opened in. Move the markers with the image, fit
        the window to the camera, and show a frame.

        - If the camera can't be reoriented, show a warning, set the Turn box to 0
          degrees and untick the flips.
        """
        camera = self._camera
        before = camera.orientation
        try:
            camera.set_orientation(self._turn_box_orientation().compose(self._opened))
        except NotImplementedError as error:
            self._set_turn_boxes(CameraOrientation())
            self._warn(f"{self._camera_name} can't be reoriented: {error}")
            return
        self._markers = _reoriented(self._markers, camera, before, camera.orientation)
        self._show_camera()
        self._update()

    def _turn_box_orientation(self) -> CameraOrientation:
        """Return the orientation of the Turn box and the flip boxes."""
        return CameraOrientation(
            _TURNS[self._turn.currentIndex()],
            self._flip_lr.isChecked(),
            self._flip_ud.isChecked(),
        )

    def _set_turn_boxes(self, orientation: CameraOrientation) -> None:
        """Set the Turn box and the flips to ``orientation``, and leave the camera's
        orientation as it is.
        """
        controls = (self._turn, self._flip_lr, self._flip_ud)
        for control in controls:
            control.blockSignals(True)
        self._turn.setCurrentIndex(_TURNS.index(orientation.rot))
        self._flip_lr.setChecked(orientation.fliplr)
        self._flip_ud.setChecked(orientation.flipud)
        for control in controls:
            control.blockSignals(False)

    def _show_camera(self) -> None:
        """Fit the window to the open camera, and start the fit again at the brightest
        spot.
        """
        camera = self._camera
        height, width = camera.resolution
        # The last frame has the old camera's geometry. A change of the view redraws
        # the profiles from the last frame, so the frame goes first.
        self._frame = self._analysis = None
        # The geometry of the frames shown, which the clicks, the profile lines, the
        # box, the inset and the records read. Once Stop has closed the camera, the
        # camera can be mounted otherwise.
        self._camera_data = CameraData.from_camera(camera)
        # The x of each column and the y of each row, in micrometres.
        sensor_x, _ = pixel_to_metres(
            (np.arange(width), 0), camera.pixel_size, camera.resolution
        )
        _, sensor_y = pixel_to_metres(
            (0, np.arange(height)), camera.pixel_size, camera.resolution
        )
        self._sensor_x = sensor_x / 1e-6
        self._sensor_y = sensor_y / 1e-6
        # The (column, row) where the profile lines cross.
        self._cross = (width // 2, height // 2)
        self._stride = math.ceil(max(height, width) / _INSET_PIXELS)
        for item in (self._image, self._saturation):
            item.setTransform(self._pixel_transform(1))
        self._inset_image.setTransform(self._pixel_transform(self._stride))
        outline_x, outline_y = (
            value / 1e-6
            for value in _outline(
                ROI(0, 0, height, width), camera.pixel_size, camera.resolution
            )
        )
        left, right = outline_x.min(), outline_x.max()
        bottom, top = outline_y.min(), outline_y.max()
        self._sensor = QtCore.QRectF(left, bottom, right - left, top - bottom)
        self._inset.setRange(xRange=(left, right), yRange=(bottom, top), padding=0.02)
        low, high = camera.exposure_bounds or camera.exposure_search_bounds
        exposure_range = (
            max(low * 1e3, 10.0**-_EXPOSURE_DECIMALS),
            high * 1e3,
        )
        gain_bounds = camera.gain_bounds
        for box, (minimum, maximum) in (
            (self._exposure, exposure_range),
            (self._gain, gain_bounds or (0.0, 0.0)),
        ):
            # Unblocked, a range that clamps the box's value sets the camera.
            box.blockSignals(True)
            box.setRange(minimum, maximum)
            box.blockSignals(False)
        self._gain_label.setVisible(gain_bounds is not None)
        self._gain.setVisible(gain_bounds is not None)
        longer_side = _longer_side(camera.pixel_size, camera.resolution)
        self._rms_width.setRange(0.0, longer_side / 1e-6)
        self._cameras.blockSignals(True)
        self._cameras.setCurrentText(self._camera_name)
        self._cameras.blockSignals(False)
        self._device_line.setText(_device_text(camera))
        self._limit_view()
        self._plot.vb.enableAutoRange()
        self._start = self._beam = self._box = None
        self._update_times.clear()
        self._show_lines(self._lines_button.isChecked())
        self._show_levels()
        self._show_markers()
        self._show_exposure()

    def _set_exposure(self, milliseconds: float) -> None:
        """Set the camera's exposure, and show the exposure it applied."""
        self._camera.set_exposure(milliseconds / 1e3)
        self._show_exposure()

    def _set_gain(self, gain: float) -> None:
        """Set the camera's gain in dB, and show the gain it applied."""
        self._camera.set_gain(gain)
        self._show_exposure()

    def _show_exposure(self) -> None:
        """Show the camera's exposure and gain in their boxes."""
        camera = self._camera
        for box, value in (
            (self._exposure, camera.get_exposure() * 1e3),
            (self._gain, camera.get_gain()),
        ):
            box.blockSignals(True)
            box.setValue(value)
            box.blockSignals(False)

    def _autoexpose(self, *_) -> None:
        """Bring the peak in the fit's box to the Autoexpose to fraction of full scale.

        - If the window has no box, bring the whole frame's peak there.
        """
        self._camera.autoexpose(
            set_fraction=self._set_fraction.value() / 100,
            roi=self._box,
            raise_on_rail=False,
        )
        self._show_exposure()

    def _expose_continuously(self, frame: NDArray[np.float64], box: ROI) -> None:
        """Take one step of the continuous autoexposure toward the Autoexpose to
        fraction of full scale, on the peak of ``box`` in ``frame``.

        - If the peak is saturated, halve the equivalent exposure.
        - If the peak lies more than ``_DEAD_BAND`` of full scale from the target, scale
          the equivalent exposure by the target over the peak.
        - Otherwise leave the exposure as it is.
        """
        camera = self._camera
        peak = float(box.crop(frame).max())
        full_scale = camera.max_pixel_value
        target = self._set_fraction.value() / 100 * full_scale
        if peak >= camera.saturation_level:
            factor = 0.5
        elif abs(peak - target) > _DEAD_BAND * full_scale:
            factor = target / max(peak, 1.0)
        else:
            return
        camera.set_equivalent_exposure(
            camera.get_equivalent_exposure() * factor,
            exposure_bounds=camera.exposure_search_bounds,
        )
        self._show_exposure()

    def _stop_or_start(self, *_) -> None:
        """Halt the updates, or resume them.

        - If the window opened the camera, close it on Stop, and open it again on Start.
        - If the camera fails to open again, show a warning, and stay stopped.
        """
        if self._timer.isActive():
            self._timer.stop()
            self._run.setText("Start")
            if self._owned:
                self._closing.close()
                self._camera_open = False
                self._set_controls_enabled()
            return
        if not self._camera_open:
            try:
                self._open_camera(self._camera_name, again=True)
            except Exception as error:
                self._warn(f"{self._camera_name} failed to open: {error}")
                return
        # The update rate counts from here.
        self._update_times.clear()
        self._timer.start(0)
        self._run.setText("Stop")


def _remount(camera: Camera, orientation: CameraOrientation | None) -> None:
    """Mount ``camera`` in ``orientation`` again, if it was reoriented since.

    - If ``orientation`` is None, leave the camera as it is.
    """
    if orientation is not None and camera.orientation != orientation:
        camera.set_orientation(orientation)
