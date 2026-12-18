"""The record of a frame that Capture image saves in
:func:`~hologradpy.beam_profiler.window.profile_beam`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime

from ..datasets.stores import CaptureStore
from ..grids import pixel_to_metres
from ..hardware.camera import CameraData, CameraOrientation
from ..roi import ROI
from ..serialization import SaveableRecord, record_type
from .fitting import _SHAPES, _sample_numbers


@record_type("beam_capture")
@dataclass(frozen=True, eq=False)
class BeamCapture(SaveableRecord):
    """A frame that Capture image saved in
    :func:`~hologradpy.beam_profiler.window.profile_beam`, with its fit and the window's
    settings.

    The file holds the whole sensor's frame in counts beside the record. ``values`` and
    ``errors`` hold the numbers that
    :class:`~hologradpy.beam_profiler.timed_series.TimedSeries` lists for the fit, or
    NaN without a beam. The settings are the window's when Capture image was pressed.

    Attributes:
        time: When the frame was taken.
        fit: "Gaussian", "Top hat", "Line" or the name of a fit of the user's.
        values: Each number of the fit, by its key.
        errors: Each number's standard deviation from the fit, by its key. ``power``,
            ``rms_error`` and held numbers have NaN.
        box: The part of the sensor that the fit searched.
        background: The frame's background in counts.
        camera: The camera's name in the Camera box.
        camera_data: The camera's geometry, with the frame's exposure and gain.
        frames_averaged: The number of frames the frame averages.
        continuous_autoexposure: Whether Continuous autoexposure was ticked.
        autoexpose_fraction: Autoexpose to, as a fraction of full scale.
        turn: The Turn box and the flip boxes, from the camera's opening orientation.
        peak_fraction: No beam below, as a fraction of full scale.
        box_radii: The Gaussian box, in the beam's radii.
        fit_beam: Whether Fit beam was ticked.
        rms_width: The width of the plateau the RMS error covered, in metres, or None
            for the fitted plateau.
        diameters: Whether Diameters was ticked.
        residual: Whether Residual was ticked.
        colormap: The colormap that the Colormap box chose.
        auto_colour_range: Whether Auto was ticked in the Colour range row.
        log_colours: Whether Log was ticked in the Colour range row.
        follow_beam: Whether Follow beam was ticked.
        view: The part of the sensor that the image showed.
        profile_lines: Where the profile lines crossed, as ``(x, y)`` in metres, or
            None.
        markers: The markers, each a dict of ``description``, ``x`` and ``y`` in metres,
            ``shown``, and ``time``, when the marker was placed, or None.
        markers_shown: Whether Show markers was ticked.
        offset_from: The index in ``markers`` of the Offset from box's marker, or None.
        fixed: The value of each parameter that the Parameters table held, by its key.
        ellipse_shown: Whether Show ellipse was ticked.
    """

    time: datetime
    fit: str
    values: dict[str, float]
    errors: dict[str, float]
    box: ROI
    background: float
    camera: str
    camera_data: CameraData
    frames_averaged: int
    continuous_autoexposure: bool
    autoexpose_fraction: float
    turn: CameraOrientation
    peak_fraction: float
    box_radii: float
    fit_beam: bool
    rms_width: float | None
    diameters: bool
    residual: bool
    colormap: str
    auto_colour_range: bool
    log_colours: bool
    follow_beam: bool
    view: ROI
    profile_lines: tuple[float, float] | None
    markers: list[dict[str, str | float | bool | datetime | None]]
    markers_shown: bool
    offset_from: int | None
    fixed: dict[str, float] = field(default_factory=dict)
    ellipse_shown: bool = True


class _CaptureMixin:
    """The Capture image button of the profiler's window.

    Its methods read these attributes from the window's other parts:

    - The open camera: ``_camera_name`` and ``_camera_data``.
    - The last update: ``_frame``, ``_frame_time``, ``_frame_camera_data`` and
      ``_analysis``.
    - The chosen fit: ``_fit``.
    - The markers and the profile lines: ``_markers`` and ``_cross``.
    - The window's ``_widget``, and the widgets of the controls and the Markers
      tab.
    """

    def _capture(self, *_) -> None:
        """Save the shown frame, its fit and the window's settings to an asdf file that
        a save dialog chooses, with a .png picture of the window beside it.

        - If the dialog is cancelled, save nothing.
        """
        frame = self._frame
        if frame is None:
            return
        record = self._capture_record()
        picture = self._widget.grab()
        path = self._ask_save(
            "Capture image", "captures", "beam", ".asdf", "asdf (*.asdf)"
        )
        if path is None:
            return
        picture_path = path.with_suffix(".png")
        try:
            CaptureStore.write(path, record, camera_images=[frame])
            if not picture.save(str(picture_path)):
                raise OSError(f"The picture could not be written to {picture_path}.")
        except OSError as error:
            self._warn(f"Capture image failed: {error}")
            return
        self._message = f"Saved {path.name} and {picture_path.name}."

    def _capture_record(self) -> BeamCapture:
        """Return the record of the last frame, its fit and the window's settings."""
        analysis, fit, keys = self._analysis, self._fit, self._keys()
        numbers = _sample_numbers(analysis, fit)
        missing = (math.nan, math.nan)
        width = self._rms_width.value() * 1e-6
        cross = None
        if self._lines_button.isChecked():
            camera_data = self._camera_data
            x, y = pixel_to_metres(
                self._cross, camera_data.pixel_size, camera_data.resolution
            )
            cross = (float(x), float(y))
        offset = self._offset_from.currentIndex() - 1
        return BeamCapture(
            time=self._frame_time,
            fit=fit,
            values={key: float(numbers.get(key, missing)[0]) for key in keys},
            errors={key: float(numbers.get(key, missing)[1]) for key in keys},
            box=analysis.box,
            background=float(analysis.background),
            camera=self._camera_name,
            camera_data=self._frame_camera_data,
            frames_averaged=self._averaging.value(),
            continuous_autoexposure=self._continuous.isChecked(),
            autoexpose_fraction=self._set_fraction.value() / 100,
            turn=self._turn_box_orientation(),
            peak_fraction=self._peak_fraction.value() / 100,
            box_radii=self._box_radii.value(),
            fit_beam=self._fit_beam.isChecked(),
            rms_width=width if fit in _SHAPES and width > 0 else None,
            diameters=self._diameters.isChecked(),
            residual=self._residual_shown.isChecked(),
            colormap=self._colormaps.currentText(),
            auto_colour_range=self._auto_levels.isChecked(),
            log_colours=self._log_levels.isChecked(),
            follow_beam=self._follow.isChecked(),
            view=self._view_region(),
            profile_lines=cross,
            markers=[
                {
                    "description": marker.description,
                    "x": marker.x,
                    "y": marker.y,
                    "shown": marker.shown,
                    "time": marker.time,
                }
                for marker in self._markers
            ],
            markers_shown=self._markers_shown.isChecked(),
            offset_from=offset if 0 <= offset < len(self._markers) else None,
            fixed=self._fixed(),
            ellipse_shown=self._ellipse_shown.isChecked(),
        )
