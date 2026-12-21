"""The record of a frame that Capture image saves in
:func:`~hologradpy.beam_profiler.window.profile_beam`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from ..hardware.camera import CameraData, CameraOrientation
from ..roi import ROI
from ..serialization import SaveableRecord, record_type


@record_type("beam_capture")
@dataclass(frozen=True, eq=False)
class BeamCapture(SaveableRecord):
    """A frame that Capture image saved in
    :func:`~hologradpy.beam_profiler.window.profile_beam`, with its fit and the
    window's settings.

    The file holds the whole sensor's frame in counts beside the record.
    ``values`` and ``errors`` hold the numbers that
    :class:`~hologradpy.beam_profiler.timed_series.TimedSeries` lists for the
    fit, or NaN without a beam. The settings are the window's when Capture
    image was pressed.

    Attributes:
        time: When the frame was taken.
        fit: "Gaussian", "Top hat", "Line" or the name of a fit of the user's.
        values: Each number of the fit, by its key.
        errors: Each number's standard deviation from the fit, by its key.
            ``power``, ``rms_error`` and held numbers have NaN.
        box: The part of the sensor that the fit searched.
        background: The frame's background in counts.
        camera: The camera's name in the Camera box.
        camera_data: The camera's geometry, with the frame's exposure and gain.
        frames_averaged: The number of frames the frame averages.
        continuous_autoexposure: Whether Continuous autoexposure was ticked.
        autoexpose_fraction: Autoexpose to, as a fraction of full scale.
        turn: The Turn box and the flip boxes, from the camera's opening
            orientation.
        peak_fraction: No beam below, as a fraction of full scale.
        box_radii: The Gaussian box, in the beam's radii.
        fit_beam: Whether Fit beam was ticked.
        rms_width: The width of the plateau the RMS error covered, in metres,
            or None for the fitted plateau.
        diameters: Whether Diameters was ticked.
        residual: Whether Residual was ticked.
        colormap: The colormap that the Colormap box chose.
        auto_colour_range: Whether Auto was ticked in the Colour range row.
        log_colours: Whether Log was ticked in the Colour range row.
        follow_beam: Whether Follow beam was ticked.
        view: The part of the sensor that the image showed.
        profile_lines: Where the profile lines crossed, as ``(x, y)`` in
            metres, or None.
        markers: The markers, each a dict of ``description``, ``x`` and ``y``
            in metres, ``shown``, and ``time``, when the marker was placed, or
            None.
        markers_shown: Whether Show markers was ticked.
        offset_from: The index in ``markers`` of the Offset from box's marker,
            or None.
        fixed: The value of each parameter that the Parameters table held, by
            its key.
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
