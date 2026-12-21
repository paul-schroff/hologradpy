"""The settings file of the beam profiler's window."""

from __future__ import annotations

import json
import math
from collections.abc import Collection, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

from ..hardware import CameraOrientation
from ..visualizer import INTENSITY_CMAP
from .cameras import _TURNS

# The Colormap box's matplotlib colormaps, HoloGradPy's intensity colormap
# first.
_COLORMAPS = (
    INTENSITY_CMAP,
    "inferno",
    "magma",
    "plasma",
    "cividis",
    "gray",
    "turbo",
    "jet",
)
# The most frames an update averages.
_MAX_AVERAGING = 100


@dataclass(frozen=True)
class _WindowSettings:
    """The settings of the profiler's window that a settings file holds, in the
    file's order.

    Attributes:
        camera: The camera's name in the Camera box.
        turn: The Turn box and the flips, from the orientation the camera
            opened in.
        exposure_milliseconds: The exposure box.
        gain_decibels: The gain box.
        frames_averaged: The Frames averaged box.
        continuous_autoexposure: Whether Continuous autoexposure is ticked.
        autoexpose_fraction: Autoexpose to, as a fraction of full scale.
        peak_fraction: No beam below, as a fraction of full scale.
        box_radii: The Gaussian box, in the beam's radii.
        fit_beam: Whether Fit beam is ticked.
        fit: The fit's name in the Fit box.
        fixed: The value of each parameter that the Parameters table holds, by
            its key.
        rms_width_micrometres: The RMS plateau box, or 0 for the fitted
            plateau.
        diameters: Whether Diameters is ticked.
        residual: Whether Residual is ticked.
        ellipse_shown: Whether Show ellipse is ticked.
        follow_beam: Whether Follow beam is ticked.
        colormap: The colormap that the Colormap box chose.
        auto_colour_range: Whether Auto is ticked in the Colour range row.
        log_colours: Whether Log is ticked in the Colour range row.
        markers_shown: Whether Show markers is ticked.
    """

    camera: str
    turn: CameraOrientation
    exposure_milliseconds: float
    gain_decibels: float
    frames_averaged: int
    continuous_autoexposure: bool
    autoexpose_fraction: float
    peak_fraction: float
    box_radii: float
    fit_beam: bool
    fit: str
    fixed: dict[str, float]
    rms_width_micrometres: float
    diameters: bool
    residual: bool
    ellipse_shown: bool
    follow_beam: bool
    colormap: str
    auto_colour_range: bool
    log_colours: bool
    markers_shown: bool


def _settings_json(settings: _WindowSettings) -> str:
    """Return the content of a settings file that holds ``settings``."""
    return json.dumps(asdict(settings), indent=2)


def _read_settings(
    path: Path,
    cameras: Collection[str],
    parameters: Mapping[str, tuple[str, ...]],
) -> _WindowSettings:
    """Return the settings of the settings file ``path``, checked against the
    window's ``cameras`` and the ``parameters`` of each of its fits.

    Raises:
        OSError: The file can't be read.
        ValueError: The file isn't JSON, or names a camera, a turn, a fit, a
            parameter or a colormap that the window doesn't have, or holds a
            number that isn't finite, a fraction outside 0 to 1, or more frames
            averaged than the window takes.
        KeyError: The file lacks a setting.
        TypeError: A setting can't be read as its type.
        OverflowError: A number is too large for its type.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    turn = data["turn"]
    settings = _WindowSettings(
        camera=str(data["camera"]),
        turn=CameraOrientation(
            str(turn["rot"]), bool(turn["fliplr"]), bool(turn["flipud"])
        ),
        exposure_milliseconds=float(data["exposure_milliseconds"]),
        gain_decibels=float(data["gain_decibels"]),
        frames_averaged=int(data["frames_averaged"]),
        continuous_autoexposure=bool(data["continuous_autoexposure"]),
        autoexpose_fraction=float(data["autoexpose_fraction"]),
        peak_fraction=float(data["peak_fraction"]),
        box_radii=float(data["box_radii"]),
        fit_beam=bool(data["fit_beam"]),
        fit=str(data["fit"]),
        fixed={
            str(key): float(value)
            for key, value in dict(data["fixed"]).items()
        },
        rms_width_micrometres=float(data["rms_width_micrometres"]),
        diameters=bool(data["diameters"]),
        residual=bool(data["residual"]),
        ellipse_shown=bool(data["ellipse_shown"]),
        follow_beam=bool(data["follow_beam"]),
        colormap=str(data["colormap"]),
        auto_colour_range=bool(data["auto_colour_range"]),
        log_colours=bool(data["log_colours"]),
        markers_shown=bool(data["markers_shown"]),
    )
    if settings.camera not in cameras:
        raise ValueError(f"the Camera box has no {settings.camera!r}")
    if settings.turn.rot not in _TURNS:
        raise ValueError(f"the Turn box has no {settings.turn.rot!r}")
    if settings.fit not in parameters:
        raise ValueError(f"the Fit box has no {settings.fit!r}")
    for key in settings.fixed:
        if key not in parameters[settings.fit]:
            raise ValueError(f"{settings.fit} has no parameter {key!r}")
    if settings.colormap not in _COLORMAPS:
        raise ValueError(f"the Colormap box has no {settings.colormap!r}")
    numbers = [
        settings.exposure_milliseconds,
        settings.gain_decibels,
        settings.autoexpose_fraction,
        settings.peak_fraction,
        settings.box_radii,
        settings.rms_width_micrometres,
        *settings.fixed.values(),
    ]
    if not all(math.isfinite(number) for number in numbers):
        raise ValueError("a number isn't finite")
    fractions = {
        "autoexpose_fraction": settings.autoexpose_fraction,
        "peak_fraction": settings.peak_fraction,
    }
    for key, fraction in fractions.items():
        if not 0 <= fraction <= 1:
            raise ValueError(f"{key} lies outside 0 to 1")
    if not 1 <= settings.frames_averaged <= _MAX_AVERAGING:
        raise ValueError(f"the window averages 1 to {_MAX_AVERAGING} frames")
    return settings
