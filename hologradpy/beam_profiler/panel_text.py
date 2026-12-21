"""The texts of the beam profiler's panel: the fit's numbers, the offset from a
marker, the status line, the camera's device line, and counts with a power of
ten.
"""

from __future__ import annotations

import html
import math

from ..hardware import Camera
from ..profiles.gaussian import GaussianBeam
from .fitting import _Analysis, _FitFunction, _Line, _TopHat
from .markers import _Marker

# Superscript digits and minus, for powers of ten in plain text.
_SUPERSCRIPTS = str.maketrans(
    "-0123456789",
    "\N{SUPERSCRIPT MINUS}\N{SUPERSCRIPT ZERO}\N{SUPERSCRIPT ONE}"
    "\N{SUPERSCRIPT TWO}\N{SUPERSCRIPT THREE}\N{SUPERSCRIPT FOUR}"
    "\N{SUPERSCRIPT FIVE}\N{SUPERSCRIPT SIX}\N{SUPERSCRIPT SEVEN}"
    "\N{SUPERSCRIPT EIGHT}\N{SUPERSCRIPT NINE}",
)


def _numbers_text(
    analysis: _Analysis,
    fitting: bool,
    function: _FitFunction | None,
    equivalent_exposure: float,
    diameters: bool,
    offset_marker: _Marker | None,
) -> str:
    """Return the panel's numbers for ``analysis``: the fit's numbers, "No
    beam", "Fit failed" or "Fitting off". ``function`` is the user's fit
    function that the Fit box chose, or None for the window's own fits. The
    peak and the power per millisecond are taken over the frame's
    ``equivalent_exposure`` in seconds.

    - If ``offset_marker`` isn't None, add the fit's centre less the marker's
      position.
    - If ``diameters`` is True, give the beam's 1/e^2 diameters.
    - If ``fitting`` is False, return "Fitting off".
    - If the fit failed after the window found the beam, return "Fit failed".
    """
    if not fitting:
        return "<b>Fitting off</b>"
    beam = analysis.beam
    if beam is None:
        return "<b>No beam</b>"
    if analysis.fitted is None:
        return "<b>Fit failed</b>"
    milliseconds = equivalent_exposure * 1e3
    power, _ = analysis.numbers["power"]
    per_ms = (
        ("Peak per ms", _counts_text(beam.intensity / milliseconds)),
        ("Power per ms", _counts_text(power / milliseconds)),
    )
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
    if offset_marker is not None:
        text += _offset_text(beam, offset_marker)
    return text


def _offset_text(beam: GaussianBeam | _TopHat | _Line, marker: _Marker) -> str:
    """Return the centre of the fitted ``beam`` less the position of
    ``marker``, along x and y, as an HTML table.
    """
    rows = (
        ("x", _micrometres(beam.shift_x - marker.x)),
        ("y", _micrometres(beam.shift_y - marker.y)),
    )
    return _table(f"Offset from {html.escape(marker.description)}", rows)


def _status_text(
    peak: float,
    full_scale: int,
    rate: float | None,
    overexposed: bool,
    progress: str | None,
    message: str,
) -> str:
    """Return the status line: the frame's ``peak`` of the camera's
    ``full_scale``, the update ``rate`` per second, a warning for an
    ``overexposed`` frame, the recording's ``progress``, and ``message``, which
    names the last file saved.

    - If ``rate`` or ``progress`` is None, or ``message`` is empty, leave it
      out.
    """
    lines = [f"Peak {peak:.0f} of {full_scale}"]
    if rate is not None:
        lines.append(f"{rate:.1f} updates/s")
    if overexposed:
        lines.append('<span style="color: red">Saturated</span>')
    if progress is not None:
        lines.append(progress)
    if message:
        lines.append(html.escape(message))
    return "<br>".join(lines)


def _beam_text(
    beam: GaussianBeam,
    extra_rows: tuple[tuple[str, str], ...],
    diameters: bool = False,
) -> str:
    """Return the numbers of the fitted Gaussian ``beam``, then ``extra_rows``,
    as an HTML table.

    - If ``diameters`` is True, give the beam's 1/e^2 diameters, twice its
      radii.
    """
    size, factor = ("diameter", 2.0) if diameters else ("radius", 1.0)
    major, minor = beam.beam_radius_major, beam._minor
    rows = (
        (f"Major {size}", _micrometres(factor * major)),
        (f"Minor {size}", _micrometres(factor * minor)),
        ("Angle", f"{beam.angle_degrees:.1f}\N{DEGREE SIGN}"),
        (
            f"{size.capitalize()} along x",
            _micrometres(factor * beam.beam_radius_x),
        ),
        (
            f"{size.capitalize()} along y",
            _micrometres(factor * beam.beam_radius_y),
        ),
        ("Centre x", _micrometres(beam.shift_x)),
        ("Centre y", _micrometres(beam.shift_y)),
        ("Minor / major", f"{minor / major:.2f}"),
        ("Fitted peak", f"{beam.intensity:.0f} counts"),
    )
    sizes = "diameters" if diameters else "radii"
    return _table(
        f"Gaussian fit, 1/e\N{SUPERSCRIPT TWO} {sizes}", rows + extra_rows
    )


def _top_hat_text(
    top_hat: _TopHat,
    rms: float | None,
    extra_rows: tuple[tuple[str, str], ...],
) -> str:
    """Return the plateau's RMS error ``rms``, the numbers of the fitted
    ``top_hat``, then ``extra_rows``, as an HTML table.
    """
    rows = (
        ("RMS error", _rms_text(rms)),
        ("Plateau along x", _micrometres(top_hat.plateau_width_x)),
        ("Plateau along y", _micrometres(top_hat.plateau_width_y)),
        ("Shoulder along x", _micrometres(top_hat.shoulder_radius_x)),
        ("Shoulder along y", _micrometres(top_hat.shoulder_radius_y)),
        ("Angle", f"{top_hat.angle_degrees:.1f}\N{DEGREE SIGN}"),
        ("Centre x", _micrometres(top_hat.shift_x)),
        ("Centre y", _micrometres(top_hat.shift_y)),
        ("Fitted peak", f"{top_hat.intensity:.0f} counts"),
    )
    return _table("Top hat fit", rows + extra_rows)


def _line_text(
    line: _Line,
    rms: float | None,
    extra_rows: tuple[tuple[str, str], ...],
    diameters: bool = False,
) -> str:
    """Return the plateau's RMS error ``rms``, the numbers of the fitted
    ``line``, then ``extra_rows``, as an HTML table.

    - If ``diameters`` is True, give the 1/e^2 diameter across the line, twice
      its radius. The shoulder stays a radius.
    """
    size, factor = ("Diameter", 2.0) if diameters else ("Radius", 1.0)
    rows = (
        ("RMS error", _rms_text(rms)),
        ("Plateau length", _micrometres(line.plateau_width)),
        ("Shoulder", _micrometres(line.shoulder_radius)),
        (
            f"{size} across (1/e\N{SUPERSCRIPT TWO})",
            _micrometres(factor * line.beam_radius),
        ),
        ("Angle", f"{line.angle_degrees:.1f}\N{DEGREE SIGN}"),
        ("Centre x", _micrometres(line.shift_x)),
        ("Centre y", _micrometres(line.shift_y)),
        ("Fitted peak", f"{line.intensity:.0f} counts"),
    )
    return _table("Line fit", rows + extra_rows)


def _own_text(
    name: str,
    numbers: dict[str, tuple[float, float]],
    parameters: tuple[str, ...],
    extra_rows: tuple[tuple[str, str], ...],
) -> str:
    """Return the fitted ``parameters`` of the user's fit ``name``, from its
    ``numbers``, then ``extra_rows``, as an HTML table, each to 4 significant
    figures, such as 96.00.
    """
    rows = tuple(
        (html.escape(parameter), f"{numbers[parameter][0]:#.4g}")
        for parameter in parameters
    )
    return _table(f"{html.escape(name)} fit", rows + extra_rows)


def _micrometres(length: float) -> str:
    """Return ``length`` in metres as micrometres, to a tenth."""
    return f"{length / 1e-6:.1f} \N{MICRO SIGN}m"


def _rms_text(rms: float | None) -> str:
    """Return the RMS error ``rms`` as a percentage, or "no pixel" for None."""
    return "no pixel" if rms is None else f"{100 * rms:.2f} %"


def _counts_power(counts: float) -> int:
    """Return the power of ten that ``counts`` are written with.

    - If ``counts`` are 0, or from 1 to 999 in size, return 0.
    - Otherwise, return their own power of ten, such as 3 for 8000 or -1 for
      0.5.
    """
    size = abs(counts)
    if size == 0 or 1 <= size < 1000:
        return 0
    return math.floor(math.log10(size))


def _power_of_ten(power: int) -> str:
    """Return 10 to the ``power`` with a superscript, such as "10^6" or
    "10^-1".
    """
    return "10" + str(power).translate(_SUPERSCRIPTS)


def _counts_text(counts: float) -> str:
    """Return ``counts`` to 3 significant figures.

    - If ``counts`` are 0, or from 1 to 999 in size, return them plain, such as
      "818 counts".
    - Otherwise, return them with a power of ten, such as "1.18 x 10^6 counts".
    """
    # Rounding first makes 999.7 read "1 x 10^3 counts", not "1e+03 counts".
    rounded = float(f"{counts:.3g}")
    power = _counts_power(rounded)
    if power == 0:
        return f"{rounded:.3g} counts"
    return (
        f"{rounded / 10**power:.3g} \N{MULTIPLICATION SIGN} "
        f"{_power_of_ten(power)} counts"
    )


def _table(heading: str | None, rows: tuple[tuple[str, str], ...]) -> str:
    """Return ``rows`` of names and values as an HTML table under a bold
    ``heading``.

    - If ``heading`` is None, return the table alone.
    """
    cells = "".join(
        f"<tr><td>{name}</td><td align='right'>{value}</td></tr>"
        for name, value in rows
    )
    table = f"<table width='100%'>{cells}</table>"
    return table if heading is None else f"<b>{heading}</b>{table}"


def _device_text(camera: Camera) -> str:
    """Return the device line: the camera's name, its sensor's size and pixel
    pitch, and its full scale, each on a line.

    - If the camera has no name, give its class's name.
    - If its pixels aren't square, give their pitch along y and along x.
    """
    name = getattr(camera, "name", type(camera).__name__)
    height, width = camera.resolution
    pitch_y, pitch_x = (float(pitch) / 1e-6 for pitch in camera.pixel_size)
    pitch = (
        f"{pitch_x:.3g}"
        if pitch_x == pitch_y
        else f"{pitch_y:.3g} \N{MULTIPLICATION SIGN} {pitch_x:.3g}"
    )
    return (
        f"{name}\n{height} \N{MULTIPLICATION SIGN} {width} pixels of {pitch} "
        f"\N{MICRO SIGN}m\nFull scale {camera.max_pixel_value}"
    )
