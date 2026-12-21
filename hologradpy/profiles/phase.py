"""Analytic phase profiles on a 2D grid (lenses, tilts, curvatures)."""

from __future__ import annotations
from typing import Literal

import numpy as np
from numpy.typing import NDArray
import torch

from array_api_compat import array_namespace

from ..analysis.fourier_filter import fourier_filter
from ..fourier_optics import beam_shaping_focal_length, get_focal_spot_radius
from ..grids import get_pixel_grid
from ..utils import ArrayOrTensor, as_resolution

TiltUnits = Literal["degrees", "radians", "metres", "lines_per_mm"]
CurvatureUnits = Literal[
    "radians_per_pixel_squared", "radians_per_metre_squared"
]


def tilt_to_angle(
    tilt: float | torch.Tensor,
    tilt_units: TiltUnits = "metres",
    wavenumber: float | torch.Tensor | None = None,
    focal_length: float | torch.Tensor | None = None,
) -> float | torch.Tensor:
    """Convert a tilt in ``tilt_units`` to the beam deflection angle in
    radians.

    A linear phase ramp ``k * angle * x`` steers the focal spot. This is the
    single place that maps every supported tilt representation onto that angle:

    - ``"radians"``: the beam deflection angle directly.
    - ``"degrees"``: the angle in degrees (small-angle, consistent with
      ``"radians"``).
    - ``"metres"``: a focal-plane displacement ``d``. Paraxially
      ``angle = d / focal_length``.
    - ``"lines_per_mm"``: a grating spatial frequency ``nu``. The first order
      deflects by ``angle = nu * 1e3 * wavelength`` with
      ``wavelength = 2 * pi / wavenumber``.

    Args:
        tilt: Tilt value(s) in ``tilt_units``.
        tilt_units: One of ``"radians"``, ``"degrees"``, ``"metres"``,
            ``"lines_per_mm"``.
        wavenumber: Wavenumber ``2 * pi / wavelength`` [rad/m]. Required for
            ``"lines_per_mm"``.
        focal_length: Focal length of the downstream Fourier lens [m]. Required
            for ``"metres"``.

    Returns:
        float | torch.Tensor: The beam deflection angle in radians.

    Raises:
        ValueError: when an argument required by ``tilt_units`` is missing, or
            when ``tilt_units`` is not one of the supported values.
    """
    match tilt_units:
        case "radians":
            return tilt
        case "degrees":
            return tilt * (np.pi / 180.0)
        case "metres":
            if focal_length is None:
                raise ValueError(
                    "focal_length must be provided when tilt_units is "
                    '"metres".'
                )
            return tilt / focal_length
        case "lines_per_mm":
            if wavenumber is None:
                raise ValueError(
                    "wavenumber must be provided when tilt_units is "
                    '"lines_per_mm".'
                )
            wavelength = 2 * np.pi / wavenumber
            return tilt * 1e3 * wavelength
        case _:
            raise ValueError(
                f"Unknown tilt_units {tilt_units!r}; expected one of "
                '"radians", "degrees", "metres", "lines_per_mm".'
            )


def lens_phase(
    x: ArrayOrTensor,
    y: ArrayOrTensor,
    focal_length: float | torch.Tensor,
    wavenumber: float | torch.Tensor,
) -> ArrayOrTensor:
    """Calculates the phase of an ideal lens on a 2D grid.

    Args:
        x: X coordinates.
        y: Y coordinates.
        focal_length: Focal length of the lens.
        wavenumber: Wavenumber of the light.

    Returns:
        ArrayOrTensor: Lens phase.
    """
    return -0.5 * wavenumber / focal_length * (x**2 + y**2)


def hyperbolic_lens_phase(
    x: ArrayOrTensor, y: ArrayOrTensor, focal_length: float, wavenumber: float
) -> ArrayOrTensor:
    """Calculates the phase of a lens that focuses a plane wave onto its focal
    point without aberration, on a 2D grid.

    The phase is ``-k (sqrt(r^2 + f^2) - f)``.

    Args:
        x: X coordinates in the lens plane from the optical axis, in metres.
        y: Y coordinates in the lens plane from the optical axis, in metres.
        focal_length: Focal length of the lens, in metres.
        wavenumber: Wavenumber of the light, in radians per metre.

    Returns:
        ArrayOrTensor: Lens phase in radians.
    """
    radius_squared = x**2 + y**2
    xp = array_namespace(radius_squared)
    return (
        -wavenumber
        * radius_squared
        / (xp.sqrt(radius_squared + focal_length**2) + focal_length)
    )


def defocus_phase(
    x: ArrayOrTensor,
    y: ArrayOrTensor,
    defocus: float,
    focal_length: float,
    wavenumber: float,
) -> ArrayOrTensor:
    """Calculates the SLM phase that moves the focus of the Fourier lens by
    ``defocus`` along the beam.

    A positive ``defocus`` moves the focus away from the SLM, so the camera's
    plane lies ``defocus`` before the focus. To second order in the radius, the
    phase is a lens of focal length ``-focal_length**2 / defocus``.

    Args:
        x: X coordinates on the SLM from the optical axis, in metres.
        y: Y coordinates on the SLM from the optical axis, in metres.
        defocus: How far the focus moves along the beam, in metres.
        focal_length: Focal length of the Fourier lens, in metres.
        wavenumber: Wavenumber of the light, in radians per metre.

    Returns:
        ArrayOrTensor: Defocus phase in radians.
    """
    sine_squared = (x**2 + y**2) / focal_length**2
    xp = array_namespace(sine_squared)
    return (
        wavenumber * defocus * sine_squared / (1 + xp.sqrt(1 - sine_squared))
    )


def spherical_surface(
    x: ArrayOrTensor,
    y: ArrayOrTensor,
    radius: float,
    shift_x: float = 0.0,
    shift_y: float = 0.0,
) -> ArrayOrTensor:
    """Calculates a spherical surface.

    Args:
        x: X-meshgrid [m].
        y: Y-meshgrid [m].
        radius: Radius of curvature [m].
        shift_x: X-offset of lens [m].
        shift_y: Y-offset of lens [m].

    Returns:
        ArrayOrTensor: The spherical surface [m].
    """
    xp = array_namespace(x, y)
    surface = radius * (
        1 - xp.sqrt(1 - ((x - shift_x) ** 2 + (y - shift_y) ** 2) / radius**2)
    )
    return surface


def doublet_lens(
    x: ArrayOrTensor,
    y: ArrayOrTensor,
    wavenumber: float | torch.Tensor,
    refractive_index_flint: float,
    refractive_index_crown: float,
    radius_crown: float,
    radius_crown_flint: float,
    radius_flint: float,
    shift_x: float = 0.0,
    shift_y: float = 0.0,
) -> ArrayOrTensor:
    """Calculates the phase of a doublet lens.

    Args:
        x: X-meshgrid [m].
        y: Y-meshgrid [m].
        wavenumber: Wavenumber [rad/m].
        refractive_index_flint: Refractive index of flint.
        refractive_index_crown: Refractive index of crown.
        radius_crown: Radius of curvature of the first crown surface [m].
        radius_crown_flint: Radius of curvature of the second crown surface /
            first flint surface [m].
        radius_flint: Radius of curvature of the second flint surface [m].
        shift_x: X-offset of lens [m].
        shift_y: Y-offset of lens [m].

    Returns:
        ArrayOrTensor: Phase of the doublet lens [rad].
    """
    crown_surface = spherical_surface(x, y, radius_crown, shift_x, shift_y)

    crown_flint_surface = spherical_surface(
        x, y, radius_crown_flint, shift_x, shift_y
    )

    flint_surface = spherical_surface(x, y, radius_flint, shift_x, shift_y)

    delta1 = -crown_surface + crown_flint_surface
    delta2 = flint_surface - crown_flint_surface

    return wavenumber * (
        (refractive_index_flint - 1) * delta1
        + (refractive_index_crown - 1) * delta2
    )


def linear_phase(
    x: ArrayOrTensor,
    y: ArrayOrTensor,
    tilt_x: float | torch.Tensor,
    tilt_y: float | torch.Tensor,
    tilt_units: TiltUnits = "metres",
    wavenumber: float | torch.Tensor | None = None,
    focal_length: float | torch.Tensor | None = None,
) -> ArrayOrTensor:
    """Calculates a linear phase ramp on a 2D grid.

    The phase is ``wavenumber * (angle_x * x + angle_y * y)``, where the beam
    deflection angles are obtained from the tilt via :func:`tilt_to_angle`.

    Args:
        x: X coordinates.
        y: Y coordinates.
        tilt_x: Tilt in the x direction.
        tilt_y: Tilt in the y direction.
        tilt_units: Units for tilt. Defaults to "metres".
        wavenumber: Wavenumber ``2 * pi / wavelength``. Always required. Also
            sets the wavelength for "lines_per_mm". Defaults to None.
        focal_length: Focal length required if `tilt_units` is "metres".
            Defaults to None.

    Returns:
        ArrayOrTensor: Linear phase.

    Raises:
        ValueError: when ``wavenumber`` is None.
    """
    if wavenumber is None:
        raise ValueError("wavenumber must be provided.")
    angle_x = tilt_to_angle(tilt_x, tilt_units, wavenumber, focal_length)
    angle_y = tilt_to_angle(tilt_y, tilt_units, wavenumber, focal_length)
    return wavenumber * (angle_x * x + angle_y * y)


def quadratic_phase(
    x: ArrayOrTensor,
    y: ArrayOrTensor,
    curvature: float,
    aspect_ratio: float = 0.5,
    curvature_units: CurvatureUnits = "radians_per_metre_squared",
) -> ArrayOrTensor:
    """Calculates a quadratic phase with some `curvature` and an
    `aspect_ratio` on a 2D grid.

    Args:
        x: X coordinates.
        y: Y coordinates.
        curvature: Curvature for quadratic phase.
        aspect_ratio: Aspect ratio for quadratic phase. Defaults to 0.5.
        curvature_units: Units for curvature. Defaults to
            "radians_per_metre_squared".

    Returns:
        ArrayOrTensor: Quadratic phase.
    """
    if curvature_units == "radians_per_pixel_squared":
        x = x / (x.max() - x.min()) * x.shape[1]
        y = y / (y.max() - y.min()) * y.shape[0]
    return 4 * curvature * (aspect_ratio * y**2 + (1 - aspect_ratio) * x**2)


def analytic_phase_guess(
    x: ArrayOrTensor,
    y: ArrayOrTensor,
    tilt_x: float | torch.Tensor,
    tilt_y: float | torch.Tensor,
    curvature: float,
    aspect_ratio: float = 0.5,
    tilt_units: TiltUnits = "metres",
    curvature_units: CurvatureUnits = "radians_per_metre_squared",
    wavenumber: float | torch.Tensor | None = None,
    focal_length: float | torch.Tensor | None = None,
) -> ArrayOrTensor:
    """Calculates a combined linear and quadratic phase term.

    Args:
        x: X coordinates.
        y: Y coordinates.
        tilt_x: Tilt in the x direction.
        tilt_y: Tilt in the y direction.
        curvature: Curvature for quadratic phase.
        aspect_ratio: Aspect ratio for quadratic phase. Defaults to 0.5.
        tilt_units: Units for tilt. Defaults to "metres".
        curvature_units: Units for curvature. Defaults to
            "radians_per_metre_squared".
        wavenumber: Wavenumber for linear phase. Always required. Defaults to
            None.
        focal_length: Focal length for linear phase. Required if tilt_units is
            "metres". Defaults to None.

    Returns:
        ArrayOrTensor: Combined linear and quadratic phase.
    """
    linear_phase_term = linear_phase(
        x, y, tilt_x, tilt_y, tilt_units, wavenumber, focal_length
    )
    quadratic_phase_term = quadratic_phase(
        x, y, curvature, aspect_ratio, curvature_units
    )
    return linear_phase_term + quadratic_phase_term


def gaussian_phase_guess(
    x: ArrayOrTensor,
    y: ArrayOrTensor,
    input_beam_radius: tuple[float, float],
    output_beam_radius: tuple[float | None, float | None],
    focal_length: float,
    wavenumber: float,
    output_beam_shift: tuple[float, float] = (0.0, 0.0),
    angle_degrees: float = 0.0,
) -> ArrayOrTensor:
    """A lens that shapes a Gaussian beam with ``input_beam_radius`` into a
    Gaussian spot in the Fourier plane with the specified
    ``output_beam_radius``, placed at ``output_beam_shift``.

    The lens is a cylindrical lens along each of two axes. The axes are x and
    y, turned by ``angle_degrees`` about the SLM's centre. Both radius pairs
    run along these axes.

    Args:
        x: X coordinates in the SLM plane, in metres.
        y: Y coordinates in the SLM plane, in metres.
        input_beam_radius: Radius of the incident Gaussian beam in metres,
            along each axis, as a pair.
        output_beam_radius: Wanted radius in the Fourier plane in metres, along
            each axis, as a pair. ``None`` leaves that axis unshaped.
        focal_length: Focal length of the Fourier lens in metres.
        wavenumber: Wavenumber ``2 * pi / wavelength``.
        output_beam_shift: Where to place the spot in the Fourier plane, as an
            ``(x, y)`` displacement from the optical axis in metres. It is not
            turned.
        angle_degrees: The angle of the axes from +x towards +y, in degrees.

    Returns:
        ArrayOrTensor: The phase in radians, on the grid of ``x`` and ``y``.

    Raises:
        ValueError: An output radius is not above the diffraction-limited focal
            spot, or both axes are left unshaped.
    """
    radius_x, radius_y = input_beam_radius
    output_x, output_y = output_beam_radius

    if output_x is None and output_y is None:
        raise ValueError("At least one axis needs an output radius to shape.")

    wavelength = 2 * np.pi / wavenumber

    xp = array_namespace(x)
    phase = xp.zeros_like(x)

    angle = np.radians(angle_degrees)
    along = x * np.cos(angle) + y * np.sin(angle)
    across = y * np.cos(angle) - x * np.sin(angle)
    axes = ((along, radius_x, output_x), (across, radius_y, output_y))
    for coordinate, radius, output in axes:
        if output is None:
            continue
        focal_spot = get_focal_spot_radius(radius, wavelength, focal_length)
        if output <= focal_spot:
            raise ValueError(
                f"An output radius of {output} m is at or below the "
                f"diffraction limit of {focal_spot} m, which no lens can "
                "reach."
            )
        lens = beam_shaping_focal_length(
            radius, focal_length, output, wavelength
        )
        # TODO: Make lens_phase() accept different focal lengths for x and y.
        phase = phase + lens_phase(
            coordinate, xp.zeros_like(coordinate), lens, wavenumber
        )

    shift_x, shift_y = output_beam_shift
    if shift_x or shift_y:
        phase = phase + linear_phase(
            x,
            y,
            shift_x,
            shift_y,
            tilt_units="metres",
            wavenumber=wavenumber,
            focal_length=focal_length,
        )
    return phase


def binary_phase_grating(
    shape: tuple[int, int],
    axis: int = 1,
    high: float = np.pi,
    low: float = 0.0,
) -> NDArray[np.float64]:
    """A period-2-pixel binary phase grating (the SLM Nyquist grating).

    Every other line along ``axis`` is set to ``high`` and the rest to ``low``.
    Applied to the unmodulated SLM area it deflects the light into the plus and
    minus first Nyquist orders, away from the bright zeroth order.

    Args:
        shape: Output shape (height, width).
        axis: Axis whose lines alternate. ``1`` (the default) alternates
            columns for a vertical grating, ``0`` alternates rows.
        high: Phase of every other line. Defaults to ``np.pi``.
        low: Phase of the remaining lines. Defaults to ``0.0``.

    Returns:
        NDArray[np.float64]: The grating phase, shape ``shape``.

    Raises:
        ValueError: when ``axis`` is neither 0 nor 1.
    """
    grating = np.full(shape, low, dtype=float)
    if axis == 1:
        grating[:, 1::2] = high
    elif axis == 0:
        grating[1::2, :] = high
    else:
        raise ValueError("axis must be 0 or 1.")
    return grating


def band_limited_random_phase(
    band_mask: torch.Tensor,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Random phase with light that fills ``band_mask`` in the Fourier plane.

    Args:
        band_mask: The band-limiting mask, in the centred layout of
            :func:`~hologradpy.fourier_transforms.fft_2d`.
        generator: Random number generator, the global one for None.

    Returns:
        torch.Tensor: The phase in ``[0, 2 * pi)``, shaped like ``band_mask``.
    """
    white = torch.randn(
        band_mask.shape,
        generator=generator,
        device=band_mask.device,
        dtype=torch.complex64,
    )
    field = fourier_filter(white, band_mask)
    return torch.remainder(torch.angle(field), 2 * torch.pi)


def random_diversity_phase(
    band_mask: torch.Tensor,
    weights: torch.Tensor,
    rms: float,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Smooth random phase with its diffracted light inside ``band_mask`` in
    the Fourier plane.

    Real white noise is filtered by the band. The piston and the tilt are
    removed by a least-squares fit weighted by ``weights``. The result is
    scaled to the weighted RMS, ``rms``. A tilt only moves the pattern the
    phase diffracts, so the phase lies in the band up to the plane removed.

    Args:
        band_mask: The band-limiting mask, in the centred layout of
            :func:`~hologradpy.fourier_transforms.fft_2d`.
        weights: The weight of every pixel, such as the intensity of the beam,
            in the shape of ``band_mask``.
        rms: The RMS of the phase over ``weights``, in radians.
        generator: Random number generator, the global one for None.

    Returns:
        torch.Tensor: The phase in radians, in float64 and shaped like
        ``band_mask``.
    """
    white = torch.randn(
        band_mask.shape,
        generator=generator,
        device=band_mask.device,
        dtype=torch.float64,
    )
    phase = fourier_filter(white, band_mask)
    weights = weights.to(phase).reshape(-1)
    grid_x, grid_y = get_pixel_grid(
        as_resolution(phase.shape), phase.device, phase.dtype
    )
    plane_basis = torch.stack(
        (torch.ones_like(grid_x), grid_x, grid_y)
    ).reshape(3, -1)
    # The weighted least-squares plane, from its 3 x 3 normal equations.
    weighted_basis = plane_basis * weights
    plane = torch.linalg.solve(
        weighted_basis @ plane_basis.T, weighted_basis @ phase.reshape(-1)
    )
    phase = phase - (plane @ plane_basis).reshape(phase.shape)

    weighted_rms = torch.sqrt(
        (weights * phase.reshape(-1) ** 2).sum() / weights.sum()
    )
    return phase * (rms / float(weighted_rms))


def vortex_phase(
    x: torch.Tensor,
    y: torch.Tensor,
    center_coordinates: torch.Tensor,
    charge: torch.Tensor,
) -> torch.Tensor:
    """Calculate the phase of an optical vortex at given
    ``center_coordinates`` with a given ``charge``.

    Args:
        x: x-coordinates of the spatial grid.
        y: y-coordinates of the spatial grid.
        center_coordinates: Coordinates of the vortex center. The
            x-coordinate is in ``center_coordinates[0]`` and the
            y-coordinate is in ``center_coordinates[1]``.
        charge: Charge of the vortex.

    Returns:
        torch.Tensor: The phase of the vortex.
    """
    phase = charge * torch.angle(
        x - center_coordinates[0] + 1j * (y - center_coordinates[1])
    )
    return phase


def vortex_field(
    x: torch.Tensor,
    y: torch.Tensor,
    vortex_coordinates: torch.Tensor,
    charges: torch.Tensor,
) -> torch.Tensor:
    """Calculate the electric field of multiple vortices at given
    ``vortex_coordinates`` with given ``charges``.

    Args:
        x: x-coordinates of the spatial grid.
        y: y-coordinates of the spatial grid.
        vortex_coordinates: Coordinates of the vortex centers.
            x-coordinates are in ``vortex_coordinates[:, 0]`` and
            y-coordinates are in ``vortex_coordinates[:, 1]``.
        charges: Charges of the vortices.

    Returns:
        torch.Tensor: The resulting electric field with vortices, one
        everywhere when there are none.
    """
    if vortex_coordinates.shape[0] == 0:
        return torch.ones_like(x + 1j * y)
    for i in range(vortex_coordinates.shape[0]):
        charge = charges[i]
        center = vortex_coordinates[i, :]
        if i == 0:
            field = torch.exp(1j * vortex_phase(x, y, center, charge))
        else:
            field *= torch.exp(1j * vortex_phase(x, y, center, charge))
    return field


def hermite_gaussian_phase(
    x: ArrayOrTensor,
    y: ArrayOrTensor,
    m: int,
    n: int,
    beam_radius: float | None = None,
) -> ArrayOrTensor:
    """The phase of the Hermite-Gaussian mode HG(m, n), about (0, 0) of ``x``
    and ``y``.

    Args:
        x: x coordinates of the grid.
        y: y coordinates of the grid.
        m: The order along x, 0 or above.
        n: The order along y, 0 or above.
        beam_radius: The 1/e^2 intensity radius of the beam. Orders of 2 and
            above need it, since their dark lines lie at multiples of it.
            Orders 0 and 1 have their dark lines on the axes, so they need
            none.

    Returns:
        ArrayOrTensor: The phase, 0 or pi, in the type and dtype of ``x``.

    Raises:
        ValueError: An order is negative, or an order of 2 or above has no
            ``beam_radius``.
    """
    if m < 0 or n < 0:
        raise ValueError(
            f"The orders are 0 or above, got m = {m} and n = {n}."
        )
    if max(m, n) > 1 and beam_radius is None:
        raise ValueError(
            f"HG({m}, {n}) has dark lines off the axes, at multiples of the "
            "beam radius, so give beam_radius."
        )
    scale = 1.0 if beam_radius is None else np.sqrt(2.0) / beam_radius
    sign = _hermite(m, x * scale) * _hermite(n, y * scale)
    # pi in the type and dtype of x.
    return (x * 0 + np.pi) * (sign < 0)


def _hermite(order: int, u: ArrayOrTensor) -> ArrayOrTensor:
    """The physicists' Hermite polynomial ``H_order`` at ``u``, from its
    recurrence ``H_(k+1) = 2 u H_k - 2 k H_(k-1)``.
    """
    previous, current = u * 0 + 1, 2 * u
    if order == 0:
        return previous
    for k in range(1, order):
        previous, current = current, 2 * u * current - 2 * k * previous
    return current
