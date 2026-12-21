"""Analytic amplitude/intensity profiles, apertures and blurring on a 2D
grid.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Literal

import numpy as np
from numpy.typing import NDArray
from scipy.special import erf as erf_scipy

import torch
from torch import erf as erf_torch

from array_api_compat import array_namespace

from ..grids import get_spatial_grid
from ..utils import ArrayOrTensor, unsqueeze_to

# The error function of each array namespace, keyed by the library it wraps.
_ERF_BY_NAMESPACE: dict[str, Callable[[Any], Any]] = {
    "torch": erf_torch,
    "numpy": erf_scipy,
}


# Intensity profiles
def gaussian_beam_intensity_1D(
    x: ArrayOrTensor,
    beam_radius: float,
    shift: float = 0.0,
    intensity: float = 1.0,
    offset: float = 0.0,
) -> ArrayOrTensor:
    """Gaussian beam intensity along one axis.

    Args:
        x: Coordinates along the axis.
        beam_radius: 1/e^2 intensity radius of the beam.
        shift: Shift of the beam center. Defaults to 0.0.
        intensity: Peak intensity of the beam. Defaults to 1.0.
        offset: Offset added to the intensity. Defaults to 0.0.

    Returns:
        ArrayOrTensor: Gaussian beam intensity.
    """
    xp = array_namespace(x)
    return intensity * xp.exp(-2 * (x - shift) ** 2 / beam_radius**2) + offset


def gaussian_beam_intensity(
    x: ArrayOrTensor,
    y: ArrayOrTensor,
    beam_radius_major: float,
    beam_radius_minor: float | None = None,
    shift_x: float = 0.0,
    shift_y: float = 0.0,
    intensity: float = 1.0,
    offset: float = 0.0,
    angle_degrees: float = 0.0,
) -> ArrayOrTensor:
    """Gaussian beam intensity on a 2D grid, round or elliptical.

    A round beam has one 1/e^2 radius. An elliptical beam has its major radius
    along its long axis and its minor radius across it. The long axis is turned
    counterclockwise from +x by ``angle_degrees``, about the beam's centre. The
    angle leaves a round beam as it is.

    Args:
        x: X coordinates.
        y: Y coordinates.
        beam_radius_major: The 1/e^2 intensity radius along the beam's long
            axis, or in every direction for a round beam.
        beam_radius_minor: The 1/e^2 intensity radius across the long axis.
            None, the default, makes the beam round.
        shift_x: X shift of the beam center. Defaults to 0.0.
        shift_y: Y shift of the beam center. Defaults to 0.0.
        intensity: Peak intensity of the beam. Defaults to 1.0.
        offset: Offset added to the intensity. Defaults to 0.0.
        angle_degrees: The counterclockwise angle of the long axis from +x, in
            degrees. Defaults to 0.0.

    Returns:
        ArrayOrTensor: Gaussian beam intensity.

    Raises:
        ValueError: The minor radius is larger than the major radius.
    """
    xp = array_namespace(x, y)
    major = beam_radius_major
    minor = _minor_radius(major, beam_radius_minor)
    dx, dy = x - shift_x, y - shift_y
    if minor == major:
        exponent = (dx**2 + dy**2) / major**2
    else:
        angle = math.radians(angle_degrees)
        along = dx * math.cos(angle) + dy * math.sin(angle)
        across = dy * math.cos(angle) - dx * math.sin(angle)
        exponent = along**2 / major**2 + across**2 / minor**2
    return intensity * xp.exp(-2 * exponent) + offset


def _minor_radius(major: float, minor: float | None) -> float:
    """The minor radius of a beam: ``minor``, or ``major`` for a round beam.

    Raises:
        ValueError: ``minor`` is larger than ``major``.
    """
    if minor is None:
        return major
    if minor > major:
        raise ValueError(
            f"The minor radius {minor} is larger than the major radius "
            f"{major}. Swap them and turn the beam by 90 degrees."
        )
    return minor


def super_gaussian(
    x: ArrayOrTensor,
    y: ArrayOrTensor,
    shift_x: int,
    shift_y: int,
    number_of_pixels_x: int,
    number_of_pixels_y: int,
    sigma_x: float,
    sigma_y: float,
    amplitude: float = 1.0,
    offset: float = 0.0,
) -> ArrayOrTensor:
    """2D super-Gaussian intensity distribution.

    Args:
        x: X meshgrid.
        y: Y meshgrid.
        shift_x: X-offset of the Gaussian.
        shift_y: Y-offset of the Gaussian.
        number_of_pixels_x: X-order.
        number_of_pixels_y: Y-order.
        sigma_x: X-width.
        sigma_y: Y-width.
        amplitude: Amplitude. Defaults to 1.0.
        offset: Offset. Defaults to 0.0.

    Returns:
        ArrayOrTensor: 2D super-Gaussian.
    """
    xp = array_namespace(x, y)
    return (
        amplitude
        * xp.exp(-2 * (xp.abs(x - shift_x) / sigma_x) ** number_of_pixels_x)
        * xp.exp(-2 * (xp.abs(y - shift_y) / sigma_y) ** number_of_pixels_y)
        + offset
    )


def gaussian_spot_array(
    x: ArrayOrTensor,
    y: ArrayOrTensor,
    number_of_rows: int,
    number_of_columns: int,
    shift_x: float,
    shift_y: float,
    spot_separation: float,
    beam_radius_major: float,
    beam_radius_minor: float | None = None,
    angle_degrees: float = 0.0,
) -> ArrayOrTensor:
    """Array of Gaussian spots with equal spacing.

    The grid runs along x and y. Each spot is a :func:`gaussian_beam_intensity`
    with the radii and the angle given.

    Args:
        x: X coordinates.
        y: Y coordinates.
        number_of_rows: Number of array rows.
        number_of_columns: Number of array columns.
        shift_x: X coordinate of the array's centre.
        shift_y: Y coordinate of the array's centre.
        spot_separation: Separation between neighboring spots.
        beam_radius_major: The 1/e^2 radius along each spot's long axis, or in
            every direction for round spots.
        beam_radius_minor: The 1/e^2 radius across each spot's long axis. None,
            the default, makes the spots round.
        angle_degrees: The counterclockwise angle of each spot's long axis from
            +x, in degrees. Defaults to 0.0.

    Returns:
        ArrayOrTensor: Spot array.

    Raises:
        ValueError: The minor radius is larger than the major radius.
    """
    xp = array_namespace(x, y)

    spots = xp.zeros_like(x)
    vertical_extent = (number_of_rows - 1) * spot_separation
    horizontal_extent = (number_of_columns - 1) * spot_separation

    for i in range(number_of_rows):
        for j in range(number_of_columns):
            spots = spots + gaussian_beam_intensity(
                x,
                y,
                beam_radius_major,
                beam_radius_minor,
                shift_x=shift_x + j * spot_separation - horizontal_extent / 2,
                shift_y=shift_y + i * spot_separation - vertical_extent / 2,
                angle_degrees=angle_degrees,
            )
    return spots


def gaussian_ring(
    x: ArrayOrTensor,
    y: ArrayOrTensor,
    shift_x: int,
    shift_y: int,
    radius: float,
    ring_sigma: float,
    amplitude: float = 1.0,
) -> ArrayOrTensor:
    """Ring with a Gaussian radial profile.

    Args:
        x: X meshgrid.
        y: Y meshgrid.
        shift_x: X-offset of the ring.
        shift_y: Y-offset of the ring.
        radius: Radius of the ring.
        ring_sigma: Width of the Gaussian profile.
        amplitude: Amplitude. Defaults to 1.0.

    Returns:
        ArrayOrTensor: Ring with a Gaussian profile.
    """
    xp = array_namespace(x, y)
    return amplitude * xp.exp(
        -2
        * (xp.sqrt((x - shift_x) ** 2 + (y - shift_y) ** 2) - radius) ** 2
        / ring_sigma**2
    )


def top_hat_gaussian_shoulders(
    x: ArrayOrTensor,
    shift: float,
    plateau_width: float,
    shoulder_radius: float,
    amplitude: float,
) -> ArrayOrTensor:
    """This function describes the convolution of a boxcar function with the
    intensity profile of a Gaussian beam, resulting in a top hat with soft
    shoulders. The Gaussian beam radius determines `shoulder_radius`. The width
    of the flat plateau is specified by `plateau_width` (1 - 1/e^4 intensity
    threshold). The width of the original boxcar function is
    `plateau_width + 2 * shoulder_radius`.

    Args:
        x: X coordinates.
        shift: Center of the top hat.
        plateau_width: Width of the flat plateau (1 - 1/e^4 intensity
            threshold).
        shoulder_radius: Radius of the Gaussian shoulders.
        amplitude: Amplitude of the top hat.

    Returns:
        ArrayOrTensor: Top hat with Gaussian shoulders.

    Raises:
        ValueError: when the array namespace of `x` is neither numpy nor torch.
    """
    xp = array_namespace(x)
    backend_name = xp.__name__.split(".")[1]
    if backend_name not in _ERF_BY_NAMESPACE:
        raise ValueError(f"Unsupported array namespace: {xp}")
    erf = _ERF_BY_NAMESPACE[backend_name]

    width = plateau_width + 2 * shoulder_radius
    a = math.sqrt(2) * shoulder_radius
    x = x - shift
    return (
        0.5 * amplitude * (erf((width - 2 * x) / a) + erf((width + 2 * x) / a))
    )


def top_hat_2D(
    x: ArrayOrTensor,
    y: ArrayOrTensor,
    shift_x: float,
    shift_y: float,
    plateau_width_x: float,
    plateau_width_y: float,
    shoulder_radius_x: float,
    shoulder_radius_y: float,
    amplitude: float,
) -> ArrayOrTensor:
    """2D top hat with Gaussian shoulders.

    Args:
        x: X meshgrid.
        y: Y meshgrid.
        shift_x: X-offset of the top hat.
        shift_y: Y-offset of the top hat.
        plateau_width_x: Width of the flat plateau in the x-direction
            (1 - 1/e^4 intensity threshold).
        plateau_width_y: Width of the flat plateau in the y-direction
            (1 - 1/e^4 intensity threshold).
        shoulder_radius_x: Radius of the Gaussian shoulders in the x-direction.
        shoulder_radius_y: Radius of the Gaussian shoulders in the y-direction.
        amplitude: Amplitude of the top hat.

    Returns:
        ArrayOrTensor: 2D top hat with Gaussian shoulders.
    """
    x_term = top_hat_gaussian_shoulders(
        x, shift_x, plateau_width_x, shoulder_radius_x, amplitude
    )
    y_term = top_hat_gaussian_shoulders(
        y, shift_y, plateau_width_y, shoulder_radius_y, 1.0
    )
    return x_term * y_term


def top_hat_1D(
    x: ArrayOrTensor,
    y: ArrayOrTensor,
    plateau_width: float,
    shoulder_radius: float,
    beam_radius: float,
    axis: Literal["x", "y"] = "y",
    shift_x: float = 0.0,
    shift_y: float = 0.0,
    intensity: float = 1.0,
    angle_degrees: float = 0.0,
) -> ArrayOrTensor:
    """A top hat with Gaussian shoulders along one axis and a Gaussian beam
    profile across the other.

    The line is turned counterclockwise by ``angle_degrees``, about its centre
    ``(shift_x, shift_y)``.

    Args:
        x: X meshgrid.
        y: Y meshgrid.
        plateau_width: Length of the flat plateau along the line
            (1 - 1/e^4 intensity threshold).
        shoulder_radius: Radius of the Gaussian shoulders capping the ends.
        beam_radius: 1/e^2 intensity radius across the line.
        axis: The axis the flat direction runs along before the turn, `"x"` or
            `"y"`. Defaults to `"y"`, a line standing upright with the Gaussian
            across it in x.
        shift_x: X-offset of the line. Defaults to 0.0.
        shift_y: Y-offset of the line. Defaults to 0.0.
        intensity: Peak intensity. Defaults to 1.0.
        angle_degrees: The counterclockwise angle of the line, in degrees.
            Defaults to 0.0.

    Returns:
        ArrayOrTensor: The line profile, peaking at `intensity`.

    Raises:
        ValueError: when `axis` is neither `"x"` nor `"y"`.
    """
    dx, dy = x - shift_x, y - shift_y
    if angle_degrees:
        angle = math.radians(angle_degrees)
        dx, dy = (
            dx * math.cos(angle) + dy * math.sin(angle),
            dy * math.cos(angle) - dx * math.sin(angle),
        )
    match axis:
        case "y":
            along, across = dy, dx
        case "x":
            along, across = dx, dy
        case _:
            raise ValueError(f"axis must be 'x' or 'y', not {axis!r}.")

    plateau = top_hat_gaussian_shoulders(
        along, 0.0, plateau_width, shoulder_radius, 1.0
    )
    profile = gaussian_beam_intensity_1D(across, beam_radius)
    return intensity * plateau * profile


# Binary masks
def gaussian_blur(
    input: torch.Tensor,
    beam_radius_major: float,
    beam_radius_minor: float | None = None,
    angle_degrees: float = 0.0,
) -> torch.Tensor:
    """Blurs the input tensor with the intensity distribution of a Gaussian
    focal spot.

    The kernel is a :func:`gaussian_beam_intensity`. Its side is set by the
    major radius. It has the input's dtype and device.

    Args:
        input: Input tensor.
        beam_radius_major: The 1/e^2 radius in pixels along the spot's long
            axis, or in every direction for a round spot.
        beam_radius_minor: The 1/e^2 radius in pixels across the long axis.
            None, the default, makes the spot round.
        angle_degrees: The counterclockwise angle of the long axis from +x, in
            degrees. Defaults to 0.0.

    Returns:
        torch.Tensor: Blurred output tensor.

    Raises:
        ValueError: The minor radius is larger than the major radius.
    """
    kernel_size = int(3 * beam_radius_major // 2 * 2 + 1)
    # A unit pixel size in the input's dtype, so the grid and the kernel have
    # it too. conv2d refuses a kernel of another dtype.
    kernel_grid = get_spatial_grid(
        (kernel_size, kernel_size),
        pixel_size=torch.ones(2, dtype=input.dtype, device=input.device),
        device=input.device,
    )
    kernel = gaussian_beam_intensity(
        *kernel_grid,
        beam_radius_major,
        beam_radius_minor,
        angle_degrees=angle_degrees,
    )
    kernel /= kernel.sum()
    kernel = unsqueeze_to(kernel, 4)

    input = unsqueeze_to(input, 4)

    return torch.nn.functional.conv2d(input, kernel, padding="same").squeeze()


def laser_speckle_intensity(
    resolution: tuple[int, int],
    pixel_size: float,
    grain_radius_major: float,
    grain_radius_minor: float | None = None,
    angle_degrees: float = 0.0,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """A static, laser-speckle intensity pattern.

    Models a fixed scattering surface: complex Gaussian white noise is low-pass
    filtered (a Gaussian blur with the grain radii) to set the speckle grain
    size, and the squared magnitude gives the intensity. The first-order
    statistics are the expected negative-exponential (``std/mean ~= 1``). The
    result is normalized to unit mean, and the physical scale is applied
    separately (e.g. by
    :class:`~hologradpy.optics.modules.hardware_models.background_scatter.BackgroundScatter`,
    which scales it to a total background power).

    Args:
        resolution: Output resolution ``(height, width)`` in pixels.
        pixel_size: Pixel size in metres, used to convert the grain radii to
            pixels (square pixels assumed).
        grain_radius_major: Speckle grain radius in metres along the grains'
            long axis, or in every direction for round grains. It is at least a
            pixel.
        grain_radius_minor: Speckle grain radius in metres across the long
            axis, at least a pixel. None, the default, makes the grains round.
        angle_degrees: The counterclockwise angle of the grains' long axis from
            +x, in degrees. Defaults to 0.0.
        device: Device for the generated tensor.
        dtype: Real dtype of the returned intensity map.
        generator: Optional RNG for reproducible speckle.

    Returns:
        torch.Tensor: A ``(height, width)`` unit-mean speckle-intensity tensor.
    """
    height, width = resolution
    major = max(grain_radius_major / pixel_size, 1.0)
    minor = None
    if grain_radius_minor is not None:
        minor = max(grain_radius_minor / pixel_size, 1.0)
    real = torch.randn((height, width), device=device, generator=generator)
    imaginary = torch.randn(
        (height, width), device=device, generator=generator
    )
    real = gaussian_blur(real, major, minor, angle_degrees)
    imaginary = gaussian_blur(imaginary, major, minor, angle_degrees)
    intensity = real**2 + imaginary**2
    intensity = intensity / intensity.mean()
    return intensity.to(dtype)


def checkerboard(
    resolution: tuple[int, int],
    number_of_squares: tuple[int, int],
    square_size: int | None = None,
    shift: tuple[int, int] = (0, 0),
    dark_square_brightness: float = 0.0,
    light_square_brightness: float = 1.0,
    device: torch.device | None = None,
) -> NDArray | torch.Tensor:
    """A checkerboard pattern, centered (and shifted) in a zero border.

    The cheap integer pattern is built with numpy and returned as a numpy
    array, or as a torch tensor on ``device`` when one is given.

    Args:
        resolution: Output resolution ``(height, width)`` in pixels.
        number_of_squares: Number of squares along the ``(y, x)`` axes.
        square_size: Side length of each square in pixels. If ``None``, the
            largest that fits ``number_of_squares`` into ``resolution``.
        shift: Shift of the board as ``(column, row)`` pixels, towards larger
            indices.
        dark_square_brightness: Value of the dark squares.
        light_square_brightness: Value of the light squares.
        device: If given, return a torch tensor on that device, otherwise
            numpy.

    Returns:
        NDArray | torch.Tensor: A ``(height, width)`` array with the
        checkerboard pattern.
    """
    height, width = resolution
    number_of_squares_y, number_of_squares_x = number_of_squares
    if square_size is None:
        square_size = min(
            width // number_of_squares_x, height // number_of_squares_y
        )
    board_height = number_of_squares_y * square_size
    board_width = number_of_squares_x * square_size

    rows = np.arange(board_height)[:, None]
    columns = np.arange(board_width)[None, :]
    parity = ((columns // square_size) + (rows // square_size)) % 2
    board = dark_square_brightness + parity * (
        light_square_brightness - dark_square_brightness
    )

    # Center the board in a zero border, then apply the shift. The caller sizes
    # the board so it stays within the frame.
    shift_column, shift_row = shift
    output = np.zeros((height, width))
    top = (height - board_height) // 2 + shift_row
    left = (width - board_width) // 2 + shift_column
    output[top : top + board_height, left : left + board_width] = board

    if device is not None:
        return torch.as_tensor(output, dtype=torch.float32, device=device)
    return output
