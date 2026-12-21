"""Binary geometric masks on a 2D coordinate grid."""

from __future__ import annotations

from typing import Any, Protocol, TypeVar

import numpy as np
from numpy.typing import NDArray
from torch import Tensor

from array_api_compat import array_namespace

# The result of comparing a coordinate grid with a number, a bool NumPy array
# for a NumPy grid and a bool tensor for a tensor grid.
Mask = TypeVar("Mask")
Mask_co = TypeVar("Mask_co", covariant=True)


class CoordinateGrid(Protocol[Mask_co]):
    """A NumPy array or a tensor of coordinates, with the operations of the
    masks.

    The arithmetic returns a grid with the same mask type, and a comparison
    with a number returns the mask.
    """

    def __add__(self, other: Any, /) -> CoordinateGrid[Mask_co]: ...
    def __sub__(self, other: Any, /) -> CoordinateGrid[Mask_co]: ...
    def __truediv__(self, other: Any, /) -> CoordinateGrid[Mask_co]: ...
    def __pow__(self, other: Any, /) -> CoordinateGrid[Mask_co]: ...
    def __lt__(self, other: Any, /) -> Mask_co: ...


def rectangular_mask(
    x: CoordinateGrid[Mask],
    y: CoordinateGrid[Mask],
    width: float | Tensor,
    height: float | Tensor,
    shift_x: float = 0.0,
    shift_y: float = 0.0,
) -> Mask:
    """Rectangular mask with given width, height, and center.

    Args:
        x: X coordinates.
        y: Y coordinates.
        width: Width of the rectangle.
        height: Height of the rectangle.
        shift_x: X shift of the rectangle center. Defaults to 0.0.
        shift_y: Y shift of the rectangle center. Defaults to 0.0.

    Returns:
        Mask: True inside the rectangle, as a bool array of the kind of ``x``.
    """
    xp = array_namespace(x, y)
    return (xp.abs(x - shift_x) < width / 2) & (
        xp.abs(y - shift_y) < height / 2
    )


def elliptical_mask(
    x: CoordinateGrid[Mask],
    y: CoordinateGrid[Mask],
    radius_x: float,
    radius_y: float,
    shift_x: float = 0.0,
    shift_y: float = 0.0,
) -> Mask:
    """Create an elliptical mask with given semi-axes and center.

    Reduces exactly to :func:`circular_mask` when the two semi-axes are equal.

    Args:
        x: X coordinates.
        y: Y coordinates.
        radius_x: Semi-axis along x.
        radius_y: Semi-axis along y.
        shift_x: X shift of the ellipse center. Defaults to 0.0.
        shift_y: Y shift of the ellipse center. Defaults to 0.0.

    Returns:
        Mask: True inside the ellipse, as a bool array of the kind of ``x``.
    """
    return ((x - shift_x) / radius_x) ** 2 + (
        (y - shift_y) / radius_y
    ) ** 2 < 1.0


def circular_mask(
    x: CoordinateGrid[Mask],
    y: CoordinateGrid[Mask],
    radius: float,
    shift_x: float = 0.0,
    shift_y: float = 0.0,
) -> Mask:
    """Create a circular mask with a given radius and center.

    Args:
        x: X coordinates.
        y: Y coordinates.
        radius: Radius of the circle.
        shift_x: X shift of the circle center. Defaults to 0.0.
        shift_y: Y shift of the circle center. Defaults to 0.0.

    Returns:
        Mask: True inside the circle, as a bool array of the kind of ``x``.
    """
    return ((x - shift_x) ** 2 + (y - shift_y) ** 2) ** 0.5 < radius


def disc_mask(
    shape: tuple[int, int], center: tuple[float, float], radius: float
) -> NDArray:
    """Boolean pixel mask, True inside the disc of ``radius`` around
    ``center``.

    Args:
        shape: Image shape ``(height, width)``.
        center: Disc center ``(column, row)`` in pixels.
        radius: Disc radius in pixels.
    """
    rows, columns = np.indices(shape)
    return (columns - center[0]) ** 2 + (rows - center[1]) ** 2 <= radius**2
