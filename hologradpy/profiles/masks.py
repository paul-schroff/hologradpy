"""Binary geometric masks on a 2D coordinate grid."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from torch import Tensor

from array_api_compat import array_namespace

from ..utils import ArrayOrTensor


def rectangular_mask(
    x: ArrayOrTensor,
    y: ArrayOrTensor,
    width: float | Tensor,
    height: float | Tensor,
    shift_x: float = 0.0,
    shift_y: float = 0.0,
) -> ArrayOrTensor:
    """Rectangular mask with given width, height, and center.

    Args:
        x: X coordinates.
        y: Y coordinates.
        width: Width of the rectangle.
        height: Height of the rectangle.
        shift_x: X shift of the rectangle center. Defaults to 0.0.
        shift_y: Y shift of the rectangle center. Defaults to 0.0.

    Returns:
        ArrayOrTensor: Binary mask.
    """
    xp = array_namespace(x, y)
    return (xp.abs(x - shift_x) < width / 2) & (xp.abs(y - shift_y) < height / 2)


def elliptical_mask(
    x: ArrayOrTensor,
    y: ArrayOrTensor,
    radius_x: float,
    radius_y: float,
    shift_x: float = 0.0,
    shift_y: float = 0.0,
) -> ArrayOrTensor:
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
        ArrayOrTensor: Binary mask.
    """
    return ((x - shift_x) / radius_x) ** 2 + ((y - shift_y) / radius_y) ** 2 < 1.0


def circular_mask(
    x: ArrayOrTensor,
    y: ArrayOrTensor,
    radius: float,
    shift_x: float = 0.0,
    shift_y: float = 0.0,
) -> ArrayOrTensor:
    """Create a circular mask with a given radius and center.

    Args:
        x: X coordinates.
        y: Y coordinates.
        radius: Radius of the circle.
        shift_x: X shift of the circle center. Defaults to 0.0.
        shift_y: Y shift of the circle center. Defaults to 0.0.

    Returns:
        ArrayOrTensor: Binary mask.
    """
    return ((x - shift_x) ** 2 + (y - shift_y) ** 2) ** 0.5 < radius


def disc_mask(
    shape: tuple[int, int], center: tuple[float, float], radius: float
) -> NDArray:
    """Boolean pixel mask, True inside the disc of ``radius`` around ``center``.

    Args:
        shape: Image shape ``(height, width)``.
        center: Disc center ``(column, row)`` in pixels.
        radius: Disc radius in pixels.
    """
    rows, columns = np.indices(shape)
    return (columns - center[0]) ** 2 + (rows - center[1]) ** 2 <= radius**2
