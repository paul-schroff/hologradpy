"""Arrays of focal spots, as positions in the focal plane and relative
intensities.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .serialization import Record, record_type


@record_type("spot_array")
@dataclass(eq=False, init=False)
class SpotArray(Record):
    """Focal spots at set positions, with set relative intensities.

    The positions are ``(x, y)`` in metres in the focal plane, from the zeroth
    order. Only the ratios of the intensities matter, and they are stored as
    given. A spot of zero intensity stays dark, and at least one spot holds
    light. The arrays are checked once, when a spot array is made.
    :meth:`scaled` and :meth:`moved` return new spot arrays, checked in the
    same way.
    """

    #: The ``(N, 2)`` positions, ``(x, y)`` in metres from the zeroth order.
    positions: NDArray[np.float64]
    #: The ``(N,)`` relative intensities.
    intensities: NDArray[np.float64]

    def __init__(
        self, positions: ArrayLike, intensities: ArrayLike | None = None
    ) -> None:
        """
        Args:
            positions: ``(N, 2)`` focal-plane positions, ``(x, y)`` in metres
                from the zeroth order.
            intensities: ``(N,)`` relative intensities, zero or above. Defaults
                to equal ones.

        Raises:
            ValueError: The positions are not ``(N, 2)`` with N at least 1, or
                one is not finite or repeats another. The intensities are not
                one per position, one is negative or not finite, or all are
                zero.
        """
        positions = np.array(positions, dtype=np.float64)
        if (
            positions.ndim != 2
            or positions.shape[1] != 2
            or len(positions) == 0
        ):
            raise ValueError(
                "The positions are an (N, 2) array of (x, y), got shape "
                f"{positions.shape}."
            )
        not_finite = ~np.isfinite(positions).all(axis=1)
        if not_finite.any():
            raise ValueError(
                f"Positions {np.flatnonzero(not_finite).tolist()} are not "
                f"finite."
            )
        _, group_of_position, positions_in_group = np.unique(
            positions, axis=0, return_inverse=True, return_counts=True
        )
        repeated = positions_in_group[group_of_position.reshape(-1)] > 1
        if repeated.any():
            raise ValueError(
                f"Positions {np.flatnonzero(repeated).tolist()} each repeat "
                "another position."
            )

        number_of_spots = len(positions)
        intensities = np.array(
            np.ones(number_of_spots) if intensities is None else intensities,
            dtype=np.float64,
        )
        if intensities.shape != (number_of_spots,):
            raise ValueError(
                f"There are {number_of_spots} positions, got intensities of "
                f"shape {intensities.shape}."
            )
        finite_and_not_negative = np.isfinite(intensities) & (intensities >= 0)
        if not finite_and_not_negative.all():
            raise ValueError(
                "Intensities "
                f"{np.flatnonzero(~finite_and_not_negative).tolist()} are "
                "negative or not finite."
            )
        if not intensities.any():
            raise ValueError("The intensities are all zero.")
        self.positions = positions
        self.intensities = intensities

    @property
    def number_of_spots(self) -> int:
        """The number of spots, N."""
        return len(self.positions)

    def scaled(self, factors: ArrayLike) -> SpotArray:
        """The spot array with each intensity multiplied by its factor.

        Args:
            factors: ``(N,)`` factors, or one for every spot.

        Returns:
            SpotArray: The scaled spot array.
        """
        return SpotArray(
            self.positions,
            self.intensities * np.asarray(factors, dtype=np.float64),
        )

    def moved(self, offsets: ArrayLike) -> SpotArray:
        """The spot array with each spot moved by its offset.

        Args:
            offsets: ``(N, 2)`` offsets, ``(x, y)`` in metres, or one
                ``(x, y)`` for every spot.

        Returns:
            SpotArray: The moved spot array.
        """
        return SpotArray(
            self.positions + np.asarray(offsets, dtype=np.float64),
            self.intensities,
        )

    def check_addressable(self, half_extent: tuple[float, float]) -> None:
        """Check that every spot lies within the field the SLM addresses.

        Args:
            half_extent: The ``(x, y)`` half extent of that field in metres,
                from the zeroth order, as
                :meth:`~hologradpy.optics.systems.SLMFourierLensModel.addressable_half_extent`
                gives it.

        Raises:
            ValueError: A spot lies beyond the field.
        """
        half_x, half_y = half_extent
        beyond = (np.abs(self.positions[:, 0]) > half_x) | (
            np.abs(self.positions[:, 1]) > half_y
        )
        if beyond.any():
            raise ValueError(
                f"Positions {np.flatnonzero(beyond).tolist()} lie beyond the "
                f"field the SLM addresses, {half_x:.3g} m and {half_y:.3g} m "
                "from the zeroth order along x and y."
            )
