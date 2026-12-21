from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter


def _closest_divisor(length: int, target: float) -> int:
    """The divisor of ``length`` closest to ``target``, or the smaller one on a
    tie.
    """
    divisors = [
        divisor for divisor in range(1, length + 1) if length % divisor == 0
    ]
    return min(divisors, key=lambda divisor: abs(divisor - target))


class SuperpixelSlicer:
    def __init__(
        self,
        slm_shape: tuple[int, int],
        number_of_superpixels: tuple[int, int],
        superpixel_size: tuple[int, int],
        start_row: int = 0,
        start_column: int = 0,
        end_row: int | None = None,
        end_column: int | None = None,
        intensity: NDArray[np.float64] | None = None,
        max_correction_factor: int = 4,
    ) -> None:
        """Lay a grid of superpixels over the SLM.

        Args:
            slm_shape: The ``(height, width)`` of the SLM in pixels.
            number_of_superpixels: The ``(rows, columns)`` of the superpixel
                grid.
            superpixel_size: The ``(height, width)`` of a superpixel in SLM
                pixels.
            start_row: The grid's first row.
            start_column: The grid's first column.
            end_row: The row after the grid's last row. If None, it is the
                SLM's height.
            end_column: The column after the grid's last column. If None, it is
                the SLM's width.
            intensity: The beam intensity on the SLM. If given, superpixels in
                dim regions grow, and grown superpixels that leave the SLM are
                dropped.
            max_correction_factor: The largest factor by which a superpixel
                grows.
        """
        # TODO: Make this function less convoluted.
        self.slm_shape = slm_shape
        number_of_superpixels_y, number_of_superpixels_x = (
            number_of_superpixels
        )
        self.number_of_superpixels_x = number_of_superpixels_x
        self.number_of_superpixels_y = number_of_superpixels_y

        self._number_of_superpixels = (
            self.number_of_superpixels_x * self.number_of_superpixels_y
        )

        superpixel_height, superpixel_width = superpixel_size
        self.superpixel_width = superpixel_width
        self.superpixel_height = superpixel_height

        self.superpixel_aspect = self.superpixel_width / self.superpixel_height
        self.superpixel_area = self.superpixel_width * self.superpixel_height

        if end_column is None:
            end_column = slm_shape[1]

        if end_row is None:
            end_row = slm_shape[0]

        if intensity is None:
            self.intensity_compensation = False
        else:
            self.intensity_compensation = True
            self.intensity = intensity

        start_indices_x = np.floor(
            np.linspace(
                start_column,
                end_column - superpixel_width,
                number_of_superpixels_x,
            )
        ).astype("int")
        self._superpixel_separation_x = start_indices_x[1] - start_indices_x[0]

        end_indices_x = start_indices_x + superpixel_width

        self.start_indices_x = np.tile(
            start_indices_x, number_of_superpixels_y
        )
        self.end_indices_x = np.tile(end_indices_x, number_of_superpixels_y)

        start_indices_y = np.floor(
            np.linspace(
                start_row,
                end_row - superpixel_height,
                number_of_superpixels_y,
            )
        ).astype("int")
        self._superpixel_separation_y = start_indices_y[1] - start_indices_y[0]

        end_indices_y = start_indices_y + superpixel_height

        self.start_indices_y = np.repeat(
            start_indices_y, number_of_superpixels_x
        )
        self.end_indices_y = np.repeat(end_indices_y, number_of_superpixels_x)

        self.superpixel_indices = list(range(self._number_of_superpixels))

        self.slices: list[tuple[slice, slice]] = []
        if self.intensity_compensation:
            for i in self.superpixel_indices:
                self.slices.append(
                    self.get_intensity_adjusted_slice(i, max_correction_factor)
                )
            self.remove_invalid_slices()
        else:
            for i in self.superpixel_indices:
                self.slices.append(self.get_slice(i))

    @staticmethod
    def counts_for_size(
        slm_shape: tuple[int, int], superpixel_size: tuple[int, int]
    ) -> tuple[int, int]:
        """The ``(rows, columns)`` of superpixels that tile the SLM.

        The superpixel sides are the divisors of the SLM sides closest to
        ``superpixel_size``.

        Args:
            slm_shape: The ``(height, width)`` of the SLM.
            superpixel_size: The ``(height, width)`` to come close to, in
                pixels.
        """
        superpixel_height = _closest_divisor(slm_shape[0], superpixel_size[0])
        superpixel_width = _closest_divisor(slm_shape[1], superpixel_size[1])
        return slm_shape[0] // superpixel_height, slm_shape[
            1
        ] // superpixel_width

    @staticmethod
    def size_for_counts(
        slm_shape: tuple[int, int], number_of_superpixels: tuple[int, int]
    ) -> tuple[int, int]:
        """The superpixel ``(height, width)`` in pixels.

        The sides are the divisors of the SLM sides closest to the SLM height
        over the rows and the SLM width over the columns.

        Args:
            slm_shape: The ``(height, width)`` of the SLM.
            number_of_superpixels: The ``(rows, columns)`` to come close to.
        """
        rows, columns = number_of_superpixels
        return (
            _closest_divisor(slm_shape[0], slm_shape[0] / rows),
            _closest_divisor(slm_shape[1], slm_shape[1] / columns),
        )

    @staticmethod
    def center(superpixel_slice: tuple[slice, slice]) -> tuple[float, float]:
        """The ``(column, row)`` centre of a superpixel, in SLM pixels."""
        rows, columns = superpixel_slice
        return (columns.start + columns.stop) / 2, (rows.start + rows.stop) / 2

    def average(
        self,
        values: Iterable[float],
        slices: Sequence[tuple[slice, slice]],
    ) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
        """The mean of ``values`` over the superpixels that cover each SLM
        pixel.

        Args:
            values: One value per superpixel.
            slices: The superpixels, in the order of ``values``.

        Returns:
            tuple[NDArray, NDArray]: The map of means, and a mask that is True
            at the pixels a superpixel covers. The map is zero where no
            superpixel lies.
        """
        total = np.zeros(self.slm_shape)
        count = np.zeros(self.slm_shape)
        for value, superpixel_slice in zip(values, slices):
            total[superpixel_slice] += value
            count[superpixel_slice] += 1
        covered = count > 0
        return total / np.where(covered, count, 1), covered

    def blur(self, image: NDArray[np.float64]) -> NDArray[np.float64]:
        """``image`` blurred by a Gaussian of half the larger superpixel
        separation.
        """
        return gaussian_filter(
            image, sigma=max(self.superpixel_separation) / 2
        )

    @property
    def superpixel_separation(self) -> tuple[int, int]:
        """The grid's ``(row, column)`` steps in SLM pixels."""
        return self._superpixel_separation_y, self._superpixel_separation_x

    @property
    def number_of_superpixels(self) -> int:
        """The number of superpixels left in ``slices``."""
        self._number_of_superpixels = len(self.slices)
        return self._number_of_superpixels

    def get_slice(self, superpixel_index: int) -> tuple[slice, slice]:
        superpixel_slice = (
            slice(
                self.start_indices_y[superpixel_index],
                self.end_indices_y[superpixel_index],
            ),
            slice(
                self.start_indices_x[superpixel_index],
                self.end_indices_x[superpixel_index],
            ),
        )
        return superpixel_slice

    def remove_invalid_slices(self) -> None:
        """Removes slices that are out of bounds of the SLM shape."""
        valid_slices = []
        for slice_ in self.slices:
            if (
                (0 <= slice_[0].start <= self.slm_shape[0])
                and (0 <= slice_[0].stop <= self.slm_shape[0])
                and (0 <= slice_[1].start <= self.slm_shape[1])
                and (0 <= slice_[1].stop <= self.slm_shape[1])
            ):
                valid_slices.append(slice_)
        self.slices = valid_slices

    def remove_overlapping_slices(
        self, regions: list[tuple[slice, slice]]
    ) -> None:
        """Removes slices that overlap any of the given (row, col) regions.

        Used to keep the scanned sample superpixels from running over the
        fixed corner superpixels of the optical lattice.
        """

        def overlaps(
            slice_: tuple[slice, slice], region: tuple[slice, slice]
        ) -> bool:
            return (
                slice_[0].start < region[0].stop
                and region[0].start < slice_[0].stop
                and slice_[1].start < region[1].stop
                and region[1].start < slice_[1].stop
            )

        self.slices = [
            slice_
            for slice_ in self.slices
            if not any(overlaps(slice_, region) for region in regions)
        ]

    @property
    def central_index(self) -> int:
        """Index of the central superpixel.

        Returns:
            int: The index of the central superpixel.
        """
        return (
            self.number_of_superpixels_y // 2 * self.number_of_superpixels_x
            + self.number_of_superpixels_x // 2
        )

    @property
    def central_slice(self) -> tuple[slice, slice]:
        """Slice of the central superpixel.

        Returns:
            tuple[slice, slice]: The slice of the central superpixel.
        """
        return self.get_slice(self.central_index)

    def get_superpixel_power(self, superpixel_index: int) -> float:
        superpixel_slice = self.get_slice(superpixel_index)
        return np.sum(self.intensity[superpixel_slice])

    @property
    def reference_index(self) -> int:
        """Returns the index of the superpixel with the highest intensity."""
        superpixel_powers = np.asarray(
            [self.get_superpixel_power(i) for i in self.superpixel_indices]
        )
        return self.superpixel_indices[np.argmax(superpixel_powers)]

    @property
    def reference_slice(self) -> tuple[slice, slice]:
        """Returns the slice of the superpixel with the highest intensity."""
        return self.get_slice(self.reference_index)

    @property
    def reference_power(self) -> float:
        return self.get_superpixel_power(self.reference_index)

    def get_intensity_adjusted_slice(
        self, superpixel_index: int, max_correction_factor: int
    ) -> tuple[slice, slice]:
        """Returns the slice of a superpixel which accounts for the varying
        intensity profile across the SLM. The size of the superpixel is
        increased in darker regions of the SLM to maintain the same spot
        intensity in the camera image. Note that increasing the size of the
        superpixel will also decrease the size of the diffraction spot in the
        camera image.

        Args:
            superpixel_index: The index of the superpixel to adjust.
            max_correction_factor: Upper limit on the factor by which the
                superpixel side lengths are scaled up in dim regions of the
                SLM.

        Returns:
            tuple[slice, slice]: The adjusted slice for the superpixel.
        """
        superpixel_slice = self.get_slice(superpixel_index)
        superpixel_power = np.sum(self.intensity[superpixel_slice])

        power_fraction = superpixel_power / self.reference_power

        correction_factor = (1 / power_fraction) ** 0.25
        correction_factor = min(correction_factor, max_correction_factor)

        adjusted_superpixel_width = self.superpixel_width * correction_factor
        adjusted_superpixel_height = self.superpixel_height * correction_factor

        pad_width = int(adjusted_superpixel_width - self.superpixel_width) // 2
        pad_height = (
            int(adjusted_superpixel_height - self.superpixel_height) // 2
        )

        adjusted_slice = (
            slice(
                superpixel_slice[0].start - pad_height,
                superpixel_slice[0].stop + pad_height,
            ),
            slice(
                superpixel_slice[1].start - pad_width,
                superpixel_slice[1].stop + pad_width,
            ),
        )
        return adjusted_slice

    def lattice_corner_slices(self, size: int) -> list[tuple[slice, slice]]:
        """The four square corner regions of the SLM, as ``(rows, columns)``
        slices.
        """
        height, width = self.slm_shape
        return [
            (slice(0, size), slice(0, size)),
            (slice(0, size), slice(width - size, width)),
            (slice(height - size, height), slice(0, size)),
            (slice(height - size, height), slice(width - size, width)),
        ]

    def get_lattice_corner_size(self, max_size: int | None = None) -> int:
        """Side length [px] of square corner superpixels so the optical lattice
        peak on the camera is comparable to the interference fringes.

        A focal spot's peak intensity scales as the squared coherent field over
        the aperture, ``(sum sqrt(intensity))**2``, not the integrated power
        (a larger aperture focuses the same power into a smaller, brighter
        spot). The four-corner lattice peak goes as ``~ (4 * F_corner)**2`` and
        the two-superpixel fringe peak as ``~ (2 * F_reference)**2``, so each
        corner is sized to reach roughly ``F_reference / sqrt(2)`` (giving a
        comparable lattice peak). Sizing for the dimmest corner keeps all four
        comparable. ``max_size`` caps the search (a warning is printed if a
        corner cannot reach the target within it).

        Requires intensity compensation (an ``intensity`` map at construction).
        """
        target_field_fraction = 1.0 / np.sqrt(2.0)

        height, width = self.slm_shape
        amplitude = np.sqrt(self.intensity)
        center_y, center_x = np.unravel_index(
            np.argmax(self.intensity), self.intensity.shape
        )

        half_height = self.superpixel_height // 2
        half_width = self.superpixel_width // 2
        reference_box = amplitude[
            max(center_y - half_height, 0) : center_y + half_height,
            max(center_x - half_width, 0) : center_x + half_width,
        ]
        target_field = target_field_fraction * reference_box.sum()

        if max_size is None:
            max_size = min(height, width) // 2

        def dimmest_corner_field(size: int) -> float:
            corners = [
                amplitude[rows, columns]
                for rows, columns in self.lattice_corner_slices(size)
            ]
            return min(corner.sum() for corner in corners)

        size = min(self.superpixel_width, self.superpixel_height)
        while size < max_size and dimmest_corner_field(size) < target_field:
            size += 1

        if dimmest_corner_field(size) < target_field:
            print(
                "Warning: corner superpixels capped at "
                f"{size} px; the optical lattice may be dim."
            )
        return size
