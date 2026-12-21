"""Tests for SpotArray, the positions and the relative intensities of focal
spots.
"""

from __future__ import annotations

import asdf
import numpy as np
import pytest

from hologradpy.spot_array import SpotArray

# Not symmetric, so a mirrored or reordered array fails the comparisons.
POSITIONS = np.array([[-20e-6, 10e-6], [30e-6, 10e-6], [0.0, -40e-6]])


def test_the_arrays_are_stored_as_given():
    """The intensities keep their scale, and both arrays are float64 copies."""
    positions = POSITIONS.copy()
    spot_array = SpotArray(positions, [1, 2, 4])
    positions[0, 0] = 1.0

    np.testing.assert_array_equal(spot_array.positions, POSITIONS)
    np.testing.assert_array_equal(spot_array.intensities, [1.0, 2.0, 4.0])
    assert spot_array.intensities.dtype == np.float64
    assert spot_array.number_of_spots == 3


def test_the_intensities_default_to_equal_ones():
    np.testing.assert_array_equal(SpotArray(POSITIONS).intensities, np.ones(3))


def test_a_spot_of_zero_intensity_is_kept():
    spot_array = SpotArray(POSITIONS, [1.0, 0.0, 1.0])

    np.testing.assert_array_equal(spot_array.intensities, [1.0, 0.0, 1.0])


@pytest.mark.parametrize(
    ("positions", "refusal"),
    [
        (np.zeros((3, 3)), r"\(N, 2\) array"),
        (np.zeros((0, 2)), r"\(N, 2\) array"),
        ([[0.0, 0.0], [np.nan, 1e-6]], r"Positions \[1\] are not finite"),
        (
            [[0.0, 0.0], [1e-6, 0.0], [0.0, 0.0]],
            r"Positions \[0, 2\] each repeat",
        ),
    ],
    ids=["three columns", "empty", "not finite", "repeated"],
)
def test_positions_that_make_no_spot_array_are_refused(positions, refusal):
    with pytest.raises(ValueError, match=refusal):
        SpotArray(positions)


@pytest.mark.parametrize(
    ("intensities", "refusal"),
    [
        ([1.0, 1.0], r"3 positions, got intensities of shape \(2,\)"),
        ([1.0, -1.0, 1.0], r"Intensities \[1\] are negative or not finite"),
        ([1.0, np.inf, 1.0], r"Intensities \[1\] are negative or not finite"),
        ([1.0, np.nan, 1.0], r"Intensities \[1\] are negative or not finite"),
        ([0.0, 0.0, 0.0], "all zero"),
    ],
    ids=["too few", "negative", "inf", "nan", "all zero"],
)
def test_intensities_that_make_no_spot_array_are_refused(intensities, refusal):
    with pytest.raises(ValueError, match=refusal):
        SpotArray(POSITIONS, intensities)


def test_scaling_and_moving_return_new_spot_arrays():
    spot_array = SpotArray(POSITIONS, [1.0, 2.0, 4.0])
    offsets = np.array([[1e-6, 0.0], [0.0, 2e-6], [0.0, 0.0]])

    scaled = spot_array.scaled([2.0, 1.0, 0.5])
    moved = spot_array.moved(offsets)

    np.testing.assert_array_equal(scaled.intensities, [2.0, 2.0, 2.0])
    np.testing.assert_array_equal(scaled.positions, POSITIONS)
    np.testing.assert_array_equal(moved.positions, POSITIONS + offsets)
    np.testing.assert_array_equal(moved.intensities, [1.0, 2.0, 4.0])
    np.testing.assert_array_equal(spot_array.positions, POSITIONS)
    np.testing.assert_array_equal(spot_array.intensities, [1.0, 2.0, 4.0])


def test_one_factor_or_offset_applies_to_every_spot():
    spot_array = SpotArray(POSITIONS)

    np.testing.assert_array_equal(
        spot_array.scaled(3.0).intensities, np.full(3, 3.0)
    )
    np.testing.assert_array_equal(
        spot_array.moved([1e-6, -1e-6]).positions, POSITIONS + [1e-6, -1e-6]
    )


def test_spots_beyond_the_addressable_field_are_refused():
    spot_array = SpotArray(POSITIONS)

    spot_array.check_addressable((30e-6, 40e-6))
    with pytest.raises(ValueError, match=r"Positions \[1, 2\] lie beyond"):
        spot_array.check_addressable((29e-6, 39e-6))


def test_a_spot_array_survives_a_round_trip(tmp_path):
    path = tmp_path / "spot_array.asdf"
    asdf.AsdfFile(
        {"spot_array": SpotArray(POSITIONS, [1.0, 0.0, 4.0])}
    ).write_to(path)

    with asdf.open(path) as file:
        loaded = file["spot_array"]

    assert isinstance(loaded, SpotArray)
    np.testing.assert_array_equal(loaded.positions, POSITIONS)
    np.testing.assert_array_equal(loaded.intensities, [1.0, 0.0, 4.0])
