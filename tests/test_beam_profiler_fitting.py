"""Tests for the beam profiler's fits, on simulated Zelux frames."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from numpy.typing import NDArray

# The beam profiler needs pyqtgraph 0.14 or later. Without a Qt binding,
# pyqtgraph raises ImportError.
pytest.importorskip("pyqtgraph", minversion="0.14", exc_type=ImportError)

from hologradpy.beam_profiler.fitting import (
    _FIT_KEYS,
    _OWN_KEYS,
    _PARAMETERS,
    _analyse,
    _Analysis,
    _background,
    _ellipse,
    _fit_function,
    _fit_parameters,
    _FitFunction,
    _GaussianFields,
    _Line,
    _residual,
    _sample_numbers,
    _TopHat,
    _turned,
    _unfitted,
)
from hologradpy.grids import metres_to_pixel
from hologradpy.profiles.gaussian import GaussianBeam
from hologradpy.roi import ROI
from tests.beam_profiler_fakes import (
    FIRST_ORDER,
    FULL_SCALE,
    PIXEL,
    PLATEAU,
    TOP_HAT_CENTRE,
    ZELUX,
    ZELUX_PITCH,
    ZEROTH_ORDER,
    _grid,
    _line,
    _square,
)


def _frame(
    beams: list[GaussianBeam],
    shape: tuple[int, int] = ZELUX,
    pixel_size: tuple[float, float] = ZELUX_PITCH,
    noise: float = 2.0,
    seed: int = 0,
) -> NDArray[np.float64]:
    """A 10-bit frame of ``beams`` on a background of 20 counts, with read
    noise.
    """
    grid_x, grid_y = _grid(shape, pixel_size)
    counts = 20.0 + sum(beam.evaluate(grid_x, grid_y) for beam in beams)
    counts = counts + np.random.default_rng(seed).normal(0.0, noise, shape)
    return np.clip(np.rint(counts), 0, FULL_SCALE)


def _shape_frame(
    shape: _TopHat | _Line,
    ripple: float = 0.0,
    flat_within: float = 0.0,
    noise: float = 2.0,
    seed: int = 0,
) -> NDArray[np.float64]:
    """A 10-bit frame of a top hat or a line, with read noise.

    A cosine ripple of relative amplitude ``ripple`` and a 40 um period runs
    along the shape's axis turned from x. Its crest lies on the centre. Within
    ``flat_within`` of the centre along that axis, the plateau stays flat.
    """
    grid_x, grid_y = _grid()
    along, _ = _turned(
        grid_x - shape.shift_x, grid_y - shape.shift_y, shape.angle_degrees
    )
    wave = ripple * np.cos(2 * np.pi * along / 40e-6)
    wave[np.abs(along) <= flat_within] = 0.0
    signal = (shape.evaluate(grid_x, grid_y) - shape.offset) * (1 + wave)
    noisy = signal + np.random.default_rng(seed).normal(
        0.0, noise, grid_x.shape
    )
    return np.clip(np.rint(shape.offset + noisy), 0, FULL_SCALE)


def _track(
    frame: NDArray[np.float64],
    frames: int = 2,
    start: tuple[float, float] | None = None,
    pixel_size: tuple[float, float] = ZELUX_PITCH,
    fit: str | _FitFunction = "Gaussian",
    rms_width: float | None = None,
    **options,
) -> _Analysis:
    """Analyse ``frame`` ``frames`` times, each time from the last fit, as the
    window does, and return the last analysis. ``options``, such as ``held``,
    go to :func:`_analyse`.
    """
    beam = None
    for _ in range(frames):
        analysis = _analyse(
            frame,
            pixel_size,
            FULL_SCALE,
            start,
            beam,
            fit,
            rms_width,
            **options,
        )
        beam = analysis.beam
    return analysis


@pytest.mark.parametrize(
    "major, minor, angle", [(10, 7, 25.0), (100, 70, -35.0)]
)
def test_the_fit_finds_a_beams_radii_angle_and_centre(major, minor, angle):
    truth = GaussianBeam(
        major * PIXEL, minor * PIXEL, -400e-6, 250e-6, 800.0, 0.0, angle
    )

    beam = _track(_frame([truth])).beam

    assert beam.beam_radius_major == pytest.approx(
        truth.beam_radius_major, rel=0.005
    )
    assert beam.beam_radius_minor == pytest.approx(
        truth.beam_radius_minor, rel=0.005
    )
    assert beam.angle_degrees == pytest.approx(angle, abs=0.5)
    assert beam.shift_x == pytest.approx(truth.shift_x, abs=0.1 * PIXEL)
    assert beam.shift_y == pytest.approx(truth.shift_y, abs=0.1 * PIXEL)


def test_the_profiles_are_sums_as_wide_as_the_radii_along_x_and_y():
    truth = GaussianBeam(
        12 * PIXEL, 6 * PIXEL, 30e-6, -20e-6, 800.0, 0.0, 30.0
    )

    analysis = _track(_frame([truth], noise=0.0))

    beam = analysis.beam
    profiles = (
        (
            analysis.x,
            analysis.profile_x,
            analysis.fitted_x,
            beam.beam_radius_x,
        ),
        (
            analysis.y,
            analysis.profile_y,
            analysis.fitted_y,
            beam.beam_radius_y,
        ),
    )
    for positions, profile, fitted, radius in profiles:
        # A Gaussian's 1/e^2 radius is twice its standard deviation.
        mean = np.sum(positions * profile) / np.sum(profile)
        variance = np.sum((positions - mean) ** 2 * profile) / np.sum(profile)
        assert 2 * np.sqrt(variance) == pytest.approx(radius, rel=0.005)
        np.testing.assert_allclose(fitted, profile, atol=0.01 * profile.max())


def test_the_residual_is_the_frame_less_the_background_and_the_boxed_fit():
    frame = _frame([FIRST_ORDER, ZEROTH_ORDER], noise=0.0)
    analysis = _track(frame)

    residual = _residual(frame, analysis)

    # Within the box, the counts' rounding to whole numbers is left, and the
    # fit's error. Together they come to 0.6 counts.
    assert np.abs(analysis.box.crop(residual)).max() < 1.0
    outside = np.ones(frame.shape, dtype=bool)
    top, bottom, left, right = analysis.box.to_bounds()
    outside[top:bottom, left:right] = False
    np.testing.assert_array_equal(
        residual[outside], frame[outside] - analysis.background
    )
    # The zeroth order lies 81 px away, outside the box, so it shows in full.
    # Its brightest pixel misses its centre, and reads 290 of its 300 counts.
    assert residual[outside].max() == pytest.approx(
        ZEROTH_ORDER.intensity, rel=0.05
    )


def test_without_a_beam_the_residual_is_the_frame_less_the_background():
    frame = _frame([])
    analysis = _analyse(frame, ZELUX_PITCH, FULL_SCALE, None, None)

    residual = _residual(frame, analysis)

    assert analysis.fitted is None
    np.testing.assert_array_equal(residual, frame - analysis.background)


def test_without_a_fit_the_profiles_sum_the_whole_sensor_less_the_background():
    frame = _frame([FIRST_ORDER, ZEROTH_ORDER])

    analysis = _unfitted(frame, ZELUX_PITCH)

    assert analysis.box == ROI(0, 0, *ZELUX)
    assert analysis.beam is None
    assert analysis.fitted_x is None
    assert analysis.numbers == {}
    assert analysis.background == _background(frame)
    signal = frame - analysis.background
    np.testing.assert_array_equal(analysis.profile_x, signal.sum(axis=0))
    np.testing.assert_array_equal(analysis.profile_y, signal.sum(axis=1))
    columns, _ = metres_to_pixel((analysis.x, 0.0), ZELUX_PITCH, ZELUX)
    _, rows = metres_to_pixel((0.0, analysis.y), ZELUX_PITCH, ZELUX)
    np.testing.assert_allclose(columns, np.arange(ZELUX[1]), atol=1e-6)
    np.testing.assert_allclose(rows, np.arange(ZELUX[0]), atol=1e-6)
    np.testing.assert_array_equal(_residual(frame, analysis), signal)


def test_held_parameters_without_values_are_refused():
    frame = _frame([FIRST_ORDER])

    with pytest.raises(ValueError, match="held without values: centre_x"):
        _analyse(frame, ZELUX_PITCH, FULL_SCALE, None, None, held={"centre_x"})


@pytest.mark.parametrize("fit", ["Gaussian", "Top hat", "Line"])
def test_within_the_box_each_fit_leaves_the_read_noise(fit):
    if fit == "Gaussian":
        frame = _frame([FIRST_ORDER])
    else:
        frame = _shape_frame(_square() if fit == "Top hat" else _line(30.0))

    analysis = _track(frame, frames=3, fit=fit)

    assert analysis.fitted.shape == analysis.box.crop(frame).shape
    np.testing.assert_allclose(analysis.fitted.sum(axis=0), analysis.fitted_x)
    np.testing.assert_allclose(analysis.fitted.sum(axis=1), analysis.fitted_y)
    # The frames hold 2 counts of read noise. A fit with a free offset leaves a
    # residual with a mean of 0.
    inside = analysis.box.crop(_residual(frame, analysis))
    assert inside.std() == pytest.approx(2.0, rel=0.1)
    assert inside.mean() == pytest.approx(0.0, abs=0.05)


def test_a_beam_that_moves_between_frames_is_followed():
    before = GaussianBeam(
        10 * PIXEL, 8 * PIXEL, 100e-6, 50e-6, 800.0, 0.0, 10.0
    )
    after = replace(
        before,
        shift_x=before.shift_x + 5 * PIXEL,
        shift_y=before.shift_y - 5 * PIXEL,
    )
    first = _track(_frame([before]))

    moved = _analyse(
        _frame([after], seed=1), ZELUX_PITCH, FULL_SCALE, None, first.beam
    )

    assert moved.beam.shift_x == pytest.approx(after.shift_x, abs=0.1 * PIXEL)
    assert moved.beam.shift_y == pytest.approx(after.shift_y, abs=0.1 * PIXEL)


def test_a_start_pixel_picks_the_dimmer_of_two_spots_81_px_apart():
    frame = _frame([FIRST_ORDER, ZEROTH_ORDER])
    column, row = metres_to_pixel(
        (ZEROTH_ORDER.shift_x, ZEROTH_ORDER.shift_y), ZELUX_PITCH, ZELUX
    )

    brightest = _track(frame).beam
    # A click lands a few pixels off the spot's centre.
    clicked = _track(frame, start=(column + 3, row - 2)).beam

    for beam, truth in ((brightest, FIRST_ORDER), (clicked, ZEROTH_ORDER)):
        assert beam.shift_x == pytest.approx(truth.shift_x, abs=0.1 * PIXEL)
        assert beam.shift_y == pytest.approx(truth.shift_y, abs=0.1 * PIXEL)


def test_a_beam_wider_than_the_smallest_box_is_found_on_the_first_frame():
    truth = GaussianBeam(
        300 * PIXEL, 210 * PIXEL, 100e-6, -50e-6, 800.0, 0.0, -35.0
    )

    beam = _track(_frame([truth]), frames=1).beam

    assert beam.beam_radius_major == pytest.approx(
        truth.beam_radius_major, rel=0.005
    )
    assert beam.beam_radius_minor == pytest.approx(
        truth.beam_radius_minor, rel=0.005
    )


@pytest.mark.parametrize("hot_pixel", [False, True])
def test_a_blank_frame_has_no_beam(hot_pixel):
    frame = _frame([])
    if hot_pixel:
        frame[500, 700] = 600

    analysis = _analyse(frame, ZELUX_PITCH, FULL_SCALE, None, None)

    assert analysis.beam is None
    assert analysis.fitted_x is None


def test_pixels_taller_than_wide_give_the_beam_in_metres():
    pixel_size = (4e-6, 3e-6)  # (y, x)
    truth = GaussianBeam(40e-6, 25e-6, -300e-6, 200e-6, 800.0, 0.0, 20.0)
    frame = _frame([truth], (600, 800), pixel_size)

    beam = _track(frame, pixel_size=pixel_size).beam

    assert beam.beam_radius_major == pytest.approx(
        truth.beam_radius_major, rel=0.005
    )
    assert beam.beam_radius_minor == pytest.approx(
        truth.beam_radius_minor, rel=0.005
    )
    assert beam.angle_degrees == pytest.approx(truth.angle_degrees, abs=0.5)
    assert beam.shift_x == pytest.approx(truth.shift_x, abs=0.3e-6)
    assert beam.shift_y == pytest.approx(truth.shift_y, abs=0.3e-6)


def test_the_drawn_ellipse_is_the_beams_1_over_e2_contour():
    beam = GaussianBeam(30e-6, 12e-6, 50e-6, -20e-6, 1.0, 0.0, 35.0)

    x, y = _ellipse(beam)

    np.testing.assert_allclose(beam.evaluate(x, y), math.exp(-2), rtol=1e-9)


@pytest.mark.parametrize("width", [60e-6, PLATEAU])
@pytest.mark.parametrize("angle", [0.0, 3.0, 15.0])
def test_the_top_hat_fit_finds_a_turned_squares_plateau_angle_and_centre(
    width, angle
):
    truth = _square(width, angle)

    top_hat = _track(_shape_frame(truth), frames=3, fit="Top hat").beam

    assert isinstance(top_hat, _TopHat)
    assert top_hat.plateau_width_x == pytest.approx(width, abs=0.5e-6)
    assert top_hat.plateau_width_y == pytest.approx(width, abs=0.5e-6)
    assert top_hat.shoulder_radius_x == pytest.approx(10e-6, abs=0.5e-6)
    assert top_hat.shoulder_radius_y == pytest.approx(10e-6, abs=0.5e-6)
    assert top_hat.angle_degrees == pytest.approx(angle, abs=0.3)
    assert top_hat.shift_x == pytest.approx(truth.shift_x, abs=0.1 * PIXEL)
    assert top_hat.shift_y == pytest.approx(truth.shift_y, abs=0.1 * PIXEL)


# A line at 3 degrees lies nearer x, and one at 75 degrees nearer y. One at
# 90.4 degrees lies just past vertical, and reads near 90 degrees, not near
# -90.
@pytest.mark.parametrize("angle", [3.0, 75.0, 90.4])
def test_the_line_fit_finds_a_turned_lines_length_radius_and_angle(angle):
    truth = _line(angle)

    line = _track(_shape_frame(truth), frames=3, fit="Line").beam

    assert isinstance(line, _Line)
    assert line.plateau_width == pytest.approx(PLATEAU, abs=1.5e-6)
    assert line.beam_radius == pytest.approx(truth.beam_radius, rel=0.01)
    assert line.angle_degrees == pytest.approx(angle, abs=0.3)


@pytest.mark.parametrize(
    "shape, angle",
    [
        (_TopHat(0.0, 0.0, 60e-6, 100e-6, -5e-6, 8e-6, 1.0, 0.0, 60.0), -30.0),
        (_Line(0.0, 0.0, -60e-6, 5e-6, -8e-6, 1.0, 0.0, -80.0), 100.0),
    ],
    ids=["top hat", "line"],
)
def test_a_normalised_shape_keeps_its_pattern_with_its_angle_in_range(
    shape, angle
):
    grid_x, grid_y = _grid((60, 80), (2e-6, 2e-6))

    normalised = shape.normalised()

    # A top hat's angle lies from -45 to 45 degrees. Turned from 60 degrees,
    # its axes swap. A line's angle lies from 0 to 180 degrees.
    assert normalised.angle_degrees == pytest.approx(angle)
    np.testing.assert_allclose(
        normalised.evaluate(grid_x, grid_y),
        shape.evaluate(grid_x, grid_y),
        atol=1e-12,
    )


@pytest.mark.parametrize(
    "truth", [_square(), _line(75.0)], ids=["top hat", "line"]
)
def test_a_5_percent_ripple_reads_5_percent_over_root_2(truth):
    fit = "Top hat" if isinstance(truth, _TopHat) else "Line"

    analysis = _track(
        _shape_frame(truth, ripple=0.05, noise=0.0), frames=3, fit=fit
    )

    assert analysis.plateau_rms == pytest.approx(
        0.05 / math.sqrt(2), abs=0.002
    )


def test_a_constant_background_leaves_the_plateau_rms_unchanged():
    clean = _shape_frame(_square(), ripple=0.05, noise=0.0)
    lifted = _shape_frame(_square(background=120.0), ripple=0.05, noise=0.0)

    analyses = [
        _track(frame, frames=3, fit="Top hat") for frame in (clean, lifted)
    ]

    assert analyses[1].plateau_rms == pytest.approx(
        analyses[0].plateau_rms, abs=1e-4
    )


def test_the_rms_plateau_width_sets_the_plateau_the_rms_covers():
    # The ripple covers the outer half of the plateau's width along x.
    frame = _shape_frame(
        _square(), ripple=0.05, flat_within=PLATEAU / 4, noise=0.0
    )

    fitted = _track(frame, frames=3, fit="Top hat")
    inner = _track(frame, frames=3, fit="Top hat", rms_width=PLATEAU / 2)

    assert fitted.plateau_rms > 0.02
    assert inner.plateau_rms < 0.005


# A Gaussian fit fails on a plateau that fills the smallest box, 2 x 40 px or
# 276 um.
@pytest.mark.parametrize(
    "truth",
    [
        _square(300e-6),
        _Line(*TOP_HAT_CENTRE, 600e-6, 10e-6, 8e-6, 800.0, 20.0, 30.0),
    ],
    ids=["300 um top hat", "600 um line at 30 degrees"],
)
def test_a_shape_wider_than_the_smallest_box_is_fitted_on_the_first_frame(
    truth,
):
    fit = "Top hat" if isinstance(truth, _TopHat) else "Line"

    shape = _track(_shape_frame(truth), frames=1, fit=fit).beam

    assert type(shape) is type(truth)
    assert shape.half_extents == pytest.approx(truth.half_extents, abs=1e-6)


def test_a_top_hats_box_holds_it_with_a_margin():
    analysis = _track(_shape_frame(_square(60e-6)), frames=3, fit="Top hat")

    # The top hat reaches 30 + 2 x 10 = 50 um from its centre along x and y,
    # 14.5 px. Its box reaches 1.5 times that, 22 px. A Gaussian beam's box
    # reaches 4 of the beam's radii, about 55 px.
    assert (analysis.box.height, analysis.box.width) == (45, 45)


def test_the_background_is_the_frames_median_within_half_a_count():
    # A mean of 4 frames, as the window shows with 4 frames averaged.
    frame = np.mean(
        [_shape_frame(_square(), seed=seed) for seed in range(4)], axis=0
    )

    assert _background(frame) == pytest.approx(np.median(frame), abs=0.5)


# --- Each fit's numbers ------------------------------------------------------


@pytest.mark.parametrize(
    "fit, truth, angle",
    [
        ("Gaussian", FIRST_ORDER, 10.0),
        ("Top hat", _square(angle=3.0), 3.0),
        ("Line", _line(75.0), 75.0),
    ],
)
def test_each_fit_gives_its_numbers_with_their_errors(fit, truth, angle):
    frame = _frame([truth]) if fit == "Gaussian" else _shape_frame(truth)

    analysis = _track(frame, frames=3, fit=fit)

    numbers = analysis.numbers
    assert set(numbers) == set(_FIT_KEYS[fit])
    for key, (value, error) in numbers.items():
        assert math.isfinite(value)
        if key in ("power", "rms_error"):
            assert math.isnan(error)
        else:
            assert 0 < error < math.inf
    assert numbers["angle_degrees"][0] == pytest.approx(angle, abs=0.5)
    assert numbers["peak"][0] == pytest.approx(truth.intensity, rel=0.02)
    # The Parameters table gets the fit's parameters. Those that are numbers
    # too agree.
    parameters = analysis.parameters
    assert tuple(parameters) == _PARAMETERS[fit]
    for key in set(parameters) & set(numbers):
        assert parameters[key] == pytest.approx(numbers[key][0], rel=1e-12)
    # The frames' background.
    assert parameters["offset"] == pytest.approx(20.0, abs=0.5)


def test_the_fit_errors_match_the_scatter_of_a_still_beams_centres():
    # With read noise only, 30 fitted centres scatter by about their fit
    # errors.
    truth = GaussianBeam(
        10 * PIXEL, 10 * PIXEL, 30e-6, -20e-6, 800.0, 0.0, 0.0
    )
    shape = (300, 400)
    beam = _track(_frame([truth], shape)).beam
    centres, errors = [], []
    for seed in range(1, 31):
        frame = _frame([truth], shape, seed=seed)
        analysis = _analyse(frame, ZELUX_PITCH, FULL_SCALE, None, beam)
        centre, error = analysis.numbers["centre_x"]
        centres.append(centre)
        errors.append(error)

    scatter = np.std(centres, ddof=1)

    assert np.mean(errors) / 1.5 < scatter < 1.5 * np.mean(errors)


def test_a_sample_keeps_the_numbers_of_the_chosen_fit_only():
    gaussian = _track(_frame([FIRST_ORDER]))

    assert set(_sample_numbers(gaussian, "Gaussian")) == set(
        _FIT_KEYS["Gaussian"]
    )
    # A top hat's fit that fails leaves the Gaussian beam it started from.
    assert _sample_numbers(gaussian, "Top hat") == {}
    without_beam = replace(gaussian, beam=None, numbers=None)
    assert _sample_numbers(without_beam, "Gaussian") == {}


# --- The Settings tab's limits -----------------------------------------------


@pytest.mark.parametrize("peak_fraction, fitted", [(0.5, False), (0.1, True)])
def test_no_beam_below_sets_how_far_a_beams_peak_must_rise(
    peak_fraction, fitted
):
    # The beam peaks at 30 % of full scale above the background.
    beam = replace(FIRST_ORDER, intensity=0.3 * FULL_SCALE)

    analysis = _analyse(
        _frame([beam]),
        ZELUX_PITCH,
        FULL_SCALE,
        None,
        None,
        peak_fraction=peak_fraction,
    )

    assert (analysis.beam is not None) == fitted


def test_the_fit_box_reaches_the_radii_it_is_set_to():
    beam = GaussianBeam(40e-6, 30e-6, -184e-6, 186e-6, 800.0, 0.0, 0.0)
    frame = _frame([beam])

    narrow, wide = (
        _analyse(
            frame, ZELUX_PITCH, FULL_SCALE, None, beam, box_radii=radii
        ).box
        for radii in (2.0, 4.0)
    )

    # Each side of a box reaches its radii from the centre pixel, rounded up.
    assert narrow.width - 1 == pytest.approx((wide.width - 1) / 2, abs=1)
    assert narrow.height - 1 == pytest.approx((wide.height - 1) / 2, abs=1)


# --- Fits of the user's ------------------------------------------------------


def _ring(x, y, amplitude=500.0, radius=50.0, width=25.0):
    """A ring of ``radius`` around the beam's centre, ``width`` across from its
    crest to 1/e^2 of it, in um and counts.
    """
    return amplitude * np.exp(-2 * ((np.hypot(x, y) - radius) / width) ** 2)


RING = _fit_function("Ring", _ring)
# The ring on the simulated frames, in um and counts.
RING_TRUTH = {"amplitude": 800.0, "radius": 60.0, "width": 20.0}


def _ring_frame() -> NDArray[np.float64]:
    """A 10-bit frame of the ring :data:`RING_TRUTH` around
    :data:`TOP_HAT_CENTRE`, on a background of 20 counts, with read noise.
    """
    grid_x, grid_y = _grid()
    x = (grid_x - TOP_HAT_CENTRE[0]) / 1e-6
    y = (grid_y - TOP_HAT_CENTRE[1]) / 1e-6
    counts = 20.0 + _ring(x, y, **RING_TRUTH)
    counts = counts + np.random.default_rng(0).normal(0.0, 2.0, counts.shape)
    return np.clip(np.rint(counts), 0, FULL_SCALE)


def _box_grid(analysis: _Analysis) -> tuple[NDArray, NDArray]:
    """The x and y of each pixel of the analysis's box, in um from the centre
    of its Gaussian beam.
    """
    beam = analysis.beam
    return np.meshgrid(
        (analysis.x - beam.shift_x) / 1e-6, (analysis.y - beam.shift_y) / 1e-6
    )


def test_a_fit_of_the_users_finds_its_parameters_around_the_gaussians_centre():
    analysis = _track(_ring_frame(), frames=3, fit=RING)

    numbers = analysis.numbers
    assert tuple(numbers) == _OWN_KEYS + RING.parameters
    for name, truth in RING_TRUTH.items():
        value, error = numbers[name]
        assert value == pytest.approx(truth, rel=0.01)
        assert 0 < error < 0.01 * truth
    # The window tracks the ring with a Gaussian beam, which centres on the
    # ring.
    beam = analysis.beam
    assert isinstance(beam, GaussianBeam)
    assert (numbers["centre_x"][0], numbers["centre_y"][0]) == (
        beam.shift_x,
        beam.shift_y,
    )
    assert beam.shift_x == pytest.approx(TOP_HAT_CENTRE[0], abs=0.2e-6)
    assert beam.shift_y == pytest.approx(TOP_HAT_CENTRE[1], abs=0.2e-6)
    assert numbers["power"][0] == pytest.approx(analysis.profile_x.sum())
    fitted = {name: numbers[name][0] for name in RING.parameters}
    np.testing.assert_allclose(
        analysis.fitted, _ring(*_box_grid(analysis), **fitted)
    )
    np.testing.assert_allclose(analysis.fitted_x, analysis.fitted.sum(axis=0))
    np.testing.assert_allclose(analysis.fitted_y, analysis.fitted.sum(axis=1))
    assert _sample_numbers(analysis, "Ring") == numbers


def test_a_held_parameter_keeps_its_value_and_has_no_error():
    values = {"amplitude": 500.0, "radius": 50.0, "width": 30.0}

    numbers = _track(
        _ring_frame(), frames=3, fit=RING, values=values, held={"width"}
    ).numbers

    assert numbers["width"][0] == 30.0
    assert math.isnan(numbers["width"][1])
    # Scipy's curve_fit of the ring without noise, with the width held at 30
    # um, gives 634.4 counts and 58.92 um. The wider ring moves in: its outer
    # flank covers more pixels than its inner flank, so its excess there costs
    # the fit more.
    assert numbers["amplitude"][0] == pytest.approx(634.4, rel=0.005)
    assert numbers["radius"][0] == pytest.approx(58.92, abs=0.1)
    assert 0 < numbers["amplitude"][1] < math.inf
    assert 0 < numbers["radius"][1] < math.inf


def test_with_every_parameter_held_the_function_is_drawn_without_a_fit(
    monkeypatch,
):
    def no_fit(*args, **kwargs):
        raise AssertionError("No fit may run.")

    monkeypatch.setattr("hologradpy.beam_profiler.fitting.curve_fit", no_fit)
    values = {"amplitude": 700.0, "radius": 55.0, "width": 22.0}

    analysis = _track(_ring_frame(), fit=RING, values=values, held=set(values))

    numbers = analysis.numbers
    assert {name: numbers[name][0] for name in values} == values
    assert all(math.isnan(numbers[name][1]) for name in values)
    np.testing.assert_allclose(
        analysis.fitted, _ring(*_box_grid(analysis), **values)
    )


def _dome(x, y, height=500.0, radius=50.0):
    """A dome of ``radius``. Outside the radius, it is NaN."""
    return height * np.sqrt(1 - (x**2 + y**2) / radius**2)


@pytest.mark.parametrize("failure", ["raises", "nan"])
def test_a_failed_fit_keeps_the_gaussians_centre_and_the_power_alone(
    monkeypatch, failure
):
    function = RING
    if failure == "raises":

        def no_convergence(*args, **kwargs):
            raise RuntimeError("Optimal parameters not found.")

        monkeypatch.setattr(
            "hologradpy.beam_profiler.fitting.curve_fit", no_convergence
        )
    else:
        # A fit to a function that gives NaN returns the start values.
        function = _fit_function("Dome", _dome)

    analysis = _track(_ring_frame(), fit=function)

    assert tuple(analysis.numbers) == _OWN_KEYS
    assert (analysis.fitted, analysis.fitted_x, analysis.fitted_y) == (
        None,
    ) * 3
    assert isinstance(analysis.beam, GaussianBeam)


def test_a_fit_that_gives_a_value_that_isnt_finite_fails(monkeypatch):
    def infinite(model, points, data, p0, **options):
        return np.full(len(p0), np.inf), np.eye(len(p0))

    monkeypatch.setattr("hologradpy.beam_profiler.fitting.curve_fit", infinite)

    fit = _fit_parameters(
        lambda points, values: np.zeros(4),
        np.ones(2),
        np.zeros(2, dtype=bool),
        np.zeros((2, 4)),
        np.zeros(4),
    )

    assert fit is None


class _Mistake(Exception):
    """The error of a function with a mistake in it."""


def _mistaken(x, y, amplitude=1.0):
    raise _Mistake


def _wrong_shape(x, y, amplitude=1.0):
    """A function that gives 3 counts, whatever the number of pixels."""
    return amplitude * np.ones(3)


@pytest.mark.parametrize(
    "function, error", [(_mistaken, _Mistake), (_wrong_shape, ValueError)]
)
def test_a_function_that_cant_be_evaluated_raises_its_own_error(
    function, error
):
    with pytest.raises(error):
        _track(_ring_frame(), frames=1, fit=_fit_function("Broken", function))


def _no_parameter(x, y):
    return x * y


def _keyword_x_and_y(*, x, y, amplitude=1.0):
    return amplitude * x * y


def _starred(x, y, *amplitudes):
    return x * y


def _keywords(x, y, **parameters):
    return x * y


def _positional_only(x, y, amplitude=1.0, /):
    return amplitude * x * y


def _named_peak(x, y, peak=1.0):
    return peak * x * y


def _text_default(x, y, amplitude="1"):
    return x * y


def _true_default(x, y, amplitude=True):
    return x * y


def _infinite_default(x, y, amplitude=math.inf):
    return x * y


@pytest.mark.parametrize(
    "name, function, message",
    [
        ("Gaussian", _ring, "Gaussian is already a fit"),
        ("Ring", _no_parameter, "must take x and y first"),
        ("Ring", _keyword_x_and_y, "must take x and y first"),
        ("Ring", _starred, "may not take"),
        ("Ring", _keywords, "may not take"),
        (
            "Ring",
            _positional_only,
            "amplitude of Ring must be passable by its name",
        ),
        ("Ring", _named_peak, "peak of Ring has the name of a number"),
        (
            "Ring",
            _text_default,
            "default of amplitude in Ring is not a number",
        ),
        (
            "Ring",
            _true_default,
            "default of amplitude in Ring is not a number",
        ),
        ("Ring", _infinite_default, "is not a finite number"),
    ],
)
def test_a_function_that_cant_be_fitted_is_refused_with_the_reason(
    name, function, message
):
    with pytest.raises(ValueError, match=message):
        _fit_function(name, function)


def test_a_parameter_starts_at_its_default_or_at_1():
    def slope(x, y, gradient, intercept=2):
        return gradient * x + intercept

    assert _fit_function("Slope", slope).starts == {
        "gradient": 1.0,
        "intercept": 2.0,
    }


# --- Held parameters of the window's own fits --------------------------------

# A beam that stands upright, and the same beam turned to 30 degrees from x.
UPRIGHT = GaussianBeam(40e-6, 20e-6, -184e-6, 186e-6, 800.0, 0.0, 90.0)
TILTED = replace(UPRIGHT, angle_degrees=30.0)


def _holding(**values: float) -> dict[str, object]:
    """The options of :func:`_analyse` that hold the parameters ``values``, by
    their keys in the Parameters table.
    """
    return {"values": values, "held": set(values)}


def _no_fit(*args, **kwargs):
    raise AssertionError("No fit may run.")


def _no_convergence(*args, **kwargs):
    raise RuntimeError("Optimal parameters not found.")


def test_holding_a_gaussians_angle_at_0_gives_its_radii_along_x_and_y():
    frame = _frame([UPRIGHT])

    free = _track(frame, frames=3)
    held = _track(frame, frames=3, **_holding(angle_degrees=0.0))

    # Free, the radius along is the major radius, along the beam's angle.
    assert free.parameters["beam_radius_along"] == free.beam.beam_radius_major
    assert free.parameters["beam_radius_across"] == free.beam.beam_radius_minor
    assert abs(free.parameters["angle_degrees"]) == pytest.approx(
        90.0, abs=0.5
    )
    # Held at 0, the radius along lies along x.
    parameters = held.parameters
    assert parameters["angle_degrees"] == 0.0
    assert parameters["beam_radius_along"] == pytest.approx(20e-6, rel=0.005)
    assert parameters["beam_radius_across"] == pytest.approx(40e-6, rel=0.005)
    # The beam keeps its major radius along its long axis, a quarter turn from
    # x.
    beam = held.beam
    assert beam.beam_radius_major == parameters["beam_radius_across"]
    assert beam.beam_radius_minor == parameters["beam_radius_along"]
    assert beam.angle_degrees == 90.0
    grid_x, grid_y = np.meshgrid(held.x, held.y)
    np.testing.assert_allclose(
        held.fitted, beam.evaluate(grid_x, grid_y) - held.background
    )
    numbers = held.numbers
    assert numbers["angle_degrees"][0] == 90.0
    assert math.isnan(numbers["angle_degrees"][1])
    for key in set(_FIT_KEYS["Gaussian"]) - {"angle_degrees", "power"}:
        assert 0 < numbers[key][1] < math.inf


# Held at 0, the fit is an upright ellipse. Scipy's curve_fit of one to the
# beam without noise gives radii of 32.95 and 24.18 um. They are narrower than
# the beam's radii along x and y, 36.06 and 26.46 um, which a free fit gives.
@pytest.mark.parametrize(
    "angle, along, across", [(30.0, 40e-6, 20e-6), (0.0, 32.95e-6, 24.18e-6)]
)
def test_a_held_angle_gives_a_gaussians_radii_along_it_and_across_it(
    angle, along, across
):
    frame = _frame([TILTED], noise=0.0)

    analysis = _track(frame, frames=3, **_holding(angle_degrees=angle))

    parameters = analysis.parameters
    assert parameters["angle_degrees"] == angle
    assert parameters["beam_radius_along"] == pytest.approx(along, abs=0.1e-6)
    assert parameters["beam_radius_across"] == pytest.approx(
        across, abs=0.1e-6
    )


def test_a_held_fit_of_a_wide_beam_keeps_its_centre_and_radii():
    # The fit runs on blocks of 8 x 8 pixels.
    truth = GaussianBeam(
        100 * PIXEL, 70 * PIXEL, -400e-6, 250e-6, 800.0, 0.0, -35.0
    )

    beam = _track(_frame([truth]), **_holding(angle_degrees=-35.0)).beam

    assert beam.shift_x == pytest.approx(truth.shift_x, abs=0.1 * PIXEL)
    assert beam.shift_y == pytest.approx(truth.shift_y, abs=0.1 * PIXEL)
    assert beam.beam_radius_major == pytest.approx(
        truth.beam_radius_major, rel=0.005
    )
    assert beam.beam_radius_minor == pytest.approx(
        truth.beam_radius_minor, rel=0.005
    )


def test_a_held_centre_keeps_its_value_and_has_no_error():
    # 3 um right of the beam's centre and 2 um below it.
    centre = {"centre_x": -181e-6, "centre_y": 184e-6}

    analysis = _track(_frame([TILTED]), frames=3, **_holding(**centre))

    beam, numbers = analysis.beam, analysis.numbers
    assert (beam.shift_x, beam.shift_y) == (-181e-6, 184e-6)
    for key, value in centre.items():
        assert analysis.parameters[key] == value
        assert numbers[key][0] == value
        assert math.isnan(numbers[key][1])
    assert 0 < numbers["peak"][1] < math.inf


# A radius of 0, and one of 10 mm, wider than the Zelux's 4.97 mm. The 10 mm
# fit holds the beam's angle and centre too. Without them, it fails to
# converge, or its centre slides along the 10 mm stripe out of the box.
@pytest.mark.parametrize(
    "held",
    [
        {"beam_radius_along": 0.0},
        {
            "beam_radius_along": 10e-3,
            "angle_degrees": 30.0,
            "centre_x": -184e-6,
            "centre_y": 186e-6,
        },
    ],
    ids=["radius 0", "radius 10 mm"],
)
def test_a_gaussian_fit_holding_an_impossible_radius_fails_and_keeps_the_beam(
    held,
):
    frame = _frame([TILTED])
    previous = _track(frame).beam

    tracked = _analyse(frame, ZELUX_PITCH, FULL_SCALE, None, previous)
    failed = _analyse(
        frame, ZELUX_PITCH, FULL_SCALE, None, previous, **_holding(**held)
    )

    # The next frame starts from the tracked beam.
    assert failed.beam == tracked.beam
    assert list(failed.numbers) == ["power"]
    assert failed.numbers["power"][0] == tracked.numbers["power"][0]
    assert (failed.fitted, failed.fitted_x, failed.fitted_y) == (None,) * 3
    assert failed.parameters is None
    assert _sample_numbers(failed, "Gaussian") == failed.numbers


@pytest.mark.parametrize(
    "fit, shape, values",
    [
        (
            "Gaussian",
            replace(TILTED, offset=20.0),
            {
                "centre_x": -184e-6,
                "centre_y": 186e-6,
                "beam_radius_along": 40e-6,
                "beam_radius_across": 20e-6,
                "angle_degrees": 30.0,
                "peak": 800.0,
                "offset": 20.0,
            },
        ),
        (
            "Top hat",
            _TopHat(
                *TOP_HAT_CENTRE,
                200e-6,
                100e-6,
                10e-6,
                10e-6,
                800.0,
                20.0,
                50.0,
            ),
            {
                "centre_x": TOP_HAT_CENTRE[0],
                "centre_y": TOP_HAT_CENTRE[1],
                "plateau_width_x": 200e-6,
                "plateau_width_y": 100e-6,
                "shoulder_radius_x": 10e-6,
                "shoulder_radius_y": 10e-6,
                "angle_degrees": 50.0,
                "peak": 800.0,
                "offset": 20.0,
            },
        ),
        (
            "Line",
            _line(30.0),
            {
                "centre_x": TOP_HAT_CENTRE[0],
                "centre_y": TOP_HAT_CENTRE[1],
                "plateau_width": PLATEAU,
                "shoulder_radius": 10e-6,
                "beam_radius": 8e-6,
                "angle_degrees": 30.0,
                "peak": 800.0,
                "offset": 20.0,
            },
        ),
    ],
)
def test_with_every_parameter_held_the_shape_is_drawn_without_a_fit(
    monkeypatch, fit, shape, values
):
    frame = _frame([TILTED]) if fit == "Gaussian" else _shape_frame(shape)
    monkeypatch.setattr("hologradpy.beam_profiler.fitting.curve_fit", _no_fit)

    analysis = _track(frame, frames=3, fit=fit, **_holding(**values))

    assert analysis.beam == shape
    assert analysis.parameters == values
    grid_x, grid_y = np.meshgrid(analysis.x, analysis.y)
    np.testing.assert_allclose(
        analysis.fitted, shape.evaluate(grid_x, grid_y) - analysis.background
    )
    for key in set(values) & set(analysis.numbers):
        assert math.isnan(analysis.numbers[key][1])


def test_a_top_hat_that_holds_a_width_keeps_its_axes_past_45_degrees():
    truth = _TopHat(
        *TOP_HAT_CENTRE, 200e-6, 100e-6, 10e-6, 10e-6, 800.0, 20.0, 50.0
    )
    frame = _shape_frame(truth)

    free = _track(frame, frames=3, fit="Top hat").beam
    held = _track(
        frame, frames=3, fit="Top hat", **_holding(plateau_width_x=200e-6)
    )

    # Free, a top hat's angle lies from -45 to 45 degrees, so at 50 its axes
    # swap.
    assert free.angle_degrees == pytest.approx(-40.0, abs=0.3)
    assert free.plateau_width_x == pytest.approx(100e-6, abs=0.5e-6)
    # Holding a width keeps the axes, and the angle lies from -90 to 90
    # degrees.
    top_hat = held.beam
    assert top_hat.angle_degrees == pytest.approx(50.0, abs=0.3)
    assert top_hat.plateau_width_x == 200e-6
    assert top_hat.plateau_width_y == pytest.approx(100e-6, abs=0.5e-6)


# Turned by 240 degrees, the top hat lies as at 60 degrees, and as at -30
# degrees with its axes swapped.
@pytest.mark.parametrize(
    "held, angle, widths",
    [
        (set(), -30.0, (100e-6, 60e-6)),
        ({"peak"}, -30.0, (100e-6, 60e-6)),
        ({"plateau_width_x"}, 60.0, (60e-6, 100e-6)),
        ({"angle_degrees"}, 60.0, (60e-6, 100e-6)),
    ],
)
def test_a_top_hat_that_holds_one_of_its_axes_keeps_them_when_normalised(
    held, angle, widths
):
    shape = _TopHat(0.0, 0.0, 60e-6, 100e-6, -5e-6, 8e-6, 1.0, 0.0, 240.0)
    grid_x, grid_y = _grid((60, 80), (2e-6, 2e-6))

    normalised = shape.normalised(held)

    assert normalised.angle_degrees == pytest.approx(angle)
    assert (normalised.plateau_width_x, normalised.plateau_width_y) == widths
    np.testing.assert_allclose(
        normalised.evaluate(grid_x, grid_y),
        shape.evaluate(grid_x, grid_y),
        atol=1e-12,
    )


@pytest.mark.parametrize(
    "along, across, angle, major_angle",
    [
        (40e-6, 20e-6, 30.0, 30.0),
        (20e-6, -40e-6, 30.0, -60.0),
        (-40e-6, 20e-6, 200.0, 20.0),
    ],
)
def test_a_gaussians_fields_give_the_same_beam_with_its_major_radius_first(
    along, across, angle, major_angle
):
    shape = _GaussianFields(50e-6, -20e-6, along, across, angle, 1.0, 0.1)
    grid_x, grid_y = _grid((60, 80), (2e-6, 2e-6))

    beam, normalised = shape.beam, shape.normalised()

    assert (beam.beam_radius_major, beam.beam_radius_minor) == (40e-6, 20e-6)
    assert beam.angle_degrees == pytest.approx(major_angle)
    assert normalised.beam_radius_along == abs(along)
    assert normalised.beam_radius_across == abs(across)
    assert -90.0 < normalised.angle_degrees <= 90.0
    for same in (beam, normalised):
        np.testing.assert_allclose(
            same.evaluate(grid_x, grid_y),
            shape.evaluate(grid_x, grid_y),
            atol=1e-12,
        )
    assert _GaussianFields.from_beam(beam).beam == beam


def test_a_line_that_holds_its_angle_fits_its_length_and_its_radius_across():
    truth = _line(30.0)

    analysis = _track(
        _shape_frame(truth),
        frames=3,
        fit="Line",
        **_holding(angle_degrees=30.0),
    )

    line, numbers = analysis.beam, analysis.numbers
    assert line.angle_degrees == 30.0
    assert line.plateau_width == pytest.approx(PLATEAU, abs=1.5e-6)
    assert line.beam_radius == pytest.approx(truth.beam_radius, rel=0.01)
    assert math.isnan(numbers["angle_degrees"][1])
    assert 0 < numbers["plateau_width"][1] < math.inf


@pytest.mark.parametrize(
    "fit, shape",
    [("Top hat", _square()), ("Line", _line(75.0))],
    ids=["top hat", "line"],
)
def test_a_failed_top_hat_or_line_fit_keeps_the_gaussian_beam_without_a_fit(
    monkeypatch, fit, shape
):
    # The Gaussian fit has its own curve_fit.
    monkeypatch.setattr(
        "hologradpy.beam_profiler.fitting.curve_fit", _no_convergence
    )

    analysis = _track(_shape_frame(shape), frames=1, fit=fit)

    assert isinstance(analysis.beam, GaussianBeam)
    assert analysis.fitted is None
    assert analysis.fitted_x is None
    assert analysis.fitted_y is None
    assert analysis.parameters is None
    assert set(analysis.numbers) == {"power"}
    # A recording keeps no number of the Gaussian beam.
    assert _sample_numbers(analysis, fit) == {}


def test_a_top_hat_whose_next_fit_fails_keeps_the_gaussian_beam_in_that_frame(
    monkeypatch,
):
    frame = _shape_frame(_square())
    top_hat = _track(frame, frames=1, fit="Top hat").beam
    assert isinstance(top_hat, _TopHat)
    monkeypatch.setattr(
        "hologradpy.beam_profiler.fitting.curve_fit", _no_convergence
    )

    analysis = _analyse(
        frame, ZELUX_PITCH, FULL_SCALE, None, top_hat, "Top hat"
    )

    # The frame is searched again from a Gaussian beam, so it isn't without a
    # beam.
    assert isinstance(analysis.beam, GaussianBeam)
    assert analysis.fitted is None


def test_a_top_hat_that_left_its_last_box_is_found_again_in_the_same_frame():
    truth = _square()
    away = replace(truth, shift_x=truth.shift_x + 1e-3)

    analysis = _analyse(
        _shape_frame(truth), ZELUX_PITCH, FULL_SCALE, None, away, "Top hat"
    )

    assert isinstance(analysis.beam, _TopHat)
    assert analysis.beam.shift_x == pytest.approx(truth.shift_x, abs=PIXEL)
    assert analysis.beam.shift_y == pytest.approx(truth.shift_y, abs=PIXEL)
