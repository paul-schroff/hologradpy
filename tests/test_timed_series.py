"""Tests for TimedSeries, its recording, and the statistics of the Timed series page."""

from __future__ import annotations

import time
from datetime import datetime

import numpy as np
import pytest

# The beam profiler needs pyqtgraph. Without a Qt binding, pyqtgraph raises
# ImportError.
pytest.importorskip("pyqtgraph", exc_type=ImportError)

from hologradpy.beam_profiler import TimedSeries
from hologradpy.beam_profiler.fitting import _turned
from hologradpy.beam_profiler.timed_series import (
    _mean_and_deviation,
    _Recording,
    _spread,
)
from hologradpy.datasets import CaptureStore
from hologradpy.hardware.camera import CameraData
from hologradpy.roi import ROI
from tests.beam_profiler_fakes import SpotCamera


def test_a_timed_series_survives_the_file(tmp_path):
    path = tmp_path / "series.asdf"
    series = TimedSeries(
        fit="Gaussian",
        start=datetime(2026, 12, 16, 14, 30, 0),
        rate=5.0,
        camera_data=CameraData.from_camera(SpotCamera()),
        frames_averaged=1,
        peak_fraction=0.2,
        box_radii=3.0,
        region=ROI(10, 20, 6, 8),
        times=np.array([0.0, 0.2, 0.4]),
        values={"centre_x": np.array([1e-6, np.nan, 1.2e-6])},
        errors={"centre_x": np.array([1e-8, np.nan, 1e-8])},
    )
    frames = [np.full((6, 8), float(index)) for index in range(3)]

    CaptureStore.write(path, series, camera_images=frames)

    with CaptureStore.open(path) as store:
        record = store.record()
        frame = store.read(2)["camera_image"]
    assert isinstance(record, TimedSeries)
    assert record.start == series.start
    assert record.region == series.region
    assert (record.peak_fraction, record.box_radii) == (0.2, 3.0)
    assert record.camera_data == series.camera_data
    np.testing.assert_array_equal(record.times, series.times)
    np.testing.assert_array_equal(record.values["centre_x"], series.values["centre_x"])
    np.testing.assert_array_equal(record.errors["centre_x"], series.errors["centre_x"])
    np.testing.assert_array_equal(frame, frames[2])


def test_a_recording_starts_once_its_file_is_open(tmp_path, monkeypatch):
    capture = CaptureStore.capture

    def slow_capture(*args, **kwargs):
        # A disk that takes 0.5 s to open the file.
        time.sleep(0.5)
        return capture(*args, **kwargs)

    monkeypatch.setattr(CaptureStore, "capture", slow_capture)
    empty = np.zeros(0)
    series = TimedSeries(
        fit="Gaussian",
        start=datetime(2026, 12, 17, 15, 0, 0),
        rate=4.0,
        camera_data=CameraData.from_camera(SpotCamera()),
        frames_averaged=1,
        peak_fraction=0.1,
        box_radii=4.0,
        region=ROI(10, 20, 6, 8),
        times=empty,
        values={"centre_x": empty},
        errors={"centre_x": empty},
    )

    recording = _Recording(tmp_path / "series.asdf", 2.0, ("centre_x",), series)
    elapsed = recording.elapsed(time.perf_counter())
    recording.finish()

    # The first step, of 0.25 s, is still open for its sample.
    assert elapsed < 0.25


def test_the_spread_finds_the_axes_of_a_tilted_scatter():
    rng = np.random.default_rng(0)
    along, across = rng.normal(0.0, 2.0, 4000), rng.normal(0.0, 1.0, 4000)
    # Turning back by 30 degrees puts the long axis at 30 degrees from x.
    x, y = _turned(along, across, -30.0)

    spread = _spread(5.0 + x, -3.0 + y)

    assert spread.major == pytest.approx(2.0, rel=0.05)
    assert spread.minor == pytest.approx(1.0, rel=0.05)
    assert spread.angle_degrees == pytest.approx(30.0, abs=2.0)
    assert (spread.centre_x, spread.centre_y) == pytest.approx((5.0, -3.0), abs=0.1)


def test_uncorrelated_centres_give_their_deviations_as_the_spreads_radii():
    # The last sample has no beam, so it doesn't count.
    x = np.array([-1.0, 1.0, 0.0, 0.0, np.nan])
    y = np.array([0.0, 0.0, -2.0, 2.0, 7.0])

    spread = _spread(x, y)

    assert spread.major == pytest.approx(np.std(y[:4], ddof=1))
    assert spread.minor == pytest.approx(np.std(x[:4], ddof=1))
    assert spread.angle_degrees == pytest.approx(90.0)
    assert _spread(x[:1], y[:1]) is None


def test_the_statistics_round_at_the_deviations_second_digit():
    # Python's ".2g" drops the zero of 0.40, and writes 150 as "1.5e+02".
    assert (
        _mean_and_deviation(np.array([9.6, 10.0, 10.4]), "\N{MICRO SIGN}m")
        == "10.00 \N{PLUS-MINUS SIGN} 0.40 \N{MICRO SIGN}m"
    )
    assert (
        _mean_and_deviation(np.array([-150.0, 0.0, 150.0]), "\N{MICRO SIGN}m")
        == "0 \N{PLUS-MINUS SIGN} 150 \N{MICRO SIGN}m"
    )
