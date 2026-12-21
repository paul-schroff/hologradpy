"""Tests for the models of profile_beam's window, which run without a
window.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime

import numpy as np
import pytest
from numpy.typing import NDArray

# The beam profiler needs pyqtgraph 0.14 or later. Without a Qt binding,
# pyqtgraph raises ImportError.
pytest.importorskip("pyqtgraph", minversion="0.14", exc_type=ImportError)

from hologradpy.beam_profiler.cameras import _Cameras
from hologradpy.beam_profiler.fitting import (
    _BOX_RADII,
    _OWN_KEYS,
    _PARAMETERS,
    _PEAK_FRACTION,
)
from hologradpy.beam_profiler.markers import (
    _Marker,
    _MarkerList,
    _markers_json,
    _read_markers,
)
from hologradpy.beam_profiler.settings import (
    _read_settings,
    _settings_json,
    _WindowSettings,
)
from hologradpy.beam_profiler.tracking import _BeamTracker, _FitLimits
from hologradpy.grids import pixel_to_metres
from hologradpy.hardware import Camera, CameraOrientation
from hologradpy.hardware.camera import CameraData
from hologradpy.profiles.gaussian import GaussianBeam
from hologradpy.roi import ROI
from tests.beam_profiler_fakes import (
    FULL_SCALE,
    SENSOR,
    SpotCamera,
    TurningCamera,
)

PITCH = (1e-6, 1e-6)
# The geometry of the frames: the fake cameras' sensor, at 1 um pitch.
GEOMETRY = CameraData(
    name="sensor",
    sensor_resolution=SENSOR,
    pixel_size=PITCH,
    adu_levels=FULL_SCALE + 1,
    exposure=1e-3,
    exposure_bounds=None,
    roi=ROI(0, 0, *SENSOR),
    orientation=np.eye(2, 3),
)
LIMITS = _FitLimits(
    peak_fraction=_PEAK_FRACTION, box_radii=_BOX_RADII, rms_width=None
)
# The (column, row) of the spot.
SPOT = (80.3, 60.6)


def _spot_frame(
    column: float = SPOT[0], row: float = SPOT[1]
) -> NDArray[np.float64]:
    """A frame of the sensor with a round spot at ``(column, row)``, 8 px in
    1/e^2 radius, with a peak of 800 counts on a background of 20 counts.
    """
    rows, columns = np.mgrid[0 : SENSOR[0], 0 : SENSOR[1]]
    spot = np.exp(-2 * ((columns - column) ** 2 + (rows - row) ** 2) / 8.0**2)
    return np.rint(20.0 + 800.0 * spot)


def _ring(x, y, amplitude=500.0, radius=30.0, width=8.0):
    """A fit function of the user's: a ring around the Gaussian fit's
    centre.
    """
    return amplitude * np.exp(-2 * ((np.hypot(x, y) - radius) / width) ** 2)


@contextmanager
def _opened(camera: Camera) -> Iterator[_Cameras]:
    """Open ``camera`` as the window's only camera, and close it when the block
    ends.
    """
    cameras = _Cameras(camera)
    cameras.open(cameras.name)
    try:
        yield cameras
    finally:
        cameras.close()


def test_the_tracker_keeps_the_fitted_beam_its_box_and_its_values():
    tracker = _BeamTracker(None)

    analysis = tracker.analyse(_spot_frame(), GEOMETRY, True, LIMITS)

    x, y = pixel_to_metres(SPOT, PITCH, SENSOR)
    assert isinstance(tracker.beam, GaussianBeam)
    assert (tracker.beam.shift_x, tracker.beam.shift_y) == pytest.approx(
        (x, y), abs=0.05e-6
    )
    assert tracker.box is analysis.box
    values = tracker.values["Gaussian"]
    assert set(values) == set(_PARAMETERS["Gaussian"])
    assert (values["centre_x"], values["centre_y"]) == pytest.approx(
        (x, y), abs=0.05e-6
    )
    # A beam found ends the start at the change of fit.
    assert tracker.fit_switch_start is None


def test_the_tracker_leaves_a_frame_unfitted_while_fitting_is_off():
    tracker = _BeamTracker(None)

    tracker.analyse(_spot_frame(), GEOMETRY, False, LIMITS)

    assert tracker.beam is None
    assert tracker.values["Gaussian"] == {}


def test_a_held_parameter_keeps_its_value_and_is_fixed():
    tracker = _BeamTracker(None)
    tracker.analyse(_spot_frame(), GEOMETRY, True, LIMITS)
    centre_x = tracker.values["Gaussian"]["centre_x"]
    tracker.set_value("peak", 500.0)
    tracker.hold("peak", True)

    tracker.analyse(_spot_frame(column=SPOT[0] + 2.0), GEOMETRY, True, LIMITS)

    values = tracker.values["Gaussian"]
    assert values["peak"] == 500.0
    # The free centre follows the spot, 2 px to the right.
    assert values["centre_x"] == pytest.approx(centre_x + 2e-6, abs=0.05e-6)
    assert tracker.fixed() == {"peak": 500.0}

    tracker.hold("peak", False)

    assert tracker.fixed() == {}


def test_a_change_of_fit_starts_at_the_box_centre():
    tracker = _BeamTracker(None)
    tracker.analyse(_spot_frame(), GEOMETRY, True, LIMITS)
    top, bottom, left, right = tracker.box.to_bounds()

    tracker.choose("Top hat")

    assert tracker.fit == "Top hat"
    assert tracker.beam is None
    assert tracker.fit_switch_start == (
        (left + right - 1) / 2,
        (top + bottom - 1) / 2,
    )


def test_a_change_to_or_from_a_function_keeps_the_gaussian_beam():
    tracker = _BeamTracker({"Ring": _ring})
    tracker.analyse(_spot_frame(), GEOMETRY, True, LIMITS)
    beam = tracker.beam

    tracker.choose("Ring")

    assert tracker.beam is beam
    assert tracker.fit_switch_start is None

    tracker.choose("Gaussian")

    assert tracker.beam is beam


def test_a_start_and_a_restart_forget_the_last_beam():
    tracker = _BeamTracker(None)
    tracker.analyse(_spot_frame(), GEOMETRY, True, LIMITS)
    tracker.fit_switch_start = (1.0, 2.0)

    tracker.start_at(30.4, 25.7)

    assert tracker.start == (30.4, 25.7)
    assert tracker.fit_switch_start is None
    assert tracker.beam is None
    assert tracker.box is not None

    tracker.restart()

    assert tracker.start is None
    assert tracker.box is None


def test_the_tracker_lists_each_fits_parameters_and_recorded_numbers():
    tracker = _BeamTracker({"Ring": _ring})

    assert tracker.fit_names == ("Gaussian", "Top hat", "Line", "Ring")
    assert tracker.function is None
    assert tracker.parameter_keys() == _PARAMETERS["Gaussian"]
    assert tracker.parameter_keys("Ring") == ("amplitude", "radius", "width")

    tracker.choose("Ring")

    assert tracker.function is tracker.functions["Ring"]
    assert tracker.recorded_keys() == _OWN_KEYS + (
        "amplitude",
        "radius",
        "width",
    )
    # A function starts at its defaults.
    assert tracker.values["Ring"] == {
        "amplitude": 500.0,
        "radius": 30.0,
        "width": 8.0,
    }


def test_loaded_parameters_are_held_at_their_values():
    tracker = _BeamTracker(None)
    tracker.hold("peak", True)

    tracker.load("Gaussian", {"centre_x": 1e-6, "angle_degrees": 30.0})

    assert tracker.held["Gaussian"] == {"centre_x", "angle_degrees"}
    assert tracker.fixed() == {"centre_x": 1e-6, "angle_degrees": 30.0}


def test_a_quarter_turn_and_back_leaves_the_values_as_they_were():
    camera = TurningCamera()
    tracker = _BeamTracker(None)
    x, y = pixel_to_metres((100.0, 70.0), camera.pixel_size, SENSOR)
    line = {"centre_x": x, "centre_y": y, "angle_degrees": 30.0}
    tracker.values["Line"].update(line)
    tracker.held["Line"].add("centre_x")
    upright, turned = CameraOrientation(), CameraOrientation("90")

    camera.set_orientation(turned)
    tracker.reorient(camera, upright, turned)

    assert tracker.values["Line"]["angle_degrees"] == pytest.approx(120.0)
    # The held x of the centre lies along y on the turned image.
    assert tracker.held["Line"] == {"centre_y"}

    camera.set_orientation(upright)
    tracker.reorient(camera, turned, upright)

    assert tracker.values["Line"] == pytest.approx(line)
    assert tracker.held["Line"] == {"centre_x"}


def test_the_cameras_close_only_the_cameras_they_opened():
    opened, passed = SpotCamera(), SpotCamera()
    owned = _Cameras({"opened": lambda: opened})
    kept = _Cameras(passed)

    for cameras in (owned, kept):
        cameras.open(cameras.name)
        assert cameras.is_open
        cameras.close()
        assert not cameras.is_open

    assert owned.camera is opened
    assert (opened.closes, passed.closes) == (1, 0)


def test_the_cameras_refuse_an_empty_mapping():
    with pytest.raises(ValueError, match="empty mapping"):
        _Cameras({})


def test_a_closed_camera_is_back_at_the_exposure_it_opened_at():
    camera = SpotCamera()
    cameras = _Cameras(camera)
    cameras.open(cameras.name)

    camera.set_exposure(5e-3)
    cameras.close()

    assert camera.get_exposure() == pytest.approx(1e-3)


def test_a_frame_keeps_the_exposure_it_was_captured_at():
    with _opened(SpotCamera()) as cameras:
        cameras.camera.set_exposure(2e-3)

        frame, geometry = cameras.take_frame(averaging=2)

    assert frame.shape == SENSOR
    assert geometry.exposure == pytest.approx(2e-3)
    assert geometry.resolution == SENSOR


def test_a_turn_returns_the_orientations_and_turns_the_geometry():
    camera = TurningCamera()
    with _opened(camera) as cameras:
        before, after = cameras.reorient(CameraOrientation("90"))

        assert (before, after) == (
            CameraOrientation(),
            CameraOrientation("90"),
        )
        assert cameras.geometry.resolution == SENSOR[::-1]

    assert camera.orientation == CameraOrientation()


def test_a_camera_that_cannot_turn_keeps_its_geometry():
    with _opened(SpotCamera()) as cameras:
        geometry = cameras.geometry

        with pytest.raises(NotImplementedError):
            cameras.reorient(CameraOrientation("90"))

        assert cameras.geometry is geometry


def test_reopening_sets_the_turn_and_exposure_and_keeps_the_geometry():
    camera = TurningCamera()
    with _opened(camera) as cameras:
        geometry = cameras.geometry
        cameras.close()

        cameras.reopen(CameraOrientation("90"), 2e-3, 0.0)

        assert cameras.is_open
        assert camera.orientation == CameraOrientation("90")
        assert camera.get_exposure() == pytest.approx(2e-3)
        assert cameras.geometry is geometry


def _named(*descriptions: str) -> list[_Marker]:
    """Markers with ``descriptions``, all at the sensor's centre."""
    return [_Marker(description, 0.0, 0.0) for description in descriptions]


def test_removing_markers_keeps_the_offset_on_its_marker():
    marker_list = _MarkerList()
    marker_list.load(_named("a", "b", "c", "d"))
    marker_list.offset_row = 2

    marker_list.remove({0, 3})

    assert [marker.description for marker in marker_list.markers] == ["b", "c"]
    assert marker_list.offset_marker == _Marker("c", 0.0, 0.0)

    marker_list.remove({1})

    assert marker_list.offset_row is None
    assert marker_list.offset_marker is None


def test_the_offset_marker_is_none_past_the_last_row():
    marker_list = _MarkerList()
    marker_list.load(_named("a"))
    marker_list.offset_row = 1

    assert marker_list.offset_marker is None


def test_the_default_description_is_the_first_beam_number_no_marker_holds():
    marker_list = _MarkerList()
    marker_list.load(_named("Beam 1", "Beam 3"))

    assert marker_list.default_description == "Beam 2"


def test_each_camera_keeps_its_markers_and_a_new_one_has_none():
    marker_list = _MarkerList()
    kept = _named("zeroth order")
    marker_list.keep("first", kept)
    marker_list.offset_row = 0

    marker_list.take("second")

    assert (marker_list.markers, marker_list.offset_row) == ([], None)

    marker_list.take("first")

    assert marker_list.markers == kept


def test_a_markers_file_reads_back_as_it_was_written(tmp_path):
    path = tmp_path / "markers.json"
    placed = datetime(2026, 12, 18, 14, 30, 5)
    markers = [
        _Marker("zeroth order", 50e-6, 30e-6, time=placed),
        _Marker("first order", -184e-6, 186e-6, shown=False),
    ]

    path.write_text(_markers_json(markers), encoding="utf-8")

    read = _read_markers(path)
    assert [(m.description, m.shown, m.time) for m in read] == [
        ("zeroth order", True, placed),
        ("first order", False, None),
    ]
    assert np.array([(m.x, m.y) for m in read]) == pytest.approx(
        np.array([(m.x, m.y) for m in markers])
    )


def test_a_markers_file_without_boxes_or_times_ticks_the_boxes(tmp_path):
    path = tmp_path / "markers.json"
    entry = {
        "description": "spot",
        "x_micrometres": 10.0,
        "y_micrometres": -5.0,
    }
    path.write_text(json.dumps({"markers": [entry]}), encoding="utf-8")

    (marker,) = _read_markers(path)

    assert marker.shown
    assert marker.time is None
    assert (marker.x, marker.y) == pytest.approx((10e-6, -5e-6))


@pytest.mark.parametrize(
    "markers",
    [
        [
            {
                "description": "spot",
                "x_micrometres": "nan",
                "y_micrometres": 0.0,
            }
        ],
        [{"description": "spot", "x_micrometres": 0.0}],
        ["spot"],
    ],
)
def test_a_markers_file_with_a_broken_marker_is_refused(tmp_path, markers):
    path = tmp_path / "markers.json"
    path.write_text(json.dumps({"markers": markers}), encoding="utf-8")

    with pytest.raises((ValueError, KeyError, TypeError)):
        _read_markers(path)


def test_the_markers_move_with_the_image_on_a_turn():
    camera = TurningCamera()
    x, y = pixel_to_metres((100.0, 70.0), camera.pixel_size, SENSOR)
    marker_list = _MarkerList()
    marker_list.load([_Marker("spot", x, y)])
    upright, turned = CameraOrientation(), CameraOrientation("90")

    camera.set_orientation(turned)
    marker_list.reorient(camera, upright, turned)

    # rot90 takes the pixel at (column, row) to (row, width - 1 - column).
    (marker,) = marker_list.markers
    assert (marker.x, marker.y) == pytest.approx(
        pixel_to_metres(
            (70.0, SENSOR[1] - 1 - 100.0), camera.pixel_size, SENSOR[::-1]
        )
    )


class _UnorientedCamera(SpotCamera):
    """A spot camera with a frame transform outside the eight orientations."""

    @property
    def orientation(self) -> CameraOrientation | None:
        return None


def test_the_markers_refuse_to_move_on_a_camera_without_an_orientation():
    marker_list = _MarkerList()
    marker_list.load([_Marker("spot", 0.0, 0.0)])
    upright, turned = CameraOrientation(), CameraOrientation("90")

    with pytest.raises(NotImplementedError, match="reports no orientation"):
        marker_list.reorient(_UnorientedCamera(), upright, turned)


# Settings of a window with a camera called "spot". Each setting but the camera
# differs from a new window's.
SETTINGS = _WindowSettings(
    camera="spot",
    turn=CameraOrientation("90", flipud=True),
    exposure_milliseconds=2.5,
    gain_decibels=6.0,
    frames_averaged=3,
    continuous_autoexposure=True,
    autoexpose_fraction=0.6,
    peak_fraction=0.2,
    box_radii=5.0,
    fit_beam=False,
    fit="Top hat",
    fixed={"angle_degrees": 10.0},
    rms_width_micrometres=20.0,
    diameters=True,
    residual=True,
    ellipse_shown=False,
    follow_beam=True,
    colormap="magma",
    auto_colour_range=True,
    log_colours=True,
    markers_shown=False,
)


def test_a_settings_file_reads_back_as_it_was_written(tmp_path):
    path = tmp_path / "settings.json"

    path.write_text(_settings_json(SETTINGS), encoding="utf-8")

    assert _read_settings(path, ("spot",), _PARAMETERS) == SETTINGS
    entries = json.loads(path.read_text(encoding="utf-8"))
    assert entries["turn"] == {"rot": "90", "fliplr": False, "flipud": True}


def test_a_settings_file_without_a_setting_is_refused(tmp_path):
    path = tmp_path / "settings.json"
    entries = json.loads(_settings_json(SETTINGS))
    del entries["fit_beam"]
    path.write_text(json.dumps(entries), encoding="utf-8")

    with pytest.raises(KeyError, match="fit_beam"):
        _read_settings(path, ("spot",), _PARAMETERS)


def test_a_settings_file_for_a_camera_the_window_lacks_is_refused(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text(_settings_json(SETTINGS), encoding="utf-8")

    with pytest.raises(ValueError, match="the Camera box has no 'spot'"):
        _read_settings(path, ("turning",), _PARAMETERS)
