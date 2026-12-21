"""The last phase of an SLM, the last frame of a camera, and the record pairing
them.

``SLM.set_phase`` keeps the phase it displayed and ``Camera.get_image`` the
frame it captured, so both are still there after a routine raises.
``PhaseAndFrame`` records the two together, saves them, and draws them side by
side.
"""

from __future__ import annotations

from dataclasses import fields
from datetime import datetime, timedelta

import numpy as np
import torch
from numpy.typing import NDArray

from hologradpy.hardware import PhaseAndFrame, SimulatedSLMTorch, open_slm
from hologradpy.hardware.camera import CapturedFrame
from hologradpy.optics.complex_amplitude import FieldGeometry
from hologradpy.roi import ROI
from tests.native_camera_fakes import CroppingCamera

SLM_RESOLUTION = (6, 8)
# An 8-bit sensor of (3, 4) pixels with one pixel at full scale.
SENSOR_COUNTS = np.array(
    [[255, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]], dtype=np.uint16
)
# Every field of a CapturedFrame except the frame, which compares as an array.
CAPTURE_SETTINGS = [
    entry.name for entry in fields(CapturedFrame) if entry.name != "frame"
]


class _FixedCountsCamera(CroppingCamera):
    """A camera reading the same counts at every exposure."""

    def __init__(self, counts: NDArray, **options) -> None:
        super().__init__(np.shape(counts), **options)
        self.counts = np.asarray(counts, dtype=np.uint16)

    def render_sensor_frame(self) -> NDArray:
        return self.counts.copy()


def _slm():
    geometry = FieldGeometry(
        resolution=SLM_RESOLUTION,
        pixel_size=torch.tensor([10e-6, 10e-6]),
        wavelength=torch.tensor(780e-9),
    )
    return open_slm(SimulatedSLMTorch, input_geometry=geometry, bitdepth=8)


def _ramp() -> NDArray[np.float64]:
    return np.linspace(0.0, 3.0, np.prod(SLM_RESOLUTION)).reshape(
        SLM_RESOLUTION
    )


def test_the_slm_keeps_the_phase_as_given_without_the_corrections() -> None:
    slm = _slm()
    assert slm.last_phase is None
    assert slm.last_phase_timestamp is None
    slm.load_vendor_correction(np.full(SLM_RESOLUTION, 7, dtype=np.uint8))

    phase = _ramp()
    before = datetime.now()
    slm.set_phase(torch.as_tensor(phase), apply_vendor_correction=True)

    np.testing.assert_array_equal(slm.last_phase, phase)
    assert slm.last_phase_timestamp >= before


def test_the_kept_phase_is_a_copy_that_levels_leave_alone() -> None:
    slm = _slm()
    phase = _ramp()
    slm.set_phase(phase)

    phase += 1.0
    slm.set_levels(np.zeros(SLM_RESOLUTION, dtype=np.uint8))

    np.testing.assert_array_equal(slm.last_phase, _ramp())


def test_the_camera_keeps_a_copy_of_the_frame_with_its_settings() -> None:
    camera = _FixedCountsCamera(
        SENSOR_COUNTS, gain_bounds=(0.0, 10.0), gain=2.0
    )
    assert camera.last_capture is None
    camera.set_exposure(2e-3)
    camera.set_roi(ROI(0, 0, 2, 4))

    frame = camera.get_image(averaging=3)
    capture = camera.last_capture

    np.testing.assert_array_equal(capture.frame, 3 * SENSOR_COUNTS[:2])
    np.testing.assert_array_equal(capture.mean_frame, SENSOR_COUNTS[:2])
    assert capture.averaging == 3
    assert capture.exposure == 2e-3
    assert capture.gain == 2.0
    assert capture.roi == ROI(0, 0, 2, 4)
    assert capture.overexposed
    assert capture.max_pixel_value == 255
    assert capture.overexposed_pixels.sum() == 1

    frame[...] = 0
    assert capture.frame.max() == 3 * 255


def test_the_record_pairs_the_last_phase_and_frame() -> None:
    slm, camera = _slm(), _FixedCountsCamera(SENSOR_COUNTS)
    slm.set_phase(_ramp())
    camera.get_image()

    record = PhaseAndFrame.from_devices(slm, camera)

    np.testing.assert_array_equal(record.phase, _ramp())
    assert record.phase_timestamp == slm.last_phase_timestamp
    assert record.capture is camera.last_capture


def test_the_record_says_whether_the_frame_shows_the_phase() -> None:
    camera = _FixedCountsCamera(SENSOR_COUNTS)
    camera.get_image()
    capture = camera.last_capture
    displayed = capture.timestamp

    after = PhaseAndFrame(_ramp(), displayed - timedelta(seconds=1), capture)
    before = PhaseAndFrame(_ramp(), displayed + timedelta(seconds=1), capture)

    assert after.frame_follows_phase
    assert not before.frame_follows_phase
    assert not PhaseAndFrame(None, None, capture).frame_follows_phase
    assert not PhaseAndFrame(_ramp(), displayed, None).frame_follows_phase


def test_a_record_survives_a_save_and_a_load(tmp_path) -> None:
    slm, camera = _slm(), _FixedCountsCamera(SENSOR_COUNTS)
    slm.set_phase(_ramp())
    camera.set_roi(ROI(1, 0, 2, 4))
    camera.get_image()
    record = PhaseAndFrame.from_devices(slm, camera)

    record.save(tmp_path / "phase_and_frame.asdf")
    loaded = PhaseAndFrame.load(tmp_path / "phase_and_frame.asdf")

    np.testing.assert_array_equal(loaded.phase, record.phase)
    assert loaded.phase_timestamp == record.phase_timestamp
    np.testing.assert_array_equal(loaded.capture.frame, record.capture.frame)
    for name in CAPTURE_SETTINGS:
        assert getattr(loaded.capture, name) == getattr(record.capture, name)


def test_an_empty_record_survives_a_save_and_a_load(tmp_path) -> None:
    PhaseAndFrame(None, None, None).save(tmp_path / "empty.asdf")
    loaded = PhaseAndFrame.load(tmp_path / "empty.asdf")

    assert (loaded.phase, loaded.phase_timestamp, loaded.capture) == (
        None,
        None,
        None,
    )


def test_the_visualizer_states_the_settings_and_overexposed_pixels() -> None:
    camera = _FixedCountsCamera(SENSOR_COUNTS)
    camera.get_image()
    capture = camera.last_capture
    later = capture.timestamp + timedelta(seconds=1)

    figure = PhaseAndFrame(_ramp(), later, capture).visualizer().render()
    titles = "\n".join(axes.get_title() for axes in figure.axes)

    assert "before the phase" in titles
    assert "exposure 1.000e-03 s, gain 0.00 dB, peak 255 of 255" in titles
    assert "1 pixel overexposed" in titles


def test_the_visualizer_draws_a_record_with_nothing_in_it() -> None:
    figure = PhaseAndFrame(None, None, None).visualizer().render()
    texts = [text.get_text() for axes in figure.axes for text in axes.texts]

    assert "No phase displayed by set_phase." in texts
    assert "No frame captured by get_image." in texts
