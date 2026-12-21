"""Tests for the SpotArrayMapper camera-mapping pipeline.

Covers the random-position sampler, the linear-superposition retriever's
default-argument regression, the inverse-variance waist average, an end-to-end
smoke test on a small simulated SLM + camera, and the general
CameraMapperVisualizer (spot-array and no-fit mappings).
"""

from __future__ import annotations

from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from hologradpy.hardware import SimulatedSLMTorch, SimulatedCameraTorch
from hologradpy.optics.complex_amplitude import (
    ComplexAmplitude,
    FieldGeometry,
)
from hologradpy.optics.systems import SLMCZT, SLMFFT, SLMFFTAffine
from hologradpy.optics.modules.slm_fields import PixelwiseSLMField
from hologradpy.optics.modules.virtual_slms import VirtualSLM
from hologradpy.profiles.amplitude import (
    gaussian_beam_intensity,
)
from hologradpy.holography.phase_retrieval import (
    LinearSuperpositionPhaseRetriever,
)
from hologradpy.calibration.camera_mapping import (
    CameraMapperVisualizer,
    CameraMapping,
    CameraMappingVisualizationData,
    CoarseMapper,
    FocalSpotFit,
    MappingFit,
    SpotArrayMapper,
)
from hologradpy.grids import coordinates_to_indices, pixel_frame_angle
from hologradpy.profiles.masks import disc_mask
from hologradpy.roi import ROI
from hologradpy.spot_array import SpotArray
from hologradpy.utils import as_image

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

DEVICE = torch.device("cpu")

# How far the sensor centre of the off-axis camera lies from the zeroth order,
# along x, in its pixels: 0.6 sensor widths.
OFF_AXIS_SHIFT_PX = 192.0


def _slm_and_beam():
    """A small simulated SLM, its geometry and a Gaussian beam on it."""
    slm_geometry = FieldGeometry(
        resolution=(256, 320),
        pixel_size=torch.tensor([12.5e-6, 12.5e-6], device=DEVICE),
        wavelength=torch.tensor(0.630e-6, device=DEVICE),
    )
    slm = SimulatedSLMTorch(input_geometry=slm_geometry, bitdepth=8)

    gaussian_intensity = gaussian_beam_intensity(
        *slm_geometry.get_spatial_grid(), beam_radius_major=1e-3
    )
    gaussian_beam = ComplexAmplitude(
        gaussian_intensity.sqrt() + 0j,
        wavelength=slm_geometry.wavelength,
        pixel_size=slm_geometry.pixel_size,
    )
    return slm_geometry, slm, gaussian_beam


def _build_setup(
    camera_angle: float = 0.0,
    model_padded_resolution: tuple[int, int] = (512, 512),
):
    """A small simulated SLM + camera + hologram model."""
    slm_geometry, slm, gaussian_beam = _slm_and_beam()

    simulated_camera_model = SLMFFTAffine(
        input_geometry=slm_geometry,
        virtual_slm=slm.virtual_slm,
        camera_resolution=(240, 320),
        camera_pixel_size=(30e-6, 30e-6),
        focal_length=0.25,
        slm_field=PixelwiseSLMField(gaussian_beam),
        padded_resolution=(512, 512),
        camera_angle=camera_angle,
        camera_shift=(0, 0),
    )
    camera = SimulatedCameraTorch(simulated_camera_model, add_noise=False)
    camera.set_exposure(1e-3)
    # Forward-initialize the shared slm.virtual_slm so set_phase() works later.
    camera.get_image()

    slm_camera_model = SLMFFT(
        input_geometry=slm_geometry,
        virtual_slm=VirtualSLM(full_scale_cycles=1.0),
        slm_field=PixelwiseSLMField(gaussian_beam),
        focal_length=0.25,
        padded_resolution=model_padded_resolution,
    )
    return slm, camera, slm_camera_model


def _build_off_axis_setup():
    """A camera whose sensor centre lies ``OFF_AXIS_SHIFT_PX`` along x from the
    zeroth order, and a model whose output plane is a window the sensor's size
    on the zeroth order.

    The zeroth order lies just off the sensor, as on a setup that images the
    first order. A window centred on the zeroth order covers 40 % of the
    sensor. The whole sensor lies inside the field the SLM addresses.
    """
    slm_geometry, slm, gaussian_beam = _slm_and_beam()
    camera_resolution = (240, 320)
    camera_pitch = (15e-6, 15e-6)

    simulated_camera_model = SLMCZT(
        input_geometry=slm_geometry,
        virtual_slm=slm.virtual_slm,
        camera_resolution=camera_resolution,
        camera_pixel_size=camera_pitch,
        focal_length=0.25,
        slm_field=PixelwiseSLMField(gaussian_beam),
        # Where the zeroth order lands, from the sensor centre.
        camera_shift=(-OFF_AXIS_SHIFT_PX * camera_pitch[1], 0.0),
    )
    camera = SimulatedCameraTorch(simulated_camera_model, add_noise=False)
    camera.set_exposure(1e-3)
    camera.get_image()

    slm_camera_model = SLMCZT(
        input_geometry=slm_geometry,
        virtual_slm=VirtualSLM(full_scale_cycles=1.0),
        camera_resolution=camera_resolution,
        camera_pixel_size=camera_pitch,
        focal_length=0.25,
        slm_field=PixelwiseSLMField(gaussian_beam),
    )
    return slm, camera, slm_camera_model


@pytest.fixture(scope="module")
def simulated_setup():
    return _build_setup()


@pytest.fixture(scope="module")
def mapper(simulated_setup):
    slm, camera, slm_camera_model = simulated_setup
    return SpotArrayMapper(slm, camera, slm_camera_model)


@pytest.fixture(scope="module")
def spot_array_mapping(mapper):
    """Run the mapper once; reused by the e2e and visualizer tests."""
    return mapper.map_camera(number_of_spots=8, seed=1)


# --- _sample_positions -------------------------------------------------------


def test_sample_positions_inside_extent_and_separated(mapper):
    extent = (200.0, 100.0)
    minimum_separation = 10.0
    generator = torch.Generator(device=DEVICE).manual_seed(7)
    positions = mapper._sample_positions(
        12, extent, minimum_separation, generator
    )

    assert positions.shape == (12, 2)
    xs = positions[:, 0].abs()
    ys = positions[:, 1].abs()
    assert torch.all(xs <= extent[0] / 2 + 1e-12)
    assert torch.all(ys <= extent[1] / 2 + 1e-12)

    distances = torch.cdist(positions, positions)
    distances.fill_diagonal_(float("inf"))
    assert torch.all(distances >= minimum_separation)


def test_sample_positions_is_reproducible(mapper):
    extent = (200.0, 200.0)
    args = (10, extent, 10.0)
    first = mapper._sample_positions(
        *args, torch.Generator(device=DEVICE).manual_seed(3)
    )
    second = mapper._sample_positions(
        *args, torch.Generator(device=DEVICE).manual_seed(3)
    )
    assert torch.allclose(first, second)


def test_sample_positions_returns_the_points_that_fit(mapper):
    """100 points 40 px apart cannot fit in a 100 x 100 px box, so it returns
    fewer, all still separated.
    """
    generator = torch.Generator(device=DEVICE).manual_seed(0)

    positions = mapper._sample_positions(100, (100.0, 100.0), 40.0, generator)

    assert 1 < len(positions) < 100
    distances = torch.cdist(positions, positions)
    distances.fill_diagonal_(float("inf"))
    assert torch.all(distances >= 40.0)


def test_a_mapping_with_more_spots_than_fit_warns_and_uses_those_that_fit():
    """30 spots 3 mm apart don't fit on the 9.6 x 7.2 mm sensor. The mapping
    says how many it placed, and fits the ones it placed.
    """
    slm, camera, model = _build_setup()
    coarse = CoarseMapper(slm, camera, model).map_camera()

    with pytest.warns(
        UserWarning, match=r"Placed \d+ of 30 spots 100\.0 px apart"
    ):
        mapping = SpotArrayMapper(slm, camera, model).map_camera(
            number_of_spots=30,
            minimum_separation=3e-3,
            seed=1,
            coarse_mapping=coarse,
        )

    assert 3 <= len(mapping.detected_points) < 30
    assert mapping.fit.reprojection_rms < 1.0


# --- LinearSuperpositionPhaseRetriever (default-argument regression) ---------


def test_retriever_default_intensities_and_phases(simulated_setup):
    _, _, slm_camera_model = simulated_setup
    spot_array = SpotArray(
        [[5.0e-4, 3.0e-4], [-2.0e-4, 1.0e-4], [0.0, -4.0e-4]]
    )
    # Equal intensities and no target phases, so both defaults are used.
    phase = LinearSuperpositionPhaseRetriever(
        slm_camera_model, spot_array
    ).retrieve_phase()

    assert phase.shape == slm_camera_model.input_geometry.resolution
    assert torch.isfinite(phase).all()


def test_retriever_seeds_random_phases(simulated_setup):
    _, _, slm_camera_model = simulated_setup
    spot_array = SpotArray(
        [[5.0e-4, 3.0e-4], [-2.0e-4, 1.0e-4], [0.0, -4.0e-4]]
    )

    def retrieve(**options):
        return LinearSuperpositionPhaseRetriever(
            slm_camera_model, spot_array, target_phases="random", **options
        ).retrieve_phase()

    assert torch.equal(retrieve(), retrieve())
    assert not torch.equal(retrieve(), retrieve(seed=1))
    with pytest.raises(ValueError, match="random"):
        LinearSuperpositionPhaseRetriever(
            slm_camera_model, spot_array, target_phases="randm"
        )


def test_retriever_refuses_a_spot_array_of_another_size(simulated_setup):
    """The target phases are drawn for the spots of the first spot array."""
    _, _, slm_camera_model = simulated_setup
    retriever = LinearSuperpositionPhaseRetriever(
        slm_camera_model, SpotArray([[5.0e-4, 3.0e-4], [-2.0e-4, 1.0e-4]])
    )

    with pytest.raises(ValueError, match="2 target phases, got 1 spots"):
        retriever.spot_array = SpotArray([[5.0e-4, 3.0e-4]])


@pytest.mark.parametrize(
    ("intensities", "low", "high"),
    [([1.0, 1.0], 0.9, 1.1), ([1.0, 4.0], 4.0, 50.0)],
)
def test_retriever_shares_light_by_the_target_intensities(
    simulated_setup, intensities, low, high
):
    """Each grating's amplitude is the square root of its intensity. Keeping
    only the phase of the superposition exaggerates unequal intensities, so
    asking for 1:4 gives about 1:13.
    """
    _, _, slm_camera_model = simulated_setup
    positions = np.array([[4.0e-4, 0.0], [-4.0e-4, 0.0]])
    LinearSuperpositionPhaseRetriever(
        slm_camera_model, SpotArray(positions, intensities)
    ).retrieve_phase()
    with torch.no_grad():
        intensity = as_image(slm_camera_model().intensity)
    x, y = slm_camera_model.fourier_lens.get_spatial_grid_output()
    first, second = (
        intensity[index] for index in coordinates_to_indices(x, y, positions)
    )
    assert low < float(second / first) < high


# --- inverse-variance waist average ------------------------------------------


def test_weighted_average_matches_hand_computed():
    values = np.array([2.0, 4.0])
    variances = np.array([1.0, 3.0])
    mean, uncertainty = SpotArrayMapper._weighted_average(values, variances)
    # weights = [1, 1/3]; mean = (2 + 4/3) / (4/3) = 2.5;
    # sigma = sqrt(1 / (4/3)).
    assert mean == pytest.approx(2.5)
    assert uncertainty == pytest.approx(np.sqrt(3.0 / 4.0))


# --- end-to-end smoke test ---------------------------------------------------


def test_the_mapping_records_the_camera_and_the_output_plane(
    simulated_setup, spot_array_mapping
):
    """The mapping records the whole sensor it was measured on and the output
    plane of its model.
    """
    _, camera, slm_camera_model = simulated_setup
    output = slm_camera_model[-1]
    mapping = spot_array_mapping

    assert mapping.camera_data.sensor_resolution == tuple(
        camera.sensor_resolution
    )
    assert mapping.camera_data.resolution == tuple(camera.sensor_resolution)
    assert mapping.output_pixel_size == pytest.approx(
        tuple(output.pixel_size_out.tolist()[0])
    )
    assert mapping.output_resolution == tuple(output.resolution_out)


def test_map_camera_returns_populated_mapping(spot_array_mapping):
    mapping = spot_array_mapping
    assert mapping.name == "spot_array"

    detected = np.asarray(mapping.detected_points, dtype=float)
    calculated = np.asarray(mapping.calculated_points, dtype=float)
    assert len(detected) >= 3
    assert len(detected) == len(calculated)

    # Per-spot Gaussian fits are populated and consistent in length.
    spot_fit = mapping.spot_fit
    assert spot_fit.fits is not None
    assert len(spot_fit.fits) == len(detected)
    assert spot_fit.waist > 0
    assert np.isfinite(spot_fit.waist_uncertainty)

    # The zeroth-order mask is a boolean full-sensor image.
    frames = mapping.visualization_data
    mask = np.asarray(frames.zeroth_order_mask)
    assert mask.dtype == bool
    assert mask.shape == tuple(frames.camera_image.shape)

    # The calculated points sit on the bright spots of the simulated image as
    # actually rendered (regression: they used to be analytic positions that
    # ignored the model's phase-convention mirror and landed on the ghost). The
    # image was rendered in a window moved by simulated_image_offset.
    simulated = np.asarray(frames.simulated_image)
    column_offset, row_offset = frames.simulated_image_offset
    threshold = 0.1 * simulated.max()
    for x, y in calculated:
        xi, yi = int(round(x - column_offset)), int(round(y - row_offset))
        assert simulated[yi - 3 : yi + 4, xi - 3 : xi + 4].max() > threshold

    # The fitted affine maps detected (camera) points onto the analytic
    # (simulated-plane) points within a fraction of a pixel.
    transform = np.asarray(mapping.transform, dtype=float)
    mapped = detected @ transform[:, :2].T + transform[:, 2]
    rms = np.sqrt(np.mean(np.sum((mapped - calculated) ** 2, axis=1)))
    assert rms < 2.0

    # The reprojection error is computed by the mapper and stored on the
    # mapping (the visualizer only reads it).
    errors = np.asarray(mapping.fit.reprojection_errors, dtype=float)
    assert errors.shape == detected.shape
    np.testing.assert_allclose(errors, mapped - calculated, atol=1e-9)
    assert mapping.fit.reprojection_rms == pytest.approx(rms)

    # Detections excluded from the transform are recorded, possibly none for a
    # clean setup.
    assert mapping.fit.excluded_points is not None


def test_map_camera_recovers_rotated_camera():
    """Regression: a rotated camera must yield the rotated transform, not bogus
    background fits at the unrotated positions (which silently produced a
    rotation-free transform).
    """
    slm, camera, slm_camera_model = _build_setup(camera_angle=10.0)
    mapper = SpotArrayMapper(slm, camera, slm_camera_model)
    mapping = mapper.map_camera(number_of_spots=8, seed=1)

    detected = np.asarray(mapping.detected_points, dtype=float)
    calculated = np.asarray(mapping.calculated_points, dtype=float)
    transform = np.asarray(mapping.transform, dtype=float)

    # The camera view is rotated by +10 deg, so the camera->simulated transform
    # carries the inverse rotation. No 180-degree component: hardware and model
    # paths share the same (desired-phase) sign convention. The transform maps
    # pixels, so its angle is converted to the physical frame of the camera
    # angle.
    angle = np.degrees(np.arctan2(transform[1, 0], transform[0, 0]))
    assert pixel_frame_angle(angle) == pytest.approx(-10.0, abs=0.5)

    mapped = detected @ transform[:, :2].T + transform[:, 2]
    rms = np.sqrt(np.mean(np.sum((mapped - calculated) ** 2, axis=1)))
    assert rms < 1.0


def test_the_simulated_spots_fit_round_on_a_plane_with_unequal_pitches():
    """A model plane padded to 512 x 384 has a larger pitch along x than along
    y. Its focal spots are round in metres. The simulated image is fitted with
    the plane's (y, x) pitch, so its spots fit round.
    """
    slm, camera, model = _build_setup(model_padded_resolution=(512, 384))
    mapper = SpotArrayMapper(slm, camera, model)
    # The mapper runs the model once, which sizes its output plane.
    (pitch_y, pitch_x), resolution_out = model.output_plane
    assert pitch_x > 1.3 * pitch_y
    fits_by_shape = {}
    detect_and_fit = mapper._detect_and_fit

    def recording(image, pitch, *arguments, **options):
        detections = detect_and_fit(image, pitch, *arguments, **options)
        fits_by_shape[image.shape] = detections.fits
        return detections

    mapper._detect_and_fit = recording
    mapper.map_camera(number_of_spots=8, seed=1)

    simulated_fits = fits_by_shape[resolution_out]
    assert len(simulated_fits) >= 3
    for fit in simulated_fits:
        assert fit.beam.beam_radius_x == pytest.approx(
            fit.beam.beam_radius_y, rel=0.1
        )


def test_map_camera_fills_sensor_and_respects_border():
    """With no coarse mapping supplied, the mapper builds one internally and
    the detected spots fill the (rotated) sensor while keeping a border.
    """
    slm, camera, model = _build_setup(camera_angle=10.0)
    mapping = SpotArrayMapper(slm, camera, model).map_camera(
        number_of_spots=30, seed=1
    )
    detected = np.asarray(mapping.detected_points, dtype=float)
    height, width = camera.sensor_resolution
    # Spots span most of each axis (fill the sensor) ...
    assert detected[:, 0].max() - detected[:, 0].min() > 0.5 * width
    assert detected[:, 1].max() - detected[:, 1].min() > 0.5 * height
    # ... and stay inside the border of 3 focal-spot radii, less a pixel for
    # the fit.
    border = 3.0 * mapping.spot_fit.waist / camera.pixel_size[0] - 1.0
    assert (
        detected[:, 0].min() > border and detected[:, 0].max() < width - border
    )
    assert (
        detected[:, 1].min() > border
        and detected[:, 1].max() < height - border
    )


def test_a_large_spot_leaves_room_for_the_array():
    """The targets keep 3 focal-spot radii from the sensor edges. At a 150 um
    radius, 5 px, a border of 12 radii would leave a 200 x 120 px box, too
    small for 100 spots 15 px apart.
    """
    slm, camera, model = _build_setup()
    coarse = CoarseMapper(slm, camera, model).map_camera()
    radius = 150e-6
    generator = torch.Generator(device=DEVICE).manual_seed(0)

    targets, _ = SpotArrayMapper(slm, camera, model)._sample_targets(
        coarse, 100, None, radius, generator
    )

    assert len(targets) == 100
    columns, rows = coarse.image_plane_to_sensor(targets.cpu().numpy()).T
    border = 3.0 * radius / camera.pixel_size[0] - 1.0
    height, width = camera.sensor_resolution
    assert columns.min() > border and columns.max() < width - border
    assert rows.min() > border and rows.max() < height - border


def test_map_camera_pairs_the_spots_of_a_camera_off_the_zeroth_order():
    """The model renders the array in a window centred on the sensor, so every
    spot pairs. A window on the zeroth order would cover only 40 % of the
    sensor. The mapping and the calculated points stay in the plane's own
    frame, centred on the zeroth order.
    """
    slm, camera, model = _build_off_axis_setup()
    mapping = SpotArrayMapper(slm, camera, model).map_camera(
        number_of_spots=20, seed=1
    )

    assert len(mapping.detected_points) == 20
    # The model and the camera share a pitch, so the camera's columns map onto
    # the model's shifted by the sensor centre's distance from the zeroth
    # order.
    transform = np.asarray(mapping.transform, dtype=float)
    np.testing.assert_allclose(transform[:, :2], np.eye(2), atol=0.01)
    np.testing.assert_allclose(
        transform[:, 2], (OFF_AXIS_SHIFT_PX, 0.0), atol=0.5
    )

    frames = mapping.visualization_data
    column_offset, row_offset = frames.simulated_image_offset
    assert column_offset == pytest.approx(OFF_AXIS_SHIFT_PX, abs=0.5)
    assert row_offset == pytest.approx(0.0, abs=0.5)
    # The calculated points, less the offset, sit on the spots of the simulated
    # image.
    simulated = np.asarray(frames.simulated_image)
    for x, y in np.asarray(mapping.calculated_points, dtype=float):
        xi, yi = int(round(x - column_offset)), int(round(y - row_offset))
        assert (
            simulated[yi - 3 : yi + 4, xi - 3 : xi + 4].max()
            > 0.1 * simulated.max()
        )


def test_map_camera_with_a_window_left_on_the_camera():
    """The array is placed, exposed and detected on the whole sensor for any
    window held by the camera. The mapping therefore comes out the same, and
    the window is put back.
    """
    slm, camera, model = _build_setup(camera_angle=10.0)
    coarse = CoarseMapper(slm, camera, model).map_camera()
    exposure = camera.get_exposure()
    expected = SpotArrayMapper(slm, camera, model).map_camera(
        number_of_spots=8, seed=1, coarse_mapping=coarse
    )
    assert camera.get_exposure() == exposure

    window = ROI(20, 30, 100, 120)
    camera.set_roi(window)
    mapping = SpotArrayMapper(slm, camera, model).map_camera(
        number_of_spots=8, seed=1, coarse_mapping=coarse
    )

    np.testing.assert_allclose(
        mapping.transform, expected.transform, rtol=1e-6
    )
    assert camera.roi == window
    assert camera.get_exposure() == exposure


def test_map_camera_accepts_explicit_coarse_mapping():
    """A supplied coarse mapping is used directly (no internal coarse
    build).
    """
    slm, camera, model = _build_setup(camera_angle=10.0)
    coarse = CoarseMapper(slm, camera, model).map_camera()
    mapping = SpotArrayMapper(slm, camera, model).map_camera(
        number_of_spots=20, seed=1, coarse_mapping=coarse
    )
    assert mapping.name == "spot_array"
    assert mapping.fit.reprojection_rms < 2.0


def test_the_output_plane_is_the_output_layer_geometry(simulated_setup):
    """On a model with a separate warp, the mappers map against the warp's
    camera grid. The Fourier lens before the warp samples the padded focal
    plane.
    """
    slm, _, _ = simulated_setup
    model = SLMFFTAffine(
        input_geometry=slm.input_geometry,
        virtual_slm=VirtualSLM(full_scale_cycles=1.0),
        camera_resolution=(240, 320),
        camera_pixel_size=(30e-6, 30e-6),
        focal_length=0.25,
        slm_field=PixelwiseSLMField(),
        padded_resolution=(512, 512),
    )
    # The modules size their planes on the first forward pass.
    model()

    pixel_size_out, resolution_out = model.output_plane

    assert resolution_out == (240, 320)
    np.testing.assert_allclose(pixel_size_out, (30e-6, 30e-6))
    assert resolution_out != tuple(model.fourier_lens.resolution_out)


def test_disc_mask_membership():
    mask = disc_mask((10, 12), center=(5.0, 4.0), radius=3.0)
    assert mask.shape == (10, 12) and mask.dtype == bool
    assert mask[4, 5]  # center (row = y = 4, col = x = 5)
    assert mask[4, 8]  # exactly on the radius (<=)
    assert not mask[4, 9]  # just outside
    assert not mask[0, 0]


# --- _detect_peaks -----------------------------------------------------------


def test_detect_peaks_finds_spots_brightest_first():
    image = np.zeros((60, 80))
    spots = [((20.0, 15.0), 100.0), ((60.0, 40.0), 80.0), ((10.0, 50.0), 60.0)]
    ys, xs = np.indices(image.shape)
    for (x, y), amplitude in spots:
        image += amplitude * np.exp(
            -((xs - x) ** 2 + (ys - y) ** 2) / (2 * 1.5**2)
        )

    peaks = SpotArrayMapper._detect_peaks(
        image, number_of_peaks=5, blank_radius=6, threshold=10.0
    )
    assert len(peaks) == 3  # stops at the background threshold, not at 5
    for peak, ((x, y), _) in zip(peaks, spots):
        assert peak[0] == pytest.approx(x, abs=1.0)
        assert peak[1] == pytest.approx(y, abs=1.0)


# --- CameraMapperVisualizer --------------------------------------------------


def test_visualizer_renders_spot_array_mapping(spot_array_mapping):
    figure = CameraMapperVisualizer(spot_array_mapping).render()
    titles = [axes.get_title() for axes in figure.axes]
    # The spot-array mapping carries fits, so the per-spot waist panel is
    # drawn.
    assert any("waist" in title.lower() for title in titles)
    plt.close(figure)


def test_visualizer_marks_excluded_detections(spot_array_mapping):
    import dataclasses

    mapping = dataclasses.replace(
        spot_array_mapping,
        fit=dataclasses.replace(
            spot_array_mapping.fit, excluded_points=[(5.0, 5.0), (10.0, 12.0)]
        ),
    )
    figure = CameraMapperVisualizer(mapping).render()
    camera_axes = next(
        axes for axes in figure.axes if "Camera image" in axes.get_title()
    )
    # Matched markers plus the excluded-detection markers, with a legend.
    assert len(camera_axes.lines) == 2
    assert camera_axes.get_legend() is not None
    plt.close(figure)


def test_a_coarse_mapping_records_the_window_of_its_simulated_image():
    """The coarse mapper renders its probes in a window centred on the sensor.
    Its mapping records the window's offset, so the visualizer draws the
    calculated points on the probes of the simulated image.
    """
    slm, camera, model = _build_off_axis_setup()
    coarse = CoarseMapper(slm, camera, model).map_camera()

    frames = coarse.visualization_data
    column_offset, row_offset = frames.simulated_image_offset
    # The window is centred where the centre search found the sensor centre.
    assert column_offset == pytest.approx(OFF_AXIS_SHIFT_PX, abs=2.0)
    assert row_offset == pytest.approx(0.0, abs=2.0)
    simulated = np.asarray(frames.simulated_image)
    for x, y in np.asarray(coarse.calculated_points, dtype=float):
        xi, yi = int(round(x - column_offset)), int(round(y - row_offset))
        assert (
            simulated[yi - 3 : yi + 4, xi - 3 : xi + 4].max()
            > 0.1 * simulated.max()
        )
    plt.close(CameraMapperVisualizer(coarse).render())


def _no_fit_mapping() -> CameraMapping:
    """A minimal mapping without per-spot fits (mimics CheckerboardMapper)."""
    rng = np.random.default_rng(0)
    detected = [(2.0, 3.0), (8.0, 3.0), (8.0, 9.0), (2.0, 9.0)]
    calculated = [(4.0, 6.0), (16.0, 6.0), (16.0, 18.0), (4.0, 18.0)]
    transform = np.array([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    return CameraMapping(
        timestamp=datetime.now(),
        name="checkerboard",
        transform=transform,
        detected_points=detected,
        calculated_points=calculated,
        spot_fit=FocalSpotFit(waist=1.0),
        fit=MappingFit(
            reprojection_errors=np.zeros((4, 2)), reprojection_rms=0.0
        ),
        visualization_data=CameraMappingVisualizationData(
            camera_image=rng.random((12, 16)),
            simulated_image=rng.random((24, 24)),
        ),
    )


def test_visualizer_renders_mapping_without_spot_fits():
    figure = CameraMapperVisualizer(_no_fit_mapping()).render()
    titles = [axes.get_title() for axes in figure.axes]
    # No fits -> no waist panel, but the residual panel is still drawn.
    assert not any("waist" in title.lower() for title in titles)
    assert any("residual" in title.lower() for title in titles)
    plt.close(figure)
