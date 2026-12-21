"""SpotArrayPhaseRetriever on a small FFT model, which simulates the field of
each hologram.

The positions lie on pixels of the model's focal plane, three spot radii apart
or more.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from hologradpy.fourier_optics import get_focal_spot_radius
from hologradpy.grids import coordinates_to_indices
from hologradpy.holography.phase_retrieval import (
    LinearSuperpositionPhaseRetriever,
    PixelwisePhaseRetriever,
    SpotArrayPhaseRetriever,
)
from hologradpy.loss_functions import LossAbsoluteIntensityMSE
from hologradpy.optics.complex_amplitude import ComplexAmplitude, FieldGeometry
from hologradpy.optics.modules.slm_fields import PixelwiseSLMField
from hologradpy.optics.modules.virtual_slms import VirtualSLM
from hologradpy.optics.systems import SLMFFT
from hologradpy.profiles.amplitude import gaussian_beam_intensity
from hologradpy.spot_array import SpotArray
from hologradpy.utils import as_image, gpu_to_numpy

SLM_RESOLUTION = (64, 80)
PITCH = 12.5e-6
WAVELENGTH = 1e-6
FOCAL_LENGTH = 0.1
BEAM_RADIUS = 0.3e-3
PADDED = (256, 256)
FOCAL_PITCH = WAVELENGTH * FOCAL_LENGTH / (PADDED[0] * PITCH)  # 31.25 um
# The diffraction-limited radius of the beam's focal spot, 3.4 focal pitches.
SPOT_RADIUS = get_focal_spot_radius(BEAM_RADIUS, WAVELENGTH, FOCAL_LENGTH)
# Not symmetric, so a mirrored or transposed hologram misses the sites.
POSITIONS = FOCAL_PITCH * np.array(
    [[-20.0, -12.0], [-8.0, -12.0], [-20.0, 5.0]]
)
WEIGHTS = np.array([1.0, 2.0, 1.0])


def _model() -> SLMFFT:
    geometry = FieldGeometry(
        resolution=SLM_RESOLUTION,
        pixel_size=torch.tensor([PITCH, PITCH]),
        wavelength=torch.tensor(WAVELENGTH),
    )
    x, y = geometry.get_spatial_grid()
    amplitude = gaussian_beam_intensity(
        x, y, beam_radius_major=BEAM_RADIUS
    ).sqrt()
    beam = ComplexAmplitude(
        amplitude + 0j,
        wavelength=geometry.wavelength,
        pixel_size=geometry.pixel_size,
    )
    return SLMFFT(
        input_geometry=geometry,
        virtual_slm=VirtualSLM(full_scale_cycles=1.0),
        slm_field=PixelwiseSLMField(beam),
        focal_length=FOCAL_LENGTH,
        padded_resolution=PADDED,
    )


def _sites(
    model: SLMFFT, positions: np.ndarray = POSITIONS
) -> list[tuple[int, int]]:
    """The ``(row, column)`` output pixel of each position."""
    x, y = model.fourier_lens.get_spatial_grid_output()
    return [
        (int(r), int(c)) for r, c in coordinates_to_indices(x, y, positions)
    ]


def _at_sites(image: torch.Tensor, sites: list[tuple[int, int]]) -> np.ndarray:
    values = gpu_to_numpy(as_image(image))
    return np.array([values[site] for site in sites])


def test_the_target_holds_the_spots_and_the_incident_power():
    model = _model()
    retriever = SpotArrayPhaseRetriever(
        model, SpotArray(POSITIONS, WEIGHTS), SPOT_RADIUS
    )

    target = retriever.target
    assert float(target.sum()) * model.output_pixel_area() == pytest.approx(
        model.incident_power(), rel=1e-5
    )
    peaks = _at_sites(target, _sites(model))
    np.testing.assert_allclose(
        peaks / peaks.mean(), WEIGHTS / WEIGHTS.mean(), rtol=1e-6
    )


def test_a_spot_of_zero_intensity_stays_dark_in_the_target():
    model = _model()
    retriever = SpotArrayPhaseRetriever(
        model, SpotArray(POSITIONS, [1.0, 0.0, 1.0]), SPOT_RADIUS
    )

    peaks = _at_sites(retriever.target, _sites(model))
    assert peaks[1] < 1e-6 * peaks.max()


def test_spots_land_on_their_pixels():
    """Each spot is the brightest pixel around its site, the two spots
    requested equal come out equal, and the third is brighter. CG left these
    three spots at 0.66, 1.69 and 0.65 of their mean, with 1:2:1 requested.
    Camera feedback corrects the ratio (test_spot_array_corrector.py).
    """
    model = _model()
    SpotArrayPhaseRetriever(
        model, SpotArray(POSITIONS, WEIGHTS), SPOT_RADIUS
    ).retrieve(50, verbose=False)

    with torch.no_grad():
        intensity = gpu_to_numpy(as_image(model().intensity))
    sites = _sites(model)
    for row, column in sites:
        around = intensity[row - 3 : row + 4, column - 3 : column + 4]
        assert intensity[row, column] == around.max()
    intensities = np.array([intensity[site] for site in sites])
    assert intensities[0] == pytest.approx(intensities[2], rel=0.02)
    assert intensities[1] > intensities[0]


def test_setting_a_spot_array_moves_its_target():
    model = _model()
    retriever = SpotArrayPhaseRetriever(
        model, SpotArray(POSITIONS, WEIGHTS), SPOT_RADIUS
    )
    moved = POSITIONS + FOCAL_PITCH * np.array([2.0, -1.0])

    retriever.spot_array = SpotArray(moved, WEIGHTS)

    peaks = _at_sites(retriever.target, _sites(model, moved))
    np.testing.assert_allclose(
        peaks / peaks.mean(), WEIGHTS / WEIGHTS.mean(), rtol=1e-6
    )
    assert float(
        retriever.target.sum()
    ) * model.output_pixel_area() == pytest.approx(
        model.incident_power(), rel=1e-5
    )


def test_positions_beyond_the_addressable_field_are_refused():
    beyond = SpotArray([[200 * FOCAL_PITCH, 0.0]])
    with pytest.raises(ValueError, match="beyond the field the SLM addresses"):
        SpotArrayPhaseRetriever(_model(), beyond, SPOT_RADIUS)

    retriever = SpotArrayPhaseRetriever(
        _model(), SpotArray(POSITIONS), SPOT_RADIUS
    )
    with pytest.raises(ValueError, match="beyond the field the SLM addresses"):
        retriever.spot_array = beyond


def test_the_start_is_seeded_or_given():
    def start(**options):
        model = _model()
        SpotArrayPhaseRetriever(
            model, SpotArray(POSITIONS), SPOT_RADIUS, **options
        )
        return model.virtual_slm.get_phase().detach()

    assert torch.equal(start(), start())
    assert not torch.equal(start(), start(seed=1))
    given = start(seed=2)
    assert torch.equal(start(init_slm_phase=given), given)


def test_the_retriever_repeats_the_lab_recipe():
    """hologradpy-square's compute_spot_array builds its CG hologram from a
    linear superposition with random phases, then a target of Gaussian spots
    that holds the incident power, read with LossAbsoluteIntensityMSE. The
    retriever gives the same target and the same hologram, to the last bit.
    """
    spot_array = SpotArray(POSITIONS, WEIGHTS)
    lab_model = _model()
    start = LinearSuperpositionPhaseRetriever(
        lab_model, spot_array, target_phases="random", seed=3
    ).retrieve_phase(verbose=False)
    x, y = lab_model.focal_plane_positions(
        *lab_model.fourier_lens.get_spatial_grid_output()
    )
    target = sum(
        float(weight)
        * gaussian_beam_intensity(x, y, SPOT_RADIUS, None, *position)
        for position, weight in zip(POSITIONS, WEIGHTS)
    )
    target = target * (
        1.0
        * lab_model.incident_power()
        / lab_model.output_pixel_area()
        / target.sum()
    )
    lab = PixelwisePhaseRetriever(lab_model, target, init_slm_phase=start)
    lab.set_loss_factory(LossAbsoluteIntensityMSE)

    model = _model()
    retriever = SpotArrayPhaseRetriever(model, spot_array, SPOT_RADIUS, seed=3)

    assert torch.equal(retriever.target, lab.target)
    assert torch.equal(model.virtual_slm.levels, lab_model.virtual_slm.levels)
    phase = retriever.retrieve(5, verbose=False).phase
    np.testing.assert_array_equal(phase, lab.retrieve(5, verbose=False).phase)
