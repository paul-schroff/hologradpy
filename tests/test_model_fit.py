"""The cost of the Levenberg-Marquardt fit of a :class:`ModelFitter`."""

from __future__ import annotations

import pytest
import torch

from hologradpy.calibration.model_fit import ModelFitter
from hologradpy.datasets import HologramFrames
from hologradpy.optics.complex_amplitude import ComplexAmplitude, FieldGeometry
from hologradpy.optics.modules.slm_fields import PixelwiseSLMField
from hologradpy.optics.modules.virtual_slms import VirtualSLM
from hologradpy.optics.systems import SLMCZT
from hologradpy.profiles.amplitude import gaussian_beam_intensity

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

SLM_RESOLUTION = (32, 32)
CAMERA_RESOLUTION = (20, 26)
NUMBER_OF_HOLOGRAMS = 5


def _model() -> SLMCZT:
    """A chirp-z model with a Gaussian beam, run once so its field has
    parameters.
    """
    geometry = FieldGeometry(
        resolution=SLM_RESOLUTION,
        pixel_size=torch.tensor([12.5e-6, 12.5e-6]),
        wavelength=torch.tensor(0.63e-6),
    )
    x, y = geometry.get_spatial_grid()
    beam = ComplexAmplitude.from_geometry(
        geometry,
        data=gaussian_beam_intensity(x, y, beam_radius_major=1.5e-4).sqrt()
        + 0j,
    )
    model = SLMCZT(
        input_geometry=geometry,
        virtual_slm=VirtualSLM(full_scale_cycles=1.0),
        slm_field=PixelwiseSLMField(beam),
        focal_length=0.1,
        camera_resolution=CAMERA_RESOLUTION,
        camera_pixel_size=(30e-6, 30e-6),
    )
    model()
    return model


def test_the_cost_compares_the_root_intensities_over_the_region() -> None:
    """The cost is half the sum of squares of ``sqrt(I_model) - sqrt(I_frame)``
    at the pixels of an elliptical region, with each intensity scaled to mean 1
    over the region. The frames carry no band, so the noise floor is zero.
    """
    model = _model()
    generator = torch.Generator().manual_seed(0)
    rows, columns = torch.meshgrid(
        torch.arange(20.0), torch.arange(26.0), indexing="ij"
    )
    region = ((rows - 9.5) / 8.0) ** 2 + ((columns - 12.0) / 10.0) ** 2 <= 1.0
    frames = HologramFrames(region, bitdepth=8)
    for _ in range(NUMBER_OF_HOLOGRAMS):
        frames.append(
            torch.randint(
                0, 256, SLM_RESOLUTION, generator=generator, dtype=torch.uint8
            ),
            torch.rand(CAMERA_RESOLUTION, generator=generator),
        )
    fitter = ModelFitter(
        model, frames, parameters=model.slm_field.parameters()
    )

    (cost,) = fitter.fit_levenberg_marquardt(
        steps=0, chunk_size=2, verbose=False
    )

    with torch.no_grad():
        predicted = (
            fitter.predicted_fields(frames.levels).abs()[:, region] ** 2
        )
    measured = frames.frames.clamp(min=0.0)[:, region]
    pixel_count = int(region.sum())
    predicted = predicted / predicted.sum(dim=-1, keepdim=True) * pixel_count
    measured = measured / measured.sum(dim=-1, keepdim=True) * pixel_count
    residual = (predicted.sqrt() - measured.sqrt()).double()
    assert cost == pytest.approx(0.5 * float((residual**2).sum()), rel=1e-5)
