"""Open the beam profiler on a simulated camera.

``python -m hologradpy.beam_profiler`` opens
:func:`~hologradpy.beam_profiler.window.profile_beam` on a simulated bench. It
needs no hardware.
"""

from __future__ import annotations

import math

import torch

from ..hardware import SimulatedCameraTorch, SimulatedSLMTorch
from ..optics.complex_amplitude import ComplexAmplitude, FieldGeometry
from ..optics.modules.slm_fields import PixelwiseSLMField
from ..optics.systems import SLMCZT
from ..profiles.amplitude import gaussian_beam_intensity
from ..profiles.phase import linear_phase
from .window import profile_beam


def _simulated_camera() -> SimulatedCameraTorch:
    """Return the simulated bench's camera, with the grating shown on the
    SLM.
    """
    wavelength = 1.039e-6
    focal_length = 0.1
    geometry = FieldGeometry(
        resolution=(256, 256),
        pixel_size=torch.tensor([12.5e-6, 12.5e-6]),
        wavelength=torch.tensor(wavelength),
    )
    slm = SimulatedSLMTorch(input_geometry=geometry, bitdepth=8)
    x, y = geometry.get_spatial_grid()
    amplitude = gaussian_beam_intensity(x, y, beam_radius_major=0.8e-3).sqrt()
    beam = ComplexAmplitude.from_geometry(
        geometry, amplitude.to(torch.complex64), power=3e-10
    )
    model = SLMCZT(
        input_geometry=geometry,
        virtual_slm=slm.virtual_slm,
        camera_resolution=(300, 400),
        camera_pixel_size=(3.45e-6, 3.45e-6),
        focal_length=focal_length,
        slm_field=PixelwiseSLMField(beam),
        pointing_focal_shift_std=2e-6,
    )
    camera = SimulatedCameraTorch(
        model, name="Simulated camera", bitdepth=10, gain_bounds=(0.0, 24.0)
    )
    camera.set_exposure(1e-3)
    grating = linear_phase(
        x,
        y,
        -200e-6,
        150e-6,
        tilt_units="metres",
        wavenumber=2 * math.pi / wavelength,
        focal_length=focal_length,
    )
    slm.set_phase(grating)
    return camera


if __name__ == "__main__":
    profile_beam(_simulated_camera())
