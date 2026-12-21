"""ZernikeSLM-specific behavior.

ZernikeSLM is covered by the shared ND contract suite via the module registry;
this module adds tests for what makes it distinct: it learns per-wavelength
Zernike *coefficients* (not a per-pixel phase), reconstructs a per-wavelength
phase, and feeds gradients back to those coefficients.
"""

from __future__ import annotations

import pytest
import torch

from hologradpy.hardware import SLM
from hologradpy.holography.phase_retrieval import ZernikePhaseRetriever
from hologradpy.optics.complex_amplitude import ComplexAmplitude, FieldGeometry
from hologradpy.optics.modules import PixelwiseSLMField
from hologradpy.optics.modules.virtual_slms.zernike_slm import ZernikeSLM
from hologradpy.optics.systems import SLMFFT

from .registry import ZERNIKE_RADIAL_ORDERS, make_field


pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

NUMBER_OF_COEFFICIENTS = (
    ZERNIKE_RADIAL_ORDERS * (ZERNIKE_RADIAL_ORDERS + 1) // 2
)


class _FakeSLM(SLM):
    """A native SLM, since ``from_slm`` coerces its argument with
    ``as_slm``.
    """

    resolution = (16, 16)
    # Square, because from_slm checks it. A Zernike basis is built on a unit
    # disk, and an anamorphic pitch makes it an ellipse.
    pixel_size = (10e-6, 10e-6)
    wavelength = 633e-9
    bitdepth = 8


def _field(shape, n_wavelengths):
    return make_field(shape, n_wavelengths)


def test_learns_coefficients_not_phase() -> None:
    """The learnable parameter is the Zernike coefficient tensor, shaped
    ``(n_wavelengths, n_coefficients)``, not a per-pixel phase param.
    """
    module = ZernikeSLM(
        full_scale_cycles=1.0, number_of_radial_orders=ZERNIKE_RADIAL_ORDERS
    )
    module(_field((2, 16, 16), 2))

    params = dict(module.named_parameters())
    assert "zernike_coefficients" in params
    assert params["zernike_coefficients"].shape == (2, NUMBER_OF_COEFFICIENTS)
    assert params["zernike_coefficients"].requires_grad
    # No inherited per-pixel phase parameter from VirtualSLM.
    assert "phase" not in params


def test_per_wavelength_coefficients_give_distinct_phases() -> None:
    coefficients = torch.stack(
        [
            torch.zeros(NUMBER_OF_COEFFICIENTS),
            torch.linspace(0.1, 1.0, NUMBER_OF_COEFFICIENTS),
        ]
    )
    module = ZernikeSLM(
        full_scale_cycles=1.0,
        number_of_radial_orders=ZERNIKE_RADIAL_ORDERS,
        initial_coefficients=coefficients,
    )
    module(_field((2, 16, 16), 2))

    phase = module.get_phase()
    assert phase.shape == (2, 16, 16)
    # First wavelength has zero coefficients -> zero phase; second does not.
    assert phase[0].abs().max() < 1e-6
    assert (phase[0] - phase[1]).abs().max() > 1e-3


def test_one_dimensional_coefficients_broadcast_across_wavelengths() -> None:
    coefficients = torch.linspace(0.1, 1.0, NUMBER_OF_COEFFICIENTS)
    module = ZernikeSLM(
        full_scale_cycles=1.0,
        number_of_radial_orders=ZERNIKE_RADIAL_ORDERS,
        initial_coefficients=coefficients,
    )
    module(_field((3, 16, 16), 3))

    assert module.zernike_coefficients.shape == (3, NUMBER_OF_COEFFICIENTS)
    # Broadcast means every wavelength starts from the same coefficients.
    torch.testing.assert_close(
        module.zernike_coefficients[0], module.zernike_coefficients[2]
    )


def test_gradient_flows_to_coefficients() -> None:
    module = ZernikeSLM(
        full_scale_cycles=1.0, number_of_radial_orders=ZERNIKE_RADIAL_ORDERS
    )
    output = module(_field((2, 16, 16), 2))

    # Loss must be computed on the ComplexAmplitude wrapper (not ._data) so the
    # autograd graph is preserved.
    loss = (output.abs() ** 2).sum()
    loss.backward()

    grad = module.zernike_coefficients.grad
    assert grad is not None
    assert grad.shape == (2, NUMBER_OF_COEFFICIENTS)
    assert torch.isfinite(grad).all()
    assert grad.abs().sum() > 0


def test_bad_coefficient_shape_raises() -> None:
    module = ZernikeSLM(
        full_scale_cycles=1.0,
        number_of_radial_orders=ZERNIKE_RADIAL_ORDERS,
        initial_coefficients=torch.zeros(NUMBER_OF_COEFFICIENTS + 5),
    )
    with pytest.raises(ValueError):
        module(_field((2, 16, 16), 2))


def test_from_slm_constructs() -> None:
    slm = _FakeSLM()
    module = ZernikeSLM.from_slm(
        slm, number_of_radial_orders=ZERNIKE_RADIAL_ORDERS
    )
    output = module(_field((16, 16), 1))
    assert output.shape == (1, 1, 16, 16)
    assert module.full_scale_cycles == slm.full_scale_cycles


def test_the_zernike_retriever_varies_the_coefficients() -> None:
    """The retriever finds the coefficients of a ZernikeSLM stage by name."""
    resolution = (32, 32)
    geometry = FieldGeometry(
        resolution=resolution,
        pixel_size=torch.tensor([[10e-6, 10e-6]], dtype=torch.float64),
        wavelength=torch.tensor([633e-9], dtype=torch.float64),
    )
    beam = ComplexAmplitude(
        torch.ones(resolution, dtype=torch.complex64),
        wavelength=geometry.wavelength,
        pixel_size=geometry.pixel_size,
    )
    model = SLMFFT(
        input_geometry=geometry,
        virtual_slm=ZernikeSLM(
            full_scale_cycles=1.0, number_of_radial_orders=3
        ),
        slm_field=PixelwiseSLMField(beam),
        focal_length=0.1,
        padded_resolution=(64, 64),
    )
    target = torch.zeros(model().resolution)
    target[20:24, 20:24] = 1.0
    retriever = ZernikePhaseRetriever(slm_camera_model=model, target=target)
    start = model.virtual_slm.zernike_coefficients.detach().clone()

    phase = retriever.retrieve_phase(number_of_iterations=2)

    assert phase.shape == (1, *resolution)
    assert not torch.equal(
        model.virtual_slm.zernike_coefficients.detach(), start
    )
