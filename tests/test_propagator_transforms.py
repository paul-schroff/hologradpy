"""Behavior locks for the propagators after they were refactored to compose
the ``hologradpy.fourier_transforms`` transforms.

* ``FourierLensNUFFT`` -> ``NUFFTPartialAffine``: the focal field matches the
  exact chirp-z lens in orientation and in value, which catches a swapped axis
  or an x/y scale as well as the historical omega[0]<->omega[1] transpose.
* ``FourierLensFFT`` -> ``FastFourierTransform``: forward/adjoint equal the
  plain padded FFT / cropped IFFT.
* ``AngularSpectrumMethod``: the forward pass equals the padded orthonormal FFT
  multiplied by the analytic transfer function on the same frequency grid.
"""

from __future__ import annotations

import math

import pytest
import torch

from hologradpy.optics.complex_amplitude import ComplexAmplitude
from hologradpy.optics.modules.propagators import (
    FourierLensFFT,
    FourierLensNUFFT,
    FourierLensCZT,
    AngularSpectrumMethod,
)
from hologradpy.fourier_transforms import (
    fft_2d,
    ifft_2d,
)
from hologradpy.grids import get_frequency_grid, get_pixel_grid
from hologradpy.utils import to_canvas

from .registry import requires_nufft


pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

PIXEL_IN = (10e-6, 12e-6)
PIXEL_OUT = (5e-6, 8e-6)
H, W = 12, 16


def make_field(shape, n_wl, seed=0, pixel_size=PIXEL_IN):
    generator = torch.Generator().manual_seed(seed)
    data = (
        torch.rand(*shape, generator=generator)
        + 1j * torch.rand(*shape, generator=generator)
    ).to(torch.complex64)
    wavelength = (
        torch.tensor(800e-9)
        if n_wl == 1
        else torch.linspace(800e-9, 900e-9, n_wl)
    )
    return ComplexAmplitude(data, wavelength, pixel_size)


@requires_nufft
def test_fourier_lens_nufft_orientation_matches_czt() -> None:
    """The NUFFT lens shares the x/y orientation of the exact CZT lens and of a
    plain FFT, so an x-tilt deflects the focal spot along x. This is the
    regression guard for the historical omega[0] to omega[1] transpose. The two
    also agree to within the NUFFT's interpolation error.
    """
    resolution = (32, 32)
    pixel_in = (8e-6, 8e-6)
    # Output pixel = the natural focal pixel (magnification 1), so a tilt gives
    # a resolvable, in-FOV spot.
    pixel_out = (
        800e-9 * 0.1 / (pixel_in[0] * resolution[0]),
        800e-9 * 0.1 / (pixel_in[1] * resolution[1]),
    )
    rows, cols = torch.meshgrid(
        torch.arange(resolution[0]) - resolution[0] // 2,
        torch.arange(resolution[1]) - resolution[1] // 2,
        indexing="ij",
    )
    phase = 2 * math.pi * (0.31 * cols + 0.15 * rows)  # x-tilt > y-tilt
    field = ComplexAmplitude(
        torch.exp(1j * phase).to(torch.complex64),
        torch.tensor(800e-9),
        pixel_in,
    )

    nufft = (
        FourierLensNUFFT(0.1, resolution, pixel_out)(field)._data.abs().pow(2)
    )
    czt = (
        FourierLensCZT(0.1, resolution, pixel_out, learnable=False)(field)
        ._data.abs()
        .pow(2)
    )

    # The x-tilt deflects the spot more along x than y (not transposed).
    flat = int(nufft.argmax())
    delta_y = flat // resolution[1] - resolution[0] // 2
    delta_x = flat % resolution[1] - resolution[1] // 2
    assert abs(delta_x) > abs(delta_y)

    # The same orientation as the exact CZT, and close to it in value.
    normalized_nufft = nufft / nufft.max()
    normalized_czt = czt / czt.max()
    assert float((normalized_nufft - normalized_czt).abs().max()) < float(
        (normalized_nufft - normalized_czt.transpose(-1, -2)).abs().max()
    )
    assert float((normalized_nufft - normalized_czt).abs().mean()) < 5e-2


def test_fourier_lens_fft_forward_is_padded_fft() -> None:
    field = make_field((2, H, W), 2, seed=0)
    lens = FourierLensFFT(focal_length=0.1, power_normalized=False)
    out = lens(field)._data

    padded = to_canvas(field, lens.resolution_out)
    expected = fft_2d(padded._data)
    torch.testing.assert_close(out, expected)


def test_fourier_lens_fft_adjoint_is_scaled_cropped_ifft() -> None:
    """The adjoint is the conjugate transpose, so ``N`` times the cropped ifft.

    ``ifft`` carries a ``1 / N`` under ``norm="backward"``, and undoing that
    factor is what makes this the conjugate transpose.
    """
    lens = FourierLensFFT(focal_length=0.1, power_normalized=False)
    field = make_field((2, H, W), 2, seed=0)
    lens(field)  # lazily initialize

    spectrum = make_field((2, 2 * H, 2 * W), 2, seed=2, pixel_size=PIXEL_OUT)
    restored = lens.adjoint(spectrum)._data
    number_of_samples = (2 * H) * (2 * W)
    expected = number_of_samples * to_canvas(ifft_2d(spectrum), (H, W))._data
    torch.testing.assert_close(restored, expected)


def test_asm_forward_is_the_padded_fft_with_the_transfer_function() -> None:
    """The whole propagation, written out by hand on the padded frequency grid.

    The transfer function is built here from ``get_frequency_grid``, so a
    change to either the grid convention or the norm of the transform shows up
    as a difference.
    """
    distance = 1e-3
    field = make_field((2, H, W), 2, seed=0)
    propagator = AngularSpectrumMethod(propagation_distance=distance)
    out = propagator(field)._data

    padded_resolution = (2 * H, 2 * W)
    frequency_x, frequency_y = get_frequency_grid(
        padded_resolution, field.pixel_size[0].to(torch.float64), field.device
    )
    wavenumber = field.wavenumber.reshape(-1, 1, 1).to(torch.float64)
    argument = (
        wavenumber**2
        - frequency_x.unsqueeze(0) ** 2
        - frequency_y.unsqueeze(0) ** 2
    )
    transfer = torch.exp(1j * distance * torch.sqrt(argument + 0j)).to(
        field.dtype
    )

    padded = to_canvas(field, padded_resolution)
    spectrum = fft_2d(padded, norm="ortho")
    expected = to_canvas(
        ifft_2d(spectrum * transfer, norm="ortho"), (H, W)
    )._data

    torch.testing.assert_close(out, expected)


def test_asm_keeps_the_phase_of_a_long_propagation_in_float32() -> None:
    """Over 250 mm at 1039 nm the transfer phase reaches about 1.5e6 rad, which
    single precision resolves to about 0.1 rad. A field of many plane waves
    propagated in single precision matches the same field propagated in double
    precision. The single-precision field holds its wavelength in single
    precision, which shifts the carrier ``k z`` of every wave alike. The two
    fields are therefore compared up to a global phase.
    """
    resolution = (64, 64)
    pixel_size = (12.5e-6, 12.5e-6)
    generator = torch.Generator().manual_seed(0)
    data = torch.exp(
        2j
        * math.pi
        * torch.rand(resolution, generator=generator, dtype=torch.float64)
    )
    single = ComplexAmplitude(data.to(torch.complex64), 1039e-9, pixel_size)
    double = ComplexAmplitude(
        data,
        torch.tensor(1039e-9, dtype=torch.float64),
        torch.tensor(pixel_size, dtype=torch.float64),
    )

    propagated_single = AngularSpectrumMethod(0.25)(single)._data
    propagated_double = AngularSpectrumMethod(0.25)(double)._data

    assert propagated_double.dtype == torch.complex128
    widened = propagated_single.to(torch.complex128)
    global_phase = torch.angle((propagated_double.conj() * widened).sum())
    error = (
        (widened * torch.exp(-1j * global_phase) - propagated_double)
        .abs()
        .max()
    )
    assert float(error / propagated_double.abs().max()) < 1e-4


def _focal_spot_polar_angle(intensity: torch.Tensor) -> float:
    """Polar angle of the focal spot, in degrees about the frame center. The
    angle turns +x towards +y in the physical frame, as the camera angle does.
    """
    values = intensity.detach().to(torch.float64)
    x_grid, y_grid = get_pixel_grid(values.shape, dtype=torch.float64)
    peak = int(values.argmax())
    peak_x, peak_y = x_grid.flatten()[peak], y_grid.flatten()[peak]

    # Moments about the peak only, so sidelobes do not drag the centroid
    # inward.
    window = ((x_grid - peak_x).abs() <= 12) & ((y_grid - peak_y).abs() <= 12)
    local = values * window
    total = local.sum()
    centroid_y = float((local * y_grid).sum() / total)
    centroid_x = float((local * x_grid).sum() / total)
    return math.degrees(math.atan2(centroid_y, centroid_x))


def _tilted_beam(resolution, pixel_in, wavelength):
    """An apodized off-axis tilt, giving one clean focal spot away from
    center.
    """
    rows, cols = torch.meshgrid(
        torch.arange(resolution[0]) - resolution[0] // 2,
        torch.arange(resolution[1]) - resolution[1] // 2,
        indexing="ij",
    )
    tilt = 2 * math.pi * (0.18 * cols + 0.24 * rows)
    apodization = torch.exp(
        -(
            (rows.double() / (0.32 * resolution[0])) ** 2
            + (cols.double() / (0.32 * resolution[1])) ** 2
        )
    )
    return ComplexAmplitude(
        (apodization * torch.exp(1j * tilt.double())).to(torch.complex64),
        torch.tensor(wavelength),
        pixel_in,
    )


@requires_nufft
@pytest.mark.parametrize("angle", [5.0, 20.0, -30.0])
def test_camera_angle_turns_the_focal_plane_the_same_way_in_both_lenses(
    angle,
) -> None:
    """A positive camera angle means one rotation, whichever lens is used.

    Both lenses sample a window turned in one sense
    (:func:`~hologradpy.fourier_transforms.rotated_zoom_trajectory`). The
    orientation check above runs at an angle of zero, where the two agree
    regardless. This test therefore turns the window by non-zero angles.
    """
    resolution = (128, 128)
    pixel_in = (12.5e-6, 12.5e-6)
    wavelength = 630e-9
    focal_length = 0.25
    pixel_out = (
        wavelength * focal_length / (pixel_in[0] * resolution[0]),
        wavelength * focal_length / (pixel_in[1] * resolution[1]),
    )

    def spot(lens_factory, lens_angle):
        field = _tilted_beam(resolution, pixel_in, wavelength)
        output = lens_factory(lens_angle)(field)
        return _focal_spot_polar_angle(output._data.abs().pow(2).squeeze())

    czt = lambda a: FourierLensCZT(  # noqa: E731
        focal_length, resolution, pixel_out, angle=a, learnable=False
    )
    nufft = lambda a: FourierLensNUFFT(  # noqa: E731
        focal_length, resolution, pixel_out, angle=a
    )

    czt_turn = spot(czt, angle) - spot(czt, 0.0)
    nufft_turn = spot(nufft, angle) - spot(nufft, 0.0)

    # Same direction, and the same amount to within the NUFFT's interpolation
    # error.
    assert czt_turn * nufft_turn > 0, (
        "the lenses rotate opposite ways: CZT %+.3f deg, NUFFT %+.3f deg"
        % (czt_turn, nufft_turn)
    )
    assert abs(czt_turn - nufft_turn) < 0.5
    # And both follow the requested angle itself, at its own scale.
    assert abs(czt_turn - angle) < 0.75
    assert abs(nufft_turn - angle) < 0.75


def test_a_frame_the_same_size_is_left_alone() -> None:
    """Both propagators explicitly allow a padded resolution equal to the
    input, and the crop helper they used to share returned an empty tensor for
    it: the slice was ``[..., 0:-0]``. Nothing raised, so the shape simply
    vanished.
    """
    field = make_field((H, W), 1, seed=0)

    lens = FourierLensFFT(focal_length=0.1, padded_resolution=(H, W))
    out = lens(field)
    assert out.shape[-2:] == (H, W)
    assert lens.adjoint(out).shape[-2:] == (H, W)

    method = AngularSpectrumMethod(1e-3, padded_resolution=(H, W))
    assert method(field).shape[-2:] == (H, W)


def test_an_odd_size_difference_pads_to_what_was_asked_for() -> None:
    """The pad used to round down, so a one-pixel difference was a no-op: the
    lens reported a padded resolution it had not produced, and the output
    geometry it computed belonged to a frame that never existed.
    """
    field = make_field((H - 1, W - 1), 1, seed=0)

    lens = FourierLensFFT(focal_length=0.1, padded_resolution=(H, W))
    out = lens(field)
    assert out.shape[-2:] == (H, W) == tuple(lens.resolution_out)
