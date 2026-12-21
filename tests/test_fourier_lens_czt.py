"""Tests for ``FourierLensCZT`` -- the exact chirp-z Fourier lens with
learnable scale / shift / angle.

The key claims are: it is the *exact* DFT at identity parameters (so it matches
a plain FFT, unlike the interpolating NUFFT lens), its ``adjoint`` is the
conjugate transpose of ``forward``, and gradients flow to all three affine
parameters (including ``angle`` starting from 0, via the differentiable shear
rotation).
"""

from __future__ import annotations

import pytest
import torch

import hologradpy.fourier_transforms.czt as chirp_z_module
from hologradpy.geometry import PartialAffineTransform
from hologradpy.optics.complex_amplitude import ComplexAmplitude
from hologradpy.optics.modules.propagators import FourierLensCZT
from hologradpy.optics.modules.propagators.fourier_lens_czt import (
    padded_resolution_for_rotation,
)
from hologradpy.fourier_transforms import (
    fft_2d,
    fft_shear,
    windowed_fft_shear,
)
from hologradpy.roi import ROI


pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

FOCAL_LENGTH = 0.1
PIXEL_IN = (10e-6, 12e-6)
RESOLUTION = (12, 16)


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


def _identity_pixel_out():
    """The output pixel size for which the base magnification is exactly 1,
    i.e. the chirp-z window equals the full FFT grid.
    """
    return (
        800e-9 * FOCAL_LENGTH / (PIXEL_IN[0] * RESOLUTION[0]),
        800e-9 * FOCAL_LENGTH / (PIXEL_IN[1] * RESOLUTION[1]),
    )


def test_czt_lens_is_exact_at_identity_parameters() -> None:
    field = make_field(RESOLUTION, 1, seed=0)
    lens = FourierLensCZT(
        FOCAL_LENGTH, RESOLUTION, _identity_pixel_out(), power_normalized=False
    )
    out = lens(field)._data
    reference = fft_2d(field._data, norm="backward", fft_shift=True)
    assert float((out - reference).abs().max() / reference.abs().max()) < 1e-4


def test_czt_lens_power_normalized_conserves_power() -> None:
    """With power_normalized the (du*dv)/(lambda*f) prefactor makes the exact
    chirp-z conserve optical power: at magnification 1 over the full focal
    plane, focal power == input power (Parseval).
    """
    field = make_field(RESOLUTION, 1, seed=0)
    lens = FourierLensCZT(
        FOCAL_LENGTH,
        RESOLUTION,
        _identity_pixel_out(),
        learnable=False,
        power_normalized=True,
    )
    out = lens(field)
    torch.testing.assert_close(out.power(), field.power(), rtol=1e-3, atol=0.0)


def test_czt_lens_adjoint_is_conjugate_transpose() -> None:
    lens = FourierLensCZT(
        FOCAL_LENGTH,
        RESOLUTION,
        (5e-6, 8e-6),
        shift=(1.0, 2.0),
        angle=8.0,
        learnable=False,
    )
    x = make_field((2, *RESOLUTION), 2, seed=0)
    lens(x)  # lazily initialize

    y = make_field((2, *RESOLUTION), 2, seed=1, pixel_size=(5e-6, 8e-6))
    forward_x = lens(x)._data
    adjoint_y = lens.adjoint(y)._data

    lhs = torch.sum(forward_x.conj() * y._data)
    rhs = torch.sum(x._data.conj() * adjoint_y)
    torch.testing.assert_close(lhs, rhs, rtol=1e-3, atol=1e-3)


def test_czt_lens_parameters_are_learnable() -> None:
    field = make_field((2, *RESOLUTION), 2, seed=2)
    lens = FourierLensCZT(FOCAL_LENGTH, RESOLUTION, (5e-6, 8e-6))

    # as_tensor(), not _data: the field returned by a resampling module keeps
    # its autograd graph on the wrapper and its inner tensor is detached.
    lens(field).as_tensor().abs().pow(2).sum().backward()

    # angle starts at 0 but still receives a gradient (differentiable shear).
    for name in ("scale_factor", "shift", "angle"):
        grad = getattr(lens.focal_plane_partial_affine, name).grad
        assert grad is not None
        assert torch.isfinite(grad).all()
        assert float(grad.abs().sum()) > 0.0


def test_czt_lens_static_has_no_grad_parameters() -> None:
    lens = FourierLensCZT(
        FOCAL_LENGTH, RESOLUTION, (5e-6, 8e-6), learnable=False
    )
    lens(make_field((2, *RESOLUTION), 2, seed=3))
    assert lens.focal_plane_partial_affine.scale_factor.requires_grad is False
    assert lens.focal_plane_partial_affine.shift.requires_grad is False
    assert lens.focal_plane_partial_affine.angle.requires_grad is False


def test_a_frozen_partial_affine_runs_the_lens_of_a_fixed_one(
    monkeypatch,
) -> None:
    """A fitter of other parameters freezes the partial affine
    (``set_gradient_requirements``). The lens then runs as one built with
    ``learnable=False``, with no shear at an angle of zero.
    """
    shears = []

    def counted_shear(*args):
        shears.append(args)
        return fft_shear(*args)

    def counted_windowed_shear(*args):
        shears.append(args)
        return windowed_fft_shear(*args)

    monkeypatch.setattr(chirp_z_module, "fft_shear", counted_shear)
    monkeypatch.setattr(
        chirp_z_module, "windowed_fft_shear", counted_windowed_shear
    )
    field = make_field(RESOLUTION, 1, seed=3)
    frozen = FourierLensCZT(FOCAL_LENGTH, RESOLUTION, (5e-6, 8e-6))
    frozen.focal_plane_partial_affine.requires_grad_(False)
    fixed = FourierLensCZT(
        FOCAL_LENGTH, RESOLUTION, (5e-6, 8e-6), learnable=False
    )

    assert torch.equal(frozen(field).as_tensor(), fixed(field).as_tensor())
    assert shears == []


def _count_chirp_z_builds(monkeypatch) -> list[tuple]:
    """Record the arguments of every chirp-z transform the lens builds."""
    built_transforms = []
    build = FourierLensCZT._chirp_z

    def counted_build(self, *args):
        built_transforms.append(args)
        return build(self, *args)

    monkeypatch.setattr(FourierLensCZT, "_chirp_z", counted_build)
    return built_transforms


@pytest.mark.parametrize(
    ("learnable", "passes_that_build"), [(False, 1), (True, 3)]
)
def test_a_partial_affine_without_a_gradient_builds_the_transforms_once(
    monkeypatch, learnable: bool, passes_that_build: int
) -> None:
    """While the partial affine takes no gradient, the lens holds the chirp-z
    of each wavelength over two forward passes and an adjoint. A learnable
    partial affine builds them on every pass.
    """
    built_transforms = _count_chirp_z_builds(monkeypatch)
    field = make_field((2, *RESOLUTION), 2, seed=7)
    lens = FourierLensCZT(
        FOCAL_LENGTH, RESOLUTION, (5e-6, 8e-6), angle=8.0, learnable=learnable
    )

    focal_field = lens(field)
    lens(field)
    lens.adjoint(focal_field)

    assert (
        len(built_transforms)
        == passes_that_build * field.number_of_wavelengths
    )


def _output_read_afresh(
    lens: FourierLensCZT, field: ComplexAmplitude
) -> torch.Tensor:
    """The output of ``lens`` with the partial affine read on this pass, as for
    a partial affine that takes a gradient.
    """
    partial_affine = lens.focal_plane_partial_affine
    partial_affine.requires_grad_(True)
    with torch.no_grad():
        output = lens(field).as_tensor()
    partial_affine.requires_grad_(False)
    return output


def _set_partial_affine(lens: FourierLensCZT) -> None:
    lens.focal_plane_partial_affine.set(
        PartialAffineTransform.from_components(
            scale=1.1, angle_deg=-5.0, shift=(1.5, -0.5), center=(8.0, 6.0)
        )
    )


def _turn_in_place(lens: FourierLensCZT) -> None:
    with torch.no_grad():
        lens.focal_plane_partial_affine.angle.add_(1.0)


def _shift_in_place(lens: FourierLensCZT) -> None:
    with torch.no_grad():
        lens.focal_plane_partial_affine.shift.sub_(0.5)


def _load_angle(lens: FourierLensCZT) -> None:
    state = lens.state_dict()
    state["focal_plane_partial_affine.angle"] = torch.tensor(11.0)
    lens.load_state_dict(state)


LENS_WRITES = {
    "set": _set_partial_affine,
    "reset": lambda lens: lens.focal_plane_partial_affine.reset(),
    "angle in place": _turn_in_place,
    "shift in place": _shift_in_place,
    "load_state_dict": _load_angle,
    "to float64": lambda lens: lens.to(torch.float64),
    "output_roi": lambda lens: setattr(lens, "output_roi", ROI(2, 3, 6, 8)),
    "focal_length": lambda lens: setattr(lens, "focal_length", 0.2),
    "power_normalized": lambda lens: setattr(lens, "power_normalized", False),
}


@pytest.mark.parametrize("write", LENS_WRITES.values(), ids=LENS_WRITES.keys())
def test_a_write_to_the_lens_builds_the_transforms_again(
    monkeypatch, write
) -> None:
    """A write to the partial affine, the output rectangle, the focal length or
    the power normalization builds the transforms on the next pass. Its output
    equals the output of a lens that reads the partial affine on every pass.
    """
    built_transforms = _count_chirp_z_builds(monkeypatch)
    field = make_field((2, *RESOLUTION), 2, seed=7)
    lens = FourierLensCZT(
        FOCAL_LENGTH,
        RESOLUTION,
        (5e-6, 8e-6),
        shift=(1.0, 2.0),
        angle=8.0,
        learnable=False,
    )
    lens(field)
    built_transforms.clear()

    write(lens)
    focal_field = lens(field).as_tensor()

    assert len(built_transforms) == field.number_of_wavelengths
    assert torch.equal(focal_field, _output_read_afresh(lens, field))


def test_an_angle_replaced_for_one_call_leaves_the_lens_as_it_was() -> None:
    """The model fits replace parameters for one call
    (``torch.func.functional_call``). The call runs the lens at the replaced
    angle, and the next pass runs it at its own angle again.
    """
    field = make_field((2, *RESOLUTION), 2, seed=7)
    settings = dict(shift=(1.0, 2.0), learnable=False)
    lens = FourierLensCZT(
        FOCAL_LENGTH, RESOLUTION, (5e-6, 8e-6), angle=8.0, **settings
    )
    built_at_replaced_angle = FourierLensCZT(
        FOCAL_LENGTH, RESOLUTION, (5e-6, 8e-6), angle=9.0, **settings
    )
    at_own_angle = lens(field).as_tensor()

    replaced = torch.func.functional_call(
        lens, {"focal_plane_partial_affine.angle": torch.tensor(9.0)}, (field,)
    )

    assert torch.equal(
        replaced.as_tensor(), built_at_replaced_angle(field).as_tensor()
    )
    assert torch.equal(lens(field).as_tensor(), at_own_angle)


def test_czt_lens_preserves_batch_rank_and_geometry() -> None:
    field = make_field((3, 2, *RESOLUTION), 2, seed=4)
    lens = FourierLensCZT(
        FOCAL_LENGTH,
        (10, 14),
        (5e-6, 8e-6),
        shift=(1.5, -2.0),
        angle=12.0,
    )
    out = lens(field)
    assert out._data.shape == (3, 2, 10, 14)
    assert out.resolution == (10, 14)
    assert out.number_of_wavelengths == 2
    assert torch.isfinite(out._data).all()


def test_padding_leaves_the_focal_plane_alone() -> None:
    """Padding exists to give the rotation room, not to change the optics. The
    focal sampling only stays put because the base magnification and the
    chirp-z step both carry the input resolution, so this is the assertion that
    catches taking one of them from the unpadded frame and the other from the
    padded one. It would also catch an off-center pad, which shows up as a tilt
    across the focal plane.
    """
    field = make_field(RESOLUTION, 1, seed=3)
    settings = dict(
        focal_length=FOCAL_LENGTH,
        resolution_out=RESOLUTION,
        pixel_size_out=_identity_pixel_out(),
    )

    plain = FourierLensCZT(**settings)(field).as_tensor()
    padded = FourierLensCZT(**settings, padded_resolution=(28, 32))(
        field
    ).as_tensor()

    assert padded.shape == plain.shape
    # Loose only because the field is complex64 and the padded transform is
    # larger, so it accumulates more round-off. The same tolerance the
    # exactness test above uses.
    assert float((padded - plain).abs().max() / plain.abs().max()) < 1e-4


def _power_reaching_the_focal_plane(
    field, resolution, padded_resolution, angle
):
    """Input power that survives the lens, by Parseval.

    The output window is the full FFT grid of whatever the chirp-z transforms,
    so the focal sum is exactly the input power that made it through the
    rotation.
    """
    lens = FourierLensCZT(
        FOCAL_LENGTH,
        resolution,
        (
            800e-9 * FOCAL_LENGTH / (PIXEL_IN[0] * resolution[0]),
            800e-9 * FOCAL_LENGTH / (PIXEL_IN[1] * resolution[1]),
        ),
        angle=angle,
        power_normalized=False,
        padded_resolution=padded_resolution,
    )
    transformed = lens(field).as_tensor().abs().pow(2).sum()
    return float(transformed) / (resolution[0] * resolution[1])


def _smooth_field_filling_the_frame():
    """A beam that is still bright at the corners, but without the hard
    pixel-to-pixel edges of a random field. The band-limited shear leaks a
    little of a sharp edge past the frame however much room it is given, and
    that leakage would otherwise be confused with the geometric clipping this
    is about.
    """
    rows, columns = torch.meshgrid(
        torch.arange(RESOLUTION[0], dtype=torch.float32),
        torch.arange(RESOLUTION[1], dtype=torch.float32),
        indexing="ij",
    )
    y = (rows - (RESOLUTION[0] - 1) / 2) / RESOLUTION[0]
    x = (columns - (RESOLUTION[1] - 1) / 2) / RESOLUTION[1]
    return ComplexAmplitude(
        torch.exp(-(x**2 + y**2) / 0.5).to(torch.complex64),
        torch.tensor(800e-9),
        PIXEL_IN,
    )


def test_padding_keeps_the_corners_a_rotation_would_otherwise_clip() -> None:
    """The reason the padding exists, and the reason it is the default.

    The shear crops back to the frame it is given, so a field that fills its
    frame loses its corners, which is unphysical: rotating the camera does not
    vignette the SLM. The only way to get that back now is to ask for it, by
    pinning the frame to the input.
    """
    angle = 8.0
    field = _smooth_field_filling_the_frame()
    power = float(field.as_tensor().abs().pow(2).sum())
    padded = padded_resolution_for_rotation(RESOLUTION, angle)

    # padded_resolution=RESOLUTION pins the frame to the input, which is what
    # the lens used to do by default and what loses the corners.
    clipped = (
        _power_reaching_the_focal_plane(field, RESOLUTION, RESOLUTION, angle)
        / power
    )
    kept = (
        _power_reaching_the_focal_plane(field, padded, padded, angle) / power
    )
    by_default = (
        _power_reaching_the_focal_plane(field, padded, None, angle) / power
    )

    assert clipped < 0.99
    assert kept > 0.999
    # Asking for nothing gives the same as asking for the right frame.
    assert by_default == pytest.approx(kept, abs=1e-6)


def test_padding_smaller_than_the_field_is_refused() -> None:
    """Silently cropping the field would look like a badly converged
    calibration rather than a configuration error.
    """
    field = make_field(RESOLUTION, 1, seed=5)
    lens = FourierLensCZT(
        FOCAL_LENGTH,
        RESOLUTION,
        _identity_pixel_out(),
        padded_resolution=(8, 8),
    )

    with pytest.raises(ValueError, match="smaller than the input"):
        lens(field)


def _set_angle(lens: FourierLensCZT, angle: float) -> None:
    """Set the angle of the partial affine, as a calibration does."""
    with torch.no_grad():
        lens.focal_plane_partial_affine.angle.fill_(angle)


def test_an_angle_raised_after_the_first_pass_keeps_the_corners() -> None:
    """A calibration sets the angle after the lens has run. The padding grows
    to hold it, so the lens matches a lens built at that angle, which keeps the
    corners (test_padding_keeps_the_corners_a_rotation_would_otherwise_clip).
    """
    angle = 8.0
    field = _smooth_field_filling_the_frame()
    raised = FourierLensCZT(FOCAL_LENGTH, RESOLUTION, _identity_pixel_out())
    raised(field)
    _set_angle(raised, angle)
    built_at_angle = FourierLensCZT(
        FOCAL_LENGTH, RESOLUTION, _identity_pixel_out(), angle=angle
    )

    torch.testing.assert_close(
        raised(field).as_tensor(), built_at_angle(field).as_tensor()
    )


def test_an_angle_that_falls_back_keeps_the_grown_padding() -> None:
    field = _smooth_field_filling_the_frame()
    lens = FourierLensCZT(FOCAL_LENGTH, RESOLUTION, _identity_pixel_out())
    lens(field)
    for angle in (20.0, 5.0):
        _set_angle(lens, angle)
        lens(field)

    assert lens._padded_resolution == padded_resolution_for_rotation(
        RESOLUTION, 20.0
    )


@pytest.mark.parametrize("angle", [65.0, -100.0, 250.0])
def test_an_angle_the_rotation_cannot_hold_is_refused(angle: float) -> None:
    """The error of the rotation rises steeply beyond 60 degrees from 0 or 180
    degrees. Both directions refuse such an angle, and so does a lens with an
    explicit padding.
    """
    field = make_field(RESOLUTION, 1, seed=6)
    lens = FourierLensCZT(FOCAL_LENGTH, RESOLUTION, _identity_pixel_out())
    focal_field = lens(field)
    _set_angle(lens, angle)
    pinned = FourierLensCZT(
        FOCAL_LENGTH,
        RESOLUTION,
        _identity_pixel_out(),
        angle=angle,
        padded_resolution=(28, 32),
    )

    with pytest.raises(ValueError, match="60 degrees"):
        lens(field)
    with pytest.raises(ValueError, match="60 degrees"):
        lens.adjoint(focal_field)
    with pytest.raises(ValueError, match="60 degrees"):
        pinned(field)


def _centred_crop(
    image: torch.Tensor, window: tuple[int, int]
) -> torch.Tensor:
    """The part of a full focal plane a centred chirp-z window covers.

    The lens centres its window with the ``resolution // 2`` convention it uses
    throughout, so the crop starts half a window short of the full plane's
    centre.
    """
    starts = [
        full // 2 - side // 2 for full, side in zip(image.shape[-2:], window)
    ]
    return image[
        starts[0] : starts[0] + window[0], starts[1] : starts[1] + window[1]
    ]


def test_a_partial_window_reports_the_power_that_falls_in_it() -> None:
    """The claim the absolute-reference costs rest on.

    The ``(du*dv)/(lambda*f)`` prefactor is built from the input grid alone, so
    a window covering part of the focal plane returns the power in *that part*
    rather than a renormalised copy of the whole plane. Without this, a
    retrieval measured on a chirp-z window could not tell that it had thrown
    light outside the window.
    """
    field = make_field(RESOLUTION, 1, seed=0)
    window = (6, 8)
    settings = dict(learnable=False, power_normalized=True)

    full = FourierLensCZT(
        FOCAL_LENGTH, RESOLUTION, _identity_pixel_out(), **settings
    )(field)
    partial = FourierLensCZT(
        FOCAL_LENGTH, window, _identity_pixel_out(), **settings
    )(field)

    # The fields first: this pins where the window landed, which is what turns
    # the power assertion below into a statement about the prefactor rather
    # than about window placement.
    cropped = _centred_crop(full._data.squeeze(), window)
    assert float((cropped - partial._data.squeeze()).abs().max()) < 1e-5

    pixel_area = _identity_pixel_out()[0] * _identity_pixel_out()[1]
    assert float(partial.power()) == pytest.approx(
        float((cropped.abs() ** 2).sum()) * pixel_area, rel=1e-5
    )

    # The window really is partial, and the full plane still satisfies
    # Parseval, so the chain input -> full -> window is closed here in one
    # place.
    assert float(partial.power()) < float(full.power())
    assert float(full.power()) == pytest.approx(float(field.power()), rel=1e-3)


def test_the_reported_power_does_not_scale_with_the_sample_count() -> None:
    """Refining the grid over one extent must not change the power reported for
    it.

    If the prefactor secretly carried ``resolution_out`` or ``pixel_size_out``,
    halving the pitch and doubling the count would move the answer by a factor
    rather than by a rounding error. It converges instead, since the sum is
    approaching a fixed integral.

    Note the identity pitch is *not* fine enough to compare against directly:
    it samples the focal field at its Nyquist rate, and ``|E|**2`` has twice
    that bandwidth. The comparison is therefore between two already-resolved
    grids.
    """
    field = make_field(RESOLUTION, 1, seed=0)
    pixel_out = _identity_pixel_out()
    settings = dict(learnable=False, power_normalized=True)

    def window_power(divisor: int) -> float:
        lens = FourierLensCZT(
            FOCAL_LENGTH,
            (6 * divisor, 8 * divisor),
            (pixel_out[0] / divisor, pixel_out[1] / divisor),
            **settings,
        )
        return float(lens(field).power())

    fine = window_power(2)
    finer = window_power(4)

    assert finer == pytest.approx(fine, rel=5e-3)
