"""Contract tests for OpticalSystem implementations (SLM / Fourier-lens
models).

An OpticalSystem is a named, ordered chain of OpticsModules. Called with no
input it runs from its built-in uniform field and returns a ComplexAmplitude in
the final plane. These tests cover the chain contract (forward, output
geometry, named/ordered layer access) and the checkpoint **save/load**
round-trip via ``get_checkpoint_spec`` / ``from_checkpoint_spec``.
"""

from __future__ import annotations

import pytest
import torch

from hologradpy.optics.complex_amplitude import (
    ComplexAmplitude,
    FieldGeometry,
)
from hologradpy.optics.systems import (
    SLMFFT,
    SLMFFTAffine,
    SLMNUFFT,
    SLMCZT,
)
from hologradpy.optics.modules.propagators import PartialAffineFourierLens
from hologradpy.optics.modules.slm_fields import PSFSLMField, PixelwiseSLMField
from hologradpy.optics.modules.virtual_slms.abstract import VirtualSLM
from hologradpy.profiles.phase import linear_phase
from hologradpy.roi import ROI
from hologradpy.utils import as_image

from .registry import nufft_case

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

SLM_RESOLUTION = (32, 32)
PADDED_RESOLUTION = (64, 64)
CAMERA_RESOLUTION = (24, 24)
CAMERA_PIXEL_SIZE = (20e-6, 20e-6)


def _input_geometry() -> FieldGeometry:
    return FieldGeometry(
        wavelength=torch.tensor([800e-9]),
        pixel_size=torch.tensor([[10e-6, 10e-6]]),
        resolution=SLM_RESOLUTION,
    )


def _constant_field() -> ComplexAmplitude:
    geometry = _input_geometry()
    data = torch.ones(SLM_RESOLUTION, dtype=torch.complex64)
    return ComplexAmplitude(data, geometry.wavelength, geometry.pixel_size)


def _slm_field() -> PixelwiseSLMField:
    return PixelwiseSLMField(_constant_field())


def _make_slm_fft(pointing_focal_shift_std=None) -> SLMFFT:
    return SLMFFT(
        input_geometry=_input_geometry(),
        virtual_slm=VirtualSLM(full_scale_cycles=1.0),
        slm_field=_slm_field(),
        focal_length=0.1,
        padded_resolution=PADDED_RESOLUTION,
        pointing_focal_shift_std=pointing_focal_shift_std,
    )


def _make_slm_fft_affine(pointing_focal_shift_std=None) -> SLMFFTAffine:
    return SLMFFTAffine(
        input_geometry=_input_geometry(),
        virtual_slm=VirtualSLM(full_scale_cycles=1.0),
        camera_resolution=CAMERA_RESOLUTION,
        camera_pixel_size=CAMERA_PIXEL_SIZE,
        focal_length=0.1,
        slm_field=_slm_field(),
        padded_resolution=PADDED_RESOLUTION,
        pointing_focal_shift_std=pointing_focal_shift_std,
    )


def _make_slm_nufft(pointing_focal_shift_std=None) -> SLMNUFFT:
    return SLMNUFFT(
        input_geometry=_input_geometry(),
        virtual_slm=VirtualSLM(full_scale_cycles=1.0),
        camera_resolution=CAMERA_RESOLUTION,
        camera_pixel_size=CAMERA_PIXEL_SIZE,
        focal_length=0.1,
        slm_field=_slm_field(),
        camera_angle=5.0,
        camera_shift=(1.0, 2.0),
        pointing_focal_shift_std=pointing_focal_shift_std,
    )


def _make_slm_czt(pointing_focal_shift_std=None) -> SLMCZT:
    return SLMCZT(
        input_geometry=_input_geometry(),
        virtual_slm=VirtualSLM(full_scale_cycles=1.0),
        camera_resolution=CAMERA_RESOLUTION,
        camera_pixel_size=CAMERA_PIXEL_SIZE,
        focal_length=0.1,
        slm_field=_slm_field(),
        camera_angle=5.0,
        camera_shift=(1.0, 2.0),
        pointing_focal_shift_std=pointing_focal_shift_std,
    )


SYSTEM_FACTORIES = {
    "SLMFFT": _make_slm_fft,
    "SLMFFTAffine": _make_slm_fft_affine,
    "SLMNUFFT": _make_slm_nufft,
    "SLMCZT": _make_slm_czt,
}
SYSTEM_IDS = list(SYSTEM_FACTORIES)
# For the tests that run a system. SLMNUFFT runs only with pytorch-finufft.
RUN_IDS = [nufft_case(name) for name in SYSTEM_IDS]


@pytest.mark.parametrize("name", RUN_IDS)
def test_forward_returns_complex_amplitude(name: str) -> None:
    output = SYSTEM_FACTORIES[name]()()
    assert isinstance(output, ComplexAmplitude)


@pytest.mark.parametrize("name", RUN_IDS)
def test_output_matches_final_module_geometry(name: str) -> None:
    """The system's output plane is the output plane of its last module."""
    model = SYSTEM_FACTORIES[name]()
    output = model()
    final_module = model[-1]

    assert output.resolution == tuple(final_module.resolution_out)
    torch.testing.assert_close(
        output.pixel_size.reshape(-1)[:2],
        final_module.pixel_size_out.reshape(-1)[:2],
    )


@pytest.mark.parametrize("name", SYSTEM_IDS)
def test_layers_named_and_ordered(name: str) -> None:
    model = SYSTEM_FACTORIES[name]()
    layers = model.layers()

    assert len(model) == len(layers)
    # The SLM plane runs beam, then grid, then displayed phase. The beam and
    # the phase are both diagonal multiplies and commute, and this order lets
    # the SLM stage work on a grid finer than the one the beam is measured on.
    assert list(layers)[:3] == ["slm_field", "grid_adapter", "virtual_slm"]
    assert model[0] is layers["slm_field"]
    assert model["virtual_slm"] is layers["virtual_slm"]
    assert isinstance(model.get(VirtualSLM), VirtualSLM)


@pytest.mark.parametrize("name", RUN_IDS)
def test_forward_repeatable(name: str) -> None:
    model = SYSTEM_FACTORIES[name]()
    torch.testing.assert_close(model()._data, model()._data)


def test_device_and_init_field_track_the_system() -> None:
    model = _make_slm_czt()
    assert isinstance(model.device, torch.device)
    # The no-input field lives on the system's device and is cached.
    assert model.init_field.device == model.device
    assert model.init_field is model.init_field
    assert isinstance(model(), ComplexAmplitude)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_to_cuda_moves_device_and_init_field() -> None:
    model = _make_slm_czt().to("cuda")
    assert model.device.type == "cuda"
    assert model.init_field.device.type == "cuda"
    assert model().device.type == "cuda"  # no-input forward on the moved model
    assert model.input_geometry.pixel_size.device.type == "cuda"
    assert model.input_geometry.wavelength.device.type == "cuda"


def test_the_input_geometry_follows_a_cast() -> None:
    """The geometry is a plain attribute, so the system casts it with its
    modules.
    """
    model = _make_slm_czt().to(torch.float64)
    assert model.input_geometry.pixel_size.dtype == torch.float64
    assert model.input_geometry.wavelength.dtype == torch.float64
    assert model.input_geometry.resolution == SLM_RESOLUTION


def test_addressable_half_extent_reads_a_per_wavelength_pitch() -> None:
    """A geometry taken off a ComplexAmplitude carries one row of pitches per
    wavelength, and the extent is read from it just as it is from a bare pair.
    """
    model = _make_slm_fft()
    assert model.input_geometry.pixel_size.shape == (1, 2)

    half_extent = 800e-9 * 0.1 / (2 * 10e-6)
    assert model.addressable_half_extent() == pytest.approx(
        (half_extent, half_extent)
    )


def test_the_steering_phase_steps_by_the_displacement_per_pixel() -> None:
    """A spot moved by ``u`` in the focal plane takes a phase step of
    ``2 pi u p / (lambda f)`` per SLM pixel of pitch ``p``. The next row lies
    one pitch towards -y, so the step along the rows is minus the y step.
    """
    model = _make_slm_fft()
    tilt = (100e-6, -50e-6)

    phase = model.steering_phase(tilt)

    step_x, step_y = (2 * torch.pi * u * 10e-6 / (800e-9 * 0.1) for u in tilt)
    assert tuple(phase.shape) == SLM_RESOLUTION
    torch.testing.assert_close(
        phase.diff(dim=-1),
        torch.full_like(phase[:, 1:], step_x),
        rtol=1e-4,
        atol=0,
    )
    torch.testing.assert_close(
        phase.diff(dim=-2),
        torch.full_like(phase[1:, :], -step_y),
        rtol=1e-4,
        atol=0,
    )


def test_layer_name_collisions_are_rejected_clearly() -> None:
    from hologradpy.optics.modules.hardware_models import (
        PointingInstability,
    )

    model = _make_slm_czt()
    # A name already used by a layer.
    with pytest.raises(ValueError, match="already exists"):
        model.add("virtual_slm", PointingInstability(1e-4))
    # A name that would shadow a reserved nn.Module attribute.
    with pytest.raises(ValueError, match="reserved attribute"):
        model.add("forward", PointingInstability(1e-4))


def test_insert_after_places_module_in_chain() -> None:
    from hologradpy.optics.modules.hardware_models import (
        PointingInstability,
    )

    model = _make_slm_czt()
    model.insert_after(PixelwiseSLMField, "jitter", PointingInstability(1e-4))
    order = list(model.layers())
    assert order[order.index("slm_field") + 1] == "jitter"
    assert model["jitter"] is model.get(PointingInstability)
    assert isinstance(model(), ComplexAmplitude)  # forward still runs


@pytest.mark.parametrize("name", RUN_IDS)
def test_pointing_instability_inserted_after_static_field(name: str) -> None:
    """Each SLM model builds a PointingInstability from
    pointing_focal_shift_std (using its own focal_length) and inserts it right
    after its PixelwiseSLMField stage (whatever that layer happens to be
    named).
    """
    from hologradpy.optics.modules.hardware_models import (
        PointingInstability,
    )

    # Factories all use focal_length=0.1, so tilt_std = focal_shift_std / 0.1.
    model = SYSTEM_FACTORIES[name](pointing_focal_shift_std=2e-6)

    assert model.has(PointingInstability)
    order = list(model.layers())
    static_name = next(
        n for n in order if isinstance(model[n], PixelwiseSLMField)
    )
    assert order[order.index(static_name) + 1] == "pointing_instability"
    assert model.get(PointingInstability).tilt_std == (2e-6 / 0.1, 2e-6 / 0.1)
    assert isinstance(model(), ComplexAmplitude)  # forward still runs


@pytest.mark.parametrize("name", RUN_IDS)
def test_checkpoint_spec_reconstructs_system(name: str) -> None:
    """get_checkpoint_spec -> from_checkpoint_spec yields an equivalent system
    (in-memory, no file).
    """
    model = SYSTEM_FACTORIES[name]()
    expected = model()._data.clone()

    rebuilt = type(model).from_checkpoint_spec(model.get_checkpoint_spec())

    torch.testing.assert_close(rebuilt()._data, expected)


@pytest.mark.parametrize("name", RUN_IDS)
def test_checkpoint_save_load_round_trip(name: str, tmp_path) -> None:
    """save() then load() reproduces the same output and parameters."""
    model = SYSTEM_FACTORIES[name]()
    expected = model()._data.clone()

    path = str(tmp_path / f"{name}.pt")
    model.save(path)
    restored = type(model).load(path)

    torch.testing.assert_close(restored()._data, expected)

    original_params = dict(model.named_parameters())
    restored_params = dict(restored.named_parameters())
    assert original_params.keys() == restored_params.keys()
    for key in original_params:
        torch.testing.assert_close(restored_params[key], original_params[key])


@pytest.mark.parametrize("name", RUN_IDS)
def test_load_rejects_wrong_class(name: str, tmp_path) -> None:
    """A checkpoint saved from one system can't be loaded by another."""
    model = SYSTEM_FACTORIES[name]()
    path = str(tmp_path / f"{name}.pt")
    model.save(path)

    other = SLMFFTAffine if name == "SLMFFT" else SLMFFT
    with pytest.raises(ValueError, match="saved from"):
        other.load(path)


def test_checkpoint_preserves_pointing_instability(tmp_path) -> None:
    """A model built with pointing (and a seed) round-trips through save/load:
    the PointingInstability and its seed survive, and params match.
    """
    from hologradpy.optics.modules.hardware_models import (
        PointingInstability,
    )

    model = SLMCZT(
        input_geometry=_input_geometry(),
        virtual_slm=VirtualSLM(full_scale_cycles=1.0),
        camera_resolution=CAMERA_RESOLUTION,
        camera_pixel_size=CAMERA_PIXEL_SIZE,
        focal_length=0.1,
        slm_field=_slm_field(),
        camera_angle=5.0,
        camera_shift=(1.0, 2.0),
        pointing_focal_shift_std=2e-6,
        pointing_seed=7,
    )
    assert model.has(PointingInstability)
    _ = model()  # lazily create parameters
    expected_params = {k: v.clone() for k, v in model.named_parameters()}

    path = str(tmp_path / "czt_pointing.pt")
    model.save(path)
    restored = SLMCZT.load(path)

    assert restored.has(PointingInstability)
    # The seed survived (a plain int in the spec).
    assert restored.get(PointingInstability).seed == 7
    restored_params = dict(restored.named_parameters())
    assert restored_params.keys() == expected_params.keys()
    for key in expected_params:
        torch.testing.assert_close(restored_params[key], expected_params[key])


def test_a_plain_dict_checkpoint_loads(tmp_path) -> None:
    """The older plain-dict checkpoint format loads as a checkpoint object
    does.
    """
    model = _make_slm_czt()
    expected = model().intensity.detach().clone()

    dict_path = str(tmp_path / "dict.pt")
    torch.save(
        {
            "class_name": type(model).__name__,
            "spec": model.get_checkpoint_spec(),
            "state_dict": model.state_dict(),
        },
        dict_path,
    )
    restored = type(model).load(dict_path)

    torch.testing.assert_close(restored().intensity, expected)


def _slm_czt_at(camera_angle: float) -> SLMCZT:
    """An SLMCZT whose uniform SLM field fills its frame, seeded at
    ``camera_angle``.
    """
    return SLMCZT(
        input_geometry=_input_geometry(),
        virtual_slm=VirtualSLM(full_scale_cycles=1.0),
        camera_resolution=CAMERA_RESOLUTION,
        camera_pixel_size=CAMERA_PIXEL_SIZE,
        focal_length=0.1,
        slm_field=_slm_field(),
        camera_angle=camera_angle,
    )


def test_a_czt_model_reloaded_after_a_calibration_keeps_the_corners(
    tmp_path,
) -> None:
    """Loading replays the constructor at the seed angle, then loads the
    calibrated angle. The reloaded model pads for the calibrated angle, so it
    matches a model built at that angle and keeps the corners of its uniform
    SLM field.
    """
    angle = 30.0
    model = _slm_czt_at(0.0)
    model()
    with torch.no_grad():
        model.focal_plane_partial_affine.angle.fill_(angle)
    path = str(tmp_path / "calibrated.pt")
    model.save(path)

    reloaded = SLMCZT.load(path)

    expected = _slm_czt_at(angle)().intensity.detach()
    torch.testing.assert_close(
        reloaded().intensity.detach(),
        expected,
        rtol=1e-5,
        atol=1e-5 * float(expected.max()),
    )


def test_a_swapped_layer_survives_save_and_load(tmp_path) -> None:
    """A PSF calibration replaces the SLM-plane field after construction. A
    layer replaced in this way is saved and rebuilt as the replacement.
    """
    model = _make_slm_czt()
    model()
    model.slm_field = PSFSLMField(
        focal_length=0.1, psf_extent=7 * CAMERA_PIXEL_SIZE[0]
    )
    expected = model().intensity.detach().clone()

    path = str(tmp_path / "swapped.pt")
    model.save(path)
    restored = SLMCZT.load(path)

    assert isinstance(restored.slm_field, PSFSLMField)
    torch.testing.assert_close(restored().intensity, expected)


def _czt_window(
    camera_shift: tuple[float, float], camera_angle: float = 0.0
) -> SLMCZT:
    """An SLMCZT with the focal plane moved by ``camera_shift`` and turned by
    ``camera_angle`` on the camera, run once.
    """
    model = SLMCZT(
        input_geometry=_input_geometry(),
        virtual_slm=VirtualSLM(full_scale_cycles=1.0),
        camera_resolution=CAMERA_RESOLUTION,
        camera_pixel_size=CAMERA_PIXEL_SIZE,
        focal_length=0.1,
        slm_field=_slm_field(),
        camera_shift=camera_shift,
        camera_angle=camera_angle,
    )
    with torch.no_grad():
        model()
    return model


def test_the_output_is_the_focal_field_where_the_window_shows_it() -> None:
    """On a window moved off the zeroth order and zoomed, the output field at a
    pixel is the focal field at the pixel's focal-plane position.
    """
    model = _czt_window((-60e-6, 40e-6))
    generator = torch.Generator().manual_seed(0)
    phase = 2 * torch.pi * torch.rand(SLM_RESOLUTION, generator=generator)
    with torch.no_grad():
        model.focal_plane_partial_affine.scale_factor.fill_(1.25)
        model.virtual_slm.set_phase(phase)
        output = as_image(model()).to(torch.complex128)
        x, y = model.fourier_lens.get_spatial_grid_output()
        focal_x, focal_y = model.focal_plane_positions(x.double(), y.double())
    pixels = [(3, 4), (12, 12), (20, 7)]
    positions = [
        (float(focal_x[pixel]), float(focal_y[pixel])) for pixel in pixels
    ]

    field = model.focal_field(positions)

    expected = torch.stack([output[pixel] for pixel in pixels])
    torch.testing.assert_close(
        field, expected, rtol=1e-4, atol=1e-4 * float(expected.abs().max())
    )


@pytest.mark.parametrize("camera_angle", [0.0, 8.0])
def test_a_spot_lands_on_the_pixel_nearest_its_focal_plane_position(
    camera_angle: float,
) -> None:
    """A grating steers the light 85 um right and 47 um down from the zeroth
    order. The window is moved and turned. Its brightest pixel is the one whose
    focal-plane position is nearest that point.
    """
    model = _czt_window((-60e-6, 40e-6), camera_angle)
    x, y = model.virtual_slm.get_slm_grid()
    phase = linear_phase(
        x, y, 85e-6, -47e-6, wavenumber=2 * torch.pi / 800e-9, focal_length=0.1
    )
    with torch.no_grad():
        model.virtual_slm.set_phase(phase)
        intensity = as_image(model().intensity)
        grid_x, grid_y = model.fourier_lens.get_spatial_grid_output()
        focal_x, focal_y = model.focal_plane_positions(grid_x, grid_y)

    distance = (focal_x - 85e-6) ** 2 + (focal_y + 47e-6) ** 2
    assert int(intensity.argmax()) == int(distance.argmin())


@pytest.mark.parametrize("name", RUN_IDS)
def test_a_restricted_output_is_the_crop_of_the_whole_plane(name: str) -> None:
    """The chirp-z and the NUFFT lenses compute the rectangle themselves, and
    every other model crops to it. The model reports the rectangle as its
    ``output_roi`` inside the block. The whole plane comes back when the block
    ends, also after an exception.

    The chirp-z model is turned and shifted by tens of um, so its window
    samples the spectrum near the zeroth order. The float32 frequencies of the
    transform hold their precision there.
    """
    if name == "SLMCZT":
        system = SLMCZT(
            input_geometry=_input_geometry(),
            virtual_slm=VirtualSLM(full_scale_cycles=1.0),
            camera_resolution=CAMERA_RESOLUTION,
            camera_pixel_size=CAMERA_PIXEL_SIZE,
            focal_length=0.1,
            slm_field=_slm_field(),
            camera_angle=5.0,
            camera_shift=(20e-6, -30e-6),
        )
    else:
        system = SYSTEM_FACTORIES[name]()
    roi = ROI(4, 6, 10, 12)
    with torch.no_grad():
        whole = system().as_tensor()
        with system.restrict_output_to(roi):
            window = system().as_tensor()
            reported_roi = system.output_roi
            lens_roi = getattr(system[-1], "output_roi", None)
        with pytest.raises(RuntimeError), system.restrict_output_to(roi):
            raise RuntimeError
        after = system().as_tensor()

    reference = roi.crop(whole)
    assert reported_roi == roi
    if isinstance(system[-1], PartialAffineFourierLens):
        assert lens_roi == roi
    assert system.output_roi is None
    assert tuple(window.shape[-2:]) == (10, 12)
    assert (
        float((window - reference).abs().max() / reference.abs().max()) < 1e-3
    )
    assert torch.equal(after, whole)
