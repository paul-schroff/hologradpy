"""Tests for what each speckle-calibrator subclass changes about the fit.

How the SLM-plane field is parameterized decides three things: what starting
point it wants measured, what it costs to fit, and what is worth plotting
afterwards. Each is a method on a concrete calibrator, so each is asserted here
against the class rather than only through a full calibration, where a wrong
cost still produces a plausible result.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hologradpy.grids import odd_sample_count
from hologradpy.optics.modules.slm_fields import (
    PSFSLMField,
    PixelwiseSLMField,
)
from hologradpy.loss_functions import SumOfLosses
from hologradpy.calibration.speckle import SpeckleCalibrator
from hologradpy.calibration.wavefront.speckle_calibration import (
    PSFCalibratorVisualizer,
    PSFSpeckleCalibrator,
    PSFSpeckleVisualizationData,
    SpeckleCalibratorVisualizer,
    SpeckleVisualizationData,
    PixelwiseSpeckleCalibrator,
)

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

MASK = torch.ones((4, 4))


def _setup():
    from .test_speckle_calibrator import (
        FOCAL_LENGTH,
        _build_hardware,
        _synthetic_mapping,
    )

    slm, camera = _build_hardware()
    return slm, camera, _synthetic_mapping(), FOCAL_LENGTH


def _build_model(*args, **kwargs):
    from .test_speckle_calibrator import _build_model as build

    return build(*args, **kwargs)


def _psf_field(
    camera, focal_length, psf_extent: float = 3e-4, init_psf_kernel=None
):
    return PSFSLMField(
        focal_length=focal_length,
        psf_extent=psf_extent,
        init_psf_kernel=init_psf_kernel,
        init_psf_kernel_pixel_size=tuple(camera.pixel_size),
    )


def _pixelwise_calibrator(tmp_path):
    slm, camera, mapping, focal_length = _setup()
    return PixelwiseSpeckleCalibrator(
        slm=slm,
        camera=camera,
        camera_mapping=mapping,
        slm_camera_model=_build_model(slm, camera, focal_length),
        dataset_path=tmp_path / "dataset.asdf",
        number_of_random_patterns=2,
    )


def _psf_calibrator(tmp_path, slm_field=None):
    """A PSF calibrator. With no ``slm_field`` the calibrator builds its own,
    which is the normal path: a kernel cannot be sized until a mapping has
    fitted the spot.
    """
    slm, camera, mapping, focal_length = _setup()
    return PSFSpeckleCalibrator(
        slm=slm,
        camera=camera,
        camera_mapping=mapping,
        slm_camera_model=_build_model(
            slm, camera, focal_length, slm_field=slm_field
        ),
        dataset_path=tmp_path / "dataset.asdf",
        number_of_random_patterns=2,
    )


def _adam_settings(calibrator) -> dict:
    """The cost and the step size the calibrator's fit gives the Adam fit."""
    settings: dict = {}

    def adam(fitter, loss, learning_rate, *arguments):
        settings.update(loss=loss, learning_rate=learning_rate)
        return []

    calibrator._fit_by_adam = adam
    frames = SimpleNamespace(region=MASK > 0, dtype=MASK.dtype)
    calibrator._fit(SimpleNamespace(frames=frames), None, False)
    return settings


def test_the_base_calibrator_has_no_fit_of_its_own() -> None:
    """The neutral base has no cost of its own. Each parameterization supplies
    its fit, with whatever prior it needs.
    """
    assert "_fit" in SpeckleCalibrator.__abstractmethods__


def test_a_field_of_the_wrong_type_is_replaced(tmp_path, capsys) -> None:
    """The calibrator owns the field it fits, so a model carrying something
    else has it swapped rather than being refused. It says so, since a field
    the caller supplied is being discarded.
    """
    slm, camera, mapping, focal_length = _setup()

    calibrator = PSFSpeckleCalibrator(
        slm=slm,
        camera=camera,
        camera_mapping=mapping,
        slm_camera_model=_build_model(
            slm, camera, focal_length
        ),  # PixelwiseSLMField
        dataset_path=tmp_path / "dataset.asdf",
    )
    assert isinstance(calibrator.slm_camera_model.slm_field, PSFSLMField)
    assert "Replacing the model's PixelwiseSLMField" in capsys.readouterr().out

    # And the other way round.
    calibrator = PixelwiseSpeckleCalibrator(
        slm=slm,
        camera=camera,
        camera_mapping=mapping,
        slm_camera_model=_build_model(
            slm,
            camera,
            focal_length,
            slm_field=_psf_field(camera, focal_length),
        ),
        dataset_path=tmp_path / "dataset.asdf",
    )
    assert isinstance(calibrator.slm_camera_model.slm_field, PixelwiseSLMField)
    assert "Replacing the model's PSFSLMField" in capsys.readouterr().out


def test_a_pixelwise_field_asks_for_the_smoothness_prior(tmp_path) -> None:
    """Stored one value per SLM pixel, so it is unconstrained and needs a
    prior. One term per quantity, so each can be weighted and plotted on its
    own.
    """
    settings = _adam_settings(_pixelwise_calibrator(tmp_path))

    assert isinstance(settings["loss"], SumOfLosses)
    assert [type(term).__name__ for term in settings["loss"].terms] == [
        "MaskedIntensityMSE",
        "PhaseSmoothness",
        "AmplitudeSmoothness",
    ]
    assert settings["learning_rate"] == pytest.approx(1e-2)


def test_a_psf_field_is_fitted_by_levenberg_marquardt(tmp_path) -> None:
    """Its fit is the fitter's Levenberg-Marquardt fit with a translation per
    frame, with its own settings.
    """
    calls: list[dict] = []
    fitter = SimpleNamespace(
        fit_levenberg_marquardt=lambda **settings: (
            calls.append(settings) or [1.0]
        )
    )

    costs = _psf_calibrator(tmp_path)._fit(
        fitter, None, False, steps=2, chunk_size=4
    )

    assert costs == [1.0]
    assert calls == [
        dict(
            steps=2,
            chunk_size=4,
            subset_indices=None,
            fit_translations=True,
            verbose=False,
        )
    ]


def test_a_built_kernel_is_measured_from_the_camera(tmp_path) -> None:
    """A kernel built by the calibrator starts from the real focal spot, which
    carries the aberration actually present. The spot is captured on a crop of
    the kernel's extent and resampled onto the model's pixels at the mapping's
    output pitch.
    """
    from .test_speckle_calibrator import CAMERA_PIXEL_SIZE

    calibrator = _psf_calibrator(tmp_path)
    field = calibrator.slm_camera_model.slm_field
    spot = field.init_psf_kernel

    assert spot is not None
    side = odd_sample_count(
        10 * float(calibrator.camera_mapping.spot_fit.waist),
        CAMERA_PIXEL_SIZE[1],
    )
    assert tuple(spot.shape[-2:]) == (side, side)
    assert field.init_psf_kernel_pixel_size == pytest.approx(
        calibrator.camera_mapping.output_pixel_size
    )
    assert torch.isfinite(spot).all()
    assert float(spot.abs().max()) > 0.0


def test_a_supplied_psf_field_is_used_exactly_as_given(tmp_path) -> None:
    """Supplying one is how an already-fitted model is reused, so nothing about
    it is remeasured, including its starting kernel.
    """
    supplied = torch.full((5, 5), 0.25)
    slm_field = _psf_field(_setup()[1], 0.25, init_psf_kernel=supplied)
    calibrator = _psf_calibrator(tmp_path, slm_field=slm_field)

    assert calibrator.slm_camera_model.slm_field is slm_field
    assert torch.equal(slm_field.init_psf_kernel, supplied)


def test_a_pixelwise_calibrator_seeds_nothing(tmp_path) -> None:
    """Most parameterizations want no measured starting point, and the base
    hook must leave them untouched rather than fail.
    """
    calibrator = _pixelwise_calibrator(tmp_path)

    assert not hasattr(
        calibrator.slm_camera_model.slm_field, "init_psf_kernel"
    )
    assert calibrator._fit_visualization_extras() == {}


def test_the_psf_calibrator_records_its_kernel_for_the_visualizer(
    tmp_path,
) -> None:
    """The extra payload is the whole reason the two visualizers differ."""
    calibrator = _psf_calibrator(tmp_path)
    field = calibrator.slm_camera_model.slm_field

    extras = calibrator._fit_visualization_extras()
    assert set(extras) == {"psf_kernel", "psf_pixel_size"}
    assert extras["psf_kernel"].shape == field.psf_kernel_size
    assert extras["psf_pixel_size"] == field.psf_pixel_size
    assert calibrator.visualization_data_type is PSFSpeckleVisualizationData


def _visualization_payload(**extras):
    shared = dict(
        camera_image=np.random.default_rng(0).uniform(size=(48, 48)),
        roi_mask=np.ones((48, 48), dtype=bool),
        slm_pattern=np.zeros((48, 48)),
        measured_roi=np.random.default_rng(1).uniform(size=(12, 12)),
        predicted_roi=np.random.default_rng(2).uniform(size=(12, 12)),
        recovered_amplitude=np.ones((64, 64)),
        recovered_phase=np.zeros((64, 64)),
        loss_history=[1.0, 0.5, 0.25],
    )
    return shared | extras


def test_each_payload_returns_its_own_visualizer() -> None:
    """So a calibration reloaded from disk can be plotted without remembering
    how it was fitted.
    """
    static_data = SpeckleVisualizationData(**_visualization_payload())
    psf_data = PSFSpeckleVisualizationData(
        **_visualization_payload(psf_kernel=np.ones((7, 7), dtype=complex))
    )

    assert type(static_data.visualizer()) is SpeckleCalibratorVisualizer
    assert type(psf_data.visualizer()) is PSFCalibratorVisualizer


def test_the_psf_visualizer_adds_two_cells_to_the_shared_figure() -> None:
    """It extends the base rather than replacing it, so the shared diagnostics
    stay.
    """
    shared = _visualization_payload()
    static_data = SpeckleVisualizationData(**shared)
    psf_data = PSFSpeckleVisualizationData(
        **_visualization_payload(psf_kernel=np.ones((7, 7), dtype=complex))
    )

    base_panels = set(SpeckleCalibratorVisualizer(static_data).panels())
    psf_panels = set(PSFCalibratorVisualizer(psf_data).panels())

    assert base_panels < psf_panels
    assert psf_panels - base_panels == {"psf_amplitude", "psf_phase"}

    assert PSFCalibratorVisualizer(psf_data).render() is not None


def test_the_psf_visualizer_degrades_without_a_kernel() -> None:
    """The kernel field has to be defaulted, so rendering must not depend on
    it.
    """
    psf_data = PSFSpeckleVisualizationData(**_visualization_payload())
    assert psf_data.psf_kernel is None

    visualizer = PSFCalibratorVisualizer(psf_data)
    assert "psf_amplitude" not in visualizer.panels()
    assert visualizer.render() is not None
