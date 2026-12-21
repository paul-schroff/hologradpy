"""The record format: what survives being written, moved and reopened.

Records are the archival half of what this library writes. A saved calibration
outlives the code that wrote it, so the format identifies a type by a versioned
tag URI rather than by an import path, and the tests that matter here are the
ones about drift: a class that moves, a field that is added, removed or
renamed, a file from an older version.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
from dataclasses import dataclass, replace
from datetime import datetime

import numpy as np
import pytest
import torch

from hologradpy.calibration.camera_mapping import (
    CameraMapping,
    CameraMappingVisualizationData,
    FocalSpotFit,
)
from hologradpy.hardware.slm import SLMData
from hologradpy.optics.complex_amplitude import ComplexAmplitude
from hologradpy.phase_levels import LinearResponse, LookupResponse
from hologradpy.profiles.gaussian import Gaussian, GaussianBeam
from hologradpy.roi import ROI
from hologradpy.serialization import (
    NAMESPACE,
    RECORD_TYPES,
    ComplexAmplitudeConverter,
    RecordConverter,
    SaveableRecord,
    record_type,
    registered_as,
)


@record_type("test_shapes")
@dataclass
class Shapes(SaveableRecord):
    """The shapes that make a record awkward, rather than the easy ones."""

    when: datetime
    size: tuple[int, int]
    mask: np.ndarray
    field_: ComplexAmplitude
    tensor: torch.Tensor
    roi: ROI
    nested: list[dict]
    notes: str = "unset"


def _field() -> ComplexAmplitude:
    return ComplexAmplitude(
        torch.linspace(0, 1, 16).reshape(4, 4) + 0j,
        wavelength=torch.tensor(1.039e-6),
        pixel_size=torch.tensor([12.5e-6, 12.5e-6]),
        power=1e-3,
    )


def _shapes() -> Shapes:
    return Shapes(
        when=datetime(2026, 8, 16, 9, 30, 15, 123456),
        size=(900, 1440),
        mask=np.eye(6, dtype=bool),
        field_=_field(),
        tensor=torch.arange(12.0).reshape(3, 4),
        roi=ROI(10, 20, 30, 40),
        nested=[{"camera_image": "a.npy"}, {"phase_pattern": "b.npy"}],
    )


def _mapping() -> CameraMapping:
    return CameraMapping(
        timestamp=datetime.now(),
        name="test",
        transform=np.eye(3),
        detected_points=[(1.0, 2.0), (3.0, 4.0)],
        calculated_points=[(1.0, 2.0), (3.0, 4.0)],
        spot_fit=FocalSpotFit(waist=2.5),
    )


# --- The round trip ----------------------------------------------------------


def test_the_awkward_shapes_survive(tmp_path) -> None:
    path = tmp_path / "shapes.asdf"
    original = _shapes()
    original.save(path)
    reloaded = Shapes.load(path)

    assert reloaded.when == original.when
    # A tuple, not the list YAML would otherwise hand back.
    assert reloaded.size == (900, 1440)
    assert isinstance(reloaded.size, tuple)
    assert reloaded.mask.dtype == np.bool_
    assert np.array_equal(reloaded.mask, original.mask)
    assert torch.equal(reloaded.tensor, original.tensor)
    assert reloaded.roi == original.roi
    assert reloaded.nested == original.nested
    assert reloaded.notes == "unset"


def test_saving_creates_a_missing_folder(tmp_path) -> None:
    path = tmp_path / "new" / "folder" / "shapes.asdf"

    _shapes().save(path)

    assert Shapes.load(path).size == (900, 1440)


def test_a_field_survives(tmp_path) -> None:
    """ComplexAmplitude cannot be rebuilt from its state, so it has a
    converter.
    """
    path = tmp_path / "field.asdf"
    original = _shapes()
    original.save(path)
    reloaded = Shapes.load(path)

    assert isinstance(reloaded.field_, ComplexAmplitude)
    assert torch.equal(
        reloaded.field_.as_tensor(), original.field_.as_tensor()
    )
    assert torch.allclose(
        reloaded.field_.wavelength, original.field_.wavelength
    )
    assert torch.allclose(
        reloaded.field_.pixel_size, original.field_.pixel_size
    )
    # Power is the integral of the intensity, so the data carries it.
    assert torch.allclose(reloaded.field_.power(), original.field_.power())


def test_a_real_record_survives(tmp_path) -> None:
    """A nested one: the mapping holds a CameraData, which holds an ROI."""
    path = tmp_path / "mapping.asdf"
    mapping = _mapping()
    mapping.save(path)
    reloaded = CameraMapping.load(path)

    assert np.array_equal(reloaded.transform, mapping.transform)
    assert reloaded.detected_points == mapping.detected_points
    assert reloaded.affine.rotation_degrees == pytest.approx(
        mapping.affine.rotation_degrees
    )


def test_the_yaml_half_is_readable(tmp_path) -> None:
    """The point of the format: a header a human can read without this
    library.
    """
    path = tmp_path / "shapes.asdf"
    _shapes().save(path)
    header = path.read_bytes()[:2000].decode("latin-1")

    assert header.startswith("#ASDF")
    assert "asdf://hologradpy.org/tags/test_shapes-1.0.0" in header
    assert "asdf://hologradpy.org/tags/roi-1.0.0" in header


def test_loading_the_wrong_class_raises(tmp_path) -> None:
    path = tmp_path / "shapes.asdf"
    _shapes().save(path)
    with pytest.raises(TypeError, match="not a CameraMapping"):
        CameraMapping.load(path)


def test_an_unregistered_dataclass_is_refused(tmp_path) -> None:
    """Caught when writing, so a missing registration cannot produce a file
    that will not read back.
    """

    @dataclass
    class Unregistered:
        x: int

    @record_type("test_holder")
    @dataclass
    class Holder(SaveableRecord):
        payload: object

    with pytest.raises(Exception):
        Holder(Unregistered(1)).save(tmp_path / "bad.asdf")


def test_registering_a_plain_class_is_refused() -> None:
    """A record is written by walking its fields, so a class that has none
    registers happily and then fails at the first save, a long way from the
    registration.
    """
    with pytest.raises(TypeError, match="not a dataclass"):

        @record_type("test_plain")
        class Plain(SaveableRecord):
            pass


def test_a_snapshot_carrying_arrays_compares_and_hashes() -> None:
    """A device snapshot ends up in a dict or a set, and an array field answers
    neither question: == returns an array and hash() refuses. The array fields
    are therefore excluded from both, so two snapshots of the same device are
    equal.
    """
    response = LinearResponse(bitdepth=8, full_scale_cycles=1.0)
    correction = np.linspace(0, 1, 16).reshape(4, 4)

    def snapshot() -> SLMData:
        return SLMData(
            name="panel",
            resolution=(4, 4),
            pixel_size=(1e-5, 1e-5),
            wavelength=1.039e-6,
            settle_time=0.0,
            phase_response=response,
            phase_correction=correction.copy(),
        )

    assert snapshot() == snapshot()
    assert len({snapshot(), snapshot()}) == 1


def _slm_record(phase_response: LinearResponse | LookupResponse) -> SLMData:
    return SLMData(
        name="slm",
        resolution=(4, 4),
        pixel_size=(1e-5, 1e-5),
        wavelength=1.039e-6,
        settle_time=0.0,
        phase_response=phase_response,
    )


def test_a_measured_response_survives_a_save(tmp_path) -> None:
    path = tmp_path / "slm.asdf"
    original = _slm_record(
        LookupResponse.from_phase_delays(8, 2 * np.pi * np.arange(256) / 213)
    )
    original.save(path)
    reloaded = SLMData.load(path)

    phases = reloaded.phase_response.phases
    assert isinstance(phases, np.ndarray)
    assert np.array_equal(phases, original.phase_response.phases)
    assert not phases.flags.writeable


def test_which_way_the_delay_runs_survives_a_save(tmp_path) -> None:
    path = tmp_path / "slm.asdf"
    response = LinearResponse(
        bitdepth=8, full_scale_cycles=1.25, delay_rises_with_level=True
    )

    _slm_record(response).save(path)

    assert SLMData.load(path).phase_response == response


def test_a_response_saved_without_the_delay_direction_loads_as_false() -> None:
    """A file from before the field holds no value for it."""
    response = RecordConverter(RECORD_TYPES).from_yaml_tree(
        {"bitdepth": 8, "full_scale_cycles": 1.25},
        f"{NAMESPACE}/tags/linear_phase_response-1.0.0",
        None,
    )

    assert response == LinearResponse(bitdepth=8, full_scale_cycles=1.25)
    assert response.delay_rises_with_level is False


# --- Drift -------------------------------------------------------------------


def test_a_class_that_moved_still_loads(tmp_path) -> None:
    """The whole point. The tag on disk names the record, not the import path,
    so the class can move to another module between writing and reading.
    """
    path = tmp_path / "shapes.asdf"
    _shapes().save(path)

    @dataclass
    class MovedShapes(SaveableRecord):
        when: datetime
        size: tuple[int, int]
        mask: np.ndarray
        field_: ComplexAmplitude
        tensor: torch.Tensor
        roi: ROI
        nested: list[dict]
        notes: str = "unset"

    MovedShapes.RECORD_TYPE = "test_shapes"

    with registered_as("test_shapes", MovedShapes):
        reloaded = MovedShapes.load(path)

    assert isinstance(reloaded, MovedShapes)
    assert reloaded.size == (900, 1440)


def test_pickle_would_not_survive_that_move(tmp_path) -> None:
    """The negative control, in a separate interpreter so the class really is
    absent.

    This is what the format replaced: pickle stores the import path, so moving
    a class orphans every file that embedded it.
    """
    home = tmp_path / "old_home.py"
    home.write_text(
        textwrap.dedent(
            """
            from dataclasses import dataclass

            @dataclass
            class Payload:
                value: int
            """
        ),
        encoding="utf-8",
    )
    pickled = tmp_path / "payload.pkl"

    write = textwrap.dedent(
        f"""
        import pickle, sys
        sys.path.insert(0, {str(tmp_path)!r})
        from old_home import Payload
        with open({str(pickled)!r}, "wb") as file:
            pickle.dump(Payload(7), file)
        """
    )
    assert subprocess.run([sys.executable, "-c", write]).returncode == 0

    home.unlink()  # the class moves away
    read = textwrap.dedent(
        f"""
        import pickle, sys
        sys.path.insert(0, {str(tmp_path)!r})
        with open({str(pickled)!r}, "rb") as file:
            pickle.load(file)
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", read], capture_output=True, text=True
    )
    assert result.returncode != 0
    assert "No module named 'old_home'" in result.stderr


def test_an_added_field_defaults_and_a_removed_one_is_ignored(
    tmp_path,
) -> None:
    """Fields drift without a version bump as long as the change is additive
    with a default, or a removal.
    """
    path = tmp_path / "drift.asdf"

    @record_type("test_drift")
    @dataclass
    class Before(SaveableRecord):
        kept: int
        removed: str

    Before(kept=7, removed="gone").save(path)

    @dataclass
    class After(SaveableRecord):
        kept: int
        added: float = 1.5

    After.RECORD_TYPE = "test_drift"

    with registered_as("test_drift", After):
        reloaded = After.load(path)

    assert reloaded.kept == 7
    assert reloaded.added == 1.5
    assert not hasattr(reloaded, "removed")


def test_a_renamed_field_needs_a_migration(tmp_path) -> None:
    """A rename is not additive, so it takes a version bump and a _migrate, and
    the error names the fix when there is not one.
    """
    path = tmp_path / "renamed.asdf"

    @record_type("test_rename")
    @dataclass
    class Version1(SaveableRecord):
        old_name: str

    Version1(old_name="value").save(path)

    @dataclass
    class Unmigrated(SaveableRecord):
        new_name: str

    Unmigrated.RECORD_TYPE = "test_rename"
    Unmigrated.RECORD_VERSION = 2

    with registered_as("test_rename", Unmigrated):
        with pytest.raises(TypeError, match="new_name.*requires|requires"):
            Unmigrated.load(path)

    @dataclass
    class Migrated(SaveableRecord):
        new_name: str

        @classmethod
        def _migrate(cls, version: int, stored: dict) -> dict:
            if version < 2:
                stored["new_name"] = stored.pop("old_name")
            return stored

    Migrated.RECORD_TYPE = "test_rename"
    Migrated.RECORD_VERSION = 2

    with registered_as("test_rename", Migrated):
        assert Migrated.load(path).new_name == "value"


def test_a_mapping_saved_with_the_round_spot_fits_loads(tmp_path) -> None:
    """A focal spot fit once kept each spot's round-fit parameters and
    covariances. A mapping saved then loads with its waist, and without the
    fits.
    """
    path = tmp_path / "round_spot_fits.asdf"

    @dataclass(frozen=True)
    class RoundFocalSpotFit:
        waist: float
        waist_uncertainty: float | None = None
        parameters: list[np.ndarray] | None = None
        covariances: list[np.ndarray] | None = None

    RoundFocalSpotFit.RECORD_TYPE = "focal_spot_fit"
    RoundFocalSpotFit.RECORD_VERSION = 1
    spot_fit = RoundFocalSpotFit(
        2.5, 0.1, [np.array([2.5, 1.0, 2.0, 100.0, 0.0])], [np.eye(5)]
    )
    with registered_as("focal_spot_fit", RoundFocalSpotFit):
        replace(_mapping(), spot_fit=spot_fit).save(path)

    reloaded = CameraMapping.load(path)

    assert reloaded.spot_fit == FocalSpotFit(waist=2.5, waist_uncertainty=0.1)


def test_a_mapping_keeps_its_spot_fits(tmp_path) -> None:
    path = tmp_path / "spot_fits.asdf"
    gaussian = Gaussian((21, 21), (1.0, 1.0))
    beam = GaussianBeam(5.0, 3.0, 0.2, 0.3, 50.0, 1.0, 20.0)
    fit = gaussian.fit(gaussian.get_intensity(beam).numpy(), 4.0)
    spot_fit = FocalSpotFit(waist=fit.beam.mean_radius, fits=[fit])
    replace(_mapping(), spot_fit=spot_fit).save(path)

    reloaded = CameraMapping.load(path).spot_fit.fits[0]

    np.testing.assert_array_equal(reloaded.parameters, fit.parameters)
    np.testing.assert_array_equal(reloaded.covariance, fit.covariance)


def test_a_record_from_a_newer_version_says_so(tmp_path) -> None:
    path = tmp_path / "unknown.asdf"

    @record_type("test_transient")
    @dataclass
    class Transient(SaveableRecord):
        value: int

    Transient(1).save(path)
    del RECORD_TYPES["test_transient"]

    from hologradpy.serialization import install_extension

    install_extension()
    try:
        with pytest.raises(
            Exception, match="no class is registered|test_transient"
        ):
            Transient.load(path)
    finally:
        RECORD_TYPES["test_transient"] = Transient
        install_extension()


# --- Size --------------------------------------------------------------------


def test_a_mapping_leaves_its_frames_behind(tmp_path) -> None:
    """A mapping travels inside every dataset and every feedback run, and the
    frames it was fit from are about 10 MB on a megapixel camera.

    Every mapper puts them in visualization_data, so this holds whichever one
    produced the mapping rather than only for the coarse one.
    """
    mapping = _mapping()
    mapping.visualization_data = CameraMappingVisualizationData(
        camera_image=np.zeros((256, 256)),
        simulated_image=np.zeros((256, 256)),
    )

    lean = tmp_path / "lean.asdf"
    full = tmp_path / "full.asdf"
    mapping.lean().save(lean)
    mapping.save(full)

    assert CameraMapping.load(lean).visualization_data is None
    assert CameraMapping.load(full).visualization_data is not None
    # Two 256 x 256 float frames, so the difference is most of the file.
    assert lean.stat().st_size < 0.1 * full.stat().st_size
    # lean() must not consume the mapping it was called on.
    assert mapping.visualization_data is not None


# --- the field layout, across the version that changed it --------------------


def test_a_field_written_before_the_component_axis_still_loads() -> None:
    """Version 1 wrote ``(*batch, wavelength, H, W)``. Read under the current
    layout, the batch is taken for the components, so the axis is inserted on
    the way in.
    """
    node = {
        "data": np.zeros((3, 2, 4, 4), dtype=np.complex64),
        "wavelength": np.array([800e-9, 900e-9]),
        "pixel_size": np.array([[1e-5, 1e-5], [1e-5, 1e-5]]),
    }

    field = ComplexAmplitudeConverter().from_yaml_tree(
        node, f"{NAMESPACE}/tags/complex_amplitude-1.0.0", None
    )

    assert field.batch_shape == (3,)
    assert field.number_of_components == 1
    assert field.number_of_wavelengths == 2


def test_a_plane_written_before_the_component_axis_still_loads() -> None:
    """The unbatched forms were unambiguous, so they promote as any array
    does.
    """
    node = {
        "data": np.zeros((4, 4), dtype=np.complex64),
        "wavelength": np.array([800e-9]),
        "pixel_size": np.array([[1e-5, 1e-5]]),
    }

    field = ComplexAmplitudeConverter().from_yaml_tree(
        node, f"{NAMESPACE}/tags/complex_amplitude-1.0.0", None
    )

    assert field.shape == (1, 1, 4, 4)


def test_a_posed_field_keeps_its_plane(tmp_path) -> None:
    """A cross section is a field on a tilted plane, and losing the pose turns
    it back into a transverse one.
    """
    section = ComplexAmplitude(
        torch.zeros(1, 1, 4, 4, dtype=torch.complex64),
        wavelength=torch.tensor(800e-9),
        pixel_size=torch.tensor([1e-5, 1e-5]),
    ).with_geometry(
        origin=torch.tensor([0.0, 0.0, 2e-3]),
        rotation=torch.eye(3),
    )
    record = _shapes()
    record.field_ = section

    path = tmp_path / "posed.asdf"
    record.save(path)
    reloaded = Shapes.load(path)

    assert reloaded.field_.geometry.origin is not None
    torch.testing.assert_close(
        reloaded.field_.geometry.origin, section.geometry.origin
    )
    torch.testing.assert_close(
        reloaded.field_.geometry.rotation, section.geometry.rotation
    )


def test_a_field_vector_survives(tmp_path) -> None:
    record = _shapes()
    record.field_ = ComplexAmplitude(
        torch.ones(3, 1, 4, 4, dtype=torch.complex64),
        wavelength=torch.tensor(800e-9),
        pixel_size=torch.tensor([1e-5, 1e-5]),
    )

    path = tmp_path / "vector.asdf"
    record.save(path)
    reloaded = Shapes.load(path)

    assert reloaded.field_.number_of_components == 3
    assert reloaded.field_.shape == (3, 1, 4, 4)
