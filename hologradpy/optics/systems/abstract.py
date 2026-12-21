from __future__ import annotations
import copy
import math
import os
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, TypeVar

import torch
import torch.nn as nn
from numpy.typing import ArrayLike
from torch import Tensor

from ..modules.virtual_slms.abstract import VirtualSLMBase

from ..modules.abstract import OpticsModule
from ...fourier_optics import (
    addressable_half_extent,
    focal_field,
    intensity_nyquist_pixel_size,
)
from ...utils import as_image, as_resolution
from ..complex_amplitude import ComplexAmplitude, FieldGeometry, pixel_area
from ..modules.grid_adapter import GridAdapter
from ..modules.slm_fields import SLMField
from ..modules.hardware_models import PointingInstability
from ..modules.recording import RecordingMixin
from ..modules.learnable_partial_affine import LearnablePartialAffine
from ..modules.propagators.partial_affine_fourier_lens import (
    PartialAffineFourierLens,
)
from ...grids import get_spatial_grid
from ...profiles.phase import linear_phase

if TYPE_CHECKING:
    from typing_extensions import Self

    from ...calibration.camera_mapping.mapping import CameraMapping
    from ...roi import ROI
    from ..modules.propagators.fourier_lens_fft import FourierLensFFT


T = TypeVar("T", bound=nn.Module)


@dataclass(frozen=True)
class OpticalSystemCheckpoint:
    class_name: str
    spec: dict[str, object]
    state_dict: dict[str, object]


class OpticalSystem(nn.Module):
    """Sequential container for optical systems with named layers."""

    # Every subclass, by name.
    _subclasses: dict[str, type[OpticalSystem]] = {}
    # The buffer that tracks the device, registered in __init__.
    _device_probe: Tensor

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        OpticalSystem._subclasses[cls.__name__] = cls

    def __init__(
        self, input_geometry: FieldGeometry, **modules: OpticsModule
    ) -> None:
        super().__init__()
        self.input_geometry = input_geometry

        # A tiny non-persistent buffer tracks the module's device: it moves
        # with ``.to(device)`` via ``nn.Module._apply`` (a plain Tensor, so no
        # subclass-as-buffer edge cases) and stays out of ``state_dict``.
        self.register_buffer(
            "_device_probe",
            torch.empty(0, device=input_geometry.pixel_size.device),
            persistent=False,
        )
        # ``init_field`` is rebuilt lazily (see the property) and cached until
        # the device changes, so it stays correct after ``.to(device)`` without
        # being rebuilt on every forward.
        self._init_field_cache: ComplexAmplitude | None = None
        # The rectangle forward crops the output to. restrict_output_to sets it
        # when the last layer is not a PartialAffineFourierLens.
        self._cropped_output_roi: ROI | None = None

        self._order: list[str] = []

        for name, module in modules.items():
            self.add(name, module)

    @property
    def device(self) -> torch.device:
        """The device this system currently lives on (follows
        ``.to(device)``).
        """
        return self._device_probe.device

    def _apply(self, fn, *args, **kwargs) -> OpticalSystem:
        """Move or cast :attr:`input_geometry` with the modules on any
        ``.to()`` / ``.cuda()`` / dtype change.

        ``nn.Module`` moves only parameters and buffers, and the geometry is a
        plain attribute, so it is moved here. Anything built on it, such as the
        SLM-plane grid, then follows it to the new device.
        """
        system = super()._apply(fn, *args, **kwargs)
        geometry = self.input_geometry
        self.input_geometry = replace(
            geometry,
            wavelength=fn(geometry.wavelength),
            pixel_size=fn(geometry.pixel_size),
            origin=None if geometry.origin is None else fn(geometry.origin),
            rotation=None
            if geometry.rotation is None
            else fn(geometry.rotation),
        )
        return system

    @property
    def init_field(self) -> ComplexAmplitude:
        """A unit-amplitude input-plane field, on the system's current device.

        Cached and rebuilt only when the device changes, so repeated no-input
        ``forward()`` calls do not re-allocate it.
        """
        if (
            self._init_field_cache is None
            or self._init_field_cache.device != self.device
        ):
            geometry = self.input_geometry
            self._init_field_cache = ComplexAmplitude(
                data=torch.ones(
                    (
                        geometry.number_of_components,
                        geometry.number_of_wavelengths,
                        *geometry.resolution,
                    ),
                    dtype=torch.complex64,
                    device=self.device,
                ),
                wavelength=geometry.wavelength.to(self.device),
                pixel_size=geometry.pixel_size.to(self.device),
            )
        return self._init_field_cache

    def _reject_if_name_taken(self, name: str) -> None:
        """Reject a layer name that is already used or collides with a reserved
        ``nn.Module`` attribute/method (e.g. ``forward``, ``training``,
        ``to``), which would otherwise silently shadow it.
        """
        if name in self._order:
            raise ValueError(f"Layer '{name}' already exists")
        if hasattr(self, name):
            raise ValueError(
                f"Layer name '{name}' collides with a reserved attribute of "
                f"{type(self).__name__} (e.g. an nn.Module method); pick "
                "another."
            )

    def add(self, name: str, module: OpticsModule) -> None:
        self._reject_if_name_taken(name)
        setattr(self, name, module)
        self._order.append(name)

    def insert_after(
        self,
        reference: str | type[OpticsModule],
        name: str,
        module: OpticsModule,
    ) -> None:
        """Insert ``module`` immediately after an existing layer.

        ``reference`` is either a layer name or the type of an existing layer
        (the first match is used).
        """
        self._reject_if_name_taken(name)

        if isinstance(reference, str):
            if reference not in self._order:
                raise KeyError(f"No layer named '{reference}'")
            index = self._order.index(reference)
        else:
            index = next(
                (
                    i
                    for i, existing in enumerate(self._order)
                    if isinstance(getattr(self, existing), reference)
                ),
                None,
            )
            if index is None:
                raise KeyError(f"No module of type {reference.__name__}")

        setattr(self, name, module)
        self._order.insert(index + 1, name)

    def forward(
        self, complex_amplitude: ComplexAmplitude | None = None
    ) -> ComplexAmplitude:
        out = complex_amplitude

        if out is None:
            out = self.init_field

        for name in self._order:
            out = getattr(self, name)(out)

        roi = self._cropped_output_roi
        if roi is None:
            return out
        flat, batch_spec = out.flatten_batch()
        return ComplexAmplitude.unflatten_batch(
            roi.crop(flat), batch_spec, out.wavelength, out.pixel_size
        )

    @property
    def output_roi(self) -> ROI | None:
        """The rectangle of the output plane the system computes, or None for
        the whole plane (:meth:`restrict_output_to`).
        """
        if self._cropped_output_roi is not None:
            return self._cropped_output_roi
        last_layer = self[-1]
        if isinstance(last_layer, PartialAffineFourierLens):
            return last_layer.output_roi
        return None

    @contextmanager
    def restrict_output_to(
        self, roi: ROI
    ) -> Generator[OpticalSystem, None, None]:
        """Compute only ``roi`` of the output plane for the duration of a
        ``with`` block.

        If the last layer is a chirp-z or a NUFFT lens
        (:class:`~hologradpy.optics.modules.propagators.partial_affine_fourier_lens.PartialAffineFourierLens`),
        it computes the rectangle alone, so a pass costs less the smaller the
        rectangle. Any other system computes the whole plane and crops its
        output to the rectangle. What the system computed before the block is
        computed again on exit, also after an exception.

        Args:
            roi: The rectangle, in pixels of the output plane.

        Yields:
            OpticalSystem: This system, computing ``roi``.
        """
        last_layer = self[-1]
        layer_computes_it = isinstance(last_layer, PartialAffineFourierLens)
        if layer_computes_it:
            held_roi = last_layer.output_roi
            last_layer.output_roi = roi
        else:
            held_roi = self._cropped_output_roi
            self._cropped_output_roi = roi
        try:
            yield self
        finally:
            if layer_computes_it:
                last_layer.output_roi = held_roi
            else:
                self._cropped_output_roi = held_roi

    def build(self) -> Self:
        """Build the modules that make their state lazily, with one forward
        pass of the input field without a gradient.

        Returns:
            OpticalSystem: This system.
        """
        layers = self.layers().values()
        if not all(getattr(layer, "initialized", True) for layer in layers):
            with torch.no_grad():
                self()
        return self

    def layers(self) -> dict[str, OpticsModule]:
        return {name: getattr(self, name) for name in self._order}

    def get(self, module_type: type[T]) -> T:
        for name in self._order:
            module = getattr(self, name)
            if isinstance(module, module_type):
                return module
        raise KeyError(f"No module of type {module_type.__name__}")

    def has(self, module_type: type[OpticsModule]) -> bool:
        return any(
            isinstance(getattr(self, n), module_type) for n in self._order
        )

    def record(self, enabled: bool = True) -> None:
        """Toggle recording on every layer that supports it (see
        :class:`~hologradpy.optics.modules.recording.RecordingMixin`).
        Read the per-layer result from :attr:`history`.
        """
        for name in self._order:
            module = getattr(self, name)
            if isinstance(module, RecordingMixin):
                module.record(enabled)

    @contextmanager
    def record_samples(self) -> Generator[OpticalSystem, None, None]:
        """Record every layer's declared values for the duration of the
        ``with`` block (recording is turned off again on exit). Read them from
        :attr:`history`.
        """
        self.record(True)
        try:
            yield self
        finally:
            self.record(False)

    @property
    def history(self) -> dict[str, dict[str, Tensor]]:
        """Per-layer recording,
        ``{layer_name: {value_name: (n, ...) tensor}}``, including only layers
        that recorded something.
        """
        result: dict[str, dict[str, Tensor]] = {}
        for name in self._order:
            module = getattr(self, name)
            if isinstance(module, RecordingMixin):
                layer_history = module.history
                if layer_history:
                    result[name] = layer_history
        return result

    def summary(self) -> None:
        for i, name in enumerate(self._order):
            module = getattr(self, name)
            print(f"{i:02d}  {name:15} {module.__class__.__name__}")

    def power_report(
        self, input_field: ComplexAmplitude | None = None
    ) -> dict[str, object]:
        """Track optical power through the system, module by module.

        Runs the forward chain one module at a time, recording the field
        ``power()`` after each named module and its efficiency relative to the
        field entering it. Returns ``{"input_power", "modules": [{"module",
        "type", "power", "efficiency"}, ...]}``.

        Notes:
            - Power is absolute (watts) only when the input field /
              ``SLMField`` beam carries an absolute power and the FFT lens is
              ``power_normalized``. The diagonal-stage (phase/amplitude)
              efficiencies are scale-invariant ratios and meaningful
              regardless.
            - For a ``power_normalized`` FFT system the ``fourier_lens`` stage
              is ~1.0 by Parseval. The **camera-FOV capture fraction** is NOT
              the ``affine_transform`` stage efficiency: that resampling
              conserves the discrete L2 norm ``sum|E|^2`` (via
              ``1/sqrt(scale.prod())``), which equals physical power
              ``sum|E|^2 * pixel_area`` only when the pixel size is unchanged.
              When the affine changes the pixel size (FFT plane -> camera) the
              physical power scales by ``(pixel_out/pixel_in)**2``, so the
              stage ratio is ``1/scale**2``, not the capture fraction. A NUFFT
              lens likewise only computes the camera window. The physical
              capture fraction comes from integrating ``|E_fft|^2`` over the
              FOV at the FFT-plane pixel size, cropping the power-normalized
              FFT plane. See the NUFFT power diagnosis.
        """
        field = self.init_field if input_field is None else input_field
        input_power = field.power().detach()

        modules: list[dict[str, object]] = []
        previous_power = input_power
        for name in self._order:
            field = getattr(self, name)(field)
            current_power = field.power().detach()
            modules.append(
                {
                    "module": name,
                    "type": type(getattr(self, name)).__name__,
                    "power": current_power,
                    "efficiency": current_power / previous_power,
                }
            )
            previous_power = current_power

        return {"input_power": input_power, "modules": modules}

    def power_entering(
        self,
        module: str | OpticsModule,
        input_field: ComplexAmplitude | None = None,
    ) -> Tensor:
        """The power of the field arriving at ``module``.

        Args:
            module: A layer name, or the layer itself.
            input_field: Defaults to the system's own input field.

        Returns:
            Tensor: The power arriving at the module, per wavelength.

        Raises:
            KeyError: The module is not a layer of this system.
        """
        name = module if isinstance(module, str) else None
        if name is None:
            name = next(
                (
                    layer
                    for layer in self._order
                    if getattr(self, layer) is module
                ),
                None,
            )
        if name not in self._order:
            known = ", ".join(self._order) or "none"
            raise KeyError(
                f"{module} is not a layer of this {type(self).__name__}. Its "
                f"layers are: {known}."
            )

        field = self.init_field if input_field is None else input_field
        with torch.no_grad():
            for layer in self._order:
                if layer == name:
                    break
                field = getattr(self, layer)(field)
        return field.power().detach()

    def get_checkpoint_spec(self) -> dict[str, object]:
        """Return reconstructible keyword arguments for this system.

        The ``@capture_init`` decorator records the arguments of the concrete
        constructor into ``self._init_kwargs``, all of which are plain,
        picklable values. A constructor argument named after a layer takes the
        current module of that layer, so the rebuilt system keeps any layer
        replaced after construction.
        """
        spec = getattr(self, "_init_kwargs", None)
        if spec is None:
            raise NotImplementedError(
                f"{self.__class__.__name__} must decorate __init__ with "
                "@capture_init (or override get_checkpoint_spec) to support "
                "checkpointing."
            )
        spec = dict(spec)
        for name in spec.keys() & set(self._order):
            spec[name] = getattr(self, name)
        return spec

    @classmethod
    def from_checkpoint_spec(
        cls,
        spec: dict[str, Any],
    ) -> OpticalSystem:
        """Reconstruct an optical system from a checkpoint spec."""
        return cls(**spec)

    def stochastic_modules(self) -> list[str]:
        """The names of the submodules that draw randomly on a forward pass."""
        return [
            name
            for name, module in self.named_modules()
            if name and getattr(module, "is_stochastic", False)
        ]

    def save(self, filename: str) -> None:
        """Save the model parameters and the constructor metadata to a
        checkpoint.
        """
        self.build()

        checkpoint = OpticalSystemCheckpoint(
            class_name=self.__class__.__name__,
            spec=self.get_checkpoint_spec(),
            state_dict=self.state_dict(),
        )
        torch.save(checkpoint, filename)

    @classmethod
    def load(
        cls,
        filename: str,
        map_location: str | torch.device | None = None,
        strict: bool = True,
        **kwargs,
    ) -> OpticalSystem:
        """Load a checkpoint created by :meth:`save`.

        Any explicit ``kwargs`` override the saved constructor arguments.
        """
        # These checkpoints intentionally store constructor metadata objects,
        # so we need the legacy full unpickling path here.
        checkpoint = torch.load(
            filename,
            map_location=map_location,
            weights_only=False,
        )

        if isinstance(checkpoint, OpticalSystemCheckpoint):
            checkpoint_class_name = checkpoint.class_name
            spec = dict(checkpoint.spec)
            state_dict = checkpoint.state_dict
        else:
            if "state_dict" not in checkpoint:
                raise KeyError("Checkpoint missing required key 'state_dict'.")

            checkpoint_class_name = checkpoint.get("class_name")
            spec = dict(
                checkpoint.get("spec", checkpoint.get("init_kwargs", {}))
            )
            state_dict = checkpoint["state_dict"]

        if (
            checkpoint_class_name is not None
            and checkpoint_class_name != cls.__name__
        ):
            raise ValueError(
                f"Checkpoint was saved from '{checkpoint_class_name}', "
                f"but '{cls.__name__}.load' was called."
            )

        spec.update(kwargs)

        model = cls.from_checkpoint_spec(spec).build()
        model.load_state_dict(state_dict, strict=strict)
        return model

    def __getitem__(self, key: int | str) -> OpticsModule:
        if isinstance(key, int):
            return getattr(self, self._order[key])
        return getattr(self, key)

    def __len__(self) -> int:
        return len(self._order)

    def __repr__(self) -> str:
        lines = ["OpticalSystem("]
        for name in self._order:
            lines.append(f"  ({name}): {repr(getattr(self, name))}")
        lines.append(")")
        return "\n".join(lines)

    # Fixes for type checking and IDE support
    def __call__(self, *args, **kwargs) -> ComplexAmplitude:
        return super().__call__(*args, **kwargs)


def load_optical_system(
    filename: str | os.PathLike,
    map_location: str | torch.device | None = None,
    **kwargs,
) -> OpticalSystem:
    """Reopen a checkpoint without knowing which system wrote it.
    :meth:`OpticalSystem.load` refuses a file saved by a different class.

    Raises:
        KeyError: The checkpoint names a class this build does not have.
    """
    checkpoint = torch.load(
        filename, map_location=map_location, weights_only=False
    )
    if isinstance(checkpoint, OpticalSystemCheckpoint):
        class_name = checkpoint.class_name
    else:
        class_name = checkpoint.get("class_name")

    system = OpticalSystem._subclasses.get(class_name)
    if system is None:
        known = ", ".join(sorted(OpticalSystem._subclasses)) or "none"
        raise KeyError(
            f"{filename} was written by '{class_name}', which is not a known "
            f"optical system. Known systems are: {known}."
        )
    return system.load(str(filename), map_location=map_location, **kwargs)


def slm_stages(
    virtual_slm: VirtualSLMBase,
    slm_field: SLMField,
    grid_cache: bool = False,
) -> dict[str, OpticsModule]:
    """The SLM-plane stages, in the order a system runs them.

    The beam comes first and the displayed phase second. The two are diagonal
    multiplies and commute, and this order lets ``slm_field`` keep one free
    parameter per real SLM pixel while ``virtual_slm`` works on the sub-pixel
    grid its crosstalk model needs. The :class:`GridAdapter` between them
    carries the beam onto that grid, and is a pass-through with no crosstalk
    fitted.

    Args:
        virtual_slm: The SLM stage, which says how fine the grid has to be.
        slm_field: The measured SLM-plane beam.
        grid_cache: Hold the resampled beam, worth switching on once the beam
            is measured and frozen. See :class:`GridAdapter`.
    """
    return {
        "slm_field": slm_field,
        "grid_adapter": GridAdapter(
            factor=virtual_slm.upscale_factor, cache=grid_cache
        ),
        "virtual_slm": virtual_slm,
    }


def upscaled_padding(
    padded_resolution: tuple[int, int] | None,
    virtual_slm: VirtualSLMBase,
) -> tuple[int, int] | None:
    """``padded_resolution`` grown by the sub-pixel factor of the SLM stage.

    A Fourier lens maps ``pixel_size_in * padded_resolution`` onto its focal
    plane, so growing the padding by the same factor the pixel shrinks by
    leaves the focal-plane sampling, the camera mapping and any fitted affine
    exactly where they were.
    """
    if padded_resolution is None:
        return None
    factor = virtual_slm.upscale_factor
    height, width = padded_resolution
    return int(height) * factor, int(width) * factor


class SLMFourierLensModel(OpticalSystem):
    """A differentiable model of an SLM imaged onto a camera through a Fourier
    lens.
    """

    virtual_slm: VirtualSLMBase
    slm_field: SLMField
    fourier_lens: FourierLensFFT | PartialAffineFourierLens

    def __init__(
        self,
        input_geometry: FieldGeometry,
        *,
        focal_length: float | None = None,
        pointing_focal_shift_std: float | tuple[float, float] | None = None,
        pointing_seed: int | None = None,
        **modules: OpticsModule,
    ) -> None:
        """Build the named SLM -> Fourier-lens chain.

        If ``pointing_focal_shift_std`` is given, a
        :class:`PointingInstability` is built from it via
        :meth:`PointingInstability.from_focal_shift` (using this model's
        ``focal_length``) and inserted immediately after the ``SLMField``
        stage, so the SLM-plane field carries a freshly sampled beam-pointing
        tilt on every forward pass. ``pointing_seed`` seeds that sampling for
        reproducibility.
        """
        super().__init__(input_geometry, **modules)
        if pointing_focal_shift_std is not None:
            if focal_length is None:
                raise ValueError(
                    "focal_length is required to build a PointingInstability "
                    "from pointing_focal_shift_std."
                )
            pointing = PointingInstability.from_focal_shift(
                pointing_focal_shift_std,
                focal_length,
                seed=pointing_seed,
            )
            # Matched on the SLMField base, not a concrete subclass: the slot
            # holds whichever parameterization the caller supplied, and
            # pointing applies to all of them.
            self.insert_after(SLMField, "pointing_instability", pointing)

    @property
    def focal_plane_partial_affine(self) -> LearnablePartialAffine | None:
        """The learnable partial affine that places the focal plane on the
        output plane, the camera grid, or None for a model without one.

        It runs from the model to the camera, and ``camera_angle`` and
        ``camera_shift`` seed it. It is the partial affine of the first layer
        that holds one, the Fourier lens or the field warp. A plain FFT model
        has none and cannot be calibrated from a mapping.
        """
        for layer in self.layers().values():
            partial_affine = getattr(layer, "focal_plane_partial_affine", None)
            if partial_affine is not None:
                return partial_affine
        return None

    @contextmanager
    def bypass_partial_affine(
        self,
    ) -> Generator[SLMFourierLensModel, None, None]:
        """Hold the focal-plane partial affine at identity for the duration of
        a ``with`` block, so the model runs as if it had none.

        A camera mapping describes the camera against the model without its
        partial affine, whose zeroth order sits at the centre of the output
        plane. The camera mappers measure inside this block, so a mapping comes
        out the same whatever values the partial affine holds. The values are
        restored on exit, also after an exception, and blocks nest. A model
        without a focal-plane partial affine is left as it is.

        Yields:
            SLMFourierLensModel: This model, with its partial affine at
            identity.
        """
        partial_affine = self.focal_plane_partial_affine
        if partial_affine is None:
            yield self
            return
        held_state = copy.deepcopy(partial_affine.state_dict())
        partial_affine.reset()
        try:
            yield self
        finally:
            partial_affine.load_state_dict(held_state)

    def calibrate_from_mapping(self, mapping: CameraMapping) -> None:
        """Calibrate the focal-plane partial affine from a fitted camera
        ``mapping``.

        The mapping runs from camera pixels to the output plane of the model
        with its partial affine held at identity. Its
        :attr:`~.CameraMapping.partial_affine`, the camera -> model similarity,
        is inverted into :attr:`focal_plane_partial_affine`, the model ->
        camera partial affine, starting from identity. On a model with the
        whole sensor as its output plane, the partial affine then holds the
        mapping's :attr:`~.CameraMapping.camera_angle`, its
        :attr:`~.CameraMapping.camera_shift` in output pixels and its
        :attr:`~.CameraMapping.camera_zoom`. The previous values are discarded,
        including the ``camera_angle`` and ``camera_shift`` seeds. The result
        depends on the mapping alone, so a repeat with the same mapping sets
        the same values.

        Args:
            mapping: The camera mapping to calibrate from.

        Raises:
            TypeError: If the model has no focal-plane partial affine.
            ValueError: If the mapping is mirrored
                (:attr:`~.CameraMapping.is_mirrored`), since a partial affine
                holds no mirror.
            ValueError: If the mapping records an output plane other than this
                model's, since it was then measured against another model.
        """
        partial_affine = self.focal_plane_partial_affine
        if partial_affine is None:
            raise TypeError(
                f"{type(self).__name__} has no focal-plane partial affine to "
                "calibrate from a mapping."
            )
        mapping.check_unmirrored()
        if self[-1].initialized:
            mapping.check_output_plane(*self.output_plane)
        partial_affine.set(mapping.partial_affine)

    @property
    def output_plane(self) -> tuple[tuple[float, float], tuple[int, int]]:
        """The pitch ``(y, x)`` in metres and the resolution
        ``(height, width)`` of the plane the model outputs, read from its last
        module. The camera mappers map the camera against this plane.

        The model has to have run once, since its modules size their planes on
        the first forward pass.
        """
        output = self[-1]
        pitch = torch.as_tensor(output.pixel_size_out).reshape(-1, 2)[0]
        return (float(pitch[0]), float(pitch[1])), as_resolution(
            output.resolution_out
        )

    @property
    def focal_length(self) -> float:
        """Focal length of the Fourier lens, in metres.

        Read off the lens rather than stored separately, so it cannot disagree
        with the optics it describes. Callers that need it (a calibration
        sizing its patterns, say) should take it from here rather than carrying
        a second copy.
        """
        return float(self.fourier_lens.focal_length)

    def addressable_half_extent(self) -> tuple[float, float]:
        """Half-extent ``(x, y)`` of the focal-plane region the SLM can
        address, in metres: the first-order deflection of a grating at the SLM
        Nyquist frequency, ``wavelength * focal_length / (2 * pitch)`` per
        axis. Focal spots cannot be placed beyond it (the grating would alias).
        """
        return addressable_half_extent(
            float(self.input_geometry.wavelength),
            self.focal_length,
            self.input_geometry.pixel_size,
        )

    def focal_plane_positions(
        self, x: Tensor, y: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Return where points of the output plane lie in the focal plane,
        ``(x, y)`` in metres from the zeroth order.

        ``x`` and ``y`` are in the output plane's own coordinates, as
        ``get_spatial_grid_output`` gives them. The method runs the model's
        current focal-plane partial affine backwards. It subtracts the shift,
        in metres, divides the result by the zoom and turns it by minus the
        angle. A positive angle rotates counterclockwise. Right after
        :meth:`calibrate_from_mapping`, on a model with the whole sensor as its
        output plane, the positions agree with
        :meth:`~.CameraMapping.sensor_to_image_plane` of the same mapping.

        - If the model has no focal-plane partial affine, return ``x`` and
          ``y``.
        """
        partial_affine = self.focal_plane_partial_affine
        if partial_affine is None:
            return x, y
        pixel_size_out = torch.as_tensor(self[-1].pixel_size_out).reshape(
            -1, 2
        )[0]
        pitch_y, pitch_x = (float(pitch) for pitch in pixel_size_out)
        shift_x, shift_y = (
            float(shift) for shift in partial_affine.shift.detach()
        )
        scale_factor = partial_affine.scale_factor.detach()
        scale_x, scale_y = (float(scale) for scale in scale_factor)
        angle = math.radians(float(partial_affine.angle.detach()))
        unzoomed_x = (x - shift_x * pitch_x) / scale_x
        unzoomed_y = (y - shift_y * pitch_y) / scale_y
        return (
            unzoomed_x * math.cos(angle) + unzoomed_y * math.sin(angle),
            unzoomed_y * math.cos(angle) - unzoomed_x * math.sin(angle),
        )

    def focal_field(self, positions: Tensor | ArrayLike) -> Tensor:
        """Return the field that the Fourier lens makes at focal-plane
        positions, as :func:`~hologradpy.fourier_optics.focal_field` gives it.

        The method runs the model once, without gradients, and takes the field
        that enters the lens.

        Args:
            positions: ``(N, 2)`` focal-plane positions, ``(x, y)`` in metres
                from the zeroth order.

        Returns:
            Tensor: The ``(N,)`` complex128 field at the positions, on the
            model's device.
        """
        entering = []
        hook = self.fourier_lens.register_forward_pre_hook(
            lambda lens, inputs: entering.append(inputs[0])
        )
        try:
            with torch.no_grad():
                self()
        finally:
            hook.remove()
        field = entering[0]
        pixel_size = field.pixel_size.reshape(-1, 2)[0]
        return focal_field(
            as_image(field).to(torch.complex128),
            positions,
            (float(pixel_size[0]), float(pixel_size[1])),
            float(field.wavelength.reshape(-1)[0]),
            self.focal_length,
        )

    def steering_phase(self, tilt: tuple[float, float]) -> Tensor:
        """The linear phase on the SLM's grid that moves the focal spot by
        ``tilt``.

        Args:
            tilt: The displacement ``(x, y)`` of the spot in the focal plane,
                in metres from the zeroth order, before the focal-plane partial
                affine places it on the camera.
                :meth:`~.CameraMapping.tilt_to_sensor_center` gives the tilt to
                the sensor's centre pixel.

        Returns:
            Tensor: The phase in radians in double precision, in the shape of
            the SLM and on its device.
        """
        geometry = self.input_geometry
        grid = get_spatial_grid(
            geometry.resolution,
            geometry.pixel_size.reshape(-1, 2)[0].double(),
            geometry.wavelength.device,
        )
        return linear_phase(
            *grid,
            *tilt,
            wavenumber=2 * torch.pi / float(geometry.wavelength),
            focal_length=self.focal_length,
        )

    def incident_power(self) -> float:
        """Power entering the Fourier lens, the reference an efficiency divides
        by.

        Returns:
            float: The power arriving at the lens.
        """
        return float(self.power_entering(self.fourier_lens).sum())

    def output_pixel_area(self) -> float:
        """Area of one output-plane pixel, in square metres."""
        return float(pixel_area(self.fourier_lens.pixel_size_out).flatten()[0])

    def focal_plane_sampling_margin(self) -> tuple[float, float]:
        """How finely the output grid samples the focal intensity, per axis.

        Returns:
            tuple[float, float]: The margin along ``(y, x)``.
        """
        wavelength = float(self.input_geometry.wavelength.min())
        pixel_size_in = self.fourier_lens.pixel_size_in.flatten()[:2]
        resolution_in = self.fourier_lens.resolution_in
        pixel_size_out = self.fourier_lens.pixel_size_out.flatten()[:2]

        margin_y, margin_x = (
            float(
                intensity_nyquist_pixel_size(
                    wavelength,
                    self.focal_length,
                    float(pixel_size_in[axis]),
                    int(resolution_in[axis]),
                )
                / float(pixel_size_out[axis])
            )
            for axis in (0, 1)
        )
        return margin_y, margin_x
