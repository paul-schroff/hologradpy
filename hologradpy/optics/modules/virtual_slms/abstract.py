from __future__ import annotations

from abc import abstractmethod
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

import torch
import torch.nn as nn

from ....grids import get_spatial_grid
from ....phase_levels import PhaseResponse, PhaseResponseModule, LinearResponse
from ..abstract import OpticsModule
from ..pixel_crosstalk import PixelCrosstalk
from ...complex_amplitude import ComplexAmplitude, FieldGeometry, require_field

if TYPE_CHECKING:
    from typing_extensions import Self

    from ....hardware.slm import SLM, SLMData


class VirtualSLMBase(OpticsModule):
    """Differentiable phase-only SLM module, with the phase parametrized by a
    subclass.

    Sign convention: the phase from :meth:`get_phase` is the *desired* optical
    phase. The field picks up ``exp(1j * phase)``, wrapped to the modulation
    range. The value the hardware actually displays is the negative of it to
    match slmsuite's convention.

    :meth:`forward` passes the phase from :meth:`get_phase` through
    :meth:`apply_phase_transforms`, and :meth:`align_phase` gives it the rank
    of the field. :class:`VirtualSLM` learns one phase per SLM pixel, and
    :class:`~hologradpy.optics.modules.virtual_slms.zernike_slm.ZernikeSLM`
    learns Zernike coefficients.

    With a :class:`~hologradpy.optics.modules.pixel_crosstalk.PixelCrosstalk`
    mounted, the field arriving must be on the sub-pixel grid, ``P`` times
    finer than the SLM in each direction. This can be achieved with a
    :class:`~hologradpy.optics.modules.grid_adapter.GridAdapter` before this
    module.
    """

    def __init__(
        self,
        full_scale_cycles: float = 1.0,
        phase_response: PhaseResponse | None = None,
        pixel_crosstalk: PixelCrosstalk | None = None,
        quantize: bool = False,
    ) -> None:
        """
        Args:
            full_scale_cycles: The phase the SLM reaches at full scale, in
                cycles. Ignored when ``phase_response`` is given.
            phase_response: The gray level to phase curve of the device.
            pixel_crosstalk: Fringing fields between neighbouring pixels. The
                field arriving must be finer than the SLM by its
                ``upscale_factor``.
            quantize: Round the phase to whole gray levels before the
                crosstalk, as the hardware does. The gradient passes straight
                through.
        """
        super().__init__()

        self.quantize: bool = quantize

        self.phase_response = PhaseResponseModule(
            phase_response
            or LinearResponse(bitdepth=8, full_scale_cycles=full_scale_cycles)
        )
        self.pixel_crosstalk: PixelCrosstalk | None = pixel_crosstalk
        self._slm_pixel_size: tuple[float, float] | None = None

    @property
    def full_scale_cycles(self) -> float:
        """The phase delay at full scale in cycles, read from the response."""
        return self.phase_response.full_scale_cycles

    @property
    def upscale_factor(self) -> int:
        """Sub-pixels across one SLM pixel, one without crosstalk."""
        if self.pixel_crosstalk is None:
            return 1
        return self.pixel_crosstalk.upscale_factor

    @property
    def slm_resolution(self) -> tuple[int, int]:
        """The resolution of the SLM itself, which the phase pattern is stored
        at.

        Coarser than the field by :attr:`upscale_factor`, so
        :meth:`get_spatial_grid_input` describes a different grid.
        """
        factor = self.upscale_factor
        height, width = self.resolution_in
        return height // factor, width // factor

    def get_slm_grid(
        self, index: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The ``(x, y)`` coordinate grid of the SLM plane, in metres, using
        the native resolution of the SLM.
        """
        factor = self.upscale_factor
        pitch_y, pitch_x = (self.pixel_size_in[index] * factor).tolist()
        return get_spatial_grid(
            resolution=self.slm_resolution,
            pixel_size=(pitch_y, pitch_x),
            device=self.pixel_size_in.device,
        )

    def initialize_for_slm_plane(self, geometry: FieldGeometry) -> None:
        """Build the lazy state from the geometry of the SLM plane itself.

        The field this stage receives is finer than the SLM by
        :attr:`upscale_factor`, so a caller holding the SLM's own geometry
        cannot hand it to :meth:`initialize_from_geometry`.
        """
        factor = self.upscale_factor
        if factor > 1:
            geometry = replace(
                geometry,
                pixel_size=geometry.pixel_size / factor,
                resolution=tuple(
                    length * factor for length in geometry.resolution
                ),
            )
        self.initialize_from_geometry(geometry)

    def _check_upscaled_input(self) -> None:
        """Refuse a field that is not the sub-pixel grid the crosstalk model
        needs.
        """
        factor = self.upscale_factor
        if factor == 1:
            return

        if any(length % factor for length in self.resolution_in):
            raise ValueError(
                f"{type(self).__name__} models crosstalk at {factor} "
                "sub-pixels per SLM pixel, so the field must arrive at a "
                f"multiple of that. Got {tuple(self.resolution_in)}. Put a "
                f"GridAdapter(factor={factor}) before this stage."
            )

        if self._slm_pixel_size is None:
            return

        expected = torch.tensor(
            self._slm_pixel_size,
            dtype=self.pixel_size_in.dtype,
            device=self.pixel_size_in.device,
        )
        arrived = self.pixel_size_in[0] * factor
        if not torch.allclose(arrived, expected, rtol=1e-6):
            raise ValueError(
                f"{type(self).__name__} was built for an SLM of pitch "
                f"{tuple(expected.tolist())} m, but a field {factor} times "
                "finer than the arriving one has pitch "
                f"{tuple(arrived.tolist())} m. The upstream GridAdapter "
                "factor does not match the crosstalk model."
            )

    def prepare_crosstalk(self, complex_amplitude: ComplexAmplitude) -> None:
        """Check the arriving grid and put the crosstalk model on it.

        Every subclass has to call this from ``lazy_init``, including any that
        builds its phase without calling ``VirtualSLM.lazy_init``.
        """
        self._check_upscaled_input()
        if self.pixel_crosstalk is not None:
            self.pixel_crosstalk.to(
                device=complex_amplitude.device,
                dtype=complex_amplitude.dtype_r,
            )

    @classmethod
    def _from_source(cls, source: SLM | SLMData, **extra) -> Self:
        """Build from anything describing an SLM: a device, or a saved
        record.
        """
        pixel_size = source.pixel_size
        if pixel_size[0] != pixel_size[1]:
            raise ValueError("Non-square pixel pitch is not supported.")
        virtual_slm = cls(
            phase_response=getattr(source, "phase_response", None), **extra
        )

        virtual_slm._slm_pixel_size = pixel_size
        return virtual_slm

    @abstractmethod
    def get_phase(self) -> torch.Tensor:
        """The desired optical phase imprinted on the field."""

    def apply_phase_transforms(self, phase: torch.Tensor) -> torch.Tensor:
        """Everything between the desired phase and the phase the beam meets.

        Rounds to whole gray levels when ``quantize`` is set, then applies the
        crosstalk model, so the returned phase is ``upscale_factor`` times
        finer than the one passed in.
        """
        if self.quantize:
            levels = self.phase_response.to_levels(phase)
            phase = self.phase_response.to_phase(
                self.phase_response.quantize(levels)
            )
        if self.pixel_crosstalk is None:
            return phase
        return self.pixel_crosstalk(phase)

    @abstractmethod
    def align_phase(
        self, phase: torch.Tensor, field_ndim: int
    ) -> torch.Tensor:
        """Give the phase the rank the field expects, so it broadcasts."""

    def forward(self, complex_amplitude: ComplexAmplitude) -> ComplexAmplitude:
        phase = self.apply_phase_transforms(self.get_phase())
        transformed_phase = self.align_phase(phase, complex_amplitude.ndim)

        complex_amplitude = require_field(
            complex_amplitude * torch.exp(1j * transformed_phase)
        )

        return complex_amplitude.with_geometry(
            wavelength=complex_amplitude.wavelength,
            pixel_size=self.pixel_size_out,
        )


class VirtualSLM(VirtualSLMBase):
    """A virtual SLM that learns one phase per SLM pixel, held as the fraction
    of full scale, ``levels``.

    The phase may be a single pattern ``(H, W)`` or a batch ``(N, H, W)``. A
    batch produces a field of rank ``(N, n_wavelengths, H, W)`` from a single
    forward pass, so a whole set of patterns propagates at once.

    The learnable ``levels`` stay at :attr:`slm_resolution`, one per real SLM
    pixel, also with a pixel crosstalk model mounted.
    """

    def __init__(
        self,
        full_scale_cycles: float = 1.0,
        init_phase: torch.Tensor | None = None,
        phase_response: PhaseResponse | None = None,
        pixel_crosstalk: PixelCrosstalk | None = None,
        quantize: bool = False,
    ) -> None:
        """
        Args:
            full_scale_cycles: The phase the SLM reaches at full scale, in
                cycles. Ignored when ``phase_response`` is given.
            init_phase: Desired phase to start from, at the SLM resolution.
            phase_response: The gray level to phase curve of the device.
            pixel_crosstalk: Fringing fields between neighbouring pixels. The
                field arriving must be finer than the SLM by its
                ``upscale_factor``.
            quantize: Round the phase to whole gray levels before the
                crosstalk, as the hardware does. The gradient passes straight
                through.
        """
        super().__init__(
            full_scale_cycles=full_scale_cycles,
            phase_response=phase_response,
            pixel_crosstalk=pixel_crosstalk,
            quantize=quantize,
        )
        self.init_phase: torch.Tensor | None = init_phase

    def lazy_init(self, complex_amplitude: ComplexAmplitude) -> None:
        self.prepare_crosstalk(complex_amplitude)

        if self.init_phase is None:
            self.init_phase = torch.zeros(
                self.slm_resolution,
                device=complex_amplitude.device,
                dtype=complex_amplitude.dtype_r,
            )
        else:
            self.init_phase = self.init_phase.to(
                device=complex_amplitude.device,
                dtype=complex_amplitude.dtype_r,
            )

        self.levels = nn.Parameter(
            self.phase_response.fraction_at(self.init_phase),
            requires_grad=False,
        )

    @classmethod
    def from_slm(
        cls,
        slm: SLM,
        init_phase: torch.Tensor | None = None,
        pixel_crosstalk: PixelCrosstalk | None = None,
    ) -> Self:
        """Build the virtual SLM of a device, with its pixel pitch and phase
        response.

        Args:
            slm: The SLM, as :func:`~hologradpy.hardware.factory.open_slm` or
                :func:`~hologradpy.hardware.as_native.as_slm` returns it.
            init_phase: Desired phase to start from, at the SLM resolution.
            pixel_crosstalk: Fringing fields between neighbouring pixels. The
                field arriving must be finer than the SLM by its
                ``upscale_factor``.

        Returns:
            VirtualSLM: The virtual SLM.
        """
        return cls._from_source(
            slm, init_phase=init_phase, pixel_crosstalk=pixel_crosstalk
        )

    @classmethod
    def from_slm_data(
        cls,
        slm_data: SLMData,
        init_phase: torch.Tensor | None = None,
    ) -> Self:
        return cls._from_source(slm_data, init_phase=init_phase)

    def set_phase(self, phase: torch.Tensor | NDArray) -> None:
        """Set the desired optical phase (same argument convention as
        ``slmsuite.SLM.set_phase``).

        Accepts either a single pattern ``(H, W)`` or a batch ``(N, H, W)``. A
        batch is imprinted in one forward pass, which is far cheaper than
        looping: the whole chain then runs once on a batched field instead of
        once per pattern.
        """
        if isinstance(phase, np.ndarray):
            phase = torch.as_tensor(phase)
        phase = phase.to(dtype=self.levels.dtype, device=self.levels.device)

        if phase.ndim not in (2, 3):
            raise ValueError(
                f"Phase must be a single (H, W) pattern or a batch of them "
                f"(N, H, W), got shape {tuple(phase.shape)}."
            )
        if tuple(phase.shape[-2:]) != tuple(self.slm_resolution):
            raise ValueError(
                f"Phase resolution {tuple(phase.shape[-2:])} does not match "
                f"the SLM resolution {tuple(self.slm_resolution)}."
            )

        self.levels.data = self.phase_response.fraction_at(phase)

    def get_phase(self) -> torch.Tensor:
        """The desired optical phase imprinted on the field."""
        return self.phase_response.phase_at(self.displayed_levels())

    def displayed_levels(self) -> torch.Tensor:
        """The fraction of full scale the SLM is showing."""
        return self.phase_response.wrap_fraction(self.levels)

    def set_levels(
        self, levels: torch.Tensor | NDArray, bitdepth: int | None = None
    ) -> None:
        """Imprint displayed grayscale levels, rather than a desired phase."""
        if not isinstance(levels, torch.Tensor):
            levels = torch.as_tensor(np.asarray(levels))
        self.set_phase(self.levels_to_phase(levels, bitdepth))

    @contextmanager
    def preserve_levels(self) -> Generator[VirtualSLM, None, None]:
        """Restore the levels when a ``with`` block ends, also after an
        exception.

        Inside the block, other holograms can be displayed on the model.

        Yields:
            VirtualSLM: This SLM.
        """
        held_levels = self.levels.data.clone()
        try:
            yield self
        finally:
            self.levels.data = held_levels

    def _checked_bitdepth(self, bitdepth: int | None) -> int:
        """The response's own bit depth, and a loud error when a caller
        disagrees.
        """
        mine = self.phase_response.bitdepth
        if bitdepth is not None and int(bitdepth) != int(mine):
            raise ValueError(
                f"These levels are {bitdepth}-bit but this SLM's response is "
                f"{mine}-bit, so they do not mean the same phase."
            )
        return mine

    def levels_to_phase(
        self, levels: torch.Tensor | NDArray, bitdepth: int | None = None
    ) -> torch.Tensor:
        """The desired optical phase that displaying ``levels`` imposes."""
        self._checked_bitdepth(bitdepth)
        if not isinstance(levels, torch.Tensor):
            levels = torch.as_tensor(np.asarray(levels))
        return self.phase_response.response.to_phase(levels)

    def phase_to_levels(
        self, phase: torch.Tensor | NDArray, bitdepth: int | None = None
    ) -> NDArray:
        """The levels that impose ``phase``, ready to display."""
        self._checked_bitdepth(bitdepth)
        if isinstance(phase, torch.Tensor):
            phase = phase.detach().cpu().numpy()
        return self.phase_response.response.display_levels(np.asarray(phase))

    def align_phase(
        self, phase: torch.Tensor, field_ndim: int
    ) -> torch.Tensor:
        """Give the phase the rank the field expects, so it broadcasts.

        A single pattern ``(H, W)`` already aligns with the spatial axes of a
        field. A batch of patterns ``(N, H, W)`` needs the two reserved axes
        inserted after the batch, giving ``(N, 1, 1, H, W)``, so that each
        pattern meets its own field and applies to every component and
        wavelength of it.
        """
        if phase.ndim >= 3:
            return phase[..., None, None, :, :]
        return phase
