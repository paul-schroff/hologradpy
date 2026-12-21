from __future__ import annotations

from typing import Literal

import torch
from numpy.typing import ArrayLike

from .abstract import PhaseRetrieverBase
from .recorder import RetrievalRun

from ...fourier_optics import focal_field_adjoint
from ...optics.modules.virtual_slms import VirtualSLM
from ...optics.systems import SLMFourierLensModel
from ...spot_array import SpotArray

from ...utils import ProgressBar


class LinearSuperpositionPhaseRetriever(PhaseRetrieverBase):
    """Superposes one blazed grating per focal spot, without iterating.

    Each grating sends light to one position, with the amplitude for its
    intensity and its own phase. The superposition is the field that the spots
    send back to the SLM
    (:func:`~hologradpy.fourier_optics.focal_field_adjoint`). Gratings to a
    regular array with equal phases add up symmetrically and make ghost spots.
    Random phases prevent them.
    """

    def __init__(
        self,
        slm_camera_model: SLMFourierLensModel,
        spot_array: SpotArray,
        target_phases: ArrayLike | Literal["random"] | None = None,
        seed: int = 0,
    ) -> None:
        """
        Args:
            slm_camera_model: The model whose virtual SLM is set.
            spot_array: The positions and the relative intensities of the
                spots.
            target_phases: ``(N,)`` phases in radians, or ``"random"`` for
                uniformly random ones drawn with ``seed``. Defaults to zero.
            seed: Seeds the random phases, so the same call gives the same
                hologram.

        Raises:
            ValueError: ``target_phases`` is a string other than ``"random"``,
                or holds a number of phases other than one per spot.
        """
        super().__init__(slm_camera_model)

        number_of_spots = spot_array.number_of_spots
        if target_phases is None:
            target_phases = torch.zeros(number_of_spots)
        elif isinstance(target_phases, str):
            if target_phases != "random":
                raise ValueError(
                    f'target_phases is phases or "random", got '
                    f'"{target_phases}".'
                )
            target_phases = (
                2
                * torch.pi
                * torch.rand(
                    number_of_spots,
                    dtype=torch.float64,
                    generator=torch.Generator().manual_seed(seed),
                )
            )
        self.target_phases: torch.Tensor = torch.as_tensor(
            target_phases, dtype=torch.float64, device=self.device
        )
        self.spot_array = spot_array

    @property
    def spot_array(self) -> SpotArray:
        """The positions and the relative intensities of the spots.

        Raises:
            ValueError: On setting, the spot array holds a number of spots
                other than one per phase of ``target_phases``.
        """
        return self._spot_array

    @spot_array.setter
    def spot_array(self, spot_array: SpotArray) -> None:
        if spot_array.number_of_spots != len(self.target_phases):
            raise ValueError(
                f"There are {len(self.target_phases)} target phases, got "
                f"{spot_array.number_of_spots} spots."
            )
        self._spot_array = spot_array

    def set_target(
        self,
        target: torch.Tensor,
        signal_region: torch.Tensor | None = None,
    ) -> None:
        """Not available, since this retriever has no intensity target to
        replace.

        It superposes blazed gratings to the spots of :attr:`spot_array`.
        """
        raise NotImplementedError(
            "LinearSuperpositionPhaseRetriever superposes gratings to the "
            "spots of its spot_array, with its target_phases, so it takes no "
            "intensity pattern. Set those attributes to change the hologram."
        )

    # TODO: Liskov is sad.
    def retrieve_phase(
        self,
        number_of_iterations: int = 0,
        *,
        run: RetrievalRun | None = None,
        verbose: bool = True,
        progress_bar: ProgressBar | None = None,
        **_: object,
    ) -> torch.Tensor:
        """Superpose the gratings and set the model with the resulting phase.

        Args:
            number_of_iterations: Unused, and only accepted so this retriever
                can be driven like any other, and so
                :meth:`~PhaseRetrieverBase.retrieve` works on it.
            run: The run to record into. A new one is made when none is given.
            verbose: Unused, accepted for the same reason.
            progress_bar: Unused, accepted for the same reason.

        Returns:
            torch.Tensor: The phase the SLM is now showing.
        """
        self.timer.start()
        self.run = run if run is not None else RetrievalRun()

        geometry = self.slm_camera_model.input_geometry
        complex_dtype = (
            torch.complex128
            if geometry.wavelength.dtype == torch.float64
            else torch.complex64
        )
        positions = torch.as_tensor(
            self.spot_array.positions, dtype=torch.float64, device=self.device
        )
        intensities = torch.as_tensor(
            self.spot_array.intensities,
            dtype=torch.float64,
            device=self.device,
        )
        spot_field = intensities.sqrt() * torch.exp(1j * self.target_phases)
        field_superposition = focal_field_adjoint(
            spot_field.to(complex_dtype),
            positions,
            tuple(geometry.resolution),
            tuple(geometry.pixel_size.reshape(-1, 2)[0].tolist()),
            float(geometry.wavelength.reshape(-1)[0]),
            self.slm_camera_model.focal_length,
        )

        virtual_slm = self.slm_camera_model.get(VirtualSLM)
        virtual_slm.set_phase(field_superposition.angle().to(torch.float32))
        self.timer.stop()
        return virtual_slm.get_phase().detach()
