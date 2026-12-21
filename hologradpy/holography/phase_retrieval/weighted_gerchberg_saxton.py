from __future__ import annotations

import numpy as np
import torch

from ...fourier_optics import focal_field, focal_field_adjoint
from ...optics.modules.virtual_slms import VirtualSLM
from ...optics.systems import SLMFourierLensModel
from ...spot_array import SpotArray
from ...utils import ProgressBar
from .abstract import PhaseRetrieverBase
from .recorder import RetrievalRun


class WeightedGerchbergSaxtonPhaseRetriever(PhaseRetrieverBase):
    """Focal spots of set relative intensities, by adaptive weighted
    Gerchberg-Saxton.

    The algorithm of D. Kim et al., Opt. Lett. 44, 3178 (2019). The field is
    evaluated at the spots only, as a sum over the SLM pixels (R. Di Leonardo
    et al., Opt. Express 15, 1913 (2007)), so each spot lands exactly at its
    position (:func:`~hologradpy.fourier_optics.focal_field`). An iteration
    costs two matrix products, which grow with the number of spots.

    The beam is the model's SLM field. Light falls on the SLM only, and the
    phase of the beam is corrected on the SLM.
    """

    def __init__(
        self,
        slm_camera_model: SLMFourierLensModel,
        spot_array: SpotArray,
        init_slm_phase: torch.Tensor | None = None,
        focal_phase_iterations: int = 20,
        seed: int = 0,
    ) -> None:
        """
        Args:
            slm_camera_model: The model of the optical system. Its SLM field,
                virtual SLM and focal length are used.
            spot_array: The positions and the relative intensities of the
                spots, within the field the SLM addresses. Every intensity is
                above zero.
            init_slm_phase: The SLM phase to start from, such as the hologram
                being corrected. Defaults to a random phase drawn with
                ``seed``.
            focal_phase_iterations: For how many iterations the focal-plane
                phase follows the field, at least 1. After them it is held
                while the weights keep adapting. With ``init_slm_phase``, 1
                holds the focal-plane phase of that hologram.
            seed: Seeds the random starting phase.

        Raises:
            ValueError: A spot has zero intensity or lies beyond the field the
                SLM addresses. ``focal_phase_iterations`` is below 1.
        """
        super().__init__(slm_camera_model)

        self.spot_array = spot_array
        if focal_phase_iterations < 1:
            raise ValueError(
                "focal_phase_iterations must be at least 1, got "
                f"{focal_phase_iterations}."
            )
        self.init_slm_phase: torch.Tensor | None = init_slm_phase
        self.focal_phase_iterations: int = focal_phase_iterations
        self.seed: int = seed

    @property
    def spot_array(self) -> SpotArray:
        """The positions and the relative intensities of the spots.

        Raises:
            ValueError: On setting, a spot has zero intensity or lies beyond
                the field the SLM addresses.
        """
        return self._spot_array

    @spot_array.setter
    def spot_array(self, spot_array: SpotArray) -> None:
        dark = spot_array.intensities == 0
        if dark.any():
            raise ValueError(
                f"Intensities {np.flatnonzero(dark).tolist()} are zero. "
                "Weighted Gerchberg-Saxton divides by the intensity of each "
                "spot."
            )
        spot_array.check_addressable(
            self.slm_camera_model.addressable_half_extent()
        )
        self._spot_array = spot_array

    def retrieve_phase(
        self,
        number_of_iterations: int = 100,
        *,
        run: RetrievalRun | None = None,
        verbose: bool = True,
        progress_bar: ProgressBar | None = None,
        **_: object,
    ) -> torch.Tensor:
        """Iterate, and put the resulting phase onto the model.

        Args:
            number_of_iterations: Gerchberg-Saxton iterations.
            run: The run to record into. A new one is made when none is given.
                Its loss is the squared error of the spots' fractions of the
                light in them.
            verbose: Show a progress bar when one is not supplied.
            progress_bar: A bar to borrow, reset here and handed back
                untouched.

        Returns:
            torch.Tensor: The phase the SLM is now showing.
        """
        self.timer.start()
        self.run = run if run is not None else RetrievalRun()
        with self._show_progress(
            number_of_iterations,
            "Weighted Gerchberg-Saxton",
            verbose,
            progress_bar,
        ):
            self._iterate(number_of_iterations)
        self.timer.stop()
        return self.slm_camera_model.virtual_slm.get_phase().detach()

    def _iterate(self, number_of_iterations: int) -> None:
        """Iterate, and set the virtual SLM to the result, beam phase
        corrected.

        A recorded step is read off the SLM, so the SLM is also set at every
        iteration while steps are recorded.
        """
        model = self.slm_camera_model
        with torch.no_grad():
            beam = model.slm_field.get_wavefront().detach().to(self.device)
        height, width = beam.shape[-2:]
        amplitude = beam.abs()
        geometry = model.input_geometry
        pixel_size = tuple(geometry.pixel_size.reshape(-1, 2)[0].tolist())
        wavelength = float(geometry.wavelength.reshape(-1)[0])
        positions = self.spot_array.positions

        def propagate_to_spots(field: torch.Tensor) -> torch.Tensor:
            """The ``(N,)`` field at the spots."""
            return focal_field(
                field, positions, pixel_size, wavelength, model.focal_length
            )

        def propagate_from_spots(spot_field: torch.Tensor) -> torch.Tensor:
            """The ``(height, width)`` SLM field, by the adjoint of
            ``propagate_to_spots``.
            """
            return focal_field_adjoint(
                spot_field,
                positions,
                (height, width),
                pixel_size,
                wavelength,
                model.focal_length,
            )

        def set_slm_phase(field_phase: torch.Tensor) -> None:
            """Set the SLM to the phase that turns the beam into a field of
            phase ``field_phase``.
            """
            phase = torch.remainder(field_phase - beam.angle(), 2 * torch.pi)
            model.get(VirtualSLM).set_phase(phase.to(torch.float32))

        weights = torch.as_tensor(
            self.spot_array.intensities,
            dtype=amplitude.dtype,
            device=self.device,
        )
        weights = weights / weights.sum()
        target_amplitude = weights.sqrt()

        if self.init_slm_phase is None:
            generator = torch.Generator().manual_seed(self.seed)
            field_phase = (
                2 * torch.pi * torch.rand((height, width), generator=generator)
            )
            field_phase = field_phase.to(
                device=self.device, dtype=amplitude.dtype
            )
        else:
            field_phase = (
                torch.as_tensor(
                    self.init_slm_phase,
                    dtype=amplitude.dtype,
                    device=self.device,
                )
                + beam.angle()
            )

        focal_phase = None
        for iteration in range(number_of_iterations):
            spot_field = propagate_to_spots(
                amplitude * torch.exp(1j * field_phase)
            )
            spot_intensity = spot_field.abs() ** 2
            fractions = spot_intensity / spot_intensity.sum()
            self.run.record_loss(float(((fractions - weights) ** 2).sum()))

            # Each spot's target amplitude is weighted by how far it falls
            # short, as in Kim et al.
            shortfall = (spot_intensity / weights).sqrt()
            target_amplitude = target_amplitude * shortfall.mean() / shortfall
            if iteration < self.focal_phase_iterations or focal_phase is None:
                focal_phase = torch.exp(1j * spot_field.angle())

            field_phase = propagate_from_spots(
                target_amplitude * focal_phase
            ).angle()
            if self.run.steps is not None:
                set_slm_phase(field_phase)
            self.run.record_iteration(iteration + 1, model)

        set_slm_phase(field_phase)
