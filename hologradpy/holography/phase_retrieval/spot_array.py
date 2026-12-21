from __future__ import annotations

import torch

from .linear_superposition import LinearSuperpositionPhaseRetriever
from .pixelwise import PixelwisePhaseRetriever

from ...loss_functions import LossAbsoluteIntensityMSE
from ...optics.modules.virtual_slms import VirtualSLM
from ...optics.systems import SLMFourierLensModel
from ...profiles.amplitude import gaussian_beam_intensity
from ...spot_array import SpotArray


class SpotArrayPhaseRetriever(PixelwisePhaseRetriever):
    """Focal spots of set relative intensities, by a pixelwise search towards
    Gaussian spots.

    The target holds a Gaussian spot of the 1/e^2 radius ``spot_radius`` at
    each position of the spot array, scaled by its intensity, and is dark
    everywhere else. It is scaled to hold the incident power
    (:meth:`~hologradpy.optics.systems.SLMFourierLensModel.incident_power`).
    The cost is the squared error of the absolute intensity
    (:class:`~hologradpy.loss_functions.LossAbsoluteIntensityMSE`), so light
    that misses the spots raises it, and the phase of each spot is free.

    A phase hologram puts less light into the spots than the target holds, and
    the cost then favours the brighter spots, so unequal intensities come out
    further apart than requested. Camera feedback corrects them
    (:class:`~hologradpy.holography.camera_feedback.spot_array.SpotArrayCorrector`).

    The search starts from a linear superposition of blazed gratings with
    random phases (:class:`~.LinearSuperpositionPhaseRetriever`), which sends
    light to every spot. :meth:`~PhaseRetrieverBase.retrieve` runs conjugate
    gradient by default.
    """

    def __init__(
        self,
        slm_camera_model: SLMFourierLensModel,
        spot_array: SpotArray,
        spot_radius: float,
        init_slm_phase: torch.Tensor | None = None,
        seed: int = 0,
    ) -> None:
        """
        Args:
            slm_camera_model: The differentiable model to optimize.
            spot_array: The positions and the relative intensities of the
                spots, within the field the SLM addresses.
            spot_radius: The 1/e^2 radius of each spot of the target, in metres
                in the focal plane.
                :func:`~hologradpy.fourier_optics.get_focal_spot_radius` gives
                the diffraction-limited radius of a Gaussian beam.
            init_slm_phase: The SLM phase to start from, such as the hologram
                being corrected. Defaults to a linear superposition with random
                phases drawn with ``seed``.
            seed: Seeds the random phases of the linear superposition.

        Raises:
            ValueError: A spot lies beyond the field the SLM addresses.
        """
        super().__init__(slm_camera_model)
        self.spot_radius: float = spot_radius
        self.set_loss_factory(LossAbsoluteIntensityMSE)
        if init_slm_phase is None:
            init_slm_phase = LinearSuperpositionPhaseRetriever(
                slm_camera_model, spot_array, target_phases="random", seed=seed
            ).retrieve_phase(verbose=False)
        self.spot_array = spot_array
        self.slm_camera_model.get(VirtualSLM).set_phase(
            init_slm_phase.detach()
        )

    @property
    def spot_array(self) -> SpotArray:
        """The positions and the relative intensities of the spots. Setting a
        spot array sets the target of its Gaussian spots.

        Raises:
            ValueError: On setting, a spot lies beyond the field the SLM
                addresses.
        """
        return self._spot_array

    @spot_array.setter
    def spot_array(self, spot_array: SpotArray) -> None:
        model = self.slm_camera_model
        spot_array.check_addressable(model.addressable_half_extent())
        x, y = model.focal_plane_positions(
            *model[-1].get_spatial_grid_output()
        )
        spots = torch.zeros_like(x)
        for (shift_x, shift_y), intensity in zip(
            spot_array.positions, spot_array.intensities
        ):
            spots = spots + float(intensity) * gaussian_beam_intensity(
                x, y, self.spot_radius, None, shift_x, shift_y
            )
        self._spot_array = spot_array
        self.set_target(
            spots
            * (
                model.incident_power()
                / model.output_pixel_area()
                / spots.sum()
            )
        )
