from __future__ import annotations

import math

import torch
from torch import Tensor

from ....fourier_transforms import ChirpZPartialAffine

from ....utils import as_resolution, to_canvas
from .partial_affine_fourier_lens import PartialAffineFourierLens
from ...complex_amplitude import ComplexAmplitude


def padded_resolution_for_rotation(
    resolution: tuple[int, int], angle_degrees: float
) -> tuple[int, int]:
    """The frame a rotation of ``angle_degrees`` needs to keep every input
    sample.

    A rotation carries the corners of a frame outside it, so a field that fills
    its frame loses them unless the frame grows. Deliberately generous, since
    the shear reaches further than the final rotation does.

    Args:
        resolution: The unpadded ``(height, width)``.
        angle_degrees: Rotation to be applied.

    Returns:
        tuple[int, int]: The ``(height, width)`` to rotate into.
    """
    reach = max(resolution) * abs(math.sin(math.radians(angle_degrees)))
    margin = math.floor(reach) + 1
    return (resolution[0] + 2 * margin, resolution[1] + 2 * margin)


class FourierLensCZT(PartialAffineFourierLens):
    """Exact Fourier lens via the chirp-z zoom, with a learnable focal-plane
    partial affine
    (:class:`~.partial_affine_fourier_lens.PartialAffineFourierLens`).

    The field is padded before the transform, so the rotation keeps its
    corners. With ``padded_resolution`` left at None, the padding follows the
    angle of the partial affine. It grows whenever a larger angle needs more
    room, including an angle set by a calibration after the first pass.

    With :attr:`output_roi` set, the cost of the transform follows the
    rectangle (:class:`ChirpZPartialAffine`).

    The chirp-z transforms and the power prefactor depend on the focal length,
    :attr:`output_roi`, ``power_normalized``, and the shift, rotation and scale
    of the focal plane. While the shift, rotation and scale take no gradient,
    for example with ``learnable=False``, the lens computes the transforms once
    and reuses them in later calls of :meth:`forward` and :meth:`adjoint`.
    Computing them copies the rotation angle and the zoomed frequency window
    from the GPU to the CPU, and each copy waits for the GPU to finish its
    queued work. The reuse removes this wait from every evaluation of a phase
    retrieval on a GPU. The transforms are computed again once one of these
    quantities changes, and in every call while the focal plane is learned.
    """

    def __init__(
        self: FourierLensCZT,
        focal_length: float,
        resolution_out: tuple[int, int],
        pixel_size_out: tuple[float, float],
        shift: tuple[float, float] = (0.0, 0.0),
        angle: float = 0.0,
        learnable: bool = True,
        power_normalized: bool = True,
        padded_resolution: tuple[int, int] | None = None,
    ) -> None:
        """
        Args:
            focal_length: The focal length in metres.
            resolution_out: The ``(height, width)`` of the focal plane in
                pixels.
            pixel_size_out: The ``(height, width)`` pitch of the focal plane in
                metres.
            shift: The starting shift of the focal plane on the output plane,
                in output pixels along ``(x, y)``. The zeroth order lands this
                far from the centre pixel.
            angle: The starting turn of the focal plane on the output plane, in
                degrees from +x towards +y.
            learnable: Whether the parameters of the partial affine require a
                gradient.
            power_normalized: Whether the output carries the optical power of
                the input, through the prefactor ``(du * dv) / (lambda * f)``.
            padded_resolution: The ``(height, width)`` the field is padded to
                before the transform, or None for the padding the angle of the
                partial affine needs.
        """
        super().__init__(
            focal_length,
            resolution_out,
            pixel_size_out,
            shift=shift,
            angle=angle,
            learnable=learnable,
            power_normalized=power_normalized,
        )
        self.padded_resolution: tuple[int, int] | None = padded_resolution
        # The transforms and the prefactor of the last pass, the key they were
        # built for, and the parameters of the partial affine it refers to with
        # their data (_transforms_and_prefactor).
        self._held_transforms_key: tuple[object, ...] | None = None
        self._held_parameters: tuple[Tensor, ...] = ()
        self._held_transforms: tuple[ChirpZPartialAffine, ...] = ()
        self._held_prefactor: Tensor | None = None

    def lazy_init(
        self: FourierLensCZT, complex_amplitude: ComplexAmplitude
    ) -> None:
        # Output geometry (pixel_size_out / resolution_out) is set from the
        # constructor args by the base before this runs.
        self._input_resolution: tuple[int, int] = tuple(
            complex_amplitude.resolution
        )

        self.focal_plane_partial_affine.to(
            device=complex_amplitude.device, dtype=complex_amplitude.dtype_r
        )
        self._padded_resolution: tuple[int, int] = self._resolve_padding()

    def _grow_padding_for_angle(self: FourierLensCZT) -> None:
        """Grow the automatic padding until it holds the rotation of the
        current angle.

        The padding never shrinks, and an explicit ``padded_resolution`` is
        used as given.

        Raises:
            ValueError: The angle lies more than 60 degrees from both 0 and 180
                degrees.
        """
        angle = float(self.focal_plane_partial_affine.angle.detach())
        if abs(math.cos(math.radians(angle))) < 0.5:
            raise ValueError(
                f"The focal-plane partial affine rotates by {angle:.1f} "
                "degrees, and the chirp-z lens only rotates by up to 60 "
                "degrees from 0 or 180 degrees. Set the orientation the "
                "camera mapping suggests with Camera.set_orientation, or "
                "model the system with SLMNUFFT."
            )
        if self.padded_resolution is not None:
            return
        needed = padded_resolution_for_rotation(self._input_resolution, angle)
        self._padded_resolution = (
            max(self._padded_resolution[0], needed[0]),
            max(self._padded_resolution[1], needed[1]),
        )

    def _resolve_padding(self: FourierLensCZT) -> tuple[int, int]:
        if self.padded_resolution is None:
            return padded_resolution_for_rotation(
                self._input_resolution,
                float(self.focal_plane_partial_affine.angle.detach()),
            )

        padded = as_resolution(self.padded_resolution)
        if any(padded[axis] < self._input_resolution[axis] for axis in (0, 1)):
            raise ValueError(
                f"padded_resolution {padded} is smaller than the input "
                f"{self._input_resolution} on at least one axis, so it crops "
                "the field and leaves the rotation no room."
            )
        return padded

    def _chirp_z(
        self: FourierLensCZT,
        magnification: Tensor,
        offset: Tensor,
        angle: float | Tensor,
    ) -> ChirpZPartialAffine:
        """The chirp-z of one wavelength, from its magnification and its window
        offset ``(column, row)`` in rad/sample (:meth:`_sampled_window`).

        The ``adjoint`` of the transform also reverses the rotation, so the
        same object serves both directions.
        """
        return ChirpZPartialAffine(
            self._padded_resolution,
            self.resolution_out,
            magnification=(magnification[0], magnification[1]),
            shift=(offset[0], offset[1]),
            angle=angle,
            device=magnification.device,
            output_roi=self.output_roi,
        )

    def _transforms_and_prefactor(
        self: FourierLensCZT,
    ) -> tuple[tuple[ChirpZPartialAffine, ...], Tensor | None]:
        """The chirp-z of every wavelength, and the power prefactor or None
        without power normalization.

        While the partial affine takes no gradient, both are held and returned
        again until a parameter of the partial affine is written, or the focal
        length, the output rectangle or the power normalization changes. A
        parameter counts as written once its identity, its version counter or
        its data pointer changes. An in-place write raises the version counter,
        and ``.to`` another device or dtype gives the parameter new data. An
        in-place write through ``.data`` changes none of the three, and the
        held transforms stay. The held parameters and their data stay
        referenced, so no other tensor takes their identity or their memory.

        To build them, the padding grows for the angle
        (:meth:`_grow_padding_for_angle`) and the window is read from the
        partial affine (:meth:`_sampled_window`).
        """
        partial_affine = self.focal_plane_partial_affine
        parameters = (
            partial_affine.scale_factor,
            partial_affine.shift,
            partial_affine.angle,
        )
        held = not any(parameter.requires_grad for parameter in parameters)
        key = (
            *(
                (id(parameter), parameter._version, parameter.data_ptr())
                for parameter in parameters
            ),
            self.focal_length,
            self.output_roi,
            self.power_normalized,
        )
        if held and key == self._held_transforms_key:
            return self._held_transforms, self._held_prefactor

        self._grow_padding_for_angle()
        magnification, offset, angle = self._sampled_window(
            self._padded_resolution
        )
        transforms = tuple(
            self._chirp_z(magnification[wavelength], offset[wavelength], angle)
            for wavelength in range(magnification.shape[0])
        )
        prefactor = self._power_prefactor() if self.power_normalized else None
        if held:
            self._held_transforms_key = key
            self._held_parameters = (
                *parameters,
                *(parameter.detach() for parameter in parameters),
            )
            self._held_transforms, self._held_prefactor = transforms, prefactor
        else:
            self._held_transforms_key, self._held_parameters = None, ()
            self._held_transforms, self._held_prefactor = (), None
        return transforms, prefactor

    def forward(
        self: FourierLensCZT, complex_amplitude: ComplexAmplitude
    ) -> ComplexAmplitude:
        transforms, prefactor = self._transforms_and_prefactor()
        flat_field, batch_spec = (
            complex_amplitude.flatten_batch()
        )  # (N, n_wl, H, W)
        field = to_canvas(flat_field, self._padded_resolution)

        outputs = [
            transform.forward(field[:, wavelength])
            for wavelength, transform in enumerate(transforms)
        ]
        output = torch.stack(outputs, dim=1)  # (N, n_wl, H_out, W_out)
        if prefactor is not None:
            output = output * prefactor

        return ComplexAmplitude.unflatten_batch(
            output,
            batch_spec,
            complex_amplitude.wavelength,
            self.pixel_size_out,
        )

    def adjoint(
        self: FourierLensCZT, complex_amplitude: ComplexAmplitude
    ) -> ComplexAmplitude:
        """Conjugate transpose of :meth:`forward`: the chirp-z adjoint, the
        inverse rotation, then crop.
        """
        transforms, prefactor = self._transforms_and_prefactor()
        flat_field, batch_spec = complex_amplitude.flatten_batch()
        inputs = [
            transform.adjoint(flat_field[:, wavelength])
            for wavelength, transform in enumerate(transforms)
        ]
        field = torch.stack(inputs, dim=1)  # (N, n_wl, H, W)
        field = to_canvas(field, self._input_resolution)
        if prefactor is not None:
            field = field * prefactor

        return ComplexAmplitude.unflatten_batch(
            field,
            batch_spec,
            complex_amplitude.wavelength,
            self.pixel_size_in,
        )
