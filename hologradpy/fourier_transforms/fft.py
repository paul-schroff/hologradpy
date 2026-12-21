from __future__ import annotations

from typing import Literal

import torch
from torch import Tensor
from torch.fft import fftn, ifftn, fftshift, ifftshift

from scipy.fft import next_fast_len

from ..utils import resolve_device
from .abstract import FourierBase
from .sampling import get_zoom_frequency_grid

CUFFT_FAST_PRIME_FACTORS = (2, 3, 5, 7)

# oneMKL 2025.1 to 2026.2 applies the scale factor twice to a single-precision
# complex transform of exactly 2048 x 2048 on two or more threads (PyTorch
# issue 169670).
MKL_DOUBLE_SCALE_RESOLUTION = (2048, 2048)


def _is_product_of_powers(number: int, primes: tuple[int, ...]) -> bool:
    """Whether ``number`` is a product of powers of ``primes``."""
    for prime in primes:
        while number % prime == 0:
            number //= prime
    return number == 1


def next_fast_fft_length(minimum: int, device: torch.device) -> int:
    """The shortest FFT length of at least ``minimum`` that is fast on
    ``device``.

    On a CUDA device, the length is the smallest product of powers of 2, 3, 5
    and 7, the sizes the cuFFT documentation lists as highly optimized.

    Args:
        minimum: The shortest length the transform needs.
        device: The device the transform runs on.

    Returns:
        int: The FFT length.

    Raises:
        ValueError: ``minimum`` is below 1.
    """
    if minimum < 1:
        raise ValueError(f"An FFT length is at least 1, not {minimum}.")
    if device.type != "cuda":
        return next_fast_len(minimum)
    length = minimum
    while not _is_product_of_powers(length, CUFFT_FAST_PRIME_FACTORS):
        length += 1
    return length


def _mkl_scales_twice(input: Tensor, dim: tuple[int, int]) -> bool:
    """Whether oneMKL applies the scale of a transform over ``dim`` twice."""
    return (
        input.device.type == "cpu"
        and input.dtype in (torch.complex64, torch.float32)
        and (input.shape[dim[0]], input.shape[dim[1]])
        == MKL_DOUBLE_SCALE_RESOLUTION
    )


def _transform_2d(
    input: Tensor,
    norm: Literal["backward", "forward", "ortho"],
    dim: tuple[int, int],
    inverse: bool,
) -> Tensor:
    """``fftn``, or ``ifftn`` with ``inverse``, of ``input`` over ``dim``.

    Where oneMKL applies the scale twice, the transform runs unscaled and the
    scale of ``norm`` follows as a multiplication.
    """
    transform = ifftn if inverse else fftn
    unscaled = "forward" if inverse else "backward"
    if norm == unscaled or not _mkl_scales_twice(input, dim):
        return transform(input, norm=norm, dim=dim)
    count = input.shape[dim[0]] * input.shape[dim[1]]
    scale = count**-0.5 if norm == "ortho" else 1.0 / count
    return transform(input, norm=unscaled, dim=dim) * scale


def fft_2d(
    input: Tensor,
    norm: Literal["backward", "forward", "ortho"] = "backward",
    fft_shift: bool = True,
) -> Tensor:
    if fft_shift is True:
        return fftshift(
            _transform_2d(
                ifftshift(input, dim=(-1, -2)), norm, (-1, -2), inverse=False
            ),
            dim=(-1, -2),
        )
    else:
        return _transform_2d(input, norm, (-1, -2), inverse=False)


def ifft_2d(
    input: Tensor,
    norm: Literal["backward", "forward", "ortho"] = "backward",
    fft_shift: bool = True,
) -> Tensor:
    if fft_shift is True:
        return fftshift(
            _transform_2d(
                ifftshift(input, dim=(-1, -2)), norm, (-1, -2), inverse=True
            ),
            dim=(-1, -2),
        )
    else:
        return _transform_2d(input, norm, (-1, -2), inverse=True)


class FastFourierTransform(FourierBase):
    """The full DFT on the native, resolution-preserving bin grid.

    ``forward`` is :func:`fft_2d` and ``adjoint`` is :func:`ifft_2d`. With
    ``norm="ortho"`` they are exact conjugate transposes.
    """

    def __init__(
        self,
        resolution: tuple[int, int],
        device: torch.device | None = None,
        norm: Literal["backward", "forward", "ortho"] = "backward",
        fft_shift: bool = True,
    ) -> None:
        device = resolve_device(device)
        omega_x, omega_y = get_zoom_frequency_grid(
            resolution, resolution, (1.0, 1.0), (0.0, 0.0), device
        )
        grid_x, grid_y = torch.meshgrid(omega_x, omega_y, indexing="xy")
        frequencies = torch.stack((grid_x.flatten(), grid_y.flatten()), dim=0)
        super().__init__(
            resolution,
            frequencies=frequencies,
            resolution_out=resolution,
            device=device,
        )
        self.norm: Literal["backward", "forward", "ortho"] = norm
        self.fft_shift: bool = fft_shift

    def forward(self, input: Tensor) -> Tensor:
        return fft_2d(input, norm=self.norm, fft_shift=self.fft_shift)

    def adjoint(self, input: Tensor) -> Tensor:
        return ifft_2d(input, norm=self.norm, fft_shift=self.fft_shift)

    @property
    def adjoint_scale(self) -> float:
        """What :meth:`adjoint` must be multiplied by to be the conjugate
        transpose.
        """
        number_of_samples = float(self.resolution[0] * self.resolution[1])
        if self.norm == "ortho":
            return 1.0
        if self.norm == "forward":
            return 1.0 / number_of_samples
        return number_of_samples
