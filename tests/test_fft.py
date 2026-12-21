"""fft_2d and ifft_2d in the centred layout, the FFT lengths of
next_fast_fft_length, and scaled 2048 x 2048 transforms on the CPU, where
oneMKL 2025.1 to 2026.2 applies the scale twice.
"""

from __future__ import annotations

import bisect
from collections.abc import Callable, Iterator

import pytest
import torch
from scipy.fft import next_fast_len

from hologradpy.fourier_transforms import (
    fft_2d,
    fft_resample,
    ifft_2d,
    next_fast_fft_length,
)


@pytest.mark.parametrize("shape", [(6, 8), (5, 7), (21, 20)])
def test_ifft_2d_inverts_fft_2d(shape: tuple[int, int]) -> None:
    """For an odd length, ``fftshift`` and ``ifftshift`` move the samples by
    different amounts, so the inverse has to take them in the reverse order.
    """
    generator = torch.Generator().manual_seed(0)
    field = torch.randn(shape, generator=generator, dtype=torch.complex128)

    assert torch.allclose(ifft_2d(fft_2d(field)), field, atol=1e-12)


def test_the_zero_frequency_sits_at_the_centre_sample() -> None:
    """A constant puts all of its power into bin ``(H // 2, W // 2)``."""
    spectrum = fft_2d(torch.ones((5, 6), dtype=torch.complex128))

    assert spectrum[2, 3].abs() == pytest.approx(30.0)
    assert float(spectrum.abs().sum()) == pytest.approx(30.0)


def _products_of_2_3_5_and_7(limit: int) -> list[int]:
    """Every product of powers of 2, 3, 5 and 7 up to ``limit``, in increasing
    order.
    """
    products = {1}
    for prime in (2, 3, 5, 7):
        for product in sorted(products):
            power = product * prime
            while power <= limit:
                products.add(power)
                power *= prime
    return sorted(products)


def test_a_cuda_length_is_the_next_product_of_2_3_5_and_7() -> None:
    """Every minimum up to 4096 maps to the smallest such product at or above
    it.
    """
    products = _products_of_2_3_5_and_7(8192)
    minimums = range(1, 4097)
    cuda = torch.device("cuda")

    lengths = [next_fast_fft_length(minimum, cuda) for minimum in minimums]

    assert lengths == [
        products[bisect.bisect_left(products, m)] for m in minimums
    ]


def test_a_cpu_length_is_the_scipy_length() -> None:
    """SciPy admits the factor 11, so 2943 gives 2970 on the CPU and 3000 on
    CUDA.
    """
    minimums = range(1, 4097)
    cpu = torch.device("cpu")

    lengths = [next_fast_fft_length(minimum, cpu) for minimum in minimums]

    assert lengths == [next_fast_len(minimum) for minimum in minimums]
    assert next_fast_fft_length(2943, cpu) == 2970
    assert next_fast_fft_length(2943, torch.device("cuda")) == 3000


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_a_length_below_1_is_refused(device: str) -> None:
    with pytest.raises(ValueError, match="at least 1"):
        next_fast_fft_length(0, torch.device(device))


@pytest.fixture
def two_threads_or_more() -> Iterator[None]:
    """At least two threads, the condition for oneMKL's double scale."""
    count = torch.get_num_threads()
    if count >= 2:
        yield
        return
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(count)


def _relative_error(result: torch.Tensor, reference: torch.Tensor) -> float:
    """The largest deviation from ``reference``, relative to its largest
    magnitude.
    """
    return float((result - reference).abs().max() / reference.abs().max())


@pytest.mark.usefixtures("two_threads_or_more")
@pytest.mark.parametrize("norm", ["backward", "forward", "ortho"])
@pytest.mark.parametrize("transform", [fft_2d, ifft_2d])
def test_a_2048_transform_on_the_cpu_matches_complex128(
    transform: Callable[..., torch.Tensor], norm: str
) -> None:
    """Versions 2025.1 to 2026.2 of oneMKL apply the scale of a 2048 x 2048
    complex64 transform twice on two threads or more. The complex128 transform
    is correct.
    """
    generator = torch.Generator().manual_seed(0)
    field = torch.randn(
        (2048, 2048), generator=generator, dtype=torch.complex64
    )

    single = transform(field, norm=norm, fft_shift=False)
    double = transform(field.to(torch.complex128), norm=norm, fft_shift=False)

    assert _relative_error(single.to(torch.complex128), double) < 1e-5


@pytest.mark.usefixtures("two_threads_or_more")
@pytest.mark.parametrize("transform", [fft_2d, ifft_2d])
def test_the_gradient_of_a_2048_ortho_transform_on_the_cpu_matches_complex128(
    transform: Callable[..., torch.Tensor],
) -> None:
    """The backward pass carries the scale of the forward pass."""
    generator = torch.Generator().manual_seed(1)
    field = torch.randn(
        (2048, 2048), generator=generator, dtype=torch.complex64
    )
    weights = torch.rand((2048, 2048), generator=generator)

    def gradient(start: torch.Tensor) -> torch.Tensor:
        start = start.clone().requires_grad_(True)
        spectrum = transform(start, norm="ortho", fft_shift=False)
        (
            weights.to(spectrum.real.dtype) * spectrum.abs() ** 2
        ).sum().backward()
        assert start.grad is not None
        return start.grad

    single = gradient(field)
    double = gradient(field.to(torch.complex128))

    assert _relative_error(single.to(torch.complex128), double) < 1e-5


@pytest.mark.usefixtures("two_threads_or_more")
def test_fft_resample_onto_2048_on_the_cpu_matches_complex128() -> None:
    """The inverse transform of the resampling runs on the 2048 x 2048 grid."""
    generator = torch.Generator().manual_seed(2)
    field = torch.randn(
        (1024, 1024), generator=generator, dtype=torch.complex64
    )

    single = fft_resample(field, (2048, 2048))
    double = fft_resample(field.to(torch.complex128), (2048, 2048))

    assert _relative_error(single.to(torch.complex128), double) < 1e-5
