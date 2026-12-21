from __future__ import annotations

import importlib.util
import sys
import time
from datetime import datetime
from os import PathLike
from typing import (
    TYPE_CHECKING,
    Any,
    Iterable,
    Protocol,
    Sequence,
    TypeVar,
    overload,
    runtime_checkable,
)

import numpy as np
import torch
from array_api_compat import is_torch_array
from jaxtyping import Shaped
from numpy.typing import NDArray
from PIL import Image

if importlib.util.find_spec("ipywidgets") is not None:
    # The widget bar, which is the nicer one and always renders under a kernel.
    from tqdm.auto import tqdm
else:
    # Without ipywidgets, ``tqdm.auto`` under a kernel warns that IProgress was
    # not found and then renders nothing. The text bar renders everywhere.
    from tqdm import tqdm

if TYPE_CHECKING:
    from typing_extensions import Self


@runtime_checkable
class SupportsArrayArithmetic(Protocol):
    """The array operations used by the functions taking a NumPy array or a
    tensor.

    The arithmetic operators and indexing return an array of the operand's own
    kind.
    """

    @property
    def shape(self) -> tuple[int, ...]: ...
    @property
    def ndim(self) -> int: ...
    @property
    def dtype(self) -> Any: ...
    def max(self) -> Any: ...
    def min(self) -> Any: ...
    def __add__(self, other: Any, /) -> Self: ...
    def __radd__(self, other: Any, /) -> Self: ...
    def __sub__(self, other: Any, /) -> Self: ...
    def __rsub__(self, other: Any, /) -> Self: ...
    def __mul__(self, other: Any, /) -> Self: ...
    def __rmul__(self, other: Any, /) -> Self: ...
    def __truediv__(self, other: Any, /) -> Self: ...
    def __rtruediv__(self, other: Any, /) -> Self: ...
    def __matmul__(self, other: Any, /) -> Self: ...
    def __pow__(self, other: Any, /) -> Self: ...
    def __mod__(self, other: Any, /) -> Self: ...
    def __neg__(self) -> Self: ...
    def __abs__(self) -> Self: ...
    def __getitem__(self, key: Any, /) -> Self: ...
    def __gt__(self, other: Any, /) -> Any: ...
    def __ge__(self, other: Any, /) -> Any: ...
    def __lt__(self, other: Any, /) -> Any: ...
    def __le__(self, other: Any, /) -> Any: ...


@runtime_checkable
class SupportsAsTensor(Protocol):
    """An object with an ``as_tensor`` method that returns its values as a
    plain tensor, such as a
    :class:`~hologradpy.optics.complex_amplitude.ComplexAmplitude`.
    """

    def as_tensor(self) -> torch.Tensor: ...


# A NumPy array or a tensor. A call passes one kind, and the result is of that
# kind.
ArrayOrTensor = TypeVar("ArrayOrTensor", bound=SupportsArrayArithmetic)

# A float in host code and a tensor in the optical model. A call passes one
# kind, and the result is of that kind.
FloatOrTensor = TypeVar("FloatOrTensor", float, torch.Tensor)

# A tensor, or a subclass such as ComplexAmplitude, returned as the same class.
TensorOrSubclass = TypeVar("TensorOrSubclass", bound=torch.Tensor)


def _bar_would_be_seen() -> bool:
    """Whether a progress bar has somewhere worth rendering to."""
    if "ipykernel" in sys.modules:
        return True
    try:
        return bool(sys.stderr.isatty())
    except Exception:
        # A stream that will not answer is not one to write a bar to.
        return False


@overload
def to_canvas(
    field: TensorOrSubclass, resolution: tuple[int, int]
) -> TensorOrSubclass: ...
@overload
def to_canvas(field: NDArray, resolution: tuple[int, int]) -> NDArray: ...
def to_canvas(
    field: torch.Tensor | NDArray, resolution: tuple[int, int]
) -> torch.Tensor | NDArray:
    """Center ``field``'s last two axes on a canvas of ``resolution``,
    zero-padding or cropping each axis as needed.

    Args:
        field: The array to reframe, with the plane on its last two axes. Any
            leading batch and wavelength axes are left unchanged.
        resolution: The ``(height, width)`` of the wanted canvas.

    Returns:
        The field on a canvas of exactly ``resolution``.
    """
    (top, bottom), (left, right) = (
        _canvas_margins(field.shape[axis], target)
        for axis, target in ((-2, resolution[0]), (-1, resolution[1]))
    )

    if is_torch_array(field):
        # A negative width crops.
        return torch.nn.functional.pad(field, (left, right, top, bottom))

    # numpy pads outwards only, so the shrinking is done using slicing.
    height, width = field.shape[-2:]
    field = field[
        ...,
        max(0, -top) : height - max(0, -bottom),
        max(0, -left) : width - max(0, -right),
    ]
    margins = [(0, 0)] * (field.ndim - 2)
    margins += [(max(0, top), max(0, bottom)), (max(0, left), max(0, right))]
    return np.pad(field, margins)


def _canvas_margins(length: int, target: int) -> tuple[int, int]:
    """How much to add either side of an axis of ``length`` to make it
    ``target``. Negative means cropping.
    """
    before = target // 2 - length // 2
    return (before, target - length - before)


def resolve_padded_resolution(
    padded_resolution: tuple[int, int] | None, resolution: tuple[int, int]
) -> tuple[int, int]:
    """The canvas a field of ``resolution`` is padded onto before a transform.

    Args:
        padded_resolution: The ``(height, width)`` asked for, or None for twice
            ``resolution``.
        resolution: The ``(height, width)`` of the field.

    Returns:
        tuple[int, int]: The padded resolution.

    Raises:
        ValueError: ``padded_resolution`` is smaller than ``resolution`` along
            an axis, or odd.
    """
    if padded_resolution is None:
        height, width = resolution
        return 2 * int(height), 2 * int(width)
    padded_resolution = as_resolution(padded_resolution)
    if any(
        padded < length
        for padded, length in zip(padded_resolution, resolution)
    ):
        raise ValueError(
            f"The padded resolution {padded_resolution} has to be at least "
            f"the input resolution {tuple(resolution)} along each axis."
        )
    if any(length % 2 for length in padded_resolution):
        raise ValueError(
            f"The padded resolution {padded_resolution} has to be even along "
            f"each axis."
        )
    return padded_resolution


def as_pair(value: float | tuple[float, float]) -> tuple[float, float]:
    """``value`` as a pair of floats.

    Args:
        value: One number for both entries, or a pair of numbers.

    Returns:
        tuple[float, float]: The pair, in the order given.
    """
    if isinstance(value, Iterable):
        first, second = value
        return float(first), float(second)
    return float(value), float(value)


def as_resolution(shape: Sequence[int]) -> tuple[int, int]:
    """``shape`` as a ``(height, width)`` resolution.

    Args:
        shape: The two lengths, for example the last two axes of an image's
            shape.

    Returns:
        tuple[int, int]: The lengths as ints, in the order given.

    Raises:
        ValueError: ``shape`` holds fewer or more than two lengths.
    """
    if len(shape) != 2:
        raise ValueError(
            f"A resolution holds two lengths, got {tuple(shape)}."
        )
    height, width = shape
    return int(height), int(width)


def get_device(verbose: bool = False) -> torch.device:
    """Select CUDA GPU if available, otherwise use CPU.

    Args:
        verbose: If True, prints the selected device.

    Returns:
        torch.device: The selected device.
    """
    label = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(label)
    if verbose:
        print(f"Using device: {device}")
    return device


def resolve_device(device: torch.device | None) -> torch.device:
    """The device to create tensors on: ``device``, or the CPU when it is None.

    Args:
        device: The requested device, or None.

    Returns:
        torch.device: ``device``, or the CPU.
    """
    return torch.device("cpu") if device is None else torch.device(device)


def gpu_to_numpy(array: torch.Tensor | NDArray) -> NDArray:
    """A numpy copy of a tensor, off the device and off the graph."""
    if not is_torch_array(array):
        return np.asarray(array)
    return array.clone().cpu().detach().numpy()


@overload
def as_image(
    array: Shaped[torch.Tensor, "... H W"],
) -> Shaped[torch.Tensor, "H W"]: ...
@overload
def as_image(
    array: Shaped[np.ndarray, "... H W"],
) -> Shaped[np.ndarray, "H W"]: ...
def as_image(
    array: Shaped[torch.Tensor, "... H W"] | Shaped[np.ndarray, "... H W"],
) -> Shaped[torch.Tensor, "H W"] | Shaped[np.ndarray, "H W"]:
    """The ``(height, width)`` image inside an array whose other axes are
    singleton.

    A :class:`~hologradpy.optics.complex_amplitude.ComplexAmplitude` is read as
    a plain tensor, so the result is a tensor or a numpy array in either case.

    Args:
        array: A tensor or numpy array shaped ``(*leading, height, width)``
            with every leading axis of length one.

    Returns:
        The same values reshaped to ``(height, width)``, sharing memory with
        ``array`` where the layout allows it.

    Raises:
        ValueError: If a leading axis is longer than one, since dropping it
            discards a batch element, a wavelength or a field component.
    """
    if isinstance(array, SupportsAsTensor):
        array = array.as_tensor()
    if array.ndim < 2:
        raise ValueError(
            f"as_image needs at least two axes, got shape "
            f"{tuple(array.shape)}."
        )
    height, width = array.shape[-2:]
    if any(length != 1 for length in array.shape[:-2]):
        raise ValueError(
            "as_image needs every leading axis to have length one, got shape "
            f"{tuple(array.shape)}. Index the batch, wavelength or component "
            "first."
        )
    return array.reshape(height, width)


def load_grayscale_image(
    path: str | PathLike, device: torch.device | None = None
) -> NDArray | torch.Tensor:
    """Load a picture file as a grayscale ``(height, width)`` image in [0, 1],
    with row 0 at the top.

    Pillow reads the file, so PNG, JPEG, BMP, TIFF and GIF work. A file with
    several frames gives its first frame. The values are used as stored,
    without gamma decoding.

    - Colour becomes luma, with Pillow's ITU-R 601-2 weights.
    - An alpha channel multiplies the gray, so transparent pixels are 0.
    - 8-bit values are divided by 255, and 16-bit values by 65535.
    - Floating-point values are kept as they are.

    Args:
        path: The picture file.
        device: The device of the returned tensor. If None, a numpy array is
            returned.

    Returns:
        The image, as float64 numpy, or as a float32 tensor on ``device``.

    Raises:
        ValueError: A value lies outside [0, 1].
    """
    with Image.open(path) as picture:
        if "transparency" in picture.info:
            # A palette, gray or RGB picture with a transparent colour.
            picture = picture.convert("RGBA")
        if "A" in picture.getbands():
            alpha = np.asarray(picture.getchannel("A"), dtype=np.float64) / 255
            gray = (
                np.asarray(picture.convert("L"), dtype=np.float64)
                / 255
                * alpha
            )
        elif picture.mode == "F":
            gray = np.asarray(picture, dtype=np.float64)
        elif picture.mode.startswith("I"):
            # 16-bit pictures, which Pillow opens as "I;16" or "I".
            gray = np.asarray(picture, dtype=np.float64) / 65535
        else:
            gray = np.asarray(picture.convert("L"), dtype=np.float64) / 255
    if not (np.all(gray >= 0) and np.all(gray <= 1)):
        raise ValueError(
            f"The picture's values run from {gray.min()} to {gray.max()}, "
            f"outside [0, 1]: {path}."
        )
    if device is not None:
        return torch.as_tensor(gray, dtype=torch.float32, device=device)
    return gray


def unsqueeze_to(
    input: torch.Tensor, max_dim: int, dim: int = 0
) -> torch.Tensor:
    while input.dim() < max_dim:
        input = input.unsqueeze(dim)
    return input


def as_real_vector(
    tensors: Sequence[torch.Tensor],
) -> tuple[torch.Tensor, list[slice]]:
    """One real vector holding every value of ``tensors``. A complex tensor is
    stored as its real and imaginary parts.

    Args:
        tensors: The tensors, real or complex, of one real dtype.

    Returns:
        tuple[torch.Tensor, list[slice]]: The vector, detached, and the slice
        of it each tensor takes.
    """
    pieces = []
    blocks = []
    offset = 0
    for tensor in tensors:
        values = tensor.detach()
        if values.is_complex():
            values = torch.view_as_real(values)
        pieces.append(values.reshape(-1))
        blocks.append(slice(offset, offset + values.numel()))
        offset += values.numel()
    return torch.cat(pieces), blocks


def from_real_vector(
    vector: torch.Tensor, like: Sequence[torch.Tensor], blocks: Sequence[slice]
) -> list[torch.Tensor]:
    """The tensors that :func:`as_real_vector` put into ``vector``,
    differentiable in ``vector``.

    Args:
        vector: The real vector.
        like: The tensors whose shapes and complex types to give the slices.
        blocks: The slice of ``vector`` each tensor of ``like`` takes.

    Returns:
        list[torch.Tensor]: One tensor per entry of ``like``.
    """
    tensors = []
    for tensor, block in zip(like, blocks):
        values = vector[block]
        if tensor.is_complex():
            tensors.append(
                torch.view_as_complex(values.reshape(*tensor.shape, 2))
            )
        else:
            tensors.append(values.reshape(tensor.shape))
    return tensors


def progress(
    iterable: Iterable,
    *,
    total: int | None = None,
    description: str = "",
    verbose: bool = True,
    **kwargs,
) -> Iterable:
    """Wrap ``iterable`` in a progress bar, or hand it back untouched. With
    ``verbose=False`` the iterable is returned as it came.

    Args:
        iterable: What to iterate over.
        total: Number of steps, for an iterable without a length.
        description: Label shown to the left of the progress bar.
        verbose: Show the bar. False returns ``iterable`` unchanged.
        **kwargs: Passed to ``tqdm``.

    Returns:
        Iterable: The wrapped iterable, or the original one.
    """
    if not verbose:
        return iterable

    kwargs.setdefault("disable", not _bar_would_be_seen())
    return tqdm(iterable, total=total, desc=description or None, **kwargs)


class ProgressBar:
    """A bar for loops that are not a plain ``for``, advanced by
    :meth:`update`.

    A line-search optimizer runs its whole loop inside one ``step`` call and
    reports each iteration to a callback, so there is no iterable to wrap. Use
    as a context manager so the bar closes even when the loop raises::

        with ProgressBar(
            total=iterations, description="Conjugate gradient"
        ) as bar:
            ...
            bar.update(loss=value)

    With ``verbose=False`` every method is a no-op.
    """

    def __init__(
        self,
        total: int | None = None,
        description: str = "",
        verbose: bool = True,
        **kwargs,
    ) -> None:
        self.total = total
        self.description = description
        self.verbose = verbose
        self._kwargs = kwargs
        self._bar = None

    def __enter__(self) -> ProgressBar:
        if self.verbose:
            self._kwargs.setdefault("disable", not _bar_would_be_seen())
            self._bar = tqdm(
                total=self.total, desc=self.description or None, **self._kwargs
            )
        return self

    def __exit__(self, *exception) -> None:
        self.close()

    def update(self, steps: int = 1, /, **postfix) -> None:
        """Advance by ``steps``, showing ``postfix`` after the bar. Postfix
        values are formatted to four significant figures when they are numbers.
        """
        if self._bar is None:
            return
        if postfix:
            self._bar.set_postfix(
                {
                    key: f"{value:.4g}"
                    if isinstance(value, (int, float))
                    else value
                    for key, value in postfix.items()
                },
                refresh=False,
            )
        self._bar.update(steps)

    def reset(self, total: int | None = None) -> None:
        """Reset the bar back to zero and change the number of steps."""
        if self._bar is None:
            return
        self._bar.set_postfix({}, refresh=False)
        self._bar.reset(total=total if total is not None else self.total)

    def close(self) -> None:
        if self._bar is not None:
            self._bar.close()
            self._bar = None


def format_time_of_day(timestamp: datetime) -> str:
    """The time of day of a timestamp to the millisecond, such as
    ``"14:03:27.512"``.

    Args:
        timestamp: The date and time to format.

    Returns:
        str: The hours, minutes, seconds and milliseconds of ``timestamp``.
    """
    return timestamp.strftime("%H:%M:%S.%f")[:-3]


class Timer:
    """Time a block of work, as a context manager.

    Reads the wall clock, or the CUDA stream through events when ``use_cuda``
    is set. The measured span is left on :attr:`elapsed_time` in seconds.
    """

    def __init__(
        self,
        label: str = "Calculation",
        use_cuda: bool = False,
        verbose: bool = False,
    ) -> None:
        """
        Args:
            label: Name used in the printed messages.
            use_cuda: Time the CUDA stream with events rather than the wall
                clock. Only measures device work, so it under-reports anything
                that waits on hardware or on the CPU.
            verbose: Print when the timing starts and what it measured.
        """
        self.label: str = label
        self.use_cuda: bool = use_cuda
        self.verbose: bool = verbose

        self.elapsed_time: float | None = None
        self.start_time: float | None = None
        self.stop_time: float | None = None
        # The start and stop events of a CUDA timing, made by start().
        self._cuda_events: tuple[torch.cuda.Event, torch.cuda.Event] | None = (
            None
        )

    def start(self) -> Timer:
        if self.use_cuda:
            start_event = torch.cuda.Event(enable_timing=True)
            stop_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            self._cuda_events = (start_event, stop_event)

        self.elapsed_time = None
        self.start_time = time.time()

        if self.verbose:
            date = time.strftime("%d-%m-%y__%H-%M-%S", time.localtime())
            print(f"{self.label} start: {date}\n")
        return self

    def stop(self) -> float:
        if self.start_time is None:
            raise ValueError("Timer has not been started.")

        self.stop_time = time.time()

        if self._cuda_events is not None:
            start_event, stop_event = self._cuda_events
            stop_event.record()
            torch.cuda.synchronize()
            self.elapsed_time = start_event.elapsed_time(stop_event) / 1e3
        else:
            self.elapsed_time = self.stop_time - self.start_time

        if self.verbose:
            print(f"{self.label} took {self.formatted()}.")
        return self.elapsed_time

    def formatted(self) -> str:
        """The elapsed time, in whichever units read most naturally."""
        if self.elapsed_time is None:
            return "not measured"
        if self.elapsed_time < 1.0:
            return f"{self.elapsed_time * 1e3:.0f} ms"
        if self.elapsed_time < 60.0:
            return f"{self.elapsed_time:.1f} s"
        return (
            f"{self.elapsed_time // 60:.0f} min {self.elapsed_time % 60:.1f} s"
        )

    def __enter__(self) -> Timer:
        return self.start()

    def __exit__(self, *exception) -> None:
        # Stops on the way out of a failed block too, so a partial run still
        # reports.
        self.stop()
