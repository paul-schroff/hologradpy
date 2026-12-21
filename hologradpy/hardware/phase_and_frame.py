"""The phase an SLM last displayed and the frame a camera last captured,
recorded together so a routine that raised can be inspected.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING

import numpy as np
from matplotlib.colors import ListedColormap
from numpy.typing import NDArray

from ..serialization import SaveableRecord, record_type
from ..utils import format_time_of_day
from ..visualizer import (
    INTENSITY_CMAP,
    PHASE_CMAP,
    BaseVisualizer,
    GridCell,
    Panel,
    PlotLayout,
)
from .as_native import as_camera, as_slm
from .camera.abstract import CapturedFrame

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.cm import ScalarMappable

# The colour that marks the overexposed pixels of a frame.
OVEREXPOSED_COLOR = "tab:red"


@record_type("phase_and_frame")
@dataclass(frozen=True, eq=False)
class PhaseAndFrame(SaveableRecord):
    """The phase an SLM last displayed and the frame a camera last captured.

    Both devices keep their last pattern and frame (:attr:`~.SLM.last_phase`
    and :attr:`~.Camera.last_capture`), so the pair is still there after a
    routine raises. The frame shows the phase when it was captured after the
    phase was displayed (:attr:`frame_follows_phase`).

    Attributes:
        phase: The phase in radians that the SLM last displayed through
            :meth:`~.SLM.set_phase`, without the corrections, or None.
        phase_timestamp: When the SLM displayed the phase, or None.
        capture: The last frame of the camera with the settings it was captured
            at, or None.
    """

    phase: NDArray | None
    phase_timestamp: datetime | None
    capture: CapturedFrame | None

    @classmethod
    def from_devices(cls, slm: object, camera: object) -> PhaseAndFrame:
        """Record the last phase of ``slm`` and the last frame of ``camera``.

        Args:
            slm: The SLM, native or a driver that
                :func:`~hologradpy.hardware.as_native.as_slm` wraps.
            camera: The camera, native or a driver that
                :func:`~hologradpy.hardware.as_native.as_camera` wraps.
        """
        slm = as_slm(slm)
        return cls(
            phase=slm.last_phase,
            phase_timestamp=slm.last_phase_timestamp,
            capture=as_camera(camera).last_capture,
        )

    @property
    def frame_follows_phase(self) -> bool:
        """Whether the frame was captured after the SLM displayed the phase, so
        it shows that phase. False when either is missing.
        """
        if self.capture is None or self.phase_timestamp is None:
            return False
        return self.capture.timestamp >= self.phase_timestamp

    def visualizer(self) -> PhaseAndFrameVisualizer:
        """The visualizer that renders this record."""
        return PhaseAndFrameVisualizer(self)


class PhaseAndFrameVisualizer(BaseVisualizer):
    """Draw the phase of a :class:`PhaseAndFrame` beside its frame.

    The phase is wrapped into one cycle. The frame is drawn in counts per frame
    on the full scale of the camera, with its overexposed pixels in
    ``OVEREXPOSED_COLOR``. The title of the frame gives its exposure, gain and
    peak, and marks a frame captured before the phase was displayed.
    """

    def __init__(self, data: PhaseAndFrame) -> None:
        self.data = data

    def default_layout(self) -> PlotLayout:
        phase = self.data.phase
        capture = self.data.capture
        # A top margin of 0.9 inches holds the three lines of the frame's
        # title.
        layout = PlotLayout(margins=(0.12, 0.12, 0.9, 0.18))
        layout.add_row(
            [
                GridCell(
                    "phase",
                    aspect=_aspect(phase),
                    colorbar=phase is not None,
                    colorbar_label="Phase [rad]"
                    if phase is not None
                    else None,
                ),
                GridCell(
                    "frame",
                    aspect=_aspect(None if capture is None else capture.frame),
                    colorbar=capture is not None,
                    colorbar_label="Counts per frame"
                    if capture is not None
                    else None,
                ),
            ]
        )
        return layout

    def panels(self) -> dict[str, Panel]:
        return {"phase": self._phase_panel, "frame": self._frame_panel}

    def _phase_panel(self, axs: Axes) -> ScalarMappable | None:
        if self.data.phase is None:
            return _draw_missing(
                axs, "SLM phase", "No phase displayed by set_phase."
            )
        timestamp = self.data.phase_timestamp
        displayed = (
            "an unknown time"
            if timestamp is None
            else format_time_of_day(timestamp)
        )
        return self.draw_image(
            axs,
            # The SLM displays the phase wrapped into one cycle.
            np.mod(np.asarray(self.data.phase, dtype=np.float64), 2 * np.pi),
            cmap=PHASE_CMAP,
            vmin=0.0,
            vmax=2 * np.pi,
            title=f"SLM phase, displayed at {displayed}",
        )

    def _frame_panel(self, axs: Axes) -> ScalarMappable | None:
        capture = self.data.capture
        if capture is None:
            return _draw_missing(
                axs, "Camera frame", "No frame captured by get_image."
            )
        frame = capture.mean_frame
        overexposed = capture.overexposed_pixels
        mappable = self.draw_image(
            axs,
            frame,
            cmap=INTENSITY_CMAP,
            vmin=0.0,
            vmax=capture.max_pixel_value,
            title=self._frame_title(capture, float(frame.max()), overexposed),
        )
        if overexposed.any():
            axs.imshow(
                np.ma.masked_where(~overexposed, overexposed),
                cmap=ListedColormap([OVEREXPOSED_COLOR]),
                vmin=0,
                vmax=1,
                interpolation="nearest",
            )
        return mappable

    def _frame_title(
        self,
        capture: CapturedFrame,
        peak: float,
        overexposed: NDArray[np.bool_],
    ) -> str:
        """The capture time, the settings, the peak and the overexposed pixels
        of the frame, one line each.
        """
        captured = (
            f"Camera frame, captured at "
            f"{format_time_of_day(capture.timestamp)}"
        )
        if (
            self.data.phase_timestamp is not None
            and not self.data.frame_follows_phase
        ):
            captured += ", before the phase"
        if capture.averaging > 1:
            captured += f", mean of {capture.averaging}"
        settings = (
            f"exposure {capture.exposure:.3e} s, gain {capture.gain:.2f} dB, "
            f"peak {peak:.0f} of {capture.max_pixel_value}"
        )
        count = int(overexposed.sum())
        if count == 0:
            saturation = "no pixel overexposed"
        elif count == 1:
            saturation = "1 pixel overexposed (red)"
        else:
            saturation = f"{count} pixels overexposed (red)"
        return f"{captured}\n{settings}\n{saturation}"


def _aspect(image: NDArray | None) -> float:
    """The height over the width of ``image``, or 1 for None."""
    if image is None:
        return 1.0
    height, width = np.shape(image)[-2:]
    return height / width


def _draw_missing(axs: Axes, title: str, message: str) -> None:
    """Leave an empty panel titled ``title`` that states ``message``."""
    axs.set_xticks([])
    axs.set_yticks([])
    axs.set_title(title)
    axs.text(
        0.5, 0.5, message, ha="center", va="center", transform=axs.transAxes
    )
