"""The cameras of the beam profiler's window: opening and closing them, and
their orientation.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import ExitStack
from dataclasses import replace

import numpy as np
from numpy.typing import NDArray

from ..hardware import Camera, CameraOrientation, as_camera
from ..hardware.camera import CameraData

# The Turn box's counterclockwise turns, in degrees, as CameraOrientation names
# them.
_TURNS = ("0", "90", "180", "270")


class _Cameras:
    """The cameras of the profiler's window: the open camera, the orientation
    it opened in, and the geometry of the frames shown.

    :meth:`open` sets :attr:`camera`, :attr:`opened` and :attr:`geometry`.

    Attributes:
        openers: The functions that open each camera, by name.
        owned: Whether the window opened the cameras, and closes them.
        name: The camera's name in the Camera box. Before a camera opens, the
            first camera's name.
        is_open: Whether the camera is open. Stop closes a camera that the
            window opened.
        closing: The exit stack that puts the camera back as it opened, and
            closes it if the window opened it.
        camera: The open camera, or the last camera that was open.
        opened: The orientation the camera opened in, which the Turn box and
            the flips count from, or None if the camera can't be reoriented.
        geometry: The geometry of the frames shown, which the clicks, the
            profile lines, the box, the inset and the records read. Once Stop
            has closed the camera, the camera can be mounted otherwise.
    """

    def __init__(
        self, camera: Camera | Mapping[str, Callable[[], Camera]]
    ) -> None:
        """Keep the cameras, with none open.

        Args:
            camera: The camera, or a mapping of names to functions that each
                open a camera. The window closes the cameras of a mapping, and
                leaves a camera passed in open.

        Raises:
            ValueError: ``camera`` is an empty mapping.
        """
        if isinstance(camera, Mapping):
            self.openers = dict(camera)
            self.owned = True
        else:
            passed = as_camera(camera)
            name = getattr(passed, "name", type(passed).__name__)
            self.openers = {name: lambda: passed}
            self.owned = False
        if not self.openers:
            raise ValueError(
                "profile_beam got an empty mapping, and no camera."
            )
        self.name = next(iter(self.openers))
        self.is_open = False
        self.closing = ExitStack()

    def open(self, name: str) -> None:
        """Open the camera called ``name``, and take the geometry of its
        frames. Later, :attr:`closing` puts the camera back as it opened, and
        closes it if the window opened it.

        - If the camera fails, close it in the same way, and raise the error.
        """
        with ExitStack() as stack:
            camera = self._open_restorable(name, stack)
            self.geometry = CameraData.from_camera(camera)
            self.is_open = True
            self.closing = stack.pop_all()

    def reopen(
        self, turn: CameraOrientation, exposure: float, gain: float
    ) -> None:
        """Open the camera that Stop closed, mounted with ``turn`` from the
        orientation it opened in, at the ``exposure`` in seconds and the
        ``gain`` in dB. Keep the geometry of the frames shown.

        - If the camera can't be reoriented, leave it as it opened.
        - If the camera has no gain, leave its gain as it is.
        - If the camera fails, close it as :meth:`open` does, and raise the
          error.
        """
        with ExitStack() as stack:
            camera = self._open_restorable(self.name, stack)
            if self.opened is not None and turn != CameraOrientation():
                camera.set_orientation(turn.compose(self.opened))
            camera.set_exposure(exposure)
            if camera.gain_bounds is not None:
                camera.set_gain(gain)
            self.is_open = True
            self.closing = stack.pop_all()

    def _open_restorable(self, name: str, stack: ExitStack) -> Camera:
        """Open the camera called ``name``, and return it. ``stack`` puts the
        camera back as it opened, and closes it if the window opened it.
        """
        camera = as_camera(self.openers[name]())
        if self.owned:
            stack.callback(camera.close)
        stack.enter_context(camera.preserve_settings(full_sensor=True))
        self.camera, self.name, self.opened = camera, name, camera.orientation
        return camera

    def close(self) -> None:
        """Put the camera back as it opened, and close it if the window opened
        it.
        """
        self.closing.close()
        self.is_open = False

    def reorient(
        self, turn: CameraOrientation
    ) -> tuple[CameraOrientation, CameraOrientation]:
        """Mount the camera with ``turn`` from the orientation it opened in,
        take the geometry of its frames, and return its orientations before and
        after.

        Raises:
            NotImplementedError: The camera can't be reoriented.
        """
        camera = self.camera
        before, opened = camera.orientation, self.opened
        if before is None or opened is None:
            raise NotImplementedError(f"{self.name} reports no orientation.")
        after = turn.compose(opened)
        camera.set_orientation(after)
        self.geometry = CameraData.from_camera(camera)
        return before, after

    def take_frame(
        self, averaging: int
    ) -> tuple[NDArray[np.float64], CameraData]:
        """Return a frame that averages ``averaging`` frames, and the geometry
        of the frames shown at the frame's exposure and gain.
        """
        camera = self.camera
        frame = camera.get_averaged_image(averaging=averaging)
        capture = camera.last_capture
        assert capture is not None
        return frame, replace(
            self.geometry, exposure=capture.exposure, gain=capture.gain
        )
