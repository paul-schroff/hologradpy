"""The markers of the beam profiler's window, and their file."""

from __future__ import annotations

import json
import math
from collections.abc import Collection
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

import numpy as np

from ..grids import metres_to_pixel, pixel_to_metres
from ..hardware import Camera, CameraOrientation


@dataclass(frozen=True)
class _Marker:
    """A marker on the sensor.

    Attributes:
        description: The marker's description.
        x: The marker's x in metres from the sensor's centre.
        y: The marker's y in metres from the sensor's centre, with y up.
        shown: Whether the marker's box in the table is ticked. The window
            draws a marker only while its box is ticked.
        time: When the marker was placed, to the second, or None.
    """

    description: str
    x: float
    y: float
    shown: bool = True
    time: datetime | None = None


class _MarkerList:
    """The markers of the profiler's window: the open camera's, those of each
    camera that was open before, and the marker that the beam's offset is
    measured from.

    Attributes:
        markers: The open camera's markers, in the table's order.
        by_camera: The markers of each camera that was open before, by the
            camera's name, where they show with the Turn box at 0 degrees and
            the flips unticked.
        offset_row: The row of the marker that the beam's offset is measured
            from, or None.
    """

    def __init__(self) -> None:
        self.markers: list[_Marker] = []
        self.by_camera: dict[str, list[_Marker]] = {}
        self.offset_row: int | None = None

    @property
    def offset_marker(self) -> _Marker | None:
        """The marker that the beam's offset is measured from, or None."""
        row = self.offset_row
        if row is None or not 0 <= row < len(self.markers):
            return None
        return self.markers[row]

    @property
    def default_description(self) -> str:
        """The first "Beam N" that no marker holds, for the New marker
        dialog.
        """
        taken = {marker.description for marker in self.markers}
        number = 1
        while f"Beam {number}" in taken:
            number += 1
        return f"Beam {number}"

    def add(self, marker: _Marker) -> None:
        """Add ``marker`` after the others."""
        self.markers.append(marker)

    def replace(self, row: int, marker: _Marker) -> None:
        """Put ``marker`` in place of the marker in ``row``."""
        self.markers[row] = marker

    def remove(self, rows: Collection[int]) -> None:
        """Delete the markers in ``rows``, and keep the offset on its marker.

        - If the offset's marker is deleted, measure the offset from none.
        """
        chosen = self.offset_row
        if chosen is not None:
            above = sum(row < chosen for row in rows)
            self.offset_row = None if chosen in rows else chosen - above
        self.markers = [
            marker
            for row, marker in enumerate(self.markers)
            if row not in rows
        ]

    def load(self, markers: list[_Marker]) -> None:
        """Replace the markers with ``markers``, and measure the offset from
        none.
        """
        self.markers = markers
        self.offset_row = None

    def keep(self, name: str, markers: list[_Marker]) -> None:
        """Keep ``markers`` for the camera called ``name``, where they show
        with the Turn box at 0 degrees and the flips unticked.
        """
        self.by_camera[name] = markers

    def take(self, name: str) -> None:
        """Take the markers kept for the camera called ``name``, or none, and
        measure the offset from none.
        """
        self.load(self.by_camera.get(name, []))

    def reorient(
        self,
        camera: Camera,
        before: CameraOrientation,
        after: CameraOrientation,
    ) -> None:
        """Move the markers from where their points of ``camera``'s sensor show
        in orientation ``before`` to where they show in ``after``.
        """
        self.markers = _reoriented(self.markers, camera, before, after)


def _markers_json(markers: list[_Marker]) -> str:
    """Return the content of a markers file: each of ``markers`` with its
    description, its position in micrometres, its box and its time.
    """
    data = {
        "markers": [
            {
                "description": marker.description,
                "x_micrometres": marker.x / 1e-6,
                "y_micrometres": marker.y / 1e-6,
                "shown": marker.shown,
                "time": None
                if marker.time is None
                else marker.time.isoformat(),
            }
            for marker in markers
        ]
    }
    return json.dumps(data, indent=2)


def _read_markers(path: Path) -> list[_Marker]:
    """Return the markers of the markers file ``path``.

    - If a marker has no "shown", tick its box.
    - If a marker's "time" is missing or null, give it no time.

    Raises:
        OSError: The file can't be read.
        ValueError: The file isn't JSON, or a position isn't a finite number,
            or a time isn't in ISO format.
        KeyError: The file lacks its markers, or a marker lacks a description
            or a coordinate of its position.
        TypeError: A marker isn't a JSON object, or a value can't be read as
            its type.
        OverflowError: A number is too large for its type.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    markers = []
    for entry in data["markers"]:
        if not isinstance(entry, dict):
            raise TypeError("a marker isn't a JSON object")
        time = entry.get("time")
        marker = _Marker(
            str(entry["description"]),
            float(entry["x_micrometres"]) * 1e-6,
            float(entry["y_micrometres"]) * 1e-6,
            bool(entry.get("shown", True)),
            None if time is None else datetime.fromisoformat(time),
        )
        if not (math.isfinite(marker.x) and math.isfinite(marker.y)):
            raise ValueError("a marker's position isn't finite")
        markers.append(marker)
    return markers


def _reoriented(
    markers: list[_Marker],
    camera: Camera,
    before: CameraOrientation,
    after: CameraOrientation,
) -> list[_Marker]:
    """Return ``markers``, each moved from where its point of ``camera``'s
    sensor shows in frames in orientation ``before`` to where it shows in
    frames in ``after``.
    """
    points = _reoriented_points(
        [(marker.x, marker.y) for marker in markers], camera, before, after
    )
    return [
        replace(marker, x=x, y=y) for marker, (x, y) in zip(markers, points)
    ]


def _reoriented_points(
    points: list[tuple[float, float]],
    camera: Camera,
    before: CameraOrientation,
    after: CameraOrientation,
) -> list[tuple[float, float]]:
    """Return the ``(x, y)`` ``points`` in metres, each moved from where its
    point of ``camera``'s sensor shows in frames in orientation ``before`` to
    where it shows in frames in ``after``.

    Raises:
        NotImplementedError: ``camera`` reports no orientation.
    """
    mounted = camera.orientation
    if mounted is None:
        raise NotImplementedError(
            f"{type(camera).__name__} reports no orientation."
        )
    height, width = camera.sensor_resolution
    pitch = camera.pixel_size
    # The raw sensor's (height, width), and its pitch (y, x).
    if mounted.swaps_axes():
        raw_shape, raw_pitch = (width, height), pitch[::-1]
    else:
        raw_shape, raw_pitch = (height, width), pitch

    def frames(
        orientation: CameraOrientation,
    ) -> tuple[tuple[float, float], tuple[int, int]]:
        """Return the pitch and the (height, width) of frames in
        ``orientation``.
        """
        if orientation.swaps_axes():
            return raw_pitch[::-1], raw_shape[::-1]
        return raw_pitch, raw_shape

    # Each matrix takes the (column, row, 1) of a pixel of the raw sensor to
    # its (column, row) in the frames.
    shown_before, shown_after = (
        before.matrix(raw_shape),
        after.matrix(raw_shape),
    )
    pitch_before, shape_before = frames(before)
    pitch_after, shape_after = frames(after)
    moved = []
    for point in points:
        pixel = metres_to_pixel(point, pitch_before, shape_before)
        raw = np.linalg.solve(
            shown_before[:, :2], np.subtract(pixel, shown_before[:, 2])
        )
        column, row = shown_after[:, :2] @ raw + shown_after[:, 2]
        x, y = pixel_to_metres((column, row), pitch_after, shape_after)
        moved.append((float(x), float(y)))
    return moved
