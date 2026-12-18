"""The markers of the beam profiler's window, and its Markers tab."""

from __future__ import annotations

import html
import json
import math
from dataclasses import dataclass, replace
from datetime import datetime

import numpy as np
import pyqtgraph as pg
from numpy.typing import NDArray
from pyqtgraph.Qt import QtCore, QtWidgets

from ..grids import metres_to_pixel, pixel_to_metres
from ..hardware import Camera, CameraOrientation
from ..profiles.gaussian import GaussianBeam
from .fitting import _Line, _TopHat
from .image_view import _CYAN
from .panel_text import _micrometres, _table


def _offset_text(beam: GaussianBeam | _TopHat | _Line, marker: _Marker) -> str:
    """Return the centre of the fitted ``beam`` less the position of ``marker``,
    along x and y, as an HTML table.
    """
    rows = (
        ("x", _micrometres(beam.shift_x - marker.x)),
        ("y", _micrometres(beam.shift_y - marker.y)),
    )
    return _table(f"Offset from {html.escape(marker.description)}", rows)


@dataclass(frozen=True)
class _Marker:
    """A marker on the sensor.

    Attributes:
        description: The marker's description.
        x: The marker's x in metres from the sensor's centre.
        y: The marker's y in metres from the sensor's centre, with y up.
        shown: Whether the marker's box in the table is ticked. The window draws a
            marker only while its box is ticked.
        time: When the marker was placed, to the second, or None.
    """

    description: str
    x: float
    y: float
    shown: bool = True
    time: datetime | None = None


class _MarkersMixin:
    """The markers of the profiler's window, and its Markers tab.

    Its methods read these attributes from the window's other parts:

    - The open camera: ``_camera`` and ``_opened``.
    - The last fit's beam: ``_beam``.
    - The image's items: ``_plot``, ``_marker_crosses``, ``_marker_labels``,
      ``_inset``, ``_inset_markers`` and ``_inset_labels``.
    - The window's widget, ``_widget``.
    """

    def _build_markers_tab(self):
        """Return the Markers tab: Mark beam..., the Show markers box, the table of
        markers, the buttons that remove, save and load them, and the Offset from box.
        """
        self._mark_beam = QtWidgets.QPushButton("Mark beam\N{HORIZONTAL ELLIPSIS}")
        self._mark_beam.setEnabled(False)
        self._mark_beam.clicked.connect(self._guarded(self._mark_beam_centre))
        self._markers_shown = QtWidgets.QCheckBox("Show markers")
        self._markers_shown.setChecked(True)
        self._markers_shown.toggled.connect(self._guarded(self._draw_markers))
        self._marker_table = QtWidgets.QTableWidget(0, 4)
        self._marker_table.setHorizontalHeaderLabels(
            ("Description", "x (\N{MICRO SIGN}m)", "y (\N{MICRO SIGN}m)", "Time")
        )
        self._marker_table.verticalHeader().setVisible(False)
        self._marker_table.setAlternatingRowColors(True)
        self._marker_table.setShowGrid(False)
        header = self._marker_table.horizontalHeader()
        header.setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.Stretch)
        self._marker_table.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows
        )
        self._marker_table.cellChanged.connect(self._guarded(self._edit_marker))
        buttons = QtWidgets.QHBoxLayout()
        for text, slot in (
            ("Remove", self._remove_markers),
            ("Save\N{HORIZONTAL ELLIPSIS}", self._save_markers),
            ("Load\N{HORIZONTAL ELLIPSIS}", self._load_markers),
        ):
            button = QtWidgets.QPushButton(text)
            button.clicked.connect(self._guarded(slot))
            buttons.addWidget(button)
        # The box lists None and each marker. Its index less 1 is the chosen row.
        self._offset_from = QtWidgets.QComboBox()
        self._offset_from.addItem("None")
        self._offset_from.setToolTip(
            "The marker that the beam's offset is measured from"
        )
        self._offset_from.currentIndexChanged.connect(self._guarded(self._show_numbers))
        offset = QtWidgets.QHBoxLayout()
        offset.addWidget(QtWidgets.QLabel("Offset from"))
        offset.addWidget(self._offset_from, stretch=1)
        top = QtWidgets.QHBoxLayout()
        top.addWidget(self._mark_beam)
        top.addWidget(self._markers_shown)
        tab = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(tab)
        layout.addLayout(top)
        layout.addWidget(self._marker_table)
        layout.addLayout(buttons)
        layout.addLayout(offset)
        return tab

    def _unturned_markers(self) -> list[_Marker]:
        """Return the open camera's markers as they show in the orientation the camera
        opened in, with the Turn box at 0 degrees and the flips unticked.

        - If the camera can't be reoriented, return the markers as they are.
        """
        if self._opened is None:
            return list(self._markers)
        shown = self._turn_box_orientation().compose(self._opened)
        if shown == self._opened:
            return list(self._markers)
        return _reoriented(self._markers, self._camera, shown, self._opened)

    def _mark_beam_centre(self, *_) -> None:
        """Ask for a description, and add a marker at the beam's centre as it was when
        the button was pressed.
        """
        beam = self._beam
        if beam is not None:
            self._add_marker(beam.shift_x, beam.shift_y)

    def _add_marker(self, x: float, y: float) -> None:
        """Ask for a description, and add a marker with it at ``(x, y)`` in metres, with
        the time the dialog opened. The dialog offers the first "Beam N" that no marker
        holds.

        - If the dialog is cancelled, add nothing.
        """
        time = datetime.now().replace(microsecond=0)
        taken = {marker.description for marker in self._markers}
        number = 1
        while f"Beam {number}" in taken:
            number += 1
        description, accepted = QtWidgets.QInputDialog.getText(
            self._widget,
            "New marker",
            "Description",
            QtWidgets.QLineEdit.EchoMode.Normal,
            f"Beam {number}",
        )
        if accepted:
            self._markers.append(_Marker(description, x, y, time=time))
            self._show_markers()

    def _show_markers(self) -> None:
        """List the markers in the table and in the Offset from box, and draw them. The
        Time cell can't be edited, and hovering over it shows the date and time.
        """
        states = QtCore.Qt.CheckState
        table = self._marker_table
        table.blockSignals(True)
        table.setRowCount(len(self._markers))
        for row, marker in enumerate(self._markers):
            for column, text in enumerate(_marker_cells(marker)):
                table.setItem(row, column, QtWidgets.QTableWidgetItem(text))
            shown = states.Checked if marker.shown else states.Unchecked
            table.item(row, 0).setCheckState(shown)
            time = table.item(row, 3)
            time.setFlags(time.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
            if marker.time is not None:
                time.setToolTip(f"{marker.time:%Y-%m-%d %H:%M:%S}")
        table.blockSignals(False)
        box = self._offset_from
        chosen = box.currentIndex()
        box.blockSignals(True)
        box.clear()
        box.addItems(["None", *(marker.description for marker in self._markers)])
        box.setCurrentIndex(chosen if 0 < chosen <= len(self._markers) else 0)
        box.blockSignals(False)
        self._draw_markers()
        self._show_numbers()

    def _choose_offset(self, row: int | None) -> None:
        """Choose the marker in ``row`` of the table, or None, in the Offset from box,
        and leave the fit's numbers as they are.
        """
        self._offset_from.blockSignals(True)
        self._offset_from.setCurrentIndex(0 if row is None else row + 1)
        self._offset_from.blockSignals(False)

    def _offset_marker(self) -> _Marker | None:
        """Return the marker the Offset from box chooses, or None."""
        row = self._offset_from.currentIndex() - 1
        return self._markers[row] if 0 <= row < len(self._markers) else None

    def _draw_markers(self, *_) -> None:
        """Draw each ticked marker as a cyan cross with its description, on the image
        and in the inset.

        - If the Show markers box is unticked, draw none.
        """
        shown = self._markers_shown.isChecked()
        markers = [marker for marker in self._markers if shown and marker.shown]
        x = [marker.x / 1e-6 for marker in markers]
        y = [marker.y / 1e-6 for marker in markers]
        self._marker_crosses.setData(x, y)
        self._inset_markers.setData(x, y)
        for view, labels in (
            (self._plot, self._marker_labels),
            (self._inset, self._inset_labels),
        ):
            for label in labels:
                view.removeItem(label)
            labels.clear()
            for marker, marker_x, marker_y in zip(markers, x, y):
                label = pg.TextItem(marker.description, color=_CYAN, anchor=(0, 1))
                label.setPos(marker_x, marker_y)
                view.addItem(label)
                labels.append(label)

    def _edit_marker(self, row: int, column: int) -> None:
        """Take an edited cell of the table into its marker, and draw the markers. The
        description's cell holds the marker's box.

        - If an edited position isn't a finite number, put the old one back.
        """
        marker = self._markers[row]
        item = self._marker_table.item(row, column)
        if column == 0:
            shown = item.checkState() == QtCore.Qt.CheckState.Checked
            marker = replace(marker, description=item.text(), shown=shown)
        else:
            try:
                value = float(item.text()) * 1e-6
            except ValueError:
                value = math.nan
            if math.isfinite(value):
                marker = replace(marker, **{"x" if column == 1 else "y": value})
        self._markers[row] = marker
        text = _marker_cells(marker)[column]
        if item.text() != text:
            self._marker_table.blockSignals(True)
            item.setText(text)
            self._marker_table.blockSignals(False)
        self._offset_from.setItemText(row + 1, marker.description)
        self._draw_markers()
        self._show_numbers()

    def _remove_markers(self, *_) -> None:
        """Delete the markers selected in the table."""
        rows = {index.row() for index in self._marker_table.selectedIndexes()}
        chosen = self._offset_from.currentIndex() - 1
        if chosen >= 0:
            above = sum(row < chosen for row in rows)
            self._choose_offset(None if chosen in rows else chosen - above)
        self._markers = [
            marker for row, marker in enumerate(self._markers) if row not in rows
        ]
        self._show_markers()

    def _save_markers(self, *_) -> None:
        """Save the markers' descriptions, positions, boxes and times as JSON, to the
        file that a save dialog chooses. The positions are in micrometres from the
        sensor's centre, with y up.
        """
        path = self._ask_save(
            "Save the markers", "markers", "markers", ".json", "JSON (*.json)"
        )
        if path is None:
            return
        data = {
            "markers": [
                {
                    "description": marker.description,
                    "x_micrometres": marker.x / 1e-6,
                    "y_micrometres": marker.y / 1e-6,
                    "shown": marker.shown,
                    "time": None if marker.time is None else marker.time.isoformat(),
                }
                for marker in self._markers
            ]
        }
        try:
            path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except OSError as error:
            self._warn(f"Saving the markers failed: {error}")

    def _load_markers(self, *_) -> None:
        """Replace the markers with those of a JSON file that an open dialog chooses,
        and set the Offset from box to None.

        - If a marker has no "shown", tick its box.
        - If a marker's "time" is missing or null, give it no time.
        - If the file holds no markers, show a warning, and keep the markers.
        """
        path = self._ask_open("Load markers", "markers", "JSON (*.json)")
        if path is None:
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            markers = []
            for entry in data["markers"]:
                time = entry.get("time")
                markers.append(
                    _Marker(
                        str(entry["description"]),
                        float(entry["x_micrometres"]) * 1e-6,
                        float(entry["y_micrometres"]) * 1e-6,
                        bool(entry.get("shown", True)),
                        None if time is None else datetime.fromisoformat(time),
                    )
                )
        except (OSError, ValueError, KeyError, TypeError) as error:
            self._warn(f"{path.name} holds no markers: {error}")
            return
        self._markers = markers
        self._choose_offset(None)
        self._show_markers()


def _marker_cells(marker: _Marker) -> tuple[str, str, str, str]:
    """Return the table's cells for ``marker``: its description, its x and y in
    micrometres to a tenth, and its time of day.

    - If the marker has no time, leave its time's cell empty.
    """
    return (
        marker.description,
        f"{marker.x / 1e-6:.1f}",
        f"{marker.y / 1e-6:.1f}",
        "" if marker.time is None else f"{marker.time:%H:%M:%S}",
    )


def _reoriented(
    markers: list[_Marker],
    camera: Camera,
    before: CameraOrientation,
    after: CameraOrientation,
) -> list[_Marker]:
    """Return ``markers``, each moved from where its point of ``camera``'s sensor shows
    in frames in orientation ``before`` to where it shows in frames in ``after``.
    """
    height, width = camera.sensor_resolution
    pitch = np.asarray(camera.pixel_size, dtype=float)
    # The raw sensor's (height, width), and its pitch (y, x).
    if camera.orientation.swaps_axes():
        raw_shape, raw_pitch = (width, height), pitch[::-1]
    else:
        raw_shape, raw_pitch = (height, width), pitch

    def frames(
        orientation: CameraOrientation,
    ) -> tuple[NDArray[np.float64], tuple[int, int]]:
        """Return the pitch and the (height, width) of frames in ``orientation``."""
        if orientation.swaps_axes():
            return raw_pitch[::-1], raw_shape[::-1]
        return raw_pitch, raw_shape

    # Each matrix takes the (column, row, 1) of a pixel of the raw sensor to its
    # (column, row) in the frames.
    shown_before, shown_after = before.matrix(raw_shape), after.matrix(raw_shape)
    pitch_before, shape_before = frames(before)
    pitch_after, shape_after = frames(after)
    moved = []
    for marker in markers:
        pixel = metres_to_pixel((marker.x, marker.y), pitch_before, shape_before)
        raw = np.linalg.solve(
            shown_before[:, :2], np.subtract(pixel, shown_before[:, 2])
        )
        column, row = shown_after[:, :2] @ raw + shown_after[:, 2]
        x, y = pixel_to_metres((column, row), pitch_after, shape_after)
        moved.append(replace(marker, x=float(x), y=float(y)))
    return moved
