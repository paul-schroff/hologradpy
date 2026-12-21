"""The Markers tab of the beam profiler's window."""

from __future__ import annotations

from collections.abc import Sequence

from pyqtgraph.Qt import QtCore, QtWidgets

from .markers import _Marker


class _MarkersTab:
    """The Markers tab of the profiler's window: Mark beam..., the Show markers
    box, the table of markers, the buttons that remove, save and load them, and
    the Offset from box.

    Attributes:
        widget: The tab.
        mark_beam: Mark beam..., which marks the beam's centre.
        markers_shown: The Show markers box.
        marker_table: The table of markers. Each row holds a marker's box and
            description, its x and y in micrometres, and its time of day.
        marker_items: The items of each row of the table.
        remove_button: Remove, which deletes the selected markers.
        save_button: Save..., which saves the markers to a file.
        load_button: Load..., which loads markers from a file.
        offset_from: The Offset from box, which lists None and then each
            marker.
    """

    def __init__(self) -> None:
        self.mark_beam = QtWidgets.QPushButton(
            "Mark beam\N{HORIZONTAL ELLIPSIS}"
        )
        self.mark_beam.setEnabled(False)
        self.markers_shown = QtWidgets.QCheckBox("Show markers")
        self.markers_shown.setChecked(True)
        self.marker_table = QtWidgets.QTableWidget(0, 4)
        self.marker_table.setHorizontalHeaderLabels(
            (
                "Description",
                "x (\N{MICRO SIGN}m)",
                "y (\N{MICRO SIGN}m)",
                "Time",
            )
        )
        self.marker_items: list[list[QtWidgets.QTableWidgetItem]] = []
        vertical = self.marker_table.verticalHeader()
        header = self.marker_table.horizontalHeader()
        # A table view makes its vertical and horizontal headers when it is
        # made.
        assert vertical is not None and header is not None
        vertical.setVisible(False)
        self.marker_table.setAlternatingRowColors(True)
        self.marker_table.setShowGrid(False)
        header.setSectionResizeMode(
            QtWidgets.QHeaderView.ResizeMode.ResizeToContents
        )
        header.setSectionResizeMode(
            0, QtWidgets.QHeaderView.ResizeMode.Stretch
        )
        self.marker_table.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.remove_button = QtWidgets.QPushButton("Remove")
        self.save_button = QtWidgets.QPushButton("Save\N{HORIZONTAL ELLIPSIS}")
        self.load_button = QtWidgets.QPushButton("Load\N{HORIZONTAL ELLIPSIS}")
        buttons = QtWidgets.QHBoxLayout()
        for button in (self.remove_button, self.save_button, self.load_button):
            buttons.addWidget(button)
        # The box lists None and each marker. Its index less 1 is the chosen
        # row.
        self.offset_from = QtWidgets.QComboBox()
        self.offset_from.addItem("None")
        self.offset_from.setToolTip(
            "The marker that the beam's offset is measured from"
        )
        offset = QtWidgets.QHBoxLayout()
        offset.addWidget(QtWidgets.QLabel("Offset from"))
        offset.addWidget(self.offset_from, stretch=1)
        top = QtWidgets.QHBoxLayout()
        top.addWidget(self.mark_beam)
        top.addWidget(self.markers_shown)
        self.widget = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(self.widget)
        layout.addLayout(top)
        layout.addWidget(self.marker_table)
        layout.addLayout(buttons)
        layout.addLayout(offset)

    @property
    def offset_row(self) -> int | None:
        """The row of the marker that the Offset from box chooses, or None."""
        index = self.offset_from.currentIndex()
        return index - 1 if index > 0 else None

    @property
    def selected_rows(self) -> set[int]:
        """The rows selected in the table."""
        return {index.row() for index in self.marker_table.selectedIndexes()}

    def show(self, markers: Sequence[_Marker], offset_row: int | None) -> None:
        """List ``markers`` in the table and in the Offset from box, and choose
        the marker in ``offset_row`` in the box. The Time cell can't be edited,
        and hovering over it shows the date and time.

        - If ``offset_row`` is None, or past the last marker, choose None.
        """
        states = QtCore.Qt.CheckState
        table = self.marker_table
        table.blockSignals(True)
        table.setRowCount(len(markers))
        self.marker_items = []
        for row, marker in enumerate(markers):
            items = [
                QtWidgets.QTableWidgetItem(text)
                for text in _marker_cells(marker)
            ]
            shown = states.Checked if marker.shown else states.Unchecked
            items[0].setCheckState(shown)
            time = items[3]
            time.setFlags(time.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
            if marker.time is not None:
                time.setToolTip(f"{marker.time:%Y-%m-%d %H:%M:%S}")
            for column, item in enumerate(items):
                table.setItem(row, column, item)
            self.marker_items.append(items)
        table.blockSignals(False)
        box = self.offset_from
        box.blockSignals(True)
        box.clear()
        box.addItems(["None", *(marker.description for marker in markers)])
        chosen = offset_row is not None and offset_row < len(markers)
        box.setCurrentIndex(offset_row + 1 if chosen else 0)
        box.blockSignals(False)

    def show_marker(self, row: int, marker: _Marker) -> None:
        """Show ``marker`` in the table's ``row`` and in the Offset from box. A
        cell that shows other text than the marker's, such as an edited
        position that isn't a number, gets the marker's text back.
        """
        table = self.marker_table
        table.blockSignals(True)
        for item, text in zip(self.marker_items[row], _marker_cells(marker)):
            if item.text() != text:
                item.setText(text)
        table.blockSignals(False)
        self.offset_from.setItemText(row + 1, marker.description)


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
