"""The controls beside the image of the beam profiler's window."""

from __future__ import annotations

import json
import math
from collections.abc import Collection, Mapping
from dataclasses import asdict
from functools import partial
from pathlib import Path

from pyqtgraph.Qt import QtCore, QtWidgets

from ..hardware import CameraOrientation
from ..visualizer import INTENSITY_CMAP
from .camera_settings import _EXPOSURE_DECIMALS, _TURNS
from .fitting import _BOX_RADII, _FITS, _PARAMETERS, _PEAK_FRACTION, _SHAPES
from .timed_series import _number

# The Colormap box's matplotlib colormaps, HoloGradPy's intensity colormap first.
_COLORMAPS = (
    INTENSITY_CMAP,
    "inferno",
    "magma",
    "plasma",
    "cividis",
    "gray",
    "turbo",
    "jet",
)
# Default autoexposure target fraction of full scale.
_SET_FRACTION = 0.9
# The most frames an update averages.
_MAX_AVERAGING = 100
# The width of the controls beside the image, in screen pixels.
_CONTROLS_WIDTH = 330
# Parameters that only the Parameters table lists, by key: label, unit, and the unit's
# size in SI units.
_TABLE_ONLY = {
    "beam_radius_along": ("Radius along", "\N{MICRO SIGN}m", 1e-6),
    "beam_radius_across": ("Radius across", "\N{MICRO SIGN}m", 1e-6),
    "offset": ("Offset", "counts", 1.0),
}
# Labels of the radii in _TABLE_ONLY as diameters.
_TABLE_DIAMETERS = {
    "beam_radius_along": "Diameter along",
    "beam_radius_across": "Diameter across",
}


class _ControlsMixin:
    """The controls beside the image of the profiler's window, with their Camera,
    Fitting and Settings tabs.

    Its methods read these attributes from the window's other parts:

    - The cameras: ``_openers``, ``_opened``, ``_camera_open``, ``_camera`` and
      ``_camera_name``.
    - The fits: ``_fit``, ``_functions``, ``_values`` and ``_held``.
    - The recording: ``_recording`` and ``_series_page``.
    - The Markers tab's ``_markers_shown``.
    - The image's fitted ellipse, ``_ellipse``.
    """

    def _build_panel(self):
        """Return the panel beside the image: the click buttons, the Camera, Fitting,
        Markers and Settings tabs, the fit's numbers and the status.
        """
        self._track_button = QtWidgets.QPushButton("Track spot")
        self._marker_button = QtWidgets.QPushButton("Add marker\N{HORIZONTAL ELLIPSIS}")
        self._lines_button = QtWidgets.QPushButton("Profile lines")
        clicks = QtWidgets.QHBoxLayout()
        for button in (self._track_button, self._marker_button, self._lines_button):
            button.setCheckable(True)
            clicks.addWidget(button)
        for button, other in (
            (self._track_button, self._marker_button),
            (self._marker_button, self._track_button),
        ):
            button.toggled.connect(
                self._guarded(partial(self._release_other, other=other))
            )
        self._lines_button.toggled.connect(self._guarded(self._show_lines))
        tabs = QtWidgets.QTabWidget()
        # The style sheet finds these tabs by their name, and draws their pages on a
        # rounded card.
        tabs.setObjectName("panel_tabs")
        tabs.addTab(self._build_camera_tab(), "Camera")
        tabs.addTab(self._build_fitting_tab(), "Fitting")
        tabs.addTab(self._build_markers_tab(), "Markers")
        tabs.addTab(self._build_settings_tab(), "Settings")
        # The style sheet sets the tabs on the card's top edge, so each page starts
        # 18 px down, 9 px more than Qt's default.
        for index in range(tabs.count()):
            page = tabs.widget(index).layout()
            margins = page.contentsMargins()
            margins.setTop(18)
            page.setContentsMargins(margins)
        self._numbers = QtWidgets.QLabel()
        self._numbers.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self._numbers.setWordWrap(True)
        self._status = QtWidgets.QLabel()
        self._status.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self._status.setWordWrap(True)
        panel = QtWidgets.QWidget()
        panel.setFixedWidth(_CONTROLS_WIDTH)
        layout = QtWidgets.QVBoxLayout(panel)
        layout.addLayout(clicks)
        layout.addWidget(tabs)
        layout.addWidget(self._numbers)
        layout.addWidget(self._status)
        layout.addStretch(1)
        return panel

    def _build_camera_tab(self):
        """Return the Camera tab: the colormap, the colour range, the frames averaged,
        the exposure, the gain, and the buttons that act on the camera.
        """
        self._colormaps = QtWidgets.QComboBox()
        self._colormaps.addItems(_COLORMAPS)
        self._colormaps.setCurrentText(INTENSITY_CMAP)
        self._colormaps.currentTextChanged.connect(self._guarded(self._set_colormap))
        self._auto_levels = QtWidgets.QCheckBox("Auto")
        self._auto_levels.setToolTip(
            "Span the colours to the frame's brightest pixel, not to full scale"
        )
        self._auto_levels.toggled.connect(self._guarded(self._show_levels))
        self._log_levels = QtWidgets.QCheckBox("Log")
        self._log_levels.setToolTip(
            "Show the image and the inset on a log scale, from 1 count up"
        )
        self._log_levels.toggled.connect(self._guarded(self._redraw_frame))
        colour_range = QtWidgets.QHBoxLayout()
        colour_range.addWidget(self._auto_levels)
        colour_range.addWidget(self._log_levels)
        colour_range.addStretch(1)
        self._averaging = QtWidgets.QSpinBox()
        self._averaging.setRange(1, _MAX_AVERAGING)
        self._exposure = QtWidgets.QDoubleSpinBox()
        self._exposure.setDecimals(_EXPOSURE_DECIMALS)
        self._exposure.setSuffix(" ms")
        self._exposure.setStepType(
            QtWidgets.QAbstractSpinBox.StepType.AdaptiveDecimalStepType
        )
        self._gain = QtWidgets.QDoubleSpinBox()
        self._gain.setDecimals(1)
        self._gain.setSuffix(" dB")
        for box, slot in (
            (self._exposure, self._set_exposure),
            (self._gain, self._set_gain),
        ):
            # A typed value counts once Enter is pressed or the box loses focus.
            box.setKeyboardTracking(False)
            box.valueChanged.connect(self._guarded(slot))
        self._continuous = QtWidgets.QCheckBox("Continuous autoexposure")
        self._continuous.toggled.connect(self._guarded(self._set_controls_enabled))
        self._follow = QtWidgets.QCheckBox("Follow beam")
        self._autoexpose_button = QtWidgets.QPushButton("Autoexpose")
        self._autoexpose_button.clicked.connect(self._guarded(self._autoexpose))
        self._run = QtWidgets.QPushButton("Stop")
        self._run.clicked.connect(self._guarded(self._stop_or_start))
        capture = QtWidgets.QPushButton("Capture image")
        capture.clicked.connect(self._guarded(self._capture))
        tab = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(tab)
        form.addRow("Colormap", self._colormaps)
        form.addRow("Colour range", colour_range)
        form.addRow("Frames averaged", self._averaging)
        form.addRow("Exposure", self._exposure)
        form.addRow("Gain", self._gain)
        self._gain_label = form.labelForField(self._gain)
        form.addRow(self._continuous)
        form.addRow(self._follow)
        form.addRow(self._autoexpose_button)
        buttons = QtWidgets.QHBoxLayout()
        buttons.addWidget(self._run)
        buttons.addWidget(capture)
        form.addRow(buttons)
        return tab

    def _build_fitting_tab(self):
        """Return the Fitting tab: the Fit beam box, the fit, the Parameters table, the
        RMS plateau, the Diameters box, the Residual box and the Show ellipse box.
        """
        self._fit_beam = QtWidgets.QCheckBox("Fit beam")
        self._fit_beam.setChecked(True)
        self._fit_beam.toggled.connect(self._guarded(self._set_fitting))
        self._fits = QtWidgets.QComboBox()
        self._fits.addItems(_FITS + tuple(self._functions))
        self._fits.currentTextChanged.connect(self._guarded(self._set_fit))
        table = QtWidgets.QTableWidget(0, 3)
        table.setHorizontalHeaderLabels(("Parameter", "Value", "Fit"))
        table.verticalHeader().setVisible(False)
        table.setAlternatingRowColors(True)
        table.setShowGrid(False)
        header = table.horizontalHeader()
        header.setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeMode.Stretch)
        # The table is as tall as its rows, so the tab shows them all, and no taller.
        # The Value column takes the table's width, so no scroll bar is needed, and Qt
        # leaves room for one unless it is off.
        table.setSizeAdjustPolicy(
            QtWidgets.QAbstractScrollArea.SizeAdjustPolicy.AdjustToContents
        )
        table.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Preferred, QtWidgets.QSizePolicy.Policy.Fixed
        )
        table.setHorizontalScrollBarPolicy(
            QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        table.cellChanged.connect(self._guarded(self._edit_parameter))
        self._parameter_table = table
        self._rms_width = QtWidgets.QDoubleSpinBox()
        self._rms_width.setDecimals(1)
        self._rms_width.setSuffix(" \N{MICRO SIGN}m")
        # At 0, the box shows "Fitted", and the RMS error covers the fitted plateau.
        self._rms_width.setSpecialValueText("Fitted")
        # A typed width counts once Enter is pressed or the box loses focus.
        self._rms_width.setKeyboardTracking(False)
        self._diameters = QtWidgets.QCheckBox("Diameters")
        self._diameters.setToolTip(
            "Give the beam's 1/e\N{SUPERSCRIPT TWO} diameters, twice its radii"
        )
        self._diameters.toggled.connect(self._guarded(self._show_sizes))
        self._residual_shown = QtWidgets.QCheckBox("Residual")
        self._residual_shown.setToolTip("Show the frame less the fit on the image")
        self._residual_shown.toggled.connect(self._guarded(self._redraw_frame))
        self._ellipse_shown = QtWidgets.QCheckBox("Show ellipse")
        self._ellipse_shown.setChecked(True)
        self._ellipse_shown.setToolTip(
            "Draw the fitted 1/e\N{SUPERSCRIPT TWO} ellipse on the image"
        )
        self._ellipse_shown.toggled.connect(self._guarded(self._ellipse.setVisible))
        tab = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(tab)
        form.addRow(self._fit_beam)
        form.addRow("Fit", self._fits)
        form.addRow(self._parameter_table)
        form.addRow("RMS plateau", self._rms_width)
        form.addRow(self._diameters)
        form.addRow(self._residual_shown)
        form.addRow(self._ellipse_shown)
        self._show_parameters()
        return tab

    def _build_settings_tab(self):
        """Return the Settings tab: the Camera box, the open camera's device line, the
        Turn box, the flips, the fit's limits, and the buttons that save and load the
        settings.
        """
        self._cameras = QtWidgets.QComboBox()
        self._cameras.addItems(list(self._openers))
        self._cameras.currentTextChanged.connect(self._guarded(self._choose_camera))
        self._device_line = QtWidgets.QLabel()
        self._device_line.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self._device_line.setWordWrap(True)
        self._turn = QtWidgets.QComboBox()
        self._turn.addItems([f"{turn}\N{DEGREE SIGN}" for turn in _TURNS])
        self._turn.setToolTip("Counterclockwise, before the flips")
        self._turn.currentIndexChanged.connect(self._guarded(self._reorient))
        self._flip_lr = QtWidgets.QCheckBox("Flip left\N{EN DASH}right")
        self._flip_ud = QtWidgets.QCheckBox("Flip up\N{EN DASH}down")
        flips = QtWidgets.QHBoxLayout()
        for flip in (self._flip_lr, self._flip_ud):
            flip.toggled.connect(self._guarded(self._reorient))
            flips.addWidget(flip)
        # The fit's limits, which each update reads.
        self._peak_fraction = QtWidgets.QSpinBox()
        self._set_fraction = QtWidgets.QSpinBox()
        for box, (low, high), fraction in (
            (self._peak_fraction, (1, 90), _PEAK_FRACTION),
            (self._set_fraction, (10, 90), _SET_FRACTION),
        ):
            box.setRange(low, high)
            box.setValue(round(100 * fraction))
            box.setSuffix(" % of full scale")
        self._box_radii = QtWidgets.QDoubleSpinBox()
        self._box_radii.setDecimals(1)
        self._box_radii.setRange(1.0, 10.0)
        self._box_radii.setSingleStep(0.5)
        self._box_radii.setValue(_BOX_RADII)
        self._box_radii.setSuffix(" radii")
        self._box_radii.valueChanged.connect(self._guarded(self._show_box))
        for box, tip in (
            (self._peak_fraction, "The least a beam's peak rises above the background"),
            (self._box_radii, "How far a Gaussian beam's box reaches from its centre"),
            (self._set_fraction, "Where both kinds of autoexposure put the peak"),
        ):
            box.setToolTip(tip)
            # A typed value counts once Enter is pressed or the box loses focus.
            box.setKeyboardTracking(False)
        save_settings = QtWidgets.QPushButton("Save settings\N{HORIZONTAL ELLIPSIS}")
        save_settings.clicked.connect(self._guarded(self._save_settings))
        self._load_settings_button = QtWidgets.QPushButton(
            "Load settings\N{HORIZONTAL ELLIPSIS}"
        )
        self._load_settings_button.clicked.connect(self._guarded(self._load_settings))
        settings_buttons = QtWidgets.QHBoxLayout()
        settings_buttons.addWidget(save_settings)
        settings_buttons.addWidget(self._load_settings_button)
        tab = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(tab)
        form.addRow("Camera", self._cameras)
        form.addRow(self._device_line)
        form.addRow("Turn", self._turn)
        form.addRow(flips)
        form.addRow("No beam below", self._peak_fraction)
        form.addRow("Gaussian box", self._box_radii)
        form.addRow("Autoexpose to", self._set_fraction)
        form.addRow(settings_buttons)
        return tab

    def _table_rows(self) -> list[tuple[str, str, float]]:
        """Return the Parameters table's rows for the chosen fit: each parameter's key,
        its label, and the factor from its shown value to its stored value.
        """
        function = self._functions.get(self._fit)
        if function is not None:
            return [(name, name, 1.0) for name in function.parameters]
        diameters = self._diameters.isChecked()
        return [(key, *_table_label(key, diameters)) for key in _PARAMETERS[self._fit]]

    def _show_parameters(self) -> None:
        """List the chosen fit's parameters in the Parameters table, with their values
        and Fit boxes. A held parameter's value can be edited, and a parameter's box can
        be unticked once it has a value.
        """
        table = self._parameter_table
        rows = self._table_rows()
        values, held = self._values[self._fit], self._held[self._fit]
        flags = QtCore.Qt.ItemFlag
        states = QtCore.Qt.CheckState
        table.blockSignals(True)
        table.setRowCount(len(rows))
        for row, (key, text, scale) in enumerate(rows):
            label = QtWidgets.QTableWidgetItem(text)
            label.setFlags(flags.ItemIsEnabled)
            shown = _parameter_text(values[key] / scale) if key in values else ""
            value = QtWidgets.QTableWidgetItem(shown)
            if key in held:
                value.setFlags(
                    flags.ItemIsEnabled | flags.ItemIsSelectable | flags.ItemIsEditable
                )
            else:
                value.setFlags(flags.ItemIsEnabled)
            box = QtWidgets.QTableWidgetItem()
            if key in values:
                box.setFlags(flags.ItemIsEnabled | flags.ItemIsUserCheckable)
            else:
                box.setFlags(flags.ItemIsEnabled)
            box.setCheckState(states.Unchecked if key in held else states.Checked)
            for column, item in enumerate((label, value, box)):
                table.setItem(row, column, item)
        table.blockSignals(False)

    def _show_parameter_values(self) -> None:
        """Show the last fit's values of the fitted parameters in the Parameters table,
        and let their boxes be unticked.
        """
        flags = QtCore.Qt.ItemFlag
        values, held = self._values[self._fit], self._held[self._fit]
        table = self._parameter_table
        table.blockSignals(True)
        for row, (key, _, scale) in enumerate(self._table_rows()):
            if key in values and key not in held:
                table.item(row, 1).setText(_parameter_text(values[key] / scale))
                table.item(row, 2).setFlags(
                    flags.ItemIsEnabled | flags.ItemIsUserCheckable
                )
        table.blockSignals(False)

    def _edit_parameter(self, row: int, column: int) -> None:
        """Take a change of the Parameters table's ``row``: its Fit box, or its typed
        value.
        """
        key, _, scale = self._table_rows()[row]
        item = self._parameter_table.item(row, column)
        held = self._held[self._fit]
        if column == 2:
            if item.checkState() == QtCore.Qt.CheckState.Checked:
                held.discard(key)
            else:
                held.add(key)
        elif column == 1:
            try:
                value = float(item.text())
            except ValueError:
                value = math.nan
            if math.isfinite(value):
                self._values[self._fit][key] = value * scale
        self._show_parameters()

    def _fixed(self) -> dict[str, float]:
        """Return the values of the chosen fit's held parameters by their keys, in the
        table's order. The window's own fits hold them in SI units.
        """
        values, held = self._values[self._fit], self._held[self._fit]
        return {key: values[key] for key, _, _ in self._table_rows() if key in held}

    def _set_controls_enabled(self, *_) -> None:
        """Grey out the controls that a recording holds fixed while it runs, and the
        exposure and the gain while continuous autoexposure runs.
        """
        free = self._recording is None
        fitting = self._fit_beam.isChecked()
        camera_open = self._camera_open
        page = self._series_page
        for control in (
            self._peak_fraction,
            self._box_radii,
            self._set_fraction,
            self._fit_beam,
            self._averaging,
            self._continuous,
            page.rate,
            page.duration,
        ):
            control.setEnabled(free)
        for control in (self._fits, self._parameter_table):
            control.setEnabled(free and fitting)
        for control in (self._track_button, self._follow):
            control.setEnabled(fitting)
        for control in (
            self._cameras,
            self._autoexpose_button,
            self._load_settings_button,
        ):
            control.setEnabled(free and camera_open)
        for control in (self._turn, self._flip_lr, self._flip_ud):
            control.setEnabled(free and camera_open and self._opened is not None)
        self._rms_width.setEnabled(free and fitting and self._fit in _SHAPES)
        manual = free and camera_open and not self._continuous.isChecked()
        self._exposure.setEnabled(manual)
        self._gain.setEnabled(manual)
        page.record.setEnabled((camera_open and fitting) or not free)
        page.record.setText("Record" if free else "Stop")

    def _settings(self) -> dict:
        """Return the window's settings by their keys in a settings file."""
        return {
            "camera": self._camera_name,
            "turn": asdict(self._turn_box_orientation()),
            "exposure_milliseconds": self._exposure.value(),
            "gain_decibels": self._gain.value(),
            "frames_averaged": self._averaging.value(),
            "continuous_autoexposure": self._continuous.isChecked(),
            "autoexpose_fraction": self._set_fraction.value() / 100,
            "peak_fraction": self._peak_fraction.value() / 100,
            "box_radii": self._box_radii.value(),
            "fit_beam": self._fit_beam.isChecked(),
            "fit": self._fit,
            "fixed": self._fixed(),
            "rms_width_micrometres": self._rms_width.value(),
            "diameters": self._diameters.isChecked(),
            "residual": self._residual_shown.isChecked(),
            "ellipse_shown": self._ellipse_shown.isChecked(),
            "follow_beam": self._follow.isChecked(),
            "colormap": self._colormaps.currentText(),
            "auto_colour_range": self._auto_levels.isChecked(),
            "log_colours": self._log_levels.isChecked(),
            "markers_shown": self._markers_shown.isChecked(),
        }

    def _save_settings(self, *_) -> None:
        """Save the window's settings as JSON, to the file that a save dialog
        chooses.
        """
        # Before the dialog, since the window keeps updating behind it.
        settings = self._settings()
        path = self._ask_save(
            "Save the settings", "settings", "settings", ".json", "JSON (*.json)"
        )
        if path is None:
            return
        try:
            path.write_text(json.dumps(settings, indent=2), encoding="utf-8")
        except OSError as error:
            self._warn(f"Saving the settings failed: {error}")

    def _load_settings(self, *_) -> None:
        """Set the window to the settings of a JSON file that an open dialog chooses.
        Open the file's camera first, then turn it, then set its exposure and gain and
        the other controls.

        - If the file holds no settings for this window, show a warning, and change
          nothing.
        - If the file's camera fails to open, keep the open camera, and change nothing
          else.
        - If the camera can't be reoriented, leave its Turn box at 0 degrees.
        """
        path = self._ask_open("Load settings", "settings", "JSON (*.json)")
        if path is None:
            return
        parameters = {fit: _PARAMETERS[fit] for fit in _FITS}
        parameters.update(
            (name, function.parameters) for name, function in self._functions.items()
        )
        try:
            settings = _read_settings(path, self._openers, parameters)
        except (OSError, ValueError, KeyError, TypeError) as error:
            self._warn(f"{path.name} holds no settings for this window: {error}")
            return
        if settings["camera"] != self._camera_name:
            self._choose_camera(settings["camera"])
            if self._camera_name != settings["camera"]:
                return
        turn = settings["turn"]
        if self._opened is not None and turn != self._turn_box_orientation():
            self._set_turn_boxes(turn)
            self._reorient()
        self._exposure.setValue(settings["exposure_milliseconds"])
        # A camera without gain has a gain box from 0 to 0, so its gain stays at 0.
        self._gain.setValue(settings["gain_decibels"])
        self._averaging.setValue(settings["frames_averaged"])
        self._set_fraction.setValue(round(100 * settings["autoexpose_fraction"]))
        self._peak_fraction.setValue(round(100 * settings["peak_fraction"]))
        self._box_radii.setValue(settings["box_radii"])
        self._rms_width.setValue(settings["rms_width_micrometres"])
        self._colormaps.setCurrentText(settings["colormap"])
        for box, key in (
            (self._continuous, "continuous_autoexposure"),
            (self._fit_beam, "fit_beam"),
            (self._diameters, "diameters"),
            (self._residual_shown, "residual"),
            (self._ellipse_shown, "ellipse_shown"),
            (self._follow, "follow_beam"),
            (self._auto_levels, "auto_colour_range"),
            (self._log_levels, "log_colours"),
            (self._markers_shown, "markers_shown"),
        ):
            box.setChecked(settings[key])
        fit = settings["fit"]
        self._fits.setCurrentText(fit)
        self._held[fit] = set(settings["fixed"])
        self._values[fit].update(settings["fixed"])
        self._show_parameters()


def _read_settings(
    path: Path, cameras: Collection[str], parameters: Mapping[str, tuple[str, ...]]
) -> dict:
    """Return the settings of the settings file ``path``, checked against the window's
    ``cameras`` and the ``parameters`` of each of its fits.

    Raises:
        OSError: The file can't be read.
        ValueError: The file isn't JSON, or names a camera, a turn, a fit, a parameter
            or a colormap that the window doesn't have, or holds a number that isn't
            finite.
        KeyError: The file lacks a setting.
        TypeError: A setting can't be read as its type.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    turn = data["turn"]
    settings = {
        "camera": str(data["camera"]),
        "turn": CameraOrientation(
            str(turn["rot"]), bool(turn["fliplr"]), bool(turn["flipud"])
        ),
        "fit": str(data["fit"]),
        "fixed": {
            str(key): float(value) for key, value in dict(data["fixed"]).items()
        },
        "colormap": str(data["colormap"]),
        "frames_averaged": int(data["frames_averaged"]),
    }
    for key in (
        "exposure_milliseconds",
        "gain_decibels",
        "autoexpose_fraction",
        "peak_fraction",
        "box_radii",
        "rms_width_micrometres",
    ):
        settings[key] = float(data[key])
    for key in (
        "continuous_autoexposure",
        "fit_beam",
        "diameters",
        "residual",
        "ellipse_shown",
        "follow_beam",
        "auto_colour_range",
        "log_colours",
        "markers_shown",
    ):
        settings[key] = bool(data[key])
    if settings["camera"] not in cameras:
        raise ValueError(f"the Camera box has no {settings['camera']!r}")
    if settings["turn"].rot not in _TURNS:
        raise ValueError(f"the Turn box has no {settings['turn'].rot!r}")
    fit = settings["fit"]
    if fit not in parameters:
        raise ValueError(f"the Fit box has no {fit!r}")
    for key in settings["fixed"]:
        if key not in parameters[fit]:
            raise ValueError(f"{fit} has no parameter {key!r}")
    if settings["colormap"] not in _COLORMAPS:
        raise ValueError(f"the Colormap box has no {settings['colormap']!r}")
    numbers = [value for value in settings.values() if isinstance(value, float)]
    numbers.extend(settings["fixed"].values())
    if not all(math.isfinite(number) for number in numbers):
        raise ValueError("a number isn't finite")
    return settings


def _parameter_text(value: float) -> str:
    """Return a parameter's value as the Parameters table shows it, to 6 significant
    figures.
    """
    return f"{value:.6g}"


def _table_label(key: str, diameters: bool) -> tuple[str, float]:
    """Return the label of the parameter ``key`` of one of the window's own fits, with
    its unit, and the factor from its shown value to its value in SI units.

    - If ``diameters`` is True, label a 1/e^2 radius as a diameter, shown at twice its
      value.
    """
    if key in _TABLE_ONLY:
        label, unit, scale = _TABLE_ONLY[key]
        if diameters and key in _TABLE_DIAMETERS:
            label, scale = _TABLE_DIAMETERS[key], scale / 2
    else:
        label, unit, scale = _number(key, diameters)
    return f"{label} ({unit})", scale
