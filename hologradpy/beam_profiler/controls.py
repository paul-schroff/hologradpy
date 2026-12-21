"""The controls beside the image of the beam profiler's window."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from functools import partial

from pyqtgraph.Qt import QtCore, QtWidgets

from ..hardware import CameraOrientation
from ..visualizer import INTENSITY_CMAP
from .cameras import _TURNS
from .fitting import _BOX_RADII, _PEAK_FRACTION
from .image_view import _ImageOptions
from .settings import _COLORMAPS, _MAX_AVERAGING
from .timed_series import _number
from .tracking import _FitLimits

# Default autoexposure target fraction of full scale.
_SET_FRACTION = 0.9
# Decimals of the exposure box in milliseconds, to the microsecond.
_EXPOSURE_DECIMALS = 3
# The width of the controls beside the image, in screen pixels.
_CONTROLS_WIDTH = 330
# Parameters that only the Parameters table lists, by key: label, unit, and the
# unit's size in SI units.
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


class _Controls:
    """The controls beside the image of the profiler's window: the click
    buttons, the Camera, Fitting, Markers and Settings tabs, the fit's numbers
    and the status.

    Attributes:
        widget: The panel that holds the controls.
        track_button: Track spot, which starts the fit at a clicked spot.
        marker_button: Add marker..., which adds a marker at a clicked point.
        lines_button: Profile lines, which shows the profiles along two lines
            that a click crosses.
        colormaps: The Colormap box.
        auto_levels: The Auto box of the colour range.
        log_levels: The Log box of the colour range.
        averaging: The Frames averaged box.
        exposure: The exposure box, in milliseconds.
        gain: The gain box, in dB.
        gain_label: The gain box's label.
        continuous: The Continuous autoexposure box.
        follow: The Follow beam box.
        autoexpose_button: Autoexpose.
        run_button: Stop, which shows Start while the updates are halted.
        capture_button: Capture image.
        fit_beam: The Fit beam box.
        fits: The Fit box.
        parameter_table: The Parameters table.
        rms_width: The RMS plateau box, in micrometres, at 0 for the fitted
            plateau.
        diameters: The Diameters box.
        residual_shown: The Residual box.
        ellipse_shown: The Show ellipse box.
        camera_box: The Camera box.
        device_line: The open camera's device line.
        turn: The Turn box.
        flip_lr: The left-right flip box.
        flip_ud: The up-down flip box.
        peak_fraction: The No beam below box, in percent of full scale.
        box_radii: The Gaussian box, in the beam's radii.
        set_fraction: The Autoexpose to box, in percent of full scale.
        save_settings_button: Save settings...
        load_settings_button: Load settings...
        numbers: The fit's numbers.
        status: The status line.
        table_rows: The Parameters table's rows: each parameter's key, its
            label, and the factor from its shown value to its stored value.
        parameter_items: The value item and the Fit box item of each row of the
            Parameters table.
    """

    def __init__(
        self,
        guarded: Callable[[Callable[..., None]], Callable[..., None]],
        markers_tab: QtWidgets.QWidget,
        camera_names: Sequence[str],
        fit_names: Sequence[str],
    ) -> None:
        """Build the panel beside the image: the click buttons, the Camera,
        Fitting, Markers and Settings tabs, the fit's numbers and the status.

        Args:
            guarded: The window's wrapper of a slot, which closes the window on
                an exception. It wraps the slots that connect the controls to
                each other.
            markers_tab: The Markers tab.
            camera_names: The names of the cameras, for the Camera box.
            fit_names: The names of the fits, for the Fit box.
        """
        self.table_rows: list[tuple[str, str, float]] = []
        self.parameter_items: list[
            tuple[QtWidgets.QTableWidgetItem, QtWidgets.QTableWidgetItem]
        ] = []
        self.track_button = QtWidgets.QPushButton("Track spot")
        self.marker_button = QtWidgets.QPushButton(
            "Add marker\N{HORIZONTAL ELLIPSIS}"
        )
        self.lines_button = QtWidgets.QPushButton("Profile lines")
        clicks = QtWidgets.QHBoxLayout()
        for button in (
            self.track_button,
            self.marker_button,
            self.lines_button,
        ):
            button.setCheckable(True)
            clicks.addWidget(button)
        for button, other in (
            (self.track_button, self.marker_button),
            (self.marker_button, self.track_button),
        ):
            button.toggled.connect(
                guarded(partial(self._release_other, other=other))
            )
        tabs = QtWidgets.QTabWidget()
        # The style sheet finds these tabs by their name, and draws their pages
        # on a rounded card.
        tabs.setObjectName("panel_tabs")
        for page, label in (
            (self._build_camera_tab(), "Camera"),
            (self._build_fitting_tab(fit_names), "Fitting"),
            (markers_tab, "Markers"),
            (self._build_settings_tab(camera_names), "Settings"),
        ):
            # The style sheet sets the tabs on the card's top edge, so each
            # page starts 18 px down, 9 px more than Qt's default.
            page.setContentsMargins(0, 9, 0, 0)
            tabs.addTab(page, label)
        self.numbers = QtWidgets.QLabel()
        self.numbers.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.numbers.setWordWrap(True)
        self.status = QtWidgets.QLabel()
        self.status.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.status.setWordWrap(True)
        self.widget = QtWidgets.QWidget()
        self.widget.setFixedWidth(_CONTROLS_WIDTH)
        layout = QtWidgets.QVBoxLayout(self.widget)
        layout.addLayout(clicks)
        layout.addWidget(tabs)
        layout.addWidget(self.numbers)
        layout.addWidget(self.status)
        layout.addStretch(1)

    def _build_camera_tab(self) -> QtWidgets.QWidget:
        """Return the Camera tab: the colormap, the colour range, the frames
        averaged, the exposure, the gain, and the buttons that act on the
        camera.
        """
        self.colormaps = QtWidgets.QComboBox()
        self.colormaps.addItems(_COLORMAPS)
        self.colormaps.setCurrentText(INTENSITY_CMAP)
        self.auto_levels = QtWidgets.QCheckBox("Auto")
        self.auto_levels.setToolTip(
            "Span the colours to the frame's brightest pixel, not to full "
            "scale"
        )
        self.log_levels = QtWidgets.QCheckBox("Log")
        self.log_levels.setToolTip(
            "Show the image and the inset on a log scale, from 1 count up"
        )
        colour_range = QtWidgets.QHBoxLayout()
        colour_range.addWidget(self.auto_levels)
        colour_range.addWidget(self.log_levels)
        colour_range.addStretch(1)
        self.averaging = QtWidgets.QSpinBox()
        self.averaging.setRange(1, _MAX_AVERAGING)
        self.exposure = QtWidgets.QDoubleSpinBox()
        self.exposure.setDecimals(_EXPOSURE_DECIMALS)
        self.exposure.setSuffix(" ms")
        self.exposure.setStepType(
            QtWidgets.QAbstractSpinBox.StepType.AdaptiveDecimalStepType
        )
        self.gain = QtWidgets.QDoubleSpinBox()
        self.gain.setDecimals(1)
        self.gain.setSuffix(" dB")
        for box in (self.exposure, self.gain):
            # A typed value counts once Enter is pressed or the box loses
            # focus.
            box.setKeyboardTracking(False)
        self.continuous = QtWidgets.QCheckBox("Continuous autoexposure")
        self.follow = QtWidgets.QCheckBox("Follow beam")
        self.autoexpose_button = QtWidgets.QPushButton("Autoexpose")
        self.run_button = QtWidgets.QPushButton("Stop")
        self.capture_button = QtWidgets.QPushButton("Capture image")
        tab = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(tab)
        form.addRow("Colormap", self.colormaps)
        form.addRow("Colour range", colour_range)
        form.addRow("Frames averaged", self.averaging)
        form.addRow("Exposure", self.exposure)
        self.gain_label = QtWidgets.QLabel("Gain")
        self.gain_label.setBuddy(self.gain)
        form.addRow(self.gain_label, self.gain)
        form.addRow(self.continuous)
        form.addRow(self.follow)
        form.addRow(self.autoexpose_button)
        buttons = QtWidgets.QHBoxLayout()
        buttons.addWidget(self.run_button)
        buttons.addWidget(self.capture_button)
        form.addRow(buttons)
        return tab

    def _build_fitting_tab(
        self, fit_names: Sequence[str]
    ) -> QtWidgets.QWidget:
        """Return the Fitting tab: the Fit beam box, the fit, the Parameters
        table, the RMS plateau, the Diameters box, the Residual box and the
        Show ellipse box.
        """
        self.fit_beam = QtWidgets.QCheckBox("Fit beam")
        self.fit_beam.setChecked(True)
        self.fits = QtWidgets.QComboBox()
        self.fits.addItems(fit_names)
        table = QtWidgets.QTableWidget(0, 3)
        table.setHorizontalHeaderLabels(("Parameter", "Value", "Fit"))
        vertical, header = table.verticalHeader(), table.horizontalHeader()
        # A table view makes its vertical and horizontal headers when it is
        # made.
        assert vertical is not None and header is not None
        vertical.setVisible(False)
        table.setAlternatingRowColors(True)
        table.setShowGrid(False)
        header.setSectionResizeMode(
            QtWidgets.QHeaderView.ResizeMode.ResizeToContents
        )
        header.setSectionResizeMode(
            1, QtWidgets.QHeaderView.ResizeMode.Stretch
        )
        # The table is as tall as its rows, so the tab shows them all, and no
        # taller. The Value column takes the table's width, so no scroll bar is
        # needed, and Qt leaves room for one unless it is off.
        table.setSizeAdjustPolicy(
            QtWidgets.QAbstractScrollArea.SizeAdjustPolicy.AdjustToContents
        )
        table.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Preferred,
            QtWidgets.QSizePolicy.Policy.Fixed,
        )
        table.setHorizontalScrollBarPolicy(
            QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.parameter_table = table
        self.rms_width = QtWidgets.QDoubleSpinBox()
        self.rms_width.setDecimals(1)
        self.rms_width.setSuffix(" \N{MICRO SIGN}m")
        # At 0, the box shows "Fitted", and the RMS error covers the fitted
        # plateau.
        self.rms_width.setSpecialValueText("Fitted")
        # A typed width counts once Enter is pressed or the box loses focus.
        self.rms_width.setKeyboardTracking(False)
        self.diameters = QtWidgets.QCheckBox("Diameters")
        self.diameters.setToolTip(
            "Give the beam's 1/e\N{SUPERSCRIPT TWO} diameters, twice its radii"
        )
        self.residual_shown = QtWidgets.QCheckBox("Residual")
        self.residual_shown.setToolTip(
            "Show the frame less the fit on the image"
        )
        self.ellipse_shown = QtWidgets.QCheckBox("Show ellipse")
        self.ellipse_shown.setChecked(True)
        self.ellipse_shown.setToolTip(
            "Draw the fitted 1/e\N{SUPERSCRIPT TWO} ellipse on the image"
        )
        tab = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(tab)
        form.addRow(self.fit_beam)
        form.addRow("Fit", self.fits)
        form.addRow(self.parameter_table)
        form.addRow("RMS plateau", self.rms_width)
        form.addRow(self.diameters)
        form.addRow(self.residual_shown)
        form.addRow(self.ellipse_shown)
        return tab

    def _build_settings_tab(
        self, camera_names: Sequence[str]
    ) -> QtWidgets.QWidget:
        """Return the Settings tab: the Camera box, the open camera's device
        line, the Turn box, the flips, the fit's limits, and the buttons that
        save and load the settings.
        """
        self.camera_box = QtWidgets.QComboBox()
        self.camera_box.addItems(list(camera_names))
        self.device_line = QtWidgets.QLabel()
        self.device_line.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self.device_line.setWordWrap(True)
        self.turn = QtWidgets.QComboBox()
        self.turn.addItems([f"{turn}\N{DEGREE SIGN}" for turn in _TURNS])
        self.turn.setToolTip("Counterclockwise, before the flips")
        self.flip_lr = QtWidgets.QCheckBox("Flip left\N{EN DASH}right")
        self.flip_ud = QtWidgets.QCheckBox("Flip up\N{EN DASH}down")
        flips = QtWidgets.QHBoxLayout()
        for flip in (self.flip_lr, self.flip_ud):
            flips.addWidget(flip)
        # The fit's limits, which each update reads.
        self.peak_fraction = QtWidgets.QSpinBox()
        self.set_fraction = QtWidgets.QSpinBox()
        for box, (low, high), fraction in (
            (self.peak_fraction, (1, 90), _PEAK_FRACTION),
            (self.set_fraction, (10, 90), _SET_FRACTION),
        ):
            box.setRange(low, high)
            box.setValue(round(100 * fraction))
            box.setSuffix(" % of full scale")
        self.box_radii = QtWidgets.QDoubleSpinBox()
        self.box_radii.setDecimals(1)
        self.box_radii.setRange(1.0, 10.0)
        self.box_radii.setSingleStep(0.5)
        self.box_radii.setValue(_BOX_RADII)
        self.box_radii.setSuffix(" radii")
        for box, tip in (
            (
                self.peak_fraction,
                "The least a beam's peak rises above the background",
            ),
            (
                self.box_radii,
                "How far a Gaussian beam's box reaches from its centre",
            ),
            (
                self.set_fraction,
                "Where both kinds of autoexposure put the peak",
            ),
        ):
            box.setToolTip(tip)
            # A typed value counts once Enter is pressed or the box loses
            # focus.
            box.setKeyboardTracking(False)
        self.save_settings_button = QtWidgets.QPushButton(
            "Save settings\N{HORIZONTAL ELLIPSIS}"
        )
        self.load_settings_button = QtWidgets.QPushButton(
            "Load settings\N{HORIZONTAL ELLIPSIS}"
        )
        settings_buttons = QtWidgets.QHBoxLayout()
        settings_buttons.addWidget(self.save_settings_button)
        settings_buttons.addWidget(self.load_settings_button)
        tab = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(tab)
        form.addRow("Camera", self.camera_box)
        form.addRow(self.device_line)
        form.addRow("Turn", self.turn)
        form.addRow(flips)
        form.addRow("No beam below", self.peak_fraction)
        form.addRow("Gaussian box", self.box_radii)
        form.addRow("Autoexpose to", self.set_fraction)
        form.addRow(settings_buttons)
        return tab

    def _release_other(
        self, pressed: bool, other: QtWidgets.QPushButton
    ) -> None:
        """Release ``other`` if its partner was ``pressed``. Track spot and Add
        marker... each arm one click, and a click does one thing.
        """
        if pressed:
            other.setChecked(False)

    @property
    def fit_limits(self) -> _FitLimits:
        """The fit's limits in No beam below, the Gaussian box and the RMS
        plateau.
        """
        width = self.rms_width.value() * 1e-6
        return _FitLimits(
            peak_fraction=self.peak_fraction.value() / 100,
            box_radii=self.box_radii.value(),
            rms_width=width if width > 0 else None,
        )

    @property
    def image_options(self) -> _ImageOptions:
        """How Fit beam, Auto, Log and Residual set the image to show a
        frame.
        """
        return _ImageOptions(
            fitting=self.fit_beam.isChecked(),
            auto_levels=self.auto_levels.isChecked(),
            log_levels=self.log_levels.isChecked(),
            residual=self.residual_shown.isChecked(),
        )

    @property
    def turn_box_orientation(self) -> CameraOrientation:
        """The orientation of the Turn box and the flip boxes."""
        return CameraOrientation(
            _TURNS[self.turn.currentIndex()],
            self.flip_lr.isChecked(),
            self.flip_ud.isChecked(),
        )

    def set_turn_boxes(self, orientation: CameraOrientation) -> None:
        """Set the Turn box and the flips to ``orientation``, and leave the
        camera's orientation as it is.
        """
        controls = (self.turn, self.flip_lr, self.flip_ud)
        for control in controls:
            control.blockSignals(True)
        self.turn.setCurrentIndex(_TURNS.index(orientation.rot))
        self.flip_lr.setChecked(orientation.fliplr)
        self.flip_ud.setChecked(orientation.flipud)
        for control in controls:
            control.blockSignals(False)

    def show_camera(
        self,
        name: str,
        device_line: str,
        exposure_bounds: tuple[float, float],
        gain_bounds: tuple[float, float] | None,
        longer_side: float,
    ) -> None:
        """Show the open camera in the Camera box and the device line, and fit
        the boxes' ranges to it.

        Args:
            name: The camera's name in the Camera box.
            device_line: The camera's device line.
            exposure_bounds: The ``(min, max)`` exposure in seconds.
            gain_bounds: The ``(min, max)`` gain in dB, or None for a camera
                without gain, which hides the gain box.
            longer_side: The sensor's longer side in metres, the RMS plateau's
                largest width.
        """
        low, high = exposure_bounds
        exposure_range = (
            max(low * 1e3, 10.0**-_EXPOSURE_DECIMALS),
            high * 1e3,
        )
        for box, (minimum, maximum) in (
            (self.exposure, exposure_range),
            (self.gain, gain_bounds or (0.0, 0.0)),
        ):
            # Unblocked, a range that clamps the box's value sets the camera.
            box.blockSignals(True)
            box.setRange(minimum, maximum)
            box.blockSignals(False)
        self.gain_label.setVisible(gain_bounds is not None)
        self.gain.setVisible(gain_bounds is not None)
        self.rms_width.setRange(0.0, longer_side / 1e-6)
        self.camera_box.blockSignals(True)
        self.camera_box.setCurrentText(name)
        self.camera_box.blockSignals(False)
        self.device_line.setText(device_line)

    def show_exposure(self, exposure: float, gain: float) -> None:
        """Show ``exposure`` in seconds and ``gain`` in dB in their boxes."""
        for box, value in ((self.exposure, exposure * 1e3), (self.gain, gain)):
            box.blockSignals(True)
            box.setValue(value)
            box.blockSignals(False)

    def show_parameters(
        self,
        keys: Sequence[str],
        user_function: bool,
        values: Mapping[str, float],
        held: Collection[str],
    ) -> None:
        """List the parameters ``keys`` of the chosen fit in the Parameters
        table, with their ``values`` and Fit boxes. A ``held`` parameter's
        value can be edited, and a parameter's box can be unticked once it has
        a value.

        - If ``user_function`` is True, label each parameter with its key, and
          show its value as it is. Otherwise, label it with its unit, and show
          a radius as a diameter while Diameters is ticked.
        """
        if user_function:
            self.table_rows = [(key, key, 1.0) for key in keys]
        else:
            diameters = self.diameters.isChecked()
            self.table_rows = [
                (key, *_table_label(key, diameters)) for key in keys
            ]
        table = self.parameter_table
        flags = QtCore.Qt.ItemFlag
        states = QtCore.Qt.CheckState
        table.blockSignals(True)
        table.setRowCount(len(self.table_rows))
        self.parameter_items = []
        for row, (key, text, scale) in enumerate(self.table_rows):
            label = QtWidgets.QTableWidgetItem(text)
            label.setFlags(flags.ItemIsEnabled)
            shown = (
                _parameter_text(values[key] / scale) if key in values else ""
            )
            value = QtWidgets.QTableWidgetItem(shown)
            if key in held:
                value.setFlags(
                    flags.ItemIsEnabled
                    | flags.ItemIsSelectable
                    | flags.ItemIsEditable
                )
            else:
                value.setFlags(flags.ItemIsEnabled)
            box = QtWidgets.QTableWidgetItem()
            if key in values:
                box.setFlags(flags.ItemIsEnabled | flags.ItemIsUserCheckable)
            else:
                box.setFlags(flags.ItemIsEnabled)
            box.setCheckState(
                states.Unchecked if key in held else states.Checked
            )
            for column, item in enumerate((label, value, box)):
                table.setItem(row, column, item)
            self.parameter_items.append((value, box))
        table.blockSignals(False)

    def show_parameter_values(
        self, values: Mapping[str, float], held: Collection[str]
    ) -> None:
        """Show the last fit's ``values`` of the parameters that aren't
        ``held`` in the Parameters table, and let their boxes be unticked.
        """
        flags = QtCore.Qt.ItemFlag
        table = self.parameter_table
        table.blockSignals(True)
        for (key, _, scale), (value, box) in zip(
            self.table_rows, self.parameter_items
        ):
            if key in values and key not in held:
                value.setText(_parameter_text(values[key] / scale))
                box.setFlags(flags.ItemIsEnabled | flags.ItemIsUserCheckable)
        table.blockSignals(False)

    def set_enabled(
        self,
        recording: bool,
        camera_open: bool,
        reorientable: bool,
        shape_fit: bool,
    ) -> None:
        """Grey out the controls that a recording holds fixed while it runs,
        and the exposure and the gain while continuous autoexposure runs.

        Args:
            recording: Whether a recording runs.
            camera_open: Whether the camera is open.
            reorientable: Whether the camera can be reoriented.
            shape_fit: Whether the chosen fit is a top hat or a line, which
                have an RMS plateau.
        """
        free = not recording
        fitting = self.fit_beam.isChecked()
        for control in (
            self.peak_fraction,
            self.box_radii,
            self.set_fraction,
            self.fit_beam,
            self.averaging,
            self.continuous,
        ):
            control.setEnabled(free)
        for control in (self.fits, self.parameter_table):
            control.setEnabled(free and fitting)
        for control in (self.track_button, self.follow):
            control.setEnabled(fitting)
        for control in (
            self.camera_box,
            self.autoexpose_button,
            self.load_settings_button,
        ):
            control.setEnabled(free and camera_open)
        for control in (self.turn, self.flip_lr, self.flip_ud):
            control.setEnabled(free and camera_open and reorientable)
        self.rms_width.setEnabled(free and fitting and shape_fit)
        manual = free and camera_open and not self.continuous.isChecked()
        self.exposure.setEnabled(manual)
        self.gain.setEnabled(manual)


def _parameter_text(value: float) -> str:
    """Return a parameter's value as the Parameters table shows it, to 6
    significant figures.
    """
    return f"{value:.6g}"


def _table_label(key: str, diameters: bool) -> tuple[str, float]:
    """Return the label of the parameter ``key`` of one of the window's own
    fits, with its unit, and the factor from its shown value to its value in SI
    units.

    - If ``diameters`` is True, label a 1/e^2 radius as a diameter, shown at
      twice its value.
    """
    if key in _TABLE_ONLY:
        label, unit, scale = _TABLE_ONLY[key]
        if diameters and key in _TABLE_DIAMETERS:
            label, scale = _TABLE_DIAMETERS[key], scale / 2
    else:
        label, unit, scale = _number(key, diameters)
    return f"{label} ({unit})", scale
