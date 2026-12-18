"""The image of the beam profiler's window, with its profiles, inset and colorbar."""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from numpy.typing import NDArray
from pyqtgraph.Qt import QtCore, QtGui

from ..grids import metres_to_pixel, pixel_to_metres
from ..profiles.gaussian import GaussianBeam
from .fitting import (
    _Analysis,
    _ellipse,
    _Line,
    _outline,
    _plateau_outline,
    _residual,
    _TopHat,
)
from .panel_text import _counts_power, _power_of_ten
from .timed_series import _match_window

# The colours of the profile lines and the markers.
_RED = (255, 50, 50)
_CYAN = (0, 230, 255)
# The colour of the fitted profiles and of the inset's outline of the view.
_GREY = (150, 150, 150)
# The width of the y profile and the height of the x profile, in screen pixels.
_PROFILE_SIZE = 180
# How long the fit's box shows after a change of the Gaussian box, in seconds.
_BOX_SECONDS = 2


class _SharedSizeAxis(pg.AxisItem):
    """An axis that takes the width, or the height, of the largest axis of its group.
    So plots one above the other with grouped y axes span the same x, and plots side by
    side with grouped x axes span the same y.
    """

    def __init__(self, orientation: str, group: list[_SharedSizeAxis]):
        # Before pyqtgraph's own setup, which sizes the axis.
        self._group = group
        group.append(self)
        super().__init__(orientation)

    def _updateWidth(self):
        # pyqtgraph's own fits the axis to its own labels.
        self._size_group()

    def _updateHeight(self):
        self._size_group()

    def _own_size(self) -> float:
        """Return the width or the height that pyqtgraph gives the axis alone."""
        if self.orientation in ("left", "right"):
            pg.AxisItem._updateWidth(self)
            return self.maximumWidth()
        pg.AxisItem._updateHeight(self)
        return self.maximumHeight()

    def _size_group(self) -> None:
        """Give each axis of the group the largest size of the group, and centre each
        axis's title.
        """
        size = max(axis._own_size() for axis in self._group)
        for axis in self._group:
            if axis.orientation in ("left", "right"):
                axis.setMinimumWidth(size)
                axis.setMaximumWidth(size)
            else:
                axis.setMinimumHeight(size)
                axis.setMaximumHeight(size)
            # pyqtgraph centres an axis's title as the axis resizes. The group's size
            # can stay the same as a title changes.
            axis.resizeEvent()


def _counts_axis(orientation: str, group: list[_SharedSizeAxis], narrow: bool = False):
    """Return an axis at ``orientation`` for a profile's counts, in the size ``group``.
    It writes the counts with the power of ten that the panel uses.
    """
    class CountsAxis(_SharedSizeAxis):
        def updateAutoSIPrefix(self):
            # pyqtgraph's own method writes an SI prefix, such as kcounts.
            power = _counts_power(max(abs(self.range[0]), abs(self.range[1])))
            self.autoSIPrefixScale = 10.0**-power
            self.labelUnitPrefix = (
                f"\N{MULTIPLICATION SIGN}{_power_of_ten(power)} " if power else ""
            )
            self._updateLabel()

        def tickSpacing(self, minVal, maxVal, size):
            if narrow:
                # Spacing the ticks for twice the range at least doubles their interval.
                maxVal = minVal + 2 * (maxVal - minVal)
            return super().tickSpacing(minVal, maxVal, size)

    return CountsAxis(orientation, group)


def _in_view(centres: NDArray[np.float64], low: float, high: float) -> slice:
    """Return the slice of the pixels with their ``centres`` from ``low`` to ``high``,
    in micrometres. The centres run up or down the sensor.

    - If no centre lies in that range, return an empty slice.
    """
    inside = np.flatnonzero((centres >= low) & (centres <= high))
    if inside.size == 0:
        return slice(0, 0)
    return slice(inside[0], inside[-1] + 1)


def _profile_plot(axis: int, image: pg.ViewBox, counts: pg.AxisItem):
    """Return the plot of a profile, with the axis ``counts`` for its counts. The plot
    shares its positions with the image's view box ``image``. ``axis`` is 0 if the
    positions run along x, or 1 if they run along y.

    The plot's A button shows the whole sensor in the image, as the image's own A
    button does, and fits the counts to the part of the profile in view.
    """
    class ProfilePlot(pg.PlotItem):
        def autoBtnClicked(self):
            # pyqtgraph's own fits the positions to the profile, and the image follows.
            image.enableAutoRange()
            self.vb.enableAutoRange(axis=1 - axis)
            self.autoBtn.hide()

    side = "left" if axis == 0 else "bottom"
    return ProfilePlot(viewBox=_profile_view_box(axis, image), axisItems={side: counts})


def _profile_view_box(axis: int, image: pg.ViewBox):
    """Return the view box of a profile, which zooms along the profile's positions
    only. ``axis`` is 0 if the positions run along x, or 1 if they run along y.

    View All in its menu shows the whole sensor in the image's view box ``image``, as
    the image's own View All does, and fits the counts to the part of the profile in
    view.
    """
    class ProfileViewBox(pg.ViewBox):
        def autoRange(self, padding=None, items=None, item=None):
            # pyqtgraph's own fits the positions to the profile, and the image follows.
            image.autoRange()
            self.enableAutoRange(axis=1 - axis)

        def updateScaleBox(self, p1, p2):
            # pyqtgraph's own box spans the drag along both axes.
            drag = self.childGroup.mapRectFromParent(QtCore.QRectF(p1, p2).normalized())
            (left, right), (bottom, top) = self.viewRange()
            if axis == 0:
                band = QtCore.QRectF(drag.left(), bottom, drag.width(), top - bottom)
            else:
                band = QtCore.QRectF(left, drag.top(), right - left, drag.height())
            self.rbScaleBox.setPos(band.topLeft())
            self.rbScaleBox.setTransform(
                QtGui.QTransform.fromScale(band.width(), band.height())
            )
            self.rbScaleBox.show()

        def showAxRect(self, ax):
            # pyqtgraph's own sets both axes, whatever setMouseEnabled allows.
            ax = ax.normalized()
            if axis == 0:
                self.setXRange(ax.left(), ax.right(), padding=0)
            else:
                self.setYRange(ax.top(), ax.bottom(), padding=0)
            self.sigRangeChangedManually.emit(self.state["mouseEnabled"])

    view_box = ProfileViewBox()
    view_box.setMouseMode(pg.ViewBox.RectMode)
    # The wheel, a right drag and a drag on an axis act on the positions only.
    view_box.setMouseEnabled(x=axis == 0, y=axis == 1)
    return view_box


class _ImageViewMixin:
    """The image of the profiler's window, with its profiles, inset and colorbar.

    Its methods read these attributes from the window's other parts:

    - The open camera: ``_camera``, ``_camera_data``, ``_sensor``, ``_sensor_x``,
      ``_sensor_y`` and ``_stride``.
    - The last update: ``_frame``, ``_analysis`` and ``_beam``.
    - The chosen fit: ``_fit`` and ``_functions``.
    - The window's ``_widget``, and the widgets of the controls and the Markers
      tab.
    """

    def _build_graphics(self):
        """Return the image, its profiles, the colorbar and the inset, in one pyqtgraph
        layout, in the window's colours.
        """
        graphics = pg.GraphicsLayoutWidget()
        # The image's y axis and the x profile's counts axis share one width, and the
        # image's x axis and the y profile's counts axis one height. So each profile
        # spans the image's positions exactly.
        widths: list[_SharedSizeAxis] = []
        heights: list[_SharedSizeAxis] = []
        self._plot = graphics.addPlot(
            row=0,
            col=0,
            axisItems={
                "left": _SharedSizeAxis("left", widths),
                "bottom": _SharedSizeAxis("bottom", heights),
            },
        )
        self._plot.setAspectLocked(True)
        self._plot.setLabel("bottom", "x (\N{MICRO SIGN}m)")
        self._plot.setLabel("left", "y (\N{MICRO SIGN}m)")
        # A drag draws a rectangle, and the view zooms onto it.
        self._plot.vb.setMouseMode(pg.ViewBox.RectMode)
        # The view fits the sensor exactly, with no margin. With a margin, a fitted
        # view overshoots the view's limits, and pyqtgraph cuts off the sensor along
        # the other axis.
        self._plot.vb.setDefaultPadding(0.0)
        self._image = pg.ImageItem(axisOrder="row-major")
        self._image.setAutoDownsample(True)
        self._saturation = pg.ImageItem(axisOrder="row-major")
        for item in (self._image, self._saturation):
            self._plot.addItem(item)
        dashed = pg.mkPen("w", style=QtCore.Qt.PenStyle.DashLine)
        self._outline = pg.PlotCurveItem(pen=dashed)
        self._ellipse = pg.PlotCurveItem(pen=pg.mkPen("w", width=1))
        plateau = pg.mkPen((255, 0, 255), width=2, style=QtCore.Qt.PenStyle.DotLine)
        self._plateau = pg.PlotCurveItem(pen=plateau)
        # The profile lines, which a click moves while Profile lines is pressed.
        self._line_x = pg.InfiniteLine(angle=0, pen=pg.mkPen(_RED))
        self._line_y = pg.InfiniteLine(angle=90, pen=pg.mkPen(_RED))
        self._marker_crosses = pg.ScatterPlotItem(
            symbol="+", size=14, pen=None, brush=pg.mkBrush(_CYAN)
        )
        for item in (
            self._outline,
            self._ellipse,
            self._plateau,
            self._line_x,
            self._line_y,
            self._marker_crosses,
        ):
            self._plot.addItem(item)
        self._line_x.setVisible(False)
        self._line_y.setVisible(False)
        self._marker_labels: list[pg.TextItem] = []
        graphics.scene().sigMouseClicked.connect(self._guarded(self._clicked))

        # The y profile stands beside the image, and the x profile lies below it.
        # Their counts axes write large counts with a power of ten, so the ticks stay
        # short. Each profile zooms along its positions only. The image's axes give the
        # positions, so the profiles show none.
        measured = pg.mkPen("w", width=2)
        fitted = pg.mkPen(_GREY, width=2, style=QtCore.Qt.PenStyle.DashLine)
        image = self._plot.vb
        self._profile_plot_y = _profile_plot(
            1, image, _counts_axis("bottom", heights, narrow=True)
        )
        graphics.addItem(self._profile_plot_y, row=0, col=1)
        self._profile_plot_y.setMaximumWidth(_PROFILE_SIZE)
        self._profile_plot_y.hideAxis("left")
        self._profile_plot_x = _profile_plot(0, image, _counts_axis("left", widths))
        graphics.addItem(self._profile_plot_x, row=1, col=0)
        self._profile_plot_x.setMaximumHeight(_PROFILE_SIZE)
        self._profile_plot_x.hideAxis("bottom")
        # The profiles share the image's positions for good. A profile that ranged
        # itself along them before the link set the image's view to its data.
        self._profile_plot_x.disableAutoRange(axis="x")
        self._profile_plot_y.disableAutoRange(axis="y")
        self._profile_plot_x.setXLink(self._plot)
        self._profile_plot_y.setYLink(self._plot)
        # Each profile's counts span the part of the profile in view.
        self._profile_plot_x.setAutoVisible(y=True)
        self._profile_plot_y.setAutoVisible(x=True)
        self._label_profiles(lines=False)
        self._profile_x = self._profile_plot_x.plot(pen=measured)
        self._fitted_x = self._profile_plot_x.plot(pen=fitted)
        self._profile_y = self._profile_plot_y.plot(pen=measured)
        self._fitted_y = self._profile_plot_y.plot(pen=fitted)
        # The plateau's extent along x and along y, on the profiles.
        self._edges_x = [pg.InfiniteLine(angle=90, pen=plateau) for _ in range(2)]
        self._edges_y = [pg.InfiniteLine(angle=0, pen=plateau) for _ in range(2)]
        for edge_x, edge_y in zip(self._edges_x, self._edges_y):
            self._profile_plot_x.addItem(edge_x)
            self._profile_plot_y.addItem(edge_y)

        # The colorbar sets the levels and the colormap of the image. Its own colormap
        # menu is off, so the Colormap box stays the one choice. The inset shows the
        # frame while the image shows the residual, so it gets its levels and its
        # colormap from _show_levels and _set_colormap.
        self._colorbar = pg.ColorBarItem(interactive=False, colorMapMenu=False)
        graphics.addItem(self._colorbar, row=0, col=2)
        # The y profile's axis label is wider than its plot. A 30 px gap after the y
        # profile keeps the label clear of the colorbar.
        graphics.ci.layout.setColumnSpacing(1, 30)

        # The inset shows the whole sensor, below the y profile and the colorbar. Each
        # of its pixels shows the brightest of a square of the sensor's pixels.
        self._inset = graphics.addViewBox(
            row=1,
            col=1,
            colspan=2,
            lockAspect=True,
            enableMouse=False,
            enableMenu=False,
        )
        # As high as the x profile, so the image keeps the rest of the height.
        self._inset.setMaximumHeight(_PROFILE_SIZE)
        self._inset_image = pg.ImageItem(axisOrder="row-major")
        # Grey shows both over the image and over the dark background around it.
        self._inset_view = pg.PlotCurveItem(pen=pg.mkPen(_GREY))
        self._inset_box = pg.PlotCurveItem(pen=dashed)
        self._inset_centre = pg.ScatterPlotItem(
            symbol="+", size=12, pen=None, brush=pg.mkBrush("w")
        )
        self._inset_markers = pg.ScatterPlotItem(
            symbol="+", size=10, pen=None, brush=pg.mkBrush(_CYAN)
        )
        for item in (
            self._inset_image,
            self._inset_view,
            self._inset_box,
            self._inset_centre,
            self._inset_markers,
        ):
            self._inset.addItem(item)
        self._inset_labels: list[pg.TextItem] = []
        # The fit's box shows on the image and in the inset only for a while after a
        # change of the Gaussian box. Each update still sets its corners.
        self._hide_box()
        self._box_timer = QtCore.QTimer(self._widget)
        self._box_timer.setSingleShot(True)
        self._box_timer.setInterval(round(1000 * _BOX_SECONDS))
        self._box_timer.timeout.connect(self._guarded(self._hide_box))
        self._colorbar.setImageItem(self._image)
        self._plot.vb.sigRangeChanged.connect(self._guarded(self._show_view_in_inset))
        self._plot.vb.sigRangeChanged.connect(self._guarded(self._announce_view_range))
        self._plot.vb.sigRangeChanged.connect(self._guarded(self._show_profiles))
        # Qt reports the image's new size before pyqtgraph fits the view to it. So the
        # fit stays within the limits for the new size.
        for signal in (self._plot.vb.widthChanged, self._plot.vb.heightChanged):
            signal.connect(self._guarded(self._limit_view))
        _match_window(graphics)
        return graphics

    def _pixel_transform(self, stride: int):
        """Return the transform that puts an image's pixels where the sensor grid puts
        them, in micrometres.
        """
        camera = self._camera
        pitch_y, pitch_x = (float(pitch) / 1e-6 for pitch in camera.pixel_size)
        x, y = (
            value / 1e-6
            for value in pixel_to_metres((0, 0), camera.pixel_size, camera.resolution)
        )
        return QtGui.QTransform(
            stride * pitch_x,
            0.0,
            0.0,
            -stride * pitch_y,
            x - pitch_x / 2,
            y + pitch_y / 2,
        )

    def _show_frame(
        self,
        frame: NDArray[np.float64],
        analysis: _Analysis,
        rms_width: float | None,
    ) -> None:
        """Draw the Beam profiler page: the frame, its saturated pixels, the fit, the
        profiles, the inset and the status.
        """
        self._show_image(frame, analysis)
        if self._auto_levels.isChecked() or self._residual_shown.isChecked():
            self._show_levels()
        self._show_saturation(frame >= self._camera.saturation_level)
        self._show_analysis(analysis, rms_width)
        self._show_inset(frame, analysis)
        self._status.setText(self._status_text(frame))

    def _show_image(self, frame: NDArray[np.float64], analysis: _Analysis) -> None:
        """Draw ``frame`` on the image: its residual while Residual is ticked, and
        otherwise its counts, on a log scale while Log is ticked.
        """
        if self._residual_shown.isChecked():
            shown = _residual(frame, analysis)
        else:
            shown = self._shown(frame)
        self._image.setImage(shown, autoLevels=False)

    def _show_saturation(self, saturated: NDArray[np.bool_]) -> None:
        """Paint the ``saturated`` pixels red over the frame."""
        if not saturated.any():
            self._saturation.setVisible(False)
            return
        overlay = np.zeros(saturated.shape + (4,), dtype=np.uint8)
        overlay[saturated] = (255, 0, 0, 255)
        self._saturation.setImage(overlay, levels=(0, 255))
        self._saturation.setVisible(True)

    def _show_analysis(self, analysis: _Analysis, rms_width: float | None) -> None:
        """Draw the box, the profiles, and the fit with its plateau and its numbers.
        While Follow beam is ticked, centre the view on the fit.

        - If Fit beam is unticked, draw no box.
        """
        self._outline.setData(*self._box_outline(analysis))
        self._show_profiles()
        beam = analysis.beam
        self._show_plateau(beam, rms_width)
        self._show_parameter_values()
        # A function of the user's keeps the Gaussian beam that tracks it, undrawn, as
        # does a failed fit.
        drawn = analysis.fitted is not None and self._fit not in self._functions
        if isinstance(beam, GaussianBeam) and drawn:
            ellipse_x, ellipse_y = _ellipse(beam)
            self._ellipse.setData(ellipse_x / 1e-6, ellipse_y / 1e-6)
        else:
            self._ellipse.setData([], [])
        self._mark_beam.setEnabled(beam is not None)
        self._numbers.setText(self._numbers_text(analysis))
        if beam is not None and self._follow.isChecked():
            self._centre_view(beam)

    def _show_profiles(self, *_) -> None:
        """Draw the profiles of the last frame. At each column of the sensor, the x
        profile sums the rows with their centres in the image's view, less the
        background. At each row, the y profile sums the columns in view.

        - If Profile lines is pressed, draw the frame's row and column under the lines.
        - Otherwise, also draw the fit, summed over the fit's box.
        """
        frame, analysis = self._frame, self._analysis
        if frame is None:
            return
        fitted_x = fitted_y = None
        if self._lines_button.isChecked():
            column, row = self._cross
            self._profile_x.setData(self._sensor_x, frame[row])
            self._profile_y.setData(frame[:, column], self._sensor_y)
        else:
            (left, right), (bottom, top) = self._plot.vb.viewRange()
            rows = _in_view(self._sensor_y, bottom, top)
            columns = _in_view(self._sensor_x, left, right)
            background = analysis.background
            # A slice of the frame sums in a tenth of the time a mask takes, since a
            # mask copies the frame.
            in_rows, in_columns = frame[rows], frame[:, columns]
            summed_x = in_rows.sum(axis=0) - in_rows.shape[0] * background
            summed_y = in_columns.sum(axis=1) - in_columns.shape[1] * background
            self._profile_x.setData(self._sensor_x, summed_x)
            self._profile_y.setData(summed_y, self._sensor_y)
            fitted_x, fitted_y = analysis.fitted_x, analysis.fitted_y
        if fitted_x is None:
            self._fitted_x.setData([], [])
            self._fitted_y.setData([], [])
        else:
            self._fitted_x.setData(analysis.x / 1e-6, fitted_x)
            self._fitted_y.setData(fitted_y, analysis.y / 1e-6)

    def _label_profiles(self, lines: bool) -> None:
        """Name the profiles' counts: the box's sums, or with the profile ``lines``,
        the frame's row and column.
        """
        if lines:
            self._profile_plot_x.setLabel("left", "Row", units="counts")
            self._profile_plot_y.setLabel("bottom", "Column", units="counts")
        else:
            self._profile_plot_x.setLabel("left", "Sum over y", units="counts")
            self._profile_plot_y.setLabel("bottom", "Sum over x", units="counts")

    def _show_plateau(
        self, beam: GaussianBeam | _TopHat | _Line | None, rms_width: float | None
    ) -> None:
        """Outline the plateau of a top hat or a line ``beam``, and mark its extent
        along x and y on the profiles.
        """
        shown = isinstance(beam, (_TopHat, _Line))
        for item in (self._plateau, *self._edges_x, *self._edges_y):
            item.setVisible(shown)
        if not shown:
            return
        x, y = (value / 1e-6 for value in _plateau_outline(beam, rms_width))
        self._plateau.setData(x, y)
        for edge_x, edge_y, side in zip(self._edges_x, self._edges_y, (min, max)):
            edge_x.setPos(side(x))
            edge_y.setPos(side(y))

    def _show_inset(self, frame: NDArray[np.float64], analysis: _Analysis) -> None:
        """Draw the frame, the fit's box and the fit's centre in the inset."""
        stride = self._stride
        rows, columns = frame.shape[0] // stride, frame.shape[1] // stride
        # The maximum over each square's rows, then over its columns, takes 6 ms on a
        # Zelux frame. Over both at once, it takes 14 ms.
        blocks = (
            frame[: rows * stride, : columns * stride]
            .reshape(rows, stride, columns * stride)
            .max(axis=1)
            .reshape(rows, columns, stride)
            .max(axis=2)
        )
        self._inset_image.setImage(self._shown(blocks), autoLevels=False)
        self._inset_box.setData(*self._box_outline(analysis))
        beam = analysis.beam
        if beam is None:
            self._inset_centre.setData([], [])
        else:
            self._inset_centre.setData(
                [beam.shift_x / 1e-6], [beam.shift_y / 1e-6]
            )

    def _box_outline(
        self, analysis: _Analysis
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the ``(x, y)`` corners of the analysis' box in micrometres, closed.

        - If Fit beam is unticked, return no corner.
        """
        if not self._fit_beam.isChecked():
            return np.zeros(0), np.zeros(0)
        camera_data = self._camera_data
        box_x, box_y = _outline(
            analysis.box, camera_data.pixel_size, camera_data.resolution
        )
        return box_x / 1e-6, box_y / 1e-6

    def _show_box(self, *_) -> None:
        """Show the fit's box, on the image and in the inset, for ``_BOX_SECONDS``."""
        for item in (self._outline, self._inset_box):
            item.setVisible(True)
        self._box_timer.start()

    def _hide_box(self) -> None:
        """Hide the fit's box, on the image and in the inset."""
        for item in (self._outline, self._inset_box):
            item.setVisible(False)

    def _show_view_in_inset(self, *_) -> None:
        """Outline in the inset the part of the sensor the image shows.

        - If the image shows none of the sensor, draw no outline.
        """
        if self._sensor is None:
            return
        part = self._plot.vb.viewRect().intersected(self._sensor)
        if part.isEmpty():
            self._inset_view.setData([], [])
            return
        left, right, bottom, top = part.left(), part.right(), part.top(), part.bottom()
        self._inset_view.setData(
            [left, right, right, left, left], [bottom, bottom, top, top, bottom]
        )

    def _limit_view(self, *_) -> None:
        """Let the image zoom out and move no further than the whole sensor, centred."""
        view = self._plot.vb
        sensor = self._sensor
        if sensor is None or view.width() <= 0 or view.height() <= 0:
            return
        whole = QtCore.QRectF(sensor)
        if sensor.width() * view.height() > sensor.height() * view.width():
            whole.setHeight(sensor.width() * view.height() / view.width())
        else:
            whole.setWidth(sensor.height() * view.width() / view.height())
        whole.moveCenter(sensor.center())
        margin = 1e-9 * max(whole.width(), whole.height())
        left, right = whole.left() - margin, whole.right() + margin
        bottom, top = whole.top() - margin, whole.bottom() + margin
        view.setLimits(xMin=left, xMax=right, yMin=bottom, yMax=top)
        # During a resize, the profiles' ranges lag the image's until the image
        # resizes. A profile's new limits can cut its range, and pyqtgraph passes the
        # cut range to the image. So the image ignores the profiles here.
        view.blockLink(True)
        try:
            self._profile_plot_x.vb.setLimits(xMin=left, xMax=right)
            self._profile_plot_y.vb.setLimits(yMin=bottom, yMax=top)
        finally:
            view.blockLink(False)

    def _announce_view_range(self, *_) -> None:
        """Give the image's axes, and the profiles linked to them, the view's range.

        - If an axis already shows the view's range, announce nothing for it.
        """
        view = self._plot.vb
        x_range, y_range = view.viewRange()
        for name, signal, shown in (
            ("bottom", view.sigXRangeChanged, x_range),
            ("left", view.sigYRangeChanged, y_range),
        ):
            if sorted(self._plot.getAxis(name).range) != sorted(shown):
                signal.emit(view, tuple(shown))

    def _centre_view(self, beam: GaussianBeam | _TopHat | _Line) -> None:
        """Centre the view on ``beam``, and keep the view's size."""
        view = self._plot.vb
        target = view.targetRect()
        target.moveCenter(
            QtCore.QPointF(beam.shift_x / 1e-6, beam.shift_y / 1e-6)
        )
        view.setRange(rect=target, padding=0)

    def _show_lines(self, lines: bool) -> None:
        """Show the profile ``lines``, or hide them, and draw the profiles.

        - If ``lines`` is True, cross the lines at the beam's centre, or at the sensor's
          centre without a beam.
        """
        if lines:
            beam = self._beam
            centre = (0.0, 0.0) if beam is None else (beam.shift_x, beam.shift_y)
            camera_data = self._camera_data
            self._place_cross(
                *metres_to_pixel(centre, camera_data.pixel_size, camera_data.resolution)
            )
        self._line_x.setVisible(lines)
        self._line_y.setVisible(lines)
        self._label_profiles(lines)
        self._show_profiles()

    def _place_cross(self, column: float, row: float) -> None:
        """Cross the profile lines at the pixel nearest ``(column, row)`` on the
        sensor.
        """
        height, width = self._camera_data.resolution
        column = min(max(math.floor(column + 0.5), 0), width - 1)
        row = min(max(math.floor(row + 0.5), 0), height - 1)
        self._cross = (column, row)
        self._line_y.setPos(self._sensor_x[column])
        self._line_x.setPos(self._sensor_y[row])

    def _set_colormap(self, name: str) -> None:
        """Draw the frame, the inset and the colorbar with the matplotlib colormap
        ``name``.
        """
        colormap = pg.colormap.get(name, source="matplotlib")
        self._colorbar.setColorMap(colormap)
        self._inset_image.setColorMap(colormap)

    def _shown(self, counts: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return ``counts`` as the inset shows them, and the image unless Residual is
        ticked.

        - If Log is ticked, return the log10 of the counts, with counts below 1 taken
          as 1.
        - Otherwise, return the counts.
        """
        if self._log_levels.isChecked():
            return np.log10(np.maximum(counts, 1.0))
        return counts

    def _redraw_frame(self, *_) -> None:
        """Redraw the last frame in the image and the inset, and span their colours."""
        if self._frame is not None:
            self._show_image(self._frame, self._analysis)
            self._show_inset(self._frame, self._analysis)
        self._show_levels()

    def _show_levels(self, *_) -> None:
        """Span the colours of the image and of the inset.

        - If Auto is ticked, span them from 0 to the last frame's brightest pixel, and
          at least 1 count.
        - Otherwise, or before the first frame, span them from 0 to the camera's full
          scale.
        - If Log is ticked, span them from 1 count, and to at least 10 counts.
        - If Residual is ticked, span the image's colours from -m to m, with m the
          largest residual in the box, and at least 1 count.
        """
        top = self._camera.max_pixel_value
        if self._auto_levels.isChecked() and self._frame is not None:
            top = max(float(self._frame.max()), 1.0)
        log = self._log_levels.isChecked()
        # With Log, the image and the inset hold log10 of the counts.
        levels = (0, math.log10(max(top, 10.0))) if log else (0, top)
        self._inset_image.setLevels(levels)
        if self._residual_shown.isChecked() and self._analysis is not None:
            # The image holds the residual. 0 sits in the middle of the colours.
            box = self._analysis.box.crop(self._image.image)
            largest = max(float(np.abs(box).max()), 1.0)
            levels, log = (-largest, largest), False
        self._colorbar.setLevels(levels)
        axis = self._colorbar.axis
        axis.setLogMode(log)
        # On a log axis taller than about 540 px, pyqtgraph labels the ticks between
        # the powers of ten and leaves out the 1. So with Log, only the powers of ten
        # get labels. Without Log, the axis gets pyqtgraph's default ticks back.
        axis.setTickSpacing(levels=[(1.0, 0.0)] if log else None)
        axis.setStyle(maxTextLevel=0 if log else 2)
