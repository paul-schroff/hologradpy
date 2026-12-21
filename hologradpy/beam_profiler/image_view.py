"""The image of the beam profiler's window, with its profiles, inset and
colorbar.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pyqtgraph as pg
from numpy.typing import NDArray
from pyqtgraph.Qt import QtCore, QtGui

from ..grids import metres_to_pixel, pixel_to_metres
from ..hardware.camera import CameraData
from ..profiles.gaussian import GaussianBeam
from ..roi import ROI
from ..visualizer import INTENSITY_CMAP
from .fitting import (
    _Analysis,
    _ellipse,
    _Line,
    _outline,
    _plateau_outline,
    _residual,
    _TopHat,
)
from .markers import _Marker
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
# Most pixels along each side of the downsampled inset.
_INSET_PIXELS = 240


class _SharedSizeAxis(pg.AxisItem):
    """An axis that takes the width, or the height, of the largest axis of its
    group. So plots one above the other with grouped y axes span the same x,
    and plots side by side with grouped x axes span the same y.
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
        """Return the width or the height that pyqtgraph gives the axis
        alone.
        """
        if self.orientation in ("left", "right"):
            pg.AxisItem._updateWidth(self)
            return self.maximumWidth()
        pg.AxisItem._updateHeight(self)
        return self.maximumHeight()

    def _size_group(self) -> None:
        """Give each axis of the group the largest size of the group, and
        centre each axis's title.
        """
        size = max(axis._own_size() for axis in self._group)
        for axis in self._group:
            if axis.orientation in ("left", "right"):
                axis.setMinimumWidth(size)
                axis.setMaximumWidth(size)
            else:
                axis.setMinimumHeight(size)
                axis.setMaximumHeight(size)
            # pyqtgraph centres an axis's title as the axis resizes. The
            # group's size can stay the same as a title changes.
            axis.resizeEvent()


def _counts_axis(
    orientation: str, group: list[_SharedSizeAxis], narrow: bool = False
):
    """Return an axis at ``orientation`` for a profile's counts, in the size
    ``group``. It writes the counts with the power of ten that the panel uses.
    """

    class CountsAxis(_SharedSizeAxis):
        def updateAutoSIPrefix(self):
            # pyqtgraph's own method writes an SI prefix, such as kcounts.
            power = _counts_power(max(abs(self.range[0]), abs(self.range[1])))
            self.autoSIPrefixScale = 10.0**-power
            self.labelUnitPrefix = (
                f"\N{MULTIPLICATION SIGN}{_power_of_ten(power)} "
                if power
                else ""
            )
            self._updateLabel()

        def tickSpacing(self, minVal, maxVal, size):
            if narrow:
                # Spacing the ticks for twice the range at least doubles their
                # interval.
                maxVal = minVal + 2 * (maxVal - minVal)
            return super().tickSpacing(minVal, maxVal, size)

    return CountsAxis(orientation, group)


def _in_view(centres: NDArray[np.float64], low: float, high: float) -> slice:
    """Return the slice of the pixels with their ``centres`` from ``low`` to
    ``high``, in micrometres. The centres run up or down the sensor.

    - If no centre lies in that range, return an empty slice.
    """
    inside = np.flatnonzero((centres >= low) & (centres <= high))
    if inside.size == 0:
        return slice(0, 0)
    return slice(inside[0], inside[-1] + 1)


def _profile_plot(axis: int, image: pg.ViewBox, counts: pg.AxisItem):
    """Return the plot of a profile, with the axis ``counts`` for its counts.
    The plot shares its positions with the image's view box ``image``. ``axis``
    is 0 if the positions run along x, or 1 if they run along y.

    The plot's A button shows the whole sensor in the image, as the image's own
    A button does, and fits the counts to the part of the profile in view.
    """
    view_box = _profile_view_box(axis, image)

    class ProfilePlot(pg.PlotItem):
        def autoBtnClicked(self):
            # pyqtgraph's own fits the positions to the profile, and the image
            # follows.
            image.enableAutoRange()
            view_box.enableAutoRange(axis=1 - axis)
            button = self.autoBtn
            # The A button exists until the plot is closed.
            assert button is not None
            button.hide()

    side = "left" if axis == 0 else "bottom"
    return ProfilePlot(viewBox=view_box, axisItems={side: counts})


def _profile_view_box(axis: int, image: pg.ViewBox):
    """Return the view box of a profile, which zooms along the profile's
    positions only. ``axis`` is 0 if the positions run along x, or 1 if they
    run along y.

    View All in its menu shows the whole sensor in the image's view box
    ``image``, as the image's own View All does, and fits the counts to the
    part of the profile in view.
    """

    class ProfileViewBox(pg.ViewBox):
        def autoRange(self, padding=None, items=None, item=None):
            # pyqtgraph's own fits the positions to the profile, and the image
            # follows.
            image.autoRange()
            self.enableAutoRange(axis=1 - axis)

        def updateScaleBox(self, p1, p2):
            # pyqtgraph's own box spans the drag along both axes.
            drag = self.childGroup.mapRectFromParent(
                QtCore.QRectF(p1, p2).normalized()
            )
            (left, right), (bottom, top) = self.viewRange()
            if axis == 0:
                band = QtCore.QRectF(
                    drag.left(), bottom, drag.width(), top - bottom
                )
            else:
                band = QtCore.QRectF(
                    left, drag.top(), right - left, drag.height()
                )
            self.rbScaleBox.setPos(band.topLeft())
            self.rbScaleBox.setTransform(
                QtGui.QTransform.fromScale(band.width(), band.height())
            )
            self.rbScaleBox.show()

        def showAxRect(self, ax, **kwargs):
            # pyqtgraph's own sets both axes, whatever setMouseEnabled allows.
            ax = ax.normalized()
            kwargs.setdefault("padding", 0)
            if axis == 0:
                self.setRange(xRange=(ax.left(), ax.right()), **kwargs)
            else:
                self.setRange(yRange=(ax.top(), ax.bottom()), **kwargs)
            self.sigRangeChangedManually.emit(self.state["mouseEnabled"])

    view_box = ProfileViewBox()
    view_box.setMouseMode(pg.ViewBox.RectMode)
    # The wheel, a right drag and a drag on an axis act on the positions only.
    view_box.setMouseEnabled(x=axis == 0, y=axis == 1)
    return view_box


@dataclass(frozen=True)
class _ImageOptions:
    """The boxes of the window's controls that set how the image and the inset
    show a frame.

    Attributes:
        fitting: Whether Fit beam is ticked. Without it, the image and the
            inset draw no box.
        auto_levels: Whether Auto is ticked, which spans the colours to the
            frame's brightest pixel.
        log_levels: Whether Log is ticked, which shows the counts on a log
            scale.
        residual: Whether Residual is ticked, which shows the frame less the
            fit on the image.
    """

    fitting: bool
    auto_levels: bool
    log_levels: bool
    residual: bool


class _ImagePlots:
    """The image of the profiler's window, with its profiles, inset and
    colorbar. It keeps the camera's geometry, the sensor's positions, where the
    profile lines cross, and the frame that it shows.

    Attributes:
        graphics: The layout that holds the image, the profiles, the colorbar
            and the inset.
        plot: The image's plot.
        image: The frame on the image, or its residual.
        saturation: The overexposed pixels, painted red over the frame.
        outline: The fit's box on the image.
        ellipse: The fitted 1/e^2 ellipse.
        plateau: The outline of a top hat's or a line's plateau.
        line_x: The profile line along x, at the row where the lines cross.
        line_y: The profile line along y, at the column where the lines cross.
        marker_crosses: The markers' crosses on the image.
        marker_labels: The markers' descriptions on the image.
        profile_plot_x: The plot of the x profile, below the image.
        profile_plot_y: The plot of the y profile, beside the image.
        profile_x: The measured x profile.
        profile_y: The measured y profile.
        fitted_x: The fitted x profile.
        fitted_y: The fitted y profile.
        edges_x: The plateau's extent along x, on the x profile.
        edges_y: The plateau's extent along y, on the y profile.
        colorbar: The colorbar, which sets the levels and the colormap of the
            image.
        inset: The inset's view box, which shows the whole sensor.
        inset_image: The frame in the inset, downsampled.
        inset_view: The outline of the image's view in the inset.
        inset_box: The fit's box in the inset.
        inset_centre: The fit's centre in the inset.
        inset_markers: The markers' crosses in the inset.
        inset_labels: The markers' descriptions in the inset.
        box_timer: The timer that hides the fit's box after a change of the
            Gaussian box.
        lines_shown: Whether the profile lines show.
        frame: The frame that the image shows, or None.
        analysis: The analysis of :attr:`frame`, or None.
        sensor: The sensor's rectangle in micrometres, or None before
            :meth:`set_geometry`.
        geometry: The camera's geometry, from :meth:`set_geometry` on.
        full_scale: The camera's largest count, from :meth:`set_geometry` on.
        saturation_level: The count from which a pixel is overexposed, from
            :meth:`set_geometry` on.
        sensor_x: The x of each of the sensor's columns in micrometres, from
            :meth:`set_geometry` on.
        sensor_y: The y of each of the sensor's rows in micrometres, from
            :meth:`set_geometry` on.
        stride: The side of the square of the sensor's pixels that each pixel
            of the inset shows, from :meth:`set_geometry` on.
        cross: The pixel ``(column, row)`` where the profile lines cross, from
            :meth:`set_geometry` on.
    """

    def __init__(
        self, guarded: Callable[[Callable[..., None]], Callable[..., None]]
    ) -> None:
        """Build the image, its profiles, the colorbar and the inset, in one
        pyqtgraph layout, in the window's colours and HoloGradPy's intensity
        colormap.

        Args:
            guarded: The window's wrapper of a slot, which closes the window on
                an exception. It wraps the slots of the image's own signals.
        """
        self.lines_shown = False
        self.frame: NDArray[np.float64] | None = None
        self.analysis: _Analysis | None = None
        self.sensor: QtCore.QRectF | None = None
        self.graphics = pg.GraphicsLayoutWidget()
        # The image's y axis and the x profile's counts axis share one width,
        # and the image's x axis and the y profile's counts axis one height. So
        # each profile spans the image's positions exactly.
        widths: list[_SharedSizeAxis] = []
        heights: list[_SharedSizeAxis] = []
        self.plot = self.graphics.addPlot(
            row=0,
            col=0,
            axisItems={
                "left": _SharedSizeAxis("left", widths),
                "bottom": _SharedSizeAxis("bottom", heights),
            },
        )
        self.plot.setAspectLocked(True)
        self.plot.setLabel("bottom", "x (\N{MICRO SIGN}m)")
        self.plot.setLabel("left", "y (\N{MICRO SIGN}m)")
        # A drag draws a rectangle, and the view zooms onto it.
        self.plot.vb.setMouseMode(pg.ViewBox.RectMode)
        # The view fits the sensor exactly, with no margin. With a margin, a
        # fitted view overshoots the view's limits, and pyqtgraph cuts off the
        # sensor along the other axis.
        self.plot.vb.setDefaultPadding(0.0)
        self.image = pg.ImageItem(axisOrder="row-major")
        self.image.setAutoDownsample(True)
        self.saturation = pg.ImageItem(axisOrder="row-major")
        for item in (self.image, self.saturation):
            self.plot.addItem(item)
        dashed = pg.mkPen("w", style=QtCore.Qt.PenStyle.DashLine)
        self.outline = pg.PlotCurveItem(pen=dashed)
        self.ellipse = pg.PlotCurveItem(pen=pg.mkPen("w", width=1))
        plateau = pg.mkPen(
            (255, 0, 255), width=2, style=QtCore.Qt.PenStyle.DotLine
        )
        self.plateau = pg.PlotCurveItem(pen=plateau)
        # The profile lines, which a click moves while Profile lines is
        # pressed.
        self.line_x = pg.InfiniteLine(angle=0, pen=pg.mkPen(_RED))
        self.line_y = pg.InfiniteLine(angle=90, pen=pg.mkPen(_RED))
        self.marker_crosses = pg.ScatterPlotItem(
            symbol="+", size=14, pen=None, brush=pg.mkBrush(_CYAN)
        )
        for item in (
            self.outline,
            self.ellipse,
            self.plateau,
            self.line_x,
            self.line_y,
            self.marker_crosses,
        ):
            self.plot.addItem(item)
        self.line_x.setVisible(False)
        self.line_y.setVisible(False)
        self.marker_labels: list[pg.TextItem] = []

        # The y profile stands beside the image, and the x profile lies below
        # it.
        # Their counts axes write large counts with a power of ten, so the
        # ticks stay short. Each profile zooms along its positions only. The
        # image's axes give the positions, so the profiles show none.
        measured = pg.mkPen("w", width=2)
        fitted = pg.mkPen(_GREY, width=2, style=QtCore.Qt.PenStyle.DashLine)
        image = self.plot.vb
        self.profile_plot_y = _profile_plot(
            1, image, _counts_axis("bottom", heights, narrow=True)
        )
        self.graphics.ci.addItem(self.profile_plot_y, row=0, col=1)
        self.profile_plot_y.setMaximumWidth(_PROFILE_SIZE)
        self.profile_plot_y.hideAxis("left")
        self.profile_plot_x = _profile_plot(
            0, image, _counts_axis("left", widths)
        )
        self.graphics.ci.addItem(self.profile_plot_x, row=1, col=0)
        self.profile_plot_x.setMaximumHeight(_PROFILE_SIZE)
        self.profile_plot_x.hideAxis("bottom")
        # The profiles share the image's positions for good. A profile that
        # ranged itself along them before the link set the image's view to its
        # data.
        self.profile_plot_x.disableAutoRange(axis="x")
        self.profile_plot_y.disableAutoRange(axis="y")
        self.profile_plot_x.setXLink(self.plot)
        self.profile_plot_y.setYLink(self.plot)
        # Each profile's counts span the part of the profile in view.
        self.profile_plot_x.setAutoVisible(y=True)
        self.profile_plot_y.setAutoVisible(x=True)
        self._label_profiles(lines=False)
        self.profile_x = self.profile_plot_x.plot(pen=measured)
        self.fitted_x = self.profile_plot_x.plot(pen=fitted)
        self.profile_y = self.profile_plot_y.plot(pen=measured)
        self.fitted_y = self.profile_plot_y.plot(pen=fitted)
        # The plateau's extent along x and along y, on the profiles.
        self.edges_x = [
            pg.InfiniteLine(angle=90, pen=plateau) for _ in range(2)
        ]
        self.edges_y = [
            pg.InfiniteLine(angle=0, pen=plateau) for _ in range(2)
        ]
        for edge_x, edge_y in zip(self.edges_x, self.edges_y):
            self.profile_plot_x.addItem(edge_x)
            self.profile_plot_y.addItem(edge_y)

        # The colorbar sets the levels and the colormap of the image. Its own
        # colormap menu is off, so the Colormap box stays the one choice. The
        # inset shows the frame while the image shows the residual, so it gets
        # its levels and its colormap from show_levels and set_colormap.
        self.colorbar = pg.ColorBarItem(interactive=False, colorMapMenu=False)
        self.graphics.ci.addItem(self.colorbar, row=0, col=2)
        # The y profile's axis label is wider than its plot. A 30 px gap after
        # the y profile keeps the label clear of the colorbar.
        self.graphics.ci.layout.setColumnSpacing(1, 30)

        # The inset shows the whole sensor, below the y profile and the
        # colorbar. Each of its pixels shows the brightest of a square of the
        # sensor's pixels.
        self.inset = self.graphics.addViewBox(
            row=1,
            col=1,
            colspan=2,
            lockAspect=True,
            enableMouse=False,
            enableMenu=False,
        )
        # As high as the x profile, so the image keeps the rest of the height.
        self.inset.setMaximumHeight(_PROFILE_SIZE)
        self.inset_image = pg.ImageItem(axisOrder="row-major")
        # Grey shows both over the image and over the dark background around
        # it.
        self.inset_view = pg.PlotCurveItem(pen=pg.mkPen(_GREY))
        self.inset_box = pg.PlotCurveItem(pen=dashed)
        self.inset_centre = pg.ScatterPlotItem(
            symbol="+", size=12, pen=None, brush=pg.mkBrush("w")
        )
        self.inset_markers = pg.ScatterPlotItem(
            symbol="+", size=10, pen=None, brush=pg.mkBrush(_CYAN)
        )
        for item in (
            self.inset_image,
            self.inset_view,
            self.inset_box,
            self.inset_centre,
            self.inset_markers,
        ):
            self.inset.addItem(item)
        self.inset_labels: list[pg.TextItem] = []
        # The fit's box shows on the image and in the inset only for a while
        # after a change of the Gaussian box. Each update still sets its
        # corners.
        self.hide_box()
        self.box_timer = QtCore.QTimer(self.graphics)
        self.box_timer.setSingleShot(True)
        self.box_timer.setInterval(round(1000 * _BOX_SECONDS))
        self.box_timer.timeout.connect(guarded(self.hide_box))
        self.colorbar.setImageItem(self.image)
        self.plot.vb.sigRangeChanged.connect(guarded(self._show_view_in_inset))
        self.plot.vb.sigRangeChanged.connect(
            guarded(self._announce_view_range)
        )
        self.plot.vb.sigRangeChanged.connect(guarded(self.show_profiles))
        # Qt reports the image's new size before pyqtgraph fits the view to it.
        # So the fit stays within the limits for the new size.
        for signal in (self.plot.vb.widthChanged, self.plot.vb.heightChanged):
            signal.connect(guarded(self._limit_view))
        _match_window(self.graphics)
        self.set_colormap(INTENSITY_CMAP)

    def set_geometry(
        self, geometry: CameraData, full_scale: float, saturation_level: float
    ) -> None:
        """Fit the plots to a camera, forget the frame they show, and show the
        whole sensor.

        Args:
            geometry: The camera's geometry.
            full_scale: The camera's largest count.
            saturation_level: The count from which a pixel is overexposed.
        """
        height, width = geometry.resolution
        # The last frame has the old camera's geometry. A change of the view
        # redraws the profiles from the last frame, so the frame goes first.
        self.frame = self.analysis = None
        self.geometry = geometry
        self.full_scale = full_scale
        self.saturation_level = saturation_level
        # The x of each column and the y of each row, in micrometres.
        sensor_x, sensor_y = pixel_to_metres(
            (np.arange(width), np.arange(height)),
            geometry.pixel_size,
            geometry.resolution,
        )
        self.sensor_x = sensor_x / 1e-6
        self.sensor_y = sensor_y / 1e-6
        self.cross = (width // 2, height // 2)
        self.stride = math.ceil(max(height, width) / _INSET_PIXELS)
        for item in (self.image, self.saturation):
            item.setTransform(self._pixel_transform(1))
        self.inset_image.setTransform(self._pixel_transform(self.stride))
        outline_x, outline_y = (
            value / 1e-6
            for value in _outline(
                ROI(0, 0, height, width),
                geometry.pixel_size,
                geometry.resolution,
            )
        )
        left, right = outline_x.min(), outline_x.max()
        bottom, top = outline_y.min(), outline_y.max()
        self.sensor = QtCore.QRectF(left, bottom, right - left, top - bottom)
        self.inset.setRange(
            xRange=(left, right), yRange=(bottom, top), padding=0.02
        )
        self._limit_view()
        self.plot.vb.enableAutoRange()

    def _pixel_transform(self, stride: int):
        """Return the transform that puts an image's pixels where the sensor
        grid puts them, in micrometres.
        """
        pixel_size, resolution = (
            self.geometry.pixel_size,
            self.geometry.resolution,
        )
        pitch_y, pitch_x = (float(pitch) / 1e-6 for pitch in pixel_size)
        x, y = (
            value / 1e-6
            for value in pixel_to_metres((0, 0), pixel_size, resolution)
        )
        return QtGui.QTransform(
            stride * pitch_x,
            0.0,
            0.0,
            -stride * pitch_y,
            x - pitch_x / 2,
            y + pitch_y / 2,
        )

    def show_frame(
        self,
        frame: NDArray[np.float64],
        analysis: _Analysis,
        options: _ImageOptions,
        rms_width: float | None,
        ellipse_drawn: bool,
    ) -> None:
        """Keep ``frame`` and its ``analysis``, and draw them: the frame, its
        saturated pixels, the box, the profiles, the fit with its plateau, and
        the inset.

        Args:
            frame: The frame.
            analysis: The frame's analysis.
            options: The boxes that set how the image and the inset show the
                frame.
            rms_width: The width of the plateau that the RMS error covers, in
                metres, or None for the fitted plateau.
            ellipse_drawn: Whether the analysis' Gaussian beam gets its
                ellipse.
        """
        self.frame, self.analysis = frame, analysis
        self._show_image(frame, analysis, options)
        if options.auto_levels or options.residual:
            self.show_levels(options)
        self._show_saturation(frame >= self.saturation_level)
        self.outline.setData(*self._box_outline(analysis, options))
        self.show_profiles()
        beam = analysis.beam
        self._show_plateau(beam, rms_width)
        if isinstance(beam, GaussianBeam) and ellipse_drawn:
            ellipse_x, ellipse_y = _ellipse(beam)
            self.ellipse.setData(ellipse_x / 1e-6, ellipse_y / 1e-6)
        else:
            self.ellipse.setData([], [])
        self._show_inset(frame, analysis, options)

    def _show_image(
        self,
        frame: NDArray[np.float64],
        analysis: _Analysis,
        options: _ImageOptions,
    ) -> None:
        """Draw ``frame`` on the image: its residual while Residual is ticked,
        and otherwise its counts, on a log scale while Log is ticked.
        """
        if options.residual:
            shown = _residual(frame, analysis)
        else:
            shown = self._shown(frame, options)
        self.image.setImage(shown, autoLevels=False)

    def _show_saturation(self, saturated: NDArray[np.bool_]) -> None:
        """Paint the ``saturated`` pixels red over the frame."""
        if not saturated.any():
            self.saturation.setVisible(False)
            return
        overlay = np.zeros(saturated.shape + (4,), dtype=np.uint8)
        overlay[saturated] = (255, 0, 0, 255)
        self.saturation.setImage(overlay, levels=(0, 255))
        self.saturation.setVisible(True)

    def show_profiles(self, *_) -> None:
        """Draw the profiles of the frame that the image shows. At each column
        of the sensor, the x profile sums the rows with their centres in the
        image's view, less the background. At each row, the y profile sums the
        columns in view.

        - If the profile lines show, draw the frame's row and column under the
          lines.
        - Otherwise, also draw the fit, summed over the fit's box.
        """
        frame, analysis = self.frame, self.analysis
        if frame is None or analysis is None:
            return
        fitted_x = fitted_y = None
        if self.lines_shown:
            column, row = self.cross
            self.profile_x.setData(self.sensor_x, frame[row])
            self.profile_y.setData(frame[:, column], self.sensor_y)
        else:
            (left, right), (bottom, top) = self.plot.vb.viewRange()
            rows = _in_view(self.sensor_y, bottom, top)
            columns = _in_view(self.sensor_x, left, right)
            background = analysis.background
            # A slice of the frame sums in a tenth of the time a mask takes,
            # since a mask copies the frame.
            in_rows, in_columns = frame[rows], frame[:, columns]
            summed_x = in_rows.sum(axis=0) - in_rows.shape[0] * background
            summed_y = (
                in_columns.sum(axis=1) - in_columns.shape[1] * background
            )
            self.profile_x.setData(self.sensor_x, summed_x)
            self.profile_y.setData(summed_y, self.sensor_y)
            fitted_x, fitted_y = analysis.fitted_x, analysis.fitted_y
        if fitted_x is None:
            self.fitted_x.setData([], [])
            self.fitted_y.setData([], [])
        else:
            self.fitted_x.setData(analysis.x / 1e-6, fitted_x)
            self.fitted_y.setData(fitted_y, analysis.y / 1e-6)

    def _label_profiles(self, lines: bool) -> None:
        """Name the profiles' counts: the box's sums, or with the profile
        ``lines``, the frame's row and column.
        """
        if lines:
            self.profile_plot_x.setLabel("left", "Row", units="counts")
            self.profile_plot_y.setLabel("bottom", "Column", units="counts")
        else:
            self.profile_plot_x.setLabel("left", "Sum over y", units="counts")
            self.profile_plot_y.setLabel(
                "bottom", "Sum over x", units="counts"
            )

    def _show_plateau(
        self,
        beam: GaussianBeam | _TopHat | _Line | None,
        rms_width: float | None,
    ) -> None:
        """Outline the plateau of a top hat or a line ``beam``, and mark its
        extent along x and y on the profiles.
        """
        shown = isinstance(beam, (_TopHat, _Line))
        for item in (self.plateau, *self.edges_x, *self.edges_y):
            item.setVisible(shown)
        if not shown:
            return
        x, y = (value / 1e-6 for value in _plateau_outline(beam, rms_width))
        self.plateau.setData(x, y)
        for edge_x, edge_y, side in zip(
            self.edges_x, self.edges_y, (min, max)
        ):
            edge_x.setPos(side(x))
            edge_y.setPos(side(y))

    def _show_inset(
        self,
        frame: NDArray[np.float64],
        analysis: _Analysis,
        options: _ImageOptions,
    ) -> None:
        """Draw the frame, the fit's box and the fit's centre in the inset."""
        stride = self.stride
        rows, columns = frame.shape[0] // stride, frame.shape[1] // stride
        # The maximum over each square's rows, then over its columns, takes 6
        # ms on a Zelux frame. Over both at once, it takes 14 ms.
        blocks = (
            frame[: rows * stride, : columns * stride]
            .reshape(rows, stride, columns * stride)
            .max(axis=1)
            .reshape(rows, columns, stride)
            .max(axis=2)
        )
        self.inset_image.setImage(
            self._shown(blocks, options), autoLevels=False
        )
        self.inset_box.setData(*self._box_outline(analysis, options))
        beam = analysis.beam
        if beam is None:
            self.inset_centre.setData([], [])
        else:
            self.inset_centre.setData(
                [beam.shift_x / 1e-6], [beam.shift_y / 1e-6]
            )

    def _box_outline(
        self, analysis: _Analysis, options: _ImageOptions
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the ``(x, y)`` corners of the analysis' box in micrometres,
        closed.

        - If Fit beam is unticked, return no corner.
        """
        if not options.fitting:
            return np.zeros(0), np.zeros(0)
        geometry = self.geometry
        box_x, box_y = _outline(
            analysis.box, geometry.pixel_size, geometry.resolution
        )
        return box_x / 1e-6, box_y / 1e-6

    def show_box(self, *_) -> None:
        """Show the fit's box, on the image and in the inset, for
        ``_BOX_SECONDS``.
        """
        for item in (self.outline, self.inset_box):
            item.setVisible(True)
        self.box_timer.start()

    def hide_box(self) -> None:
        """Hide the fit's box, on the image and in the inset."""
        for item in (self.outline, self.inset_box):
            item.setVisible(False)

    def _show_view_in_inset(self, *_) -> None:
        """Outline in the inset the part of the sensor the image shows.

        - If the image shows none of the sensor, draw no outline.
        """
        if self.sensor is None:
            return
        part = self.plot.vb.viewRect().intersected(self.sensor)
        if part.isEmpty():
            self.inset_view.setData([], [])
            return
        left, right, bottom, top = (
            part.left(),
            part.right(),
            part.top(),
            part.bottom(),
        )
        self.inset_view.setData(
            [left, right, right, left, left],
            [bottom, bottom, top, top, bottom],
        )

    def _limit_view(self, *_) -> None:
        """Let the image zoom out and move no further than the whole sensor,
        centred.
        """
        view = self.plot.vb
        sensor = self.sensor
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
        # resizes. A profile's new limits can cut its range, and pyqtgraph
        # passes the cut range to the image. So the image ignores the profiles
        # here.
        view.blockLink(True)
        try:
            self.profile_plot_x.vb.setLimits(xMin=left, xMax=right)
            self.profile_plot_y.vb.setLimits(yMin=bottom, yMax=top)
        finally:
            view.blockLink(False)

    def _announce_view_range(self, *_) -> None:
        """Give the image's axes, and the profiles linked to them, the view's
        range.

        - If an axis already shows the view's range, announce nothing for it.
        """
        view = self.plot.vb
        x_range, y_range = view.viewRange()
        for name, signal, shown in (
            ("bottom", view.sigXRangeChanged, x_range),
            ("left", view.sigYRangeChanged, y_range),
        ):
            if sorted(self.plot.getAxis(name).range) != sorted(shown):
                signal.emit(view, tuple(shown))

    def centre_on(self, beam: GaussianBeam | _TopHat | _Line) -> None:
        """Centre the view on ``beam``, and keep the view's size."""
        view = self.plot.vb
        target = view.targetRect()
        target.moveCenter(
            QtCore.QPointF(beam.shift_x / 1e-6, beam.shift_y / 1e-6)
        )
        view.setRange(rect=target, padding=0)

    def show_lines(self, lines: bool, centre: tuple[float, float]) -> None:
        """Show the profile ``lines``, or hide them, and draw the profiles.

        - If ``lines`` is True, cross the lines at the pixel nearest
          ``centre``, in metres.
        """
        self.lines_shown = lines
        if lines:
            geometry = self.geometry
            self.place_cross(
                *metres_to_pixel(
                    centre, geometry.pixel_size, geometry.resolution
                )
            )
        self.line_x.setVisible(lines)
        self.line_y.setVisible(lines)
        self._label_profiles(lines)
        self.show_profiles()

    def place_cross(self, column: float, row: float) -> None:
        """Cross the profile lines at the pixel nearest ``(column, row)`` on
        the sensor.
        """
        height, width = self.geometry.resolution
        column = min(max(math.floor(column + 0.5), 0), width - 1)
        row = min(max(math.floor(row + 0.5), 0), height - 1)
        self.cross = (column, row)
        self.line_y.setPos(self.sensor_x[column])
        self.line_x.setPos(self.sensor_y[row])

    def show_markers(self, markers: Sequence[_Marker]) -> None:
        """Draw ``markers`` as cyan crosses with their descriptions, on the
        image and in the inset.
        """
        x = [marker.x / 1e-6 for marker in markers]
        y = [marker.y / 1e-6 for marker in markers]
        self.marker_crosses.setData(x, y)
        self.inset_markers.setData(x, y)
        for view, labels in (
            (self.plot, self.marker_labels),
            (self.inset, self.inset_labels),
        ):
            for label in labels:
                view.removeItem(label)
            labels.clear()
            for marker, marker_x, marker_y in zip(markers, x, y):
                label = pg.TextItem(
                    marker.description, color=_CYAN, anchor=(0, 1)
                )
                label.setPos(marker_x, marker_y)
                view.addItem(label)
                labels.append(label)

    def set_colormap(self, name: str) -> None:
        """Draw the frame, the inset and the colorbar with the matplotlib
        colormap ``name``.
        """
        colormap = pg.colormap.get(name, source="matplotlib")
        self.colorbar.setColorMap(colormap)
        self.inset_image.setColorMap(colormap)

    def _shown(
        self, counts: NDArray[np.float64], options: _ImageOptions
    ) -> NDArray[np.float64]:
        """Return ``counts`` as the inset shows them, and the image unless
        Residual is ticked.

        - If Log is ticked, return the log10 of the counts, with counts below 1
          taken as 1.
        - Otherwise, return the counts.
        """
        if options.log_levels:
            return np.log10(np.maximum(counts, 1.0))
        return counts

    def redraw(self, options: _ImageOptions) -> None:
        """Redraw the frame that the image shows, in the image and the inset,
        and span their colours.
        """
        frame, analysis = self.frame, self.analysis
        if frame is not None and analysis is not None:
            self._show_image(frame, analysis, options)
            self._show_inset(frame, analysis, options)
        self.show_levels(options)

    def show_levels(self, options: _ImageOptions) -> None:
        """Span the colours of the image and of the inset.

        - If Auto is ticked, span them from 0 to the shown frame's brightest
          pixel, and at least 1 count.
        - Otherwise, or without a frame, span them from 0 to the camera's full
          scale.
        - If Log is ticked, span them from 1 count, and to at least 10 counts.
        - If Residual is ticked, span the image's colours from -m to m, with m
          the largest residual in the box, and at least 1 count.
        """
        top = self.full_scale
        if options.auto_levels and self.frame is not None:
            top = max(float(self.frame.max()), 1.0)
        log = options.log_levels
        # With Log, the image and the inset hold log10 of the counts.
        levels = (0, math.log10(max(top, 10.0))) if log else (0, top)
        self.inset_image.setLevels(levels)
        if options.residual and self.analysis is not None:
            # The image holds the residual. 0 sits in the middle of the
            # colours.
            residual = self.image.image
            # show_frame keeps the analysis and draws the image together, so
            # the image holds an array whenever the view holds an analysis.
            assert residual is not None
            box = self.analysis.box.crop(residual)
            largest = max(float(np.abs(box).max()), 1.0)
            levels, log = (-largest, largest), False
        self.colorbar.setLevels(levels)
        axis = self.colorbar.axis
        axis.setLogMode(log)
        # On a log axis taller than about 540 px, pyqtgraph labels the ticks
        # between the powers of ten and leaves out the 1. So with Log, only the
        # powers of ten get labels. Without Log, the axis gets pyqtgraph's
        # default ticks back.
        axis.setTickSpacing(levels=[(1.0, 0.0)] if log else None)
        axis.setStyle(maxTextLevel=0 if log else 2)

    def view_region(self) -> ROI:
        """Return the pixels of the shown frame with centres in the view's
        rectangle, within the sensor.
        """
        view = self.plot.vb.viewRect()
        geometry = self.geometry
        corners = (
            metres_to_pixel(
                (x * 1e-6, y * 1e-6), geometry.pixel_size, geometry.resolution
            )
            for x, y in (
                (view.left(), view.top()),
                (view.right(), view.bottom()),
            )
        )
        (first_column, first_row), (last_column, last_row) = corners
        height, width = geometry.resolution
        left, right = sorted((first_column, last_column))
        top, bottom = sorted((first_row, last_row))
        left = min(max(math.ceil(left), 0), width - 1)
        top = min(max(math.ceil(top), 0), height - 1)
        right = min(max(math.floor(right), left), width - 1)
        bottom = min(max(math.floor(bottom), top), height - 1)
        return ROI.from_bounds(top, bottom + 1, left, right + 1)

    def sensor_point(self, event) -> tuple[float, float] | None:
        """Return the point under a click ``event`` on the image, in metres.

        - If the click isn't a left click, or lands outside the sensor's
          pixels, return None.
        """
        view = self.plot.vb
        position = event.scenePos()
        if event.button() != QtCore.Qt.MouseButton.LeftButton:
            return None
        if not view.sceneBoundingRect().contains(position):
            return None
        point = view.mapSceneToView(position)
        x, y = point.x() * 1e-6, point.y() * 1e-6
        geometry = self.geometry
        column, row = metres_to_pixel(
            (x, y), geometry.pixel_size, geometry.resolution
        )
        height, width = geometry.resolution
        if not (-0.5 <= column < width - 0.5 and -0.5 <= row < height - 0.5):
            return None
        return x, y
